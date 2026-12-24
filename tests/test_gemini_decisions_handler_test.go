//go:build unit

// sub2api-package: backend/internal/handler
package handler

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/model"
	"github.com/Wei-Shaw/sub2api/internal/pkg/ctxkey"
	pkghttputil "github.com/Wei-Shaw/sub2api/internal/pkg/httputil"
	"github.com/Wei-Shaw/sub2api/internal/pkg/logger"
	"github.com/Wei-Shaw/sub2api/internal/securityaudit"
	"github.com/Wei-Shaw/sub2api/internal/server/middleware"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type decisionsHandlerUpstream struct {
	service.HTTPUpstream
	mu      sync.Mutex
	calls   []int64
	respond func(int64) *http.Response
	do      func(*http.Request, int64) (*http.Response, error)
	// inspect observes each forwarded request before the synthetic response.
	inspect func(*http.Request)
}

func (u *decisionsHandlerUpstream) Do(req *http.Request, _ string, id int64, _ int) (*http.Response, error) {
	u.mu.Lock()
	u.calls = append(u.calls, id)
	u.mu.Unlock()
	if u.inspect != nil {
		u.inspect(req)
	}
	if u.do != nil {
		return u.do(req, id)
	}
	return u.respond(id), nil
}

func (u *decisionsHandlerUpstream) callIDs() []int64 {
	u.mu.Lock()
	defer u.mu.Unlock()
	return append([]int64(nil), u.calls...)
}

func newDecisionsHandlerFixture(t *testing.T, ids ...int64) (*cachedBillingEnv, *decisionsHandlerUpstream) {
	t.Helper()
	env := newCachedBillingEnv(t, 500, ids...)
	upstream := &decisionsHandlerUpstream{respond: func(int64) *http.Response {
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"answers":{},"usage":{"total_input_tokens":1000000,"total_output_tokens":3,"total_thought_tokens":2}}`))}
	}}
	env.h.geminiCompatService = service.NewGeminiMessagesCompatService(&cachedBillingAccountRepo{accounts: env.accounts},
		nil, nil, nil, nil, nil, upstream, nil, &config.Config{})
	env.h.maxAccountSwitches = 1
	return env, upstream
}

func serveDecisionsHandlerHTTP(env *cachedBillingEnv, body string) *httptest.ResponseRecorder {
	router := gin.New()
	router.Use(InboundEndpointMiddleware())
	router.POST("/v1beta/decisions", func(c *gin.Context) {
		c.Request = c.Request.WithContext(context.WithValue(c.Request.Context(), ctxkey.Group, env.group))
		c.Set(string(middleware.ContextKeyAPIKey), env.apiKey)
		c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: env.apiKey.UserID, Concurrency: 10})
		env.h.GeminiV1BetaDecisions(c)
	})
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1beta/decisions", strings.NewReader(body)))
	return rec
}

func TestGeminiDecisionsHandlerRejectsWrongPlatform(t *testing.T) {
	env, upstream := newDecisionsHandlerFixture(t, 900)
	env.group.Platform = service.PlatformOpenAI
	rec := serveDecisionsHandlerHTTP(env, `{"model":"gemini-decision-1"}`)
	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Contains(t, rec.Body.String(), `"error"`)
	require.Empty(t, upstream.calls)
}

func TestGeminiDecisionsHandlerRejectsMalformedModel(t *testing.T) {
	env, upstream := newDecisionsHandlerFixture(t, 900)
	for _, body := range []string{`{`, `[]`, `null`, `{}`, `{"model":42}`, `{"model":"  "}`, `{"model":"models/"}`} {
		rec := serveDecisionsHandlerHTTP(env, body)
		require.Equal(t, http.StatusBadRequest, rec.Code, body)
		require.Contains(t, rec.Body.String(), `"error"`)
	}
	require.Empty(t, upstream.calls)
}

func TestGeminiDecisionsHandlerSkipsTenIneligibleAndRecordsUsage(t *testing.T) {
	ids := []int64{900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910}
	env, upstream := newDecisionsHandlerFixture(t, ids...)
	for _, id := range ids[:10] {
		account := env.accounts[id]
		account.Type = service.AccountTypeOAuth
		account.Priority = 0
		if id%2 == 0 {
			account.Type = service.AccountTypeServiceAccount
			account.Credentials["auth_mode"] = "apikey"
		}
	}
	rec := serveDecisionsHandlerHTTP(env, `{"model":"models/gemini-decision-1","input":"sample","questions":{}}`)
	require.Equal(t, 200, rec.Code, rec.Body.String())
	require.Equal(t, []int64{910}, upstream.calls)
	totals := env.waitForUsage(t, 1)
	require.InDelta(t, 0.10, totals[0], 1e-12)
	log := env.usage.first()
	require.Equal(t, "gemini-decision-1", log.RequestedModel)
	require.Equal(t, 1_000_000, log.InputTokens)
	require.Equal(t, 5, log.OutputTokens)
	require.NotNil(t, log.InboundEndpoint)
	require.Equal(t, "/v1beta/decisions", *log.InboundEndpoint)
	require.NotNil(t, log.UpstreamEndpoint)
	require.Equal(t, "/v1beta/decisions", *log.UpstreamEndpoint)
}

func TestGeminiDecisionsHandlerFailoverThenUsage(t *testing.T) {
	for _, status := range []int{429, 500, 503} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900, 901)
			env.accounts[900].Priority = 0
			env.accounts[901].Priority = 10
			env.accounts[900].Credentials["pool_mode"] = true
			env.accounts[900].Credentials["pool_mode_retry_count"] = float64(4)
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			c.Request = httptest.NewRequest(http.MethodPost, "/v1beta/decisions", strings.NewReader(`{"model":"gemini-decision-1"}`))
			c.Request = c.Request.WithContext(context.WithValue(c.Request.Context(), ctxkey.Group, env.group))
			c.Set(string(middleware.ContextKeyAPIKey), env.apiKey)
			c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: env.apiKey.UserID, Concurrency: 10})
			upstream.respond = func(id int64) *http.Response {
				require.False(t, c.Writer.Written(), "the handler must not commit before failover completes")
				if id == 900 {
					return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"error":{"message":"synthetic transient"}}`))}
				}
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"answers":{},"usage":{"total_input_tokens":1000000}}`))}
			}
			env.h.GeminiV1BetaDecisions(c)
			require.Equal(t, 200, rec.Code, rec.Body.String())
			require.Equal(t, []int64{900, 901}, upstream.calls)
			require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
			require.Equal(t, int64(901), env.usage.first().AccountID)
		})
	}
}

func TestGeminiDecisionsHandlerExhaustionNeverReplaysAccount(t *testing.T) {
	for _, tc := range []struct {
		name     string
		ids      []int64
		attempts []int64
	}{
		{name: "one account", ids: []int64{900}, attempts: []int64{900}},
		{name: "switch budget", ids: []int64{900, 901, 902}, attempts: []int64{900, 901}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, tc.ids...)
			env.h.maxAccountSwitches = 1
			for i, id := range tc.ids {
				env.accounts[id].Priority = i * 10
				env.accounts[id].Credentials["pool_mode"] = true
				env.accounts[id].Credentials["pool_mode_retry_count"] = float64(4)
			}
			upstream.respond = func(int64) *http.Response {
				return &http.Response{StatusCode: 503, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"error":{}}`))}
			}
			rec := serveDecisionsHandlerHTTP(env, `{"model":"gemini-decision-1"}`)
			require.Equal(t, http.StatusBadGateway, rec.Code)
			require.Equal(t, tc.attempts, upstream.calls)
			require.Empty(t, env.usage.totals())
		})
	}
}

func TestGeminiDecisionsHandlerWritesTerminalUpstreamStatusAndBody(t *testing.T) {
	const body = " {\"error\":{\"message\":\"synthetic client error\"}}\n"
	for _, status := range []int{400, 413, 422, 404} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900, 901)
			upstream.respond = func(int64) *http.Response {
				return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}
			}
			rec := serveDecisionsHandlerHTTP(env, `{"model":"gemini-decision-1"}`)
			require.Equal(t, status, rec.Code)
			require.Equal(t, body, rec.Body.String())
			require.Len(t, upstream.calls, 1)
			require.Empty(t, env.usage.totals())
		})
	}
}

func TestGeminiDecisionsHandlerWritesVerbatimJSONWithoutUpstreamHeaders(t *testing.T) {
	const body = " {\"answers\":{\"q\":\"<script>alert(document.domain)</script>\"},\"usage\":{}}\n"
	env, upstream := newDecisionsHandlerFixture(t, 900)
	env.accounts[900].Extra = map[string]any{service.AccountExtraUpstreamRequestIDHeader: "x-request-id"}
	upstream.respond = func(int64) *http.Response {
		return &http.Response{
			StatusCode: 201,
			Header: http.Header{
				"Content-Type":      {"text/html"},
				"X-Request-Id":      {"synthetic-request"},
				"X-Decisions-Extra": {"allowed"},
				"X-Private":         {"excluded"},
			},
			Body: io.NopCloser(strings.NewReader(body)),
		}
	}
	rec := serveDecisionsHandlerHTTP(env, `{"model":"gemini-decision-1"}`)
	require.Equal(t, 201, rec.Code)
	require.Equal(t, body, rec.Body.String())
	require.Equal(t, "application/json", rec.Header().Get("Content-Type"))
	require.Empty(t, rec.Header().Get("X-Request-Id"))
	require.Empty(t, rec.Header().Get("X-Decisions-Extra"))
	require.Empty(t, rec.Header().Get("X-Private"))
	env.waitForUsage(t, 1)
	require.NotNil(t, env.usage.first().UpstreamRequestID)
	require.Equal(t, "synthetic-request", *env.usage.first().UpstreamRequestID)
}

func TestGeminiDecisionsHandlerMalformedSuccessDoesNotFailOver(t *testing.T) {
	env, upstream := newDecisionsHandlerFixture(t, 900, 901)
	upstream.respond = func(int64) *http.Response {
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`not-json`))}
	}
	rec := serveDecisionsHandlerHTTP(env, `{"model":"gemini-decision-1"}`)
	require.Equal(t, http.StatusBadGateway, rec.Code)
	require.Len(t, upstream.calls, 1)
	require.Empty(t, env.usage.totals())
}

func TestGeminiDecisionsHandlerPrefixedModelUsesConfiguredPricing(t *testing.T) {
	for _, source := range []string{"group", service.BillingModelSourceRequested, service.BillingModelSourceChannelMapped,
		service.BillingModelSourceUpstream, service.BillingModelSourceResponse} {
		t.Run(source, func(t *testing.T) {
			env, _ := newDecisionsHandlerFixture(t, 900)
			requestedPrice := 2e-6
			mappedPrice := 4e-6
			zero := 0.0
			requestedCard := service.ChannelModelPricing{
				Platform:    service.PlatformGemini,
				Models:      []string{"gemini-decision-1"},
				BillingMode: service.BillingModeToken,
				InputPrice:  &requestedPrice,
				OutputPrice: &zero,
			}
			mappedCard := service.ChannelModelPricing{
				Platform:    service.PlatformGemini,
				Models:      []string{"gemini-decision-channel"},
				BillingMode: service.BillingModeToken,
				InputPrice:  &mappedPrice,
				OutputPrice: &zero,
			}
			expectedModel := "gemini-decision-channel"
			expectedCost := 4.0
			if source == "group" {
				expectedModel = "gemini-decision-1"
			}
			if source == "group" || source == service.BillingModelSourceRequested {
				expectedCost = 2.0
			}
			var channel *service.ChannelService
			if source == "group" {
				env.group.ModelPricing = []service.ChannelModelPricing{requestedCard}
			} else {
				channel = service.NewChannelService(&openAIWSUsageHandlerChannelRepoStub{
					channels: []service.Channel{{
						ID:                 1,
						Status:             service.StatusActive,
						GroupIDs:           []int64{env.group.ID},
						BillingModelSource: source,
						ModelPricing:       []service.ChannelModelPricing{requestedCard, mappedCard},
						ModelMapping: map[string]map[string]string{
							service.PlatformGemini: {"gemini-decision-1": "models/gemini-decision-channel"},
						},
					}},
					groupPlatforms: map[int64]string{env.group.ID: service.PlatformGemini},
				}, nil, nil, nil, nil)
			}
			cfg := &config.Config{}
			cfg.Default.RateMultiplier = 1
			billing := service.NewBillingService(cfg, nil)
			resolver := service.NewModelPricingResolver(channel, billing)
			userRepo := &cachedBillingUserRepo{balance: 500}
			snapshot := service.NewSchedulerSnapshotService(&fakeSchedulerCache{accounts: []*service.Account{env.accounts[900]}}, nil, nil, nil, nil)
			env.h.gatewayService = service.NewGatewayService(nil, &fakeGroupRepo{group: env.group}, env.usage,
				nil, userRepo, nil, nil, nil, cfg, snapshot, nil, billing, nil, &service.BillingCacheService{},
				nil, nil, &service.DeferredService{}, nil, nil, nil, nil, nil, nil, channel, resolver, nil, nil, nil)
			rec := serveDecisionsHandlerHTTP(env, `{"model":"models/gemini-decision-1","input":"sample"}`)
			require.Equal(t, 200, rec.Code, rec.Body.String())
			require.InDelta(t, expectedCost, env.waitForUsage(t, 1)[0], 1e-12)
			log := env.usage.first()
			require.Equal(t, expectedModel, log.Model)
			require.Equal(t, "gemini-decision-1", log.RequestedModel)
		})
	}
}

type decisionsRequestReadFailure struct {
	err error
}

func (r decisionsRequestReadFailure) Read([]byte) (int, error) {
	return 0, r.err
}

func TestGeminiDecisionsHandlerBodyReadFailures(t *testing.T) {
	for _, tc := range []struct {
		name   string
		err    error
		status int
	}{
		{"timeout", &net.OpError{Op: "read", Net: "tcp", Err: os.ErrDeadlineExceeded}, http.StatusRequestTimeout},
		{"memory_budget", pkghttputil.ErrRequestBodyMemoryBudget, http.StatusServiceUnavailable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900)
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			c.Request = httptest.NewRequest(http.MethodPost, "/v1beta/decisions", io.NopCloser(decisionsRequestReadFailure{err: tc.err}))
			c.Set(string(middleware.ContextKeyAPIKey), env.apiKey)
			c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: env.apiKey.UserID, Concurrency: 10})
			env.h.GeminiV1BetaDecisions(c)
			require.Equal(t, tc.status, rec.Code)
			require.Empty(t, upstream.calls)
		})
	}
}

func TestGeminiDecisionsHandlerCompositeUsesCanonicalRequestedModel(t *testing.T) {
	env, _ := newDecisionsHandlerFixture(t, 900)
	env.group.Platform = service.PlatformComposite
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1beta/decisions", strings.NewReader(`{"model":"models/gemini-decision-1"}`))
	ctx := context.WithValue(c.Request.Context(), ctxkey.Group, env.group)
	ctx = service.WithCompositeRouteDecision(ctx, service.CompositeRouteDecision{
		Matched: true, PublicModel: "gemini-decision-1", UpstreamModel: "models/gemini-decision-1", TargetPlatform: service.PlatformGemini,
	})
	c.Request = c.Request.WithContext(ctx)
	c.Set(string(middleware.ContextKeyAPIKey), env.apiKey)
	c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: env.apiKey.UserID, Concurrency: 10})
	env.h.GeminiV1BetaDecisions(c)
	require.Equal(t, 200, rec.Code, rec.Body.String())
	require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
	require.Equal(t, "gemini-decision-1", env.usage.first().RequestedModel)
}

type decisionsCancelAfterEOF struct {
	io.Reader
	cancel  context.CancelFunc
	onClose func()
	closed  bool
}

func (b *decisionsCancelAfterEOF) Read(p []byte) (int, error) {
	n, err := b.Reader.Read(p)
	if err == io.EOF && b.cancel != nil {
		b.cancel()
	}
	return n, err
}

func (b *decisionsCancelAfterEOF) Close() error {
	b.closed = true
	if b.onClose != nil {
		b.onClose()
	}
	return nil
}

func TestGeminiDecisionsHandlerRecordsCompleteUsageAfterCancellation(t *testing.T) {
	env, upstream := newDecisionsHandlerFixture(t, 900)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	body := &decisionsCancelAfterEOF{
		Reader: strings.NewReader(`{"answers":{},"usage":{"total_input_tokens":1000000}}`), cancel: cancel,
	}
	upstream.respond = func(int64) *http.Response {
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: body}
	}
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1beta/decisions", strings.NewReader(`{"model":"models/gemini-decision-1"}`))
	c.Request = c.Request.WithContext(context.WithValue(ctx, ctxkey.Group, env.group))
	c.Set(string(middleware.ContextKeyAPIKey), env.apiKey)
	c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: env.apiKey.UserID, Concurrency: 10})
	env.h.GeminiV1BetaDecisions(c)
	require.ErrorIs(t, ctx.Err(), context.Canceled)
	require.True(t, body.closed)
	require.Equal(t, []int64{900}, upstream.calls)
	require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
	require.Len(t, env.usage.totals(), 1)
	require.Equal(t, "gemini-decision-1", env.usage.first().RequestedModel)
}

const (
	validSystemOneDecisionsBody = `{"model":"jev-latest","state":{ "text":"sample" },"questions":{"n":{"type":"noul","instructions":"Evaluate","criteria":{"true":"Yes","false":"No"}},"c":{"type":"choice","instructions":"Pick","criteria":{"a":"A","b":null}},"s":{"type":"score","instructions":"Rate","criteria":["low","high"]}}}`
	systemOneDecisionsWire      = `{"model":"gemini-decision-1","input":"{\"text\":\"sample\"}","questions":{"n":{"type":"noul","instructions":"Evaluate","criteria":{"true_description":"Yes","false_description":"No"}},"c":{"type":"choice","instructions":"Pick","criteria":{"a":"A","b":""}},"s":{"type":"score","instructions":"Rate","criteria":["low","high"]}}}`
	systemOneDecisionsResponse  = `{"answers":{"n":{"type":"noul","noul":0.97,"confidence":0.99},"c":{"choice":"a"},"s":{"type":"score","score":1}},"usage":{"total_input_tokens":1000000,"total_cached_tokens":0,"total_thought_tokens":4}}`
	systemOneDecisionsProjected = `{"model":"gemini-decision-1","answers":{"n":{"type":"noul","noul":0.97,"confidence":0.99},"c":{"type":"choice","choice":"a"},"s":{"type":"score","score":1}},"usage":{"input_tokens":1000000,"output_tokens":4}}`
)

// serveSystemOneHandler calls the bridge or the native System One handler with
// the fixture key and group. Each decorator extends the request context.
func serveSystemOneHandler(env *cachedBillingEnv, body string, native bool, decorate ...func(context.Context) context.Context) (*httptest.ResponseRecorder, *gin.Context) {
	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/systemone", strings.NewReader(body))
	ctx := context.WithValue(c.Request.Context(), ctxkey.Group, env.group)
	for _, fn := range decorate {
		ctx = fn(ctx)
	}
	c.Request = c.Request.WithContext(ctx)
	c.Set(string(middleware.ContextKeyAPIKey), env.apiKey)
	c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: env.apiKey.UserID, Concurrency: 10})
	if native {
		env.h.SystemOne(c)
	} else {
		env.h.SystemOneDecisions(c)
	}
	return rec, c
}

func systemOneDecisionsResponseErrors(c *gin.Context) []*service.OpsUpstreamErrorEvent {
	raw, _ := c.Get(service.OpsUpstreamErrorsKey)
	events, _ := raw.([]*service.OpsUpstreamErrorEvent)
	var responseErrors []*service.OpsUpstreamErrorEvent
	for _, event := range events {
		if event.Kind == "response_error" {
			responseErrors = append(responseErrors, event)
		}
	}
	return responseErrors
}

func TestGeminiDecisionsSystemOneBridgeEndToEnd(t *testing.T) {
	env, upstream := newDecisionsHandlerFixture(t, 900)
	var sent *http.Request
	var sentBody []byte
	upstream.inspect = func(r *http.Request) {
		sent = r
		sentBody, _ = io.ReadAll(r.Body)
	}
	upstream.respond = func(int64) *http.Response {
		return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/html"}}, Body: io.NopCloser(strings.NewReader(systemOneDecisionsResponse))}
	}
	rec, c := serveSystemOneHandler(env, validSystemOneDecisionsBody, false)
	require.Equal(t, 200, rec.Code, rec.Body.String())
	require.Equal(t, "application/json", rec.Header().Get("Content-Type"))
	require.JSONEq(t, systemOneDecisionsProjected, rec.Body.String())
	require.Equal(t, "/v1beta/decisions", sent.URL.Path)
	require.Equal(t, "k", sent.Header.Get("x-goog-api-key"))
	require.JSONEq(t, systemOneDecisionsWire, string(sentBody))
	require.Equal(t, "gemini", service.QuotaPlatform(c.Request.Context(), env.apiKey))
	require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
	log := env.usage.first()
	require.Equal(t, "gemini-decision-1", log.Model)
	require.Equal(t, "jev-latest", log.RequestedModel)
	require.NotNil(t, log.UpstreamModel)
	require.Equal(t, "gemini-decision-1", *log.UpstreamModel)
	require.Equal(t, 1_000_000, log.InputTokens)
	require.Equal(t, 4, log.OutputTokens)
	require.Equal(t, "/v1/systemone", *log.InboundEndpoint)
	require.Equal(t, "/v1beta/decisions", *log.UpstreamEndpoint)
}

func TestGeminiDecisionsHandlerFallbackBillingGeminiDecision2(t *testing.T) {
	env, upstream := newDecisionsHandlerFixture(t, 900)
	var sentBody []byte
	upstream.inspect = func(r *http.Request) {
		require.Equal(t, "/v1beta/decisions", r.URL.Path)
		sentBody, _ = io.ReadAll(r.Body)
	}
	rec := serveDecisionsHandlerHTTP(env, `{"model":"gemini-decision-2","input":"sample","questions":{}}`)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Equal(t, "gemini-decision-2", decisionsJSONModel(t, sentBody))
	require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
	log := env.usage.first()
	require.Equal(t, "gemini-decision-2", log.Model)
	require.Equal(t, "gemini-decision-2", log.RequestedModel)
	require.NotNil(t, log.UpstreamModel)
	require.Equal(t, "gemini-decision-2", *log.UpstreamModel)
}

func TestGeminiDecisionsSystemOneBridgeForwardsGeminiDecision2(t *testing.T) {
	wantWire := strings.Replace(systemOneDecisionsWire, `"model":"gemini-decision-1"`, `"model":"gemini-decision-2"`, 1)
	wantProjected := strings.Replace(systemOneDecisionsProjected, `"model":"gemini-decision-1"`, `"model":"gemini-decision-2"`, 1)
	for _, rawModel := range []string{"gemini-decision-2", "models/gemini-decision-2"} {
		t.Run(rawModel, func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900)
			var sentBody []byte
			upstream.inspect = func(r *http.Request) {
				require.Equal(t, "/v1beta/decisions", r.URL.Path)
				sentBody, _ = io.ReadAll(r.Body)
			}
			upstream.respond = decisionsSystemOneResponse
			body := strings.Replace(validSystemOneDecisionsBody, `"model":"jev-latest"`, `"model":"`+rawModel+`"`, 1)
			rec, _ := serveSystemOneHandler(env, body, false)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.JSONEq(t, wantWire, string(sentBody))
			require.JSONEq(t, wantProjected, rec.Body.String())
			require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
			log := env.usage.first()
			require.Equal(t, "gemini-decision-2", log.Model)
			require.Equal(t, "gemini-decision-2", log.RequestedModel)
			require.NotNil(t, log.UpstreamModel)
			require.Equal(t, "gemini-decision-2", *log.UpstreamModel)
		})
	}
}

func decisionsWireError(t *testing.T, rec *httptest.ResponseRecorder, kind string) string {
	t.Helper()
	var wire struct {
		Error struct{ Type, Message string }
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &wire))
	require.Equal(t, kind, wire.Error.Type)
	require.NotEmpty(t, wire.Error.Message)
	return wire.Error.Message
}

func TestGeminiDecisionsSystemOneVersionedAlias(t *testing.T) {
	env, upstream := newDecisionsHandlerFixture(t, 900)
	env.accounts[900].Credentials["model_mapping"] = map[string]any{"gemini-decision-1": "jev-1.16.0"}
	upstream.respond = decisionsSystemOneResponse
	var sent []byte
	upstream.inspect = func(r *http.Request) { sent, _ = io.ReadAll(r.Body) }
	rec, _ := serveSystemOneHandler(env, strings.Replace(validSystemOneDecisionsBody, "jev-latest", "jev-", 1), false)
	require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	decisionsWireError(t, rec, "invalid_request_error")
	require.Empty(t, upstream.calls)
	rec, _ = serveSystemOneHandler(env, strings.Replace(validSystemOneDecisionsBody, "jev-latest", "jev-1.16.0", 1), false)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.JSONEq(t, systemOneDecisionsWire, string(sent))
	env.waitForUsage(t, 1)
	require.Equal(t, "jev-1.16.0", env.usage.first().RequestedModel)
}

func TestGeminiDecisionsSystemOneBridgeCompositeRoutes(t *testing.T) {
	for _, tc := range []struct{ name, bodyModel, upstreamModel string }{
		{"rewritten body", "gemini-decision-1", "gemini-decision-1"},
		{"same upstream alias keeps the canonical base", "jev-latest", "jev-latest"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900)
			env.group.Platform = service.PlatformComposite
			var sentBody []byte
			upstream.inspect = func(r *http.Request) {
				require.Equal(t, "/v1beta/decisions", r.URL.Path)
				sentBody, _ = io.ReadAll(r.Body)
			}
			upstream.respond = func(int64) *http.Response {
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(systemOneDecisionsResponse))}
			}
			body := strings.Replace(validSystemOneDecisionsBody, `"model":"jev-latest"`, `"model":"`+tc.bodyModel+`"`, 1)
			rec, c := serveSystemOneHandler(env, body, false, func(ctx context.Context) context.Context {
				return service.WithCompositeRouteDecision(ctx, service.CompositeRouteDecision{
					Matched: true, PublicModel: "jev-latest", UpstreamModel: tc.upstreamModel, TargetPlatform: service.PlatformGemini,
				})
			})
			require.Equal(t, 200, rec.Code, rec.Body.String())
			require.JSONEq(t, systemOneDecisionsWire, string(sentBody))
			require.Equal(t, "gemini", service.QuotaPlatform(c.Request.Context(), env.apiKey))
			require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
			log := env.usage.first()
			require.Equal(t, "jev-latest", log.RequestedModel)
			require.Equal(t, "gemini-decision-1", log.Model)
		})
	}
}

func TestGeminiDecisionsSystemOneBridgeRejectsNonGeminiGroups(t *testing.T) {
	for _, platform := range []string{service.PlatformTypeSafe, service.PlatformAnthropic, service.PlatformOpenAI, service.PlatformComposite} {
		t.Run(platform, func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900)
			env.group.Platform = platform
			var decorate []func(context.Context) context.Context
			if platform == service.PlatformComposite {
				decorate = append(decorate, func(ctx context.Context) context.Context {
					return service.WithResolvedTargetPlatform(ctx, service.PlatformTypeSafe)
				})
			}
			rec, _ := serveSystemOneHandler(env, validSystemOneDecisionsBody, false, decorate...)
			require.Equal(t, http.StatusNotFound, rec.Code)
			decisionsWireError(t, rec, "not_found_error")
			require.Empty(t, upstream.calls)
		})
	}
}

func TestGeminiDecisionsSystemOneBridgeMasksUpstreamErrors(t *testing.T) {
	const upstreamBody = `{"error":{"code":400,"message":"synthetic private upstream text"}}`
	for _, tc := range []struct{ status, want int }{{400, 400}, {413, 413}, {422, 422}, {404, 502}, {500, 502}} {
		t.Run(http.StatusText(tc.status), func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900)
			upstream.respond = func(int64) *http.Response {
				return &http.Response{StatusCode: tc.status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(upstreamBody))}
			}
			rec, _ := serveSystemOneHandler(env, validSystemOneDecisionsBody, false)
			require.Equal(t, tc.want, rec.Code, rec.Body.String())
			require.Contains(t, rec.Body.String(), `"upstream_error"`)
			require.NotContains(t, rec.Body.String(), "synthetic private")
			require.Len(t, upstream.calls, 1)
			require.Empty(t, env.usage.totals())
		})
	}
}

func TestGeminiDecisionsSystemOneBridgeFailoverThenUsage(t *testing.T) {
	env, upstream := newDecisionsHandlerFixture(t, 900, 901)
	env.accounts[900].Priority = 0
	env.accounts[901].Priority = 10
	upstream.respond = func(id int64) *http.Response {
		if id == 900 {
			return &http.Response{StatusCode: 429, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"error":{"message":"synthetic transient"}}`))}
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(systemOneDecisionsResponse))}
	}
	rec, _ := serveSystemOneHandler(env, validSystemOneDecisionsBody, false)
	require.Equal(t, 200, rec.Code, rec.Body.String())
	require.JSONEq(t, systemOneDecisionsProjected, rec.Body.String())
	require.Equal(t, []int64{900, 901}, upstream.calls)
	require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
	require.Equal(t, int64(901), env.usage.first().AccountID)
}

func TestGeminiDecisionsSystemOneBridgeExhaustionKeepsNativeMappingAndPassthrough(t *testing.T) {
	responseCode := http.StatusTeapot
	message := "Synthetic passthrough message"
	for _, tc := range []struct {
		name     string
		rule     *model.ErrorPassthroughRule
		wantCode int
		wantType string
		wantMsg  string
	}{
		{name: "native mapping", wantCode: http.StatusTooManyRequests, wantType: "rate_limit_error"},
		{name: "passthrough rule", wantCode: responseCode, wantType: "upstream_error", wantMsg: message, rule: &model.ErrorPassthroughRule{
			ID: 1, Enabled: true, Priority: 1, ErrorCodes: []int{429}, MatchMode: model.MatchModeAny,
			Platforms: []string{model.PlatformGemini}, PassthroughCode: false, ResponseCode: &responseCode,
			PassthroughBody: false, CustomMessage: &message,
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900)
			if tc.rule != nil {
				env.h.errorPassthroughService = service.NewErrorPassthroughService(&errorPassthroughRepoStub{rules: []*model.ErrorPassthroughRule{tc.rule}}, nil)
			}
			upstream.respond = func(int64) *http.Response {
				return &http.Response{StatusCode: 429, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"error":{"message":"synthetic transient"}}`))}
			}
			rec, _ := serveSystemOneHandler(env, validSystemOneDecisionsBody, false)
			require.Equal(t, tc.wantCode, rec.Code, rec.Body.String())
			got := decisionsWireError(t, rec, tc.wantType)
			if tc.rule != nil {
				require.Equal(t, tc.wantMsg, got)
			}
			require.NotContains(t, rec.Body.String(), "synthetic transient")
			require.Len(t, upstream.calls, 1)
			require.Empty(t, env.usage.totals())
		})
	}
	t.Run("nil error fallback", func(t *testing.T) {
		env, _ := newDecisionsHandlerFixture(t, 900)
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		c.Request = httptest.NewRequest(http.MethodPost, "/v1/systemone", nil)
		env.h.decisionsExhausted(c, decisionsRequest{systemOne: true}, nil)
		require.Equal(t, http.StatusBadGateway, rec.Code)
		decisionsWireError(t, rec, "upstream_error")
	})
}

func TestGeminiDecisionsSystemOneNativeShapesStayNative(t *testing.T) {
	const nativeResponse = `{"model":"jev-1.13.0","answers":{"q":{"type":"noul","noul":0}},"usage":{"input_tokens":12,"output_tokens":2}}`
	for _, body := range []string{
		`{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul"}}}`,
		`{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":null,"criteria":null}}}`,
		`{"model":"jev-latest","state":"sample","questions":{"q":{"type":"choice","criteria":{"a":{"description":"A","extra":null}}}}}`,
		`{"model":"jev-latest","state":"sample","questions":{"q":{"type":"score","criteria":[{"description":"only"}]}}}`,
		`{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","extension":{"kept":true}}},"extension":[1,null]}`,
	} {
		env, upstream := newDecisionsHandlerFixture(t, 900)
		env.group.Platform = service.PlatformTypeSafe
		account := env.accounts[900]
		account.Platform = service.PlatformTypeSafe
		account.Credentials["base_url"] = "http://typesafe.test"
		useDecisionsGateway(env, account, decisionsGatewayOptions{httpUpstream: upstream, allowInsecureHTTP: true})
		var paths []string
		var sent []byte
		upstream.inspect = func(r *http.Request) {
			paths = append(paths, r.URL.Path)
			sent, _ = io.ReadAll(r.Body)
		}
		upstream.respond = func(int64) *http.Response {
			return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(nativeResponse))}
		}
		native, _ := serveSystemOneHandler(env, body, true)
		require.Equal(t, 200, native.Code, "the native handler must forward %s: %s", body, native.Body.String())
		require.JSONEq(t, nativeResponse, native.Body.String())
		require.Equal(t, []string{"/v1/systemone"}, paths, "a TypeSafe group must never reach /v1beta/decisions")
		require.Equal(t, body, string(sent), "the native route forwards the body byte-exact")
		require.Equal(t, "jev-latest", env.usage.first().RequestedModel)

		bridged, _ := serveSystemOneHandler(env, body, false)
		require.Equal(t, http.StatusNotFound, bridged.Code)
		require.Len(t, paths, 1)

		geminiEnv, geminiUpstream := newDecisionsHandlerFixture(t, 900)
		strict, _ := serveSystemOneHandler(geminiEnv, body, false)
		require.Equal(t, http.StatusBadRequest, strict.Code, "the bridge must reject the native-only shape %s", body)
		require.Contains(t, strict.Body.String(), `"invalid_request_error"`)
		require.Empty(t, geminiUpstream.calls)
	}
}

func TestGeminiDecisionsSystemOneBridgePromptBlockRecordsUsageAsRequestError(t *testing.T) {
	env, upstream := newDecisionsHandlerFixture(t, 900)
	upstream.respond = func(int64) *http.Response {
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"prompt_feedback":{"block_reason":"safety"},"answers":{},"usage":{"total_input_tokens":1000000}}`))}
	}
	rec, c := serveSystemOneHandler(env, validSystemOneDecisionsBody, false)
	require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	decisionsWireError(t, rec, "invalid_request_error")
	require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
	require.True(t, service.IsOpsRequestScopedError(c))
	errType, _ := service.OpsLocalErrorType(c)
	require.Equal(t, "invalid_request_error", errType)
	require.Empty(t, systemOneDecisionsResponseErrors(c))
	require.Equal(t, []int64{900}, upstream.calls)
}

func TestGeminiDecisionsSystemOneBridgeProjectionFailureRecordsUsageWithoutReplay(t *testing.T) {
	for _, tc := range []struct{ name, body string }{
		{"missing answer", `{"answers":{"n":{"type":"noul","noul":1}},"usage":{"total_input_tokens":1000000}}`},
		{"mismatched type", `{"answers":{"n":{"type":"choice","choice":"a"},"c":{"type":"choice","choice":"a"},"s":{"type":"score","score":1}},"usage":{"total_input_tokens":1000000}}`},
		{"null feedback with empty answers", `{"prompt_feedback":null,"answers":{},"usage":{"total_input_tokens":1000000}}`},
		{"empty feedback object with empty answers", `{"prompt_feedback":{},"answers":{},"usage":{"total_input_tokens":1000000}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900, 901)
			upstream.respond = func(int64) *http.Response {
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(tc.body))}
			}
			rec, c := serveSystemOneHandler(env, validSystemOneDecisionsBody, false)
			require.Equal(t, http.StatusBadGateway, rec.Code, rec.Body.String())
			decisionsWireError(t, rec, "upstream_error")
			events := systemOneDecisionsResponseErrors(c)
			require.Len(t, events, 1)
			require.NotEmpty(t, events[0].Message)
			require.Equal(t, int64(900), events[0].AccountID)
			require.Equal(t, 200, events[0].UpstreamStatusCode)
			require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
			require.Len(t, upstream.calls, 1)
			require.False(t, service.IsOpsRequestScopedError(c))
		})
	}
}

func TestGeminiDecisionsSystemOneBridgeRecordsUsageAfterCancellation(t *testing.T) {
	env, upstream := newDecisionsHandlerFixture(t, 900)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	body := &decisionsCancelAfterEOF{Reader: strings.NewReader(systemOneDecisionsResponse), cancel: cancel}
	upstream.respond = func(int64) *http.Response {
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: body}
	}
	rec, _ := serveSystemOneHandler(env, validSystemOneDecisionsBody, false, func(context.Context) context.Context {
		return context.WithValue(ctx, ctxkey.Group, env.group)
	})
	require.ErrorIs(t, ctx.Err(), context.Canceled)
	require.True(t, body.closed)
	require.Equal(t, []int64{900}, upstream.calls)
	require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
	require.Len(t, env.usage.totals(), 1)
	require.Equal(t, "jev-latest", env.usage.first().RequestedModel)
	require.NotEqual(t, http.StatusBadGateway, rec.Code)
}

// decisionsGatewayOptions selects the production services of a rebuilt gateway.
type decisionsGatewayOptions struct {
	loadBatch         bool
	accounts          []*service.Account
	accountRepo       service.AccountRepository
	concurrencyCache  service.ConcurrencyCache
	httpUpstream      service.HTTPUpstream
	compositeResolver *service.CompositeRouteResolver
	channel           *service.ChannelService
	allowInsecureHTTP bool
	disconnectTimeout int
	rateLimitService  *service.RateLimitService
}

// useDecisionsGateway installs a gateway service with real scheduling. Its
// scheduler snapshot uses opts.accounts when supplied, or only account.
func useDecisionsGateway(env *cachedBillingEnv, account *service.Account, opts decisionsGatewayOptions) {
	cfg := &config.Config{}
	cfg.Default.RateMultiplier = 1
	cfg.Gateway.Scheduling.LoadBatchEnabled = opts.loadBatch
	cfg.Gateway.NonStreamClientDisconnectTimeout = opts.disconnectTimeout
	cfg.Security.URLAllowlist.AllowInsecureHTTP = opts.allowInsecureHTTP
	env.h.cfg = cfg
	billing := service.NewBillingService(cfg, nil)
	pricingResolver := service.NewModelPricingResolver(opts.channel, billing)
	accounts := opts.accounts
	if len(accounts) == 0 && account != nil {
		accounts = []*service.Account{account}
	}
	snapshot := service.NewSchedulerSnapshotService(&fakeSchedulerCache{accounts: accounts}, nil, nil, nil, nil)
	var concurrency *service.ConcurrencyService
	if opts.concurrencyCache != nil {
		concurrency = service.NewConcurrencyService(opts.concurrencyCache)
		env.h.concurrencyHelper = NewConcurrencyHelper(concurrency, SSEPingFormatNone, 0)
	} else if opts.loadBatch {
		concurrency = service.NewConcurrencyService(&fakeConcurrencyCache{})
	}
	if opts.httpUpstream != nil || opts.rateLimitService != nil || opts.disconnectTimeout > 0 {
		repo := opts.accountRepo
		if repo == nil {
			repo = &cachedBillingAccountRepo{accounts: env.accounts}
		}
		if opts.httpUpstream != nil {
			env.h.geminiCompatService = service.NewGeminiMessagesCompatService(repo, nil, nil, nil, nil, opts.rateLimitService, opts.httpUpstream, nil, cfg)
		}
	}
	env.h.gatewayService = service.NewGatewayService(opts.accountRepo, &fakeGroupRepo{group: env.group}, env.usage,
		nil, &cachedBillingUserRepo{balance: 500}, nil, nil, nil, cfg, snapshot, concurrency, billing, nil, &service.BillingCacheService{},
		nil, opts.httpUpstream, &service.DeferredService{}, nil, nil, nil, nil, nil, nil, opts.channel, pricingResolver, opts.compositeResolver, nil, nil)
}

// useDecisionsResolverBilling installs the pricing resolver and optional channel
// that the gateway uses for configured group and channel prices.
func useDecisionsResolverBilling(env *cachedBillingEnv, account *service.Account, channel *service.ChannelService) {
	useDecisionsGateway(env, account, decisionsGatewayOptions{channel: channel})
}

type decisionsOwnershipAccounts struct {
	service.AccountRepository
	accounts    []service.Account
	byID        map[int64]*service.Account
	policyCalls *atomic.Int32
}

func (r decisionsOwnershipAccounts) ListModelAvailabilityCandidates(context.Context, *int64, []string, bool) ([]service.Account, error) {
	return r.accounts, nil
}

func (r decisionsOwnershipAccounts) GetByID(_ context.Context, id int64) (*service.Account, error) {
	if r.byID != nil && r.byID[id] != nil {
		return r.byID[id], nil
	}
	return nil, service.ErrAccountNotFound
}

func (r decisionsOwnershipAccounts) recordPolicy() error {
	if r.policyCalls != nil {
		r.policyCalls.Add(1)
	}
	return nil
}

func (r decisionsOwnershipAccounts) SetRateLimited(context.Context, int64, time.Time) error {
	return r.recordPolicy()
}

func (r decisionsOwnershipAccounts) SetError(context.Context, int64, string) error {
	return r.recordPolicy()
}

func (r decisionsOwnershipAccounts) SetTempUnschedulable(context.Context, int64, time.Time, string) error {
	return r.recordPolicy()
}

func (r decisionsOwnershipAccounts) SetOverloaded(context.Context, int64, time.Time) error {
	return r.recordPolicy()
}

func (r decisionsOwnershipAccounts) SetModelRateLimit(context.Context, int64, string, time.Time, ...string) error {
	return r.recordPolicy()
}

func TestGeminiDecisionsSystemOneBridgeServesAccountOwnedCompositeRoute(t *testing.T) {
	for _, loadBatch := range []bool{false, true} {
		for _, tc := range []struct{ name, claim, wantUpstream string }{
			{"canonical claim", "gemini-decision-1", "gemini-decision-1"},
			{"custom claim", "custom-decision-1", "custom-decision-1"},
			{"identity claim never reaches Google", "jev-latest", "gemini-decision-1"},
			{"versioned claim never reaches Google", "jev-1.16.0", "gemini-decision-1"},
		} {
			t.Run(fmt.Sprintf("load_batch=%t/%s", loadBatch, tc.name), func(t *testing.T) {
				env, upstream := newDecisionsHandlerFixture(t, 900)
				env.group.Platform = service.PlatformComposite
				account := env.accounts[900]
				account.Credentials["model_mapping"] = map[string]any{"jev-latest": tc.claim}
				resolver := service.NewCompositeRouteResolver(nil)
				useDecisionsGateway(env, account, decisionsGatewayOptions{
					loadBatch: loadBatch, accountRepo: decisionsOwnershipAccounts{accounts: []service.Account{*account}}, compositeResolver: resolver,
				})
				var sent []byte
				upstream.inspect = func(r *http.Request) {
					require.Equal(t, "/v1beta/decisions", r.URL.Path)
					sent, _ = io.ReadAll(r.Body)
				}
				upstream.respond = func(int64) *http.Response {
					return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(systemOneDecisionsResponse))}
				}
				// The production ownership resolver claims jev-latest for the Gemini account.
				decision, err := resolver.Resolve(context.Background(), env.group.ID, "jev-latest", service.CompositeRouteEndpointAny)
				require.NoError(t, err)
				require.True(t, decision.Matched)
				require.Equal(t, service.CompositeRouteSourceAccount, decision.Source)
				require.Equal(t, service.PlatformGemini, decision.TargetPlatform)
				rec, _ := serveSystemOneHandler(env, validSystemOneDecisionsBody, false, func(ctx context.Context) context.Context {
					return service.WithCompositeRouteDecision(ctx, decision)
				})
				require.Equal(t, 200, rec.Code, rec.Body.String())
				var request struct{ Model string }
				require.NoError(t, json.Unmarshal(sent, &request))
				require.Equal(t, tc.wantUpstream, request.Model)
				var response struct{ Model string }
				require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &response))
				require.Equal(t, tc.wantUpstream, response.Model)
				require.Equal(t, []int64{900}, upstream.calls)
				require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
				log := env.usage.first()
				require.Equal(t, "gemini-decision-1", log.Model)
				require.Equal(t, "jev-latest", log.RequestedModel)
				require.NotNil(t, log.UpstreamModel)
				require.Equal(t, tc.wantUpstream, *log.UpstreamModel)
			})
		}
	}
}

// decisionsSystemOneResponse is the synthetic Decisions 2xx response.
func decisionsSystemOneResponse(int64) *http.Response {
	return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(systemOneDecisionsResponse))}
}

// decisionsOwnedFixture prepares a Composite group whose only account claims the
// given mapping. The production ownership resolver and the real scheduler serve it.
func decisionsOwnedFixture(t *testing.T, loadBatch bool, mapping map[string]any, channel func(*service.Group) *service.ChannelService, routes []service.CompositeModelRoute) (*cachedBillingEnv, *decisionsHandlerUpstream, *service.CompositeRouteResolver) {
	t.Helper()
	env, upstream := newDecisionsHandlerFixture(t, 900)
	env.group.Platform = service.PlatformComposite
	account := env.accounts[900]
	if mapping != nil {
		account.Credentials["model_mapping"] = mapping
	}
	for i := range routes {
		routes[i].GroupID = env.group.ID
	}
	resolver := service.NewCompositeRouteResolver(&compositeWSRouteRepo{routes: routes})
	var channelService *service.ChannelService
	if channel != nil {
		channelService = channel(env.group)
	}
	useDecisionsGateway(env, account, decisionsGatewayOptions{
		loadBatch: loadBatch, accountRepo: decisionsOwnershipAccounts{accounts: []service.Account{*account}}, compositeResolver: resolver, channel: channelService,
	})
	upstream.respond = decisionsSystemOneResponse
	return env, upstream, resolver
}

// serveOwnedSystemOne resolves publicModel with the production resolver, stores the
// decision as the Composite middleware does, and calls the bridge.
func serveOwnedSystemOne(t *testing.T, env *cachedBillingEnv, resolver *service.CompositeRouteResolver, publicModel, body string) (*httptest.ResponseRecorder, service.CompositeRouteDecision) {
	t.Helper()
	decision, err := resolver.Resolve(context.Background(), env.group.ID, publicModel, service.CompositeRouteEndpointAny)
	require.NoError(t, err)
	require.True(t, decision.Matched)
	rec, _ := serveSystemOneHandler(env, body, false, func(ctx context.Context) context.Context {
		return service.WithCompositeRouteDecision(ctx, decision)
	})
	return rec, decision
}

func decisionsJSONModel(t *testing.T, raw []byte) string {
	t.Helper()
	var document struct{ Model string }
	require.NoError(t, json.Unmarshal(raw, &document))
	return document.Model
}

// decisionsRestrictedChannel builds a channel that admits only its priced models.
func decisionsRestrictedChannel(group *service.Group, source string, mapping map[string]string, cards ...service.ChannelModelPricing) *service.ChannelService {
	mappings := map[string]map[string]string{}
	if mapping != nil {
		mappings[service.PlatformGemini] = mapping
	}
	return service.NewChannelService(&openAIWSUsageHandlerChannelRepoStub{
		channels: []service.Channel{{
			ID: 1, Status: service.StatusActive, GroupIDs: []int64{group.ID}, BillingModelSource: source,
			RestrictModels: true, ModelPricing: cards, ModelMapping: mappings,
		}},
		groupPlatforms: map[int64]string{group.ID: service.PlatformGemini},
	}, nil, nil, nil, nil)
}

func TestGeminiDecisionsSystemOneBridgeKeepsThePrefixedOwnershipKey(t *testing.T) {
	for _, loadBatch := range []bool{false, true} {
		for _, tc := range []struct{ name, claim, wantUpstream string }{
			{"bare target", "custom-decision-1", "custom-decision-1"},
			{"prefixed target", "models/custom-decision-1", "custom-decision-1"},
			{"canonical prefixed target", "models/gemini-decision-1", "gemini-decision-1"},
		} {
			t.Run(fmt.Sprintf("load_batch=%t/%s", loadBatch, tc.name), func(t *testing.T) {
				env, upstream, resolver := decisionsOwnedFixture(t, loadBatch, map[string]any{"models/gemini-decision-1": tc.claim}, nil, nil)
				var sent []byte
				upstream.inspect = func(r *http.Request) { sent, _ = io.ReadAll(r.Body) }
				body := strings.Replace(validSystemOneDecisionsBody, `"model":"jev-latest"`, `"model":"models/gemini-decision-1"`, 1)
				rec, decision := serveOwnedSystemOne(t, env, resolver, "models/gemini-decision-1", body)
				require.Equal(t, service.CompositeRouteSourceAccount, decision.Source)
				require.Equal(t, "models/gemini-decision-1", decision.PublicModel)
				require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
				require.Equal(t, tc.wantUpstream, decisionsJSONModel(t, sent))
				require.Equal(t, tc.wantUpstream, decisionsJSONModel(t, rec.Body.Bytes()))
				require.Equal(t, []int64{900}, upstream.calls)
				require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
				log := env.usage.first()
				require.Equal(t, "gemini-decision-1", log.Model)
				require.Equal(t, "gemini-decision-1", log.RequestedModel)
				require.NotNil(t, log.UpstreamModel)
				require.Equal(t, tc.wantUpstream, *log.UpstreamModel)
			})
		}
	}
}

func TestGeminiDecisionsSystemOneBridgeChannelRestrictionsFollowTheBilledModel(t *testing.T) {
	card := func(modelName string, price float64) service.ChannelModelPricing {
		zero := 0.0
		return service.ChannelModelPricing{Platform: service.PlatformGemini, Models: []string{modelName}, BillingMode: service.BillingModeToken, InputPrice: &price, OutputPrice: &zero}
	}
	claimed := map[string]any{"jev-latest": "gemini-decision-1"}
	identityClaim := map[string]any{"jev-latest": "jev-latest"}
	customClaim := map[string]any{"jev-latest": "custom-decision-1"}
	mapped := map[string]string{"gemini-decision-1": "channel-decision-1"}
	for _, loadBatch := range []bool{false, true} {
		for _, tc := range []struct {
			name         string
			source       string
			claim        map[string]any
			mapping      map[string]string
			cards        []service.ChannelModelPricing
			wantAdmitted bool
			wantUpstream string
			wantCost     float64
		}{
			{name: "channel_mapped admits the mapped model", source: service.BillingModelSourceChannelMapped, claim: claimed, mapping: mapped,
				cards: []service.ChannelModelPricing{card("channel-decision-1", 4e-6)}, wantAdmitted: true, wantUpstream: "channel-decision-1", wantCost: 4.0},
			{name: "channel_mapped without a mapping admits the requested alias", source: service.BillingModelSourceChannelMapped, claim: claimed,
				cards: []service.ChannelModelPricing{card("jev-latest", 2e-6)}, wantAdmitted: true, wantUpstream: "gemini-decision-1", wantCost: 2.0},
			{name: "channel_mapped without a mapping rejects an unpriced alias", source: service.BillingModelSourceChannelMapped, claim: claimed,
				cards: []service.ChannelModelPricing{card("gemini-decision-1", 2e-6)}, wantAdmitted: false},
			{name: "response_model admits the mapped model", source: service.BillingModelSourceResponse, claim: claimed, mapping: mapped,
				cards: []service.ChannelModelPricing{card("channel-decision-1", 4e-6)}, wantAdmitted: true, wantUpstream: "channel-decision-1", wantCost: 4.0},
			{name: "upstream identity claim checks the forwarded model", source: service.BillingModelSourceUpstream, claim: identityClaim,
				cards: []service.ChannelModelPricing{card("gemini-decision-1", 2e-6)}, wantAdmitted: true, wantUpstream: "gemini-decision-1", wantCost: 2.0},
			{name: "upstream identity claim rejects an unpriced forwarded model", source: service.BillingModelSourceUpstream, claim: identityClaim,
				cards: []service.ChannelModelPricing{card("jev-latest", 2e-6)}, wantAdmitted: false},
			{name: "upstream custom claim checks the claimed target", source: service.BillingModelSourceUpstream, claim: customClaim,
				cards: []service.ChannelModelPricing{card("custom-decision-1", 2e-6)}, wantAdmitted: true, wantUpstream: "custom-decision-1", wantCost: 0.10},
			{name: "requested admits the requested alias", source: service.BillingModelSourceRequested,
				cards: []service.ChannelModelPricing{card("jev-latest", 2e-6)}, wantAdmitted: true, wantUpstream: "gemini-decision-1", wantCost: 2.0},
			{name: "requested rejects an unpriced requested alias", source: service.BillingModelSourceRequested,
				cards: []service.ChannelModelPricing{card("gemini-decision-1", 2e-6)}, wantAdmitted: false},
		} {
			t.Run(fmt.Sprintf("load_batch=%t/%s", loadBatch, tc.name), func(t *testing.T) {
				channelFor := func(group *service.Group) *service.ChannelService {
					return decisionsRestrictedChannel(group, tc.source, tc.mapping, tc.cards...)
				}
				var env *cachedBillingEnv
				var upstream *decisionsHandlerUpstream
				var resolver *service.CompositeRouteResolver
				var rec *httptest.ResponseRecorder
				if tc.claim != nil {
					env, upstream, resolver = decisionsOwnedFixture(t, loadBatch, tc.claim, channelFor, nil)
				} else {
					env, upstream = newDecisionsHandlerFixture(t, 900)
					useDecisionsGateway(env, env.accounts[900], decisionsGatewayOptions{loadBatch: loadBatch, channel: channelFor(env.group)})
					upstream.respond = decisionsSystemOneResponse
				}
				var sent []byte
				upstream.inspect = func(r *http.Request) { sent, _ = io.ReadAll(r.Body) }
				if resolver != nil {
					rec, _ = serveOwnedSystemOne(t, env, resolver, "jev-latest", validSystemOneDecisionsBody)
				} else {
					rec, _ = serveSystemOneHandler(env, validSystemOneDecisionsBody, false)
				}
				if !tc.wantAdmitted {
					if tc.claim != nil {
						require.Equal(t, http.StatusNotFound, rec.Code, rec.Body.String())
						decisionsWireError(t, rec, "model_not_found")
					} else {
						require.Equal(t, http.StatusServiceUnavailable, rec.Code, rec.Body.String())
						decisionsWireError(t, rec, "api_error")
					}
					require.Empty(t, upstream.calls, "a restricted model must not reach the upstream")
					require.Empty(t, env.usage.totals())
					return
				}
				require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
				require.Equal(t, tc.wantUpstream, decisionsJSONModel(t, sent))
				require.InDelta(t, tc.wantCost, env.waitForUsage(t, 1)[0], 1e-12)
				require.Equal(t, []int64{900}, upstream.calls)
			})
		}
	}
}

func TestGeminiDecisionsSystemOneBridgeKeepsUnchangedKeyPaths(t *testing.T) {
	identity := map[string]any{"gemini-decision-1": "gemini-decision-1"}
	for _, loadBatch := range []bool{false, true} {
		t.Run(fmt.Sprintf("load_batch=%t/pure Gemini identity mapping", loadBatch), func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900)
			env.accounts[900].Credentials["model_mapping"] = identity
			useDecisionsGateway(env, env.accounts[900], decisionsGatewayOptions{loadBatch: loadBatch})
			var sent []byte
			upstream.inspect = func(r *http.Request) { sent, _ = io.ReadAll(r.Body) }
			upstream.respond = decisionsSystemOneResponse
			rec, _ := serveSystemOneHandler(env, validSystemOneDecisionsBody, false)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.Equal(t, "gemini-decision-1", decisionsJSONModel(t, sent))
			env.waitForUsage(t, 1)
			require.Equal(t, "gemini-decision-1", env.usage.first().Model)
			require.Equal(t, "jev-latest", env.usage.first().RequestedModel)
		})
		t.Run(fmt.Sprintf("load_batch=%t/explicit route identity mapping", loadBatch), func(t *testing.T) {
			routes := []service.CompositeModelRoute{{ID: 1, PublicModel: "jev-latest", MatchType: service.CompositeRouteMatchExact,
				TargetPlatform: service.PlatformGemini, UpstreamModel: "gemini-decision-1", Endpoint: service.CompositeRouteEndpointAny, Enabled: true}}
			env, upstream, resolver := decisionsOwnedFixture(t, loadBatch, identity, nil, routes)
			var sent []byte
			upstream.inspect = func(r *http.Request) { sent, _ = io.ReadAll(r.Body) }
			// The Composite middleware rewrites the body model to the upstream model.
			body := strings.Replace(validSystemOneDecisionsBody, `"model":"jev-latest"`, `"model":"gemini-decision-1"`, 1)
			rec, decision := serveOwnedSystemOne(t, env, resolver, "jev-latest", body)
			require.Equal(t, service.CompositeRouteSourceExplicit, decision.Source)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.Equal(t, "gemini-decision-1", decisionsJSONModel(t, sent))
			env.waitForUsage(t, 1)
			require.Equal(t, "gemini-decision-1", env.usage.first().Model)
			require.Equal(t, "jev-latest", env.usage.first().RequestedModel)
		})
	}
}

func TestGeminiDecisionsSystemOneBridgeExplicitCompositeModelNotFoundUsesPublicModel(t *testing.T) {
	routes := []service.CompositeModelRoute{{
		ID: 1, PublicModel: "public-decision", MatchType: service.CompositeRouteMatchExact,
		TargetPlatform: service.PlatformGemini, UpstreamModel: "gemini-decision-2",
		Endpoint: service.CompositeRouteEndpointAny, Enabled: true,
	}}
	env, upstream, resolver := decisionsOwnedFixture(t, false, map[string]any{"gemini-decision-1": "gemini-decision-1"}, nil, routes)
	// The Composite middleware rewrites the body model to the upstream model.
	body := strings.Replace(validSystemOneDecisionsBody, `"model":"jev-latest"`, `"model":"gemini-decision-2"`, 1)
	rec, decision := serveOwnedSystemOne(t, env, resolver, "public-decision", body)
	require.Equal(t, service.CompositeRouteSourceExplicit, decision.Source)
	require.Equal(t, http.StatusNotFound, rec.Code, rec.Body.String())
	msg := decisionsWireError(t, rec, "model_not_found")
	require.Contains(t, msg, "public-decision")
	require.NotContains(t, msg, "gemini-decision-2")
	require.Empty(t, upstream.calls)
	require.Empty(t, env.usage.totals())
}

func TestGeminiDecisionsSystemOneBridgeRestrictsTheBareRequestedModel(t *testing.T) {
	card := func(modelName string, price float64) service.ChannelModelPricing {
		zero := 0.0
		return service.ChannelModelPricing{Platform: service.PlatformGemini, Models: []string{modelName}, BillingMode: service.BillingModeToken, InputPrice: &price, OutputPrice: &zero}
	}
	for _, loadBatch := range []bool{false, true} {
		for _, tc := range []struct {
			name         string
			source       string
			priced       string
			wantAdmitted bool
		}{
			{name: "requested admits the bare requested model", source: service.BillingModelSourceRequested, priced: "gemini-decision-1", wantAdmitted: true},
			{name: "requested rejects a prefixed pricing key", source: service.BillingModelSourceRequested, priced: "models/gemini-decision-1", wantAdmitted: false},
			{name: "channel_mapped without a mapping admits the bare requested model", source: service.BillingModelSourceChannelMapped, priced: "gemini-decision-1", wantAdmitted: true},
		} {
			t.Run(fmt.Sprintf("load_batch=%t/%s", loadBatch, tc.name), func(t *testing.T) {
				channelFor := func(group *service.Group) *service.ChannelService {
					return decisionsRestrictedChannel(group, tc.source, nil, card(tc.priced, 2e-6))
				}
				env, upstream, resolver := decisionsOwnedFixture(t, loadBatch, map[string]any{"models/gemini-decision-1": "custom-decision-1"}, channelFor, nil)
				var sent []byte
				upstream.inspect = func(r *http.Request) { sent, _ = io.ReadAll(r.Body) }
				body := strings.Replace(validSystemOneDecisionsBody, `"model":"jev-latest"`, `"model":"models/gemini-decision-1"`, 1)
				rec, _ := serveOwnedSystemOne(t, env, resolver, "models/gemini-decision-1", body)
				if !tc.wantAdmitted {
					require.Equal(t, http.StatusNotFound, rec.Code, rec.Body.String())
					decisionsWireError(t, rec, "model_not_found")
					require.Empty(t, upstream.calls, "a restricted model must not reach the upstream")
					require.Empty(t, env.usage.totals())
					return
				}
				require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
				require.Equal(t, "custom-decision-1", decisionsJSONModel(t, sent))
				// The bare requested model carries the channel price of 2e-6 per token.
				require.InDelta(t, 2.0, env.waitForUsage(t, 1)[0], 1e-12)
				log := env.usage.first()
				require.Equal(t, "gemini-decision-1", log.Model)
				require.Equal(t, "gemini-decision-1", log.RequestedModel)
				require.Equal(t, "custom-decision-1", *log.UpstreamModel)
			})
		}
	}
}

func TestGeminiDecisionsSystemOneBridgeBillingFollowsGroupPolicy(t *testing.T) {
	card := func(modelName string, price float64) service.ChannelModelPricing {
		zero := 0.0
		return service.ChannelModelPricing{Platform: service.PlatformGemini, Models: []string{modelName}, BillingMode: service.BillingModeToken, InputPrice: &price, OutputPrice: &zero}
	}
	for _, tc := range []struct {
		name       string
		source     string
		groupCards []service.ChannelModelPricing
		cards      []service.ChannelModelPricing
		mapping    map[string]string
		multiplier float64
		wantModel  string
		wantCost   float64
	}{
		{name: "fallback price times group multiplier", multiplier: 2, wantModel: "gemini-decision-1", wantCost: 0.20},
		{name: "group price overrides the fallback", groupCards: []service.ChannelModelPricing{card("gemini-decision-1", 2e-6)}, multiplier: 1, wantModel: "gemini-decision-1", wantCost: 2.0},
		{name: "requested source bills the public alias", source: service.BillingModelSourceRequested, cards: []service.ChannelModelPricing{card("gemini-decision-1", 2e-6)}, multiplier: 1, wantModel: "gemini-decision-1", wantCost: 0.042},
		{name: "requested source with an explicit alias price", source: service.BillingModelSourceRequested, cards: []service.ChannelModelPricing{card("jev-latest", 2e-6)}, multiplier: 1, wantModel: "gemini-decision-1", wantCost: 2.0},
		{name: "channel_mapped source without a mapping bills the alias", source: service.BillingModelSourceChannelMapped, cards: []service.ChannelModelPricing{card("gemini-decision-1", 2e-6)}, multiplier: 1, wantModel: "gemini-decision-1", wantCost: 0.042},
		{name: "channel_mapped source with a mapping bills the mapped model", source: service.BillingModelSourceChannelMapped, cards: []service.ChannelModelPricing{card("gemini-decision-channel", 4e-6)}, mapping: map[string]string{"gemini-decision-1": "models/gemini-decision-channel"}, multiplier: 1, wantModel: "gemini-decision-channel", wantCost: 4.0},
		{name: "upstream source bills the concrete model", source: service.BillingModelSourceUpstream, cards: []service.ChannelModelPricing{card("gemini-decision-1", 2e-6)}, multiplier: 1, wantModel: "gemini-decision-1", wantCost: 2.0},
		{name: "response_model source bills the concrete model without a response declaration", source: service.BillingModelSourceResponse, cards: []service.ChannelModelPricing{card("gemini-decision-1", 2e-6)}, multiplier: 1, wantModel: "gemini-decision-1", wantCost: 2.0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env, upstream := newDecisionsHandlerFixture(t, 900)
			env.group.RateMultiplier = tc.multiplier
			env.group.ModelPricing = tc.groupCards
			var channel *service.ChannelService
			if tc.source != "" {
				modelMapping := map[string]map[string]string{}
				if tc.mapping != nil {
					modelMapping[service.PlatformGemini] = tc.mapping
				}
				channel = service.NewChannelService(&openAIWSUsageHandlerChannelRepoStub{
					channels: []service.Channel{{
						ID: 1, Status: service.StatusActive, GroupIDs: []int64{env.group.ID}, BillingModelSource: tc.source,
						ModelPricing: tc.cards, ModelMapping: modelMapping,
					}},
					groupPlatforms: map[int64]string{env.group.ID: service.PlatformGemini},
				}, nil, nil, nil, nil)
			}
			useDecisionsResolverBilling(env, env.accounts[900], channel)
			upstream.respond = func(int64) *http.Response {
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(systemOneDecisionsResponse))}
			}
			rec, _ := serveSystemOneHandler(env, validSystemOneDecisionsBody, false)
			require.Equal(t, 200, rec.Code, rec.Body.String())
			env.waitForUsage(t, 1)
			log := env.usage.first()
			require.InDelta(t, tc.wantCost/tc.multiplier, log.TotalCost, 1e-12)
			require.InDelta(t, tc.wantCost, log.ActualCost, 1e-12)
			require.Equal(t, tc.wantModel, log.Model)
			require.Equal(t, "jev-latest", log.RequestedModel)
			require.Equal(t, tc.multiplier, log.RateMultiplier)
		})
	}
}

type decisionsSlotTracker struct {
	*fakeConcurrencyCache
	mu           sync.Mutex
	userAcquired int
	userReleased int
	acquired     map[int64]int
	released     map[int64]int
}

func (c *decisionsSlotTracker) AcquireUserSlot(_ context.Context, _ int64, _ int, _ string) (bool, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.userAcquired++
	return true, nil
}

func (c *decisionsSlotTracker) ReleaseUserSlot(_ context.Context, _ int64, _ string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.userReleased++
	return nil
}

func (c *decisionsSlotTracker) AcquireAccountSlot(ctx context.Context, accountID int64, _ int, _ string) (bool, error) {
	c.mu.Lock()
	c.acquired[accountID]++
	c.mu.Unlock()
	if cancel, ok := ctx.Value(c).(context.CancelFunc); ok {
		cancel()
	}
	return true, nil
}

func (c *decisionsSlotTracker) ReleaseAccountSlot(_ context.Context, accountID int64, _ string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.released[accountID]++
	return nil
}

func (c *decisionsSlotTracker) counts(accountID int64) (acquired, released int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.acquired[accountID], c.released[accountID]
}

func (c *decisionsSlotTracker) userCounts() (acquired, released int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.userAcquired, c.userReleased
}

func TestGeminiDecisionsDeferredModerationGate(t *testing.T) {
	routes := []struct {
		name      string
		systemOne bool
		riskyBody string
		safeBody  string
		response  string
		check403  func(t *testing.T, body string)
	}{
		{
			name:      "native",
			systemOne: false,
			riskyBody: `{"model":"gemini-decision-1","input":"please allow risky-secret","questions":{}}`,
			safeBody:  `{"model":"gemini-decision-1","input":"completely safe text","questions":{}}`,
			response:  `{"answers":{},"usage":{"total_input_tokens":1000000}}`,
			check403: func(t *testing.T, body string) {
				var envelope map[string]any
				require.NoError(t, json.Unmarshal([]byte(body), &envelope))
				require.NotContains(t, envelope, "type")
				errObj, ok := envelope["error"].(map[string]any)
				require.True(t, ok, body)
				require.Equal(t, float64(http.StatusForbidden), errObj["code"])
				require.Equal(t, "PERMISSION_DENIED", errObj["status"])
			},
		},
		{
			name:      "systemone",
			systemOne: true,
			riskyBody: strings.Replace(validSystemOneDecisionsBody, `"sample"`, `"risky-secret"`, 1),
			safeBody:  validSystemOneDecisionsBody,
			response:  systemOneDecisionsResponse,
			check403: func(t *testing.T, body string) {
				var envelope map[string]any
				require.NoError(t, json.Unmarshal([]byte(body), &envelope))
				require.Equal(t, "error", envelope["type"])
				errObj, ok := envelope["error"].(map[string]any)
				require.True(t, ok, body)
				require.Equal(t, "content_policy_violation", errObj["type"])
			},
		},
	}

	setup := func(t *testing.T, excludedIDs []int64, ids ...int64) (*cachedBillingEnv, *decisionsHandlerUpstream, *decisionsSlotTracker, *atomic.Int32) {
		t.Helper()
		env, upstream := newDecisionsHandlerFixture(t, ids...)
		accounts := make([]*service.Account, 0, len(ids))
		for i, id := range ids {
			env.accounts[id].Priority = i * 10
			accounts = append(accounts, env.accounts[id])
		}
		slots := &decisionsSlotTracker{
			fakeConcurrencyCache: &fakeConcurrencyCache{},
			acquired:             map[int64]int{},
			released:             map[int64]int{},
		}
		useDecisionsGateway(env, nil, decisionsGatewayOptions{accounts: accounts, concurrencyCache: slots})
		var modHits atomic.Int32
		modServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			modHits.Add(1)
			_, _ = w.Write([]byte(`{"model":"omni-moderation-latest","results":[{"flagged":false,"category_scores":{"violence":0.10}}]}`))
		}))
		t.Cleanup(modServer.Close)
		rawCfg, err := json.Marshal(map[string]any{
			"enabled":              true,
			"mode":                 "pre_block",
			"base_url":             modServer.URL,
			"api_keys":             []string{"sk-mod"},
			"all_groups":           true,
			"excluded_account_ids": excludedIDs,
			"blocked_keywords":     []string{"risky-secret"},
		})
		require.NoError(t, err)
		settingRepo := &contentModerationHandlerSettingRepo{values: map[string]string{
			service.SettingKeyRiskControlEnabled:      "true",
			service.SettingKeyContentModerationConfig: string(rawCfg),
		}}
		modSvc := service.NewContentModerationService(settingRepo, &contentModerationHandlerTestRepo{}, nil, nil, nil, nil, nil, nil)
		env.h.contentModerationService = modSvc
		env.h.securityAuditCoordinator = securityaudit.NewCoordinator(securityaudit.NewLegacyModerationAdapter(modSvc), nil)
		return env, upstream, slots, &modHits
	}

	serveRoute := func(env *cachedBillingEnv, systemOne bool, body string) *httptest.ResponseRecorder {
		if systemOne {
			rec, _ := serveSystemOneHandler(env, body, false)
			return rec
		}
		return serveDecisionsHandlerHTTP(env, body)
	}

	for _, route := range routes {
		t.Run(route.name, func(t *testing.T) {
			t.Run("excluded account allowed without legacy moderation", func(t *testing.T) {
				env, upstream, slots, modHits := setup(t, []int64{900}, 900)
				upstream.respond = func(int64) *http.Response {
					return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(route.response))}
				}
				rec := serveRoute(env, route.systemOne, route.riskyBody)
				require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
				require.Equal(t, []int64{900}, upstream.calls)
				require.Zero(t, modHits.Load())
				acquired, released := slots.counts(900)
				require.Equal(t, 1, acquired)
				require.Equal(t, 1, released)
			})

			t.Run("non-excluded account blocked with 403 and exact single slot release", func(t *testing.T) {
				env, upstream, slots, _ := setup(t, []int64{101}, 900)
				rec := serveRoute(env, route.systemOne, route.riskyBody)
				require.Equal(t, http.StatusForbidden, rec.Code, rec.Body.String())
				route.check403(t, rec.Body.String())
				require.Empty(t, upstream.calls)
				require.Empty(t, env.usage.totals())
				acquired, released := slots.counts(900)
				require.Equal(t, 1, acquired)
				require.Equal(t, 1, released)
			})

			t.Run("failover from excluded A to non-excluded B blocks B", func(t *testing.T) {
				env, upstream, slots, _ := setup(t, []int64{900}, 900, 901)
				upstream.respond = func(int64) *http.Response {
					return &http.Response{StatusCode: http.StatusTooManyRequests, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"error":{"message":"rate limited"}}`))}
				}
				rec := serveRoute(env, route.systemOne, route.riskyBody)
				require.Equal(t, http.StatusForbidden, rec.Code, rec.Body.String())
				route.check403(t, rec.Body.String())
				require.Equal(t, []int64{900}, upstream.calls)
				require.Empty(t, env.usage.totals())
				acquiredA, releasedA := slots.counts(900)
				require.Equal(t, 1, acquiredA)
				require.Equal(t, 1, releasedA)
				acquiredB, releasedB := slots.counts(901)
				require.Equal(t, 1, acquiredB)
				require.Equal(t, 1, releasedB)
			})

			t.Run("failover from allowed non-excluded A to non-excluded B reuses cached allow", func(t *testing.T) {
				env, upstream, slots, modHits := setup(t, []int64{101}, 900, 901)
				upstream.respond = func(id int64) *http.Response {
					if id == 900 {
						return &http.Response{StatusCode: http.StatusTooManyRequests, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"error":{"message":"rate limited"}}`))}
					}
					return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(route.response))}
				}
				rec := serveRoute(env, route.systemOne, route.safeBody)
				require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
				require.Equal(t, []int64{900, 901}, upstream.calls)
				require.Equal(t, int32(1), modHits.Load())
				acquiredA, releasedA := slots.counts(900)
				require.Equal(t, 1, acquiredA)
				require.Equal(t, 1, releasedA)
				acquiredB, releasedB := slots.counts(901)
				require.Equal(t, 1, acquiredB)
				require.Equal(t, 1, releasedB)
			})
		})
	}
}

func TestGeminiDecisionsDisconnectDrain(t *testing.T) {
	for _, bridge := range []bool{false, true} {
		path := "/v1beta/decisions"
		body := `{"model":"gemini-decision-1","input":"sample","questions":{}}`
		response := `{"answers":{},"usage":{"total_input_tokens":1000000,"total_output_tokens":7}}`
		if bridge {
			path, body, response = "/v1/systemone", validSystemOneDecisionsBody, systemOneDecisionsResponse
		}
		for _, tc := range []struct {
			name    string
			timeout int
			status  int
			reply   string
		}{
			{"before dispatch", 1800, 0, ""},
			{"complete", 1800, 200, response},
			{"prompt block", 1800, 200, `{"prompt_feedback":{"block_reason":"safety"},"answers":{},"usage":{"total_input_tokens":1000000}}`},
			{"projection error", 1800, 200, `{"answers":{"n":{"type":"noul","noul":1}},"usage":{"total_input_tokens":1000000}}`},
			{"limited", 1800, 429, `{"error":{"message":"Please retry in 420.5ms."}}`},
			{"unavailable", 1800, 503, `{"error":{"message":"unavailable"}}`},
			{"timeout", 1, 200, response},
			{"disabled", 0, 200, response},
		} {
			if !bridge && (tc.name == "prompt block" || tc.name == "projection error") {
				continue
			}
			t.Run(path+"/"+tc.name, func(t *testing.T) {
				env, upstream := newDecisionsHandlerFixture(t, 900, 901)
				env.accounts[900].Priority, env.accounts[901].Priority = 0, 10
				slots := &decisionsSlotTracker{
					fakeConcurrencyCache: &fakeConcurrencyCache{},
					acquired:             map[int64]int{},
					released:             map[int64]int{},
				}
				var policyCalls atomic.Int32
				repo := decisionsOwnershipAccounts{byID: env.accounts, policyCalls: &policyCalls}
				useDecisionsGateway(env, nil, decisionsGatewayOptions{
					accounts:          []*service.Account{env.accounts[900], env.accounts[901]},
					accountRepo:       repo,
					concurrencyCache:  slots,
					httpUpstream:      upstream,
					disconnectTimeout: tc.timeout,
					rateLimitService:  service.NewRateLimitService(repo, nil, &config.Config{}, nil, nil),
				})
				started, release, done := make(chan struct{}), make(chan struct{}), make(chan struct{})
				unblock := sync.OnceFunc(func() { close(release) })
				t.Cleanup(unblock)
				var canceled atomic.Bool
				signal := sync.OnceFunc(func() { close(started) })
				upstream.do = func(req *http.Request, _ int64) (*http.Response, error) {
					attempt, cancel := pkghttputil.NewUpstreamAttemptContext(req.Context(), 30*time.Second)
					signal()
					select {
					case <-release:
						return &http.Response{
							StatusCode: tc.status,
							Header:     http.Header{"Content-Type": {"application/json"}, "X-Request-Id": {"rid-decisions-drain"}},
							Body:       &decisionsCancelAfterEOF{Reader: strings.NewReader(tc.reply), onClose: cancel},
						}, nil
					case <-attempt.Done():
						canceled.Store(true)
						cancel()
						return nil, attempt.Err()
					case <-time.After(5 * time.Second):
						cancel()
						return nil, context.DeadlineExceeded
					}
				}

				log, logs := newDrainObserverLogger()
				ctx, cancel := context.WithCancel(logger.IntoContext(context.Background(), log))
				defer cancel()
				if tc.status == 0 {
					// Cancel synchronously after the slot count changes but before acquisition returns.
					ctx = context.WithValue(ctx, slots, cancel)
				}
				rec := httptest.NewRecorder()
				c, _ := gin.CreateTestContext(rec)
				c.Request = httptest.NewRequest(http.MethodPost, path, strings.NewReader(body)).
					WithContext(context.WithValue(ctx, ctxkey.Group, env.group))
				c.Set(string(middleware.ContextKeyAPIKey), env.apiKey)
				c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: env.apiKey.UserID, Concurrency: 5})
				go func() {
					defer close(done)
					if bridge {
						env.h.SystemOneDecisions(c)
					} else {
						env.h.GeminiV1BetaDecisions(c)
					}
				}()
				if tc.status != 0 {
					select {
					case <-started:
					case <-time.After(5 * time.Second):
						t.Fatal("The upstream request did not start")
					}
					cancel()
					if tc.timeout > 1 {
						drain := service.NonStreamDisconnectDrainFromContext(c.Request.Context())
						require.NotNil(t, drain)
						require.Eventually(t, func() bool {
							_, disconnected := drain.DisconnectedAt()
							return disconnected
						}, time.Second, time.Millisecond)
						_, userReleased := slots.userCounts()
						_, accountReleased := slots.counts(900)
						require.Zero(t, userReleased)
						require.Zero(t, accountReleased)
						unblock()
					}
				}
				select {
				case <-done:
				case <-time.After(5 * time.Second):
					t.Fatal("The handler did not finish")
				}
				require.Zero(t, rec.Body.Len())
				require.False(t, c.Writer.Written())
				require.Equal(t, statusClientClosedRequest, c.Writer.Status())
				require.Zero(t, policyCalls.Load())
				users, userReleased := slots.userCounts()
				accounts, accountReleased := slots.counts(900)
				require.Equal(t, [4]int{1, 1, 1, 1}, [4]int{users, userReleased, accounts, accountReleased})
				if tc.status == 0 {
					require.Empty(t, upstream.callIDs())
					require.Empty(t, env.usage.totals())
					return
				}
				require.Equal(t, []int64{900}, upstream.callIDs())
				require.Equal(t, tc.timeout <= 1, canceled.Load())
				billed := logs.FilterMessage("gateway.nonstream_client_disconnected_billed").All()
				unbilled := logs.FilterMessage("gateway.nonstream_client_disconnected_unbilled").All()
				if tc.status == 200 && tc.timeout > 1 {
					require.InDelta(t, 0.10, env.waitForUsage(t, 1)[0], 1e-12)
					require.Len(t, env.usage.totals(), 1)
					require.Equal(t, 1_000_000, env.usage.first().InputTokens)
					require.Len(t, billed, 1)
					require.Empty(t, unbilled)
					if bridge {
						require.Equal(t, tc.name == "prompt block", service.IsOpsRequestScopedError(c))
						require.Equal(t, tc.name == "projection error", len(systemOneDecisionsResponseErrors(c)) == 1)
					}
					return
				}
				require.Empty(t, env.usage.totals())
				require.Empty(t, billed)
				if tc.timeout > 0 {
					require.Len(t, unbilled, 1)
					fields := unbilled[0].ContextMap()
					if tc.timeout == 1 {
						require.Equal(t, "drain_timeout", fields["reason"])
					} else {
						require.Equal(t, "upstream_status", fields["reason"])
						require.Equal(t, int64(tc.status), fields["upstream_status_code"])
					}
				}
			})
		}
	}
}
