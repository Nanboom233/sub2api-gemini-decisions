//go:build unit

// sub2api-package: backend/internal/service
package service

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type decisionsTestUpstream struct {
	HTTPUpstream
	do func(*http.Request) (*http.Response, error)
}

func (u *decisionsTestUpstream) Do(r *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
	return u.do(r)
}

type decisionsTestBody struct {
	io.Reader
	closed     bool
	closeCalls int
}

func (b *decisionsTestBody) Close() error {
	b.closed = true
	b.closeCalls++
	return nil
}

type decisionsErrorReader struct{}

func (decisionsErrorReader) Read([]byte) (int, error) {
	return 0, errors.New("synthetic read failure")
}

type decisionsPolicyRepo struct {
	AccountRepository
	account       *Account
	config        *config.Config
	limits        *RateLimitService
	tempCalls     int
	modelCalls    int
	errorCalls    int
	rateCalls     int
	rateLimitedAt time.Time
}

func (r *decisionsPolicyRepo) GetByID(context.Context, int64) (*Account, error) {
	return r.account, nil
}

func (r *decisionsPolicyRepo) SetTempUnschedulable(context.Context, int64, time.Time, string) error {
	r.tempCalls++
	return nil
}

func (r *decisionsPolicyRepo) SetModelRateLimit(context.Context, int64, string, time.Time, ...string) error {
	r.modelCalls++
	return nil
}

func (r *decisionsPolicyRepo) SetError(context.Context, int64, string) error {
	r.errorCalls++
	return nil
}

func (r *decisionsPolicyRepo) SetRateLimited(_ context.Context, _ int64, resetAt time.Time) error {
	r.rateCalls++
	r.rateLimitedAt = resetAt
	return nil
}

func (r *decisionsPolicyRepo) SetOverloaded(context.Context, int64, time.Time) error {
	return nil
}

func decisionsServiceFixture(do func(*http.Request) (*http.Response, error)) (*GeminiMessagesCompatService, *Account, *gin.Context, *httptest.ResponseRecorder, *decisionsPolicyRepo) {
	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1beta/decisions", nil)
	cfg := &config.Config{Security: config.SecurityConfig{URLAllowlist: config.URLAllowlistConfig{AllowInsecureHTTP: true}}}
	proxyID := int64(17)
	account := &Account{ID: 7, Name: "Decisions test account", Platform: PlatformGemini, Type: AccountTypeAPIKey,
		ProxyID: &proxyID, Proxy: &Proxy{ID: proxyID, Name: "Decisions test proxy", Protocol: "http", Host: "proxy.example", Port: 8080},
		Credentials: map[string]any{"api_key": "synthetic-decisions-key", "base_url": "https://relay.example/prefix/"}}
	repo := &decisionsPolicyRepo{account: account, config: cfg}
	repo.limits = NewRateLimitService(repo, nil, cfg, nil, nil)
	svc := &GeminiMessagesCompatService{httpUpstream: &decisionsTestUpstream{do: do}, cfg: cfg, accountRepo: repo, rateLimitService: repo.limits}
	return svc, account, c, rec, repo
}

func TestGeminiDecisionsEligibility(t *testing.T) {
	for _, account := range []*Account{
		nil,
		{Platform: PlatformGemini, Type: AccountTypeOAuth},
		{Platform: PlatformGemini, Type: AccountTypeOAuth, Credentials: map[string]any{"oauth_type": "code_assist"}},
		{Platform: PlatformGemini, Type: AccountTypeServiceAccount},
		{Platform: PlatformGemini, Type: AccountTypeServiceAccount, Credentials: map[string]any{"auth_mode": "apikey"}},
		{Platform: PlatformAntigravity, Type: AccountTypeAPIKey},
	} {
		require.False(t, IsGeminiDecisionsAccount(account))
	}
	require.True(t, IsGeminiDecisionsAccount(&Account{Platform: PlatformGemini, Type: AccountTypeAPIKey}))
}

func TestGeminiDecisionsNativeURLHeadersMappingAndUsage(t *testing.T) {
	const response = " {\"answers\":{\"q\":{\"choice\":\"a\"}},\"usage\":{\"total_input_tokens\":100,\"total_cached_tokens\":20,\"total_output_tokens\":2,\"total_thought_tokens\":3},\"extension\":true}\n"
	responseBody := &decisionsTestBody{Reader: strings.NewReader(response)}
	var sent []byte
	svc, account, c, _, _ := decisionsServiceFixture(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, "/prefix/v1beta/decisions", r.URL.Path)
		require.Equal(t, "synthetic-decisions-key", r.Header.Get("x-goog-api-key"), "preserve the account credential")
		require.Equal(t, "application/json", r.Header.Get("Content-Type"))
		sent, _ = io.ReadAll(r.Body)
		return &http.Response{StatusCode: 201, Header: http.Header{"X-Goog-Request-Id": {"req-fixture"}}, Body: responseBody}, nil
	})
	account.Credentials["model_mapping"] = map[string]any{"gemini-decision-1": "models/mapped-decision"}
	// Native header overrides exclude Gemini accounts. This fixture checks credential preservation.
	account.Credentials["header_override_enabled"] = true
	account.Credentials["header_overrides"] = map[string]any{"x-goog-api-key": "should-not-override"}
	body := []byte(`{"model":"models/gemini-decision-1","input":{"model":"kept"},"questions":{},"extension":true}`)
	result, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "models/gemini-decision-1", body)
	require.NoError(t, err)
	require.True(t, responseBody.closed)
	require.JSONEq(t, `{"model":"mapped-decision","input":{"model":"kept"},"questions":{},"extension":true}`, string(sent))
	require.Equal(t, response, string(result.Body))
	require.Equal(t, 201, result.StatusCode)
	require.False(t, c.Writer.Written())
	require.Equal(t, "gemini-decision-1", result.Model)
	require.Equal(t, "mapped-decision", result.UpstreamModel)
	require.Equal(t, "req-fixture", result.RequestID)
	require.Equal(t, 80, result.Usage.InputTokens)
	require.Equal(t, 20, result.Usage.CacheReadInputTokens)
	require.Equal(t, 5, result.Usage.OutputTokens)
}

func TestGeminiDecisionsUnmappedRequestIsVerbatim(t *testing.T) {
	const body = " {\"model\":\"gemini-decision-1\", \"input\":\"hello\",\"extension\":7}\n"
	svc, account, c, _, _ := decisionsServiceFixture(func(r *http.Request) (*http.Response, error) {
		got, _ := io.ReadAll(r.Body)
		require.Equal(t, body, string(got))
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"answers":{},"usage":{}}`))}, nil
	})
	_, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(body))
	require.NoError(t, err)
}

func TestGeminiDecisionsClientErrorsNeverFailOver(t *testing.T) {
	for _, status := range []int{400, 413, 422} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			calls := 0
			b := &decisionsTestBody{Reader: strings.NewReader(`{"error":{"message":"synthetic client error"}}`)}
			svc, account, c, rec, repo := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
				calls++
				return &http.Response{StatusCode: status, Header: make(http.Header), Body: b}, nil
			})
			repo.config.Gateway.MaxSameAccountRetriesGemini = 3
			account.Credentials["temp_unschedulable_enabled"] = true
			account.Credentials["temp_unschedulable_rules"] = []any{map[string]any{
				"error_code": float64(status), "keywords": []any{"synthetic client error"},
				"duration_minutes": float64(10), "scope": "account",
			}}
			_, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
			require.Error(t, err)
			var failover *UpstreamFailoverError
			require.False(t, errors.As(err, &failover))
			var upstreamErr *GeminiDecisionsUpstreamError
			require.ErrorAs(t, err, &upstreamErr)
			require.Equal(t, status, upstreamErr.StatusCode)
			require.Equal(t, `{"error":{"message":"synthetic client error"}}`, string(upstreamErr.Body))
			require.False(t, c.Writer.Written())
			require.Zero(t, rec.Body.Len())
			require.Zero(t, repo.tempCalls)
			require.Zero(t, repo.modelCalls)
			require.Zero(t, repo.errorCalls)
			value, _ := c.Get(OpsUpstreamErrorsKey)
			events := value.([]*OpsUpstreamErrorEvent)
			require.Len(t, events, 1)
			require.Equal(t, "http_error", events[0].Kind)
			require.Equal(t, account.Name, events[0].AccountName)
			require.Equal(t, account.ProxyID, events[0].ProxyID)
			require.Equal(t, account.Proxy.Name, events[0].ProxyName)
			require.Equal(t, "synthetic client error", c.GetString(OpsUpstreamErrorMessageKey))
			require.Equal(t, 1, calls)
			require.True(t, b.closed)
		})
	}
}

func TestGeminiDecisionsOversizedClientErrorKeepsStatus(t *testing.T) {
	const prefix = `{"error":{"message":"synthetic oversized client error"},"padding":"`
	payload := prefix + strings.Repeat("x", 600*1024) + `"}`
	body := &decisionsTestBody{Reader: strings.NewReader(payload)}
	svc, account, c, rec, repo := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 400, Header: make(http.Header), Body: body}, nil
	})
	repo.config.Gateway.UpstreamResponseReadMaxBytes = 64
	_, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
	var upstreamErr *GeminiDecisionsUpstreamError
	require.ErrorAs(t, err, &upstreamErr)
	require.Equal(t, 400, upstreamErr.StatusCode)
	require.Len(t, upstreamErr.Body, int(gatewayUpstreamErrorBodyReadLimit))
	require.Equal(t, payload[:gatewayUpstreamErrorBodyReadLimit], string(upstreamErr.Body))
	require.Equal(t, 400, c.GetInt(OpsUpstreamStatusCodeKey))
	require.False(t, c.Writer.Written())
	require.Zero(t, rec.Body.Len())
	require.Equal(t, 1, body.closeCalls)
}

func TestGeminiDecisionsFailoverDoesNotWrite(t *testing.T) {
	for _, tc := range []struct {
		status     int
		unreadable bool
	}{
		{status: 429},
		{status: 500},
		{status: 503},
		{status: 503, unreadable: true},
	} {
		calls := 0
		body := &decisionsTestBody{Reader: strings.NewReader(`{"error":{"message":"synthetic transient"}}`)}
		if tc.unreadable {
			body.Reader = decisionsErrorReader{}
		}
		svc, account, c, rec, repo := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
			calls++
			return &http.Response{StatusCode: tc.status, Header: make(http.Header), Body: body}, nil
		})
		repo.config.Gateway.MaxSameAccountRetriesGemini = 4
		account.Credentials["pool_mode"] = true
		_, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
		var failover *UpstreamFailoverError
		require.ErrorAs(t, err, &failover)
		require.Equal(t, tc.status, failover.StatusCode)
		if tc.unreadable {
			require.Empty(t, failover.ResponseBody)
		} else {
			require.Equal(t, []byte(`{"error":{"message":"synthetic transient"}}`), failover.ResponseBody)
		}
		require.False(t, failover.RetryableOnSameAccount)
		require.Equal(t, 1, calls)
		require.True(t, body.closed)
		require.False(t, c.Writer.Written())
		require.Zero(t, rec.Body.Len())
		value, _ := c.Get(OpsUpstreamErrorsKey)
		events := value.([]*OpsUpstreamErrorEvent)
		require.Len(t, events, 1)
		require.Equal(t, "failover", events[0].Kind)
		require.Equal(t, account.Name, events[0].AccountName)
		require.Equal(t, account.ProxyID, events[0].ProxyID)
		require.Equal(t, account.Proxy.Name, events[0].ProxyName)
	}
}

func TestGeminiDecisionsAcceptedResponseNeverReplays(t *testing.T) {
	for _, tc := range []struct {
		name         string
		reader       io.Reader
		transportErr error
	}{
		{"malformed", strings.NewReader(`not-json`), nil},
		{"null", strings.NewReader(`null`), nil},
		{"array", strings.NewReader(`[]`), nil},
		{"malformed_usage", strings.NewReader(`{"usage":{"total_input_tokens":"bad"}}`), nil},
		{"read_error", decisionsErrorReader{}, nil},
		{"oversized", strings.NewReader(strings.Repeat("x", 65)), nil},
		{"response_and_error", strings.NewReader(`{"usage":{}}`), errors.New("synthetic transport failure")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			b := &decisionsTestBody{Reader: tc.reader}
			svc, account, c, _, repo := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
				calls++
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: b}, tc.transportErr
			})
			repo.config.Gateway.MaxSameAccountRetriesGemini = 4
			repo.config.Gateway.UpstreamResponseReadMaxBytes = 64
			_, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
			require.Error(t, err)
			var failover *UpstreamFailoverError
			require.False(t, errors.As(err, &failover))
			require.Equal(t, 1, calls)
			require.True(t, b.closed)
			require.False(t, c.Writer.Written())
			value, ok := c.Get(OpsUpstreamErrorsKey)
			require.True(t, ok)
			events := value.([]*OpsUpstreamErrorEvent)
			require.Len(t, events, 1)
			require.Equal(t, "response_error", events[0].Kind)
			require.NotEmpty(t, events[0].Message)
			require.Equal(t, account.ID, events[0].AccountID)
			require.Equal(t, account.Name, events[0].AccountName)
			require.Equal(t, account.ProxyID, events[0].ProxyID)
			require.Equal(t, account.Proxy.Name, events[0].ProxyName)
			require.Empty(t, events[0].Detail)
			require.Empty(t, events[0].UpstreamResponseBody)
		})
	}
}

func TestGeminiDecisionsPriceFallbackAndDynamicOverride(t *testing.T) {
	billing := NewBillingService(&config.Config{}, nil)
	require.Nil(t, billing.getFallbackPricing("models/gemini-decision-1"))
	require.Nil(t, billing.getFallbackPricing("models/gemini-decision-2"))
	require.Nil(t, billing.getFallbackPricing("gemini-decision-3"))
	for _, model := range []string{"gemini-decision-1", "gemini-decision-2"} {
		cost, err := billing.CalculateCost(model, UsageTokens{InputTokens: 800_000, CacheReadTokens: 200_000, OutputTokens: 500}, 1)
		require.NoError(t, err)
		require.InDelta(t, 0.10, cost.ActualCost, 1e-12)
		outputOnly, err := billing.CalculateCost(model, UsageTokens{OutputTokens: 1_000_000}, 1)
		require.NoError(t, err)
		require.Zero(t, outputOnly.ActualCost)
	}
	pricing := newStubPricingServiceFromJSON(t, `{"gemini-decision-1":{"input_cost_per_token":0.000002,"output_cost_per_token":0},"gemini-decision-2":{"input_cost_per_token":0.000005,"output_cost_per_token":0}}`)
	billing = NewBillingService(&config.Config{}, pricing)
	cost, err := billing.CalculateCost("gemini-decision-1", UsageTokens{InputTokens: 1_000_000}, 1)
	require.NoError(t, err)
	require.InDelta(t, 2.0, cost.ActualCost, 1e-12)
	cost, err = billing.CalculateCost("gemini-decision-2", UsageTokens{InputTokens: 1_000_000}, 1)
	require.NoError(t, err)
	require.InDelta(t, 5.0, cost.ActualCost, 1e-12)
	channelRepo := &mockChannelRepository{
		listAllFn: func(context.Context) ([]Channel, error) {
			return []Channel{{ID: 1, Status: StatusActive, GroupIDs: []int64{100}, ModelPricing: []ChannelModelPricing{{
				Platform: PlatformGemini, Models: []string{"gemini-decision-1"}, BillingMode: BillingModeToken,
				InputPrice: testPtrFloat64(3e-6), OutputPrice: testPtrFloat64(0),
			}}}}, nil
		},
		getGroupPlatformsFn: func(context.Context, []int64) (map[int64]string, error) {
			return map[int64]string{100: PlatformGemini}, nil
		},
	}
	resolver := NewModelPricingResolver(NewChannelService(channelRepo, nil, nil, nil, nil), billing)
	resolved := resolver.Resolve(context.Background(), PricingInput{Model: "gemini-decision-1", GroupID: groupIDPtr()})
	require.Equal(t, PricingSourceChannel, resolved.Source)
	require.InDelta(t, 3e-6, resolved.BasePricing.InputPricePerToken, 1e-12)
	group := &Group{ModelPricing: []ChannelModelPricing{{
		Models: []string{"gemini-decision-1"}, BillingMode: BillingModeToken,
		InputPrice: testPtrFloat64(4e-6), OutputPrice: testPtrFloat64(0),
	}}}
	resolved = resolver.Resolve(context.Background(), PricingInput{Model: "gemini-decision-1", GroupID: groupIDPtr(), Group: group})
	require.Equal(t, PricingSourceGroup, resolved.Source)
	require.InDelta(t, 4e-6, resolved.BasePricing.InputPricePerToken, 1e-12)
}

func TestGeminiDecisionsTerminalPolicySkipPreservesError(t *testing.T) {
	const body = `{"error":{"code":404,"message":"synthetic missing resource"}}`
	svc, account, c, _, _ := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 404, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}, nil
	})
	account.Credentials["custom_error_codes_enabled"] = true
	account.Credentials["custom_error_codes"] = []any{float64(429)}
	_, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
	var upstreamErr *GeminiDecisionsUpstreamError
	require.ErrorAs(t, err, &upstreamErr)
	require.Equal(t, 404, upstreamErr.StatusCode)
	require.Equal(t, body, string(upstreamErr.Body))
	require.False(t, c.Writer.Written())
	require.Equal(t, "synthetic missing resource", c.GetString(OpsUpstreamErrorMessageKey))
}

func TestGeminiDecisionsForbiddenBodyPreservesAccountPolicy(t *testing.T) {
	const body = `{"cloudflare_error":true,"error_code":1010,"error_name":"browser_signature_banned","detail":"synthetic edge block"}`
	svc, account, c, _, repo := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 403, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}, nil
	})
	_, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
	var failover *UpstreamFailoverError
	require.ErrorAs(t, err, &failover)
	require.Equal(t, []byte(body), failover.ResponseBody)
	require.Zero(t, repo.errorCalls)
	require.Zero(t, repo.tempCalls)
}

func TestGeminiDecisionsErrorsUseNativeAccountState(t *testing.T) {
	for _, status := range []int{401, 402, 403} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			svc, account, c, _, repo := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
				return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"error":{"message":"synthetic credential rejected"}}`))}, nil
			})
			_, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
			var failover *UpstreamFailoverError
			require.ErrorAs(t, err, &failover)
			require.Equal(t, 1, repo.errorCalls)
			require.False(t, c.Writer.Written())
		})
	}
}

type decisionsCanceledReader struct {
	cancel context.CancelFunc
}

func (r decisionsCanceledReader) Read([]byte) (int, error) {
	r.cancel()
	return 0, context.Canceled
}

func TestGeminiDecisionsUnreadableAcceptedCancellationRecordsError(t *testing.T) {
	for _, transport := range []bool{false, true} {
		name := "body_read"
		if transport {
			name = "transport_response"
		}
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			calls := 0
			body := &decisionsTestBody{Reader: decisionsCanceledReader{cancel: cancel}}
			svc, account, c, _, repo := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
				calls++
				resp := &http.Response{StatusCode: 200, Header: make(http.Header), Body: body}
				if transport {
					cancel()
					return resp, context.Canceled
				}
				return resp, nil
			})
			repo.config.Gateway.MaxSameAccountRetriesGemini = 4
			_, err := svc.ForwardDecisions(ctx, c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
			require.ErrorIs(t, err, context.Canceled)
			require.Equal(t, 1, calls)
			require.True(t, body.closed)
			value, ok := c.Get(OpsUpstreamErrorsKey)
			require.True(t, ok)
			events := value.([]*OpsUpstreamErrorEvent)
			require.Len(t, events, 1)
			require.Equal(t, "response_error", events[0].Kind)
			require.Empty(t, events[0].Detail)
			require.Empty(t, events[0].UpstreamResponseBody)
			require.False(t, c.Writer.Written())
		})
	}
}

func TestGeminiDecisionsTransportErrorKeepsClassificationWithoutRetry(t *testing.T) {
	for _, tc := range []struct {
		name     string
		err      error
		wantTemp int
	}{
		{"transient", io.EOF, 0},
		{"persistent", &net.DNSError{Err: "lookup", Name: "synthetic.invalid", IsNotFound: true}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			svc, account, c, _, repo := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
				calls++
				return nil, tc.err
			})
			repo.config.Gateway.MaxSameAccountRetriesGemini = 4
			_, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
			var failover *UpstreamFailoverError
			require.ErrorAs(t, err, &failover)
			require.Equal(t, 1, calls)
			require.Equal(t, http.StatusBadGateway, failover.StatusCode)
			require.Equal(t, tc.wantTemp, repo.tempCalls)
			require.NotEmpty(t, c.GetString(OpsUpstreamErrorMessageKey))
			events := c.MustGet(OpsUpstreamErrorsKey).([]*OpsUpstreamErrorEvent)
			require.Len(t, events, 1)
			require.Equal(t, "request_error", events[0].Kind)
			require.Zero(t, events[0].UpstreamStatusCode)
			require.False(t, c.Writer.Written())
		})
	}
}

func TestGeminiDecisionsModerationTextOnly(t *testing.T) {
	body := []byte(`{"model":"gemini-decision-1","input":[{"type":"text","text":"plain text <system-reminder>keep-me</system-reminder>"},{"type":"image","data":"secret-base64","uri":"https://media.example/secret"}],"questions":{"q":{"instructions":"Question","criteria":{"a":"Choice"}}}}`)
	input := ExtractContentModerationInput("gemini_decisions", body)
	fast, keywords := extractContentModerationInputFast("gemini_decisions", body, true, false)
	for _, text := range []string{input.Text, fast.Text, keywords} {
		require.Contains(t, text, "plain text")
		require.Contains(t, text, "<system-reminder>keep-me</system-reminder>")
		require.Contains(t, text, "Question")
		require.Contains(t, text, "Choice")
		require.NotContains(t, text, "secret")
	}
	require.Empty(t, input.Images)
	require.Empty(t, fast.Images)

	fastNoKW, noKeywords := extractContentModerationInputFast("gemini_decisions", body, false, false)
	require.Equal(t, fast.Text, fastNoKW.Text)
	require.Empty(t, noKeywords)
}

func TestGeminiDecisionsBridgeKeepsJevAliasesOffTheWire(t *testing.T) {
	ctx := WithCompositeRouteDecision(context.Background(), CompositeRouteDecision{
		Matched: true, Source: CompositeRouteSourceAccount, PublicModel: "jev-latest", TargetPlatform: PlatformGemini,
	})
	for _, key := range []string{"gemini-decision-1", "jev-latest"} {
		t.Run(key, func(t *testing.T) {
			account := &Account{Credentials: map[string]any{"model_mapping": map[string]any{key: " models/jev-1.16.0 "}}}
			require.Equal(t, "gemini-decision-1", resolveDecisionsUpstreamModel(ctx, account, "gemini-decision-1", false))
		})
	}
	require.Equal(t, "gemini-decision-1", resolveDecisionsUpstreamModel(ctx, &Account{}, "JEV-1.16.0", true))
}

func TestGeminiDecisionsNativeForwardKeepsTheAccountMappingTarget(t *testing.T) {
	var sent []byte
	svc, account, c, _, _ := decisionsServiceFixture(func(r *http.Request) (*http.Response, error) {
		sent, _ = io.ReadAll(r.Body)
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"answers":{},"usage":{"total_input_tokens":10}}`))}, nil
	})
	account.Credentials["model_mapping"] = map[string]any{"gemini-decision-1": "jev-latest"}
	result, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1","input":"x"}`))
	require.NoError(t, err)
	require.JSONEq(t, `{"model":"jev-latest","input":"x"}`, string(sent))
	require.Equal(t, "jev-latest", result.UpstreamModel)
}

func TestGeminiDecisionsSubsecond429Policy(t *testing.T) {
	const (
		subsecondBody  = `{"error":{"code":429,"message":"Resource exhausted. Please retry in 420.5ms."}}`
		structuredBody = `{"error":{"code":429,"message":"Resource exhausted. Please retry in 420.5ms.","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"30s"}]}}`
		dailyBody      = `{"error":{"code":429,"message":"You exceeded your current quota, requests per day limit. Please retry in 420.5ms."}}`
		zeroBody       = `{"error":{"code":429,"message":"Resource exhausted. Please retry in 0ms."}}`
		invalidBody    = `{"error":{"code":429,"message":"Resource exhausted without retry hint."}}`
	)

	for _, tc := range []struct {
		name, body  string
		relay       bool
		fallback    bool
		credentials map[string]any
		want        string
	}{
		{name: "official", body: subsecondBody, want: "subsecond"},
		{name: "structured", body: structuredBody, want: "structured"},
		{name: "daily", body: dailyBody, want: "daily"},
		{name: "zero disabled", body: zeroBody},
		{name: "invalid disabled", body: invalidBody},
		{name: "zero fallback", body: zeroBody, fallback: true, want: "fallback"},
		{name: "invalid fallback", body: invalidBody, fallback: true, want: "fallback"},
		{name: "relay", body: subsecondBody, relay: true},
		{name: "pool", body: subsecondBody, credentials: map[string]any{"pool_mode": true}},
		{name: "pool match", body: subsecondBody, want: "subsecond", credentials: map[string]any{
			"pool_mode": true, "custom_error_codes_enabled": true, "custom_error_codes": []any{float64(429)},
		}},
		{name: "custom mismatch", body: subsecondBody, fallback: true, credentials: map[string]any{
			"custom_error_codes_enabled": true, "custom_error_codes": []any{float64(500)},
		}},
		{name: "temporary rule", body: subsecondBody, want: "temporary", credentials: map[string]any{
			"temp_unschedulable_enabled": true,
			"temp_unschedulable_rules": []any{map[string]any{
				"error_code": float64(429), "keywords": []any{"Resource exhausted"},
				"duration_minutes": float64(10), "scope": "account",
			}},
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			svc, account, c, rec, repo := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
				calls++
				return &http.Response{StatusCode: http.StatusTooManyRequests, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(tc.body))}, nil
			})
			if !tc.relay {
				delete(account.Credentials, "base_url")
			}
			for key, value := range tc.credentials {
				account.Credentials[key] = value
			}
			settings := newMockSettingRepo()
			settings.data[SettingKeyRateLimit429CooldownSettings] = `{"enabled":false,"cooldown_seconds":7}`
			if tc.fallback {
				settings.data[SettingKeyRateLimit429CooldownSettings] = `{"enabled":true,"cooldown_seconds":7}`
			}
			repo.limits.SetSettingService(NewSettingService(settings, repo.config))
			before := time.Now()
			_, err := svc.ForwardDecisions(context.Background(), c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
			var failover *UpstreamFailoverError
			require.ErrorAs(t, err, &failover)
			require.Equal(t, 1, calls)
			require.False(t, c.Writer.Written())
			require.Zero(t, rec.Body.Len())
			if tc.want == "" || tc.want == "temporary" {
				require.Zero(t, repo.rateCalls)
				if tc.want == "temporary" {
					require.Equal(t, 1, repo.tempCalls)
				}
				return
			}
			require.Equal(t, 1, repo.rateCalls)
			switch tc.want {
			case "subsecond":
				require.Zero(t, repo.rateLimitedAt.Nanosecond())
				require.False(t, repo.rateLimitedAt.Before(before.Add(420*time.Millisecond)))
				require.LessOrEqual(t, repo.rateLimitedAt.Unix(), time.Now().Add(2*time.Second).Unix())
				value, _ := c.Get(OpsUpstreamErrorsKey)
				events := value.([]*OpsUpstreamErrorEvent)
				require.Len(t, events, 1)
				require.Equal(t, "failover", events[0].Kind)
			case "structured":
				require.GreaterOrEqual(t, repo.rateLimitedAt.Unix(), before.Add(29*time.Second).Unix())
			case "daily":
				loc, err := time.LoadLocation("America/Los_Angeles")
				require.NoError(t, err)
				local := before.In(loc)
				midnight := time.Date(local.Year(), local.Month(), local.Day(), 0, 0, 0, 0, loc)
				reset := midnight.Add(24 * time.Hour)
				if !reset.After(local) {
					reset = reset.Add(24 * time.Hour)
				}
				require.WithinDuration(t, reset, repo.rateLimitedAt, 2*time.Second)
			case "fallback":
				require.GreaterOrEqual(t, repo.rateLimitedAt.Unix(), before.Add(6*time.Second).Unix())
			}
		})
	}
}

func TestGeminiDecisionsCanceledBeforeDispatch(t *testing.T) {
	svc, account, c, _, _ := decisionsServiceFixture(func(*http.Request) (*http.Response, error) {
		t.Fatal("A canceled request reached the upstream")
		return nil, nil
	})
	ctx, cancel := context.WithCancel(context.Background())
	ctx, drain := WithNonStreamDisconnectDrain(ctx, time.Minute)
	defer drain.Stop()
	cancel()
	result, err := svc.ForwardDecisions(ctx, c, account, "gemini-decision-1", "gemini-decision-1", []byte(`{"model":"gemini-decision-1"}`))
	require.ErrorIs(t, err, context.Canceled)
	require.Nil(t, result)
	require.False(t, c.Writer.Written())
}
