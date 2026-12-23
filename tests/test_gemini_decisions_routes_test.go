//go:build unit

// sub2api-package: backend/internal/server/routes

package routes

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/handler"
	servermiddleware "github.com/Wei-Shaw/sub2api/internal/server/middleware"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type decisionsRouteKeys struct {
	service.APIKeyRepository
	key *service.APIKey
}

func (r decisionsRouteKeys) GetByKeyForAuth(_ context.Context, key string) (*service.APIKey, error) {
	if key != r.key.Key {
		return nil, service.ErrAPIKeyNotFound
	}
	clone := *r.key
	return &clone, nil
}

func (r decisionsRouteKeys) UpdateLastUsed(context.Context, int64, time.Time) error {
	return nil
}

func decisionsRouteAuth(group *service.Group) (*service.APIKeyService, *config.Config, string) {
	cfg := &config.Config{
		RunMode: config.RunModeSimple,
		Gateway: config.GatewayConfig{MaxBodySize: 1 << 20, TextMaxBodySize: 1 << 20},
	}
	key := &service.APIKey{
		ID: 41, UserID: 9, Key: "decisions-route-synthetic-key", Status: service.StatusActive,
		GroupID: &group.ID, Group: group,
		User: &service.User{ID: 9, Status: service.StatusActive, Role: service.RoleUser, Concurrency: 1},
	}
	keys := service.NewAPIKeyService(decisionsRouteKeys{key: key}, nil, nil, nil, nil, nil, cfg)
	return keys, cfg, key.Key
}

func TestGeminiDecisionsRegisteredRouteUsesGoogleAuthAndBodyAllowlist(t *testing.T) {
	gin.SetMode(gin.TestMode)
	group := &service.Group{
		ID: 7, Platform: service.PlatformGemini, Status: service.StatusActive, Hydrated: true,
		ModelAllowlist: service.GroupModelAllowlist{Enabled: true, Models: []string{"gemini-decision-1"}},
	}
	keys, cfg, key := decisionsRouteAuth(group)
	router := gin.New()
	RegisterGatewayRoutes(router, &handler.Handlers{
		Gateway: &handler.GatewayHandler{}, OpenAIGateway: &handler.OpenAIGatewayHandler{},
		AsyncImage: handler.NewAsyncImageHandler(nil, nil),
	}, servermiddleware.NewAPIKeyAuthMiddleware(keys, nil, cfg), keys, nil, nil, nil, nil, cfg)

	registered := false
	for _, route := range router.Routes() {
		if route.Method == http.MethodPost && route.Path == "/v1beta/decisions" {
			registered = true
		}
		require.NotEqual(t, "/antigravity/v1beta/decisions", route.Path)
	}
	require.True(t, registered)

	for _, tc := range []struct {
		name   string
		body   string
		key    string
		status int
	}{
		{name: "missing key", body: `{"model":"gemini-decision-1"}`, status: http.StatusUnauthorized},
		{name: "invalid key", body: `{"model":"gemini-decision-1"}`, key: "invalid-synthetic-key", status: http.StatusUnauthorized},
		{name: "body model rejected", body: `{"model":"denied-model","input":"text"}`, key: key, status: http.StatusNotFound},
		{name: "prefixed denied model rejected", body: `{"model":"models/denied-model"}`, key: key, status: http.StatusNotFound},
		{name: "valid auth reaches body validation", body: `{"model":`, key: key, status: http.StatusBadRequest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/v1beta/decisions", strings.NewReader(tc.body))
			req.Header.Set("Content-Type", "application/json")
			if tc.key != "" {
				req.Header.Set("x-goog-api-key", tc.key)
			}
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			require.Equal(t, tc.status, rec.Code, rec.Body.String())
			var response struct {
				Error struct {
					Code    int    `json:"code"`
					Message string `json:"message"`
				} `json:"error"`
			}
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &response))
			require.Equal(t, tc.status, response.Error.Code)
			require.NotEmpty(t, response.Error.Message)
		})
	}
}

func TestGeminiDecisionsCompositeBodyRoutePreservesPublicAllowlistAndBody(t *testing.T) {
	gin.SetMode(gin.TestMode)
	const body = ` { "model":"models/public-decision", "input":[{"type":"text","text":"classify"}],"questions":{},"opaque":9007199254740993 } `
	for _, allowed := range []bool{true, false} {
		t.Run(map[bool]string{true: "allowed public model", false: "upstream name cannot authorize public model"}[allowed], func(t *testing.T) {
			allow := "gemini-decision-1"
			if allowed {
				allow = "public-decision"
			}
			group := &service.Group{
				ID: 7, Platform: service.PlatformComposite, Status: service.StatusActive, Hydrated: true,
				ModelAllowlist: service.GroupModelAllowlist{Enabled: true, Models: []string{allow}},
			}
			keys, cfg, key := decisionsRouteAuth(group)
			resolver := service.NewCompositeRouteResolver(compositeRouteRepoStub{routes: []service.CompositeModelRoute{{
				ID: 1, GroupID: group.ID, PublicModel: "public-decision", MatchType: service.CompositeRouteMatchExact,
				TargetPlatform: service.PlatformGemini, UpstreamModel: "gemini-decision-1",
				Endpoint: service.CompositeRouteEndpointGemini, Enabled: true,
			}}})
			router := gin.New()
			router.Use(servermiddleware.APIKeyAuthWithSubscriptionGoogle(keys, nil, cfg))
			router.Use(servermiddleware.GroupModelAllowlist())
			router.Use(servermiddleware.RejectConflictingRequestFields())
			router.Use(compositeGeminiTargetPlatformMiddleware(resolver))
			called := false
			router.POST("/v1beta/decisions", func(c *gin.Context) {
				called = true
				platform, ok := service.ResolvedTargetPlatformFromContext(c.Request.Context())
				require.True(t, ok)
				require.Equal(t, service.PlatformGemini, platform)
				model, ok := service.ResolvedUpstreamModelFromContext(c.Request.Context())
				require.True(t, ok)
				require.Equal(t, "gemini-decision-1", model)
				actual, err := io.ReadAll(c.Request.Body)
				require.NoError(t, err)
				require.Equal(t, body, string(actual))
				c.Status(http.StatusNoContent)
			})
			req := httptest.NewRequest(http.MethodPost, "/v1beta/decisions", strings.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("x-goog-api-key", key)
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if allowed {
				require.Equal(t, http.StatusNoContent, rec.Code, rec.Body.String())
				require.True(t, called)
			} else {
				require.Equal(t, http.StatusNotFound, rec.Code, rec.Body.String())
				require.False(t, called)
			}
		})
	}
}

func TestGeminiDecisionsEndpointMetadata(t *testing.T) {
	require.Equal(t, "/v1beta/decisions", handler.NormalizeInboundEndpoint("/v1beta/decisions"))
	require.Equal(t, "/v1beta/decisions", handler.DeriveUpstreamEndpoint("/v1beta/decisions", "/v1beta/decisions", service.PlatformGemini))
	require.Equal(t, "/v1beta/models", handler.DeriveUpstreamEndpoint("/v1beta/models", "/v1beta/models/example:generateContent", service.PlatformGemini))
}

type systemOneObservation struct {
	*httptest.ResponseRecorder
	hits             []string
	platform, source string
	reason           servermiddleware.IngressRejectReason
	rejected         bool
}

func serveSystemOneRoute(t *testing.T, group *service.Group, accounts []service.Account, routes []service.CompositeModelRoute, body string) *systemOneObservation {
	t.Helper()
	result := &systemOneObservation{ResponseRecorder: httptest.NewRecorder()}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		result.hits = append(result.hits, r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1beta/decisions" {
			_, _ = io.WriteString(w, `{"answers":{"q":{"type":"noul","noul":0.9}},"usage":{"total_input_tokens":10,"total_cached_tokens":0,"total_output_tokens":0}}`)
			return
		}
		_, _ = io.WriteString(w, `{"model":"jev-latest","answers":{"q":{"type":"noul","noul":0.9}},"usage":{"input_tokens":10,"output_tokens":0}}`)
	}))
	t.Cleanup(server.Close)
	for i := range accounts {
		accounts[i].Credentials["base_url"] = server.URL
	}
	keys, cfg, key := decisionsRouteAuth(group)
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Default.RateMultiplier = 1
	repo := decisionsCompositeAccounts{accounts: accounts}
	resolver := service.NewCompositeRouteResolver(compositeRouteRepoStub{routes: routes})
	billingCache := service.NewBillingCacheService(nil, &decisionsBridgeUsers{balance: 500}, nil, nil, nil, nil, cfg, nil)
	t.Cleanup(billingCache.Stop)
	upstream := &decisionsBridgeHTTPUpstream{client: server.Client()}
	compat := service.NewGeminiMessagesCompatService(repo, nil, nil, nil, nil, nil, upstream, nil, cfg)
	gateway := service.NewGatewayService(repo, &keyBillingRouteGroupRepo{group: group}, &compatibleImagesUsage{}, nil, &decisionsBridgeUsers{balance: 500},
		nil, nil, nil, cfg, nil, nil, service.NewBillingService(cfg, nil), nil, &service.BillingCacheService{},
		nil, upstream, &service.DeferredService{}, nil, nil, nil, nil, nil, nil, nil, nil, resolver, nil, nil)
	gatewayHandler := handler.NewGatewayHandler(gateway, nil, compat, nil, nil, service.NewConcurrencyService(decisionsBridgeSlots{}),
		billingCache, nil, nil, nil, nil, nil, nil, cfg, nil)
	router := gin.New()
	router.Use(func(c *gin.Context) {
		c.Next()
		result.reason, result.rejected = servermiddleware.GetIngressRejectReason(c)
		result.platform, _ = service.ResolvedTargetPlatformFromContext(c.Request.Context())
		result.source, _ = service.CompositeRouteSourceFromContext(c.Request.Context())
	})
	RegisterGatewayRoutes(router, &handler.Handlers{
		Gateway: gatewayHandler, OpenAIGateway: &handler.OpenAIGatewayHandler{},
		AsyncImage: handler.NewAsyncImageHandler(nil, nil),
	}, servermiddleware.NewAPIKeyAuthMiddleware(keys, nil, cfg), keys, nil, nil, nil, resolver, cfg)
	req := httptest.NewRequest(http.MethodPost, "/v1/systemone", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+key)
	router.ServeHTTP(result.ResponseRecorder, req)
	return result
}

func systemOneRouteError(t *testing.T, rec *systemOneObservation, status int, kind string) string {
	t.Helper()
	require.Equal(t, status, rec.Code, rec.Body.String())
	require.Empty(t, rec.hits)
	var envelope struct {
		Error struct {
			Code, Type, Message string
		}
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &envelope))
	require.NotEmpty(t, envelope.Error.Message)
	require.Equal(t, kind, envelope.Error.Type)
	return envelope.Error.Code
}

func systemOneAccount(id int64, platform string, mapping map[string]any) service.Account {
	return service.Account{ID: id, Platform: platform, Type: service.AccountTypeAPIKey, Status: service.StatusActive, Schedulable: true,
		Concurrency: 5, Priority: 1, AccountGroups: []service.AccountGroup{{AccountID: id, GroupID: 7}},
		Credentials: map[string]any{"api_key": "synthetic-route-key", "model_mapping": mapping}}
}

func TestGeminiDecisionsSystemOneRouteKeepsTheNativeGateForOtherPlatforms(t *testing.T) {
	gin.SetMode(gin.TestMode)
	const body = `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`
	for _, platform := range []string{service.PlatformAnthropic, service.PlatformOpenAI, service.PlatformAntigravity} {
		t.Run(platform, func(t *testing.T) {
			rec := serveSystemOneRoute(t, &service.Group{ID: 7, Platform: platform, Status: service.StatusActive, Hydrated: true}, nil, nil, body)
			systemOneRouteError(t, rec, http.StatusNotFound, "not_found_error")
		})
	}
}

func TestGeminiDecisionsSystemOneRouteKeepsTheModelAllowlist(t *testing.T) {
	gin.SetMode(gin.TestMode)
	group := &service.Group{
		ID: 7, Platform: service.PlatformGemini, Status: service.StatusActive, Hydrated: true,
		ModelAllowlist: service.GroupModelAllowlist{Enabled: true, Models: []string{"gemini-decision-1"}},
	}
	const body = `{"model":"gemini-decision-1","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`
	accounts := []service.Account{systemOneAccount(902, service.PlatformGemini, nil)}
	blocked := serveSystemOneRoute(t, group, accounts, nil, strings.Replace(body, "gemini-decision-1", "jev-latest", 1))
	code := systemOneRouteError(t, blocked, http.StatusNotFound, "invalid_request_error")
	require.Equal(t, "model_not_found", code)
	require.True(t, blocked.rejected)
	require.Equal(t, servermiddleware.IngressRejectModelNotAllowed, blocked.reason)
	invalid := serveSystemOneRoute(t, group, accounts, nil, `{"model":"gemini-decision-1","state":"sample","questions":{},"assets":[]}`)
	systemOneRouteError(t, invalid, http.StatusBadRequest, "invalid_request_error")
	require.False(t, invalid.rejected)
	valid := serveSystemOneRoute(t, group, accounts, nil, body)
	require.Equal(t, http.StatusOK, valid.Code, valid.Body.String())
	require.Equal(t, []string{"/v1beta/decisions"}, valid.hits)
}

func TestGeminiDecisionsSystemOneRouteRejectsDuplicateKeysBeforeDispatch(t *testing.T) {
	gin.SetMode(gin.TestMode)
	group := &service.Group{ID: 7, Platform: service.PlatformGemini, Status: service.StatusActive, Hydrated: true}
	for field, body := range map[string]string{
		"model":                    `{"model":"jev-latest","model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"x"}}}`,
		"questions.q.type":         `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","type":"noul","instructions":"x"}}}`,
		"questions.q":              `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"x"},"q":{"type":"noul","instructions":"x"}}}`,
		"questions.q.instructions": `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"a","instructions":"b"}}}`,
	} {
		rec := serveSystemOneRoute(t, group, nil, nil, body)
		systemOneRouteError(t, rec, http.StatusBadRequest, "invalid_request_error")
		require.True(t, rec.rejected, field)
		require.Equal(t, servermiddleware.IngressRejectConflictingRequestFields, rec.reason, field)
	}
}

func TestGeminiDecisionsSystemOneEndpointMetadata(t *testing.T) {
	require.Equal(t, "/v1/systemone", handler.NormalizeInboundEndpoint("/v1/systemone"))
	require.Equal(t, "/v1/systemone", handler.DeriveUpstreamEndpoint("/v1/systemone", "/v1/systemone", service.PlatformTypeSafe))
	require.Equal(t, "/v1beta/decisions", handler.DeriveUpstreamEndpoint("/v1/systemone", "/v1/systemone", service.PlatformGemini))
}

// decisionsBridgeAccounts lists one schedulable Gemini API-key account.
type decisionsBridgeAccounts struct {
	service.AccountRepository
	account service.Account
}

func (r decisionsBridgeAccounts) ListSchedulableByGroupIDAndPlatforms(context.Context, int64, []string) ([]service.Account, error) {
	return []service.Account{r.account}, nil
}

func (r decisionsBridgeAccounts) ListSchedulableByGroupIDAndPlatform(context.Context, int64, string) ([]service.Account, error) {
	return []service.Account{r.account}, nil
}

func (r decisionsBridgeAccounts) ListSchedulableByPlatform(context.Context, string) ([]service.Account, error) {
	return []service.Account{r.account}, nil
}

func (r decisionsBridgeAccounts) ListModelAvailabilityCandidates(context.Context, *int64, []string, bool) ([]service.Account, error) {
	return []service.Account{r.account}, nil
}

func (r decisionsBridgeAccounts) GetByID(context.Context, int64) (*service.Account, error) {
	account := r.account
	return &account, nil
}

// decisionsBridgeHTTPUpstream sends the forwarded request over real HTTP.
type decisionsBridgeHTTPUpstream struct {
	service.HTTPUpstream
	client *http.Client
}

func (u *decisionsBridgeHTTPUpstream) Do(req *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
	return u.client.Do(req)
}

// decisionsBridgeSlots grants every slot without a store.
type decisionsBridgeSlots struct {
	service.ConcurrencyCache
}

func (decisionsBridgeSlots) AcquireAccountSlot(context.Context, int64, int, string) (bool, error) {
	return true, nil
}

func (decisionsBridgeSlots) ReleaseAccountSlot(context.Context, int64, string) error { return nil }

func (decisionsBridgeSlots) AcquireUserSlot(context.Context, int64, int, string) (bool, error) {
	return true, nil
}

func (decisionsBridgeSlots) ReleaseUserSlot(context.Context, int64, string) error { return nil }

type decisionsBridgeUsers struct {
	service.UserRepository
	balance float64
}

func (r decisionsBridgeUsers) GetByID(_ context.Context, id int64) (*service.User, error) {
	return &service.User{ID: id, Balance: r.balance}, nil
}

func (decisionsBridgeUsers) DeductBalance(context.Context, int64, float64) error { return nil }

func TestGeminiDecisionsSystemOneRouteBridgesEndToEnd(t *testing.T) {
	gin.SetMode(gin.TestMode)
	var sent []byte
	var requests int
	upstreamServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		require.Equal(t, "/v1beta/decisions", r.URL.Path)
		require.Equal(t, "synthetic-route-upstream-key", r.Header.Get("x-goog-api-key"))
		sent, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"answers":{"n":{"type":"noul","noul":0.97,"confidence":0.99},"c":{"choice":"a"},"s":{"type":"score","score":1}},"usage":{"total_input_tokens":1000000,"total_cached_tokens":0,"total_thought_tokens":4}}`))
	}))
	t.Cleanup(upstreamServer.Close)

	group := &service.Group{ID: 7, Platform: service.PlatformGemini, Status: service.StatusActive, Hydrated: true, RateMultiplier: 1}
	keys, cfg, key := decisionsRouteAuth(group)
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Default.RateMultiplier = 1
	account := service.Account{
		ID: 900, Platform: service.PlatformGemini, Type: service.AccountTypeAPIKey, Status: service.StatusActive, Schedulable: true,
		Concurrency: 5, Priority: 1, AccountGroups: []service.AccountGroup{{AccountID: 900, GroupID: group.ID}},
		Credentials: map[string]any{"api_key": "synthetic-route-upstream-key", "base_url": upstreamServer.URL},
	}
	accounts := decisionsBridgeAccounts{account: account}
	usage := &compatibleImagesUsage{}
	billingCache := service.NewBillingCacheService(nil, &decisionsBridgeUsers{balance: 500}, nil, nil, nil, nil, cfg, nil)
	t.Cleanup(billingCache.Stop)
	upstream := &decisionsBridgeHTTPUpstream{client: upstreamServer.Client()}
	compat := service.NewGeminiMessagesCompatService(accounts, nil, nil, nil, nil, nil, upstream, nil, cfg)
	gateway := service.NewGatewayService(accounts, &keyBillingRouteGroupRepo{group: group}, usage, nil, &decisionsBridgeUsers{balance: 500},
		nil, nil, nil, cfg, nil, nil, service.NewBillingService(cfg, nil), nil, &service.BillingCacheService{},
		nil, upstream, &service.DeferredService{}, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil)
	gatewayHandler := handler.NewGatewayHandler(gateway, nil, compat, nil, nil, service.NewConcurrencyService(decisionsBridgeSlots{}),
		billingCache, nil, nil, nil, nil, nil, nil, cfg, nil)
	router := gin.New()
	RegisterGatewayRoutes(router, &handler.Handlers{
		Gateway: gatewayHandler, OpenAIGateway: &handler.OpenAIGatewayHandler{},
		AsyncImage: handler.NewAsyncImageHandler(nil, nil),
	}, servermiddleware.NewAPIKeyAuthMiddleware(keys, nil, cfg), keys, nil, nil, nil, nil, cfg)

	req := httptest.NewRequest(http.MethodPost, "/v1/systemone", strings.NewReader(`{"model":"jev-latest","state":{ "text":"sample" },"questions":{"n":{"type":"noul","instructions":"Evaluate","criteria":{"true":"Yes","false":"No"}},"c":{"type":"choice","instructions":"Pick","criteria":{"a":"A","b":null}},"s":{"type":"score","instructions":"Rate","criteria":["low","high"]}}}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+key)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Equal(t, "application/json", rec.Header().Get("Content-Type"))
	require.JSONEq(t, `{"model":"gemini-decision-1","answers":{"n":{"type":"noul","noul":0.97,"confidence":0.99},"c":{"type":"choice","choice":"a"},"s":{"type":"score","score":1}},"usage":{"input_tokens":1000000,"output_tokens":4}}`, rec.Body.String())
	require.JSONEq(t, `{"model":"gemini-decision-1","input":"{\"text\":\"sample\"}","questions":{"n":{"type":"noul","instructions":"Evaluate","criteria":{"true_description":"Yes","false_description":"No"}},"c":{"type":"choice","instructions":"Pick","criteria":{"a":"A","b":""}},"s":{"type":"score","instructions":"Rate","criteria":["low","high"]}}}`, string(sent))
	require.Equal(t, 1, requests)
	require.Len(t, usage.logs, 1)
	log := usage.logs[0]
	require.Equal(t, "/v1/systemone", *log.InboundEndpoint)
	require.Equal(t, "/v1beta/decisions", *log.UpstreamEndpoint)
	require.Equal(t, "gemini-decision-1", log.Model)
	require.Equal(t, "jev-latest", log.RequestedModel)
}

type decisionsCompositeAccounts struct {
	service.AccountRepository
	accounts []service.Account
}

func (r decisionsCompositeAccounts) ListSchedulableByGroupIDAndPlatforms(_ context.Context, _ int64, platforms []string) ([]service.Account, error) {
	allowed := make(map[string]struct{}, len(platforms))
	for _, platform := range platforms {
		allowed[platform] = struct{}{}
	}
	var out []service.Account
	for _, account := range r.accounts {
		if _, ok := allowed[account.Platform]; ok {
			out = append(out, account)
		}
	}
	return out, nil
}

func (r decisionsCompositeAccounts) ListSchedulableByGroupIDAndPlatform(ctx context.Context, groupID int64, platform string) ([]service.Account, error) {
	return r.ListSchedulableByGroupIDAndPlatforms(ctx, groupID, []string{platform})
}

func (r decisionsCompositeAccounts) ListSchedulableByPlatform(ctx context.Context, platform string) ([]service.Account, error) {
	return r.ListSchedulableByGroupIDAndPlatforms(ctx, 0, []string{platform})
}

func (r decisionsCompositeAccounts) ListModelAvailabilityCandidates(context.Context, *int64, []string, bool) ([]service.Account, error) {
	return r.accounts, nil
}

func (r decisionsCompositeAccounts) GetByID(_ context.Context, id int64) (*service.Account, error) {
	for _, account := range r.accounts {
		if account.ID == id {
			clone := account
			return &clone, nil
		}
	}
	return nil, service.ErrAccountNotFound
}

func TestGeminiDecisionsSystemOneCompositeValidBodyRouting(t *testing.T) {
	gin.SetMode(gin.TestMode)
	const validBody = `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`
	anyRoute := service.CompositeModelRoute{
		ID: 1, GroupID: 7, PublicModel: "jev-latest", MatchType: service.CompositeRouteMatchExact,
		TargetPlatform: service.PlatformGemini, UpstreamModel: "gemini-decision-1",
		Endpoint: service.CompositeRouteEndpointAny, Enabled: true,
	}
	native := systemOneAccount(901, service.PlatformTypeSafe, map[string]any{})
	nativeClaim := systemOneAccount(901, service.PlatformTypeSafe, map[string]any{"jev-latest": "jev-1.13.0"})
	empty := systemOneAccount(902, service.PlatformGemini, map[string]any{})
	wildcard := systemOneAccount(902, service.PlatformGemini, map[string]any{"*": "gemini-decision-1"})
	exact := systemOneAccount(902, service.PlatformGemini, map[string]any{"jev-latest": "gemini-decision-1"})
	detected := strings.Replace(validBody, "jev-latest", "gemini-decision-1", 1)
	for _, tc := range []struct {
		name, platform string
		accounts       []service.Account
		routes         []service.CompositeModelRoute
		body, path     string
		source         string
	}{
		{"native", service.PlatformTypeSafe, []service.Account{native}, nil, validBody, "/v1/systemone", ""},
		{"bridge", service.PlatformGemini, []service.Account{empty}, nil, validBody, "/v1beta/decisions", ""},
		{"mixed empty", service.PlatformComposite, []service.Account{native, empty}, nil, validBody, "/v1/systemone", ""},
		{"mixed wildcard", service.PlatformComposite, []service.Account{native, wildcard}, nil, validBody, "/v1/systemone", ""},
		{"solo empty", service.PlatformComposite, []service.Account{empty}, nil, validBody, "", ""},
		{"solo wildcard", service.PlatformComposite, []service.Account{wildcard}, nil, validBody, "", ""},
		{"solo exact", service.PlatformComposite, []service.Account{exact}, nil, validBody, "/v1beta/decisions", ""},
		{"mixed exact", service.PlatformComposite, []service.Account{native, exact}, nil, validBody, "/v1/systemone", ""},
		{"ambiguous exact", service.PlatformComposite, []service.Account{nativeClaim, exact}, nil, validBody, "/v1/systemone", ""},
		{"explicit route", service.PlatformComposite, []service.Account{native, empty}, []service.CompositeModelRoute{anyRoute}, validBody, "/v1beta/decisions", ""},
		{"route without inventory", service.PlatformComposite, nil, []service.CompositeModelRoute{anyRoute}, validBody, "", service.CompositeRouteSourceExplicit},
		{"detector without inventory", service.PlatformComposite, nil, nil, detected, "", service.CompositeRouteSourceDetector},
		{"detected with wildcard", service.PlatformComposite, []service.Account{native, wildcard}, nil, detected, "/v1beta/decisions", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			group := &service.Group{ID: 7, Platform: tc.platform, Status: service.StatusActive, Hydrated: true, RateMultiplier: 1}
			rec := serveSystemOneRoute(t, group, tc.accounts, tc.routes, tc.body)
			if tc.path != "" {
				require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
				require.Equal(t, []string{tc.path}, rec.hits)
				return
			}
			require.Empty(t, rec.hits)
			require.Equal(t, http.StatusServiceUnavailable, rec.Code, rec.Body.String())
			if tc.source != "" {
				require.Equal(t, service.PlatformGemini, rec.platform)
				require.Equal(t, tc.source, rec.source)
			}
		})
	}
}
