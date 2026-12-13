//go:build unit

// sub2api-package: backend/internal/server/routes

package routes

import (
	"context"
	"encoding/json"
	"fmt"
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

// decisionsSystemOneDispatchProbe fails in both handlers with a different
// message. The native validator reports the empty questions object. The bridge
// reports the unknown assets field first. The message tells which handler the
// route selected, before either handler touches scheduling or forwarding.
const decisionsSystemOneDispatchProbe = `{"model":"jev-latest","state":"sample","questions":{},"assets":[]}`

const (
	decisionsSystemOneNativeMessage = "questions must be a non-empty object"
	decisionsSystemOneBridgeMessage = `unknown System One field "assets"`
)

type decisionsOwnershipAccounts struct {
	service.AccountRepository
	accounts []service.Account
}

func (r decisionsOwnershipAccounts) ListModelAvailabilityCandidates(context.Context, *int64, []string, bool) ([]service.Account, error) {
	return r.accounts, nil
}

// decisionsCompositeResolver returns the production resolver. Account ownership
// then applies the real exact-mapping claim rule.
func decisionsCompositeResolver(accounts []service.Account, routes ...service.CompositeModelRoute) *service.CompositeRouteResolver {
	resolver := service.NewCompositeRouteResolver(compositeRouteRepoStub{routes: routes})
	service.NewGatewayService(decisionsOwnershipAccounts{accounts: accounts}, nil, nil, nil, nil, nil, nil, nil, &config.Config{},
		nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, resolver, nil, nil)
	return resolver
}

func serveSystemOneRoute(group *service.Group, resolver *service.CompositeRouteResolver, body string) *httptest.ResponseRecorder {
	keys, cfg, key := decisionsRouteAuth(group)
	router := gin.New()
	RegisterGatewayRoutes(router, &handler.Handlers{
		Gateway: &handler.GatewayHandler{}, OpenAIGateway: &handler.OpenAIGatewayHandler{},
		AsyncImage: handler.NewAsyncImageHandler(nil, nil),
	}, servermiddleware.NewAPIKeyAuthMiddleware(keys, nil, cfg), keys, nil, nil, nil, resolver, cfg)
	req := httptest.NewRequest(http.MethodPost, "/v1/systemone", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+key)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	return rec
}

// systemOneRouteError decodes the error message of a route response. The
// middleware and the two handlers use different envelopes.
func systemOneRouteError(t *testing.T, rec *httptest.ResponseRecorder) string {
	t.Helper()
	var envelope struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &envelope), rec.Body.String())
	return envelope.Error.Message
}

func TestGeminiDecisionsSystemOneRouteDispatchesOnEffectivePlatform(t *testing.T) {
	gin.SetMode(gin.TestMode)
	typesafe := func(mapping map[string]any) service.Account {
		return service.Account{ID: 1, Platform: service.PlatformTypeSafe, Type: service.AccountTypeAPIKey, Credentials: mapping}
	}
	gemini := func(mapping map[string]any) service.Account {
		return service.Account{ID: 2, Platform: service.PlatformGemini, Type: service.AccountTypeAPIKey, Credentials: mapping}
	}
	empty := map[string]any{"model_mapping": map[string]any{}}
	anyRoute := service.CompositeModelRoute{ID: 1, GroupID: 7, PublicModel: "jev-latest", MatchType: service.CompositeRouteMatchExact,
		TargetPlatform: service.PlatformGemini, UpstreamModel: "gemini-decision-1", Endpoint: service.CompositeRouteEndpointAny, Enabled: true}
	for _, tc := range []struct {
		name        string
		platform    string
		resolver    *service.CompositeRouteResolver
		body        string
		wantMessage string
	}{
		{name: "pure TypeSafe stays native", platform: service.PlatformTypeSafe, body: decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneNativeMessage},
		{name: "pure Gemini bridges", platform: service.PlatformGemini, body: decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneBridgeMessage},
		{name: "mixed composite with an empty Gemini mapping stays TypeSafe", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver([]service.Account{typesafe(empty), gemini(empty)}), body: decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneNativeMessage},
		{name: "mixed composite with a wildcard Gemini mapping stays TypeSafe", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver([]service.Account{typesafe(empty), gemini(map[string]any{"model_mapping": map[string]any{"*": "gemini-decision-1"}})}),
			body:     decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneNativeMessage},
		{name: "composite with only an empty Gemini mapping uses the TypeSafe detector", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver([]service.Account{gemini(empty)}), body: decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneNativeMessage},
		{name: "composite with only a wildcard Gemini claim stays TypeSafe", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver([]service.Account{gemini(map[string]any{"model_mapping": map[string]any{"*": "gemini-decision-1"}})}),
			body:     decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneNativeMessage},
		{name: "composite with only an exact Gemini claim bridges", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver([]service.Account{gemini(map[string]any{"model_mapping": map[string]any{"jev-latest": "gemini-decision-1"}})}),
			body:     decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneBridgeMessage},
		{name: "mixed composite with an eligible TypeSafe account stays TypeSafe", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver([]service.Account{typesafe(empty), gemini(map[string]any{"model_mapping": map[string]any{"jev-latest": "gemini-decision-1"}})}),
			body:     decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneNativeMessage},
		{name: "ambiguous exact claim on both platforms stays TypeSafe", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver([]service.Account{
				typesafe(map[string]any{"model_mapping": map[string]any{"jev-latest": "jev-1.13.0"}}),
				gemini(map[string]any{"model_mapping": map[string]any{"jev-latest": "gemini-decision-1"}}),
			}), body: decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneNativeMessage},
		{name: "mixed composite with an explicit route bridges", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver([]service.Account{typesafe(empty), gemini(empty)}, anyRoute), body: decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneBridgeMessage},
		{name: "composite any route bridges", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver(nil, anyRoute), body: decisionsSystemOneDispatchProbe, wantMessage: decisionsSystemOneBridgeMessage},
		{name: "composite gemini model detection bridges", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver(nil), body: `{"model":"gemini-decision-1","state":"sample","questions":{},"assets":[]}`, wantMessage: decisionsSystemOneBridgeMessage},
		{name: "mixed composite with a wildcard Gemini mapping bridges detected gemini-decision-1", platform: service.PlatformComposite,
			resolver: decisionsCompositeResolver([]service.Account{typesafe(empty), gemini(map[string]any{"model_mapping": map[string]any{"*": "gemini-decision-1"}})}),
			body:     `{"model":"gemini-decision-1","state":"sample","questions":{},"assets":[]}`, wantMessage: decisionsSystemOneBridgeMessage},
	} {
		t.Run(tc.name, func(t *testing.T) {
			group := &service.Group{ID: 7, Platform: tc.platform, Status: service.StatusActive, Hydrated: true}
			rec := serveSystemOneRoute(group, tc.resolver, tc.body)
			require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
			require.Equal(t, tc.wantMessage, systemOneRouteError(t, rec))
		})
	}
}

func TestGeminiDecisionsSystemOneRouteKeepsTheNativeGateForOtherPlatforms(t *testing.T) {
	gin.SetMode(gin.TestMode)
	const body = `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`
	for _, platform := range []string{service.PlatformAnthropic, service.PlatformOpenAI, service.PlatformAntigravity} {
		t.Run(platform, func(t *testing.T) {
			rec := serveSystemOneRoute(&service.Group{ID: 7, Platform: platform, Status: service.StatusActive, Hydrated: true}, nil, body)
			require.Equal(t, http.StatusNotFound, rec.Code, rec.Body.String())
			require.Equal(t, "System One is only available for TypeSafe and compatible Composite groups", systemOneRouteError(t, rec))
		})
	}
}

func TestGeminiDecisionsSystemOneRouteKeepsTheModelAllowlist(t *testing.T) {
	gin.SetMode(gin.TestMode)
	group := &service.Group{
		ID: 7, Platform: service.PlatformGemini, Status: service.StatusActive, Hydrated: true,
		ModelAllowlist: service.GroupModelAllowlist{Enabled: true, Models: []string{"gemini-decision-1"}},
	}
	for _, tc := range []struct {
		model       string
		wantStatus  int
		wantMessage string
	}{
		{"jev-latest", http.StatusNotFound, `Model "jev-latest" is not available for this group`},
		{"gemini-decision-1", http.StatusBadRequest, decisionsSystemOneBridgeMessage},
	} {
		t.Run(tc.model, func(t *testing.T) {
			rec := serveSystemOneRoute(group, nil, `{"model":"`+tc.model+`","state":"sample","questions":{},"assets":[]}`)
			require.Equal(t, tc.wantStatus, rec.Code, rec.Body.String())
			require.Equal(t, tc.wantMessage, systemOneRouteError(t, rec))
		})
	}
}

func TestGeminiDecisionsSystemOneRouteRejectsDuplicateKeysBeforeDispatch(t *testing.T) {
	gin.SetMode(gin.TestMode)
	group := &service.Group{ID: 7, Platform: service.PlatformGemini, Status: service.StatusActive, Hydrated: true}
	for field, body := range map[string]string{
		"model":                    `{"model":"jev-latest","model":"jev-latest","state":"sample","questions":{}}`,
		"questions.q.type":         `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","type":"noul"}}}`,
		"questions.q":              `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul"},"q":{"type":"noul"}}}`,
		"questions.q.instructions": `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"a","instructions":"b"}}}`,
	} {
		rec := serveSystemOneRoute(group, nil, body)
		require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
		require.Equal(t, fmt.Sprintf("Request body declares field %q more than once", field), systemOneRouteError(t, rec))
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

	for _, tc := range []struct {
		name       string
		accounts   func(baseURL string) []service.Account
		routes     []service.CompositeModelRoute
		wantStatus int
		wantPath   string
	}{
		{
			name: "mixed composite with empty TypeSafe and exact Gemini stays TypeSafe without 404",
			accounts: func(baseURL string) []service.Account {
				return []service.Account{
					{ID: 901, Platform: service.PlatformTypeSafe, Type: service.AccountTypeAPIKey, Status: service.StatusActive, Schedulable: true, Concurrency: 5, Priority: 1,
						AccountGroups: []service.AccountGroup{{AccountID: 901, GroupID: 7}},
						Credentials:   map[string]any{"api_key": "synthetic-typesafe-key", "base_url": baseURL}},
					{ID: 902, Platform: service.PlatformGemini, Type: service.AccountTypeAPIKey, Status: service.StatusActive, Schedulable: true, Concurrency: 5, Priority: 1,
						AccountGroups: []service.AccountGroup{{AccountID: 902, GroupID: 7}},
						Credentials:   map[string]any{"api_key": "synthetic-gemini-key", "base_url": baseURL, "model_mapping": map[string]any{"jev-latest": "gemini-decision-1"}}},
				}
			},
			wantStatus: http.StatusOK,
			wantPath:   "/v1/systemone",
		},
		{
			name: "ambiguous exact claim on both TypeSafe and Gemini stays TypeSafe without 404",
			accounts: func(baseURL string) []service.Account {
				return []service.Account{
					{ID: 901, Platform: service.PlatformTypeSafe, Type: service.AccountTypeAPIKey, Status: service.StatusActive, Schedulable: true, Concurrency: 5, Priority: 1,
						AccountGroups: []service.AccountGroup{{AccountID: 901, GroupID: 7}},
						Credentials:   map[string]any{"api_key": "synthetic-typesafe-key", "base_url": baseURL, "model_mapping": map[string]any{"jev-latest": "jev-latest"}}},
					{ID: 902, Platform: service.PlatformGemini, Type: service.AccountTypeAPIKey, Status: service.StatusActive, Schedulable: true, Concurrency: 5, Priority: 1,
						AccountGroups: []service.AccountGroup{{AccountID: 902, GroupID: 7}},
						Credentials:   map[string]any{"api_key": "synthetic-gemini-key", "base_url": baseURL, "model_mapping": map[string]any{"jev-latest": "gemini-decision-1"}}},
				}
			},
			wantStatus: http.StatusOK,
			wantPath:   "/v1/systemone",
		},
		{
			name: "solo wildcard Gemini does not hijack System One",
			accounts: func(baseURL string) []service.Account {
				return []service.Account{
					{ID: 902, Platform: service.PlatformGemini, Type: service.AccountTypeAPIKey, Status: service.StatusActive, Schedulable: true, Concurrency: 5, Priority: 1,
						AccountGroups: []service.AccountGroup{{AccountID: 902, GroupID: 7}},
						Credentials:   map[string]any{"api_key": "synthetic-gemini-key", "base_url": baseURL, "model_mapping": map[string]any{"*": "gemini-decision-1"}}},
				}
			},
			wantStatus: http.StatusServiceUnavailable,
			wantPath:   "",
		},
		{
			name: "solo exact Gemini without TypeSafe bridges to Decisions",
			accounts: func(baseURL string) []service.Account {
				return []service.Account{
					{ID: 902, Platform: service.PlatformGemini, Type: service.AccountTypeAPIKey, Status: service.StatusActive, Schedulable: true, Concurrency: 5, Priority: 1,
						AccountGroups: []service.AccountGroup{{AccountID: 902, GroupID: 7}},
						Credentials:   map[string]any{"api_key": "synthetic-gemini-key", "base_url": baseURL, "model_mapping": map[string]any{"jev-latest": "gemini-decision-1"}}},
				}
			},
			wantStatus: http.StatusOK,
			wantPath:   "/v1beta/decisions",
		},
		{
			name: "mixed composite with explicit route bridges to Decisions",
			accounts: func(baseURL string) []service.Account {
				return []service.Account{
					{ID: 901, Platform: service.PlatformTypeSafe, Type: service.AccountTypeAPIKey, Status: service.StatusActive, Schedulable: true, Concurrency: 5, Priority: 1,
						AccountGroups: []service.AccountGroup{{AccountID: 901, GroupID: 7}},
						Credentials:   map[string]any{"api_key": "synthetic-typesafe-key", "base_url": baseURL}},
					{ID: 902, Platform: service.PlatformGemini, Type: service.AccountTypeAPIKey, Status: service.StatusActive, Schedulable: true, Concurrency: 5, Priority: 1,
						AccountGroups: []service.AccountGroup{{AccountID: 902, GroupID: 7}},
						Credentials:   map[string]any{"api_key": "synthetic-gemini-key", "base_url": baseURL}},
				}
			},
			routes:     []service.CompositeModelRoute{anyRoute},
			wantStatus: http.StatusOK,
			wantPath:   "/v1beta/decisions",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var hitPath string
			upstreamServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				hitPath = r.URL.Path
				w.Header().Set("Content-Type", "application/json")
				if r.URL.Path == "/v1beta/decisions" {
					_, _ = w.Write([]byte(`{"answers":{"q":{"type":"noul","noul":0.9}},"usage":{"total_input_tokens":10,"total_cached_tokens":0,"total_output_tokens":0}}`))
					return
				}
				_, _ = w.Write([]byte(`{"model":"jev-latest","answers":{"q":{"type":"noul","noul":0.9}},"usage":{"input_tokens":10,"output_tokens":0}}`))
			}))
			t.Cleanup(upstreamServer.Close)

			group := &service.Group{ID: 7, Platform: service.PlatformComposite, Status: service.StatusActive, Hydrated: true, RateMultiplier: 1}
			keys, cfg, key := decisionsRouteAuth(group)
			cfg.Security.URLAllowlist.AllowInsecureHTTP = true
			cfg.Default.RateMultiplier = 1
			accounts := decisionsCompositeAccounts{accounts: tc.accounts(upstreamServer.URL)}
			resolver := service.NewCompositeRouteResolver(compositeRouteRepoStub{routes: tc.routes})
			billingCache := service.NewBillingCacheService(nil, &decisionsBridgeUsers{balance: 500}, nil, nil, nil, nil, cfg, nil)
			t.Cleanup(billingCache.Stop)
			upstream := &decisionsBridgeHTTPUpstream{client: upstreamServer.Client()}
			compat := service.NewGeminiMessagesCompatService(accounts, nil, nil, nil, nil, nil, upstream, nil, cfg)
			gateway := service.NewGatewayService(accounts, &keyBillingRouteGroupRepo{group: group}, &compatibleImagesUsage{}, nil, &decisionsBridgeUsers{balance: 500},
				nil, nil, nil, cfg, nil, nil, service.NewBillingService(cfg, nil), nil, &service.BillingCacheService{},
				nil, upstream, &service.DeferredService{}, nil, nil, nil, nil, nil, nil, nil, nil, resolver, nil, nil)
			gatewayHandler := handler.NewGatewayHandler(gateway, nil, compat, nil, nil, service.NewConcurrencyService(decisionsBridgeSlots{}),
				billingCache, nil, nil, nil, nil, nil, nil, cfg, nil)
			router := gin.New()
			RegisterGatewayRoutes(router, &handler.Handlers{
				Gateway: gatewayHandler, OpenAIGateway: &handler.OpenAIGatewayHandler{},
				AsyncImage: handler.NewAsyncImageHandler(nil, nil),
			}, servermiddleware.NewAPIKeyAuthMiddleware(keys, nil, cfg), keys, nil, nil, nil, resolver, cfg)

			req := httptest.NewRequest(http.MethodPost, "/v1/systemone", strings.NewReader(validBody))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("Authorization", "Bearer "+key)
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)

			require.Equal(t, tc.wantStatus, rec.Code, rec.Body.String())
			require.Equal(t, tc.wantPath, hitPath)
		})
	}
}
