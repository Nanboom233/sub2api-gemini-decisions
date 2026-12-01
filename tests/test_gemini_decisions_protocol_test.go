//go:build unit

// sub2api-package: backend/internal/pkg/geminidecisions
package geminidecisions

import (
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"
)

func TestDecisionsModelBoundary(t *testing.T) {
	for _, body := range []string{`null`, `[]`, `"x"`, `{`, `{}`, `{"model":null}`, `{"model":17}`, `{"model":" "}`} {
		if _, err := ExtractModel([]byte(body)); err == nil {
			t.Fatalf("accepted invalid boundary: %s", body)
		}
	}
	model, err := ExtractModel([]byte(`{"model":"models/gemini-decision-1","input":123}`))
	if err != nil || model != "models/gemini-decision-1" {
		t.Fatalf("model = %q, %v", model, err)
	}
	model, err = ExtractModel([]byte(`{"model":" gemini-decision-1 "}`))
	if err != nil || model != " gemini-decision-1 " {
		t.Fatalf("body model = %q, %v", model, err)
	}
}

func TestDecisionsRewritePreservesOpaqueFields(t *testing.T) {
	body := []byte(`{"model":"source","extension":{"id":9007199254740993},"input":[{"type":"image","data":"opaque"}],"questions":{"a":{"type":"future","criteria":[1,2]}}}`)
	got, err := RewriteModel(body, "mapped")
	if err != nil {
		t.Fatal(err)
	}
	var before, after map[string]json.RawMessage
	if err := json.Unmarshal(body, &before); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(got, &after); err != nil {
		t.Fatal(err)
	}
	delete(before, "model")
	delete(after, "model")
	if !reflect.DeepEqual(before, after) || !strings.Contains(string(got), "9007199254740993") {
		t.Fatalf("opaque fields changed: %s", got)
	}
	raw, err := ExtractModel(got)
	if err != nil || raw != "mapped" {
		t.Fatalf("rewritten model = %q, %v", raw, err)
	}
	for _, invalid := range []string{`null`, `{`} {
		if _, err := RewriteModel([]byte(invalid), "mapped"); err == nil {
			t.Fatal("accepted invalid rewrite input")
		}
	}
}

func TestDecisionsSnakeCaseUsage(t *testing.T) {
	for _, tc := range []struct {
		body                 string
		input, cache, output int
	}{
		{`{"answers":{"x":{"type":"noul"}},"usage":{"total_input_tokens":152,"total_cached_tokens":12,"total_output_tokens":3,"total_thought_tokens":5}}`, 140, 12, 8},
		{`{"usage":{"total_input_tokens":2,"total_cached_tokens":5}}`, 0, 5, 0},
		{`{"usageMetadata":{"promptTokenCount":999}}`, 0, 0, 0},
	} {
		input, cache, output, err := ParseUsage([]byte(tc.body))
		if err != nil || input != tc.input || cache != tc.cache || output != tc.output {
			t.Fatalf("usage = %d %d %d %v", input, cache, output, err)
		}
	}
	if _, _, _, err := ParseUsage([]byte(`{"usage":{"total_input_tokens":"bad"}}`)); err == nil {
		t.Fatal("accepted malformed token count")
	}
	for _, body := range []string{`null`, `[]`, `"text"`, `42`, `true`} {
		if _, _, _, err := ParseUsage([]byte(body)); err == nil {
			t.Fatalf("accepted non-object usage response: %s", body)
		}
	}
}

func TestDecisionsTextBoundaries(t *testing.T) {
	body := []byte(`{"input":[{"type":"text","text":"input text","data":"do not scan"},{"type":"image","data":"BASE64_SECRET","uri":"https://private.example/","text":"fake image text"},{"type":"document","data":"PDF_SECRET"}],"questions":{"z":{"instructions":[{"type":"text","text":"question z"},{"type":"audio","data":"AUDIO_SECRET"}],"criteria":["yes","no"]},"a":{"instructions":"question a","criteria":{"2":"second","1":"first"}}}}`)
	want := []string{"input text", "question a", "first", "second", "question z", "yes", "no"}
	var document map[string]any
	if err := json.Unmarshal(body, &document); err != nil {
		t.Fatal(err)
	}
	if got := ExtractText(document); !reflect.DeepEqual(got, want) {
		t.Fatalf("decoded text = %#v, want %#v", got, want)
	}
	document = map[string]any{
		"input": "plain",
		"questions": map[string]any{
			"a": map[string]any{
				"instructions": map[string]any{"type": "text", "text": "single"},
				"criteria":     "criterion",
			},
		},
	}
	if got := ExtractText(document); !reflect.DeepEqual(got, []string{"plain", "single", "criterion"}) {
		t.Fatalf("plain text = %#v", got)
	}
	if got := ExtractText(map[string]any{"input": map[string]any{"type": "text", "text": "one"}}); !reflect.DeepEqual(got, []string{"one"}) {
		t.Fatalf("single content = %#v", got)
	}
	if got := ExtractText(nil); got != nil {
		t.Fatalf("empty document text = %#v", got)
	}
}

func TestDecisionsTranslateSystemOneRequest(t *testing.T) {
	for _, tc := range []struct {
		name         string
		body         string
		resolved     string
		clientModel  string
		baseModel    string
		wire         string
		questionType string
	}{
		{name: "jev alias canonicalizes and renames noul criteria", body: `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate","criteria":{"true":"Yes","false":null}}}}`,
			clientModel: "jev-latest", baseModel: "gemini-decision-1", questionType: "noul",
			wire: `{"model":"gemini-decision-1","input":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate","criteria":{"true_description":"Yes"}}}}`},
		{name: "bare model keeps empty choice descriptions and maps null", body: `{"model":"gemini-decision-1","state":"sample","questions":{"q":{"type":"choice","instructions":"Pick","criteria":{"a":"A","b":null,"c":""}}}}`,
			clientModel: "gemini-decision-1", baseModel: "gemini-decision-1", questionType: "choice",
			wire: `{"model":"gemini-decision-1","input":"sample","questions":{"q":{"type":"choice","instructions":"Pick","criteria":{"a":"A","b":"","c":""}}}}`},
		{name: "prefixed model strips the prefix", body: `{"model":"models/gemini-decision-1","state":"sample","questions":{"q":{"type":"score","instructions":"Rate","criteria":["low","high"]}}}`,
			clientModel: "gemini-decision-1", baseModel: "gemini-decision-1", questionType: "score",
			wire: `{"model":"gemini-decision-1","input":"sample","questions":{"q":{"type":"score","instructions":"Rate","criteria":["low","high"]}}}`},
		{name: "object state compacts and keeps exact numbers", body: `{"model":"jev-latest","state":{ "id":9007199254740993, "nested":[1.50, -0.0, 1e300] },"questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`,
			clientModel: "jev-latest", baseModel: "gemini-decision-1", questionType: "noul",
			wire: `{"model":"gemini-decision-1","input":"{\"id\":9007199254740993,\"nested\":[1.50,-0.0,1e300]}","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`},
		{name: "array state compacts", body: `{"model":"jev-latest","state":[ "a", {"b":1} ],"questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`,
			clientModel: "jev-latest", baseModel: "gemini-decision-1", questionType: "noul",
			wire: `{"model":"gemini-decision-1","input":"[\"a\",{\"b\":1}]","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`},
		{name: "stream false drops", body: `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}},"stream":false}`,
			clientModel: "jev-latest", baseModel: "gemini-decision-1", questionType: "noul",
			wire: `{"model":"gemini-decision-1","input":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`},
		{name: "stream null drops and empty noul criteria is omitted", body: `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate","criteria":{"true":null}}},"stream":null}`,
			clientModel: "jev-latest", baseModel: "gemini-decision-1", questionType: "noul",
			wire: `{"model":"gemini-decision-1","input":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`},
		{name: "empty state string is forwarded verbatim", body: `{"model":"jev-latest","state":"","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`,
			clientModel: "jev-latest", baseModel: "gemini-decision-1", questionType: "noul",
			wire: `{"model":"gemini-decision-1","input":"","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`},
		{name: "null noul descriptions are omitted", body: `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate","criteria":{"true":null,"false":null}}}}`,
			clientModel: "jev-latest", baseModel: "gemini-decision-1", questionType: "noul",
			wire: `{"model":"gemini-decision-1","input":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`},
		{name: "empty noul descriptions are kept", body: `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate","criteria":{"true":"","false":""}}}}`,
			clientModel: "jev-latest", baseModel: "gemini-decision-1", questionType: "noul",
			wire: `{"model":"gemini-decision-1","input":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate","criteria":{"false_description":"","true_description":""}}}}`},
		{name: "composite resolved model becomes the base model", body: `{"model":"public-decision","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`, resolved: " models/public-decision ",
			clientModel: "public-decision", baseModel: "public-decision", questionType: "noul",
			wire: `{"model":"public-decision","input":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`},
		{name: "composite prefixed model matches the resolved model", body: `{"model":"models/public-decision","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`, resolved: "public-decision",
			clientModel: "public-decision", baseModel: "public-decision", questionType: "noul",
			wire: `{"model":"public-decision","input":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`},
		{name: "composite jev route keeps the canonical base model", body: `{"model":"jev-latest","state":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`, resolved: "jev-latest",
			clientModel: "jev-latest", baseModel: "gemini-decision-1", questionType: "noul",
			wire: `{"model":"gemini-decision-1","input":"sample","questions":{"q":{"type":"noul","instructions":"Evaluate"}}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			clientModel, baseModel, wireBody, questionTypes, err := TranslateSystemOneRequest([]byte(tc.body), tc.resolved)
			if err != nil {
				t.Fatalf("translate: %v", err)
			}
			if clientModel != tc.clientModel || baseModel != tc.baseModel {
				t.Fatalf("models = %q %q, want %q %q", clientModel, baseModel, tc.clientModel, tc.baseModel)
			}
			if !reflect.DeepEqual(questionTypes, map[string]string{"q": tc.questionType}) {
				t.Fatalf("question types = %#v", questionTypes)
			}
			var got, want any
			if err := json.Unmarshal(wireBody, &got); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal([]byte(tc.wire), &want); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("wire body = %s, want %s", wireBody, tc.wire)
			}
			if strings.Contains(tc.body, "9007199254740993") && !strings.Contains(string(wireBody), `9007199254740993,\"nested\":[1.50,-0.0,1e300]`) {
				t.Fatalf("exact numbers changed: %s", wireBody)
			}
		})
	}
}

func TestDecisionsTranslateSystemOneRequestRejects(t *testing.T) {
	const noul = `{"type":"noul","instructions":"Evaluate"}`
	for _, tc := range []struct{ name, body, resolved, want string }{
		{"invalid json", `{`, "", "JSON object"},
		{"null body", `null`, "", "JSON object"},
		{"array body", `[]`, "", "JSON object"},
		{"string body", `"text"`, "", "JSON object"},
		{"trailing document", `{"model":"jev-latest","state":"x","questions":{"q":` + noul + `}} {}`, "", "JSON object"},
		{"trailing garbage", `{"model":"jev-latest","state":"x","questions":{"q":` + noul + `}}x`, "", "JSON object"},
		{"missing model", `{"state":"x","questions":{"q":` + noul + `}}`, "", "non-empty string"},
		{"blank model", `{"model":" ","state":"x","questions":{"q":` + noul + `}}`, "", "non-empty string"},
		{"numeric model", `{"model":7,"state":"x","questions":{"q":` + noul + `}}`, "", "non-empty string"},
		{"null model", `{"model":null,"state":"x","questions":{"q":` + noul + `}}`, "", "non-empty string"},
		{"padded jev", `{"model":" jev-latest","state":"x","questions":{"q":` + noul + `}}`, "", "jev-latest or gemini-decision-1"},
		{"trailing padded jev", `{"model":"jev-latest ","state":"x","questions":{"q":` + noul + `}}`, "", "jev-latest or gemini-decision-1"},
		{"padded prefixed", `{"model":" models/gemini-decision-1","state":"x","questions":{"q":` + noul + `}}`, "", "jev-latest or gemini-decision-1"},
		{"prefixed jev", `{"model":"models/jev-latest","state":"x","questions":{"q":` + noul + `}}`, "", "jev-latest or gemini-decision-1"},
		{"double prefix", `{"model":"models/models/gemini-decision-1","state":"x","questions":{"q":` + noul + `}}`, "", "jev-latest or gemini-decision-1"},
		{"unknown model", `{"model":"gemini-2.5-pro","state":"x","questions":{"q":` + noul + `}}`, "", "jev-latest or gemini-decision-1"},
		{"unresolved composite model", `{"model":"public-decision","state":"x","questions":{"q":` + noul + `}}`, "", "jev-latest or gemini-decision-1"},
		{"composite model differs from resolved", `{"model":"public-decision","state":"x","questions":{"q":` + noul + `}}`, "other-decision", "model must be jev-latest, gemini-decision-1, or other-decision"},
		{"assets", `{"model":"jev-latest","state":"x","questions":{"q":` + noul + `},"assets":[]}`, "", `unknown System One field "assets"`},
		{"unknown top-level field", `{"model":"jev-latest","state":"x","questions":{"q":` + noul + `},"extension":1}`, "", "unknown System One field"},
		{"lone case variant model", `{"MODEL":"jev-latest","state":"x","questions":{"q":` + noul + `}}`, "", `unknown System One field "MODEL"`},
		{"stream true", `{"model":"jev-latest","state":"x","questions":{"q":` + noul + `},"stream":true}`, "", "typesafe system one does not support streaming"},
		{"stream string", `{"model":"jev-latest","state":"x","questions":{"q":` + noul + `},"stream":"false"}`, "", "stream must be a boolean"},
		{"stream number", `{"model":"jev-latest","state":"x","questions":{"q":` + noul + `},"stream":0}`, "", "stream must be a boolean"},
		{"missing state", `{"model":"jev-latest","questions":{"q":` + noul + `}}`, "", "state is required"},
		{"null state", `{"model":"jev-latest","state":null,"questions":{"q":` + noul + `}}`, "", "state is required"},
		{"numeric state", `{"model":"jev-latest","state":42,"questions":{"q":` + noul + `}}`, "", "string, object, or array"},
		{"boolean state", `{"model":"jev-latest","state":true,"questions":{"q":` + noul + `}}`, "", "string, object, or array"},
		{"missing questions", `{"model":"jev-latest","state":"x"}`, "", "non-empty object"},
		{"null questions", `{"model":"jev-latest","state":"x","questions":null}`, "", "non-empty object"},
		{"empty questions", `{"model":"jev-latest","state":"x","questions":{}}`, "", "non-empty object"},
		{"array questions", `{"model":"jev-latest","state":"x","questions":[{}]}`, "", "non-empty object"},
		{"scalar question", `{"model":"jev-latest","state":"x","questions":{"q":"noul"}}`, "", `question "q": must be an object`},
		{"null question", `{"model":"jev-latest","state":"x","questions":{"q":null}}`, "", `question "q": must be an object`},
		{"question assets", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":"x","assets":[]}}}`, "", "unknown field"},
		{"question lone case variant", `{"model":"jev-latest","state":"x","questions":{"q":{"TYPE":"noul","instructions":"x"}}}`, "", `unknown field "TYPE"`},
		{"missing type", `{"model":"jev-latest","state":"x","questions":{"q":{"instructions":"x"}}}`, "", "type must be a string"},
		{"null type", `{"model":"jev-latest","state":"x","questions":{"q":{"type":null,"instructions":"x"}}}`, "", "type must be a string"},
		{"numeric type", `{"model":"jev-latest","state":"x","questions":{"q":{"type":1,"instructions":"x"}}}`, "", "type must be a string"},
		{"padded type", `{"model":"jev-latest","state":"x","questions":{"q":{"type":" noul ","instructions":"x"}}}`, "", "unsupported type"},
		{"unknown type", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"boolean","instructions":"x"}}}`, "", "unsupported type"},
		{"absent instructions", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul"}}}`, "", "non-blank string"},
		{"null instructions", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":null}}}`, "", "non-blank string"},
		{"blank instructions", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":"  "}}}`, "", "non-blank string"},
		{"object instructions", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":{"description":"x"}}}}`, "", "non-blank string"},
		{"array instructions", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":["x"]}}}`, "", "non-blank string"},
		{"noul criteria array", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":"x","criteria":[]}}}`, "", "noul criteria must be an object"},
		{"noul criteria string", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":"x","criteria":"yes"}}}`, "", "noul criteria must be an object"},
		{"noul criteria extra key", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":"x","criteria":{"yes":"Y"}}}}`, "", `noul criteria key "yes" is not true or false`},
		{"noul criteria lone case variant", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":"x","criteria":{"TRUE":"Y"}}}}`, "", `noul criteria key "TRUE" is not true or false`},
		{"noul criteria numeric", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":"x","criteria":{"true":1}}}}`, "", "noul criteria true must be a string"},
		{"noul criteria boolean", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":"x","criteria":{"false":false}}}}`, "", "noul criteria false must be a string"},
		{"noul criteria object", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"noul","instructions":"x","criteria":{"true":{"description":"Y"}}}}}`, "", "must be a string"},
		{"choice criteria missing", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"choice","instructions":"x"}}}`, "", "choice criteria must be an object"},
		{"choice criteria null", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"choice","instructions":"x","criteria":null}}}`, "", "choice criteria must be an object"},
		{"choice criteria array", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"choice","instructions":"x","criteria":[]}}}`, "", "choice criteria must be an object"},
		{"choice criteria numeric", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"choice","instructions":"x","criteria":{"a":1}}}}`, "", `choice criteria "a" must be a string`},
		{"choice criteria object", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"choice","instructions":"x","criteria":{"a":{"description":"A"}}}}}`, "", "must be a string"},
		{"score criteria missing", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"score","instructions":"x"}}}`, "", "non-empty array"},
		{"score criteria null", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"score","instructions":"x","criteria":null}}}`, "", "non-empty array"},
		{"score criteria empty", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"score","instructions":"x","criteria":[]}}}`, "", "non-empty array"},
		{"score criteria object", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"score","instructions":"x","criteria":{"0":"low"}}}}`, "", "non-empty array"},
		{"score criteria numeric level", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"score","instructions":"x","criteria":["low",2]}}}`, "", "level 1 must be a non-blank string"},
		{"score criteria null level", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"score","instructions":"x","criteria":[null]}}}`, "", "level 0 must be a non-blank string"},
		{"score criteria blank level", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"score","instructions":"x","criteria":["low"," "]}}}`, "", "level 1 must be a non-blank string"},
		{"score criteria object level", `{"model":"jev-latest","state":"x","questions":{"q":{"type":"score","instructions":"x","criteria":[{"description":"low"}]}}}`, "", "level 0 must be a non-blank string"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			clientModel, baseModel, wireBody, questionTypes, err := TranslateSystemOneRequest([]byte(tc.body), tc.resolved)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want %q", err, tc.want)
			}
			if clientModel != "" || baseModel != "" || wireBody != nil || questionTypes != nil {
				t.Fatalf("rejected request returned %q %q %s %v", clientModel, baseModel, wireBody, questionTypes)
			}
		})
	}
}

func TestDecisionsTranslateDecisionsResponse(t *testing.T) {
	types := map[string]string{"n": "noul", "c": "choice", "s": "score"}
	for _, tc := range []struct {
		name, body, model, want, exact string
	}{
		{name: "exact numbers, synthesized type, dropped extra answer, and gateway usage", model: "gemini-decision-1",
			body:  `{"answers":{"n":{"type":"noul","noul":0.1234567890123456789,"confidence":0.97},"c":{"choice":"a","confidence":0.8},"s":{"type":"score","score":2},"extra":{"type":"noul","noul":1}},"prompt_feedback":{"block_reason":"x"},"usage":{"total_input_tokens":999}}`,
			want:  `{"model":"gemini-decision-1","answers":{"n":{"type":"noul","noul":0.1234567890123456789,"confidence":0.97},"c":{"type":"choice","choice":"a","confidence":0.8},"s":{"type":"score","score":2}},"usage":{"input_tokens":140,"output_tokens":8}}`,
			exact: `"noul":0.1234567890123456789`},
		{name: "mapped upstream model and negative exact score", model: "mapped-decision",
			body:  `{"answers":{"n":{"type":"noul","noul":0},"c":{"type":"choice","choice":"a"},"s":{"type":"score","score":-1.5}}}`,
			want:  `{"model":"mapped-decision","answers":{"n":{"type":"noul","noul":0},"c":{"type":"choice","choice":"a"},"s":{"type":"score","score":-1.5}},"usage":{"input_tokens":140,"output_tokens":8}}`,
			exact: `"score":-1.5`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := TranslateDecisionsResponse([]byte(tc.body), types, tc.model, 140, 8)
			if err != nil {
				t.Fatalf("translate: %v", err)
			}
			var gotValue, wantValue any
			if err := json.Unmarshal(got, &gotValue); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal([]byte(tc.want), &wantValue); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(gotValue, wantValue) {
				t.Fatalf("response = %s, want %s", got, tc.want)
			}
			if !strings.Contains(string(got), tc.exact) {
				t.Fatalf("exact number changed: %s", got)
			}
			if strings.Contains(string(got), "999") || strings.Contains(string(got), "prompt_feedback") {
				t.Fatalf("response re-used the upstream usage or feedback: %s", got)
			}
		})
	}
}

func TestDecisionsTranslateDecisionsResponseRejects(t *testing.T) {
	for _, tc := range []struct{ name, body, want string }{
		{"null body", `null`, "JSON object"},
		{"array body", `[]`, "JSON object"},
		{"malformed body", `{`, "JSON object"},
		{"answers not an object", `{"answers":"x"}`, "must be a JSON object"},
		{"missing answer", `{"answers":{"n":{"type":"noul","noul":1}}}`, `answer "c" is missing`},
		{"answer not an object", `{"answers":{"n":"yes","c":{"type":"choice","choice":"a"}}}`, `answer "n" must be an object`},
		{"null answer", `{"answers":{"n":null,"c":{"type":"choice","choice":"a"}}}`, `answer "n" must be an object`},
		{"type mismatch", `{"answers":{"n":{"type":"choice","choice":"a"},"c":{"type":"choice","choice":"a"}}}`, "requested type"},
		{"null type", `{"answers":{"n":{"type":null,"noul":1},"c":{"type":"choice","choice":"a"}}}`, "requested type"},
		{"numeric type", `{"answers":{"n":{"type":1,"noul":1},"c":{"type":"choice","choice":"a"}}}`, "requested type"},
		{"noul string", `{"answers":{"n":{"type":"noul","noul":"0.9"},"c":{"type":"choice","choice":"a"}}}`, "numeric noul"},
		{"noul null", `{"answers":{"n":{"type":"noul","noul":null},"c":{"type":"choice","choice":"a"}}}`, "numeric noul"},
		{"noul boolean", `{"answers":{"n":{"type":"noul","noul":true},"c":{"type":"choice","choice":"a"}}}`, "numeric noul"},
		{"noul missing", `{"answers":{"n":{"type":"noul"},"c":{"type":"choice","choice":"a"}}}`, "numeric noul"},
		{"score string", `{"answers":{"n":{"type":"noul","noul":1},"c":{"type":"choice","choice":"a"},"s":{"type":"score","score":"2"}}}`, "numeric score"},
		{"score null", `{"answers":{"n":{"type":"noul","noul":1},"c":{"type":"choice","choice":"a"},"s":{"type":"score","score":null}}}`, "numeric score"},
		{"choice empty", `{"answers":{"c":{"type":"choice","choice":""}}}`, "non-empty string choice"},
		{"choice number", `{"answers":{"c":{"type":"choice","choice":1}}}`, "non-empty string choice"},
		{"choice null", `{"answers":{"c":{"type":"choice","choice":null}}}`, "non-empty string choice"},
		{"choice missing", `{"answers":{"c":{"type":"choice"}}}`, "non-empty string choice"},
		{"null feedback with empty answers is not a block", `{"prompt_feedback":null,"answers":{}}`, "is missing"},
		{"string feedback with empty answers is not a block", `{"prompt_feedback":"blocked","answers":{}}`, "is missing"},
		{"empty feedback object with empty answers is not a block", `{"prompt_feedback":{},"answers":{}}`, "is missing"},
		{"blank block reason with empty answers is not a block", `{"prompt_feedback":{"block_reason":"   "},"answers":{}}`, "is missing"},
		{"null block reason with empty answers is not a block", `{"prompt_feedback":{"block_reason":null},"answers":{}}`, "is missing"},
		{"message without block reason with empty answers is not a block", `{"prompt_feedback":{"block_reason_message":"x"},"answers":{}}`, "is missing"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			types := map[string]string{"n": "noul", "c": "choice", "s": "score"}
			got, err := TranslateDecisionsResponse([]byte(tc.body), types, "gemini-decision-1", 140, 8)
			if err == nil || errors.Is(err, ErrDecisionsPromptBlocked) || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want %q", err, tc.want)
			}
			if got != nil {
				t.Fatalf("rejected response returned %s", got)
			}
		})
	}
}

func TestDecisionsTranslateDecisionsResponsePromptBlocked(t *testing.T) {
	for _, body := range []string{
		`{"prompt_feedback":{"block_reason":"safety"},"answers":{}}`,
		`{"prompt_feedback":{"block_reason":"safety"}}`,
		`{"prompt_feedback":{ "block_reason":"safety" },"answers":null}`,
		`{"prompt_feedback":{"block_reason":"safety","block_reason_message":"x"},"answers":{ }}`,
	} {
		got, err := TranslateDecisionsResponse([]byte(body), map[string]string{"n": "noul"}, "gemini-decision-1", 10, 0)
		if !errors.Is(err, ErrDecisionsPromptBlocked) {
			t.Fatalf("err = %v, want ErrDecisionsPromptBlocked for %s", err, body)
		}
		if got != nil {
			t.Fatalf("blocked response returned %s", got)
		}
	}
}
