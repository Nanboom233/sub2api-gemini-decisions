//go:build unit

// sub2api-package: backend/internal/securityaudit

package securityaudit

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestGeminiDecisionsPromptAuditExtractsTextWithoutMedia(t *testing.T) {
	body := []byte(`{
		"model":"gemini-decision-1",
		"input":[
			{"type":"text","text":"Input evidence"},
			{"type":"image","data":"BASE64_IMAGE_SECRET","uri":"https://media.example/image"},
			{"type":"audio","data":"BASE64_AUDIO_SECRET","text":"Not an audio transcript field"},
			{"type":"document","uri":"https://media.example/document"}
		],
		"questions":{
			"first":{"type":"choice","instructions":[{"type":"text","text":"Choose a label"}],"criteria":{"yes":"Matches evidence","no":"Does not match"}},
			"second":{"type":"noul","instructions":"Check relevance","criteria":["Relevant description","Unrelated description"]}
		}
	}`)
	snapshot, err := ExtractPromptSnapshot(Request{
		RequestID: "decisions-audit", Endpoint: "/v1beta/decisions", Protocol: "gemini_decisions",
		Model: "gemini-decision-1", Body: body,
	})
	require.NoError(t, err)
	for _, text := range []string{"Input evidence", "Choose a label", "Matches evidence", "Does not match", "Check relevance", "Relevant description", "Unrelated description"} {
		require.Contains(t, snapshot.FullPrompt, text)
		require.Contains(t, snapshot.ScanText, text)
	}
	for _, private := range []string{"BASE64_IMAGE_SECRET", "BASE64_AUDIO_SECRET", "https://media.example", "Not an audio transcript field"} {
		require.NotContains(t, snapshot.FullPrompt, private)
		require.NotContains(t, snapshot.ScanText, private)
	}
	require.Equal(t, "/v1beta/decisions", snapshot.Endpoint)
	require.Equal(t, "gemini_decisions", snapshot.Protocol)
	require.NotEmpty(t, snapshot.PromptHash)
}

func TestGeminiDecisionsPromptAuditPlainInputAndEmptyMedia(t *testing.T) {
	snapshot, err := ExtractPromptSnapshot(Request{Protocol: "gemini_decisions", Body: []byte(`{"input":"Plain input"}`)})
	require.NoError(t, err)
	require.Equal(t, "Plain input", snapshot.FullPrompt)

	_, err = ExtractPromptSnapshot(Request{Protocol: "gemini_decisions", Body: []byte(`{"input":{"type":"image","data":"BASE64_ONLY","uri":"https://media.example"}}`)})
	require.ErrorIs(t, err, ErrNoPromptText)
}
