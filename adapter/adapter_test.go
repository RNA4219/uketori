package adapter

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
	"time"

	"github.com/RNA4219/uketori/receipt"
	"github.com/RNA4219/uketori/render"
)

var testAdapterHMACKey = []byte("uketori-adapter-hmac-secret-32b!")

func TestInEngineVerifyingConsumerL3AndEqualLengthMutationRejection(t *testing.T) {
	tok := render.NewMergePairTokenizer("exact-test-v1", []string{"gateway", "latency"})
	renderer := render.NewRenderer(tok)
	store := receipt.NewMemoryStore()
	if err := store.SetAttestationKey(testAdapterHMACKey); err != nil {
		t.Fatal(err)
	}

	rendered, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "Verify strictly.",
		UserQuery:    "Gateway latency?",
		Format:       render.FormatProse,
		Budget:       render.FullBudget(0),
		Groups: []render.AtomicFactGroup{{
			FactID:        "f-lat",
			RevDigest:     "rev-lat-1",
			Entity:        "gateway",
			Attribute:     "latency",
			Value:         "11.0",
			Unit:          "ms",
			Polarity:      "affirmative",
			Exception:     "excludes warmup",
			ProvenanceURI: "doc://slo",
			ProvenanceRev: "v1",
			ByteSpan:      [2]int64{0, 20},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}

	// 1. Exact in-engine execution -> L3_ADMITTED with non-empty AdmittedFacts!
	prep1, err := store.Prepare(receipt.PrepareRequest{
		RequestID:       "req-l3-ok",
		Attempt:         1,
		Scope:           "prod",
		PermissionEpoch: 1,
		ContextEpoch:    1,
		Rendered:        rendered,
	})
	if err != nil {
		t.Fatal(err)
	}

	consumerOK, err := NewInEngineVerifyingConsumerWithKey("in-engine-v1", tok, 4096, testAdapterHMACKey)
	if err != nil {
		t.Fatal(err)
	}
	outOK, err := consumerOK.Dispatch(context.Background(), DispatchRequest{
		RequestID:       "req-l3-ok",
		Attempt:         1,
		FinalPrompt:     rendered.FinalPrompt,
		PreparedTokens:  rendered.Tokenization.IDs,
		PermissionEpoch: 1,
		ContextEpoch:    1,
	})
	if err != nil {
		t.Fatal(err)
	}
	admRec, err := store.RecordAdmissionWithAttestation(outOK.Attestation)
	if err != nil {
		t.Fatalf("RecordAdmissionWithAttestation: %v", err)
	}
	if admRec.State != receipt.StateAdmitted || admRec.Assurance != receipt.L3_ADMITTED || len(admRec.AdmittedFacts) != 1 {
		t.Fatalf("expected L3_ADMITTED with 1 fact, got state=%s assurance=%s facts=%d",
			admRec.State, admRec.Assurance, len(admRec.AdmittedFacts))
	}
	_ = prep1

	// 2. CRITICAL v2.1 P0 TEST: Equal token length ([101, 205, 308, 442] -> [101, 205, 999, 442])
	// MUST BE REJECTED by L3 digest verification even though AcceptedTokenCount == TotalTokens!
	_, err = store.Prepare(receipt.PrepareRequest{
		RequestID:       "req-l3-mutated",
		Attempt:         1,
		Scope:           "prod",
		PermissionEpoch: 1,
		ContextEpoch:    1,
		Rendered:        rendered,
	})
	if err != nil {
		t.Fatal(err)
	}

	consumerMut, err := NewInEngineVerifyingConsumerWithKey("in-engine-v1", tok, 4096, testAdapterHMACKey)
	if err != nil {
		t.Fatal(err)
	}
	consumerMut.MutateAcceptedTokensHook = func(tokens []uint32) []uint32 {
		// Flip one interior token ID (e.g., 308 -> 999) while keeping slice length 100% identical!
		mid := len(tokens) / 2
		tokens[mid] ^= 0x3FF
		return tokens
	}
	outMut, err := consumerMut.Dispatch(context.Background(), DispatchRequest{
		RequestID:       "req-l3-mutated",
		Attempt:         1,
		FinalPrompt:     rendered.FinalPrompt,
		PreparedTokens:  rendered.Tokenization.IDs,
		PermissionEpoch: 1,
		ContextEpoch:    1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if outMut.Attestation.AcceptedTokenCount != rendered.TotalTokens {
		t.Fatalf("expected equal token length %d, got %d", rendered.TotalTokens, outMut.Attestation.AcceptedTokenCount)
	}
	rejRec, err := store.RecordAdmissionWithAttestation(outMut.Attestation)
	if !errors.Is(err, receipt.ErrTokenDigestMismatch) {
		t.Fatalf("expected ErrTokenDigestMismatch on equal-length mutated token ID, got %v", err)
	}
	if rejRec.State != receipt.StateInvalidated || len(rejRec.AdmittedFacts) != 0 {
		t.Fatalf("expected INVALIDATED with 0 facts on mutated token ID, got %+v", rejRec)
	}

	// 3. Reject L0 ByteEstimator in InEngineVerifyingConsumer and reject forged/wrong-key HMAC attestations!
	if _, err := NewInEngineVerifyingConsumerWithKey("bad-l0", render.NewByteEstimator(), 4096, testAdapterHMACKey); !errors.Is(err, receipt.ErrInsufficientAssurance) {
		t.Fatalf("expected ErrInsufficientAssurance when constructing InEngineVerifyingConsumer with L0 estimator, got %v", err)
	}
	wrongKey := []byte("wrong-consumer-hmac-secret-32by!")
	if _, err := store.RecordAdmissionWithKey(outOK.Attestation, wrongKey); !errors.Is(err, receipt.ErrForgedAttestation) {
		t.Fatalf("expected ErrForgedAttestation under wrong HMAC key, got %v", err)
	}
}

func TestLlamaCppStandardAdapterCapsAtL2UnverifiedSent(t *testing.T) {
	// Mock stock llama.cpp server returning matching timings.prompt_n + timings.cache_n.
	var expectedCount int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/tokenize":
			var body struct {
				Content string `json:"content"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			ids := make([]uint32, len(body.Content))
			for i := range body.Content {
				ids[i] = uint32(body.Content[i]) + 10
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"tokens": ids})
		case "/completion":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"content":   "response",
				"truncated": false,
				"timings": map[string]any{
					"prompt_n": expectedCount - 4,
					"cache_n":  4,
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	llamaTok := render.NewLlamaCppTokenizer(srv.URL, "llama-http-tok", 2*time.Second)
	rendered, err := render.NewRenderer(llamaTok).Render(render.RenderRequest{
		SystemPrompt: "S",
		UserQuery:    "Q",
		Format:       render.FormatProse,
		Budget:       render.FullBudget(0),
		Groups: []render.AtomicFactGroup{{
			FactID: "f1", RevDigest: "r1", Entity: "e", Attribute: "a",
			Value: "10", Unit: "ms", Polarity: "affirmative", Exception: "none",
			ProvenanceURI: "u", ProvenanceRev: "1", ByteSpan: [2]int64{0, 5},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	expectedCount = rendered.TotalTokens

	store := receipt.NewMemoryStore()
	if _, err := store.Prepare(receipt.PrepareRequest{
		RequestID:       "req-llama-l2",
		Attempt:         1,
		Scope:           "prod",
		PermissionEpoch: 1,
		ContextEpoch:    1,
		Rendered:        rendered,
	}); err != nil {
		t.Fatal(err)
	}

	stdAdapter := NewLlamaCppStandardAdapter(srv.URL, 2*time.Second)
	if stdAdapter.MaxAssurance() != receipt.L2_TIMINGS_OBSERVED {
		t.Fatalf("expected MaxAssurance L2_TIMINGS_OBSERVED, got %s", stdAdapter.MaxAssurance())
	}

	out, err := stdAdapter.Dispatch(context.Background(), DispatchRequest{
		RequestID:       "req-llama-l2",
		Attempt:         1,
		FinalPrompt:     rendered.FinalPrompt,
		PermissionEpoch: 1,
		ContextEpoch:    1,
	})
	if err != nil {
		t.Fatal(err)
	}

	rec, err := store.RecordAdmissionWithAttestation(out.Attestation)
	if err != nil {
		t.Fatalf("RecordAdmissionWithAttestation L2: %v", err)
	}
	// Stock llama.cpp MUST cap at UNVERIFIED_SENT (L2_TIMINGS_OBSERVED) with 0 admitted facts!
	if rec.State != receipt.StateUnverifiedSent || rec.Assurance != receipt.L2_TIMINGS_OBSERVED || len(rec.AdmittedFacts) != 0 {
		t.Fatalf("stock HTTP llama.cpp must cap at UNVERIFIED_SENT (L2) with 0 admitted facts, got state=%s assurance=%s facts=%d",
			rec.State, rec.Assurance, len(rec.AdmittedFacts))
	}
}

func TestLiveLlamaCppStandardAdapterIfConfigured(t *testing.T) {
	liveURL := os.Getenv("UKETORI_LIVE_LLAMACPP_URL")
	if liveURL == "" {
		t.Skip("UKETORI_LIVE_LLAMACPP_URL not set; skipping live llama.cpp HTTP verification")
	}

	llamaTok := render.NewLlamaCppTokenizer(liveURL, "llama-live-tok", 5*time.Second)
	llamaTok.AddSpecial = true
	if !llamaTok.Capabilities().Available {
		t.Fatalf("live llama.cpp /tokenize not available at %s", liveURL)
	}

	rendered, err := render.NewRenderer(llamaTok).Render(render.RenderRequest{
		SystemPrompt: "Reply with OK.",
		UserQuery:    "Ping?",
		Format:       render.FormatProse,
		Budget:       render.FullBudget(0),
		Groups: []render.AtomicFactGroup{{
			FactID: "live-f1", RevDigest: "live-r1", Entity: "probe", Attribute: "latency",
			Value: "11.0", Unit: "ms", Polarity: "affirmative", Exception: "none",
			ProvenanceURI: "doc://live", ProvenanceRev: "v1", ByteSpan: [2]int64{0, 12},
		}},
	})
	if err != nil {
		t.Fatalf("live render: %v", err)
	}

	store := receipt.NewMemoryStore()
	if _, err := store.Prepare(receipt.PrepareRequest{
		RequestID:       "live-req-1",
		Attempt:         1,
		Scope:           "live",
		PermissionEpoch: 1,
		ContextEpoch:    1,
		Rendered:        rendered,
	}); err != nil {
		t.Fatal(err)
	}

	adp := NewLlamaCppStandardAdapter(liveURL, 15*time.Second)
	adp.AddSpecial = true
	out, err := adp.Dispatch(context.Background(), DispatchRequest{
		RequestID:       "live-req-1",
		Attempt:         1,
		FinalPrompt:     rendered.FinalPrompt,
		MaxPredict:      2,
		PermissionEpoch: 1,
		ContextEpoch:    1,
	})
	if err != nil {
		t.Fatalf("live llama.cpp /completion dispatch: %v", err)
	}
	if out.Attestation.Assurance != receipt.L2_TIMINGS_OBSERVED {
		t.Fatalf("expected live stock llama.cpp attestation capped at L2_TIMINGS_OBSERVED, got %s", out.Attestation.Assurance)
	}
}
