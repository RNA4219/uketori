package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/RNA4219/uketori/receipt"
)

func TestCLIEndToEndWorkflow(t *testing.T) {
	storeDir := t.TempDir()

	// 1. ingest via stdin JSONL
	jsonl := strings.Join([]string{
		`{"fact_id":"f-lat","op":"assert","entity":"edge_gateway","attribute":"p99_latency","value":"11.0","unit":"ms","polarity":"affirmative","exception":"excludes before 09:00","provenance_uri":"doc://slo/2026","provenance_rev":"v1","byte_span":[0,42],"scope":"tenant:prod","valid_from":0,"valid_to":100}`,
		`{"fact_id":"f-err","op":"assert","entity":"edge_gateway","attribute":"max_error_rate","value":"0.05","unit":"%","polarity":"negative","exception":"never exceed in steady state","provenance_uri":"doc://slo/2026","provenance_rev":"v1","byte_span":[43,90],"scope":"tenant:prod","valid_from":0,"valid_to":100}`,
	}, "\n")

	var out, errBuf bytes.Buffer
	code := runCLI([]string{"ingest", "--store", storeDir, "--input", "-", "--client-event-id", "cli-ev-1"}, strings.NewReader(jsonl), &out, &errBuf)
	if code != 0 {
		t.Fatalf("ingest failed (code=%d): %s", code, errBuf.String())
	}

	// 2. asof
	out.Reset()
	errBuf.Reset()
	code = runCLI([]string{"asof", "--store", storeDir, "--valid-at", "25", "--scope", "tenant:prod"}, nil, &out, &errBuf)
	if code != 0 {
		t.Fatalf("asof failed: %s", errBuf.String())
	}
	if !strings.Contains(out.String(), `"p99_latency"`) {
		t.Fatalf("unexpected asof output: %s", out.String())
	}

	// 3. search
	out.Reset()
	errBuf.Reset()
	code = runCLI([]string{"search", "--store", storeDir, "--query", "p99_latency ms", "--valid-at", "25", "--scope", "tenant:prod"}, nil, &out, &errBuf)
	if code != 0 {
		t.Fatalf("search failed: %s", errBuf.String())
	}
	if !strings.Contains(out.String(), `"f-lat"`) {
		t.Fatalf("unexpected search output: %s", out.String())
	}

	// 4. render
	out.Reset()
	errBuf.Reset()
	code = runCLI([]string{"render", "--store", storeDir, "--valid-at", "25", "--scope", "tenant:prod", "--budget", "256", "--format", "adaptive"}, nil, &out, &errBuf)
	if code != 0 {
		t.Fatalf("render failed: %s", errBuf.String())
	}

	// 5A. Offline L0 prepare -> unattested CLI admit MUST cap at UNVERIFIED_SENT (Assurance L2 = 2, 0 admitted facts)!
	out.Reset()
	errBuf.Reset()
	code = runCLI([]string{
		"prepare",
		"--store", storeDir,
		"--request-id", "req-cli-l0",
		"--attempt", "1",
		"--valid-at", "25",
		"--scope", "tenant:prod",
		"--budget", "512",
	}, nil, &out, &errBuf)
	if code != 0 {
		t.Fatalf("offline prepare failed: %s", errBuf.String())
	}
	var prepL0 struct {
		Receipt struct {
			State     string `json:"state"`
			Assurance int    `json:"assurance"`
			Manifest  struct {
				TokenizerExact      bool   `json:"tokenizer_exact"`
				CompleteTokenDigest string `json:"complete_token_digest"`
			} `json:"manifest"`
		} `json:"receipt"`
	}
	if err := json.Unmarshal(out.Bytes(), &prepL0); err != nil {
		t.Fatalf("decode offline prepare JSON: %v", err)
	}
	if prepL0.Receipt.State != "PREPARED" || prepL0.Receipt.Assurance != 0 || prepL0.Receipt.Manifest.TokenizerExact {
		t.Fatalf("expected offline L0 PREPARED state, got %+v", prepL0)
	}

	out.Reset()
	errBuf.Reset()
	code = runCLI([]string{
		"admit",
		"--store", storeDir,
		"--request-id", "req-cli-l0",
		"--attempt", "1",
		"--accepted-token-digest", prepL0.Receipt.Manifest.CompleteTokenDigest,
	}, nil, &out, &errBuf)
	if code != 0 {
		t.Fatalf("unattested admit failed: %s", errBuf.String())
	}
	var admL2 struct {
		State         string `json:"state"`
		Assurance     int    `json:"assurance"`
		AdmittedFacts []any  `json:"admitted_facts"`
	}
	if err := json.Unmarshal(out.Bytes(), &admL2); err != nil {
		t.Fatalf("decode unattested admit JSON: %v", err)
	}
	if admL2.State != "UNVERIFIED_SENT" || admL2.Assurance != 2 || len(admL2.AdmittedFacts) != 0 {
		t.Fatalf("expected unattested CLI admit to cap at UNVERIFIED_SENT (L2) with 0 facts, got %+v", admL2)
	}

	// 5B. Exact L1 prepare (mock loopback /tokenize) + signed L3 HMAC ConsumerAttestation -> ADMITTED (L3 = 3, 2 facts)!
	tokSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Content string `json:"content"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		type piece struct {
			ID    uint32 `json:"id"`
			Piece string `json:"piece"`
		}
		toks := make([]piece, 0, len(body.Content))
		for i, ch := range body.Content {
			toks = append(toks, piece{ID: uint32(200 + int(ch) + (i % 5)), Piece: string(ch)})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"tokens": toks})
	}))
	defer tokSrv.Close()

	out.Reset()
	errBuf.Reset()
	code = runCLI([]string{
		"prepare",
		"--store", storeDir,
		"--request-id", "req-cli-l3",
		"--attempt", "1",
		"--valid-at", "25",
		"--scope", "tenant:prod",
		"--budget", "Full",
		"--llama-url", tokSrv.URL,
	}, nil, &out, &errBuf)
	if code != 0 {
		t.Fatalf("L1 prepare failed: %s", errBuf.String())
	}
	var prepL1 struct {
		Receipt struct {
			State     string `json:"state"`
			Assurance int    `json:"assurance"`
			Manifest  struct {
				TokenizerID    string `json:"tokenizer_id"`
				TokenizerExact bool   `json:"tokenizer_exact"`
				PayloadByteLen int    `json:"payload_byte_len"`
			} `json:"manifest"`
		} `json:"receipt"`
		Rendered struct {
			Tokenization struct {
				IDs []uint32 `json:"ids"`
			} `json:"tokenization"`
		} `json:"rendered"`
	}
	if err := json.Unmarshal(out.Bytes(), &prepL1); err != nil {
		t.Fatalf("decode L1 prepare JSON: %v", err)
	}
	if prepL1.Receipt.Assurance != 1 || !prepL1.Receipt.Manifest.TokenizerExact {
		t.Fatalf("expected L1_TOKENIZED exact prepare, got %+v", prepL1.Receipt)
	}

	hmacKey := []byte("cli-in-engine-consumer-secret32!")
	att, err := receipt.NewSignedInEngineAttestation(
		hmacKey,
		"in-engine-cli-v1",
		prepL1.Receipt.Manifest.TokenizerID,
		"req-cli-l3",
		1,
		prepL1.Rendered.Tokenization.IDs,
		prepL1.Receipt.Manifest.PayloadByteLen,
		false,
		1,
		1,
	)
	if err != nil {
		t.Fatal(err)
	}
	attBytes, _ := json.Marshal(att)
	attPath := filepath.Join(t.TempDir(), "attestation.json")
	if err := os.WriteFile(attPath, attBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	out.Reset()
	errBuf.Reset()
	code = runCLI([]string{
		"admit",
		"--store", storeDir,
		"--request-id", "req-cli-l3",
		"--attempt", "1",
		"--attestation-file", attPath,
		"--consumer-key-hex", hex.EncodeToString(hmacKey),
		"--require-l3",
	}, nil, &out, &errBuf)
	if code != 0 {
		t.Fatalf("signed L3 admit failed: %s", errBuf.String())
	}
	var admRec struct {
		State         string `json:"state"`
		Assurance     int    `json:"assurance"`
		AdmittedFacts []any  `json:"admitted_facts"`
	}
	if err := json.Unmarshal(out.Bytes(), &admRec); err != nil {
		t.Fatalf("decode L3 admit JSON: %v", err)
	}
	if admRec.State != "ADMITTED" || admRec.Assurance != 3 || len(admRec.AdmittedFacts) != 2 {
		t.Fatalf("expected ADMITTED (L3) with 2 facts, got %+v", admRec)
	}

	// 6. Positional trailing args, --json=false, and nonexistent --store on verify must fail closed!
	out.Reset()
	errBuf.Reset()
	if code = runCLI([]string{"verify", "--store", storeDir, "unexpected_arg"}, nil, &out, &errBuf); code == 0 {
		t.Fatalf("expected non-zero exit on unexpected positional arg")
	}
	out.Reset()
	errBuf.Reset()
	if code = runCLI([]string{"verify", "--store", storeDir, "--json=false"}, nil, &out, &errBuf); code == 0 {
		t.Fatalf("expected non-zero exit on --json=false")
	}
	out.Reset()
	errBuf.Reset()
	if code = runCLI([]string{"verify", "--store", filepath.Join(storeDir, "does-not-exist")}, nil, &out, &errBuf); code == 0 {
		t.Fatalf("expected non-zero exit on nonexistent --store directory")
	}

	// 7. inspect & verify on valid store
	out.Reset()
	errBuf.Reset()
	if code = runCLI([]string{"inspect", "--store", storeDir, "--request-id", "req-cli-l3"}, nil, &out, &errBuf); code != 0 {
		t.Fatalf("inspect failed: %s", errBuf.String())
	}
	out.Reset()
	errBuf.Reset()
	if code = runCLI([]string{"verify", "--store", storeDir}, nil, &out, &errBuf); code != 0 {
		t.Fatalf("verify failed: %s", errBuf.String())
	}
	if !strings.Contains(out.String(), `"valid": true`) {
		t.Fatalf("unexpected verify output: %s", out.String())
	}
}
