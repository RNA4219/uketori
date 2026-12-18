package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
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

	// 5. prepare
	out.Reset()
	errBuf.Reset()
	code = runCLI([]string{
		"prepare",
		"--store", storeDir,
		"--request-id", "req-cli-1",
		"--attempt", "1",
		"--valid-at", "25",
		"--scope", "tenant:prod",
		"--budget", "512",
	}, nil, &out, &errBuf)
	if code != 0 {
		t.Fatalf("prepare failed: %s", errBuf.String())
	}
	var prepEnv struct {
		Receipt struct {
			State    string `json:"state"`
			Manifest struct {
				CompleteTokenDigest string `json:"complete_token_digest"`
			} `json:"manifest"`
		} `json:"receipt"`
	}
	if err := json.Unmarshal(out.Bytes(), &prepEnv); err != nil {
		t.Fatalf("decode prepare JSON: %v", err)
	}
	if prepEnv.Receipt.State != "PREPARED" || prepEnv.Receipt.Manifest.CompleteTokenDigest == "" {
		t.Fatalf("unexpected prepare state: %+v", prepEnv)
	}

	// 6. admit
	out.Reset()
	errBuf.Reset()
	code = runCLI([]string{
		"admit",
		"--store", storeDir,
		"--request-id", "req-cli-1",
		"--attempt", "1",
		"--accepted-token-digest", prepEnv.Receipt.Manifest.CompleteTokenDigest,
		"--permission-epoch", "1",
		"--context-epoch", "1",
	}, nil, &out, &errBuf)
	if code != 0 {
		t.Fatalf("admit failed: %s", errBuf.String())
	}
	var admRec struct {
		State         string `json:"state"`
		AdmittedFacts []any  `json:"admitted_facts"`
	}
	if err := json.Unmarshal(out.Bytes(), &admRec); err != nil {
		t.Fatalf("decode admit JSON: %v", err)
	}
	if admRec.State != "ADMITTED" || len(admRec.AdmittedFacts) != 2 {
		t.Fatalf("expected ADMITTED with 2 facts, got %+v", admRec)
	}

	// 7. inspect & verify
	out.Reset()
	errBuf.Reset()
	if code = runCLI([]string{"inspect", "--store", storeDir, "--request-id", "req-cli-1"}, nil, &out, &errBuf); code != 0 {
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
