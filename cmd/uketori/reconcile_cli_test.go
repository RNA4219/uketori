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

	"github.com/RNA4219/uketori/factlog"
	"github.com/RNA4219/uketori/receipt"
)

func TestCLIReconcileAndVerifyCrashGapRecovery(t *testing.T) {
	storeDir := t.TempDir()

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
			toks = append(toks, piece{ID: uint32(100 + int(ch) + (i % 7)), Piece: string(ch)})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"tokens": toks})
	}))
	defer tokSrv.Close()

	var out, errBuf bytes.Buffer
	jsonl := `{"fact_id":"f-secret","op":"assert","entity":"vault","attribute":"token","value":"alpha","unit":"id","polarity":"affirmative","exception":"none","provenance_uri":"doc://v","provenance_rev":"1","byte_span":[0,10],"scope":"sec","valid_from":0,"valid_to":100}`
	if code := runCLI([]string{"ingest", "--store", storeDir, "--input", "-"}, strings.NewReader(jsonl), &out, &errBuf); code != 0 {
		t.Fatalf("ingest failed: %s", errBuf.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := runCLI([]string{
		"prepare", "--store", storeDir, "--request-id", "req-sec-1", "--attempt", "1",
		"--valid-at", "10", "--scope", "sec", "--llama-url", tokSrv.URL,
	}, nil, &out, &errBuf); code != 0 {
		t.Fatalf("prepare failed: %s", errBuf.String())
	}
	var prep struct {
		Receipt struct {
			Manifest struct {
				TokenizerID    string `json:"tokenizer_id"`
				PayloadByteLen int    `json:"payload_byte_len"`
			} `json:"manifest"`
		} `json:"receipt"`
		Rendered struct {
			Tokenization struct {
				IDs []uint32 `json:"ids"`
			} `json:"tokenization"`
		} `json:"rendered"`
	}
	if err := json.Unmarshal(out.Bytes(), &prep); err != nil {
		t.Fatal(err)
	}

	key := []byte("cli-reconcile-hmac-secret-key32!")
	att, err := receipt.NewSignedInEngineAttestation(
		key, "cli-test", prep.Receipt.Manifest.TokenizerID, "req-sec-1", 1,
		prep.Rendered.Tokenization.IDs, prep.Receipt.Manifest.PayloadByteLen, false, 1, 1,
	)
	if err != nil {
		t.Fatal(err)
	}
	attBytes, _ := json.Marshal(att)
	attFile := filepath.Join(t.TempDir(), "att.json")
	if err := os.WriteFile(attFile, attBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	out.Reset()
	errBuf.Reset()
	if code := runCLI([]string{
		"admit", "--store", storeDir, "--request-id", "req-sec-1", "--attempt", "1",
		"--attestation-file", attFile, "--consumer-key-hex", hex.EncodeToString(key), "--require-l3",
	}, nil, &out, &errBuf); code != 0 {
		t.Fatalf("admit failed: %s", errBuf.String())
	}

	// Simulate mid-command crash right after WAL commits PurgeFact + RotateScopeEpoch (receipts.jsonl untouched).
	lg, err := factlog.Open(storeDir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := lg.PurgeFact("f-secret", "sec", "erasure", "crash-p1"); err != nil {
		_ = lg.Close()
		t.Fatal(err)
	}
	if _, _, err := lg.RotateScopeEpoch("sec", "crash-e1"); err != nil {
		_ = lg.Close()
		t.Fatal(err)
	}
	if err := lg.Close(); err != nil {
		t.Fatal(err)
	}

	// 1. Read-only `uketori verify` MUST fail closed without mutating receipts.jsonl!
	jPath := filepath.Join(storeDir, "receipts.jsonl")
	beforeBytes, err := os.ReadFile(jPath)
	if err != nil {
		t.Fatal(err)
	}
	out.Reset()
	errBuf.Reset()
	if code := runCLI([]string{"verify", "--store", storeDir}, nil, &out, &errBuf); code == 0 {
		t.Fatalf("expected verify to fail closed on unreconciled WAL/receipt drift, got exit 0: %s", out.String())
	}
	afterVerifyBytes, err := os.ReadFile(jPath)
	if err != nil || !bytes.Equal(beforeBytes, afterVerifyBytes) {
		t.Fatalf("read-only verify mutated receipts.jsonl on disk")
	}

	// 2. `uketori reconcile --store` repairs cross-store drift deterministically.
	out.Reset()
	errBuf.Reset()
	if code := runCLI([]string{"reconcile", "--store", storeDir}, nil, &out, &errBuf); code != 0 {
		t.Fatalf("reconcile failed (code=%d): %s", code, errBuf.String())
	}
	var recOut struct {
		Reconciled               bool `json:"reconciled"`
		WasAlreadyClean          bool `json:"was_already_clean"`
		SyncedScopeEpochs        int  `json:"synced_scope_epochs"`
		SyncedPurgedFacts        int  `json:"synced_purged_facts"`
		TotalInvalidatedReceipts int  `json:"total_invalidated_receipts"`
	}
	if err := json.Unmarshal(out.Bytes(), &recOut); err != nil {
		t.Fatalf("decode reconcile output: %v", err)
	}
	if !recOut.Reconciled || recOut.WasAlreadyClean || recOut.SyncedScopeEpochs != 1 || recOut.SyncedPurgedFacts != 1 || recOut.TotalInvalidatedReceipts != 1 {
		t.Fatalf("unexpected reconcile JSON: %+v", recOut)
	}

	// 3. `uketori verify` now passes, and second `uketori reconcile` reports was_already_clean=true.
	out.Reset()
	errBuf.Reset()
	if code := runCLI([]string{"verify", "--store", storeDir}, nil, &out, &errBuf); code != 0 {
		t.Fatalf("verify after reconcile failed: %s", errBuf.String())
	}
	out.Reset()
	errBuf.Reset()
	if code := runCLI([]string{"reconcile", "--store", storeDir}, nil, &out, &errBuf); code != 0 {
		t.Fatalf("second reconcile failed: %s", errBuf.String())
	}
	if !strings.Contains(out.String(), `"was_already_clean": true`) {
		t.Fatalf("expected was_already_clean=true on second reconcile, got: %s", out.String())
	}
}

func TestCLIVersionSubcommandAndFlags(t *testing.T) {
	for _, argv := range [][]string{
		{"version"},
		{"--version"},
		{"-v"},
	} {
		var out, errBuf bytes.Buffer
		code := runCLI(argv, nil, &out, &errBuf)
		if code != 0 {
			t.Fatalf("runCLI(%v) failed (code=%d): %s", argv, code, errBuf.String())
		}
		var info versionInfo
		if err := json.Unmarshal(out.Bytes(), &info); err != nil {
			t.Fatalf("decode version JSON for %v: %v (raw=%s)", argv, err, out.String())
		}
		if info.Name != "uketori" || info.Version == "" || info.GoVersion == "" || info.OS == "" || info.Arch == "" {
			t.Fatalf("incomplete version payload for %v: %+v", argv, info)
		}
	}

	// Reject trailing positional args and --json=false consistently.
	var out, errBuf bytes.Buffer
	if code := runCLI([]string{"version", "extra"}, nil, &out, &errBuf); code != 2 {
		t.Fatalf("expected exit 2 on extra positional arg to version, got %d", code)
	}
	out.Reset()
	errBuf.Reset()
	if code := runCLI([]string{"--version", "--json=false"}, nil, &out, &errBuf); code == 0 {
		t.Fatalf("expected non-zero exit on --version --json=false")
	}
}
