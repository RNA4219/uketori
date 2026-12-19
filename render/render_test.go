package render

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func makeSyntheticGroups(n int) []AtomicFactGroup {
	out := make([]AtomicFactGroup, n)
	for i := 0; i < n; i++ {
		out[i] = AtomicFactGroup{
			FactID:        fmt.Sprintf("f-%02d", i+1),
			RevDigest:     fmt.Sprintf("rev_%04d_abcdef0123456789", i+1),
			Entity:        fmt.Sprintf("node_%02d", i+1),
			Attribute:     "p99_latency",
			Value:         fmt.Sprintf("%d.5", 10+i),
			Unit:          "ms",
			Polarity:      "negative",
			Exception:     "excludes maintenance window 02:00-03:00",
			ProvenanceURI: "doc://slo/2026",
			ProvenanceRev: fmt.Sprintf("v%d", i+1),
			ByteSpan:      [2]int64{int64(i * 40), int64(i*40 + 38)},
		}
	}
	return out
}

func TestAll11BudgetsAndHeaderAmortizedCrossover(t *testing.T) {
	renderer := NewRenderer(NewByteEstimator())
	groups := makeSyntheticGroups(24)

	seenFormats := make(map[FormatKind]bool)
	for _, b := range Standard11Budgets() {
		res, err := renderer.Render(RenderRequest{
			SystemPrompt: "Answer strictly from verified evidence.",
			UserQuery:    "What are the p99 latency bounds and exceptions?",
			Format:       FormatAdaptive,
			Budget:       b,
			Groups:       groups,
			Notice:       "Evidence truncated to fit token budget.",
		})
		if err != nil {
			t.Fatalf("Render(budget=%s): %v", b.Label(), err)
		}
		if b.Label() == "0" {
			if res.AddedEvidenceTokens != 0 || len(res.AdmittedGroups) != 0 || len(res.GroupSpans) != 0 {
				t.Fatalf("budget 0 must emit 0 added evidence tokens, got added=%d groups=%d",
					res.AddedEvidenceTokens, len(res.AdmittedGroups))
			}
			continue
		}
		if !b.Unlimited && res.AddedEvidenceTokens > b.MaxAddedTokens {
			t.Fatalf("budget %s overrun: added=%d > max=%d", b.Label(), res.AddedEvidenceTokens, b.MaxAddedTokens)
		}
		if b.Unlimited && len(res.AdmittedGroups) != len(groups) {
			t.Fatalf("Full budget must include all %d groups, got %d", len(groups), len(res.AdmittedGroups))
		}
		if len(res.AdmittedGroups) != len(res.GroupSpans) {
			t.Fatalf("admitted count %d != span count %d", len(res.AdmittedGroups), len(res.GroupSpans))
		}
		for i, sp := range res.GroupSpans {
			g := res.AdmittedGroups[i]
			slice := res.FinalPrompt[sp.ByteStart:sp.ByteEnd]
			if !strings.Contains(slice, g.Unit) || !strings.Contains(slice, g.Polarity) || !strings.Contains(slice, g.Exception) {
				t.Fatalf("atomic constraint broken in budget %s span %d: %q", b.Label(), i, slice)
			}
		}
		if len(res.AdmittedGroups) > 0 {
			seenFormats[res.ChosenFormat] = true
		}
	}

	// Verify header-amortized crossover explicitly across n=1 (prose wins) vs n=20 (TSV wins over prose).
	res1, err := renderer.Render(RenderRequest{
		SystemPrompt: "Sys",
		UserQuery:    "Q",
		Format:       FormatAdaptive,
		Budget:       FullBudget(0),
		Groups:       groups[:1],
	})
	if err != nil {
		t.Fatal(err)
	}
	if res1.ChosenFormat != FormatProse {
		t.Fatalf("expected prose to win at n=1 due to lowest header cost, got %s (comparisons=%+v)",
			res1.ChosenFormat, res1.Comparisons)
	}

	res20, err := renderer.Render(RenderRequest{
		SystemPrompt: "Sys",
		UserQuery:    "Q",
		Format:       FormatAdaptive,
		Budget:       FullBudget(0),
		Groups:       groups[:20],
	})
	if err != nil {
		t.Fatal(err)
	}
	if res20.ChosenFormat != FormatTSV {
		t.Fatalf("expected TSV header-once table to cross over and win at n=20, got %s (comparisons=%+v)",
			res20.ChosenFormat, res20.Comparisons)
	}
}

func TestNotice64Vs160RegressionAndPlusMinusOneBoundaries(t *testing.T) {
	renderer := NewRenderer(NewByteEstimator())
	twoGroups := []AtomicFactGroup{
		{
			FactID:        "f1",
			RevDigest:     "r1",
			Entity:        "svc",
			Attribute:     "limit",
			Value:         "10",
			Unit:          "ms",
			Polarity:      "affirmative",
			Exception:     "except cold start",
			ProvenanceURI: "u1",
			ProvenanceRev: "1",
			ByteSpan:      [2]int64{0, 10},
		},
		{
			FactID:        "f2",
			RevDigest:     "r2",
			Entity:        "svc",
			Attribute:     "timeout",
			Value:         "45",
			Unit:          "ms",
			Polarity:      "negative",
			Exception:     "never above 50ms",
			ProvenanceURI: "u2",
			ProvenanceRev: "2",
			ByteSpan:      [2]int64{11, 25},
		},
	}
	notice := "Policy notice: partial context window active; cite exact revision IDs."

	res64, err := renderer.Render(RenderRequest{
		SystemPrompt:        "System",
		UserQuery:           "Query",
		Format:              FormatFactDSL,
		Budget:              TokensBudget(64),
		Groups:              twoGroups,
		Notice:              notice,
		AlwaysIncludeNotice: true,
	})
	if err != nil {
		t.Fatalf("budget 64 render: %v", err)
	}
	res160, err := renderer.Render(RenderRequest{
		SystemPrompt:        "System",
		UserQuery:           "Query",
		Format:              FormatFactDSL,
		Budget:              TokensBudget(160),
		Groups:              twoGroups,
		Notice:              notice,
		AlwaysIncludeNotice: true,
	})
	if err != nil {
		t.Fatalf("budget 160 render: %v", err)
	}

	if res64.AddedEvidenceTokens > 64 {
		t.Fatalf("budget 64 exceeded: %d", res64.AddedEvidenceTokens)
	}
	if len(res64.AdmittedGroups) >= len(res160.AdmittedGroups) || len(res160.AdmittedGroups) != 2 {
		t.Fatalf("expected 64 vs 160 notice regression split (64 drops trailing group, 160 keeps both): got 64=%d, 160=%d",
			len(res64.AdmittedGroups), len(res160.AdmittedGroups))
	}
	if strings.Contains(res64.FinalPrompt, "id=f2") {
		t.Fatalf("dropped group f2 must not appear in final prompt at budget 64")
	}

	// Test exact ±1 boundary around res160.AddedEvidenceTokens!
	exact := res160.AddedEvidenceTokens
	for _, delta := range []int{-1, 0, +1} {
		b := exact + delta
		r, err := renderer.Render(RenderRequest{
			SystemPrompt:        "System",
			UserQuery:           "Query",
			Format:              FormatFactDSL,
			Budget:              TokensBudget(b),
			Groups:              twoGroups,
			Notice:              notice,
			AlwaysIncludeNotice: true,
		})
		if err != nil {
			t.Fatalf("boundary budget %d: %v", b, err)
		}
		if r.AddedEvidenceTokens > b {
			t.Fatalf("boundary budget %d exceeded: %d", b, r.AddedEvidenceTokens)
		}
		if delta < 0 && len(r.AdmittedGroups) != 1 {
			t.Fatalf("expected exact-1 budget (%d) to drop 2nd group, got %d admitted", b, len(r.AdmittedGroups))
		}
		if delta >= 0 && len(r.AdmittedGroups) != 2 {
			t.Fatalf("expected exact/exact+1 budget (%d) to admit 2 groups, got %d", b, len(r.AdmittedGroups))
		}
	}
}

func TestMandatoryFailClosedUTF8CRLFAndBPEBoundary(t *testing.T) {
	// 1. Mandatory fail-closed when budget cannot hold mandatory group
	renderer := NewRenderer(NewByteEstimator())
	mandatory := makeSyntheticGroups(1)
	mandatory[0].Mandatory = true

	if _, err := renderer.Render(RenderRequest{
		SystemPrompt: "S",
		UserQuery:    "Q",
		Budget:       TokensBudget(0),
		Groups:       mandatory,
	}); !errors.Is(err, ErrInsufficientBudget) {
		t.Fatalf("expected ErrInsufficientBudget on budget 0 with mandatory group, got %v", err)
	}
	if _, err := renderer.Render(RenderRequest{
		SystemPrompt: "S",
		UserQuery:    "Q",
		Budget:       TokensBudget(8),
		Groups:       mandatory,
	}); !errors.Is(err, ErrInsufficientBudget) {
		t.Fatalf("expected ErrInsufficientBudget on tight budget 8 with mandatory group, got %v", err)
	}

	// 2. UTF-8 multibyte & original CRLF line ending preservation
	crlfGroup := AtomicFactGroup{
		FactID:        "jp-1",
		RevDigest:     "rev_jp_001",
		Entity:        "東京エッジ",
		Attribute:     "許容遅延",
		Value:         "11.0",
		Unit:          "ミリ秒",
		Polarity:      "affirmative",
		Exception:     "午前9時以前を除く",
		ProvenanceURI: "doc://jp/slo",
		ProvenanceRev: "版1",
		ByteSpan:      [2]int64{0, 64},
	}
	crlfRes, err := renderer.Render(RenderRequest{
		SystemPrompt: "システム指示\r\n厳密に回答せよ",
		UserQuery:    "許容遅延は？\r\n例外も含めよ",
		Template:     "[System]\r\n{{SYSTEM}}\r\n{{EVIDENCE}}{{NOTICE}}[Query]\r\n{{QUERY}}",
		Format:       FormatProse,
		Budget:       FullBudget(0),
		Groups:       []AtomicFactGroup{crlfGroup},
	})
	if err != nil {
		t.Fatalf("CRLF UTF-8 render: %v", err)
	}
	if !utf8.ValidString(crlfRes.FinalPrompt) {
		t.Fatalf("rendered prompt is not valid UTF-8")
	}
	// Verify every newline in FinalPrompt is CRLF (no silent normalization to LF).
	stripped := strings.ReplaceAll(crlfRes.FinalPrompt, "\r\n", "")
	if strings.Contains(stripped, "\n") {
		t.Fatalf("expected original CRLF line endings preserved without bare LF")
	}

	// 3. BPE boundary non-additivity: tokenize("a") + tokenize("b") != tokenize("ab")
	bpe := NewMergePairTokenizer("toy-bpe-v1", []string{"ab"})
	tA, _ := bpe.Tokenize("a")
	tB, _ := bpe.Tokenize("b")
	tAB, _ := bpe.Tokenize("ab")
	if tA.Count()+tB.Count() == tAB.Count() || tAB.Count() != 1 {
		t.Fatalf("expected non-additive BPE merge: len(a)=%d + len(b)=%d vs len(ab)=%d",
			tA.Count(), tB.Count(), tAB.Count())
	}

	// 4. LlamaCppTokenizer optional HTTP client test (healthy + unreachable fallback)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Content string `json:"content"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		type piece struct {
			ID    uint32 `json:"id"`
			Piece string `json:"piece"`
		}
		var toks []piece
		for i, ch := range body.Content {
			s := string(ch)
			toks = append(toks, piece{ID: uint32(100 + int(ch) + (i % 3)), Piece: s})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"tokens": toks})
	}))
	defer srv.Close()

	llamaTok := NewLlamaCppTokenizer(srv.URL, "llama-mock-v1", 2*time.Second)
	if caps := llamaTok.Capabilities(); !caps.Available || !caps.ExactModelTokens {
		t.Fatalf("expected healthy LlamaCppTokenizer capabilities, got %+v", caps)
	}
	resLlama, err := NewRenderer(llamaTok).Render(RenderRequest{
		SystemPrompt: "Sys",
		UserQuery:    "Q",
		Format:       FormatProse,
		Budget:       FullBudget(0),
		Groups:       []AtomicFactGroup{crlfGroup},
	})
	if err != nil || resLlama.TotalTokens == 0 || len(resLlama.GroupSpans) != 1 {
		t.Fatalf("LlamaCppTokenizer render failed: err=%v res=%+v", err, resLlama)
	}

	deadTok := NewLlamaCppTokenizer("http://127.0.0.1:1", "llama-dead", 100*time.Millisecond)
	if caps := deadTok.Capabilities(); caps.Available {
		t.Fatalf("expected Available=false on unreachable endpoint")
	}
}

func TestDependencyClosedSelectionFixedCostMock(t *testing.T) {
	// Exact combinatorial counterexample using deterministic FixedGroupCostTokenizer:
	// A=30 (base rule), B=25 (near-synonym of A, higher raw BM25 than C),
	// C=40 (exception to A), D=15 (condition of C), E=20 (minor note), budget = 85.
	mockTok := NewFixedGroupCostTokenizer(10, map[string]int{
		"A": 30,
		"B": 25,
		"C": 40,
		"D": 15,
		"E": 20,
	})
	renderer := NewRenderer(mockTok)

	mkGroup := func(id, attr, val string) AtomicFactGroup {
		return AtomicFactGroup{
			FactID:        id,
			RevDigest:     "rev-" + id,
			Entity:        "refund_policy",
			Attribute:     attr,
			Value:         val,
			Unit:          "days",
			Polarity:      "affirmative",
			Exception:     "see linked clauses",
			ProvenanceURI: "doc://policy",
			ProvenanceRev: "v1",
			ByteSpan:      [2]int64{0, 16},
		}
	}

	candidates := []EvidenceCandidate{
		{Group: mkGroup("A", "base_window", "30 day refund allowed"), Utility: 1.00, CanonicalClaimKey: "claim:refund_30d"},
		{Group: mkGroup("B", "synonym_window", "returns accepted within 30 days"), Utility: 0.95, CanonicalClaimKey: "claim:refund_30d"},
		{Group: mkGroup("C", "sealed_exception", "opened digital keys non-refundable"), Utility: 0.60, ExceptionTo: "A"},
		{Group: mkGroup("D", "defect_condition", "unless activation token failed"), Utility: 0.30, ConditionOf: "C"},
		{Group: mkGroup("E", "minor_note", "receipts emailed automatically"), Utility: 0.45},
	}

	baseReq := RenderRequest{
		SystemPrompt: "System",
		UserQuery:    "Refund rules?",
		Format:       FormatProse,
		Budget:       TokensBudget(85),
	}

	// Naive top-k greedy BM25 picks {A(30), B(25), E(20)} = 75 <= 85, dropping active exception C!
	naiveRes, naiveKept, err := renderer.NaiveTopKSelect(baseReq, candidates)
	if err != nil {
		t.Fatalf("NaiveTopKSelect: %v", err)
	}
	naiveIDs := make([]string, len(naiveKept))
	for i, c := range naiveKept {
		naiveIDs[i] = c.Group.FactID
	}
	if strings.Join(naiveIDs, ",") != "A,B,E" || naiveRes.AddedEvidenceTokens != 75 {
		t.Fatalf("expected naive top-k to pick A,B,E (75 tok), got %v (%d tok)", naiveIDs, naiveRes.AddedEvidenceTokens)
	}

	// Dependency-closed selector picks {A(30), C(40), D(15)} = 85 <= 85 (100% rule+exception+condition closure!).
	selRes, err := renderer.SelectAndRender(baseReq, candidates, nil)
	if err != nil {
		t.Fatalf("SelectAndRender: %v", err)
	}
	gotIDs := make([]string, len(selRes.SelectedCandidates))
	for i, c := range selRes.SelectedCandidates {
		gotIDs[i] = c.Group.FactID
	}
	if strings.Join(gotIDs, ",") != "A,C,D" {
		t.Fatalf("expected dependency-closed selector to pick A,C,D in precedence order, got %v", gotIDs)
	}
	if selRes.Rendered.AddedEvidenceTokens != 85 {
		t.Fatalf("expected exact 85 added tokens for {A,C,D}, got %d", selRes.Rendered.AddedEvidenceTokens)
	}
}

func TestNonAdditiveBPERetokenizationAndOverlappingTokenSpan(t *testing.T) {
	// Non-additive BPE merge tokenizer where cross-row boundaries (".\n- Fact ") merge into 1 token,
	// so tokenize(A+C+D) < tokenize(A)+tokenize(C)+tokenize(D), AND straddling tokens overlap ByteSpan boundaries!
	bpeTok := NewMergePairTokenizer("bpe-straddle-v1", []string{
		".\n- Fact ", // straddles end "." of group i and prefix "- Fact " of group i+1!
		"[Evidence]\n- Fact ",
		"polarity=affirmative, value=",
		"provenance=doc://p@v1#0:10",
	})
	renderer := NewRenderer(bpeTok)

	mk := func(id, val string) AtomicFactGroup {
		return AtomicFactGroup{
			FactID: id, RevDigest: "r-" + id, Entity: "e", Attribute: "a",
			Value: val, Unit: "ms", Polarity: "affirmative", Exception: "ex",
			ProvenanceURI: "doc://p", ProvenanceRev: "v1", ByteSpan: [2]int64{0, 10},
		}
	}

	gA := mk("A", "base")
	gC := mk("C", "exc")
	gD := mk("D", "cond")

	// Measure exact full-string added tokens for {A, C, D} under non-additive BPE merges.
	exactFull, err := renderer.Render(RenderRequest{
		SystemPrompt: "S", UserQuery: "Q", Format: FormatProse,
		Budget: FullBudget(0), Groups: []AtomicFactGroup{gA, gC, gD},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Verify overlapping BPE boundary token_span rule:
	// Because ".\n- Fact " straddles the trailing "." of group A and leading "- Fact " of group C,
	// group A's final token index (TokenEnd-1) MUST equal group C's first token index (TokenStart)!
	spA := exactFull.GroupSpans[0]
	spC := exactFull.GroupSpans[1]
	if spA.TokenEnd-1 != spC.TokenStart {
		t.Fatalf("expected straddling BPE token to belong to both overlapping token_spans: A=[%d,%d) C=[%d,%d)",
			spA.TokenStart, spA.TokenEnd, spC.TokenStart, spC.TokenEnd)
	}

	// Verify sum of separate per-group renders != full-string render due to cross-row BPE merges!
	rA, _ := renderer.Render(RenderRequest{SystemPrompt: "S", UserQuery: "Q", Format: FormatProse, Budget: FullBudget(0), Groups: []AtomicFactGroup{gA}})
	rC, _ := renderer.Render(RenderRequest{SystemPrompt: "S", UserQuery: "Q", Format: FormatProse, Budget: FullBudget(0), Groups: []AtomicFactGroup{gC}})
	rD, _ := renderer.Render(RenderRequest{SystemPrompt: "S", UserQuery: "Q", Format: FormatProse, Budget: FullBudget(0), Groups: []AtomicFactGroup{gD}})
	sumSeparate := rA.AddedEvidenceTokens + rC.AddedEvidenceTokens + rD.AddedEvidenceTokens
	if sumSeparate <= exactFull.AddedEvidenceTokens {
		t.Fatalf("expected cross-row BPE merges to reduce full-string tokens (%d) below sum of separate renders (%d)",
			exactFull.AddedEvidenceTokens, sumSeparate)
	}

	// SelectAndRender at tight budget == exactFull.AddedEvidenceTokens must succeed via full-string retokenization!
	cands := []EvidenceCandidate{
		{Group: gA, Utility: 1.0, CanonicalClaimKey: "k1"},
		{Group: mk("B", "synonym_base"), Utility: 0.95, CanonicalClaimKey: "k1"},
		{Group: gC, Utility: 0.6, ExceptionTo: "A"},
		{Group: gD, Utility: 0.4, ConditionOf: "C"},
	}
	sel, err := renderer.SelectAndRender(RenderRequest{
		SystemPrompt: "S", UserQuery: "Q", Format: FormatProse,
		Budget: TokensBudget(exactFull.AddedEvidenceTokens),
	}, cands, nil)
	if err != nil {
		t.Fatalf("SelectAndRender at exact BPE-merged budget: %v", err)
	}
	if len(sel.SelectedCandidates) != 3 || sel.Rendered.AddedEvidenceTokens != exactFull.AddedEvidenceTokens {
		t.Fatalf("unexpected BPE selection result: count=%d added=%d want=%d",
			len(sel.SelectedCandidates), sel.Rendered.AddedEvidenceTokens, exactFull.AddedEvidenceTokens)
	}

	// Also verify StrictByteUpperBoundTokenizer reports IsExact()==false and StrictUpperBound==true.
	strictTok := NewStrictByteUpperBoundTokenizer(4)
	if strictTok.Capabilities().IsExact() || !strictTok.Capabilities().StrictUpperBound {
		t.Fatalf("unexpected StrictByteUpperBoundTokenizer capabilities: %+v", strictTok.Capabilities())
	}
	stRes, err := strictTok.Tokenize("a.b.c.d")
	if err != nil || stRes.Count() != 4+len("a.b.c.d") {
		t.Fatalf("expected 11 strict upper-bound tokens, got %d err=%v", stRes.Count(), err)
	}
}

func TestHardenedLoopbackSSRFQuotesAndLargeSelectorPool(t *testing.T) {
	// 1. Non-loopback endpoints MUST be rejected before sending any HTTP request.
	for _, blocked := range []string{
		"http://192.0.2.10:8080",
		"http://10.0.0.1:8080",
		"http://user:pass@127.0.0.1:8080",
		"ftp://127.0.0.1:8080",
	} {
		if _, err := ValidateLoopbackEndpoint(blocked, false); !errors.Is(err, ErrEndpointNotLoopback) {
			t.Fatalf("expected ErrEndpointNotLoopback for %q, got %v", blocked, err)
		}
		tok := NewLlamaCppTokenizer(blocked, "blocked-tok", 100*time.Millisecond)
		if tok.Capabilities().Available {
			t.Fatalf("expected Available=false on non-loopback endpoint %q", blocked)
		}
		if _, err := tok.Tokenize("secret"); !errors.Is(err, ErrTokenizerUnavailable) {
			t.Fatalf("expected ErrTokenizerUnavailable on non-loopback Tokenize(%q), got %v", blocked, err)
		}
	}

	// 2. HTTP 302 redirect from loopback to external target MUST be blocked.
	redirSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "http://192.0.2.99:8080/tokenize", http.StatusFound)
	}))
	defer redirSrv.Close()
	redirTok := NewLlamaCppTokenizer(redirSrv.URL, "redir-tok", 500*time.Millisecond)
	if _, err := redirTok.Tokenize("probe"); err == nil {
		t.Fatalf("expected HTTP redirect on LlamaCppTokenizer to fail closed")
	}

	// 3. Quotes, backslashes, and delimiters inside facts must render across all formats without false qualifier errors.
	renderer := NewRenderer(NewByteEstimator())
	quotedGroup := AtomicFactGroup{
		FactID:        "q-1",
		RevDigest:     "rev-q-1",
		Entity:        `svc\"core"`,
		Attribute:     `rule(a=1,b=2)`,
		Value:         `"quoted"\value`,
		Unit:          "ms",
		Polarity:      "affirmative",
		Exception:     `unless key="admin"`,
		ProvenanceURI: "doc://q",
		ProvenanceRev: "v1",
		ByteSpan:      [2]int64{0, 12},
	}
	resQ, err := renderer.Render(RenderRequest{
		SystemPrompt: "S",
		UserQuery:    "Q",
		Format:       FormatAdaptive,
		Budget:       FullBudget(0),
		Groups:       []AtomicFactGroup{quotedGroup},
	})
	if err != nil || len(resQ.AdmittedGroups) != 1 {
		t.Fatalf("quoted/backslash group failed FormatAdaptive: err=%v admitted=%d", err, len(resQ.AdmittedGroups))
	}

	// 4. Negative MaxTotalContext must fail closed; >64 candidates with MaxExactSearchSize=66 must not overflow uint64<<64.
	if _, err := renderer.Render(RenderRequest{
		SystemPrompt: "S",
		UserQuery:    "Q",
		Budget:       BudgetSpec{MaxAddedTokens: 100, MaxTotalContext: -1},
	}); !errors.Is(err, ErrInsufficientBudget) {
		t.Fatalf("expected ErrInsufficientBudget on negative MaxTotalContext, got %v", err)
	}

	many := make([]EvidenceCandidate, 66)
	for i := range many {
		many[i] = EvidenceCandidate{
			Group: AtomicFactGroup{
				FactID: fmt.Sprintf("m-%02d", i), RevDigest: fmt.Sprintf("rm-%02d", i),
				Entity: "e", Attribute: fmt.Sprintf("a%d", i), Value: "1", Unit: "u",
				Polarity: "affirmative", Exception: "none", ProvenanceURI: "p", ProvenanceRev: "1",
				ByteSpan: [2]int64{0, 1},
			},
			Utility: 1.0,
		}
	}
	pol66 := DefaultSelectionPolicy()
	pol66.MaxExactSearchSize = 66
	sel66, err := renderer.SelectAndRender(RenderRequest{
		SystemPrompt: "S",
		UserQuery:    "Q",
		Format:       FormatProse,
		Budget:       TokensBudget(90),
	}, many, &pol66)
	if err != nil || len(sel66.SelectedCandidates) == 0 {
		t.Fatalf("SelectAndRender >64 candidates failed: err=%v selected=%d", err, len(sel66.SelectedCandidates))
	}
}
