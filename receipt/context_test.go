package receipt

import (
	"errors"
	"strings"
	"testing"

	"github.com/RNA4219/uketori/factlog"
	"github.com/RNA4219/uketori/render"
)

func admitTestTurn(
	t *testing.T,
	store *Store,
	renderer *render.Renderer,
	tok render.Tokenizer,
	reqID string,
	scope string,
	modelID string,
	permEpoch uint64,
	ctxEpoch uint64,
	fmtKind render.FormatKind,
	query string,
	groups []render.AtomicFactGroup,
) (render.RenderResult, *DeliveryReceipt) {
	t.Helper()
	rendered, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "Strict evidence mode.",
		UserQuery:    query,
		Format:       fmtKind,
		Budget:       render.FullBudget(0),
		Groups:       groups,
	})
	if err != nil {
		t.Fatalf("render %s: %v", reqID, err)
	}
	if _, err := store.Prepare(PrepareRequest{
		RequestID:       reqID,
		Attempt:         1,
		Scope:           scope,
		PermissionEpoch: permEpoch,
		ContextEpoch:    ctxEpoch,
		ModelID:         modelID,
		Rendered:        rendered,
	}); err != nil {
		t.Fatalf("prepare %s: %v", reqID, err)
	}
	att, err := NewSignedInEngineAttestation(
		testHMACKey,
		"in-engine-l4-test",
		tok.Capabilities().ID,
		reqID,
		1,
		rendered.Tokenization.IDs,
		len(rendered.FinalPrompt),
		false,
		permEpoch,
		ctxEpoch,
	)
	if err != nil {
		t.Fatalf("attest %s: %v", reqID, err)
	}
	rec, err := store.RecordAdmissionWithAttestation(att)
	if err != nil {
		t.Fatalf("admit %s: %v", reqID, err)
	}
	return rendered, rec
}

func TestL4FailClosedWhenFactLogIsNil(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	ing, err := lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{{
			FactID: "fact-nil-log", Op: factlog.OpAssert, Entity: "auth", Attribute: "mfa_policy",
			Value: "required", Unit: "mode", Polarity: "affirmative", Exception: "break-glass token",
			ProvenanceURI: "doc://sec", ProvenanceRev: "v1", ByteSpan: [2]int64{0, 16},
			Scope: "prod", ValidFrom: 0, ValidTo: 100,
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	group := render.GroupFromRevision(ing.Revisions[0], false)

	tok := render.NewMergePairTokenizer("exact-l4-nil-tok", nil)
	renderer := render.NewRenderer(tok)
	store := NewMemoryStore()
	if err := store.SetAttestationKey(testHMACKey); err != nil {
		t.Fatal(err)
	}

	t1Res, t1Rec := admitTestTurn(t, store, renderer, tok, "t1", "prod", "m1", 1, 1, render.FormatProse, "MFA?", []render.AtomicFactGroup{group})
	win := NewConversationWindow("sess-nil-log", "prod", "m1", "tmpl-v1", t1Res.TotalTokens*4)
	win.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)

	proof := VerifyContextMembershipForTurn(store, nil, 50, win, group.FactID, group.RevDigest, 10)
	if proof.Present || proof.Assurance == L4_CONTEXT_PRESENT || !proof.MustResupplyFull || proof.Reason != ReasonInsufficientAssurance {
		t.Fatalf("expected fail-closed ReasonInsufficientAssurance when factlog is nil, got %+v", proof)
	}

	plannedRes, proofs, err := PlanTurnEvidenceWithL4Context(store, nil, renderer, 50, win, render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Check MFA?", Format: render.FormatProse, Budget: render.FullBudget(0),
	}, []render.AtomicFactGroup{group})
	if err != nil {
		t.Fatalf("PlanTurnEvidenceWithL4Context with nil log: %v", err)
	}
	if len(proofs) != 1 || proofs[0].Present || len(plannedRes.AdmittedGroups) != 1 || plannedRes.AdmittedGroups[0].FactID != group.FactID {
		t.Fatalf("expected nil-log turn planner to re-supply required fact in full, got proofs=%+v admitted=%+v", proofs, plannedRes.AdmittedGroups)
	}
}

func TestL4FiniteBudgetMandatoryPromotionAndMaxTotalContextClamp(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	ing, err := lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "fact-opt-A", Op: factlog.OpAssert, Entity: "quota", Attribute: "burst_rps",
				Value: "500", Unit: "req/s", Polarity: "affirmative", Exception: "canary limited to 50",
				ProvenanceURI: "doc://limits", ProvenanceRev: "v1", ByteSpan: [2]int64{0, 20},
				Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "fact-opt-B", Op: factlog.OpAssert, Entity: "quota", Attribute: "daily_cap",
				Value: "1000000", Unit: "req/day", Polarity: "affirmative", Exception: "excludes healthz",
				ProvenanceURI: "doc://limits", ProvenanceRev: "v1", ByteSpan: [2]int64{21, 45},
				Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	// Both groups intentionally have Mandatory=false on input to verify PlanTurnEvidenceWithL4Context
	// promotes non-L4 required groups to Mandatory=true instead of allowing silent budget shedding.
	groupA := render.GroupFromRevision(ing.Revisions[0], false)
	groupB := render.GroupFromRevision(ing.Revisions[1], false)

	tok := render.NewMergePairTokenizer("exact-l4-budget-tok", nil)
	renderer := render.NewRenderer(tok)
	store := NewMemoryStore()
	_ = store.SetAttestationKey(testHMACKey)
	store.BindPermissionEpochSource(lg.ScopeEpoch)
	store.BindFactPurgeChecker(lg.IsFactPurged)

	t1Res, t1Rec := admitTestTurn(t, store, renderer, tok, "b-t1", "prod", "m1", 1, 1, render.FormatProse, "Burst?", []render.AtomicFactGroup{groupA})
	t2Res, t2Rec := admitTestTurn(t, store, renderer, tok, "b-t2", "prod", "m1", 1, 1, render.FormatProse, "Daily?", []render.AtomicFactGroup{groupB})

	// 1. Finite TokensBudget too small to hold re-supplied non-mandatory groupA MUST fail closed
	// with render.ErrInsufficientBudget (never silently drop groupA or mutate caller's slice).
	winTight := NewConversationWindow("sess-tight", "prod", "m1", "tmpl-v1", t1Res.TotalTokens+t2Res.TotalTokens+40)
	winTight.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	winTight.SummarizeHistory(1, "[Summary]", []uint32{1, 2})
	winTight.AppendAdmittedTurn(2, t2Rec, t2Res.FinalPrompt, t2Res.Tokenization.IDs)

	callerGroups := []render.AtomicFactGroup{groupA, groupB}
	baseReq := render.RenderRequest{
		SystemPrompt: "S",
		UserQuery:    "Both quotas?",
		Format:       render.FormatProse,
		Budget:       render.TokensBudget(8), // far too small for groupA's atomic tuple
		Groups:       []render.AtomicFactGroup{groupB},
	}
	if _, _, err := PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, winTight, baseReq, callerGroups); !errors.Is(err, render.ErrInsufficientBudget) {
		t.Fatalf("expected ErrInsufficientBudget when finite TokensBudget cannot fit non-mandatory required fact, got %v", err)
	}
	if callerGroups[0].Mandatory || callerGroups[1].Mandatory {
		t.Fatalf("PlanTurnEvidenceWithL4Context mutated caller requiredGroups slice in place")
	}
	if len(baseReq.Groups) != 1 || baseReq.Groups[0].FactID != groupB.FactID {
		t.Fatalf("PlanTurnEvidenceWithL4Context mutated baseReq.Groups")
	}

	// 2. Cascading fixed-point eviction: Turn 1 (groupA) survives against Turn 3's empty shell,
	// but re-supplying un-admitted non-mandatory groupB overflows the window and evicts Turn 1,
	// forcing BOTH groupA and groupB to be re-supplied on Turn 3.
	shellOnly, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Q3", Format: render.FormatProse, Budget: render.FullBudget(0),
	})
	if err != nil {
		t.Fatal(err)
	}
	bothRes, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Q3", Format: render.FormatProse, Budget: render.FullBudget(0),
		Groups: []render.AtomicFactGroup{groupA, groupB},
	})
	if err != nil {
		t.Fatal(err)
	}
	winCascade := NewConversationWindow("sess-cascade", "prod", "m1", "tmpl-v1", bothRes.TotalTokens+10)
	winCascade.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	fillerTokLen := winCascade.ContextWindowLimitTokens - t1Res.TotalTokens - shellOnly.TotalTokens
	if fillerTokLen > 0 {
		winCascade.Turns = append(winCascade.Turns, RetainedTurn{
			TurnNumber: 2, Summarized: true, Payload: "filler", TokenIDs: make([]uint32, fillerTokLen),
		})
	}
	cascRes, cascProofs, err := PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, winCascade, render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Q3", Format: render.FormatProse,
		Budget: render.TokensBudget(bothRes.AddedEvidenceTokens + 16),
	}, []render.AtomicFactGroup{groupA, groupB})
	if err != nil {
		t.Fatalf("cascading L4 plan failed: %v", err)
	}
	if len(cascRes.AdmittedGroups) != 2 || cascProofs[0].Present || cascProofs[0].Reason != ReasonSlidingWindowEviction || cascProofs[1].Present {
		t.Fatalf("expected cascading eviction to re-supply both groupA and groupB, got proofs=%+v admitted=%d", cascProofs, len(cascRes.AdmittedGroups))
	}

	// 3. MaxTotalContext larger than win.ContextWindowLimitTokens MUST be clamped down to win.ContextWindowLimitTokens.
	winClamp := NewConversationWindow("sess-clamp", "prod", "m1", "tmpl-v1", 24)
	overBudget := render.FullBudget(99999)
	if _, _, err := PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, winClamp, render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Clamp check?", Format: render.FormatProse, Budget: overBudget,
	}, []render.AtomicFactGroup{groupA}); !errors.Is(err, render.ErrInsufficientBudget) {
		t.Fatalf("expected MaxTotalContext=99999 to clamp to window limit 24 and fail closed, got %v", err)
	}
}

func TestL4ExactSpanPayloadTokenCommitmentAndEscapedFactID(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	// FactID contains characters escaped across FactDSL ('(', ')', '=', ','), TSV ('\t', '\\'), and Prose ('"').
	escapedID := `rule(region=jp,tier=1)\"alpha"	v2`
	ing, err := lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{{
			FactID: escapedID, Op: factlog.OpAssert, Entity: "billing(jp)", Attribute: "tax=rate",
			Value: "10.0", Unit: "%", Polarity: "affirmative", Exception: "exempt(export=true)",
			ProvenanceURI: "doc://tax", ProvenanceRev: "r1", ByteSpan: [2]int64{4, 48},
			Scope: "prod", ValidFrom: 0, ValidTo: 100,
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	group := render.GroupFromRevision(ing.Revisions[0], true)

	tok := render.NewMergePairTokenizer("exact-l4-span-tok", nil)
	renderer := render.NewRenderer(tok)
	store := NewMemoryStore()
	_ = store.SetAttestationKey(testHMACKey)
	store.BindPermissionEpochSource(lg.ScopeEpoch)
	store.BindFactPurgeChecker(lg.IsFactPurged)

	// 1. Untouched escaped FactID MUST verify as L4_CONTEXT_PRESENT across Prose, FactDSL, and TSV.
	for _, fmtKind := range []render.FormatKind{render.FormatProse, render.FormatFactDSL, render.FormatTSV} {
		reqID := "esc-" + string(fmtKind)
		res, rec := admitTestTurn(t, store, renderer, tok, reqID, "prod", "m1", 1, 1, fmtKind, "Tax?", []render.AtomicFactGroup{group})
		win := NewConversationWindow("sess-"+string(fmtKind), "prod", "m1", "tmpl-1", res.TotalTokens*3)
		win.AppendAdmittedTurn(1, rec, res.FinalPrompt, res.Tokenization.IDs)

		pr := VerifyContextMembershipForTurn(store, lg, 50, win, group.FactID, group.RevDigest, 12)
		if !pr.Present || pr.Assurance != L4_CONTEXT_PRESENT || pr.MustResupplyFull {
			t.Fatalf("format %s falsely rejected untouched escaped FactID: %+v", fmtKind, pr)
		}

		// 2. Same-length in-place tampering of Value ("10.0" -> "99.9") while keeping FactID & RevDigest intact MUST fail closed!
		tamperedPayload := strings.Replace(res.FinalPrompt, "10.0", "99.9", 1)
		if tamperedPayload == res.FinalPrompt || len(tamperedPayload) != len(res.FinalPrompt) {
			t.Fatalf("expected same-length payload mutation on %s", fmtKind)
		}
		winTampered := NewConversationWindow("sess-tamper-"+string(fmtKind), "prod", "m1", "tmpl-1", res.TotalTokens*3)
		winTampered.AppendAdmittedTurn(1, rec, tamperedPayload, res.Tokenization.IDs)
		prTampered := VerifyContextMembershipForTurn(store, lg, 50, winTampered, group.FactID, group.RevDigest, 12)
		if prTampered.Present || prTampered.Reason != ReasonHistorySummarization {
			t.Fatalf("format %s failed to reject in-place Value tampering: %+v", fmtKind, prTampered)
		}

		// 3. TokenIDs suffix truncation by 1 token (or single token ID flip) MUST fail closed!
		truncTokens := res.Tokenization.IDs[:len(res.Tokenization.IDs)-1]
		winTruncTok := NewConversationWindow("sess-trunctok-"+string(fmtKind), "prod", "m1", "tmpl-1", res.TotalTokens*3)
		winTruncTok.AppendAdmittedTurn(1, rec, res.FinalPrompt, truncTokens)
		prTruncTok := VerifyContextMembershipForTurn(store, lg, 50, winTruncTok, group.FactID, group.RevDigest, 12)
		if prTruncTok.Present || prTruncTok.Reason != ReasonHistorySummarization {
			t.Fatalf("format %s failed to reject truncated TokenIDs: %+v", fmtKind, prTruncTok)
		}

		flippedTokens := append([]uint32(nil), res.Tokenization.IDs...)
		flippedTokens[len(flippedTokens)/2] ^= 0x1
		winFlipTok := NewConversationWindow("sess-fliptok-"+string(fmtKind), "prod", "m1", "tmpl-1", res.TotalTokens*3)
		winFlipTok.AppendAdmittedTurn(1, rec, res.FinalPrompt, flippedTokens)
		prFlipTok := VerifyContextMembershipForTurn(store, lg, 50, winFlipTok, group.FactID, group.RevDigest, 12)
		if prFlipTok.Present || prFlipTok.Reason != ReasonHistorySummarization {
			t.Fatalf("format %s failed to reject mutated TokenIDs digest: %+v", fmtKind, prFlipTok)
		}
	}
}

func TestL4WindowBoundariesTransitionsAndScopeIsolation(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	ing, err := lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "fact-win-1", Op: factlog.OpAssert, Entity: "net", Attribute: "mtu",
				Value: "1500", Unit: "bytes", Polarity: "affirmative", Exception: "9000 on storage vlan",
				ProvenanceURI: "doc://net", ProvenanceRev: "v1", ByteSpan: [2]int64{0, 20},
				Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "fact-win-2", Op: factlog.OpAssert, Entity: "net", Attribute: "keepalive",
				Value: "30", Unit: "s", Polarity: "affirmative", Exception: "15s on edge",
				ProvenanceURI: "doc://net", ProvenanceRev: "v1", ByteSpan: [2]int64{21, 40},
				Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "fact-win-1", Op: factlog.OpAssert, Entity: "net", Attribute: "mtu",
				Value: "1500", Unit: "bytes", Polarity: "affirmative", Exception: "9000 on storage vlan",
				ProvenanceURI: "doc://net", ProvenanceRev: "v1", ByteSpan: [2]int64{0, 20},
				Scope: "staging", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	prodGroup := render.GroupFromRevision(ing.Revisions[0], true)
	prodGroup2 := render.GroupFromRevision(ing.Revisions[1], true)
	stagingGroup := render.GroupFromRevision(ing.Revisions[2], true)

	tok := render.NewMergePairTokenizer("exact-l4-win-tok", nil)
	renderer := render.NewRenderer(tok)
	store := NewMemoryStore()
	_ = store.SetAttestationKey(testHMACKey)
	store.BindPermissionEpochSource(lg.ScopeEpoch)
	store.BindFactPurgeChecker(lg.IsFactPurged)

	t1Res, t1Rec := admitTestTurn(t, store, renderer, tok, "w-turn-1", "prod", "m1", 1, 1, render.FormatProse, "MTU?", []render.AtomicFactGroup{prodGroup})
	t2Res, t2Rec := admitTestTurn(t, store, renderer, tok, "w-turn-2", "prod", "m1", 1, 1, render.FormatProse, "MTU again?", []render.AtomicFactGroup{prodGroup})
	tKeepRes, tKeepRec := admitTestTurn(t, store, renderer, tok, "w-turn-keep", "prod", "m1", 1, 1, render.FormatProse, "Keepalive?", []render.AtomicFactGroup{prodGroup2})
	stRes, stRec := admitTestTurn(t, store, renderer, tok, "a-staging-1", "staging", "m1", 1, 1, render.FormatProse, "Staging MTU?", []render.AtomicFactGroup{stagingGroup})

	// 1. Single oversized turn MUST be evicted immediately (fixing len(w.Turns) > 1 off-by-one).
	smallWin := NewConversationWindow("sess-single-over", "prod", "m1", "tmpl-1", t1Res.TotalTokens-1)
	smallWin.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	if len(smallWin.Turns) != 0 || smallWin.TotalRetainedTokens() != 0 {
		t.Fatalf("expected oversized single turn to be evicted, got turns=%d tokens=%d", len(smallWin.Turns), smallWin.TotalRetainedTokens())
	}
	if smallWin.EvictedReceipts["w-turn-1"] != ReasonSlidingWindowEviction {
		t.Fatalf("expected ReasonSlidingWindowEviction recorded on single oversized turn, got %q", smallWin.EvictedReceipts["w-turn-1"])
	}

	// 2. SummarizeHistory exceeding ContextWindowLimitTokens MUST enforce window limit.
	sumWin := NewConversationWindow("sess-sum-over", "prod", "m1", "tmpl-1", 10)
	sumWin.SummarizeHistory(1, strings.Repeat("summary ", 10), make([]uint32, 25))
	if sumWin.TotalRetainedTokens() > 10 || len(sumWin.Turns) != 0 {
		t.Fatalf("expected SummarizeHistory to enforce ContextWindowLimitTokens=10, got tokens=%d turns=%d", sumWin.TotalRetainedTokens(), len(sumWin.Turns))
	}

	// 3. Negative proposedTurnTokens MUST fail closed instead of shrinking postAddTotal,
	// and zeroing Turn 1's TokenIDs slice MUST NOT undercount priorTotal to hide Turn 2's eviction!
	negWin := NewConversationWindow("sess-neg", "prod", "m1", "tmpl-1", t1Res.TotalTokens+tKeepRes.TotalTokens+10)
	negWin.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	negWin.AppendAdmittedTurn(2, tKeepRec, tKeepRes.FinalPrompt, tKeepRes.Tokenization.IDs)
	prNeg := VerifyContextMembershipForTurn(store, lg, 50, negWin, prodGroup.FactID, prodGroup.RevDigest, -100)
	if prNeg.Present || prNeg.Reason != ReasonSlidingWindowEviction {
		t.Fatalf("expected negative proposedTurnTokens to fail closed with ReasonSlidingWindowEviction, got %+v", prNeg)
	}
	negWin.Turns[0].TokenIDs = nil // attempt to undercount priorTotal
	prTamperPrior := VerifyContextMembershipForTurn(store, lg, 50, negWin, prodGroup2.FactID, prodGroup2.RevDigest, tKeepRes.TotalTokens+20)
	if prTamperPrior.Present || prTamperPrior.Reason != ReasonSlidingWindowEviction {
		t.Fatalf("expected manifest TotalTokens floor to catch Turn 2 sliding-window eviction despite nil Turn 1 TokenIDs, got %+v", prTamperPrior)
	}

	// 4. Reverse chronological eviction history: w-turn-1 is evicted by sliding window when w-turn-2 arrives,
	// then w-turn-2 is replaced by SummarizeHistory -> reason MUST be ReasonHistorySummarization (latest), not older w-turn-1's eviction!
	ordWin := NewConversationWindow("sess-order", "prod", "m1", "tmpl-1", t2Res.TotalTokens+5)
	ordWin.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	ordWin.AppendAdmittedTurn(2, t2Rec, t2Res.FinalPrompt, t2Res.Tokenization.IDs) // evicts w-turn-1 (SlidingWindowEviction)
	ordWin.SummarizeHistory(2, "[short]", []uint32{1, 2})                          // evicts w-turn-2 (HistorySummarization)
	prOrd := VerifyContextMembershipForTurn(store, lg, 50, ordWin, prodGroup.FactID, prodGroup.RevDigest, 2)
	if prOrd.Present || prOrd.Reason != ReasonHistorySummarization {
		t.Fatalf("expected latest ReasonHistorySummarization over older turn's sliding-window eviction, got %+v", prOrd)
	}

	// 5. TriggerContextTransition preserves exact ReasonModelChange / ReasonTemplateChange (including empty string transitions)
	// and clears stale turns from TotalRetainedTokens.
	modWin := NewConversationWindow("sess-model", "prod", "m1", "tmpl-1", t1Res.TotalTokens*3)
	modWin.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	modWin.TriggerContextTransition(ReasonModelChange, "", "", 0) // transition "m1" -> ""
	if modWin.TotalRetainedTokens() != 0 || len(modWin.Turns) != 0 {
		t.Fatalf("expected TriggerContextTransition(ReasonModelChange) to clear turns, got %d", len(modWin.Turns))
	}
	prMod := VerifyContextMembershipForTurn(store, lg, 50, modWin, prodGroup.FactID, prodGroup.RevDigest, 5)
	if prMod.Present || prMod.Reason != ReasonModelChange {
		t.Fatalf("expected ReasonModelChange (not shadowed by ReasonContextShift), got %+v", prMod)
	}

	tmplWin := NewConversationWindow("sess-tmpl", "prod", "m1", "tmpl-1", t1Res.TotalTokens*3)
	tmplWin.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	tmplWin.TemplateDigest = "" // direct empty-string template mutation without TriggerContextTransition
	prTmpl := VerifyContextMembershipForTurn(store, lg, 50, tmplWin, prodGroup.FactID, prodGroup.RevDigest, 5)
	if prTmpl.Present || prTmpl.Reason != ReasonTemplateChange {
		t.Fatalf("expected ReasonTemplateChange on empty TemplateDigest mismatch, got %+v", prTmpl)
	}

	// 6. Cross-scope isolation: appending staging receipt into prod window MUST NOT certify prod or staging facts!
	crossWin := NewConversationWindow("sess-cross", "prod", "m1", "tmpl-1", stRes.TotalTokens*3)
	crossWin.AppendAdmittedTurn(1, stRec, stRes.FinalPrompt, stRes.Tokenization.IDs)
	prCross := VerifyContextMembershipForTurn(store, lg, 50, crossWin, stagingGroup.FactID, stagingGroup.RevDigest, 5)
	if prCross.Present {
		t.Fatalf("cross-scope staging receipt falsely certified in prod window: %+v", prCross)
	}

	// 7. Store ContextEpoch advance & PermissionEpoch revocation wiping rec.AdmittedFacts = nil
	// MUST still surface ReasonContextShift / ReasonPermissionChange (not ReasonNotPreviouslyAdmitted).
	ctxShiftWin := NewConversationWindow("sess-ctx-shift", "prod", "m1", "tmpl-1", t1Res.TotalTokens*3)
	ctxShiftWin.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	if _, err := store.AdvanceContextEpoch(2); err != nil {
		t.Fatal(err)
	}
	prCtxShift := VerifyContextMembershipForTurn(store, lg, 50, ctxShiftWin, prodGroup.FactID, prodGroup.RevDigest, 5)
	if prCtxShift.Present || prCtxShift.Reason != ReasonContextShift {
		t.Fatalf("expected ReasonContextShift when store.AdvanceContextEpoch rotated ahead of window, got %+v", prCtxShift)
	}

	permWin := NewConversationWindow("sess-perm", "prod", "m1", "tmpl-1", t1Res.TotalTokens*3)
	permWin.ContextEpoch = 2
	permWin.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	newEp, _, err := lg.RotateScopeEpoch("prod", "rot-l4-test")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.RevokeScopeEpoch("prod", newEp); err != nil {
		t.Fatal(err)
	}
	permWin.TriggerContextTransition(ReasonPermissionChange, "", "", newEp)
	prPerm := VerifyContextMembershipForTurn(store, lg, 50, permWin, prodGroup.FactID, prodGroup.RevDigest, 5)
	if prPerm.Present || prPerm.Reason != ReasonPermissionChange {
		t.Fatalf("expected ReasonPermissionChange after RevokeScopeEpoch wiped AdmittedFacts, got %+v", prPerm)
	}
}
