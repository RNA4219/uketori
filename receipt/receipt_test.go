package receipt

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/RNA4219/uketori/factlog"
	"github.com/RNA4219/uketori/render"
)

func sampleRender(t *testing.T, tok render.Tokenizer, budget render.BudgetSpec) render.RenderResult {
	t.Helper()
	res, err := render.NewRenderer(tok).Render(render.RenderRequest{
		SystemPrompt: "Verify evidence strictly.",
		UserQuery:    "Report gateway latency.",
		Format:       render.FormatAdaptive,
		Budget:       budget,
		Groups: []render.AtomicFactGroup{
			{
				FactID:        "f1",
				RevDigest:     "rev_f1_001",
				Entity:        "gateway",
				Attribute:     "p99_latency",
				Value:         "11.0",
				Unit:          "ms",
				Polarity:      "affirmative",
				Exception:     "excludes before 09:00",
				ProvenanceURI: "doc://slo",
				ProvenanceRev: "v1",
				ByteSpan:      [2]int64{0, 32},
			},
			{
				FactID:        "f2",
				RevDigest:     "rev_f2_002",
				Entity:        "gateway",
				Attribute:     "error_budget",
				Value:         "0.1",
				Unit:          "%",
				Polarity:      "negative",
				Exception:     "never exceed during peak",
				ProvenanceURI: "doc://slo",
				ProvenanceRev: "v1",
				ByteSpan:      [2]int64{33, 64},
			},
		},
	})
	if err != nil {
		t.Fatalf("sampleRender: %v", err)
	}
	return res
}

var testHMACKey = []byte("uketori-test-hmac-secret-key-32b!")

func TestTwoPhaseDeliveryStateMachineAndPersistence(t *testing.T) {
	dir := t.TempDir()
	store, err := OpenStore(dir)
	if err != nil {
		t.Fatalf("OpenStore: %v", err)
	}
	defer store.Close()
	if err := store.SetAttestationKey(testHMACKey); err != nil {
		t.Fatal(err)
	}

	tok := render.NewMergePairTokenizer("exact-test-tok-v1", nil)
	rendered := sampleRender(t, tok, render.FullBudget(0))

	// 1. Prepare -> state PREPARED, 0 facts marked admitted.
	rec, err := store.Prepare(PrepareRequest{
		RequestID:       "req-1",
		Attempt:         1,
		SnapshotSeq:     4,
		ValidAt:         5,
		Scope:           "tenant:prod",
		PermissionEpoch: 1,
		ContextEpoch:    1,
		ModelID:         "local-7b",
		Rendered:        rendered,
	})
	if err != nil {
		t.Fatalf("Prepare: %v", err)
	}
	if rec.State != StatePrepared || len(rec.AdmittedFacts) != 0 {
		t.Fatalf("expected PREPARED with 0 admitted facts, got state=%s facts=%d", rec.State, len(rec.AdmittedFacts))
	}

	// 2. Post-prepare mutation (appending notice after Prepare) -> INVALIDATED, requires attempt+1!
	mutatedPrompt := rendered.FinalPrompt + "\n[Late Middleware Notice]"
	if err := store.VerifyOutgoingPayload("req-1", 1, mutatedPrompt, tok); !errors.Is(err, ErrManifestMutated) {
		t.Fatalf("expected ErrManifestMutated, got %v", err)
	}
	invRec, _ := store.Get("req-1", 1)
	if invRec.State != StateInvalidated || len(invRec.AdmittedFacts) != 0 {
		t.Fatalf("expected INVALIDATED after mutation, got %+v", invRec)
	}

	// Re-using attempt=1 with new payload must fail with ErrAttemptRegression.
	rendered2 := sampleRender(t, tok, render.TokensBudget(128))
	if _, err := store.Prepare(PrepareRequest{
		RequestID: "req-1",
		Attempt:   1,
		Scope:     "tenant:prod",
		Rendered:  rendered2,
	}); !errors.Is(err, ErrAttemptRegression) {
		t.Fatalf("expected ErrAttemptRegression on reused attempt=1, got %v", err)
	}

	// 3. Re-prepare cleanly at attempt=2, dispatch, and admit with matching digest.
	rec2, err := store.Prepare(PrepareRequest{
		RequestID:       "req-1",
		Attempt:         2,
		SnapshotSeq:     4,
		ValidAt:         5,
		Scope:           "tenant:prod",
		PermissionEpoch: 1,
		ContextEpoch:    1,
		Rendered:        rendered,
	})
	if err != nil {
		t.Fatalf("Prepare attempt 2: %v", err)
	}
	if err := store.VerifyOutgoingPayload("req-1", 2, rendered.FinalPrompt, tok); err != nil {
		t.Fatalf("VerifyOutgoingPayload clean: %v", err)
	}
	dispRec, err := store.MarkDispatched("req-1", 2, true)
	if err != nil || dispRec.State != StateDispatched || len(dispRec.AdmittedFacts) != 0 {
		t.Fatalf("expected DISPATCHED with 0 admitted facts, got %+v err=%v", dispRec, err)
	}

	att2, err := NewSignedInEngineAttestation(
		testHMACKey,
		"in-engine-v1",
		tok.Capabilities().ID,
		"req-1",
		2,
		rendered.Tokenization.IDs,
		rec2.Manifest.PayloadByteLen,
		false,
		1,
		1,
	)
	if err != nil {
		t.Fatal(err)
	}
	admRec, err := store.RecordAdmission(AdmissionAck{
		RequestID:        "req-1",
		Attempt:          2,
		ConsumerVerified: true,
		Attestation:      &att2,
	})
	if err != nil {
		t.Fatalf("RecordAdmission: %v", err)
	}
	if admRec.State != StateAdmitted || len(admRec.AdmittedFacts) != 2 {
		t.Fatalf("expected ADMITTED with 2 facts, got %+v", admRec)
	}

	// Duplicate identical ACK is idempotent and does not double-append facts; unverified ACK on ADMITTED must fail!
	dupRec, err := store.RecordAdmissionWithAttestation(att2)
	if err != nil || len(dupRec.AdmittedFacts) != 2 || dupRec.DuplicateAckCount != 1 {
		t.Fatalf("unexpected duplicate ACK result: %+v err=%v", dupRec, err)
	}
	if _, err := store.RecordAdmission(AdmissionAck{
		RequestID:        "req-1",
		Attempt:          2,
		ConsumerVerified: false,
	}); !errors.Is(err, ErrConflictingAck) {
		t.Fatalf("expected ErrConflictingAck when trying to downgrade ADMITTED to UNVERIFIED_SENT, got %v", err)
	}

	// Unattested ConsumerVerified=true without signed Attestation MUST fail closed with ErrInsufficientAssurance!
	if _, err := store.RecordAdmission(AdmissionAck{
		RequestID:           "req-1",
		Attempt:             2,
		AcceptedTokenDigest: rec2.Manifest.CompleteTokenDigest,
		ConsumerVerified:    true,
	}); !errors.Is(err, ErrInsufficientAssurance) {
		t.Fatalf("expected ErrInsufficientAssurance on unattested ConsumerVerified=true, got %v", err)
	}

	// Offline L0_ESTIMATED manifest (ByteEstimator) MUST NEVER promote to L3_ADMITTED even with HMAC key!
	l0Rendered := sampleRender(t, render.NewByteEstimator(), render.FullBudget(0))
	if _, err := store.Prepare(PrepareRequest{
		RequestID: "req-l0-est",
		Attempt:   1,
		Scope:     "tenant:prod",
		Rendered:  l0Rendered,
	}); err != nil {
		t.Fatal(err)
	}
	l0Att, _ := NewSignedInEngineAttestation(testHMACKey, "in-engine-v1", l0Rendered.Tokenization.TokenizerID, "req-l0-est", 1, l0Rendered.Tokenization.IDs, len(l0Rendered.FinalPrompt), false, 1, 1)
	if _, err := store.RecordAdmissionWithAttestation(l0Att); !errors.Is(err, ErrInsufficientAssurance) {
		t.Fatalf("expected ErrInsufficientAssurance promoting L0_ESTIMATED manifest to L3, got %v", err)
	}

	// 4. Unverified downstream consumer stays UNVERIFIED_SENT with 0 facts delivered.
	_, err = store.Prepare(PrepareRequest{
		RequestID: "req-unverified",
		Attempt:   1,
		Scope:     "tenant:prod",
		Rendered:  rendered,
	})
	if err != nil {
		t.Fatal(err)
	}
	unvRec, err := store.RecordAdmission(AdmissionAck{
		RequestID:           "req-unverified",
		Attempt:             1,
		AcceptedTokenDigest: rec2.Manifest.CompleteTokenDigest,
		PermissionEpoch:     1,
		ContextEpoch:        1,
		ConsumerVerified:    false,
	})
	if err != nil || unvRec.State != StateUnverifiedSent || len(unvRec.AdmittedFacts) != 0 {
		t.Fatalf("expected UNVERIFIED_SENT with 0 facts, got %+v err=%v", unvRec, err)
	}

	// 5. Digest mismatch fails closed with 0 facts admitted.
	_, err = store.Prepare(PrepareRequest{
		RequestID: "req-bad-digest",
		Attempt:   1,
		Scope:     "tenant:prod",
		Rendered:  rendered,
	})
	if err != nil {
		t.Fatal(err)
	}
	badRec, err := store.RecordAdmission(AdmissionAck{
		RequestID:           "req-bad-digest",
		Attempt:             1,
		AcceptedTokenDigest: "0000deadbeef",
		PermissionEpoch:     1,
		ContextEpoch:        1,
		ConsumerVerified:    false,
	})
	if !errors.Is(err, ErrTokenDigestMismatch) || badRec.State != StateInvalidated || len(badRec.AdmittedFacts) != 0 {
		t.Fatalf("expected ErrTokenDigestMismatch + INVALIDATED + 0 facts, got err=%v rec=%+v", err, badRec)
	}

	// 6. Scope epoch revocation invalidates previously ADMITTED/UNVERIFIED_SENT receipts in that scope.
	invCount, err := store.RevokeScopeEpoch("tenant:prod", 2)
	if err != nil || invCount < 2 {
		t.Fatalf("expected RevokeScopeEpoch to invalidate receipts, got count=%d err=%v", invCount, err)
	}
	afterRevoke, _ := store.Get("req-1", 2)
	if afterRevoke.State != StateInvalidated || len(afterRevoke.AdmittedFacts) != 0 {
		t.Fatalf("expected req-1 attempt 2 INVALIDATED with 0 usable facts after revocation, got %+v", afterRevoke)
	}

	// Verify journal persistence across Close & Reopen.
	if err := store.Verify(); err != nil {
		t.Fatalf("Verify journal: %v", err)
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, err := OpenStore(dir)
	if err != nil {
		t.Fatalf("Reopen store: %v", err)
	}
	defer reopened.Close()
	rLoaded, ok := reopened.Get("req-1", 2)
	if !ok || rLoaded.State != StateInvalidated || reopened.ScopePermissionEpoch("tenant:prod") != 2 {
		t.Fatalf("unexpected reopened state: ok=%v rec=%+v epoch=%d", ok, rLoaded, reopened.ScopePermissionEpoch("tenant:prod"))
	}
}

func TestSixFormalReceiptPropertiesAndJournalCrashRecovery(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	store, err := OpenStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := store.SetAttestationKey(testHMACKey); err != nil {
		t.Fatal(err)
	}
	store.BindPermissionEpochSource(lg.ScopeEpoch)
	store.BindFactPurgeChecker(lg.IsFactPurged)

	tok := render.NewMergePairTokenizer("exact-tok-v1", nil)
	rendered := sampleRender(t, tok, render.FullBudget(0))

	// Property 1 (Soundness) & Property 2 (Non-Vacuous Completeness):
	prep, err := store.Prepare(PrepareRequest{
		RequestID:       "prop-req-1",
		Attempt:         1,
		Scope:           "tenant:prod",
		PermissionEpoch: 1,
		ContextEpoch:    1,
		Rendered:        rendered,
	})
	if err != nil {
		t.Fatal(err)
	}
	if prep.Assurance != L1_TOKENIZED {
		t.Fatalf("expected L1_TOKENIZED on exact tokenizer prepare, got %s", prep.Assurance)
	}

	att, err := NewSignedInEngineAttestation(
		testHMACKey,
		"in-engine-test",
		tok.Capabilities().ID,
		"prop-req-1",
		1,
		rendered.Tokenization.IDs,
		len(rendered.FinalPrompt),
		false,
		1,
		1,
	)
	if err != nil {
		t.Fatal(err)
	}
	adm, err := store.RecordAdmissionWithAttestation(att)
	if err != nil {
		t.Fatalf("RecordAdmissionWithAttestation: %v", err)
	}
	if adm.State != StateAdmitted || adm.Assurance != L3_ADMITTED {
		t.Fatalf("expected ADMITTED at L3_ADMITTED, got state=%s assurance=%s", adm.State, adm.Assurance)
	}
	// Completeness: MUST equal all 2 eligible complete groups (never vacuously empty!).
	if len(adm.AdmittedFacts) != len(rendered.GroupSpans) || len(adm.AdmittedFacts) != 2 {
		t.Fatalf("completeness violated: got %d admitted facts, want %d", len(adm.AdmittedFacts), len(rendered.GroupSpans))
	}

	// Property 3 (Idempotency): duplicate L3 attestation leaves AdmittedFacts count == 2.
	admDup, err := store.RecordAdmissionWithAttestation(att)
	if err != nil || len(admDup.AdmittedFacts) != 2 || admDup.DuplicateAckCount != 1 {
		t.Fatalf("idempotency violated: %+v err=%v", admDup, err)
	}

	// Property 4 (Isolation): ACK for unrelated request or wrong attempt never mutates prop-req-1.
	otherAtt, _ := NewSignedInEngineAttestation(testHMACKey, "in-engine-test", tok.Capabilities().ID, "other-req", 99, rendered.Tokenization.IDs, len(rendered.FinalPrompt), false, 1, 1)
	if _, err := store.RecordAdmissionWithAttestation(otherAtt); !errors.Is(err, ErrReceiptNotFound) {
		t.Fatalf("expected ErrReceiptNotFound for unknown request, got %v", err)
	}
	checkIsolated, _ := store.Get("prop-req-1", 1)
	if checkIsolated.State != StateAdmitted || len(checkIsolated.AdmittedFacts) != 2 {
		t.Fatalf("isolation violated on prop-req-1: %+v", checkIsolated)
	}

	// Property 6 (Live Pre-Dispatch & Pre-Admit Permission Re-Check against authoritative factlog!):
	_, _ = store.Prepare(PrepareRequest{
		RequestID:       "prop-predispatch-revoke",
		Attempt:         1,
		Scope:           "tenant:prod",
		PermissionEpoch: 1,
		ContextEpoch:    1,
		Rendered:        rendered,
	})
	// Rotate epoch in factlog BEFORE MarkDispatched -> MarkDispatched must immediately reject & invalidate!
	if _, _, err := lg.RotateScopeEpoch("tenant:prod", "rot-live-1"); err != nil {
		t.Fatal(err)
	}
	if _, err := store.MarkDispatched("prop-predispatch-revoke", 1, true); !errors.Is(err, ErrEpochMismatch) {
		t.Fatalf("expected pre-dispatch permission check to reject with ErrEpochMismatch, got %v", err)
	}
	revDisp, _ := store.Get("prop-predispatch-revoke", 1)
	if revDisp.State != StateInvalidated {
		t.Fatalf("expected INVALIDATED on pre-dispatch epoch revocation, got %s", revDisp.State)
	}

	// Also verify Prepare -> Dispatch -> RotateEpoch -> Admit rejects at pre-admit check!
	_, _ = store.Prepare(PrepareRequest{
		RequestID:       "prop-preadmit-revoke",
		Attempt:         1,
		Scope:           "tenant:prod",
		PermissionEpoch: 2,
		ContextEpoch:    1,
		Rendered:        rendered,
	})
	if _, err := store.MarkDispatched("prop-preadmit-revoke", 1, true); err != nil {
		t.Fatalf("MarkDispatched at epoch 2: %v", err)
	}
	if _, _, err := lg.RotateScopeEpoch("tenant:prod", "rot-live-2"); err != nil {
		t.Fatal(err)
	}
	attEp2, _ := NewSignedInEngineAttestation(testHMACKey, "in-engine-test", tok.Capabilities().ID, "prop-preadmit-revoke", 1, rendered.Tokenization.IDs, len(rendered.FinalPrompt), false, 2, 1)
	if _, err := store.RecordAdmissionWithAttestation(attEp2); !errors.Is(err, ErrEpochMismatch) {
		t.Fatalf("expected pre-admit permission check to reject with ErrEpochMismatch, got %v", err)
	}

	// Verify PurgeFact blocks in-flight Prepare -> Purge -> Admit and invalidates ADMITTED receipts!
	_, _ = store.Prepare(PrepareRequest{
		RequestID: "prop-purge-block", Attempt: 1, Scope: "tenant:prod",
		PermissionEpoch: 3, ContextEpoch: 1, Rendered: rendered,
	})
	if _, err := lg.PurgeFact("f1", "tenant:prod", "legal-erasure", ""); err != nil {
		t.Fatal(err)
	}
	attPurge, _ := NewSignedInEngineAttestation(testHMACKey, "in-engine-test", tok.Capabilities().ID, "prop-purge-block", 1, rendered.Tokenization.IDs, len(rendered.FinalPrompt), false, 3, 1)
	if _, err := store.RecordAdmissionWithAttestation(attPurge); !errors.Is(err, ErrPurgedFact) {
		t.Fatalf("expected ErrPurgedFact on Prepare -> PurgeFact -> Admit, got %v", err)
	}
	if _, err := store.InvalidatePurgedFact("tenant:prod", "f1"); err != nil {
		t.Fatal(err)
	}
	_ = store.Close()

	// Property 5 (Durable Crash Recovery & Read-Only Torn-Tail Non-Mutation):
	jPath := filepath.Join(dir, "receipts.jsonl")
	cleanJournal, err := os.ReadFile(jPath)
	if err != nil {
		t.Fatal(err)
	}
	tornJournal := append(append([]byte(nil), cleanJournal...), []byte(`{"kind":"receipt","crc32":123`)...)
	if err := os.WriteFile(jPath, tornJournal, 0o644); err != nil {
		t.Fatal(err)
	}
	// OpenStoreReadOnly MUST fail closed on torn tail WITHOUT truncating the file on disk!
	if roStore, err := OpenStoreReadOnly(dir); !errors.Is(err, ErrCorruptReceiptJournal) {
		if roStore != nil {
			_ = roStore.Close()
		}
		t.Fatalf("expected OpenStoreReadOnly to reject torn tail with ErrCorruptReceiptJournal, got %v", err)
	}
	afterRO, _ := os.ReadFile(jPath)
	if len(afterRO) != len(tornJournal) {
		t.Fatalf("OpenStoreReadOnly mutated torn journal on disk (%d -> %d)", len(tornJournal), len(afterRO))
	}
	recovStore, err := OpenStore(dir)
	if err != nil {
		t.Fatalf("expected clean torn-tail recovery on receipt journal, got %v", err)
	}
	if !recovStore.DidTruncateIncompleteTail() {
		t.Fatalf("expected DidTruncateIncompleteTail()==true")
	}
	_ = recovStore.Close()

	// Mid-journal corruption must fail closed.
	corruptMid := append([]byte(nil), cleanJournal...)
	corruptMid[12] ^= 0xFF
	if err := os.WriteFile(jPath, corruptMid, 0o644); err != nil {
		t.Fatal(err)
	}
	if badStore, err := OpenStore(dir); !errors.Is(err, ErrCorruptReceiptJournal) {
		if badStore != nil {
			_ = badStore.Close()
		}
		t.Fatalf("expected ErrCorruptReceiptJournal on mid-journal corruption, got %v", err)
	}
}

func TestMultiTurnL4ContextSummarizationAndPostAdditionWindowEviction(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	res, err := lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "fact-A", Op: factlog.OpAssert, Entity: "billing", Attribute: "late_fee",
				Value: "2.5", Unit: "%", Polarity: "affirmative", Exception: "waived first 5 days",
				ProvenanceURI: "doc://terms", ProvenanceRev: "v1", ByteSpan: [2]int64{0, 20},
				Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "fact-B", Op: factlog.OpAssert, Entity: "billing", Attribute: "currency",
				Value: "JPY", Unit: "ISO", Polarity: "affirmative", Exception: "domestic only",
				ProvenanceURI: "doc://terms", ProvenanceRev: "v1", ByteSpan: [2]int64{21, 40},
				Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	groupA := render.GroupFromRevision(res.Revisions[0], true)
	groupB := render.GroupFromRevision(res.Revisions[1], false)

	tok := render.NewMergePairTokenizer("exact-l4-tok", nil)
	renderer := render.NewRenderer(tok)
	store := NewMemoryStore()
	_ = store.SetAttestationKey(testHMACKey)
	store.BindPermissionEpochSource(lg.ScopeEpoch)
	store.BindFactPurgeChecker(lg.IsFactPurged)

	// Turn 1: Admit fact-A at L3_ADMITTED.
	t1Render, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Late fee?", Format: render.FormatProse,
		Budget: render.FullBudget(0), Groups: []render.AtomicFactGroup{groupA},
	})
	if err != nil {
		t.Fatal(err)
	}
	t1Rec, _ := store.Prepare(PrepareRequest{
		RequestID: "turn-1", Attempt: 1, Scope: "prod", PermissionEpoch: 1, ContextEpoch: 1, ModelID: "m1", Rendered: t1Render,
	})
	t1Att, _ := NewSignedInEngineAttestation(
		testHMACKey, "in-eng", tok.Capabilities().ID, "turn-1", 1, t1Render.Tokenization.IDs, len(t1Render.FinalPrompt), false, 1, 1,
	)
	t1Rec, err = store.RecordAdmissionWithAttestation(t1Att)
	if err != nil {
		t.Fatal(err)
	}

	// Turn 2: Admit fact-B at L3_ADMITTED in a window large enough to hold Turn 1 + Turn 2 + short Turn 3.
	win := NewConversationWindow("sess-1", "prod", "m1", "tmpl-v1", t1Render.TotalTokens*3)
	win.AppendAdmittedTurn(1, t1Rec, t1Render.FinalPrompt, t1Render.Tokenization.IDs)

	t2Render, _ := renderer.Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Currency?", Format: render.FormatProse,
		Budget: render.FullBudget(0), Groups: []render.AtomicFactGroup{groupB},
	})
	t2Rec, _ := store.Prepare(PrepareRequest{
		RequestID: "turn-2", Attempt: 1, Scope: "prod", PermissionEpoch: 1, ContextEpoch: 1, ModelID: "m1", Rendered: t2Render,
	})
	t2Att, _ := NewSignedInEngineAttestation(
		testHMACKey, "in-eng", tok.Capabilities().ID, "turn-2", 1, t2Render.Tokenization.IDs, len(t2Render.FinalPrompt), false, 1, 1,
	)
	t2Rec, _ = store.RecordAdmissionWithAttestation(t2Att)
	win.AppendAdmittedTurn(2, t2Rec, t2Render.FinalPrompt, t2Render.Tokenization.IDs)

	// Short Turn 2.5 query about fact-A while Turn 1 is STILL verbatim inside ContextWindowLimitTokens:
	// Verify L4_CONTEXT_PRESENT == true!
	shortTurnRes, shortProofs, err := PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, win, render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Short?", Format: render.FormatProse, Budget: render.FullBudget(0),
	}, []render.AtomicFactGroup{groupA})
	if err != nil {
		t.Fatal(err)
	}
	if len(shortProofs) != 1 || !shortProofs[0].Present || shortProofs[0].Assurance != L4_CONTEXT_PRESENT {
		t.Fatalf("expected L4_CONTEXT_PRESENT when Turn 1 survives post-addition window, got %+v", shortProofs)
	}
	if len(shortTurnRes.AdmittedGroups) != 0 {
		t.Fatalf("expected 0 re-supplied groups when L4_CONTEXT_PRESENT holds, got %d", len(shortTurnRes.AdmittedGroups))
	}

	// Post-addition sliding-window check: Fact-A IS present in win at Turn start, BUT Turn t's long query pushes total tokens
	// over ContextWindowLimitTokens, evicting Turn 1 from the sliding window!
	longQuery := strings.Repeat("detailed_audit_clause_", 14) // pushes Turn1+Turn2+Turn3 over window limit while Turn3+fact-A fits!
	evictTurnRes, evictProofs, err := PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, win, render.RenderRequest{
		SystemPrompt: "S", UserQuery: longQuery, Format: render.FormatProse, Budget: render.FullBudget(0),
	}, []render.AtomicFactGroup{groupA})
	if err != nil {
		t.Fatalf("PlanTurnEvidenceWithL4Context on post-addition overflow: %v", err)
	}
	if evictProofs[0].Present || evictProofs[0].Reason != ReasonSlidingWindowEviction {
		t.Fatalf("expected post-addition sliding window eviction detection, got %+v", evictProofs[0])
	}
	if len(evictTurnRes.AdmittedGroups) != 1 || evictTurnRes.AdmittedGroups[0].FactID != "fact-A" {
		t.Fatalf("expected fact-A to be automatically re-supplied in Turn t after post-addition eviction, got %+v", evictTurnRes.AdmittedGroups)
	}

	// If ContextWindowLimitTokens is too small to fit even Turn t + mandatory fact-A alone -> fail closed!
	tinyWin := NewConversationWindow("sess-tiny", "prod", "m1", "tmpl-v1", 20)
	tinyWin.AppendAdmittedTurn(1, t1Rec, t1Render.FinalPrompt, t1Render.Tokenization.IDs)
	if _, _, err := PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, tinyWin, render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Late fee?", Format: render.FormatProse, Budget: render.FullBudget(0),
	}, []render.AtomicFactGroup{groupA}); !errors.Is(err, render.ErrInsufficientBudget) {
		t.Fatalf("expected ErrInsufficientBudget when mandatory re-supplied fact exceeds window limit, got %v", err)
	}

	// Multi-turn summarization check: Turn 3 summarizes Turn 1 (dropping verbatim fact-A span), Turn 4 queries fact-A ->
	// uketori MUST detect ReasonHistorySummarization and re-supply fact-A in full!
	win.SummarizeHistory(1, "[Summary: user asked about fees]", []uint32{1, 2, 3, 4})
	t4Res, t4Proofs, err := PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, win, render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Exact late fee & 5-day waiver?", Format: render.FormatProse, Budget: render.FullBudget(0),
	}, []render.AtomicFactGroup{groupA})
	if err != nil {
		t.Fatal(err)
	}
	if t4Proofs[0].Present || t4Proofs[0].Reason != ReasonHistorySummarization {
		t.Fatalf("expected ReasonHistorySummarization on Turn 4, got %+v", t4Proofs[0])
	}
	if len(t4Res.AdmittedGroups) != 1 || t4Res.AdmittedGroups[0].FactID != "fact-A" {
		t.Fatalf("expected Turn 4 to re-supply full atomic fact-A after summarization, got %+v", t4Res.AdmittedGroups)
	}
}
