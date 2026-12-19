package receipt

import (
	"errors"
	"testing"

	"github.com/RNA4219/uketori/factlog"
	"github.com/RNA4219/uketori/render"
)

func TestReconcileHealsEpochRotationPurgeAndOrphanCrashGaps(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	ing, err := lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "f-ep", Op: factlog.OpAssert, Entity: "svc", Attribute: "timeout",
				Value: "30", Unit: "s", Polarity: "affirmative", Exception: "batch 120s",
				ProvenanceURI: "doc://svc", ProvenanceRev: "v1", ByteSpan: [2]int64{0, 16},
				Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "f-purge", Op: factlog.OpAssert, Entity: "user", Attribute: "email",
				Value: "alice@example.invalid", Unit: "addr", Polarity: "affirmative", Exception: "none",
				ProvenanceURI: "doc://pii", ProvenanceRev: "v1", ByteSpan: [2]int64{0, 21},
				Scope: "pii", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	gProd := render.GroupFromRevision(ing.Revisions[0], true)
	gPII := render.GroupFromRevision(ing.Revisions[1], true)

	tok := render.NewMergePairTokenizer("reconcile-tok-v1", nil)
	renderer := render.NewRenderer(tok)

	store, err := OpenStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := store.SetAttestationKey(testHMACKey); err != nil {
		t.Fatal(err)
	}

	// Admit prod receipt (SnapshotSeq=ing.Seq) and PII receipt, plus leave one PREPARED receipt in prod
	// and one future-SnapshotSeq orphan receipt (simulating WAL rollback/unflushed tail crash).
	rProd, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Timeout?", Format: render.FormatProse, Budget: render.FullBudget(0),
		Groups: []render.AtomicFactGroup{gProd},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.Prepare(PrepareRequest{
		RequestID: "req-prod-admitted", Attempt: 1, SnapshotSeq: ing.Seq, ValidAt: 10,
		Scope: "prod", PermissionEpoch: 1, ContextEpoch: 1, Rendered: rProd,
	}); err != nil {
		t.Fatal(err)
	}
	attProd, _ := NewSignedInEngineAttestation(testHMACKey, "in-eng", tok.Capabilities().ID, "req-prod-admitted", 1, rProd.Tokenization.IDs, len(rProd.FinalPrompt), false, 1, 1)
	if _, err := store.RecordAdmissionWithAttestation(attProd); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Prepare(PrepareRequest{
		RequestID: "req-prod-prepared", Attempt: 1, SnapshotSeq: ing.Seq, ValidAt: 10,
		Scope: "prod", PermissionEpoch: 1, ContextEpoch: 1, Rendered: rProd,
	}); err != nil {
		t.Fatal(err)
	}

	rPII, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Email?", Format: render.FormatProse, Budget: render.FullBudget(0),
		Groups: []render.AtomicFactGroup{gPII},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.Prepare(PrepareRequest{
		RequestID: "req-pii-admitted", Attempt: 1, SnapshotSeq: ing.Seq, ValidAt: 10,
		Scope: "pii", PermissionEpoch: 1, ContextEpoch: 1, Rendered: rPII,
	}); err != nil {
		t.Fatal(err)
	}
	attPII, _ := NewSignedInEngineAttestation(testHMACKey, "in-eng", tok.Capabilities().ID, "req-pii-admitted", 1, rPII.Tokenization.IDs, len(rPII.FinalPrompt), false, 1, 1)
	if _, err := store.RecordAdmissionWithAttestation(attPII); err != nil {
		t.Fatal(err)
	}

	// Inject a receipt claiming SnapshotSeq=999 (> WAL seq) to simulate WAL tail rollback / crash drift.
	if _, err := store.Prepare(PrepareRequest{
		RequestID: "req-future-orphan", Attempt: 1, SnapshotSeq: 999, ValidAt: 10,
		Scope: "other", PermissionEpoch: 1, ContextEpoch: 1, Rendered: rProd,
	}); err != nil {
		t.Fatal(err)
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}

	// Simulate two-store crash gap: commit RotateScopeEpoch("prod") and PurgeFact("f-purge", "pii")
	// to factlog WAL WITHOUT opening or updating receipts.jsonl!
	newEp, _, err := lg.RotateScopeEpoch("prod", "crash-rot-1")
	if err != nil || newEp != 2 {
		t.Fatalf("RotateScopeEpoch: ep=%d err=%v", newEp, err)
	}
	if _, err := lg.PurgeFact("f-purge", "pii", "gdpr", "crash-purge-1"); err != nil {
		t.Fatalf("PurgeFact: %v", err)
	}

	// Read-only consistency check MUST fail closed detecting all 3 drift classes without mutating disk.
	roBefore, err := OpenStoreReadOnly(dir)
	if err != nil {
		t.Fatal(err)
	}
	chkBefore, chkErr := roBefore.CheckConsistencyWithFactLog(lg)
	_ = roBefore.Close()
	if !errors.Is(chkErr, ErrStoreOutOfSync) || !errors.Is(chkErr, ErrEpochMismatch) || !errors.Is(chkErr, ErrPurgedFact) {
		t.Fatalf("expected CheckConsistencyWithFactLog to wrap ErrStoreOutOfSync+ErrEpochMismatch+ErrPurgedFact, got %v (rep=%+v)", chkErr, chkBefore)
	}
	if chkBefore.Clean || chkBefore.SyncedScopeEpochs != 1 || chkBefore.SyncedPurgedFacts != 1 || chkBefore.InvalidatedOrphanReceipts != 1 {
		t.Fatalf("unexpected pre-reconcile drift report: %+v", chkBefore)
	}

	// Open writable receipt store and run ReconcileWithFactLog (even with live callbacks bound first!).
	wStore, err := OpenStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	wStore.BindPermissionEpochSource(lg.ScopeEpoch)
	wStore.BindFactPurgeChecker(lg.IsFactPurged)

	rep, err := wStore.ReconcileWithFactLog(lg)
	if err != nil {
		_ = wStore.Close()
		t.Fatalf("ReconcileWithFactLog: %v", err)
	}
	if rep.Clean || rep.SyncedScopeEpochs != 1 || rep.SyncedPurgedFacts != 1 ||
		rep.InvalidatedEpochReceipts != 2 || rep.InvalidatedPurgedReceipts != 1 || rep.InvalidatedOrphanReceipts != 1 ||
		rep.TotalInvalidatedReceipts != 4 {
		_ = wStore.Close()
		t.Fatalf("unexpected reconcile report: %+v", rep)
	}

	// Persisted scope epoch MUST match WAL epoch 2 exactly (never bumped to 3!).
	if gotEp := wStore.ScopePermissionEpoch("prod"); gotEp != 2 {
		_ = wStore.Close()
		t.Fatalf("expected reconciled prod epoch == 2, got %d", gotEp)
	}

	// Second reconcile call MUST be idempotent (Clean: true, 0 mutations).
	rep2, err := wStore.ReconcileWithFactLog(lg)
	if err != nil || !rep2.Clean || rep2.TotalInvalidatedReceipts != 0 {
		_ = wStore.Close()
		t.Fatalf("expected idempotent clean second reconcile, got rep=%+v err=%v", rep2, err)
	}
	if err := wStore.Close(); err != nil {
		t.Fatal(err)
	}

	// Reopen strictly read-only from disk: every drifted receipt MUST be durably INVALIDATED with 0 admitted facts,
	// and CheckConsistencyWithFactLog MUST pass cleanly!
	roAfter, err := OpenStoreReadOnly(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer roAfter.Close()
	if err := roAfter.Verify(); err != nil {
		t.Fatalf("Verify after reconcile: %v", err)
	}
	chkAfter, err := roAfter.CheckConsistencyWithFactLog(lg)
	if err != nil || !chkAfter.Clean {
		t.Fatalf("expected clean read-only consistency after reconcile, got rep=%+v err=%v", chkAfter, err)
	}
	for _, id := range []string{"req-prod-admitted", "req-prod-prepared", "req-pii-admitted", "req-future-orphan"} {
		r, ok := roAfter.Get(id, 1)
		if !ok || r.State != StateInvalidated || len(r.AdmittedFacts) != 0 {
			t.Fatalf("expected receipt %s durably INVALIDATED with 0 facts, got ok=%v rec=%+v", id, ok, r)
		}
	}
}
