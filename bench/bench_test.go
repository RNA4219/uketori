package bench

import "testing"

func TestRunAllFalsificationBenchmarks(t *testing.T) {
	rep, err := RunAll()
	if err != nil {
		t.Fatalf("RunAll error: %v", err)
	}
	if !rep.Bitemporal.Passed {
		t.Fatalf("Bitemporal benchmark failed: %+v", rep.Bitemporal)
	}
	if rep.Bitemporal.UketoriMismatches != 0 || rep.Bitemporal.LatestOnlyTemporalBaselineMismatches != 16 {
		t.Fatalf("expected 0 vs 16 mismatches, got %d vs %d",
			rep.Bitemporal.UketoriMismatches, rep.Bitemporal.LatestOnlyTemporalBaselineMismatches)
	}
	if !rep.ReceiptMatrix.Passed || rep.ReceiptMatrix.UketoriPhantomDeliveryViolations != 0 ||
		rep.ReceiptMatrix.EarlyCommitLedgerBaselineViolations == 0 {
		t.Fatalf("Receipt mutation matrix failed: %+v", rep.ReceiptMatrix)
	}
	if !rep.StaleCorpusEpoch.Passed || rep.StaleCorpusEpoch.UketoriStaleCurrentReads != 0 ||
		rep.StaleCorpusEpoch.StaleCorpusDictBaselineStaleReads == 0 {
		t.Fatalf("Stale corpus/epoch benchmark failed: %+v", rep.StaleCorpusEpoch)
	}
	if !rep.IndexParity.Passed || rep.IndexParity.TopKDiscrepancies != 0 {
		t.Fatalf("Index parity benchmark failed: %+v", rep.IndexParity)
	}
	if !rep.RendererBudgets.Passed || rep.RendererBudgets.BudgetsTested != 11 {
		t.Fatalf("Renderer budgets benchmark failed: %+v", rep.RendererBudgets)
	}
	if !rep.MultiTurnContext.Passed {
		t.Fatalf("Multi-turn L4 context benchmark failed: %+v", rep.MultiTurnContext)
	}
	if !rep.ClosureSelection.Passed {
		t.Fatalf("Dependency-closed selection benchmark failed: %+v", rep.ClosureSelection)
	}
	if !rep.FilterBreakEven.Passed {
		t.Fatalf("Filter break-even 1k/10k/100k benchmark failed: %+v", rep.FilterBreakEven)
	}
	if !rep.AllPassed {
		t.Fatalf("expected AllPassed=true, got false")
	}
}
