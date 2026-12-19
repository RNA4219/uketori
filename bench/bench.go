package bench

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/RNA4219/uketori/adapter"
	"github.com/RNA4219/uketori/factlog"
	"github.com/RNA4219/uketori/index"
	"github.com/RNA4219/uketori/planner"
	"github.com/RNA4219/uketori/receipt"
	"github.com/RNA4219/uketori/render"
)

// SuiteReport aggregates deterministic results across all falsification benchmarks.
type SuiteReport struct {
	EngineVersion    string                      `json:"engine_version"`
	AllPassed        bool                        `json:"all_passed"`
	Bitemporal       BitemporalBenchReport       `json:"bitemporal_gold_matrix"`
	ReceiptMatrix    ReceiptBenchReport          `json:"delivery_receipt_mutation_matrix"`
	StaleCorpusEpoch StaleEpochBenchReport       `json:"same_id_update_and_epoch_rotation"`
	IndexParity      IndexBenchReport            `json:"accelerated_index_vs_bruteforce"`
	RendererBudgets  RendererBenchReport         `json:"header_amortized_renderer_budgets"`
	MultiTurnContext MultiTurnContextBenchReport `json:"multi_turn_l4_context_membership"`
	ClosureSelection ClosureSelectionBenchReport `json:"dependency_closed_evidence_selection"`
	FilterBreakEven  FilterBreakEvenBenchReport  `json:"binary_fuse8_break_even_1k_10k_100k"`
}

// BitemporalBenchReport summarizes Benchmark 1 (55-cell gold table + multi-authority conflict).
type BitemporalBenchReport struct {
	TotalCells                           int  `json:"total_cells"`
	UketoriMismatches                    int  `json:"uketori_mismatches"`
	LatestOnlyTemporalBaselineMismatches int  `json:"latest_only_temporal_baseline_mismatches"`
	MultiAuthorityConflictPreserved      bool `json:"multi_authority_conflict_preserved"`
	V5SequenceVerified                   bool `json:"v5_sequence_verified"`
	V7BoundaryVerified                   bool `json:"v7_boundary_verified"`
	Passed                               bool `json:"passed"`
}

// ReceiptBenchReport summarizes Benchmark 2 (200+ state Delivery Receipt mutation matrix).
type ReceiptBenchReport struct {
	TotalStates                          int  `json:"total_states"`
	UketoriPhantomDeliveryViolations     int  `json:"uketori_phantom_delivery_violations"`
	EarlyCommitLedgerBaselineViolations  int  `json:"early_commit_ledger_baseline_violations"`
	Notice64Vs160Verified                bool `json:"notice_64_vs_160_verified"`
	UnverifiedConsumerZeroAdmitted       bool `json:"unverified_consumer_zero_admitted"`
	DuplicateAckIdempotent               bool `json:"duplicate_ack_idempotent"`
	CompletenessNonEmptyAdmittedStates   int  `json:"completeness_non_empty_admitted_states"`
	EqualLengthTokenMutationRejected     bool `json:"equal_length_token_mutation_rejected"`
	Passed                               bool `json:"passed"`
}

// StaleEpochBenchReport summarizes Benchmark 3 (same-ID updates & scope/context epoch rotation).
type StaleEpochBenchReport struct {
	UpdateIterations                   int  `json:"update_iterations"`
	UketoriStaleCurrentReads           int  `json:"uketori_stale_current_reads"`
	UketoriHistoricalAsOfMismatches    int  `json:"uketori_historical_asof_mismatches"`
	UketoriRevokedEpochAdmissions      int  `json:"uketori_revoked_epoch_admissions"`
	StaleCorpusDictBaselineStaleReads  int  `json:"stale_corpus_dict_baseline_stale_reads"`
	Passed                             bool `json:"passed"`
}

// IndexBenchReport summarizes Benchmark 4 (BinaryFuse8 + Hybrid Postings + Block-Max WAND vs BruteForce BM25F).
type IndexBenchReport struct {
	CorpusRevisions            int                    `json:"corpus_revisions"`
	QueriesEvaluated           int                    `json:"queries_evaluated"`
	TopKDiscrepancies          int                    `json:"top_k_discrepancies"`
	OutOfScopeLeakDiscrepancy  int                    `json:"out_of_scope_leak_discrepancy"`
	EliasFanoOracleRoundtrips  int                    `json:"elias_fano_oracle_roundtrips"`
	EliasFanoOracleFailures    int                    `json:"elias_fano_oracle_failures"`
	BinaryFuse8MeasuredFPR     float64                `json:"binary_fuse8_measured_fpr"`
	SkippedDocsByPruning       int                    `json:"skipped_docs_by_pruning"`
	SkippedPostingsByPruning   int                    `json:"skipped_postings_by_pruning"`
	SkippedBlocksByPruning     int                    `json:"skipped_blocks_by_pruning"`
	EvaluatedDocs              int                    `json:"evaluated_docs"`
	ConfidenceGateVerified     bool                   `json:"confidence_gate_verified"`
	AcceleratedQueriesPerSec   float64                `json:"accelerated_queries_per_sec"`
	BruteForceQueriesPerSec    float64                `json:"bruteforce_queries_per_sec"`
	MemoryStats                index.IndexMemoryStats `json:"memory_stats"`
	Passed                     bool                   `json:"passed"`
}

// BudgetOutcome records rendering behavior at one of the 11 standard budgets.
type BudgetOutcome struct {
	Budget              string            `json:"budget"`
	ChosenFormat        render.FormatKind `json:"chosen_format"`
	AdmittedGroups      int               `json:"admitted_groups"`
	AddedEvidenceTokens int               `json:"added_evidence_tokens"`
	TotalTokens         int               `json:"total_tokens"`
}

// RendererBenchReport summarizes Benchmark 5 (11 budgets 0..8192 + Full & header-amortized crossover).
type RendererBenchReport struct {
	BudgetsTested         int             `json:"budgets_tested"`
	Budget0AddedTokens    int             `json:"budget_0_added_tokens"`
	BudgetOverruns        int             `json:"budget_overruns"`
	BrokenAtomicGroups    int             `json:"broken_atomic_groups"`
	FormatAtSingleFact    render.FormatKind `json:"format_at_single_fact"`
	FormatAtTwentyFacts   render.FormatKind `json:"format_at_twenty_facts"`
	CrossoverObserved     bool            `json:"crossover_observed"`
	Outcomes              []BudgetOutcome `json:"outcomes"`
	Passed                bool            `json:"passed"`
}

// MultiTurnContextBenchReport summarizes Benchmark 6 (ADMITTED != L4_CONTEXT_PRESENT across summarization & window eviction).
type MultiTurnContextBenchReport struct {
	ScenariosEvaluated                      int  `json:"scenarios_evaluated"`
	UketoriOmittedDroppedEvidenceViolations int  `json:"uketori_omitted_dropped_evidence_violations"`
	PastAdmissionOmissionBaselineViolations int  `json:"past_admission_omission_baseline_violations"`
	PostAdditionWindowEvictionCaught        bool `json:"post_addition_window_eviction_caught"`
	SummarizationDropResupplied             bool `json:"summarization_drop_resupplied"`
	Passed                                  bool `json:"passed"`
}

// ClosureSelectionBenchReport summarizes Benchmark 7 (dependency and exception-closed subset optimization).
type ClosureSelectionBenchReport struct {
	BudgetTokens                     int      `json:"budget_tokens"`
	UketoriSelectedIDs               []string `json:"uketori_selected_ids"`
	UketoriAddedTokens               int      `json:"uketori_added_tokens"`
	NaiveTopKBaselineSelectedIDs     []string `json:"naive_topk_baseline_selected_ids"`
	NaiveTopKMissedMandatoryExcCount int      `json:"naive_topk_missed_mandatory_exception_count"`
	NonAdditiveBPERetokenizedVerified bool    `json:"non_additive_bpe_retokenized_verified"`
	Passed                           bool     `json:"passed"`
}

// FilterScaleMetric records lookup latency and break-even policy at one vocabulary scale (1k / 10k / 100k).
type FilterScaleMetric struct {
	VocabSize       int     `json:"vocab_size"`
	PolicyUsesFuse8 bool    `json:"policy_uses_fuse8"`
	MeasuredFPR     float64 `json:"measured_fpr"`
	DirectMapNsOp   float64 `json:"direct_map_ns_per_probe"`
	FuseGuardedNsOp float64 `json:"fuse_guarded_ns_per_probe"`
}

// FilterBreakEvenBenchReport summarizes Benchmark 8 (1k / 10k / 100k adaptive BinaryFuse8 break-even).
type FilterBreakEvenBenchReport struct {
	Scales                []FilterScaleMetric            `json:"scales"`
	SmallVocabBypassed1k  bool                           `json:"small_vocab_bypassed_1k"`
	LargeVocabEngaged10k  bool                           `json:"large_vocab_engaged_10k"`
	LargeVocabEngaged100k bool                           `json:"large_vocab_engaged_100k"`
	BootstrapSample       planner.PairedBootstrapResult  `json:"session_bootstrap_verification"`
	Passed                bool                           `json:"passed"`
}

// RunAll executes all 5 deterministic falsification benchmarks in temporary isolated directories.
func RunAll() (SuiteReport, error) {
	b1, err := runBitemporalBench()
	if err != nil {
		return SuiteReport{}, err
	}
	b2, err := runReceiptMutationMatrixBench()
	if err != nil {
		return SuiteReport{}, err
	}
	b3, err := runStaleCorpusAndEpochBench()
	if err != nil {
		return SuiteReport{}, err
	}
	b4, err := runIndexParityBench()
	if err != nil {
		return SuiteReport{}, err
	}
	b5, err := runRendererCrossoverBench()
	if err != nil {
		return SuiteReport{}, err
	}
	b6, err := runMultiTurnL4ContextBench()
	if err != nil {
		return SuiteReport{}, err
	}
	b7, err := runClosureSelectionBench()
	if err != nil {
		return SuiteReport{}, err
	}
	b8, err := runFilterBreakEvenBench()
	if err != nil {
		return SuiteReport{}, err
	}

	allOK := b1.Passed && b2.Passed && b3.Passed && b4.Passed && b5.Passed && b6.Passed && b7.Passed && b8.Passed
	return SuiteReport{
		EngineVersion:    "v0.2.1",
		AllPassed:        allOK,
		Bitemporal:       b1,
		ReceiptMatrix:    b2,
		StaleCorpusEpoch: b3,
		IndexParity:      b4,
		RendererBudgets:  b5,
		MultiTurnContext: b6,
		ClosureSelection: b7,
		FilterBreakEven:  b8,
	}, nil
}

func runBitemporalBench() (BitemporalBenchReport, error) {
	tmpDir, err := os.MkdirTemp("", "uketori-bench-bitemporal-*")
	if err != nil {
		return BitemporalBenchReport{}, err
	}
	defer os.RemoveAll(tmpDir)

	lg, err := factlog.Open(tmpDir)
	if err != nil {
		return BitemporalBenchReport{}, err
	}
	defer lg.Close()

	// Apply the exact 4 canonical mutations:
	// s=1: A on [0,10); s=2: B on [3,7); s=3: retract [5,6); s=4: C on [5,6).
	steps := []factlog.FactEvent{
		{FactID: "f-gold", Op: factlog.OpAssert, Entity: "e1", Attribute: "a1", Value: "A", Scope: "sc", ValidFrom: 0, ValidTo: 10},
		{FactID: "f-gold", Op: factlog.OpAssert, Entity: "e1", Attribute: "a1", Value: "B", Scope: "sc", ValidFrom: 3, ValidTo: 7},
		{FactID: "f-gold", Op: factlog.OpRetract, Entity: "e1", Attribute: "a1", Scope: "sc", ValidFrom: 5, ValidTo: 6},
		{FactID: "f-gold", Op: factlog.OpAssert, Entity: "e1", Attribute: "a1", Value: "C", Scope: "sc", ValidFrom: 5, ValidTo: 6},
	}
	for i, ev := range steps {
		if _, err := lg.Ingest(factlog.IngestRequest{
			ClientEventID: fmt.Sprintf("gold-step-%d", i+1),
			Events:        []factlog.FactEvent{ev},
		}); err != nil {
			return BitemporalBenchReport{}, err
		}
	}

	gold := []string{
		"-----------",
		"AAAAAAAAAA-",
		"AAABBBBAAA-",
		"AAABB-BAAA-",
		"AAABBCBAAA-",
	}

	uketoriBad := 0
	latestOnlyBad := 0
	total := 0

	// latest_only_temporal_baseline always queries latest system sequence s=4 regardless of historical known_seq.
	v5Actual := make([]string, 5)
	v7AtS4 := ""

	for s := uint64(0); s <= 4; s++ {
		for v := int64(0); v <= 10; v++ {
			total++
			want := string(gold[s][v])

			snap, err := lg.AsOf(factlog.AsOfQuery{ValidAt: v, KnownSeq: s, Scopes: []string{"sc"}})
			if err != nil {
				return BitemporalBenchReport{}, err
			}
			got := "-"
			if sl, ok := snap.Get("e1", "a1", "sc"); ok && sl.Status == factlog.StatusResolved && sl.Winner != nil {
				got = sl.Winner.Value
			}
			if got != want {
				uketoriBad++
			}
			if v == 5 {
				v5Actual[s] = got
			}
			if s == 4 && v == 7 {
				v7AtS4 = got
			}

			latestSnap, err := lg.AsOf(factlog.AsOfQuery{ValidAt: v, KnownSeq: 4, Scopes: []string{"sc"}})
			if err != nil {
				return BitemporalBenchReport{}, err
			}
			latestGot := "-"
			if sl, ok := latestSnap.Get("e1", "a1", "sc"); ok && sl.Status == factlog.StatusResolved && sl.Winner != nil {
				latestGot = sl.Winner.Value
			}
			if latestGot != want {
				latestOnlyBad++
			}
		}
	}

	// Verify multi-authority conflict preservation on an isolated slot.
	_, err = lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{FactID: "c1", Op: factlog.OpAssert, Entity: "e2", Attribute: "rate", Value: "10", Source: "src-a", AuthorityPriority: 5, Scope: "sc", ValidFrom: 0, ValidTo: 10},
			{FactID: "c2", Op: factlog.OpAssert, Entity: "e2", Attribute: "rate", Value: "20", Source: "src-b", AuthorityPriority: 5, Scope: "sc", ValidFrom: 0, ValidTo: 10},
		},
	})
	if err != nil {
		return BitemporalBenchReport{}, err
	}
	cSnap, err := lg.AsOf(factlog.AsOfQuery{ValidAt: 5, LatestKnown: true, Scopes: []string{"sc"}})
	if err != nil {
		return BitemporalBenchReport{}, err
	}
	cSlot, ok := cSnap.Get("e2", "rate", "sc")
	conflictOK := ok && cSlot.Status == factlog.StatusConflict && cSlot.Winner == nil && len(cSlot.Candidates) == 2

	v5OK := v5Actual[0] == "-" && v5Actual[1] == "A" && v5Actual[2] == "B" && v5Actual[3] == "-" && v5Actual[4] == "C"
	v7OK := v7AtS4 == "A"

	passed := total == 55 && uketoriBad == 0 && latestOnlyBad == 16 && conflictOK && v5OK && v7OK
	return BitemporalBenchReport{
		TotalCells:                           total,
		UketoriMismatches:                    uketoriBad,
		LatestOnlyTemporalBaselineMismatches: latestOnlyBad,
		MultiAuthorityConflictPreserved:      conflictOK,
		V5SequenceVerified:                   v5OK,
		V7BoundaryVerified:                   v7OK,
		Passed:                               passed,
	}, nil
}

func runReceiptMutationMatrixBench() (ReceiptBenchReport, error) {
	benchHMACKey := []byte("uketori-bench-hmac-secret-key32!")
	tok := render.NewMergePairTokenizer("bench-exact-matrix-v1", []string{
		"For entity ",
		"attribute ",
		" has polarity=",
		"affirmative",
		"negative",
		", value=",
		", unit=",
		", exception=",
		", provenance=",
		"[Evidence]\n",
		"[Notice] Partial window active.\n",
		"- Fact ",
	})
	renderer := render.NewRenderer(tok)

	candidates := []render.AtomicFactGroup{
		{
			FactID:        "f1",
			RevDigest:     "r1",
			Entity:        "s",
			Attribute:     "limit",
			Value:         "11",
			Unit:          "ms",
			Polarity:      "affirmative",
			Exception:     "cold",
			ProvenanceURI: "u",
			ProvenanceRev: "1",
			ByteSpan:      [2]int64{0, 9},
		},
		{
			FactID:        "f2",
			RevDigest:     "r2",
			Entity:        "s",
			Attribute:     "cap",
			Value:         "45",
			Unit:          "ms",
			Polarity:      "negative",
			Exception:     "peak",
			ProvenanceURI: "u",
			ProvenanceRev: "2",
			ByteSpan:      [2]int64{10, 19},
		},
	}
	noticeText := "Partial window active."

	// Sweep 240 deterministic states:
	// 5 budgets (0, 32, 64, 96, 160) x 2 notice modes x 3 ACK modes (lost, valid, duplicate)
	// x 2 digest states (valid, tampered) x 2 epoch states (active, revoked) x 2 consumer verification modes = 240 states!
	budgets := []int{0, 32, 64, 96, 160}
	noticeModes := []bool{false, true}
	ackModes := []string{"lost", "single", "duplicate"}
	digestValidModes := []bool{true, false}
	epochValidModes := []bool{true, false}
	consumerVerifiedModes := []bool{true, false}

	totalStates := 0
	uketoriViolations := 0
	earlyCommitViolations := 0
	notice64Count := -1
	notice160Count := -1
	unverifiedZeroOK := true
	dupAckOK := true
	nonEmptyAdmittedStates := 0

	for _, b := range budgets {
		for _, withNotice := range noticeModes {
			for _, ackMode := range ackModes {
				for _, digestOK := range digestValidModes {
					for _, epochOK := range epochValidModes {
						for _, verifiedConsumer := range consumerVerifiedModes {
							totalStates++
							reqID := fmt.Sprintf("m-%d", totalStates)

							// early_commit_ledger_baseline commits all candidate facts as delivered
							// BEFORE notice-injection truncation and BEFORE consumer ACK verification.
							earlyDelivered := map[string]bool{
								"f1@r1": true,
								"f2@r2": true,
							}

							rReq := render.RenderRequest{
								SystemPrompt:        "System",
								UserQuery:           "Query",
								Format:              render.FormatProse,
								Budget:              render.TokensBudget(b),
								Groups:              candidates,
								AlwaysIncludeNotice: withNotice,
							}
							if withNotice {
								rReq.Notice = noticeText
							}
							rendered, err := renderer.Render(rReq)
							if err != nil {
								if errors.Is(err, render.ErrInsufficientBudget) {
									// Fail-closed at render (e.g., budget=0 cannot hold AlwaysIncludeNotice): 0 facts delivered!
									earlyCommitViolations++
									continue
								}
								return ReceiptBenchReport{}, err
							}

							if withNotice && ackMode == "single" && digestOK && epochOK && verifiedConsumer {
								if b == 64 {
									notice64Count = len(rendered.AdmittedGroups)
								}
								if b == 160 {
									notice160Count = len(rendered.AdmittedGroups)
								}
							}

							store := receipt.NewMemoryStore()
							if err := store.SetAttestationKey(benchHMACKey); err != nil {
								return ReceiptBenchReport{}, err
							}
							prepRec, err := store.Prepare(receipt.PrepareRequest{
								RequestID:       reqID,
								Attempt:         1,
								SnapshotSeq:     1,
								ValidAt:         1,
								Scope:           "prod",
								PermissionEpoch: 1,
								ContextEpoch:    1,
								Rendered:        rendered,
							})
							if err != nil {
								return ReceiptBenchReport{}, err
							}

							if !epochOK {
								_, _ = store.RevokeScopeEpoch("prod", 2)
							}

							if ackMode != "lost" {
								if verifiedConsumer {
									attTokens := append([]uint32(nil), rendered.Tokenization.IDs...)
									if !digestOK {
										attTokens = append(attTokens, 999999)
									}
									att, aErr := receipt.NewSignedInEngineAttestation(
										benchHMACKey,
										"bench-in-engine-v1",
										tok.Capabilities().ID,
										reqID,
										1,
										attTokens,
										len(rendered.FinalPrompt),
										!digestOK,
										1,
										1,
									)
									if aErr != nil {
										return ReceiptBenchReport{}, aErr
									}
									_, _ = store.RecordAdmissionWithAttestation(att)
									if ackMode == "duplicate" {
										dupRec, dupErr := store.RecordAdmissionWithAttestation(att)
										if digestOK && epochOK {
											if dupErr != nil || dupRec.DuplicateAckCount != 1 {
												dupAckOK = false
											}
										}
									}
								} else {
									accDigest := prepRec.Manifest.CompleteTokenDigest
									if !digestOK {
										accDigest = "tampered_digest_0000"
									}
									ack := receipt.AdmissionAck{
										RequestID:           reqID,
										Attempt:             1,
										AcceptedTokenDigest: accDigest,
										PermissionEpoch:     1,
										ContextEpoch:        1,
										ConsumerVerified:    false,
									}
									_, _ = store.RecordAdmission(ack)
									if ackMode == "duplicate" {
										_, _ = store.RecordAdmission(ack)
									}
								}
							}

							finalRec, _ := store.Get(reqID, 1)
							if !verifiedConsumer && ackMode != "lost" && epochOK && digestOK {
								if finalRec.State != receipt.StateUnverifiedSent || len(finalRec.AdmittedFacts) != 0 {
									unverifiedZeroOK = false
								}
							}

							// Independent ground-truth payload audit oracle:
							// A fact revision is truly admitted IFF:
							// (1) ACK arrived, (2) consumer verified final digest, (3) digest matched, (4) epoch was not revoked,
							// AND (5) its complete atomic tuple string (with polarity, unit, exception, value, rev) is present in FinalPrompt!
							oracleDelivered := make(map[string]bool)
							if ackMode != "lost" && verifiedConsumer && digestOK && epochOK {
								for _, cand := range candidates {
									if independentPayloadContainsCompleteTuple(rendered.FinalPrompt, cand) {
										oracleDelivered[cand.FactID+"@"+cand.RevDigest] = true
									}
								}
							}

							uketoriDelivered := make(map[string]bool)
							if finalRec.State == receipt.StateAdmitted {
								if len(finalRec.AdmittedFacts) > 0 {
									nonEmptyAdmittedStates++
								}
								for _, af := range finalRec.AdmittedFacts {
									uketoriDelivered[af.FactID+"@"+af.RevDigest] = true
								}
							}

							if !sameBoolSet(uketoriDelivered, oracleDelivered) {
								uketoriViolations++
							}
							if !sameBoolSet(earlyDelivered, oracleDelivered) {
								earlyCommitViolations++
							}
						}
					}
				}
			}
		}
	}

	// Explicit v2.1 P0 test: equal token length ([101,205,308,442] -> [101,205,999,442]) rejected by L3!
	exactTok := render.NewMergePairTokenizer("bench-exact-tok", nil)
	eqRendered, err := render.NewRenderer(exactTok).Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Q", Format: render.FormatProse,
		Budget: render.FullBudget(0), Groups: candidates[:1],
	})
	if err != nil {
		return ReceiptBenchReport{}, err
	}
	eqStore := receipt.NewMemoryStore()
	if err := eqStore.SetAttestationKey(benchHMACKey); err != nil {
		return ReceiptBenchReport{}, err
	}
	if _, err := eqStore.Prepare(receipt.PrepareRequest{
		RequestID: "eq-len-mut", Attempt: 1, Scope: "prod", PermissionEpoch: 1, ContextEpoch: 1, Rendered: eqRendered,
	}); err != nil {
		return ReceiptBenchReport{}, err
	}
	mutConsumer, err := adapter.NewInEngineVerifyingConsumerWithKey("bench-in-engine", exactTok, 4096, benchHMACKey)
	if err != nil {
		return ReceiptBenchReport{}, err
	}
	mutConsumer.MutateAcceptedTokensHook = func(ids []uint32) []uint32 {
		cp := append([]uint32(nil), ids...)
		cp[len(cp)/2] ^= 0x3FF
		return cp
	}
	mutOut, err := mutConsumer.Dispatch(context.Background(), adapter.DispatchRequest{
		RequestID: "eq-len-mut", Attempt: 1, FinalPrompt: eqRendered.FinalPrompt,
		PreparedTokens: eqRendered.Tokenization.IDs, PermissionEpoch: 1, ContextEpoch: 1,
	})
	if err != nil {
		return ReceiptBenchReport{}, err
	}
	mutRec, mutErr := eqStore.RecordAdmissionWithAttestation(mutOut.Attestation)
	// Also verify offline L0_ESTIMATED manifest cannot promote to L3_ADMITTED.
	l0Rendered, err := render.NewRenderer(render.NewByteEstimator()).Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Q", Format: render.FormatProse,
		Budget: render.FullBudget(0), Groups: candidates[:1],
	})
	if err != nil {
		return ReceiptBenchReport{}, err
	}
	if _, err := eqStore.Prepare(receipt.PrepareRequest{
		RequestID: "l0-no-promote", Attempt: 1, Scope: "prod", PermissionEpoch: 1, ContextEpoch: 1, Rendered: l0Rendered,
	}); err != nil {
		return ReceiptBenchReport{}, err
	}
	l0Att, _ := receipt.NewSignedInEngineAttestation(benchHMACKey, "bench-in-engine", l0Rendered.Tokenization.TokenizerID, "l0-no-promote", 1, l0Rendered.Tokenization.IDs, len(l0Rendered.FinalPrompt), false, 1, 1)
	_, l0Err := eqStore.RecordAdmissionWithAttestation(l0Att)
	eqLenRejected := mutErr != nil && mutRec != nil && mutRec.State == receipt.StateInvalidated && len(mutRec.AdmittedFacts) == 0 && l0Err != nil

	notice64Vs160OK := notice64Count == 1 && notice160Count == 2
	passed := totalStates >= 200 &&
		uketoriViolations == 0 &&
		earlyCommitViolations > 0 &&
		notice64Vs160OK &&
		unverifiedZeroOK &&
		dupAckOK &&
		nonEmptyAdmittedStates > 0 &&
		eqLenRejected

	return ReceiptBenchReport{
		TotalStates:                         totalStates,
		UketoriPhantomDeliveryViolations:    uketoriViolations,
		EarlyCommitLedgerBaselineViolations: earlyCommitViolations,
		Notice64Vs160Verified:               notice64Vs160OK,
		UnverifiedConsumerZeroAdmitted:      unverifiedZeroOK,
		DuplicateAckIdempotent:              dupAckOK,
		CompletenessNonEmptyAdmittedStates:  nonEmptyAdmittedStates,
		EqualLengthTokenMutationRejected:    eqLenRejected,
		Passed:                              passed,
	}, nil
}

func independentPayloadContainsCompleteTuple(prompt string, g render.AtomicFactGroup) bool {
	wantLine := fmt.Sprintf("- Fact %s (rev=%s): For entity %q, attribute %q has polarity=%s, value=%q, unit=%q, exception=%q, provenance=%s@%s#%d:%d.",
		g.FactID, g.RevDigest, g.Entity, g.Attribute, g.Polarity, g.Value, g.Unit, g.Exception,
		g.ProvenanceURI, g.ProvenanceRev, g.ByteSpan[0], g.ByteSpan[1])
	for _, line := range strings.Split(prompt, "\n") {
		if strings.TrimRight(line, "\r") == wantLine {
			return true
		}
	}
	return false
}

func sameBoolSet(a, b map[string]bool) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		if b[k] != v {
			return false
		}
	}
	return true
}

func runStaleCorpusAndEpochBench() (StaleEpochBenchReport, error) {
	tmpDir, err := os.MkdirTemp("", "uketori-bench-stale-*")
	if err != nil {
		return StaleEpochBenchReport{}, err
	}
	defer os.RemoveAll(tmpDir)

	lg, err := factlog.Open(tmpDir)
	if err != nil {
		return StaleEpochBenchReport{}, err
	}
	defer lg.Close()

	eng := index.NewEngine(lg)
	epochHMACKey := []byte("uketori-epoch-bench-hmac-key-32!")
	exactEpochTok := render.NewMergePairTokenizer("epoch-exact-tok", nil)
	recStore := receipt.NewMemoryStore()
	_ = recStore.SetAttestationKey(epochHMACKey)
	recStore.BindPermissionEpochSource(lg.ScopeEpoch)
	renderer := render.NewRenderer(exactEpochTok)

	// stale_corpus_dict_baseline populates corpusDict[factID] ONLY on first write (ignoring subsequent revisions of the same ID).
	staleCorpusDictBaseline := make(map[string]string)

	const updates = 12
	uketoriStaleCurrent := 0
	uketoriHistMismatches := 0
	uketoriRevokedAdmissions := 0
	baselineStaleReads := 0

	var prevRev *string
	for step := 1; step <= updates; step++ {
		val := fmt.Sprintf("v_%02d_ms", step)
		res, err := lg.Ingest(factlog.IngestRequest{
			ClientEventID: fmt.Sprintf("upd-%d", step),
			Events: []factlog.FactEvent{{
				FactID:              "shared-fact-id",
				Op:                  factlog.OpAssert,
				Entity:              "core_api",
				Attribute:           "quota_limit",
				Value:               val,
				Unit:                "req/s",
				Scope:               "tenant:alpha",
				ValidFrom:           0,
				ValidTo:             1000,
				ExpectedPreviousRev: prevRev,
			}},
		})
		if err != nil {
			return StaleEpochBenchReport{}, err
		}
		curRev := res.Revisions[0].ScopedBundleDigest
		prevRev = &curRev

		// Baseline caches only on first insert of FactID.
		if _, exists := staleCorpusDictBaseline["shared-fact-id"]; !exists {
			staleCorpusDictBaseline["shared-fact-id"] = val
		}

		if step%3 == 0 {
			if _, err := eng.FreezeSegment(); err != nil {
				return StaleEpochBenchReport{}, err
			}
		}

		// Current read via accelerated search: must return exact latest value val!
		sResp, err := eng.Search(index.SearchRequest{
			Query: "quota_limit core_api",
			AsOf:  factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:alpha"}},
			TopK:  5,
		})
		if err != nil {
			return StaleEpochBenchReport{}, err
		}
		if len(sResp.Hits) != 1 || sResp.Hits[0].Revision.Value != val {
			uketoriStaleCurrent++
		}
		if staleCorpusDictBaseline["shared-fact-id"] != val {
			baselineStaleReads++
		}

		// Verify every historical sequence h = 1..step still reproduces its exact historical value!
		for h := 1; h <= step; h++ {
			wantHist := fmt.Sprintf("v_%02d_ms", h)
			hSnap, err := lg.AsOf(factlog.AsOfQuery{
				ValidAt:  50,
				KnownSeq: uint64(h),
				Scopes:   []string{"tenant:alpha"},
			})
			if err != nil {
				return StaleEpochBenchReport{}, err
			}
			sl, ok := hSnap.Get("core_api", "quota_limit", "tenant:alpha")
			if !ok || sl.Winner == nil || sl.Winner.Value != wantHist {
				uketoriHistMismatches++
			}
		}
	}

	// Test epoch rotation invalidation on in-flight receipt + require_current_epoch AsOf query.
	curSnap, _ := lg.AsOf(factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:alpha"}})
	groups := []render.AtomicFactGroup{render.GroupFromRevision(curSnap.ResolvedRevisions()[0], false)}
	rendered, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "Sys",
		UserQuery:    "Quota?",
		Budget:       render.FullBudget(0),
		Groups:       groups,
	})
	if err != nil {
		return StaleEpochBenchReport{}, err
	}
	prep, err := recStore.Prepare(receipt.PrepareRequest{
		RequestID:       "epoch-rot-req",
		Attempt:         1,
		SnapshotSeq:     curSnap.KnownSeq,
		ValidAt:         50,
		Scope:           "tenant:alpha",
		PermissionEpoch: lg.ScopeEpoch("tenant:alpha"),
		ContextEpoch:    1,
		Rendered:        rendered,
	})
	if err != nil {
		return StaleEpochBenchReport{}, err
	}

	// Rotate scope epoch in both factlog and receipt store BEFORE ACK arrives.
	newEp, _, err := lg.RotateScopeEpoch("tenant:alpha", "rot-1")
	if err != nil {
		return StaleEpochBenchReport{}, err
	}
	if _, err := recStore.RevokeScopeEpoch("tenant:alpha", newEp); err != nil {
		return StaleEpochBenchReport{}, err
	}

	rotAtt, err := receipt.NewSignedInEngineAttestation(
		epochHMACKey, "epoch-consumer", exactEpochTok.Capabilities().ID,
		"epoch-rot-req", 1, rendered.Tokenization.IDs, prep.Manifest.PayloadByteLen, false, 1, 1,
	)
	if err != nil {
		return StaleEpochBenchReport{}, err
	}
	admAfterRot, admErr := recStore.RecordAdmissionWithAttestation(rotAtt)
	if admErr == nil || (admAfterRot != nil && admAfterRot.State == receipt.StateAdmitted) {
		uketoriRevokedAdmissions++
	}
	// Verify RequireCurrentEpoch filters out stale-epoch revisions after rotation.
	strictSnap, err := lg.AsOf(factlog.AsOfQuery{
		ValidAt:             50,
		LatestKnown:         true,
		Scopes:              []string{"tenant:alpha"},
		RequireCurrentEpoch: true,
	})
	if err != nil || len(strictSnap.ResolvedRevisions()) != 0 {
		uketoriRevokedAdmissions++
	}

	passed := uketoriStaleCurrent == 0 &&
		uketoriHistMismatches == 0 &&
		uketoriRevokedAdmissions == 0 &&
		baselineStaleReads == updates-1

	return StaleEpochBenchReport{
		UpdateIterations:                  updates,
		UketoriStaleCurrentReads:          uketoriStaleCurrent,
		UketoriHistoricalAsOfMismatches:   uketoriHistMismatches,
		UketoriRevokedEpochAdmissions:     uketoriRevokedAdmissions,
		StaleCorpusDictBaselineStaleReads: baselineStaleReads,
		Passed:                            passed,
	}, nil
}

func runIndexParityBench() (IndexBenchReport, error) {
	// 1. Elias-Fano 1,022 exhaustive subset oracle check
	efRoundtrips := 0
	efFailures := 0
	for u := uint64(1); u <= 9; u++ {
		limit := 1 << u
		for mask := 0; mask < limit; mask++ {
			var xs []uint64
			for x := uint64(0); x < u; x++ {
				if (mask>>x)&1 == 1 {
					xs = append(xs, x)
				}
			}
			ef, err := index.EncodeEliasFano(xs, u)
			if err != nil {
				efFailures++
				continue
			}
			dec := ef.Decode()
			if len(dec) != len(xs) {
				efFailures++
				continue
			}
			for i := range xs {
				if dec[i] != xs[i] {
					efFailures++
					break
				}
			}
			efRoundtrips++
		}
	}

	// 2. BinaryFuse8 100% member true-positive check + FPR check on 15,000 keys + 30,000 non-member probes
	bfKeys := make([]string, 15000)
	for i := range bfKeys {
		bfKeys[i] = fmt.Sprintf("vocab_term_%06d", i)
	}
	bf, err := index.BuildBinaryFuse8(bfKeys)
	if err != nil {
		return IndexBenchReport{}, err
	}
	bfFalseNegatives := 0
	for _, k := range bfKeys {
		if !bf.MayContain(k) {
			bfFalseNegatives++
		}
	}
	fpHits := 0
	const bfProbes = 30000
	for i := 0; i < bfProbes; i++ {
		if bf.MayContain(fmt.Sprintf("nonmember_probe_%06d", i)) {
			fpHits++
		}
	}
	fpr := float64(fpHits) / float64(bfProbes)

	// 3. Multi-segment + Delta BM25F + Block-Max WAND + Scope isolation + Confidence-gated RaBitQ benchmark
	tmpDir, err := os.MkdirTemp("", "uketori-bench-index-*")
	if err != nil {
		return IndexBenchReport{}, err
	}
	defer os.RemoveAll(tmpDir)

	cleanDir, err := os.MkdirTemp("", "uketori-bench-index-clean-*")
	if err != nil {
		return IndexBenchReport{}, err
	}
	defer os.RemoveAll(cleanDir)

	lg, err := factlog.Open(tmpDir)
	if err != nil {
		return IndexBenchReport{}, err
	}
	defer lg.Close()

	lgClean, err := factlog.Open(cleanDir)
	if err != nil {
		return IndexBenchReport{}, err
	}
	defer lgClean.Close()

	eng := index.NewEngine(lg)

	// Ingest 960 revisions across 2 frozen segments (440 each, >4096 unique terms in Segment 0 so BinaryFuse8 builds!)
	// + 80 live mutable delta docs, plus out-of-scope secret tenant docs sharing query keywords!
	totalCorpus := 0
	for batch := 0; batch < 3; batch++ {
		count := 440
		if batch == 2 {
			count = 80 // left in mutable delta!
		}
		evs := make([]factlog.FactEvent, 0, count+40)
		cleanEvs := make([]factlog.FactEvent, 0, count)
		for i := 0; i < count; i++ {
			id := batch*500 + i
			val := fmt.Sprintf("cluster_metric_%d common_fabric", id%29)
			if batch == 0 {
				// Inject >= 4,400 distinct vocabulary tokens in Segment 0 to actively engage BinaryFuse8 (>= 4,096).
				val += fmt.Sprintf(" seg0tok_%d_a seg0tok_%d_b seg0tok_%d_c seg0tok_%d_d seg0tok_%d_e seg0tok_%d_f seg0tok_%d_g seg0tok_%d_h seg0tok_%d_i",
					i, i, i, i, i, i, i, i, i)
			}
			if id%14 == 0 {
				val += " camelCaseRouter 東京ゲートウェイ"
			}
			if id%45 == 0 {
				val = "rare_kernel_panic_v3 c++20 common_fabric"
			}
			if id%3 == 0 {
				val += " filler_one filler_two filler_three filler_four"
			}
			ev := factlog.FactEvent{
				FactID:    fmt.Sprintf("f-%04d", id),
				Op:        factlog.OpAssert,
				Entity:    fmt.Sprintf("srv_%04d", id),
				Attribute: "telemetry_status",
				Value:     val,
				Unit:      "ms",
				Source:    "observer",
				Scope:     "tenant:bench",
				ValidFrom: 0,
				ValidTo:   100,
			}
			evs = append(evs, ev)
			cleanEvs = append(cleanEvs, ev)
			totalCorpus++
		}
		// Add out-of-scope secret records sharing the exact query terms to verify 0 df leakage against clean single-tenant log.
		for s := 0; s < 35; s++ {
			evs = append(evs, factlog.FactEvent{
				FactID:    fmt.Sprintf("sec-%d-%d", batch, s),
				Op:        factlog.OpAssert,
				Entity:    fmt.Sprintf("sec_srv_%d_%d", batch, s),
				Attribute: "telemetry_status",
				Value:     "rare_kernel_panic_v3 camelCaseRouter 東京ゲートウェイ secret_only_token",
				Source:    "vault",
				Scope:     "tenant:classified",
				ValidFrom: 0,
				ValidTo:   100,
			})
			totalCorpus++
		}
		if _, err := lg.Ingest(factlog.IngestRequest{Events: evs}); err != nil {
			return IndexBenchReport{}, err
		}
		if _, err := lgClean.Ingest(factlog.IngestRequest{Events: cleanEvs}); err != nil {
			return IndexBenchReport{}, err
		}
		if batch < 2 {
			if _, err := eng.FreezeSegment(); err != nil {
				return IndexBenchReport{}, err
			}
		}
	}
	engClean := index.NewEngine(lgClean)

	queries := []string{
		"rare_kernel_panic_v3 common_fabric",
		"camelCaseRouter 東京",
		"c++20ゲートウェイ",
		"cluster_metric_7 common_fabric",
		"rare_kernel_panic_v3 filler_one common_fabric",
		"secret_only_token",
		"telemetry_status srv_0045",
		"absent_term_zzz_999",
	}

	discrepancies := 0
	leakDiscrepancy := 0
	skippedDocs := 0
	skippedPostings := 0
	skippedBlocks := 0
	evaluatedDocs := 0
	queriesEvaluated := 0

	var accelResults []index.SearchResponse
	t0 := time.Now()
	for _, topK := range []int{3, 5, 10} {
		for _, q := range queries {
			resp, err := eng.Search(index.SearchRequest{
				Query: q,
				AsOf:  factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:bench"}},
				TopK:  topK,
			})
			if err != nil {
				return IndexBenchReport{}, err
			}
			accelResults = append(accelResults, resp)
			skippedDocs += resp.Diagnostics.SkippedDocs
			skippedPostings += resp.Diagnostics.SkippedPostings
			skippedBlocks += resp.Diagnostics.SkippedBlocks
			evaluatedDocs += resp.Diagnostics.EvaluatedDocs
			queriesEvaluated++
			if q == "secret_only_token" && len(resp.Hits) != 0 {
				leakDiscrepancy++
			}
		}
	}
	accelDur := time.Since(t0)

	t1 := time.Now()
	idx := 0
	for _, topK := range []int{3, 5, 10} {
		for _, q := range queries {
			brute, err := eng.BruteForceSearch(index.SearchRequest{
				Query: q,
				AsOf:  factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:bench"}},
				TopK:  topK,
			})
			if err != nil {
				return IndexBenchReport{}, err
			}
			cleanBrute, err := engClean.BruteForceSearch(index.SearchRequest{
				Query: q,
				AsOf:  factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:bench"}},
				TopK:  topK,
			})
			if err != nil {
				return IndexBenchReport{}, err
			}
			acc := accelResults[idx]
			idx++
			if len(acc.Hits) != len(brute.Hits) {
				discrepancies++
				continue
			}
			if len(acc.Hits) != len(cleanBrute.Hits) {
				leakDiscrepancy++
			}
			for i := range acc.Hits {
				if acc.Hits[i].FactID != brute.Hits[i].FactID ||
					acc.Hits[i].RevDigest != brute.Hits[i].RevDigest ||
					acc.Hits[i].ScoreFixed != brute.Hits[i].ScoreFixed {
					discrepancies++
					break
				}
				if i < len(cleanBrute.Hits) && (acc.Hits[i].FactID != cleanBrute.Hits[i].FactID || acc.Hits[i].ScoreFixed != cleanBrute.Hits[i].ScoreFixed) {
					leakDiscrepancy++
				}
			}
		}
	}
	bruteDur := time.Since(t1)

	// Verify Confidence-Gated RaBitQ rescorer behavior:
	// High-confidence exact entity ID ("srv_0045") does NOT trigger rescorer, while tied low-coverage query DOES.
	highConf, err := eng.Search(index.SearchRequest{
		Query:   "srv_0045",
		AsOf:    factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:bench"}},
		TopK:    5,
		Rescore: &index.RescoreConfig{Enabled: true, ConfidenceThreshold: 0.60, BlendWeight: 0.35},
	})
	if err != nil {
		return IndexBenchReport{}, err
	}
	lowConf, err := eng.Search(index.SearchRequest{
		Query:   "common_fabric unknown_paraphrase_alpha unknown_paraphrase_beta",
		AsOf:    factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:bench"}},
		TopK:    5,
		Rescore: &index.RescoreConfig{Enabled: true, ConfidenceThreshold: 0.60, BlendWeight: 0.35},
	})
	if err != nil {
		return IndexBenchReport{}, err
	}
	confGateOK := highConf.Confidence.HighConfidence && !highConf.Confidence.RescorerTriggered &&
		!lowConf.Confidence.HighConfidence && lowConf.Confidence.RescorerTriggered

	accelQPS := float64(queriesEvaluated) / maxDurationSec(accelDur)
	bruteQPS := float64(queriesEvaluated) / maxDurationSec(bruteDur)
	memStats := eng.MemoryStats()

	passed := efRoundtrips == 1022 &&
		efFailures == 0 &&
		bfFalseNegatives == 0 &&
		fpr < 0.01 &&
		discrepancies == 0 &&
		leakDiscrepancy == 0 &&
		skippedDocs > 0 &&
		skippedPostings > 0 &&
		confGateOK &&
		memStats.FilterBytes > 0 &&
		memStats.InlineTerms > 0 &&
		memStats.EliasFanoTerms > 0 &&
		memStats.DenseBitsetTerms > 0

	return IndexBenchReport{
		CorpusRevisions:           totalCorpus,
		QueriesEvaluated:          queriesEvaluated,
		TopKDiscrepancies:         discrepancies,
		OutOfScopeLeakDiscrepancy: leakDiscrepancy,
		EliasFanoOracleRoundtrips: efRoundtrips,
		EliasFanoOracleFailures:   efFailures,
		BinaryFuse8MeasuredFPR:    fpr,
		SkippedDocsByPruning:      skippedDocs,
		SkippedPostingsByPruning:  skippedPostings,
		SkippedBlocksByPruning:    skippedBlocks,
		EvaluatedDocs:             evaluatedDocs,
		ConfidenceGateVerified:    confGateOK,
		AcceleratedQueriesPerSec:  accelQPS,
		BruteForceQueriesPerSec:   bruteQPS,
		MemoryStats:               memStats,
		Passed:                    passed,
	}, nil
}

func runRendererCrossoverBench() (RendererBenchReport, error) {
	renderer := render.NewRenderer(render.NewByteEstimator())
	groups := make([]render.AtomicFactGroup, 24)
	for i := range groups {
		groups[i] = render.AtomicFactGroup{
			FactID:        fmt.Sprintf("fact-%02d", i+1),
			RevDigest:     fmt.Sprintf("rev_%04d_9876543210abcdef", i+1),
			Entity:        fmt.Sprintf("cluster_%02d", i+1),
			Attribute:     "p99_latency",
			Value:         fmt.Sprintf("%d.2", 10+i),
			Unit:          "ms",
			Polarity:      "negative",
			Exception:     "excludes scheduled failover drills",
			ProvenanceURI: "doc://slo/2026",
			ProvenanceRev: "v1",
			ByteSpan:      [2]int64{int64(i * 48), int64(i*48 + 44)},
		}
	}

	budgets := render.Standard11Budgets()
	outcomes := make([]BudgetOutcome, 0, len(budgets))
	budget0Added := -1
	overruns := 0
	brokenAtomic := 0

	for _, b := range budgets {
		res, err := renderer.Render(render.RenderRequest{
			SystemPrompt: "Answer strictly from verified atomic facts.",
			UserQuery:    "Summarize cluster latency guarantees and exceptions.",
			Format:       render.FormatAdaptive,
			Budget:       b,
			Groups:       groups,
			Notice:       "Evidence truncated to satisfy context budget.",
		})
		if err != nil {
			return RendererBenchReport{}, err
		}
		if b.Label() == "0" {
			budget0Added = res.AddedEvidenceTokens
		}
		if !b.Unlimited && res.AddedEvidenceTokens > b.MaxAddedTokens {
			overruns++
		}
		if b.Unlimited && len(res.AdmittedGroups) != len(groups) {
			overruns++
		}
		for i, sp := range res.GroupSpans {
			g := res.AdmittedGroups[i]
			seg := res.FinalPrompt[sp.ByteStart:sp.ByteEnd]
			if !strings.Contains(seg, g.Polarity) || !strings.Contains(seg, g.Unit) ||
				!strings.Contains(seg, g.Exception) || !strings.Contains(seg, g.Value) {
				brokenAtomic++
			}
		}
		outcomes = append(outcomes, BudgetOutcome{
			Budget:              b.Label(),
			ChosenFormat:        res.ChosenFormat,
			AdmittedGroups:      len(res.AdmittedGroups),
			AddedEvidenceTokens: res.AddedEvidenceTokens,
			TotalTokens:         res.TotalTokens,
		})
	}

	res1, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "S",
		UserQuery:    "Q",
		Format:       render.FormatAdaptive,
		Budget:       render.FullBudget(0),
		Groups:       groups[:1],
	})
	if err != nil {
		return RendererBenchReport{}, err
	}
	res3, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "S",
		UserQuery:    "Q",
		Format:       render.FormatAdaptive,
		Budget:       render.FullBudget(0),
		Groups:       groups[:3],
	})
	if err != nil {
		return RendererBenchReport{}, err
	}
	res20, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "S",
		UserQuery:    "Q",
		Format:       render.FormatAdaptive,
		Budget:       render.FullBudget(0),
		Groups:       groups[:20],
	})
	if err != nil {
		return RendererBenchReport{}, err
	}

	crossoverOK := res1.ChosenFormat == render.FormatProse &&
		res3.ChosenFormat == render.FormatFactDSL &&
		res20.ChosenFormat == render.FormatTSV
	passed := len(outcomes) == 11 &&
		budget0Added == 0 &&
		overruns == 0 &&
		brokenAtomic == 0 &&
		crossoverOK

	return RendererBenchReport{
		BudgetsTested:       len(outcomes),
		Budget0AddedTokens:  budget0Added,
		BudgetOverruns:      overruns,
		BrokenAtomicGroups:  brokenAtomic,
		FormatAtSingleFact:  res1.ChosenFormat,
		FormatAtTwentyFacts: res20.ChosenFormat,
		CrossoverObserved:   crossoverOK,
		Outcomes:            outcomes,
		Passed:              passed,
	}, nil
}

func maxDurationSec(d time.Duration) float64 {
	s := d.Seconds()
	if s < 1e-6 {
		return 1e-6
	}
	return s
}

func runMultiTurnL4ContextBench() (MultiTurnContextBenchReport, error) {
	tmpDir, err := os.MkdirTemp("", "uketori-bench-l4-*")
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	defer os.RemoveAll(tmpDir)

	lg, err := factlog.Open(tmpDir)
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	defer lg.Close()

	ing, err := lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "fact-A", Op: factlog.OpAssert, Entity: "billing", Attribute: "late_fee",
				Value: "2.5", Unit: "%", Polarity: "affirmative", Exception: "waived first 5 days",
				ProvenanceURI: "doc://terms", ProvenanceRev: "v1", ByteSpan: [2]int64{0, 20},
				Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "fact-B", Op: factlog.OpAssert, Entity: "billing", Attribute: "currency",
				Value: "JPY", Unit: "ISO", Polarity: "affirmative", Exception: "domestic",
				ProvenanceURI: "doc://terms", ProvenanceRev: "v1", ByteSpan: [2]int64{21, 40},
				Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	gA := render.GroupFromRevision(ing.Revisions[0], true)
	gB := render.GroupFromRevision(ing.Revisions[1], false)

	l4HMACKey := []byte("uketori-l4-bench-hmac-secret-32!")
	tok := render.NewMergePairTokenizer("l4-bench-tok", nil)
	renderer := render.NewRenderer(tok)
	store := receipt.NewMemoryStore()
	_ = store.SetAttestationKey(l4HMACKey)
	store.BindPermissionEpochSource(lg.ScopeEpoch)
	store.BindFactPurgeChecker(lg.IsFactPurged)

	// Turn 1 admits A; Turn 2 admits B.
	t1Res, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Q1", Format: render.FormatProse, Budget: render.FullBudget(0),
		Groups: []render.AtomicFactGroup{gA},
	})
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	_, _ = store.Prepare(receipt.PrepareRequest{RequestID: "t1", Attempt: 1, Scope: "prod", PermissionEpoch: 1, ContextEpoch: 1, ModelID: "m1", Rendered: t1Res})
	t1Att, err := receipt.NewSignedInEngineAttestation(l4HMACKey, "in-eng", tok.Capabilities().ID, "t1", 1, t1Res.Tokenization.IDs, len(t1Res.FinalPrompt), false, 1, 1)
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	t1Rec, err := store.RecordAdmissionWithAttestation(t1Att)
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}

	t2Res, err := renderer.Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Q2", Format: render.FormatProse, Budget: render.FullBudget(0),
		Groups: []render.AtomicFactGroup{gB},
	})
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	_, _ = store.Prepare(receipt.PrepareRequest{RequestID: "t2", Attempt: 1, Scope: "prod", PermissionEpoch: 1, ContextEpoch: 1, ModelID: "m1", Rendered: t2Res})
	t2Att, err := receipt.NewSignedInEngineAttestation(l4HMACKey, "in-eng", tok.Capabilities().ID, "t2", 1, t2Res.Tokenization.IDs, len(t2Res.FinalPrompt), false, 1, 1)
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	t2Rec, err := store.RecordAdmissionWithAttestation(t2Att)
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}

	// past_admission_omission_baseline omits any fact that was ever ADMITTED in an earlier turn.
	pastAdmittedBaselineSet := map[string]bool{"fact-A": true, "fact-B": true}

	uketoriViolations := 0
	baselineViolations := 0
	scenarios := 0

	// Scenario 0 (Positive L4_CONTEXT_PRESENT proof): Turn 1 survives post-addition window -> valid omission (0 re-supplied groups)!
	scenarios++
	win0 := receipt.NewConversationWindow("s0", "prod", "m1", "tmpl1", t1Res.TotalTokens*3)
	win0.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	win0.AppendAdmittedTurn(2, t2Rec, t2Res.FinalPrompt, t2Res.Tokenization.IDs)
	s0Res, s0Proofs, err := receipt.PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, win0, render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Short?", Format: render.FormatProse, Budget: render.FullBudget(0),
	}, []render.AtomicFactGroup{gA})
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	posL4OK := len(s0Proofs) == 1 && s0Proofs[0].Present && s0Proofs[0].Assurance == receipt.L4_CONTEXT_PRESENT && len(s0Res.AdmittedGroups) == 0
	if !posL4OK {
		uketoriViolations++
	}

	// Scenario 1: Post-addition sliding-window overflow on Turn 3 (fact-A evicted by long Turn 3 query).
	scenarios++
	win1 := receipt.NewConversationWindow("s1", "prod", "m1", "tmpl1", t1Res.TotalTokens*3)
	win1.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	win1.AppendAdmittedTurn(2, t2Rec, t2Res.FinalPrompt, t2Res.Tokenization.IDs)
	longQ := strings.Repeat("post_addition_window_overflow_", 12)
	s1Res, s1Proofs, err := receipt.PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, win1, render.RenderRequest{
		SystemPrompt: "S", UserQuery: longQ, Format: render.FormatProse, Budget: render.FullBudget(0),
	}, []render.AtomicFactGroup{gA})
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	postAddCaught := len(s1Proofs) == 1 && !s1Proofs[0].Present && len(s1Res.AdmittedGroups) == 1
	if !postAddCaught {
		uketoriViolations++
	}
	if pastAdmittedBaselineSet["fact-A"] {
		baselineViolations++
	}

	// Scenario 2: Turn 3 summarizes history dropping verbatim Turn 1; Turn 4 queries fact-A.
	scenarios++
	win2 := receipt.NewConversationWindow("s2", "prod", "m1", "tmpl1", 8192)
	win2.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	win2.AppendAdmittedTurn(2, t2Rec, t2Res.FinalPrompt, t2Res.Tokenization.IDs)
	win2.SummarizeHistory(1, "[Summary]", []uint32{1, 2})
	s2Res, s2Proofs, err := receipt.PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, win2, render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Late fee?", Format: render.FormatProse, Budget: render.FullBudget(0),
	}, []render.AtomicFactGroup{gA})
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	sumCaught := len(s2Proofs) == 1 && !s2Proofs[0].Present && s2Proofs[0].Reason == receipt.ReasonHistorySummarization && len(s2Res.AdmittedGroups) == 1
	if !sumCaught {
		uketoriViolations++
	}
	if pastAdmittedBaselineSet["fact-A"] {
		baselineViolations++
	}

	// Scenario 3: Fact-A updated to 3.5% in factlog; Turn 3 queries new revision -> old L3 receipt must not suppress new rev!
	scenarios++
	upd, err := lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{{
			FactID: "fact-A", Op: factlog.OpAssert, Entity: "billing", Attribute: "late_fee",
			Value: "3.5", Unit: "%", Polarity: "affirmative", Exception: "waived first 3 days",
			ProvenanceURI: "doc://terms", ProvenanceRev: "v2", ByteSpan: [2]int64{0, 20},
			Scope: "prod", ValidFrom: 0, ValidTo: 100,
		}},
	})
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	gANew := render.GroupFromRevision(upd.Revisions[0], true)
	win3 := receipt.NewConversationWindow("s3", "prod", "m1", "tmpl1", 8192)
	win3.AppendAdmittedTurn(1, t1Rec, t1Res.FinalPrompt, t1Res.Tokenization.IDs)
	s3Res, s3Proofs, err := receipt.PlanTurnEvidenceWithL4Context(store, lg, renderer, 50, win3, render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Updated fee?", Format: render.FormatProse, Budget: render.FullBudget(0),
	}, []render.AtomicFactGroup{gANew})
	if err != nil {
		return MultiTurnContextBenchReport{}, err
	}
	if len(s3Proofs) != 1 || s3Proofs[0].Present || len(s3Res.AdmittedGroups) != 1 {
		uketoriViolations++
	}
	if pastAdmittedBaselineSet["fact-A"] {
		baselineViolations++
	}

	passed := uketoriViolations == 0 && baselineViolations == 3 && posL4OK && postAddCaught && sumCaught
	return MultiTurnContextBenchReport{
		ScenariosEvaluated:                      scenarios,
		UketoriOmittedDroppedEvidenceViolations: uketoriViolations,
		PastAdmissionOmissionBaselineViolations: baselineViolations,
		PostAdditionWindowEvictionCaught:        postAddCaught,
		SummarizationDropResupplied:             sumCaught,
		Passed:                                  passed,
	}, nil
}

func runClosureSelectionBench() (ClosureSelectionBenchReport, error) {
	mockTok := render.NewFixedGroupCostTokenizer(10, map[string]int{
		"A": 30,
		"B": 25,
		"C": 40,
		"D": 15,
		"E": 20,
	})
	renderer := render.NewRenderer(mockTok)

	mk := func(id, attr, val string) render.AtomicFactGroup {
		return render.AtomicFactGroup{
			FactID: id, RevDigest: "rev-" + id, Entity: "policy", Attribute: attr,
			Value: val, Unit: "days", Polarity: "affirmative", Exception: "clause",
			ProvenanceURI: "doc://p", ProvenanceRev: "1", ByteSpan: [2]int64{0, 10},
		}
	}

	cands := []render.EvidenceCandidate{
		{Group: mk("A", "base_rule", "30 day refund"), Utility: 1.00, CanonicalClaimKey: "refund_30d"},
		{Group: mk("B", "synonym_rule", "returns within 30 days"), Utility: 0.95, CanonicalClaimKey: "refund_30d"},
		{Group: mk("C", "exception_rule", "digital keys excluded"), Utility: 0.60, ExceptionTo: "A"},
		{Group: mk("D", "condition_rule", "unless activation failed"), Utility: 0.30, ConditionOf: "C"},
		{Group: mk("E", "minor_note", "email receipt sent"), Utility: 0.45},
	}

	baseReq := render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Q", Format: render.FormatProse, Budget: render.TokensBudget(85),
	}

	_, naiveKept, err := renderer.NaiveTopKSelect(baseReq, cands)
	if err != nil {
		return ClosureSelectionBenchReport{}, err
	}
	naiveIDs := make([]string, len(naiveKept))
	hasA := false
	hasC := false
	for i, c := range naiveKept {
		naiveIDs[i] = c.Group.FactID
		if c.Group.FactID == "A" {
			hasA = true
		}
		if c.Group.FactID == "C" {
			hasC = true
		}
	}
	naiveMissedExc := 0
	if hasA && !hasC {
		naiveMissedExc = 1
	}

	selRes, err := renderer.SelectAndRender(baseReq, cands, nil)
	if err != nil {
		return ClosureSelectionBenchReport{}, err
	}
	ukIDs := make([]string, len(selRes.SelectedCandidates))
	for i, c := range selRes.SelectedCandidates {
		ukIDs[i] = c.Group.FactID
	}

	// Non-additive BPE full-string retokenization check.
	bpeTok := render.NewMergePairTokenizer("bpe-bench", []string{".\n- Fact ", "[Evidence]\n- Fact "})
	bpeRenderer := render.NewRenderer(bpeTok)
	fullACD, err := bpeRenderer.Render(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Q", Format: render.FormatProse, Budget: render.FullBudget(0),
		Groups: []render.AtomicFactGroup{cands[0].Group, cands[2].Group, cands[3].Group},
	})
	if err != nil {
		return ClosureSelectionBenchReport{}, err
	}
	bpeSel, err := bpeRenderer.SelectAndRender(render.RenderRequest{
		SystemPrompt: "S", UserQuery: "Q", Format: render.FormatProse,
		Budget: render.TokensBudget(fullACD.AddedEvidenceTokens),
	}, cands[:4], nil)
	var bpeIDs []string
	if err == nil {
		for _, sc := range bpeSel.SelectedCandidates {
			bpeIDs = append(bpeIDs, sc.Group.FactID)
		}
	}
	bpeOK := err == nil && strings.Join(bpeIDs, ",") == "A,C,D"

	passed := strings.Join(ukIDs, ",") == "A,C,D" &&
		selRes.Rendered.AddedEvidenceTokens == 85 &&
		naiveMissedExc == 1 &&
		bpeOK

	return ClosureSelectionBenchReport{
		BudgetTokens:                      85,
		UketoriSelectedIDs:                ukIDs,
		UketoriAddedTokens:                selRes.Rendered.AddedEvidenceTokens,
		NaiveTopKBaselineSelectedIDs:      naiveIDs,
		NaiveTopKMissedMandatoryExcCount:  naiveMissedExc,
		NonAdditiveBPERetokenizedVerified: bpeOK,
		Passed:                            passed,
	}, nil
}

func runFilterBreakEvenBench() (FilterBreakEvenBenchReport, error) {
	pol := index.DefaultFilterBreakEvenPolicy()
	sizes := []int{1000, 10000, 100000}
	scales := make([]FilterScaleMetric, 0, len(sizes))

	for _, sz := range sizes {
		keys := make([]string, sz)
		dict := make(map[string]int, sz)
		for i := 0; i < sz; i++ {
			k := fmt.Sprintf("seg_vocab_key_%07d", i)
			keys[i] = k
			dict[k] = i
		}
		bf, err := index.BuildBinaryFuse8(keys)
		if err != nil {
			return FilterBreakEvenBenchReport{}, err
		}

		const probes = 10000
		probeList := make([]string, probes)
		for i := 0; i < probes; i++ {
			if i%10 == 0 {
				probeList[i] = keys[(i*7)%sz] // 10% positive hits
			} else {
				probeList[i] = fmt.Sprintf("absent_query_key_%07d", i) // 90% negative probes
			}
		}

		fp := 0
		negTotal := 0
		for i := 0; i < probes; i++ {
			if i%10 != 0 {
				negTotal++
				if bf.MayContain(probeList[i]) {
					fp++
				}
			}
		}
		fpr := float64(fp) / float64(negTotal)

		t0 := time.Now()
		sink := 0
		for _, q := range probeList {
			if v, ok := dict[q]; ok {
				sink += v
			}
		}
		directNs := float64(time.Since(t0).Nanoseconds()) / float64(probes)

		t1 := time.Now()
		for _, q := range probeList {
			if bf.MayContain(q) {
				if v, ok := dict[q]; ok {
					sink += v
				}
			}
		}
		fuseNs := float64(time.Since(t1).Nanoseconds()) / float64(probes)
		_ = sink

		scales = append(scales, FilterScaleMetric{
			VocabSize:       sz,
			PolicyUsesFuse8: pol.ShouldUseFilter(sz),
			MeasuredFPR:     fpr,
			DirectMapNsOp:   directNs,
			FuseGuardedNsOp: fuseNs,
		})
	}

	// Deterministic session-level paired bootstrap check.
	sessions := make([]planner.SessionTrial, 24)
	for i := range sessions {
		sessions[i] = planner.SessionTrial{
			SessionID:    fmt.Sprintf("bench-sess-%02d", i),
			BaseEnergies: []float64{18.0, 20.0},
			BaseCorrects: []bool{true, i%6 != 0},
			CandEnergies: []float64{11.5, 13.0},
			CandCorrects: []bool{true, i%6 != 0},
		}
	}
	boot := planner.SessionPairedBootstrap(sessions, 1000, 0x20261218, 0.05, 0.01)
	badSessions := make([]planner.SessionTrial, 24)
	for i := range badSessions {
		badSessions[i] = planner.SessionTrial{
			SessionID:    fmt.Sprintf("bench-bad-sess-%02d", i),
			BaseEnergies: []float64{12.0, 12.0},
			BaseCorrects: []bool{true, true},
			CandEnergies: []float64{22.0, 22.0},
			CandCorrects: []bool{true, false},
		}
	}
	badBoot := planner.SessionPairedBootstrap(badSessions, 1000, 0x20261218, 0.05, 0.01)

	b1k := !scales[0].PolicyUsesFuse8
	b10k := scales[1].PolicyUsesFuse8 && scales[1].MeasuredFPR < 0.01
	b100k := scales[2].PolicyUsesFuse8 && scales[2].MeasuredFPR < 0.01
	passed := b1k && b10k && b100k && boot.AdoptEnergyPlan && !badBoot.AdoptEnergyPlan

	return FilterBreakEvenBenchReport{
		Scales:                scales,
		SmallVocabBypassed1k:  b1k,
		LargeVocabEngaged10k:  b10k,
		LargeVocabEngaged100k: b100k,
		BootstrapSample:       boot,
		Passed:                passed,
	}, nil
}
