package planner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/RNA4219/uketori/render"
)

func makePlanCandidates(n int) []Candidate {
	out := make([]Candidate, n)
	for i := 0; i < n; i++ {
		out[i] = Candidate{
			Group: render.AtomicFactGroup{
				FactID:        fmt.Sprintf("fact-%d", i+1),
				RevDigest:     fmt.Sprintf("rev-%d-abcdef012345", i+1),
				Entity:        fmt.Sprintf("service-%d", i+1),
				Attribute:     "policy_rule",
				Value:         fmt.Sprintf("threshold_%d_active_configuration_value", i+1),
				Unit:          "ms",
				Polarity:      "affirmative",
				Exception:     fmt.Sprintf("unless_override_%d", i+1),
				ProvenanceURI: "doc://policy/2026",
				ProvenanceRev: "v1",
				ByteSpan:      [2]int64{int64(i * 50), int64(i*50 + 45)},
			},
			RelevanceScore: float64(100 - i*10),
			ValidFrom:      int64(i * 10),
		}
	}
	return out
}

func TestDinkelbachActivePrefixReuseAndShadowMode(t *testing.T) {
	tok := render.NewByteEstimator()
	cands := makePlanCandidates(5)

	// Warm slot 0 already cached prompt prefix with order [cands[2], cands[3], cands[0], cands[1], cands[4]].
	warmOrder := []render.AtomicFactGroup{
		cands[2].Group, cands[3].Group, cands[0].Group, cands[1].Group, cands[4].Group,
	}
	baseRender := render.RenderRequest{
		SystemPrompt: "Follow verified operational policy.",
		UserQuery:    "Summarize active thresholds.",
		Format:       render.FormatProse,
		Budget:       render.FullBudget(0),
	}
	warmReq := baseRender
	warmReq.Groups = warmOrder
	warmRendered, err := render.NewRenderer(tok).Render(warmReq)
	if err != nil {
		t.Fatal(err)
	}

	key := PhysicalKVKey{
		ModelWeightsID:  "model-7b-q4",
		TokenizerID:     tok.Capabilities().ID,
		Scope:           "tenant:ops",
		PermissionEpoch: 1,
		EngineEpoch:     1,
		BlockSizeTokens: 16,
	}

	obs := StaticObserver{
		Snapshot: ObserverSnapshot{
			Capabilities: CapObservableSlots | CapClientKnownLCP,
			Slots: []SlotObservation{{
				SlotID:            0,
				IsProcessing:      false,
				QueueWaitMs:       0,
				CachedTokens:      warmRendered.Tokenization.IDs,
				NCache:            len(warmRendered.Tokenization.IDs),
				UsableProbability: 0.95,
				Key:               key,
			}},
		},
	}

	pl := NewPlanner(tok, obs)

	// 1. Shadow mode recommends prefix alignment on slot 0 (lower J/correct, negative Dinkelbach residual),
	// while keeping emitted OrderedCandidates equal to baseline_relevance!
	shadowRes, err := pl.Plan(context.Background(), PlanRequest{
		Mode:                 ModeShadow,
		Candidates:           cands,
		EnforceEdgePlacement: true,
		Key:                  key,
		RenderBase:           baseRender,
	})
	if err != nil {
		t.Fatalf("Shadow Plan: %v", err)
	}
	if shadowRes.SelectedStrategy != "baseline_relevance" {
		t.Fatalf("shadow mode must emit baseline_relevance, got %s", shadowRes.SelectedStrategy)
	}
	if shadowRes.RecommendedStrategy == "baseline_relevance" || shadowRes.RecommendedSlotID != 0 {
		t.Fatalf("expected shadow recommendation to pick warm slot 0, got strategy=%s slot=%d",
			shadowRes.RecommendedStrategy, shadowRes.RecommendedSlotID)
	}

	// 2. Active mode switches to the winning prefix-aligned order and verifies Dinkelbach criterion E_A/q_A < E_B/q_B.
	activeRes, err := pl.Plan(context.Background(), PlanRequest{
		Mode:                 ModeActive,
		Candidates:           cands,
		EnforceEdgePlacement: true,
		Key:                  key,
		RenderBase:           baseRender,
	})
	if err != nil {
		t.Fatalf("Active Plan: %v", err)
	}
	if activeRes.SelectedStrategy != activeRes.RecommendedStrategy || activeRes.FallbackToBaseline {
		t.Fatalf("expected active mode to adopt recommended strategy %s, got selected=%s fallback=%v (%s)",
			activeRes.RecommendedStrategy, activeRes.SelectedStrategy, activeRes.FallbackToBaseline, activeRes.FallbackReason)
	}
	if activeRes.OrderedGroups[0].FactID != cands[2].Group.FactID {
		t.Fatalf("expected first group to align with warm prefix (%s), got %s",
			cands[2].Group.FactID, activeRes.OrderedGroups[0].FactID)
	}
}

func TestPrecedenceConstraintsLostInTheMiddleAndQueueFallback(t *testing.T) {
	tok := render.NewByteEstimator()
	cands := makePlanCandidates(4)
	// Mark cands[0] as a critical exception anchor and require cands[1] (premise) -> cands[0] (exception).
	cands[0].CriticalEdgeAnchor = true
	constraints := []PrecedenceConstraint{
		{
			Kind:     ConstraintPremiseBeforeException,
			BeforeID: cands[1].Group.FactID,
			AfterID:  cands[0].Group.FactID,
		},
	}

	// Suppose warm slot cached an INVALID order that puts exception cands[0] BEFORE premise cands[1]
	// AND places cands[0] in the middle index 1 of 4 ([25%, 75%) valley)!
	badWarmGroups := []render.AtomicFactGroup{
		cands[2].Group,
		cands[0].Group, // index 1 = middle valley AND precedes premise cands[1]!
		cands[1].Group,
		cands[3].Group,
	}
	baseRender := render.RenderRequest{
		SystemPrompt: "System",
		UserQuery:    "Query",
		Format:       render.FormatProse,
		Budget:       render.FullBudget(0),
	}
	badWarmReq := baseRender
	badWarmReq.Groups = badWarmGroups
	badWarmRendered, _ := render.NewRenderer(tok).Render(badWarmReq)

	key := PhysicalKVKey{
		ModelWeightsID:  "model-7b",
		TokenizerID:     tok.Capabilities().ID,
		Scope:           "tenant:ops",
		PermissionEpoch: 1,
		EngineEpoch:     1,
		BlockSizeTokens: 16,
	}

	obs := StaticObserver{
		Snapshot: ObserverSnapshot{
			Capabilities: CapObservableSlots | CapClientKnownLCP,
			Slots: []SlotObservation{{
				SlotID:            2,
				CachedTokens:      badWarmRendered.Tokenization.IDs,
				NCache:            len(badWarmRendered.Tokenization.IDs),
				UsableProbability: 0.95,
				Key:               key,
			}},
		},
	}

	pl := NewPlanner(tok, obs)
	res, err := pl.Plan(context.Background(), PlanRequest{
		Mode:                 ModeActive,
		Candidates:           cands,
		Constraints:          constraints,
		EnforceEdgePlacement: true,
		Key:                  key,
		RenderBase:           baseRender,
	})
	if err != nil {
		t.Fatalf("Plan with constraints: %v", err)
	}

	// Verify the selected order strictly obeys premise (fact-2) -> exception (fact-1) AND keeps fact-1 out of the middle!
	if ok, reason := ValidatePrecedence(res.OrderedCandidates, constraints); !ok {
		t.Fatalf("selected ordering violated precedence: %s", reason)
	}
	if !ValidateEdgePlacement(res.OrderedCandidates) {
		t.Fatalf("selected ordering violated Lost-in-the-Middle edge placement: %+v", res.OrderedGroups)
	}

	// Test congested slot queue wait rejection: huge queue wait (450ms) must lose to baseline.
	congestedObs := StaticObserver{
		Snapshot: ObserverSnapshot{
			Capabilities: CapObservableSlots | CapClientKnownLCP,
			Slots: []SlotObservation{{
				SlotID:            0,
				IsProcessing:      true,
				QueueWaitMs:       450.0,
				CachedTokens:      badWarmRendered.Tokenization.IDs,
				NCache:            len(badWarmRendered.Tokenization.IDs),
				UsableProbability: 0.80,
				Key:               key,
			}},
		},
	}
	resCongested, err := NewPlanner(tok, congestedObs).Plan(context.Background(), PlanRequest{
		Mode:                 ModeActive,
		Candidates:           cands,
		Constraints:          constraints,
		EnforceEdgePlacement: true,
		Key:                  key,
		RenderBase:           baseRender,
	})
	if err != nil {
		t.Fatal(err)
	}
	if resCongested.SelectedStrategy != "baseline_relevance" || !resCongested.FallbackToBaseline {
		t.Fatalf("expected congested slot to fall back to baseline_relevance, got %s", resCongested.SelectedStrategy)
	}
}

func TestLlamaCppSlotsObserverAndFallback(t *testing.T) {
	tok := render.NewByteEstimator()
	cands := makePlanCandidates(3)
	key := PhysicalKVKey{
		ModelWeightsID:  "m1",
		TokenizerID:     tok.Capabilities().ID,
		Scope:           "s1",
		PermissionEpoch: 1,
		EngineEpoch:     1,
	}

	// 1. Mock healthy localhost GET /slots + timings parser
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/slots" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode([]map[string]any{
			{
				"id":            0,
				"is_processing": false,
				"prompt":        "[System]\nSys\n[Evidence]\n",
				"n_cache":       24,
				"n_prompt":      30,
			},
		})
	}))
	defer srv.Close()

	llamaObs := NewLlamaCppSlotsObserver(srv.URL, key, time.Second)
	snap := llamaObs.Observe(context.Background(), key)
	if snap.StateUnknown || len(snap.Slots) != 1 || snap.Slots[0].NCache != 24 {
		t.Fatalf("unexpected healthy /slots snapshot: %+v", snap)
	}

	timings, err := ParseLlamaCppTimings([]byte(`{"timings":{"prompt_n":128,"prompt_ms":14.5,"cache_n":96,"predicted_n":32,"predicted_ms":110.2}}`))
	if err != nil || timings.CacheN != 96 || timings.PromptN != 128 {
		t.Fatalf("ParseLlamaCppTimings failed: %+v err=%v", timings, err)
	}

	// 2. Non-loopback unauthenticated endpoint rejected safely -> StateUnknown -> deterministic baseline fallback
	remoteObs := NewLlamaCppSlotsObserver("http://example.com:8080", key, 100*time.Millisecond)
	remoteSnap := remoteObs.Observe(context.Background(), key)
	if !remoteSnap.StateUnknown {
		t.Fatalf("expected non-loopback unauthenticated endpoint to report StateUnknown=true")
	}

	// 3. Disabled /slots endpoint (404) -> clean fallback to baseline_relevance
	disabledSrv := httptest.NewServer(http.NotFoundHandler())
	defer disabledSrv.Close()
	disabledObs := NewLlamaCppSlotsObserver(disabledSrv.URL, key, 200*time.Millisecond)
	res, err := NewPlanner(tok, disabledObs).Plan(context.Background(), PlanRequest{
		Mode:       ModeActive,
		Candidates: cands,
		Key:        key,
		RenderBase: render.RenderRequest{SystemPrompt: "S", UserQuery: "Q"},
	})
	if err != nil || !res.FallbackToBaseline || res.SelectedStrategy != "baseline_relevance" {
		t.Fatalf("expected clean fallback on disabled /slots, got res=%+v err=%v", res, err)
	}
}

func TestIterativeDinkelbachComputeJCAAndSessionBootstrap(t *testing.T) {
	// 1. ComputeJCA returns +Inf when 0 correct, and exact sum(E)/sum(correct) otherwise.
	if jca0 := ComputeJCA([]float64{10.0, 12.0}, []bool{false, false}); !math.IsInf(jca0, 1) {
		t.Fatalf("expected +Inf JCA when 0 correct, got %v", jca0)
	}
	jca := ComputeJCA([]float64{10.0, 20.0, 30.0}, []bool{true, false, true})
	if math.Abs(jca-30.0) > 1e-9 {
		t.Fatalf("expected aggregate JCA = (10+20+30)/2 = 30.0, got %v", jca)
	}

	// 2. Session-level paired bootstrap CI: candidate saves ~35% energy at equal accuracy -> AdoptEnergyPlan=true.
	sessions := make([]SessionTrial, 30)
	for i := range sessions {
		sessions[i] = SessionTrial{
			SessionID:    fmt.Sprintf("sess-%02d", i),
			BaseEnergies: []float64{20.0, 22.0, 19.0},
			BaseCorrects: []bool{true, true, i%5 != 0},
			CandEnergies: []float64{12.5, 13.5, 12.0},
			CandCorrects: []bool{true, true, i%5 != 0},
		}
	}
	boot := SessionPairedBootstrap(sessions, 2000, 0x20261218, 0.05, 0.01)
	if !boot.AdoptEnergyPlan || boot.JCARatioUpperBound >= 1.0 || boot.AccuracyDeltaLower <= -0.01 {
		t.Fatalf("expected session paired bootstrap to confirm energy adoption, got %+v", boot)
	}
}

func TestHardenedPlannerModesNaNGuardsAndKVTenantIsolation(t *testing.T) {
	pl := NewPlanner(render.NewByteEstimator(), UnknownObserver{})
	if _, err := pl.Plan(context.Background(), PlanRequest{Mode: Mode("bogus_mode")}); !errors.Is(err, ErrInvalidPlannerMode) {
		t.Fatalf("expected ErrInvalidPlannerMode, got %v", err)
	}

	// Empty slot security fields must NEVER act as wildcards matching a tenant-scoped request.
	reqKey := PhysicalKVKey{ModelWeightsID: "m1", TokenizerID: "t1", Scope: "tenant:a", PermissionEpoch: 2, EngineEpoch: 1}
	emptySlotKey := PhysicalKVKey{}
	if emptySlotKey.CompatibleWith(reqKey) {
		t.Fatalf("empty PhysicalKVKey must not match scoped request key as wildcard")
	}

	// ComputeJCA rejects negative / NaN / Inf energies.
	if !math.IsNaN(ComputeJCA([]float64{-1.0, 5.0}, []bool{true, true})) {
		t.Fatalf("expected NaN on negative energy in ComputeJCA")
	}
	if !math.IsNaN(ComputeJCA([]float64{math.NaN(), 5.0}, []bool{true, true})) {
		t.Fatalf("expected NaN on NaN energy in ComputeJCA")
	}

	// SessionPairedBootstrap requires >= 2 sessions and rejects NaN / negative energies.
	oneSess := []SessionTrial{{
		SessionID:    "s1",
		BaseEnergies: []float64{20.0, 20.0},
		BaseCorrects: []bool{true, true},
		CandEnergies: []float64{10.0, 10.0},
		CandCorrects: []bool{true, true},
	}}
	if b1 := SessionPairedBootstrap(oneSess, 500, 1, 0.05, 0.01); b1.AdoptEnergyPlan {
		t.Fatalf("1-session bootstrap has zero variance and must not permit AdoptEnergyPlan=true")
	}
	nanSess := []SessionTrial{
		oneSess[0],
		{
			SessionID:    "s2",
			BaseEnergies: []float64{math.NaN(), 20.0},
			BaseCorrects: []bool{true, true},
			CandEnergies: []float64{10.0, 10.0},
			CandCorrects: []bool{true, true},
		},
	}
	if bNaN := SessionPairedBootstrap(nanSess, 500, 1, 0.05, 0.01); bNaN.AdoptEnergyPlan {
		t.Fatalf("NaN energy session must fail closed with AdoptEnergyPlan=false")
	}

	// Zero-quality evaluation must serialize cleanly to JSON without +Inf Marshal error.
	cands := makePlanCandidates(2)
	zeroQualModel := DefaultCostModel()
	zeroQualModel.BaseQuality = 0
	zeroRes, err := pl.Plan(context.Background(), PlanRequest{
		Mode:       ModeShadow,
		Candidates: cands,
		Model:      &zeroQualModel,
		RenderBase: render.RenderRequest{SystemPrompt: "S", UserQuery: "Q"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, jErr := json.Marshal(zeroRes); jErr != nil {
		t.Fatalf("PlanResult with 0 quality failed JSON serialization: %v", jErr)
	}
}
