package planner

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/RNA4219/uketori/render"
)

var (
	// ErrUnsatisfiablePrecedence indicates mandatory precedence constraints contain a cycle.
	ErrUnsatisfiablePrecedence = errors.New("planner: cyclic or unsatisfiable precedence constraints")
	// ErrInvalidPlannerMode indicates an unsupported planner operating mode was requested.
	ErrInvalidPlannerMode = errors.New("planner: invalid mode (must be \"shadow\" or \"active\")")
)

// Mode controls whether the planner only logs counterfactual recommendations (ModeShadow)
// or actively emits cost-optimal valid candidate orderings (ModeActive).
type Mode string

const (
	ModeShadow Mode = "shadow"
	ModeActive Mode = "active"
)

// ConstraintKind classifies mandatory semantic ordering rules that prefix optimization must never violate.
type ConstraintKind string

const (
	ConstraintPremiseBeforeException ConstraintKind = "premise_before_exception"
	ConstraintCauseBeforeEffect      ConstraintKind = "cause_before_effect"
	ConstraintTemporalOrder          ConstraintKind = "temporal_order"
)

// PrecedenceConstraint requires BeforeID (FactID or RevDigest) to appear strictly before AfterID.
type PrecedenceConstraint struct {
	Kind     ConstraintKind `json:"kind"`
	BeforeID string         `json:"before_id"`
	AfterID  string         `json:"after_id"`
}

// Candidate wraps an AtomicFactGroup with retrieval relevance, temporal metadata, and edge-placement criticality.
type Candidate struct {
	Group              render.AtomicFactGroup `json:"group"`
	RelevanceScore     float64                `json:"relevance_score"`
	ValidFrom          int64                  `json:"valid_from"`
	CriticalEdgeAnchor bool                   `json:"critical_edge_anchor,omitempty"`
}

// CostModel holds calibrated device/backend latency, power, and quality parameters.
type CostModel struct {
	PrefillSetupMs               float64 `json:"prefill_setup_ms"`
	MsPerPrefillToken            float64 `json:"ms_per_prefill_token"`
	JoulesPerPrefillToken        float64 `json:"joules_per_prefill_token"`
	TokenizeCandidateMs          float64 `json:"tokenize_candidate_ms"`
	TokenizeCandidateJoules      float64 `json:"tokenize_candidate_joules"`
	ExpectedDecodeMs             float64 `json:"expected_decode_ms"`
	ExpectedDecodeJoules         float64 `json:"expected_decode_joules"`
	IdlePowerWatts               float64 `json:"idle_power_watts"`
	BaseQuality                  float64 `json:"base_quality"`
	MinQualityFloor              float64 `json:"min_quality_floor"`
	MiddleAnchorQualityPenalty   float64 `json:"middle_anchor_quality_penalty"`
	ReorderQualityPenalty        float64 `json:"reorder_quality_penalty"`
	MaxP95LatencyMs              float64 `json:"max_p95_latency_ms,omitempty"`
	UncertaintyMarginJPerCorrect float64 `json:"uncertainty_margin_j_per_correct"`
	KVBlockSizeTokens            int     `json:"kv_block_size_tokens"`
}

// DefaultCostModel returns conservative default calibration parameters.
func DefaultCostModel() CostModel {
	return CostModel{
		PrefillSetupMs:               4.0,
		MsPerPrefillToken:            0.15,
		JoulesPerPrefillToken:        0.035,
		TokenizeCandidateMs:          0.4,
		TokenizeCandidateJoules:      0.008,
		ExpectedDecodeMs:             40.0,
		ExpectedDecodeJoules:         8.0,
		IdlePowerWatts:               35.0,
		BaseQuality:                  0.92,
		MinQualityFloor:              0.88,
		MiddleAnchorQualityPenalty:   0.12,
		ReorderQualityPenalty:        0.0,
		MaxP95LatencyMs:              500.0,
		UncertaintyMarginJPerCorrect: 0.05,
		KVBlockSizeTokens:            16,
	}
}

// CandidateEvaluation records cost, quality, LCP, and Dinkelbach metrics for one candidate ordering.
type CandidateEvaluation struct {
	StrategyName             string  `json:"strategy_name"`
	TargetSlotID             int     `json:"target_slot_id"`
	ValidPrecedence          bool    `json:"valid_precedence"`
	EdgePlacementOK          bool    `json:"edge_placement_ok"`
	RejectionReason          string  `json:"rejection_reason,omitempty"`
	TotalTokens              int     `json:"total_tokens"`
	LogicalLCPTokens         int     `json:"logical_lcp_tokens"`
	ReusableBlockTokens      int     `json:"reusable_block_tokens"`
	ExpectedNewTokens        float64 `json:"expected_new_tokens"`
	EstimatedLatencyMs       float64 `json:"estimated_latency_ms"`
	EstimatedJoules          float64 `json:"estimated_joules"`
	ExpectedQuality          float64 `json:"expected_quality"`
	JoulesPerCorrect         float64 `json:"joules_per_correct"`
	JoulesPerCorrectInfinite bool    `json:"joules_per_correct_infinite,omitempty"`
	DinkelbachResidual       float64 `json:"dinkelbach_residual"`
}

// PlanRequest specifies retrieval candidates, mandatory precedence rules, render context, and physical KV domain.
type PlanRequest struct {
	Mode                 Mode                   `json:"mode"`
	Candidates           []Candidate            `json:"candidates"`
	Constraints          []PrecedenceConstraint `json:"constraints,omitempty"`
	EnforceEdgePlacement bool                   `json:"enforce_edge_placement"`
	Key                  PhysicalKVKey          `json:"key"`
	RenderBase           render.RenderRequest   `json:"render_base"`
	Model                *CostModel             `json:"model,omitempty"`
}

// DinkelbachStep traces one iteration of Dinkelbach's fractional programming loop:
//
//	F(lambda_t) = max_{x in Feasible} [ lambda_t * q(x) - E(x) ],  lambda_{t+1} = E(x_t*) / q(x_t*)
type DinkelbachStep struct {
	Iteration    int     `json:"iteration"`
	Lambda       float64 `json:"lambda"`
	BestStrategy string  `json:"best_strategy"`
	MaxSurplus   float64 `json:"max_surplus"`
	Converged    bool    `json:"converged"`
}

// PlanResult contains the active ordered candidates, shadow/active recommendation, and full evaluation trace.
type PlanResult struct {
	Mode                   Mode                     `json:"mode"`
	FallbackToBaseline     bool                     `json:"fallback_to_baseline"`
	FallbackReason         string                   `json:"fallback_reason,omitempty"`
	SelectedStrategy       string                   `json:"selected_strategy"`
	RecommendedStrategy    string                   `json:"recommended_strategy"`
	RecommendedSlotID      int                      `json:"recommended_slot_id"`
	OrderedCandidates      []Candidate              `json:"ordered_candidates"`
	OrderedGroups          []render.AtomicFactGroup `json:"ordered_groups"`
	BaselineLambdaJCorrect float64                  `json:"baseline_lambda_j_per_correct"`
	FinalLambdaJCorrect    float64                  `json:"final_lambda_j_per_correct"`
	DinkelbachTrace        []DinkelbachStep         `json:"dinkelbach_trace,omitempty"`
	Evaluations            []CandidateEvaluation    `json:"evaluations"`
	Observation            ObserverSnapshot         `json:"observation"`
}

// Planner optimizes candidate ordering under strict precedence and Lost-in-the-Middle guards
// using the Dinkelbach Joules-per-Correct-Answer criterion.
type Planner struct {
	renderer  *render.Renderer
	tokenizer render.Tokenizer
	observer  PrefixObserver
}

// NewPlanner constructs a Planner with a renderer/tokenizer and optional PrefixObserver.
func NewPlanner(tok render.Tokenizer, obs PrefixObserver) *Planner {
	if tok == nil {
		tok = render.NewByteEstimator()
	}
	if obs == nil {
		obs = UnknownObserver{}
	}
	return &Planner{
		renderer:  render.NewRenderer(tok),
		tokenizer: tok,
		observer:  obs,
	}
}

// Plan computes the optimal valid candidate order (and respects ModeShadow vs ModeActive).
func (p *Planner) Plan(ctx context.Context, req PlanRequest) (PlanResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	mode := req.Mode
	if mode == "" {
		mode = ModeShadow
	} else if mode != ModeShadow && mode != ModeActive {
		return PlanResult{}, fmt.Errorf("%w: %q", ErrInvalidPlannerMode, req.Mode)
	}
	model := DefaultCostModel()
	if req.Model != nil {
		model = *req.Model
	}
	blockSize := req.Key.BlockSizeTokens
	if blockSize <= 0 {
		blockSize = model.KVBlockSizeTokens
	}
	if blockSize <= 0 {
		blockSize = 16
	}

	if len(req.Candidates) == 0 {
		return PlanResult{
			Mode:                mode,
			SelectedStrategy:    "baseline_relevance",
			RecommendedStrategy: "baseline_relevance",
			RecommendedSlotID:   -1,
		}, nil
	}

	// 1. Construct baseline deterministic relevance order (RelevanceScore DESC -> FactID ASC -> RevDigest ASC),
	// topologically repaired so baseline always satisfies mandatory precedence constraints.
	relSorted := make([]Candidate, len(req.Candidates))
	copy(relSorted, req.Candidates)
	sort.SliceStable(relSorted, func(i, j int) bool {
		if relSorted[i].RelevanceScore != relSorted[j].RelevanceScore {
			return relSorted[i].RelevanceScore > relSorted[j].RelevanceScore
		}
		if relSorted[i].Group.FactID != relSorted[j].Group.FactID {
			return relSorted[i].Group.FactID < relSorted[j].Group.FactID
		}
		return relSorted[i].Group.RevDigest < relSorted[j].Group.RevDigest
	})

	baselineOrder, err := topologicalRepair(relSorted, req.Constraints)
	if err != nil {
		return PlanResult{}, err
	}

	obs := p.observer.Observe(ctx, req.Key)

	// Fast safe fallback when prefix state is unknown or no compatible slots exist.
	var compatibleSlots []SlotObservation
	if !obs.StateUnknown {
		for _, sl := range obs.Slots {
			if sl.Stale || math.IsNaN(sl.UsableProbability) || sl.UsableProbability <= 0 || sl.UsableProbability > 1 {
				continue
			}
			if math.IsNaN(sl.QueueWaitMs) || math.IsInf(sl.QueueWaitMs, 0) || sl.QueueWaitMs < 0 {
				continue
			}
			if !sl.Key.CompatibleWith(req.Key) {
				continue
			}
			slotCopy := sl
			if len(slotCopy.CachedTokens) == 0 && slotCopy.NCache > 0 && slotCopy.DetokenizedPrompt != "" {
				if tRes, err := p.tokenizer.Tokenize(slotCopy.DetokenizedPrompt); err == nil {
					slotCopy.CachedTokens = tRes.IDs
				}
			}
			if len(slotCopy.CachedTokens) > 0 && (slotCopy.NCache > 0 || len(sl.CachedTokens) > 0) {
				compatibleSlots = append(compatibleSlots, slotCopy)
			}
		}
	}

	type namedProposal struct {
		name   string
		slotID int
		slot   *SlotObservation
		order  []Candidate
	}

	proposals := []namedProposal{
		{name: "baseline_relevance", slotID: -1, order: baselineOrder},
	}

	// Add cold baseline paired with best compatible warm slot (same relevance order, warm slot reuse).
	for i := range compatibleSlots {
		sl := compatibleSlots[i]
		proposals = append(proposals, namedProposal{
			name:   fmt.Sprintf("baseline_on_slot_%d", sl.SlotID),
			slotID: sl.SlotID,
			slot:   &sl,
			order:  baselineOrder,
		})
	}

	// Generate prefix-aligned and edge-anchored permutations when compatible slots are observable.
	for i := range compatibleSlots {
		sl := compatibleSlots[i]
		aligned := buildPrefixAlignedProposal(baselineOrder, sl.CachedTokens, req.RenderBase, p.renderer)
		proposals = append(proposals, namedProposal{
			name:   fmt.Sprintf("prefix_aligned_slot_%d", sl.SlotID),
			slotID: sl.SlotID,
			slot:   &sl,
			order:  aligned,
		})

		if req.EnforceEdgePlacement && len(baselineOrder) >= 4 {
			edgeAnchored := buildEdgeAnchoredProposal(aligned)
			proposals = append(proposals, namedProposal{
				name:   fmt.Sprintf("edge_anchored_slot_%d", sl.SlotID),
				slotID: sl.SlotID,
				slot:   &sl,
				order:  edgeAnchored,
			})
		}
	}

	// Evaluate all proposals (accounting for exploration tokenization overhead across proposals).
	numExplored := len(proposals)
	evals := make([]CandidateEvaluation, 0, numExplored)

	// Evaluate baseline first to obtain lambda = E_B / q_B.
	baseEval, err := p.evaluateProposal(proposals[0].name, proposals[0].slotID, proposals[0].slot, proposals[0].order, req, model, blockSize, 1, 0)
	if err != nil {
		return PlanResult{}, err
	}
	if baseEval.ExpectedQuality <= 0 || baseEval.JoulesPerCorrectInfinite {
		return PlanResult{
			Mode:                mode,
			FallbackToBaseline:  true,
			FallbackReason:      "baseline expected quality is 0 (undefined Joules/correct)",
			SelectedStrategy:    "baseline_relevance",
			RecommendedStrategy: "baseline_relevance",
			RecommendedSlotID:   -1,
			OrderedCandidates:   baselineOrder,
			OrderedGroups:       extractGroups(baselineOrder),
			Evaluations:         []CandidateEvaluation{baseEval},
			Observation:         obs,
		}, nil
	}
	baseLambda := baseEval.EstimatedJoules / baseEval.ExpectedQuality
	baseEval.DinkelbachResidual = 0
	evals = append(evals, baseEval)
	evalProposalMap := []int{0}

	for i := 1; i < len(proposals); i++ {
		prop := proposals[i]
		ev, err := p.evaluateProposal(prop.name, prop.slotID, prop.slot, prop.order, req, model, blockSize, numExplored, baseLambda)
		if err != nil {
			continue
		}
		deltaE := ev.EstimatedJoules - baseEval.EstimatedJoules
		deltaQ := ev.ExpectedQuality - baseEval.ExpectedQuality
		ev.DinkelbachResidual = deltaE - baseLambda*deltaQ
		evals = append(evals, ev)
		evalProposalMap = append(evalProposalMap, i)
	}

	// Pick a constraint-satisfying initial solution for Dinkelbach fractional optimization.
	initialFeasibleIdx := -1
	for idx, ev := range evals {
		if ev.RejectionReason == "" && ev.ExpectedQuality > 0 && !ev.JoulesPerCorrectInfinite {
			initialFeasibleIdx = idx
			break
		}
	}

	const maxDinkelbachIters = 16
	currIdx := 0
	currLambda := baseLambda
	var trace []DinkelbachStep

	if initialFeasibleIdx >= 0 {
		currIdx = initialFeasibleIdx
		currLambda = evals[currIdx].EstimatedJoules / evals[currIdx].ExpectedQuality

		for iter := 0; iter < maxDinkelbachIters; iter++ {
			tol := 1e-9 * math.Max(1.0, math.Abs(evals[currIdx].EstimatedJoules))
			starIdx := currIdx
			maxSurplus := currLambda*evals[currIdx].ExpectedQuality - evals[currIdx].EstimatedJoules

			for idx, ev := range evals {
				if ev.RejectionReason != "" || ev.ExpectedQuality <= 0 || ev.JoulesPerCorrectInfinite {
					continue
				}
				surplus := currLambda*ev.ExpectedQuality - ev.EstimatedJoules
				if surplus > maxSurplus+tol {
					maxSurplus = surplus
					starIdx = idx
				}
			}

			converged := starIdx == currIdx || maxSurplus <= tol
			trace = append(trace, DinkelbachStep{
				Iteration:    iter,
				Lambda:       currLambda,
				BestStrategy: evals[starIdx].StrategyName,
				MaxSurplus:   maxSurplus,
				Converged:    converged,
			})
			currIdx = starIdx
			currLambda = evals[starIdx].EstimatedJoules / evals[starIdx].ExpectedQuality
			if converged {
				break
			}
		}
	}

	// Enforce uncertainty margin against baseline before adopting a non-baseline optimum.
	bestIdx := 0
	bestEval := baseEval
	bestOrder := baselineOrder
	if initialFeasibleIdx >= 0 && currIdx != 0 {
		cand := evals[currIdx]
		margin := model.UncertaintyMarginJPerCorrect
		if math.IsNaN(margin) || margin < 0 {
			margin = 0
		}
		if cand.RejectionReason == "" && !cand.JoulesPerCorrectInfinite &&
			(baseEval.RejectionReason != "" ||
				((cand.EstimatedJoules*baseEval.ExpectedQuality < baseEval.EstimatedJoules*cand.ExpectedQuality) &&
					(baseEval.JoulesPerCorrect-cand.JoulesPerCorrect) > margin)) {
			bestIdx = currIdx
			bestEval = cand
			bestOrder = proposals[evalProposalMap[currIdx]].order
		}
	}

	fallback := false
	fallbackReason := ""
	if obs.StateUnknown {
		fallback = true
		fallbackReason = obs.Reason
	} else if len(compatibleSlots) == 0 {
		fallback = true
		fallbackReason = "no compatible non-stale slots observed"
	} else if bestIdx == 0 {
		fallback = true
		fallbackReason = "no candidate ordering improved Joules/correct beyond uncertainty and precedence/SLO guards"
	}

	selectedOrder := bestOrder
	selectedStrategy := bestEval.StrategyName
	if mode == ModeShadow {
		selectedOrder = baselineOrder
		selectedStrategy = "baseline_relevance"
	}

	return PlanResult{
		Mode:                   mode,
		FallbackToBaseline:     fallback,
		FallbackReason:         fallbackReason,
		SelectedStrategy:       selectedStrategy,
		RecommendedStrategy:    bestEval.StrategyName,
		RecommendedSlotID:      bestEval.TargetSlotID,
		OrderedCandidates:      selectedOrder,
		OrderedGroups:          extractGroups(selectedOrder),
		BaselineLambdaJCorrect: baseLambda,
		FinalLambdaJCorrect:    currLambda,
		DinkelbachTrace:        trace,
		Evaluations:            evals,
		Observation:            obs,
	}, nil
}

func (p *Planner) evaluateProposal(
	name string,
	slotID int,
	slot *SlotObservation,
	order []Candidate,
	req PlanRequest,
	model CostModel,
	blockSize int,
	exploredCount int,
	baselineLambda float64,
) (CandidateEvaluation, error) {
	_ = baselineLambda
	validPrec, precReason := ValidatePrecedence(order, req.Constraints)
	edgeOK := ValidateEdgePlacement(order)

	rReq := req.RenderBase
	rReq.Groups = extractGroups(order)
	if rReq.Budget.MaxAddedTokens == 0 && !rReq.Budget.Unlimited {
		rReq.Budget = render.FullBudget(0)
	}
	rendered, err := p.renderer.Render(rReq)
	if err != nil {
		return CandidateEvaluation{}, err
	}

	totalTokens := rendered.TotalTokens
	lcpTokens := 0
	reusableBlocks := 0
	queueWaitMs := 0.0
	usableProb := 0.0

	if slot != nil && len(slot.CachedTokens) > 0 {
		lcpTokens = computeLCP(rendered.Tokenization.IDs, slot.CachedTokens)
		if slot.NCache > 0 && lcpTokens > slot.NCache {
			lcpTokens = slot.NCache
		}
		reusableBlocks = blockSize * (lcpTokens / blockSize)
		queueWaitMs = slot.QueueWaitMs
		usableProb = slot.UsableProbability
	}

	expectedAvoided := usableProb * float64(reusableBlocks)
	expectedNew := float64(totalTokens) - expectedAvoided
	if expectedNew < 0 {
		expectedNew = 0
	}

	exploreMs := float64(exploredCount-1) * model.TokenizeCandidateMs
	exploreJ := float64(exploredCount-1) * model.TokenizeCandidateJoules
	if exploredCount <= 1 {
		exploreMs = 0
		exploreJ = 0
	}

	prefillMs := model.PrefillSetupMs + expectedNew*model.MsPerPrefillToken
	totalLatencyMs := exploreMs + queueWaitMs + prefillMs + model.ExpectedDecodeMs

	dynamicJ := exploreJ + expectedNew*model.JoulesPerPrefillToken + model.ExpectedDecodeJoules
	idleJ := model.IdlePowerWatts * (totalLatencyMs / 1000.0)
	totalJoules := dynamicJ + idleJ

	quality := model.BaseQuality
	if name != "baseline_relevance" && !sameOrder(order, req.Candidates) {
		quality -= model.ReorderQualityPenalty
	}
	if !edgeOK {
		quality -= model.MiddleAnchorQualityPenalty
	}
	if quality < 0 {
		quality = 0
	}

	var rejection string
	if math.IsNaN(totalLatencyMs) || math.IsInf(totalLatencyMs, 0) || totalLatencyMs < 0 ||
		math.IsNaN(totalJoules) || math.IsInf(totalJoules, 0) || totalJoules < 0 ||
		math.IsNaN(quality) || math.IsInf(quality, 0) {
		rejection = "non-finite or negative cost model evaluation"
		totalLatencyMs = 0
		totalJoules = 0
		quality = 0
	} else if !validPrec {
		rejection = precReason
	} else if req.EnforceEdgePlacement && !edgeOK {
		rejection = "critical edge anchor displaced into middle valley (Lost-in-the-Middle guard)"
	} else if math.IsNaN(model.MinQualityFloor) || quality < model.MinQualityFloor {
		rejection = fmt.Sprintf("expected quality %.4f below floor %.4f", quality, model.MinQualityFloor)
	} else if math.IsNaN(model.MaxP95LatencyMs) || (model.MaxP95LatencyMs > 0 && totalLatencyMs > model.MaxP95LatencyMs) {
		rejection = fmt.Sprintf("estimated latency %.2fms exceeds P95 SLO %.2fms", totalLatencyMs, model.MaxP95LatencyMs)
	}

	jPerCorrect := 0.0
	jInfinite := true
	if quality > 0 {
		rawJ := totalJoules / quality
		if !math.IsNaN(rawJ) && !math.IsInf(rawJ, 0) {
			jPerCorrect = rawJ
			jInfinite = false
		}
	}

	return CandidateEvaluation{
		StrategyName:             name,
		TargetSlotID:             slotID,
		ValidPrecedence:          validPrec,
		EdgePlacementOK:          edgeOK,
		RejectionReason:          rejection,
		TotalTokens:              totalTokens,
		LogicalLCPTokens:         lcpTokens,
		ReusableBlockTokens:      reusableBlocks,
		ExpectedNewTokens:        expectedNew,
		EstimatedLatencyMs:       totalLatencyMs,
		EstimatedJoules:          totalJoules,
		ExpectedQuality:          quality,
		JoulesPerCorrect:         jPerCorrect,
		JoulesPerCorrectInfinite: jInfinite,
	}, nil
}

// ValidatePrecedence verifies that every mandatory precedence constraint (premise->exception,
// cause->effect, temporal order) holds strictly in order.
func ValidatePrecedence(order []Candidate, constraints []PrecedenceConstraint) (bool, string) {
	if len(constraints) == 0 {
		return true, ""
	}
	pos := make(map[string]int, len(order)*2)
	for i, c := range order {
		if _, exists := pos[c.Group.RevDigest]; !exists {
			pos[c.Group.RevDigest] = i
		}
		if _, exists := pos[c.Group.FactID]; !exists {
			pos[c.Group.FactID] = i
		}
	}
	for _, con := range constraints {
		pBefore, okB := pos[con.BeforeID]
		pAfter, okA := pos[con.AfterID]
		if okB && okA && pBefore >= pAfter {
			return false, fmt.Sprintf("precedence violation (%s): %s at %d must precede %s at %d",
				con.Kind, con.BeforeID, pBefore, con.AfterID, pAfter)
		}
	}
	return true, ""
}

// ValidateEdgePlacement checks that no CriticalEdgeAnchor candidate sits in the interior [25%, 75%) middle valley
// when 4 or more candidates are present.
func ValidateEdgePlacement(order []Candidate) bool {
	n := len(order)
	if n < 4 {
		return true
	}
	midStart := n / 4
	midEnd := n - (n / 4)
	for i, c := range order {
		if c.CriticalEdgeAnchor && i >= midStart && i < midEnd {
			return false
		}
	}
	return true
}

func topologicalRepair(initial []Candidate, constraints []PrecedenceConstraint) ([]Candidate, error) {
	n := len(initial)
	if n <= 1 || len(constraints) == 0 {
		cp := make([]Candidate, n)
		copy(cp, initial)
		return cp, nil
	}

	idToIndices := make(map[string][]int, n*2)
	for i, c := range initial {
		idToIndices[c.Group.RevDigest] = append(idToIndices[c.Group.RevDigest], i)
		if c.Group.FactID != c.Group.RevDigest {
			idToIndices[c.Group.FactID] = append(idToIndices[c.Group.FactID], i)
		}
	}

	adj := make([][]int, n)
	inDeg := make([]int, n)
	seenEdge := make(map[[2]int]struct{})

	for _, con := range constraints {
		bs := idToIndices[con.BeforeID]
		as := idToIndices[con.AfterID]
		for _, u := range bs {
			for _, v := range as {
				if u == v {
					return nil, fmt.Errorf("%w: self-dependency on %s", ErrUnsatisfiablePrecedence, con.BeforeID)
				}
				edge := [2]int{u, v}
				if _, dup := seenEdge[edge]; !dup {
					seenEdge[edge] = struct{}{}
					adj[u] = append(adj[u], v)
					inDeg[v]++
				}
			}
		}
	}

	// Deterministic priority queue preserving initial rank order whenever in-degree == 0.
	used := make([]bool, n)
	out := make([]Candidate, 0, n)
	for step := 0; step < n; step++ {
		pick := -1
		for i := 0; i < n; i++ {
			if !used[i] && inDeg[i] == 0 {
				pick = i
				break
			}
		}
		if pick < 0 {
			return nil, ErrUnsatisfiablePrecedence
		}
		used[pick] = true
		out = append(out, initial[pick])
		for _, nxt := range adj[pick] {
			inDeg[nxt]--
		}
	}
	return out, nil
}

func buildPrefixAlignedProposal(
	baseline []Candidate,
	cachedTokens []uint32,
	baseReq render.RenderRequest,
	renderer *render.Renderer,
) []Candidate {
	remaining := make([]Candidate, len(baseline))
	copy(remaining, baseline)
	chosen := make([]Candidate, 0, len(baseline))

	// Greedily extend the prefix with whichever remaining candidate maximizes token LCP with cachedTokens.
	for len(remaining) > 0 {
		bestIdx := 0
		bestLCP := -1
		for i, cand := range remaining {
			trialGroups := make([]render.AtomicFactGroup, len(chosen)+1)
			for j := range chosen {
				trialGroups[j] = chosen[j].Group
			}
			trialGroups[len(chosen)] = cand.Group

			rReq := baseReq
			rReq.Groups = trialGroups
			rReq.Budget = render.FullBudget(0)
			res, err := renderer.Render(rReq)
			if err != nil {
				continue
			}
			lcp := computeLCP(res.Tokenization.IDs, cachedTokens)
			if lcp > bestLCP {
				bestLCP = lcp
				bestIdx = i
			}
		}
		chosen = append(chosen, remaining[bestIdx])
		remaining = append(remaining[:bestIdx], remaining[bestIdx+1:]...)
	}
	return chosen
}

func buildEdgeAnchoredProposal(order []Candidate) []Candidate {
	var nonAnchors []Candidate
	var anchors []Candidate
	for _, c := range order {
		if c.CriticalEdgeAnchor {
			anchors = append(anchors, c)
		} else {
			nonAnchors = append(nonAnchors, c)
		}
	}
	// Place non-anchor prefix items first (preserving warm prefix reuse at the start!),
	// and place critical anchors at the recency tail edge so they never fall in the middle valley!
	out := make([]Candidate, 0, len(order))
	out = append(out, nonAnchors...)
	out = append(out, anchors...)
	return out
}

func computeLCP(a, b []uint32) int {
	limit := len(a)
	if len(b) < limit {
		limit = len(b)
	}
	for i := 0; i < limit; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return limit
}

func extractGroups(cands []Candidate) []render.AtomicFactGroup {
	out := make([]render.AtomicFactGroup, len(cands))
	for i, c := range cands {
		out[i] = c.Group
	}
	return out
}

func sameOrder(a, b []Candidate) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Group.RevDigest != b[i].Group.RevDigest {
			return false
		}
	}
	return true
}
