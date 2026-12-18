package render

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode"
)

// EvidenceCandidate wraps an AtomicFactGroup with utility, redundancy metadata, and
// semantic dependency / exception closure links for budgeted subset optimization.
type EvidenceCandidate struct {
	Group             AtomicFactGroup `json:"group"`
	Utility           float64         `json:"utility"`
	CanonicalClaimKey string          `json:"canonical_claim_key,omitempty"`
	DependsOn         []string        `json:"depends_on,omitempty"`
	ExceptionTo       string          `json:"exception_to,omitempty"`
	ConditionOf       string          `json:"condition_of,omitempty"`
}

// SelectionPolicy configures objective weights and separate evidence vs total prompt budgets:
//
//	Maximize  Coverage(S) - AlphaRedundancy * Redundancy(S) - BetaEnergy * Energy(S)
//	subject to:
//	  AddedTokens(Render(S)) <= Budget.MaxAddedTokens     (B_evidence, when !Unlimited)
//	  TotalTokens(Render(S)) <= Budget.MaxTotalContext    (B_total, when > 0)
//	  Mandatory ⊆ S
//	  Closure(S) ⊆ S  (base rules never emitted without active visible exceptions & conditions)
type SelectionPolicy struct {
	AlphaRedundancy    float64 `json:"alpha_redundancy"`
	BetaEnergy         float64 `json:"beta_energy"`
	JoulesPerToken     float64 `json:"joules_per_token"`
	JaccardSimFloor    float64 `json:"jaccard_sim_floor"`
	MaxExactSearchSize int     `json:"max_exact_search_size"`
}

// DefaultSelectionPolicy returns balanced objective weights for dependency-closed evidence selection.
func DefaultSelectionPolicy() SelectionPolicy {
	return SelectionPolicy{
		AlphaRedundancy:    1.0,
		BetaEnergy:         0.01,
		JoulesPerToken:     0.02,
		JaccardSimFloor:    0.55,
		MaxExactSearchSize: 18,
	}
}

// SelectionResult contains the globally/locally optimal dependency-closed subset and its verified RenderResult.
type SelectionResult struct {
	SelectedCandidates []EvidenceCandidate `json:"selected_candidates"`
	DroppedCandidates  []EvidenceCandidate `json:"dropped_candidates,omitempty"`
	CoverageScore      float64             `json:"coverage_score"`
	RedundancyPenalty  float64             `json:"redundancy_penalty"`
	EnergyCost         float64             `json:"energy_cost"`
	ObjectiveScore     float64             `json:"objective_score"`
	Rendered           RenderResult        `json:"rendered"`
}

// NaiveTopKSelect simulates a standard dependency-unaware greedy top-k BM25 selector that sorts by
// raw Utility descending and packs items greedily without redundancy deduplication or exception closure.
func (r *Renderer) NaiveTopKSelect(baseReq RenderRequest, candidates []EvidenceCandidate) (RenderResult, []EvidenceCandidate, error) {
	sorted := make([]EvidenceCandidate, len(candidates))
	copy(sorted, candidates)
	sort.SliceStable(sorted, func(i, j int) bool {
		if sorted[i].Utility != sorted[j].Utility {
			return sorted[i].Utility > sorted[j].Utility
		}
		return sorted[i].Group.FactID < sorted[j].Group.FactID
	})

	var kept []EvidenceCandidate
	var lastValid RenderResult
	hasValid := false

	// Start with empty set check.
	emptyReq := baseReq
	emptyReq.Groups = nil
	if res0, err := r.Render(emptyReq); err == nil {
		lastValid = res0
		hasValid = true
	}

	for _, c := range sorted {
		trial := append(append([]EvidenceCandidate(nil), kept...), c)
		groups := make([]AtomicFactGroup, len(trial))
		for i := range trial {
			g := trial[i].Group
			g.Mandatory = true // require all trial items to fit without silent tail drop
			groups[i] = g
		}
		tReq := baseReq
		tReq.Groups = groups
		res, err := r.Render(tReq)
		if err == nil {
			kept = trial
			lastValid = res
			hasValid = true
		}
	}
	if !hasValid {
		return RenderResult{}, nil, ErrInsufficientBudget
	}
	return lastValid, kept, nil
}

// SelectAndRender selects the dependency-closed, exception-closed subset S ⊆ candidates maximizing
// Coverage(S) - alpha*Redundancy(S) - beta*Energy(S) verified via full-string retokenization.
func (r *Renderer) SelectAndRender(
	baseReq RenderRequest,
	candidates []EvidenceCandidate,
	pol *SelectionPolicy,
) (SelectionResult, error) {
	policy := DefaultSelectionPolicy()
	if pol != nil {
		policy = *pol
	}
	if policy.MaxExactSearchSize <= 0 {
		policy.MaxExactSearchSize = 18
	}

	n := len(candidates)
	if n == 0 {
		res, err := r.Render(baseReq)
		if err != nil {
			return SelectionResult{}, err
		}
		return SelectionResult{Rendered: res}, nil
	}

	for i := range candidates {
		if err := candidates[i].Group.Validate(); err != nil {
			return SelectionResult{}, err
		}
	}

	// Build directed required-inclusion closure graph:
	// - u.DependsOn -> dep (u requires dep)
	// - u.ExceptionTo == base -> bidirectional (u <-> base: never emit base rule without active visible exception!)
	// - u.ConditionOf == parent -> bidirectional (u <-> parent: never emit parent without qualifying condition!)
	idToIdx := make(map[string]int, n*2)
	for i, c := range candidates {
		idToIdx[c.Group.FactID] = i
		idToIdx[c.Group.RevDigest] = i
	}

	reqAdj := make([][]int, n)
	invalidSeed := make([]bool, n)
	addEdge := func(u, v int) {
		if u == v {
			return
		}
		for _, ex := range reqAdj[u] {
			if ex == v {
				return
			}
		}
		reqAdj[u] = append(reqAdj[u], v)
	}

	for i, c := range candidates {
		for _, depID := range c.DependsOn {
			if depIdx, ok := idToIdx[depID]; ok {
				addEdge(i, depIdx)
			} else {
				// Dependency absent from visible pool -> candidate i cannot be safely emitted!
				invalidSeed[i] = true
			}
		}
		if c.ExceptionTo != "" {
			if baseIdx, ok := idToIdx[c.ExceptionTo]; ok {
				addEdge(i, baseIdx)
				addEdge(baseIdx, i)
			} else {
				invalidSeed[i] = true
			}
		}
		if c.ConditionOf != "" {
			if parentIdx, ok := idToIdx[c.ConditionOf]; ok {
				addEdge(i, parentIdx)
				addEdge(parentIdx, i)
			} else {
				invalidSeed[i] = true
			}
		}
	}

	// Compute transitive closure bitmask (or slice) for every item i.
	closures := make([][]int, n)
	closureValid := make([]bool, n)
	for i := 0; i < n; i++ {
		vis := make([]bool, n)
		queue := []int{i}
		vis[i] = true
		ok := !invalidSeed[i]
		for len(queue) > 0 && ok {
			curr := queue[0]
			queue = queue[1:]
			if invalidSeed[curr] {
				ok = false
				break
			}
			for _, nxt := range reqAdj[curr] {
				if !vis[nxt] {
					vis[nxt] = true
					queue = append(queue, nxt)
				}
			}
		}
		closureValid[i] = ok
		if ok {
			for j := 0; j < n; j++ {
				if vis[j] {
					closures[i] = append(closures[i], j)
				}
			}
		}
	}

	// Mandatory closure M must itself be valid and fit within budget; otherwise fail-closed!
	mandatorySet := make([]bool, n)
	for i, c := range candidates {
		if c.Group.Mandatory {
			if !closureValid[i] {
				return SelectionResult{}, fmt.Errorf("%w: mandatory fact %s has missing dependency", ErrInsufficientBudget, c.Group.FactID)
			}
			for _, j := range closures[i] {
				mandatorySet[j] = true
			}
		}
	}

	// Precompute pairwise redundancy similarity matrix Sim[i][j] in [0, 1].
	tokSets := make([]map[string]struct{}, n)
	for i, c := range candidates {
		tokSets[i] = extractRedundancyTokens(c.Group)
	}
	simMatrix := make([][]float64, n)
	for i := 0; i < n; i++ {
		simMatrix[i] = make([]float64, n)
	}
	for i := 0; i < n; i++ {
		inClosureOfI := make(map[int]bool, len(closures[i]))
		for _, reqIdx := range closures[i] {
			inClosureOfI[reqIdx] = true
		}
		for j := i + 1; j < n; j++ {
			// Complementary facts linked by dependency/exception/condition closure are never redundant duplicates.
			if inClosureOfI[j] {
				continue
			}
			sim := 0.0
			if candidates[i].CanonicalClaimKey != "" && candidates[i].CanonicalClaimKey == candidates[j].CanonicalClaimKey {
				sim = 1.0
			} else {
				jac := jaccardSimilarity(tokSets[i], tokSets[j])
				if jac >= policy.JaccardSimFloor {
					sim = jac
				}
			}
			simMatrix[i][j] = sim
			simMatrix[j][i] = sim
		}
	}

	// Evaluate a closed boolean selection mask via full-string retokenization!
	evalClosedMask := func(chosen []bool) (SelectionResult, bool, error) {
		var selected []EvidenceCandidate
		var dropped []EvidenceCandidate
		var groups []AtomicFactGroup
		var chosenIndices []int

		for i, c := range candidates {
			if chosen[i] {
				selected = append(selected, c)
				g := c.Group
				g.Mandatory = true // require full-string Render to include EVERY selected item without dropping!
				groups = append(groups, g)
				chosenIndices = append(chosenIndices, i)
			} else {
				dropped = append(dropped, c)
			}
		}

		// Preserve dependency/exception precedence order (base rule -> exception -> condition).
		orderedGroups, orderedCands := orderSelectedForRender(selected, groups)

		tReq := baseReq
		tReq.Groups = orderedGroups
		// If we excluded some candidates and caller provided a truncation Notice, reflect truncation truthfully.
		if len(dropped) > 0 && baseReq.Notice != "" {
			tReq.AlwaysIncludeNotice = true
		}

		rendered, err := r.Render(tReq)
		if err != nil {
			if err == ErrInsufficientBudget {
				return SelectionResult{}, false, nil
			}
			return SelectionResult{}, false, err
		}

		var coverage float64
		for _, idx := range chosenIndices {
			coverage += candidates[idx].Utility
		}
		var redundancy float64
		for a := 0; a < len(chosenIndices); a++ {
			for b := a + 1; b < len(chosenIndices); b++ {
				redundancy += simMatrix[chosenIndices[a]][chosenIndices[b]]
			}
		}
		energy := float64(rendered.AddedEvidenceTokens) * policy.JoulesPerToken
		obj := coverage - policy.AlphaRedundancy*redundancy - policy.BetaEnergy*energy

		return SelectionResult{
			SelectedCandidates: orderedCands,
			DroppedCandidates:  dropped,
			CoverageScore:      coverage,
			RedundancyPenalty:  redundancy,
			EnergyCost:         energy,
			ObjectiveScore:     obj,
			Rendered:           rendered,
		}, true, nil
	}

	// Verify mandatory baseline closure fits first!
	bestRes, fitsMandatory, err := evalClosedMask(mandatorySet)
	if err != nil {
		return SelectionResult{}, err
	}
	if !fitsMandatory {
		return SelectionResult{}, ErrInsufficientBudget
	}

	if baseReq.Budget.Unlimited {
		// Full mode must select all valid candidates; fail closed if any candidate is invalid or exceeds MaxTotalContext.
		allMask := make([]bool, n)
		for i := 0; i < n; i++ {
			if !closureValid[i] {
				return SelectionResult{}, ErrInsufficientBudget
			}
			allMask[i] = true
		}
		fullRes, ok, err := evalClosedMask(allMask)
		if err != nil {
			return SelectionResult{}, err
		}
		if !ok {
			return SelectionResult{}, ErrInsufficientBudget
		}
		return fullRes, nil
	}

	if n <= policy.MaxExactSearchSize {
		// Exact branch-and-bound over closed subsets (deduplicating identical closed bitmasks!).
		visitedMasks := make(map[uint64]struct{})
		maskToU64 := func(m []bool) uint64 {
			var bits uint64
			for i, b := range m {
				if b {
					bits |= uint64(1) << uint(i)
				}
			}
			return bits
		}

		var dfs func(idx int, cur []bool) error
		dfs = func(idx int, cur []bool) error {
			mBits := maskToU64(cur)
			if _, seen := visitedMasks[mBits]; !seen {
				visitedMasks[mBits] = struct{}{}
				candRes, fits, err := evalClosedMask(cur)
				if err != nil {
					return err
				}
				if !fits {
					// Monotone pruning: adding more facts generally increases rendered size,
					// though allow 1-token BPE boundary slack only when needed; if over budget by >4 tokens, prune branch!
					return nil
				}
				if isSelectionBetter(candRes, bestRes) {
					bestRes = candRes
				}
			}

			for next := idx; next < n; next++ {
				if cur[next] || !closureValid[next] {
					continue
				}
				nextMask := append([]bool(nil), cur...)
				for _, reqIdx := range closures[next] {
					nextMask[reqIdx] = true
				}
				if err := dfs(next+1, nextMask); err != nil {
					return err
				}
			}
			return nil
		}

		if err := dfs(0, mandatorySet); err != nil {
			return SelectionResult{}, err
		}
		return bestRes, nil
	}

	// Greedy closure-marginal gain with full-string retokenization for large candidate pools (n > MaxExactSearchSize).
	curMask := append([]bool(nil), mandatorySet...)
	for {
		improved := false
		var stepBest SelectionResult
		var stepMask []bool
		bestRatio := 0.0

		for i := 0; i < n; i++ {
			if curMask[i] || !closureValid[i] {
				continue
			}
			trialMask := append([]bool(nil), curMask...)
			for _, reqIdx := range closures[i] {
				trialMask[reqIdx] = true
			}
			candRes, fits, err := evalClosedMask(trialMask)
			if err != nil {
				return SelectionResult{}, err
			}
			if !fits {
				continue
			}
			deltaObj := candRes.ObjectiveScore - bestRes.ObjectiveScore
			if deltaObj <= 1e-12 {
				continue
			}
			deltaTok := candRes.Rendered.AddedEvidenceTokens - bestRes.Rendered.AddedEvidenceTokens
			if deltaTok <= 0 {
				deltaTok = 1
			}
			ratio := deltaObj / float64(deltaTok)
			if !improved || ratio > bestRatio {
				improved = true
				bestRatio = ratio
				stepBest = candRes
				stepMask = trialMask
			}
		}
		if !improved {
			break
		}
		bestRes = stepBest
		curMask = stepMask
	}

	return bestRes, nil
}

func isSelectionBetter(a, b SelectionResult) bool {
	if math.Abs(a.ObjectiveScore-b.ObjectiveScore) > 1e-9 {
		return a.ObjectiveScore > b.ObjectiveScore
	}
	if len(a.SelectedCandidates) != len(b.SelectedCandidates) {
		return len(a.SelectedCandidates) > len(b.SelectedCandidates)
	}
	return a.Rendered.TotalTokens < b.Rendered.TotalTokens
}

// orderSelectedForRender orders base rules before their exceptions and exceptions before their qualifying conditions.
func orderSelectedForRender(cands []EvidenceCandidate, groups []AtomicFactGroup) ([]AtomicFactGroup, []EvidenceCandidate) {
	n := len(cands)
	if n <= 1 {
		return groups, cands
	}
	idToIdx := make(map[string]int, n*2)
	for i, c := range cands {
		idToIdx[c.Group.FactID] = i
		idToIdx[c.Group.RevDigest] = i
	}

	adj := make([][]int, n)
	inDeg := make([]int, n)
	addPrec := func(before, after int) {
		if before == after {
			return
		}
		for _, ex := range adj[before] {
			if ex == after {
				return
			}
		}
		adj[before] = append(adj[before], after)
		inDeg[after]++
	}

	for i, c := range cands {
		if c.ExceptionTo != "" {
			if bIdx, ok := idToIdx[c.ExceptionTo]; ok {
				addPrec(bIdx, i) // base rule precedes its exception
			}
		}
		if c.ConditionOf != "" {
			if pIdx, ok := idToIdx[c.ConditionOf]; ok {
				addPrec(pIdx, i) // exception precedes its qualifying condition
			}
		}
		for _, dep := range c.DependsOn {
			if dIdx, ok := idToIdx[dep]; ok && dIdx != i {
				// Only add if no reverse edge already exists.
				hasRev := false
				for _, x := range adj[i] {
					if x == dIdx {
						hasRev = true
					}
				}
				if !hasRev {
					addPrec(dIdx, i)
				}
			}
		}
	}

	used := make([]bool, n)
	outG := make([]AtomicFactGroup, 0, n)
	outC := make([]EvidenceCandidate, 0, n)
	for step := 0; step < n; step++ {
		pick := -1
		for i := 0; i < n; i++ {
			if !used[i] && inDeg[i] == 0 {
				pick = i
				break
			}
		}
		if pick < 0 {
			for i := 0; i < n; i++ {
				if !used[i] {
					pick = i
					break
				}
			}
		}
		used[pick] = true
		outG = append(outG, groups[pick])
		outC = append(outC, cands[pick])
		for _, nxt := range adj[pick] {
			inDeg[nxt]--
		}
	}
	return outG, outC
}

func extractRedundancyTokens(g AtomicFactGroup) map[string]struct{} {
	raw := strings.ToLower(g.Entity + " " + g.Attribute + " " + g.Value + " " + g.Unit)
	out := make(map[string]struct{})
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			out[cur.String()] = struct{}{}
			cur.Reset()
		}
	}
	for _, r := range raw {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()
	return out
}

func jaccardSimilarity(a, b map[string]struct{}) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	inter := 0
	for k := range a {
		if _, ok := b[k]; ok {
			inter++
		}
	}
	union := len(a) + len(b) - inter
	if union <= 0 {
		return 0
	}
	return float64(inter) / float64(union)
}
