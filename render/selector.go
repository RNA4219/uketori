package render

import (
	"errors"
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
			g.Mandatory = true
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
	rawCandidates []EvidenceCandidate,
	pol *SelectionPolicy,
) (SelectionResult, error) {
	policy := DefaultSelectionPolicy()
	if pol != nil {
		policy = *pol
	}
	if policy.MaxExactSearchSize <= 0 {
		policy.MaxExactSearchSize = 18
	}

	n := len(rawCandidates)
	if n == 0 {
		emptyReq := baseReq
		emptyReq.Groups = nil
		res, err := r.Render(emptyReq)
		if err != nil {
			return SelectionResult{}, err
		}
		energy := float64(res.AddedEvidenceTokens) * policy.JoulesPerToken
		return SelectionResult{
			EnergyCost:     energy,
			ObjectiveScore: -policy.BetaEnergy * energy,
			Rendered:       res,
		}, nil
	}

	// Normalize candidates and automatically propagate AtomicFactGroup.DependsOnRevs and MandatoryExceptionOfFact.
	candidates := make([]EvidenceCandidate, n)
	for i := range rawCandidates {
		c := rawCandidates[i]
		if err := c.Group.Validate(); err != nil {
			return SelectionResult{}, err
		}
		c.DependsOn = mergeUniqueStrings(c.DependsOn, c.Group.DependsOnRevs)
		if c.ExceptionTo == "" && c.Group.MandatoryExceptionOfFact != "" {
			c.ExceptionTo = c.Group.MandatoryExceptionOfFact
		}
		candidates[i] = c
	}

	// Map both FactID and RevDigest to ALL matching candidate indices so multiple revisions sharing
	// a FactID never overwrite each other's mandatory exception closure edges.
	idToIndices := make(map[string][]int, n*2)
	appendUniqueIdx := func(key string, idx int) {
		if key == "" {
			return
		}
		for _, ex := range idToIndices[key] {
			if ex == idx {
				return
			}
		}
		idToIndices[key] = append(idToIndices[key], idx)
	}
	for i, c := range candidates {
		appendUniqueIdx(c.Group.FactID, i)
		appendUniqueIdx(c.Group.RevDigest, i)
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
			if targets := idToIndices[depID]; len(targets) > 0 {
				for _, depIdx := range targets {
					addEdge(i, depIdx)
				}
			} else {
				// Dependency absent/expired/out-of-scope -> candidate i cannot be safely emitted!
				invalidSeed[i] = true
			}
		}
		if c.ExceptionTo != "" {
			if targets := idToIndices[c.ExceptionTo]; len(targets) > 0 {
				for _, baseIdx := range targets {
					addEdge(i, baseIdx)
					addEdge(baseIdx, i)
				}
			} else {
				invalidSeed[i] = true
			}
		}
		if c.ConditionOf != "" {
			if targets := idToIndices[c.ConditionOf]; len(targets) > 0 {
				for _, parentIdx := range targets {
					addEdge(i, parentIdx)
					addEdge(parentIdx, i)
				}
			} else {
				invalidSeed[i] = true
			}
		}
	}

	// Compute transitive closure for every item i.
	closures := make([][]int, n)
	closureValid := make([]bool, n)
	inClosure := make([][]bool, n)
	for i := 0; i < n; i++ {
		inClosure[i] = make([]bool, n)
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
					inClosure[i][j] = true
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

	// Precompute bidirectional pairwise redundancy similarity matrix Sim[i][j] in [0, 1].
	tokSets := make([]map[string]struct{}, n)
	for i, c := range candidates {
		tokSets[i] = extractRedundancyTokens(c.Group)
	}
	simMatrix := make([][]float64, n)
	for i := 0; i < n; i++ {
		simMatrix[i] = make([]float64, n)
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			// Complementary facts linked in either direction by dependency/exception/condition closure are never redundant duplicates.
			if inClosure[i][j] || inClosure[j][i] {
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

	// Measure notice token allowance for bounded non-monotonic pruning slack.
	const baseBPESlack = 8
	noticeAllowance := 0
	if baseReq.Notice != "" && !baseReq.AlwaysIncludeNotice {
		tok := r.tokenizer
		if tok == nil {
			tok = NewByteEstimator()
		}
		if nt, err := tok.Tokenize("[Notice] " + baseReq.Notice + "\n"); err == nil {
			noticeAllowance = nt.Count() + 2
		}
	}
	pruningSlack := baseBPESlack + noticeAllowance

	evalClosedMask := func(chosen []bool, computeOvershoot bool) (SelectionResult, bool, int, error) {
		var selected []EvidenceCandidate
		var dropped []EvidenceCandidate
		var groups []AtomicFactGroup
		var chosenIndices []int

		for i, c := range candidates {
			if chosen[i] {
				selected = append(selected, c)
				g := c.Group
				g.Mandatory = true
				groups = append(groups, g)
				chosenIndices = append(chosenIndices, i)
			} else {
				dropped = append(dropped, c)
			}
		}

		orderedGroups, orderedCands := orderSelectedForRender(selected, groups)

		tReq := baseReq
		tReq.Groups = orderedGroups
		if len(dropped) > 0 && baseReq.Notice != "" {
			tReq.AlwaysIncludeNotice = true
		}

		rendered, err := r.Render(tReq)
		if err != nil && errors.Is(err, ErrInsufficientBudget) && len(orderedGroups) == 0 && !baseReq.AlwaysIncludeNotice {
			// When 0 groups are selected and AlwaysIncludeNotice was not requested by caller, fall back cleanly to 0 groups + 0 notice.
			tReqNoNotice := baseReq
			tReqNoNotice.Groups = nil
			tReqNoNotice.Notice = ""
			tReqNoNotice.AlwaysIncludeNotice = false
			rendered, err = r.Render(tReqNoNotice)
			if err == nil && len(dropped) > 0 {
				for _, dc := range dropped {
					rendered.DroppedGroups = append(rendered.DroppedGroups, dc.Group)
				}
			}
		}
		if err != nil {
			if errors.Is(err, ErrInsufficientBudget) {
				overshoot := pruningSlack + 1
				if computeOvershoot && (!baseReq.Budget.Unlimited || baseReq.Budget.MaxTotalContext > 0) {
					probeReq := tReq
					probeReq.Budget = FullBudget(0)
					if probeRes, pErr := r.Render(probeReq); pErr == nil {
						over := 0
						if !baseReq.Budget.Unlimited && probeRes.AddedEvidenceTokens > baseReq.Budget.MaxAddedTokens {
							over = max(over, probeRes.AddedEvidenceTokens-baseReq.Budget.MaxAddedTokens)
						}
						if baseReq.Budget.MaxTotalContext > 0 && probeRes.TotalTokens > baseReq.Budget.MaxTotalContext {
							over = max(over, probeRes.TotalTokens-baseReq.Budget.MaxTotalContext)
						}
						overshoot = over
					}
				}
				return SelectionResult{}, false, overshoot, nil
			}
			return SelectionResult{}, false, 0, err
		}

		if len(dropped) > 0 && len(rendered.DroppedGroups) == 0 {
			for _, dc := range dropped {
				rendered.DroppedGroups = append(rendered.DroppedGroups, dc.Group)
			}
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
		}, true, 0, nil
	}

	// Verify mandatory baseline closure fits first!
	bestRes, fitsMandatory, _, err := evalClosedMask(mandatorySet, false)
	if err != nil {
		return SelectionResult{}, err
	}
	if !fitsMandatory {
		return SelectionResult{}, ErrInsufficientBudget
	}

	// Construct mask of all closure-valid candidates (optional candidates with broken/expired dependencies are withheld).
	allValidMask := make([]bool, n)
	hasAnyValid := false
	for i := 0; i < n; i++ {
		if closureValid[i] {
			allValidMask[i] = true
			hasAnyValid = true
		}
	}

	// Only short-circuit in Unlimited (Full) mode when MaxTotalContext is unconstrained (<= 0);
	// when MaxTotalContext > 0, run subset optimization if allValidMask exceeds MaxTotalContext!
	if baseReq.Budget.Unlimited && baseReq.Budget.MaxTotalContext <= 0 {
		fullRes, ok, _, err := evalClosedMask(allValidMask, false)
		if err != nil {
			return SelectionResult{}, err
		}
		if !ok {
			return SelectionResult{}, ErrInsufficientBudget
		}
		return fullRes, nil
	}

	// Pre-evaluate allValidMask upfront so non-monotonic Notice disappearance (len(dropped)==0) or BPE merges are never missed.
	if hasAnyValid {
		if fullCand, ok, _, fErr := evalClosedMask(allValidMask, false); fErr != nil {
			return SelectionResult{}, fErr
		} else if ok && isSelectionBetter(fullCand, bestRes) {
			bestRes = fullCand
		}
	}

	runGreedy := n > policy.MaxExactSearchSize
	if !runGreedy {
		// Arbitrary-length packed byte key avoids uint64(1)<<64 shift overflow when n >= 64,
		// and maxExactDFSStates prevents exponential blowup if caller sets a large MaxExactSearchSize.
		const maxExactDFSStates = 4096
		visitedMasks := make(map[string]struct{})
		visitedMasks[maskToKey(mandatorySet)] = struct{}{}
		if hasAnyValid {
			visitedMasks[maskToKey(allValidMask)] = struct{}{}
		}

		var dfs func(idx int, cur []bool) error
		dfs = func(idx int, cur []bool) error {
			if len(visitedMasks) >= maxExactDFSStates {
				runGreedy = true
				return nil
			}
			mKey := maskToKey(cur)
			if _, seen := visitedMasks[mKey]; !seen {
				visitedMasks[mKey] = struct{}{}
				candRes, fits, overshoot, err := evalClosedMask(cur, true)
				if err != nil {
					return err
				}
				if !fits {
					if overshoot > pruningSlack {
						return nil
					}
				} else if isSelectionBetter(candRes, bestRes) {
					bestRes = candRes
				}
			}

			for next := idx; next < n; next++ {
				if len(visitedMasks) >= maxExactDFSStates {
					runGreedy = true
					return nil
				}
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
		if !runGreedy {
			return bestRes, nil
		}
	}

	// Greedy closure-marginal gain with full-string retokenization for large candidate pools (n > MaxExactSearchSize).
	curMask := append([]bool(nil), mandatorySet...)
	curBest := bestRes
	if mandatoryRes, ok, _, _ := evalClosedMask(curMask, false); ok {
		curBest = mandatoryRes
	}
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
			candRes, fits, _, err := evalClosedMask(trialMask, false)
			if err != nil {
				return SelectionResult{}, err
			}
			if !fits {
				continue
			}
			deltaObj := candRes.ObjectiveScore - curBest.ObjectiveScore
			if deltaObj <= 1e-12 {
				continue
			}
			deltaTok := candRes.Rendered.AddedEvidenceTokens - curBest.Rendered.AddedEvidenceTokens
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
		curBest = stepBest
		curMask = stepMask
		if isSelectionBetter(curBest, bestRes) {
			bestRes = curBest
		}
	}

	return bestRes, nil
}

func maskToKey(m []bool) string {
	buf := make([]byte, (len(m)+7)/8)
	for i, b := range m {
		if b {
			buf[i>>3] |= byte(1) << uint(i&7)
		}
	}
	return string(buf)
}

func mergeUniqueStrings(a, b []string) []string {
	if len(a) == 0 && len(b) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(a)+len(b))
	out := make([]string, 0, len(a)+len(b))
	for _, s := range a {
		if s == "" {
			continue
		}
		if _, dup := seen[s]; !dup {
			seen[s] = struct{}{}
			out = append(out, s)
		}
	}
	for _, s := range b {
		if s == "" {
			continue
		}
		if _, dup := seen[s]; !dup {
			seen[s] = struct{}{}
			out = append(out, s)
		}
	}
	return out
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

// orderSelectedForRender orders base rules before their exceptions and exceptions before their qualifying conditions
// deterministically and independently of input slice order.
func orderSelectedForRender(rawCands []EvidenceCandidate, rawGroups []AtomicFactGroup) ([]AtomicFactGroup, []EvidenceCandidate) {
	n := len(rawCands)
	if n <= 1 {
		return rawGroups, rawCands
	}

	// Pre-sort canonically by (FactID, RevDigest) so ties and cyclic components are 100% input-order independent.
	type pair struct {
		cand  EvidenceCandidate
		group AtomicFactGroup
	}
	pairs := make([]pair, n)
	for i := 0; i < n; i++ {
		pairs[i] = pair{cand: rawCands[i], group: rawGroups[i]}
	}
	sort.SliceStable(pairs, func(i, j int) bool {
		if pairs[i].group.FactID != pairs[j].group.FactID {
			return pairs[i].group.FactID < pairs[j].group.FactID
		}
		return pairs[i].group.RevDigest < pairs[j].group.RevDigest
	})

	cands := make([]EvidenceCandidate, n)
	groups := make([]AtomicFactGroup, n)
	idToIndices := make(map[string][]int, n*2)
	addIdx := func(k string, idx int) {
		if k == "" {
			return
		}
		for _, ex := range idToIndices[k] {
			if ex == idx {
				return
			}
		}
		idToIndices[k] = append(idToIndices[k], idx)
	}
	for i := 0; i < n; i++ {
		cands[i] = pairs[i].cand
		groups[i] = pairs[i].group
		addIdx(groups[i].FactID, i)
		addIdx(groups[i].RevDigest, i)
	}

	adj := make([][]int, n)
	inDeg := make([]int, n)
	canReach := func(src, target int) bool {
		if src == target {
			return true
		}
		vis := make([]bool, n)
		q := []int{src}
		vis[src] = true
		for len(q) > 0 {
			u := q[0]
			q = q[1:]
			for _, v := range adj[u] {
				if v == target {
					return true
				}
				if !vis[v] {
					vis[v] = true
					q = append(q, v)
				}
			}
		}
		return false
	}
	addPrecIfDAG := func(before, after int) {
		if before == after || canReach(after, before) {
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

	// Stage 1: Mandatory structural hierarchy edges (base -> exception -> condition) take strict precedence.
	for i, c := range cands {
		if c.ExceptionTo != "" {
			for _, bIdx := range idToIndices[c.ExceptionTo] {
				addPrecIfDAG(bIdx, i)
			}
		}
		if c.ConditionOf != "" {
			for _, pIdx := range idToIndices[c.ConditionOf] {
				addPrecIfDAG(pIdx, i)
			}
		}
	}
	// Stage 2: General DependsOn edges added only when they do not invert Stage 1 hierarchy.
	for i, c := range cands {
		for _, dep := range c.DependsOn {
			for _, dIdx := range idToIndices[dep] {
				addPrecIfDAG(dIdx, i)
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
