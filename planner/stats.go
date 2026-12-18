package planner

import (
	"math"
	"math/bits"
	"sort"
)

// ComputeJCA computes aggregate Joules per Correct Answer:
//
//	JCA = (sum_i energies[i]) / (sum_i 1[corrects[i]])
//
// Individual E_i / correct_i ratios are never averaged. When zero answers are correct
// (or inputs are empty/mismatched), ComputeJCA returns +Inf.
func ComputeJCA(energies []float64, corrects []bool) float64 {
	if len(energies) == 0 || len(energies) != len(corrects) {
		return math.Inf(1)
	}
	var sumE float64
	correctCount := 0
	for i, e := range energies {
		sumE += e
		if corrects[i] {
			correctCount++
		}
	}
	if correctCount == 0 {
		return math.Inf(1)
	}
	return sumE / float64(correctCount)
}

// SessionTrial groups energy and correctness observations at the independent session / host-block level
// so paired bootstrap resampling never inflates sample size n by repeated turns or token counts.
type SessionTrial struct {
	SessionID    string    `json:"session_id"`
	BaseEnergies []float64 `json:"base_energies"`
	BaseCorrects []bool    `json:"base_corrects"`
	CandEnergies []float64 `json:"cand_energies"`
	CandCorrects []bool    `json:"cand_corrects"`
}

// PairedBootstrapResult summarizes deterministic session-level paired bootstrap confidence bounds.
type PairedBootstrapResult struct {
	Sessions             int     `json:"sessions"`
	Resamples            int     `json:"resamples"`
	Seed                 uint64  `json:"seed"`
	OneSidedConfidence   float64 `json:"one_sided_confidence"`
	BaselineJCA          float64 `json:"baseline_jca"`
	CandidateJCA         float64 `json:"candidate_jca"`
	PointJCARatio        float64 `json:"point_jca_ratio"`
	JCARatioUpperBound   float64 `json:"jca_ratio_upper_bound"`
	AccuracyDeltaPoint   float64 `json:"accuracy_delta_point"`
	AccuracyDeltaLower   float64 `json:"accuracy_delta_lower_bound"`
	AdoptEnergyPlan      bool    `json:"adopt_energy_plan"`
}

// SessionPairedBootstrap computes deterministic session-stratified paired bootstrap one-sided confidence bounds:
//   - JCARatioUpperBound: (1 - alpha) upper quantile of JCA_cand / JCA_base (< 1.0 confirms energy improvement)
//   - AccuracyDeltaLower: alpha lower quantile of Acc_cand - Acc_base (> -maxAccDrop confirms quality non-inferiority)
func SessionPairedBootstrap(
	sessions []SessionTrial,
	resamples int,
	seed uint64,
	alpha float64,
	maxAllowedAccuracyDrop float64,
) PairedBootstrapResult {
	if resamples <= 0 {
		resamples = 2000
	}
	if alpha <= 0 || alpha >= 0.5 {
		alpha = 0.05
	}
	if maxAllowedAccuracyDrop <= 0 {
		maxAllowedAccuracyDrop = 0.01
	}

	n := len(sessions)
	if n == 0 {
		return PairedBootstrapResult{
			Resamples:          resamples,
			Seed:               seed,
			OneSidedConfidence: 1.0 - alpha,
			BaselineJCA:        math.Inf(1),
			CandidateJCA:       math.Inf(1),
			PointJCARatio:      math.Inf(1),
			JCARatioUpperBound: math.Inf(1),
		}
	}

	// Pre-aggregate each session's total energy, correct count, and query count.
	type sessAgg struct {
		baseE, candE float64
		baseC, candC int
		baseN, candN int
	}
	aggs := make([]sessAgg, n)
	var totBaseE, totCandE float64
	var totBaseC, totCandC, totBaseN, totCandN int

	for i, s := range sessions {
		var be, ce float64
		var bc, cc int
		for _, e := range s.BaseEnergies {
			be += e
		}
		for _, ok := range s.BaseCorrects {
			if ok {
				bc++
			}
		}
		for _, e := range s.CandEnergies {
			ce += e
		}
		for _, ok := range s.CandCorrects {
			if ok {
				cc++
			}
		}
		aggs[i] = sessAgg{
			baseE: be, candE: ce,
			baseC: bc, candC: cc,
			baseN: len(s.BaseCorrects), candN: len(s.CandCorrects),
		}
		totBaseE += be
		totCandE += ce
		totBaseC += bc
		totCandC += cc
		totBaseN += len(s.BaseCorrects)
		totCandN += len(s.CandCorrects)
	}

	baseJCA := math.Inf(1)
	if totBaseC > 0 {
		baseJCA = totBaseE / float64(totBaseC)
	}
	candJCA := math.Inf(1)
	if totCandC > 0 {
		candJCA = totCandE / float64(totCandC)
	}
	pointRatio := math.Inf(1)
	if !math.IsInf(baseJCA, 0) && baseJCA > 0 && !math.IsInf(candJCA, 0) {
		pointRatio = candJCA / baseJCA
	}
	accDeltaPoint := 0.0
	if totBaseN > 0 && totCandN > 0 {
		accDeltaPoint = (float64(totCandC) / float64(totCandN)) - (float64(totBaseC) / float64(totBaseN))
	}

	ratios := make([]float64, resamples)
	accDeltas := make([]float64, resamples)
	rng := seed
	if rng == 0 {
		rng = 0x9e3779b97f4a7c15
	}

	for r := 0; r < resamples; r++ {
		var rBaseE, rCandE float64
		var rBaseC, rCandC, rBaseN, rCandN int
		for k := 0; k < n; k++ {
			rng = bootstrapSplitMix64(rng)
			hi, _ := bits.Mul64(rng, uint64(n))
			pick := aggs[int(hi)]
			rBaseE += pick.baseE
			rCandE += pick.candE
			rBaseC += pick.baseC
			rCandC += pick.candC
			rBaseN += pick.baseN
			rCandN += pick.candN
		}

		if rCandC == 0 {
			ratios[r] = math.Inf(1)
		} else if rBaseC == 0 || rBaseE <= 0 {
			ratios[r] = math.Inf(1)
		} else {
			rCandJ := rCandE / float64(rCandC)
			rBaseJ := rBaseE / float64(rBaseC)
			ratios[r] = rCandJ / rBaseJ
		}

		if rBaseN > 0 && rCandN > 0 {
			accDeltas[r] = (float64(rCandC) / float64(rCandN)) - (float64(rBaseC) / float64(rBaseN))
		}
	}

	sort.Float64s(ratios)
	sort.Float64s(accDeltas)

	upperIdx := int(math.Ceil((1.0-alpha)*float64(resamples))) - 1
	if upperIdx < 0 {
		upperIdx = 0
	}
	if upperIdx >= resamples {
		upperIdx = resamples - 1
	}
	lowerIdx := int(math.Floor(alpha * float64(resamples)))
	if lowerIdx < 0 {
		lowerIdx = 0
	}
	if lowerIdx >= resamples {
		lowerIdx = resamples - 1
	}

	ratioUpper := ratios[upperIdx]
	accLower := accDeltas[lowerIdx]
	adopt := !math.IsInf(ratioUpper, 0) && !math.IsNaN(ratioUpper) &&
		ratioUpper < 1.0 && accLower > -maxAllowedAccuracyDrop

	return PairedBootstrapResult{
		Sessions:           n,
		Resamples:          resamples,
		Seed:               seed,
		OneSidedConfidence: 1.0 - alpha,
		BaselineJCA:        baseJCA,
		CandidateJCA:       candJCA,
		PointJCARatio:      pointRatio,
		JCARatioUpperBound: ratioUpper,
		AccuracyDeltaPoint: accDeltaPoint,
		AccuracyDeltaLower: accLower,
		AdoptEnergyPlan:    adopt,
	}
}

func bootstrapSplitMix64(z uint64) uint64 {
	z += 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}
