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
// Individual E_i / correct_i ratios are never averaged. When any energy sample is negative, NaN, or Inf,
// ComputeJCA returns NaN; when zero answers are correct (or inputs are empty/mismatched), it returns +Inf.
func ComputeJCA(energies []float64, corrects []bool) float64 {
	if len(energies) == 0 || len(energies) != len(corrects) {
		return math.Inf(1)
	}
	var sumE, comp float64
	correctCount := 0
	for i, e := range energies {
		if math.IsNaN(e) || math.IsInf(e, 0) || e < 0 {
			return math.NaN()
		}
		y := e - comp
		t := sumE + y
		comp = (t - sumE) - y
		sumE = t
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
	Sessions           int     `json:"sessions"`
	Resamples          int     `json:"resamples"`
	Seed               uint64  `json:"seed"`
	OneSidedConfidence float64 `json:"one_sided_confidence"`
	BaselineJCA        float64 `json:"baseline_jca"`
	CandidateJCA       float64 `json:"candidate_jca"`
	PointJCARatio      float64 `json:"point_jca_ratio"`
	JCARatioUpperBound float64 `json:"jca_ratio_upper_bound"`
	AccuracyDeltaPoint float64 `json:"accuracy_delta_point"`
	AccuracyDeltaLower float64 `json:"accuracy_delta_lower_bound"`
	AdoptEnergyPlan    bool    `json:"adopt_energy_plan"`
}

// SessionPairedBootstrap computes deterministic session-stratified paired bootstrap one-sided confidence bounds:
//   - JCARatioUpperBound: (1 - alpha) upper quantile of JCA_cand / JCA_base (< 1.0 confirms energy improvement)
//   - AccuracyDeltaLower: alpha lower quantile of Acc_cand - Acc_base (> -maxAccDrop, or >= 0 when maxAccDrop == 0)
//
// Requires len(sessions) >= 2 and non-empty equal-length finite non-negative query slices per session;
// otherwise fails closed with AdoptEnergyPlan = false.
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
	if math.IsNaN(alpha) || math.IsInf(alpha, 0) || alpha <= 0 || alpha >= 0.5 {
		alpha = 0.05
	}

	failClosed := func(n int) PairedBootstrapResult {
		return PairedBootstrapResult{
			Sessions:           n,
			Resamples:          resamples,
			Seed:               seed,
			OneSidedConfidence: 1.0 - alpha,
			BaselineJCA:        math.Inf(1),
			CandidateJCA:       math.Inf(1),
			PointJCARatio:      math.Inf(1),
			JCARatioUpperBound: math.Inf(1),
			AccuracyDeltaLower: math.Inf(-1),
			AdoptEnergyPlan:    false,
		}
	}

	n := len(sessions)
	if n < 2 || math.IsNaN(maxAllowedAccuracyDrop) || math.IsInf(maxAllowedAccuracyDrop, 0) || maxAllowedAccuracyDrop < 0 {
		return failClosed(n)
	}

	type sessAgg struct {
		baseE, candE float64
		baseC, candC int
		queryCount   int
	}
	aggs := make([]sessAgg, n)
	var totBaseE, totBaseComp, totCandE, totCandComp float64
	var totBaseC, totCandC, totN int

	for i, s := range sessions {
		m := len(s.BaseEnergies)
		if m == 0 || len(s.BaseCorrects) != m || len(s.CandEnergies) != m || len(s.CandCorrects) != m {
			return failClosed(n)
		}
		var be, beComp, ce, ceComp float64
		var bc, cc int
		for j := 0; j < m; j++ {
			eb := s.BaseEnergies[j]
			ec := s.CandEnergies[j]
			if math.IsNaN(eb) || math.IsInf(eb, 0) || eb < 0 ||
				math.IsNaN(ec) || math.IsInf(ec, 0) || ec < 0 {
				return failClosed(n)
			}
			yb := eb - beComp
			tb := be + yb
			beComp = (tb - be) - yb
			be = tb

			yc := ec - ceComp
			tc := ce + yc
			ceComp = (tc - ce) - yc
			ce = tc

			if s.BaseCorrects[j] {
				bc++
			}
			if s.CandCorrects[j] {
				cc++
			}
		}
		aggs[i] = sessAgg{
			baseE: be, candE: ce,
			baseC: bc, candC: cc,
			queryCount: m,
		}
		yb := be - totBaseComp
		tb := totBaseE + yb
		totBaseComp = (tb - totBaseE) - yb
		totBaseE = tb

		yc := ce - totCandComp
		tc := totCandE + yc
		totCandComp = (tc - totCandE) - yc
		totCandE = tc

		totBaseC += bc
		totCandC += cc
		totN += m
	}

	if totBaseC == 0 || totCandC == 0 || totBaseE <= 0 || totN == 0 {
		return failClosed(n)
	}

	baseJCA := totBaseE / float64(totBaseC)
	candJCA := totCandE / float64(totCandC)
	pointRatio := candJCA / baseJCA
	accDeltaPoint := (float64(totCandC) - float64(totBaseC)) / float64(totN)

	ratios := make([]float64, resamples)
	accDeltas := make([]float64, resamples)
	rng := seed
	if rng == 0 {
		rng = 0x9e3779b97f4a7c15
	}

	for r := 0; r < resamples; r++ {
		var rBaseE, rBaseComp, rCandE, rCandComp float64
		var rBaseC, rCandC, rN int
		for k := 0; k < n; k++ {
			rng = bootstrapSplitMix64(rng)
			hi, _ := bits.Mul64(rng, uint64(n))
			pick := aggs[int(hi)]

			yb := pick.baseE - rBaseComp
			tb := rBaseE + yb
			rBaseComp = (tb - rBaseE) - yb
			rBaseE = tb

			yc := pick.candE - rCandComp
			tc := rCandE + yc
			rCandComp = (tc - rCandE) - yc
			rCandE = tc

			rBaseC += pick.baseC
			rCandC += pick.candC
			rN += pick.queryCount
		}

		if rCandC == 0 || rBaseC == 0 || rBaseE <= 0 || rN == 0 {
			ratios[r] = math.Inf(1)
		} else {
			rCandJ := rCandE / float64(rCandC)
			rBaseJ := rBaseE / float64(rBaseC)
			ratios[r] = rCandJ / rBaseJ
		}

		if rN > 0 {
			accDeltas[r] = (float64(rCandC) - float64(rBaseC)) / float64(rN)
		} else {
			accDeltas[r] = math.Inf(-1)
		}
	}

	// Scan for NaN BEFORE sort.Float64s (which sorts NaN to index 0, bypassing tail checks!).
	for i := 0; i < resamples; i++ {
		if math.IsNaN(ratios[i]) || math.IsNaN(accDeltas[i]) {
			return failClosed(n)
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
	accOK := false
	if maxAllowedAccuracyDrop == 0 {
		accOK = accLower >= 0
	} else {
		accOK = accLower > -maxAllowedAccuracyDrop
	}
	adopt := !math.IsInf(ratioUpper, 0) && !math.IsNaN(ratioUpper) && ratioUpper < 1.0 && accOK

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
