package index

import (
	"math"
	"math/bits"
	"sort"
	"strings"

	"github.com/RNA4219/uketori/factlog"
)

const (
	// DefaultRaBitQDim is the default 1-bit quantized projection dimensionality (256 bits = 32 bytes/doc).
	DefaultRaBitQDim = 256
	// DefaultEmbeddingModelVersion is the default external registered embedding version.
	DefaultEmbeddingModelVersion = "uketori-rabitq-proj-v1"
	// BuiltinProjectionModelVersion is the internal stdlib character/token n-gram projection version.
	BuiltinProjectionModelVersion = "uketori-rabitq-ngram-v1"
	rabitqRotateSeed              = 0x5261426974513236
)

// LexicalConfidence quantifies whether pure lexical BM25F already identified an unambiguous top answer,
// allowing the engine to bypass semantic candidate injection and late rescoring on high-confidence
// exact/identifier queries and avoid the hybrid RRF "Fusion Tax".
type LexicalConfidence struct {
	Score              float64 `json:"score"`
	Top1Score          float64 `json:"top1_score"`
	Top2Score          float64 `json:"top2_score"`
	NormalizedMargin   float64 `json:"normalized_margin"`
	Top1TermCoverage   float64 `json:"top1_term_coverage"`
	HighConfidence     bool    `json:"high_confidence"`
	Threshold          float64 `json:"threshold"`
	RecallTriggered    bool    `json:"recall_triggered"`
	RescorerTriggered  bool    `json:"rescorer_triggered"`
}

// SemanticCandidate represents an additional recall candidate injected by a SemanticCandidateProvider
// when lexical confidence is low (including zero-lexical-overlap queries).
type SemanticCandidate struct {
	RevDigest    string  `json:"rev_digest"`
	ModelVersion string  `json:"model_version"`
	RecallScore  float64 `json:"recall_score"`
}

// SemanticCandidateProvider injects additional visible recall candidates before late rescoring.
// Separating SemanticCandidateProvider (recall) from LateRescorer (reranking) enables zero-lexical-overlap
// recovery (e.g., "配送が遅れた場合の補償" matching "運送遅延に伴う損害賠償規定").
type SemanticCandidateProvider interface {
	RecallCandidates(query string, queryVector []float64, visible []*factlog.FactRevision, expectedModelVersion string, limit int) ([]SemanticCandidate, error)
}

// LateRescoreCandidate pairs a visible revision with its lexical BM25F score (0 if recalled purely semantically).
type LateRescoreCandidate struct {
	Revision     *factlog.FactRevision
	LexicalScore float64
	SemanticSeed float64
}

// LateRescorer reranks merged lexical + semantic candidates while verifying that every stored embedding
// or 1-bit signature matches both the candidate's immutable RevisionDigest and expected ModelVersion.
type LateRescorer interface {
	Rescore(query string, queryVector []float64, expectedModelVersion string, blendWeight float64, candidates []LateRescoreCandidate) (hits []SearchHit, rejectedStale int, err error)
}

// VersionedVector binds an embedding vector and its 1-bit RaBitQ signature to a specific immutable
// RevisionDigest and ModelVersion so stale vectors from older revisions or older embedding models are rejected.
type VersionedVector struct {
	RevDigest    string          `json:"rev_digest"`
	ModelVersion string          `json:"model_version"`
	Vector       []float64       `json:"vector,omitempty"`
	Signature    RaBitQSignature `json:"signature"`
}

// RescoreConfig configures confidence-gated semantic candidate recall and 1-bit asymmetric RaBitQ late rescoring.
type RescoreConfig struct {
	Enabled              bool                      `json:"enabled"`
	EnableSemanticRecall bool                      `json:"enable_semantic_recall"`
	SemanticRecallLimit  int                       `json:"semantic_recall_limit,omitempty"`
	ExpectedModelVersion string                    `json:"expected_model_version,omitempty"`
	ConfidenceThreshold  float64                   `json:"confidence_threshold"`
	BlendWeight          float64                   `json:"blend_weight"`
	QueryVector          []float64                 `json:"query_vector,omitempty"`
	CandidateProvider    SemanticCandidateProvider `json:"-"`
	CustomRescorer       LateRescorer              `json:"-"`
}

// RaBitQSignature stores a compact 1-bit quantized orthogonal rotation of a normalized vector
// together with the asymmetric RaBitQ L1 corrective denominator (<b_signed, P*x>).
type RaBitQSignature struct {
	Dim        int      `json:"dim"`
	Bits       []uint64 `json:"bits"`
	VectorNorm float64  `json:"vector_norm"`
	Projection float64  `json:"projection"` // <b_signed, y> = (1/sqrt(D)) * sum_i |y_i|
}

// RotatedQuery holds the unquantized orthogonally rotated unit query vector for asymmetric RaBitQ estimation,
// plus its 1-bit sign code for fast symmetric Hamming POPCNT pre-filtering.
type RotatedQuery struct {
	Dim     int
	Rotated []float64
	SumQ    float64
	Norm    float64
	Bits    []uint64
}

// QuantizeRaBitQ L2-normalizes vec, applies a deterministic seeded Walsh-Hadamard orthogonal rotation P (P^T P = I),
// and quantizes to 1-bit signs with RaBitQ scale correction.
func QuantizeRaBitQ(vec []float64, dim int) RaBitQSignature {
	dim = normalizePowerOfTwoDim(dim)
	unit, norm := prepareUnitVector(vec, dim)
	if norm == 0 {
		return RaBitQSignature{
			Dim:  dim,
			Bits: make([]uint64, (dim+63)/64),
		}
	}

	y := orthogonalWalshHadamardRotate(unit, rabitqRotateSeed)
	words := make([]uint64, (dim+63)/64)
	var sumAbs float64
	for i, v := range y {
		if v >= 0 {
			words[i>>6] |= uint64(1) << (uint(i) & 63)
			sumAbs += v
		} else {
			sumAbs -= v
		}
	}
	invSqrtD := 1.0 / math.Sqrt(float64(dim))
	return RaBitQSignature{
		Dim:        dim,
		Bits:       words,
		VectorNorm: norm,
		Projection: sumAbs * invSqrtD,
	}
}

// PrepareRotatedQuery rotates an unquantized query vector into the same orthogonal RaBitQ basis.
func PrepareRotatedQuery(vec []float64, dim int) RotatedQuery {
	dim = normalizePowerOfTwoDim(dim)
	unit, norm := prepareUnitVector(vec, dim)
	if norm == 0 {
		return RotatedQuery{
			Dim:     dim,
			Rotated: make([]float64, dim),
			Bits:    make([]uint64, (dim+63)/64),
		}
	}
	rot := orthogonalWalshHadamardRotate(unit, rabitqRotateSeed)
	words := make([]uint64, (dim+63)/64)
	var sumQ float64
	for i, v := range rot {
		sumQ += v
		if v >= 0 {
			words[i>>6] |= uint64(1) << (uint(i) & 63)
		}
	}
	return RotatedQuery{
		Dim:     dim,
		Rotated: rot,
		SumQ:    sumQ,
		Norm:    norm,
		Bits:    words,
	}
}

// AsymmetricCosine computes the unbiased RaBitQ 1-bit asymmetric cosine similarity estimator
// <b_signed, P*q> / <b_signed, P*x> between a 1-bit document signature and an unquantized rotated query.
func (sig RaBitQSignature) AsymmetricCosine(rq RotatedQuery) float64 {
	if sig.Dim == 0 || sig.Dim != rq.Dim || sig.Projection <= 1e-12 || rq.Norm <= 1e-12 {
		return 0
	}
	var posSum float64
	for wIdx, w := range sig.Bits {
		base := wIdx << 6
		for w != 0 {
			tz := bits.TrailingZeros64(w)
			idx := base + tz
			if idx < rq.Dim {
				posSum += rq.Rotated[idx]
			}
			w &= w - 1
		}
	}
	dotSignedQ := (2.0*posSum - rq.SumQ) / math.Sqrt(float64(sig.Dim))
	est := dotSignedQ / sig.Projection
	if est > 1.0 {
		est = 1.0
	} else if est < -1.0 {
		est = -1.0
	}
	return est
}

// HammingCosine computes the fast 1-bit symmetric Hamming cosine proxy cos(pi * hamming / D) via POPCNT.
func (sig RaBitQSignature) HammingCosine(rq RotatedQuery) float64 {
	if sig.Dim == 0 || sig.Dim != rq.Dim || len(sig.Bits) != len(rq.Bits) || sig.Projection <= 1e-12 || rq.Norm <= 1e-12 {
		return 0
	}
	dist := 0
	for i := range sig.Bits {
		dist += bits.OnesCount64(sig.Bits[i] ^ rq.Bits[i])
	}
	return math.Cos(math.Pi * float64(dist) / float64(sig.Dim))
}

// ProjectTextFeatureVector deterministically maps UTF-8 text (character 2/3-grams + lexical tokens)
// into a dense D-dimensional real feature vector when no external embedding vector is registered.
func ProjectTextFeatureVector(text string, tok *LexicalTokenizer, dim int) []float64 {
	dim = normalizePowerOfTwoDim(dim)
	vec := make([]float64, dim)
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return vec
	}

	if tok != nil {
		for _, t := range tok.Tokenize(trimmed) {
			accumulateSignedHash(vec, "tok:"+t, 1.5)
		}
	}

	lower := strings.ToLower(trimmed)
	padded := "^" + lower + "$"
	runes := []rune(padded)
	for i := 0; i < len(runes); i++ {
		if i+2 <= len(runes) {
			accumulateSignedHash(vec, "c2:"+string(runes[i:i+2]), 0.8)
		}
		if i+3 <= len(runes) {
			accumulateSignedHash(vec, "c3:"+string(runes[i:i+3]), 1.0)
		}
	}
	return vec
}

func accumulateSignedHash(vec []float64, feat string, weight float64) {
	dimMask := uint64(len(vec) - 1)
	h1 := hashKey64(feat, 0x13579bdf2468ace0)
	h2 := splitMix64(h1)
	idx1 := int(h1 & dimMask)
	idx2 := int(h2 & dimMask)
	if (h1>>63)&1 == 0 {
		vec[idx1] += weight
	} else {
		vec[idx1] -= weight
	}
	if (h2>>63)&1 == 0 {
		vec[idx2] += 0.5 * weight
	} else {
		vec[idx2] -= 0.5 * weight
	}
}

func normalizePowerOfTwoDim(dim int) int {
	if dim <= 0 {
		return DefaultRaBitQDim
	}
	p := 16
	for p < dim && p < 4096 {
		p <<= 1
	}
	return p
}

func prepareUnitVector(vec []float64, dim int) ([]float64, float64) {
	out := make([]float64, dim)
	if len(vec) == 0 {
		return out, 0
	}
	var origSq float64
	for _, v := range vec {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return make([]float64, dim), 0
		}
		origSq += v * v
	}
	if origSq <= 1e-24 {
		return out, 0
	}
	origNorm := math.Sqrt(origSq)

	if len(vec) == dim {
		inv := 1.0 / origNorm
		for i, v := range vec {
			out[i] = v * inv
		}
		return out, origNorm
	}

	// Signed CountSketch projection when input dimensionality != dim prevents uniform cancellation.
	dimMask := uint64(dim - 1)
	for i, v := range vec {
		h := splitMix64(uint64(i) ^ 0x9e3779b97f4a7c15)
		slot := int(h & dimMask)
		if (h>>63)&1 == 0 {
			out[slot] += v
		} else {
			out[slot] -= v
		}
	}
	var sumSq float64
	for _, v := range out {
		sumSq += v * v
	}
	if sumSq <= 1e-24 {
		return make([]float64, dim), 0
	}
	projNorm := math.Sqrt(sumSq)
	inv := 1.0 / projNorm
	for i := range out {
		out[i] *= inv
	}
	return out, origNorm
}

func orthogonalWalshHadamardRotate(unit []float64, seed uint64) []float64 {
	d := len(unit)
	y := make([]float64, d)
	copy(y, unit)
	scale := 1.0 / math.Sqrt(float64(d))
	s := seed

	// 3-round seeded Rademacher + Walsh-Hadamard transform (orthogonal Fast JL: P^T P = I)
	// disperses sparse axis-aligned vectors uniformly across all D coordinates.
	for round := 0; round < 3; round++ {
		for i := 0; i < d; i++ {
			s = splitMix64(s)
			if s&1 != 0 {
				y[i] = -y[i]
			}
		}
		for step := 1; step < d; step <<= 1 {
			for i := 0; i < d; i += step << 1 {
				for j := 0; j < step; j++ {
					u := y[i+j]
					v := y[i+j+step]
					y[i+j] = u + v
					y[i+j+step] = u - v
				}
			}
		}
		for i := range y {
			y[i] *= scale
		}
	}
	return y
}

func computeLexicalConfidence(
	hits []SearchHit,
	qTerms []string,
	docLookup func(revDigest string) (*indexedDoc, bool),
	threshold float64,
) LexicalConfidence {
	if threshold <= 0 {
		threshold = 0.55
	}
	if len(qTerms) == 0 || len(hits) == 0 {
		return LexicalConfidence{
			Score:          0,
			HighConfidence: false,
			Threshold:      threshold,
		}
	}

	top1 := hits[0].Score
	top2 := 0.0
	margin := 1.0
	if len(hits) >= 2 {
		top2 = hits[1].Score
		if top1 > 0 {
			margin = (top1 - top2) / top1
			if margin < 0 {
				margin = 0
			}
		} else {
			margin = 0
		}
	}

	matched := 0
	if d, ok := docLookup(hits[0].RevDigest); ok && d != nil {
		for _, qt := range qTerms {
			if docHasTerm(d, qt) {
				matched++
			}
		}
	}
	coverage := float64(matched) / float64(len(qTerms))
	conf := 0.55*coverage + 0.45*margin
	if conf > 1.0 {
		conf = 1.0
	}

	highConf := false
	if threshold <= 1.0 {
		highConf = conf >= threshold
	}
	return LexicalConfidence{
		Score:            conf,
		Top1Score:        top1,
		Top2Score:        top2,
		NormalizedMargin: margin,
		Top1TermCoverage: coverage,
		HighConfidence:   highConf,
		Threshold:        threshold,
	}
}

// builtinRaBitQAdapter implements both SemanticCandidateProvider (recall) and LateRescorer (reranking)
// over registered VersionedVectors and built-in 1-bit RaBitQ document signatures.
type builtinRaBitQAdapter struct {
	dim             int
	tokenizer       *LexicalTokenizer
	lookupDoc       func(revDigest string, hasExplicitQueryVec bool) (*indexedDoc, VersionedVector, bool)
	recallStaleRevs map[string]struct{}
}

func (a *builtinRaBitQAdapter) RecallCandidates(
	query string,
	queryVector []float64,
	visible []*factlog.FactRevision,
	expectedModelVersion string,
	limit int,
) ([]SemanticCandidate, error) {
	hasExplicitQ := len(queryVector) > 0
	qVec := queryVector
	if !hasExplicitQ {
		qVec = ProjectTextFeatureVector(query, a.tokenizer, a.dim)
	}
	rq := PrepareRotatedQuery(qVec, a.dim)
	if rq.Norm == 0 {
		return nil, nil
	}

	type scoredCand struct {
		factID string
		cand   SemanticCandidate
	}
	var scored []scoredCand
	for _, rev := range visible {
		_, vv, ok := a.lookupDoc(rev.ScopedBundleDigest, hasExplicitQ)
		if !ok {
			continue
		}
		if vv.RevDigest != rev.ScopedBundleDigest || (expectedModelVersion != "" && vv.ModelVersion != expectedModelVersion) {
			if a.recallStaleRevs == nil {
				a.recallStaleRevs = make(map[string]struct{})
			}
			a.recallStaleRevs[rev.ScopedBundleDigest] = struct{}{}
			continue
		}
		cos := vv.Signature.AsymmetricCosine(rq)
		if cos > 0.10 {
			scored = append(scored, scoredCand{
				factID: rev.FactID,
				cand: SemanticCandidate{
					RevDigest:    rev.ScopedBundleDigest,
					ModelVersion: vv.ModelVersion,
					RecallScore:  cos,
				},
			})
		}
	}

	sort.Slice(scored, func(i, j int) bool {
		if scored[i].cand.RecallScore != scored[j].cand.RecallScore {
			return scored[i].cand.RecallScore > scored[j].cand.RecallScore
		}
		if scored[i].factID != scored[j].factID {
			return scored[i].factID < scored[j].factID
		}
		return scored[i].cand.RevDigest < scored[j].cand.RevDigest
	})
	if limit > 0 && len(scored) > limit {
		scored = scored[:limit]
	}
	out := make([]SemanticCandidate, len(scored))
	for i := range scored {
		out[i] = scored[i].cand
	}
	return out, nil
}

func (a *builtinRaBitQAdapter) Rescore(
	query string,
	queryVector []float64,
	expectedModelVersion string,
	blendWeight float64,
	candidates []LateRescoreCandidate,
) ([]SearchHit, int, error) {
	if blendWeight <= 0 || blendWeight > 1.0 {
		blendWeight = 0.35
	}
	hasExplicitQ := len(queryVector) > 0
	qVec := queryVector
	if !hasExplicitQ {
		qVec = ProjectTextFeatureVector(query, a.tokenizer, a.dim)
	}
	rq := PrepareRotatedQuery(qVec, a.dim)

	maxLex := 0.0
	for _, c := range candidates {
		if c.LexicalScore > maxLex {
			maxLex = c.LexicalScore
		}
	}

	countedStale := make(map[string]struct{})
	for revDig := range a.recallStaleRevs {
		countedStale[revDig] = struct{}{}
	}
	var out []SearchHit

	for _, c := range candidates {
		if c.Revision == nil {
			continue
		}
		revDig := c.Revision.ScopedBundleDigest
		_, vv, hasVec := a.lookupDoc(revDig, hasExplicitQ)

		asymCos := 0.0
		validVec := false
		if hasVec {
			// Strict verification of both RevisionDigest and ModelVersion before trusting stored signature.
			if vv.RevDigest != revDig || (expectedModelVersion != "" && vv.ModelVersion != expectedModelVersion) {
				countedStale[revDig] = struct{}{}
			} else {
				asymCos = vv.Signature.AsymmetricCosine(rq)
				validVec = true
			}
		} else if c.SemanticSeed > 0 {
			asymCos = c.SemanticSeed
			validVec = true
		}

		if c.LexicalScore <= 0 && (!validVec || asymCos <= 0.10) {
			continue
		}

		normLex := 0.0
		if maxLex > 0 {
			normLex = c.LexicalScore / maxLex
		}
		cosPos := asymCos
		if cosPos < 0 || !validVec {
			cosPos = 0
		}

		var combined float64
		if maxLex > 0 {
			// When !validVec, cosPos == 0 so stale/unverified docs receive (1 - blendWeight)*LexicalScore,
			// preventing stale-vector docs from inheriting an implicit cos=1.0 lexical advantage.
			combined = ((1.0-blendWeight)*normLex + blendWeight*cosPos) * maxLex
		} else {
			combined = cosPos
		}

		fixed := saturatingFixedScore(combined)
		if fixed <= 0 {
			continue
		}
		out = append(out, SearchHit{
			FactID:       c.Revision.FactID,
			RevDigest:    revDig,
			Score:        float64(fixed) / scoreFixedScale,
			ScoreFixed:   fixed,
			RaBitQCosine: asymCos,
			Rescored:     validVec,
			Revision:     c.Revision,
		})
	}

	sort.Slice(out, func(i, j int) bool {
		return isHitBetter(out[i], out[j])
	})
	for i := range out {
		out[i].Rank = i + 1
	}
	return out, len(countedStale), nil
}
