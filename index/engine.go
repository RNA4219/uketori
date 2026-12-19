package index

import (
	"encoding/binary"
	"errors"
	"hash/crc32"
	"math"
	"math/bits"
	"sort"
	"sync"

	"github.com/RNA4219/uketori/factlog"
)

var (
	// ErrInvalidTopK indicates a non-positive TopK parameter was requested.
	ErrInvalidTopK = errors.New("index: top_k must be >= 1")
	// ErrInvalidBM25FConfig indicates non-finite or negative BM25F scoring weights/saturation parameters.
	ErrInvalidBM25FConfig = errors.New("index: invalid BM25F configuration")
)

// Field indices for multi-field BM25F.
const (
	FieldAttribute = iota
	FieldValue
	FieldEntity
	FieldSource
	numBM25FFields
)

const scoreFixedScale = 1e9

// BM25FConfig configures field weights and saturation/length-normalization hyperparameters.
type BM25FConfig struct {
	K1      float64                 `json:"k1"`
	B       [numBM25FFields]float64 `json:"b"`
	Weights [numBM25FFields]float64 `json:"weights"`
}

// DefaultBM25FConfig returns deterministic default BM25F weights over (attribute, value, entity, source).
func DefaultBM25FConfig() BM25FConfig {
	return BM25FConfig{
		K1:      1.2,
		B:       [numBM25FFields]float64{0.75, 0.75, 0.75, 0.75},
		Weights: [numBM25FFields]float64{3.0, 2.0, 2.5, 1.0},
	}
}

type indexedDoc struct {
	rev          *factlog.FactRevision
	revDigest    string
	fieldLens    [numBM25FFields]int
	fieldTF      [numBM25FFields]map[string]int
	allTerms     []string
	rabitq       RaBitQSignature
	modelVersion string
}

// FrozenSegment is an immutable segment accelerating negative rejections via BinaryFuse8 (when break-even holds),
// posting storage via adaptive hybrid PostingContainers (inline / Elias-Fano / dense bitset),
// and top-k traversal via Block-Max WAND / MaxScore dynamic upper-bound pruning.
type FrozenSegment struct {
	ID                   int
	Scope                string
	TokenizerVersion     string
	Docs                 []indexedDoc
	DocByRev             map[string]uint64
	Filter               *BinaryFuse8
	FilterBypassedPolicy bool
	Postings             map[string]*PostingContainer
	Checksum             uint32
}

// VerifyCRC checks segment metadata and posting integrity, plus tokenizer version compatibility.
func (s *FrozenSegment) VerifyCRC() bool {
	if s == nil || s.TokenizerVersion != CurrentTokenizerVersion {
		return false
	}
	return s.computeCRC() == s.Checksum
}

func (s *FrozenSegment) computeCRC() uint32 {
	h := crc32.NewIEEE()
	_, _ = h.Write([]byte(s.TokenizerVersion))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(s.Scope))
	var tmp [8]byte
	binary.LittleEndian.PutUint64(tmp[:], uint64(len(s.Docs)))
	_, _ = h.Write(tmp[:])
	for _, d := range s.Docs {
		_, _ = h.Write([]byte(d.revDigest))
	}
	terms := make([]string, 0, len(s.Postings))
	for t := range s.Postings {
		terms = append(terms, t)
	}
	sort.Strings(terms)
	for _, t := range terms {
		p := s.Postings[t]
		_, _ = h.Write([]byte(t))
		_, _ = h.Write([]byte{byte(p.Codec())})
		binary.LittleEndian.PutUint64(tmp[:], uint64(p.Len()))
		_, _ = h.Write(tmp[:])
	}
	return h.Sum32()
}

// SegmentStats summarizes a newly frozen immutable segment and its hybrid posting distribution.
type SegmentStats struct {
	SegmentID        int  `json:"segment_id"`
	DocCount         int  `json:"doc_count"`
	TermCount        int  `json:"term_count"`
	InlineTerms      int  `json:"inline_terms"`
	EliasFanoTerms   int  `json:"elias_fano_terms"`
	DenseBitsetTerms int  `json:"dense_bitset_terms"`
	FilterBuilt      bool `json:"filter_built"`
	FilterBytes      int  `json:"filter_bytes"`
	PostingBytes     int  `json:"posting_bytes"`
	BlockImpactBytes int  `json:"block_impact_bytes"`
}

// IndexMemoryStats reports memory usage across frozen segments and mutable delta.
type IndexMemoryStats struct {
	FrozenSegments   int `json:"frozen_segments"`
	FrozenDocs       int `json:"frozen_docs"`
	DeltaDocs        int `json:"delta_docs"`
	InlineTerms      int `json:"inline_terms"`
	EliasFanoTerms   int `json:"elias_fano_terms"`
	DenseBitsetTerms int `json:"dense_bitset_terms"`
	FilterBytes      int `json:"filter_bytes"`
	EliasFanoBytes   int `json:"elias_fano_bytes"`
	PostingBytes     int `json:"posting_bytes"`
	BlockImpactBytes int `json:"block_impact_bytes"`
	RaBitQBytes      int `json:"rabitq_bytes"`
	TotalCodecBytes  int `json:"total_codec_bytes"`
}

// SearchRequest specifies a pre-filtered bi-temporal lexical BM25F query with optional confidence-gated
// semantic candidate recall and late rescoring.
type SearchRequest struct {
	Query                  string            `json:"query"`
	AsOf                   factlog.AsOfQuery `json:"as_of"`
	TopK                   int               `json:"top_k"`
	Config                 *BM25FConfig      `json:"config,omitempty"`
	DisablePruning         bool              `json:"disable_pruning,omitempty"`
	ScopedStatsUnavailable bool              `json:"scoped_stats_unavailable,omitempty"`
	Rescore                *RescoreConfig    `json:"rescore,omitempty"`
}

// SearchHit represents one ranked visible revision.
type SearchHit struct {
	Rank         int                   `json:"rank"`
	FactID       string                `json:"fact_id"`
	RevDigest    string                `json:"rev_digest"`
	Score        float64               `json:"score"`
	ScoreFixed   int64                 `json:"score_fixed"`
	RaBitQCosine float64               `json:"rabitq_cosine,omitempty"`
	Rescored     bool                  `json:"rescored,omitempty"`
	Revision     *factlog.FactRevision `json:"revision"`
}

// SearchDiagnostics exposes non-sensitive execution counters for audit, pruning telemetry, and testing.
type SearchDiagnostics struct {
	VisibleDocs             int    `json:"visible_docs"`
	QueryTerms              int    `json:"query_terms"`
	ScopedStatsDigest       string `json:"scoped_stats_digest,omitempty"`
	ScopedStatsCacheHit     bool   `json:"scoped_stats_cache_hit"`
	PruningEnabled          bool   `json:"pruning_enabled"`
	FilterNegatives         int    `json:"filter_negatives"`
	FilterPositives         int    `json:"filter_positives"`
	FilterBypassedBreakEven int    `json:"filter_bypassed_break_even"`
	FilterBypassFallbacks   int    `json:"filter_bypass_fallbacks"`
	SegmentFallbackScans    int    `json:"segment_fallback_scans"`
	DeltaDocsScanned        int    `json:"delta_docs_scanned"`
	EvaluatedDocs           int    `json:"evaluated_docs"`
	SkippedDocs             int    `json:"skipped_docs"`
	SkippedPostings         int    `json:"skipped_postings"`
	SkippedBlocks           int    `json:"skipped_blocks"`
	SemanticRecalledDocs    int    `json:"semantic_recalled_docs"`
	RejectedStaleVectors    int    `json:"rejected_stale_vectors"`
}

// SearchResponse contains deterministic ranked hits, lexical confidence, and snapshot provenance.
type SearchResponse struct {
	Snapshot    factlog.Snapshot  `json:"snapshot"`
	QueryTokens []string          `json:"query_tokens"`
	Hits        []SearchHit       `json:"hits"`
	Confidence  LexicalConfidence `json:"confidence"`
	Diagnostics SearchDiagnostics `json:"diagnostics"`
}

// Engine coordinates immutable frozen segments, a mutable delta buffer, SnapshotStatsCache,
// Block-Max WAND / MaxScore pruning, adaptive BinaryFuse8 break-even, strict pre-ranking AsOf filtering,
// and confidence-gated semantic candidate recall + late rescoring.
type Engine struct {
	mu               sync.RWMutex
	log              *factlog.Log
	tokenizer        *LexicalTokenizer
	filterPolicy     FilterBreakEvenPolicy
	statsCache       *SnapshotStatsCache
	rabitqDim        int
	versionedVectors map[string]VersionedVector
	indexedRevs      map[string]struct{}
	segments         []*FrozenSegment
	delta            []indexedDoc
}

// NewEngine constructs a lexical search engine bound to an authoritative factlog.Log.
func NewEngine(log *factlog.Log) *Engine {
	e := &Engine{
		log:              log,
		tokenizer:        NewLexicalTokenizer(),
		filterPolicy:     DefaultFilterBreakEvenPolicy(),
		statsCache:       newSnapshotStatsCache(),
		rabitqDim:        DefaultRaBitQDim,
		versionedVectors: make(map[string]VersionedVector),
		indexedRevs:      make(map[string]struct{}),
	}
	e.SyncDelta()
	return e
}

// SetFilterBreakEvenPolicy configures the adaptive Binary Fuse 8 break-even policy for future segments.
func (e *Engine) SetFilterBreakEvenPolicy(pol FilterBreakEvenPolicy) {
	e.mu.Lock()
	e.filterPolicy = pol
	e.mu.Unlock()
}

// RegisterVector attaches an embedding vector with the default model version to a committed revision digest.
func (e *Engine) RegisterVector(revDigest string, vec []float64) {
	e.RegisterVersionedVector(revDigest, DefaultEmbeddingModelVersion, vec)
}

// RegisterVersionedVector binds an embedding vector and its 1-bit RaBitQ signature to an explicit
// immutable RevisionDigest and ModelVersion.
func (e *Engine) RegisterVersionedVector(revDigest, modelVersion string, vec []float64) {
	e.RegisterStoredVectorRecord(revDigest, VersionedVector{
		RevDigest:    revDigest,
		ModelVersion: modelVersion,
		Vector:       append([]float64(nil), vec...),
		Signature:    QuantizeRaBitQ(vec, e.rabitqDim),
	})
}

// RegisterStoredVectorRecord registers an explicit VersionedVector record under slotRevDigest
// (allowing tests to simulate stale or mismatched RevDigest / ModelVersion entries).
func (e *Engine) RegisterStoredVectorRecord(slotRevDigest string, rec VersionedVector) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if rec.Signature.Dim == 0 && len(rec.Vector) > 0 {
		rec.Signature = QuantizeRaBitQ(rec.Vector, e.rabitqDim)
	}
	e.versionedVectors[slotRevDigest] = rec

	for i := range e.delta {
		if e.delta[i].revDigest == slotRevDigest && rec.RevDigest == slotRevDigest {
			e.delta[i].rabitq = rec.Signature
			e.delta[i].modelVersion = rec.ModelVersion
		}
	}
	for _, seg := range e.segments {
		if id, ok := seg.DocByRev[slotRevDigest]; ok && rec.RevDigest == slotRevDigest {
			seg.Docs[id].rabitq = rec.Signature
			seg.Docs[id].modelVersion = rec.ModelVersion
		}
	}
}

// SyncDelta ingests any newly committed revisions from the authoritative factlog into the mutable delta.
func (e *Engine) SyncDelta() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.syncDeltaLocked()
}

func (e *Engine) syncDeltaLocked() int {
	if e.log == nil {
		return 0
	}
	revs := e.log.AllCommittedRevisions()
	added := 0
	for _, rev := range revs {
		if rev == nil || rev.Op != factlog.OpAssert {
			continue
		}
		if _, exists := e.indexedRevs[rev.ScopedBundleDigest]; exists {
			continue
		}
		var customVec []float64
		modelVer := BuiltinProjectionModelVersion
		if vv, ok := e.versionedVectors[rev.ScopedBundleDigest]; ok && vv.RevDigest == rev.ScopedBundleDigest {
			customVec = vv.Vector
			if vv.ModelVersion != "" {
				modelVer = vv.ModelVersion
			} else {
				modelVer = DefaultEmbeddingModelVersion
			}
		}
		doc := buildIndexedDoc(e.tokenizer, rev, customVec, modelVer, e.rabitqDim, true)
		e.delta = append(e.delta, doc)
		e.indexedRevs[rev.ScopedBundleDigest] = struct{}{}
		added++
	}
	return added
}

// FreezeSegment compacts the current mutable delta into scope-partitioned immutable FrozenSegments,
// ensuring zero cross-scope BinaryFuse8 vocabulary leakage while applying the adaptive break-even policy,
// hybrid PostingContainers, and 128-doc raw block bounds.
func (e *Engine) FreezeSegment() (SegmentStats, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.syncDeltaLocked()

	if len(e.delta) == 0 {
		return SegmentStats{SegmentID: len(e.segments)}, nil
	}

	byScope := make(map[string][]indexedDoc)
	var scopes []string
	for _, d := range e.delta {
		if d.rev != nil && e.log != nil && e.log.IsFactPurged(d.rev.Scope, d.rev.FactID) {
			continue
		}
		sc := ""
		if d.rev != nil {
			sc = d.rev.Scope
		}
		if _, exists := byScope[sc]; !exists {
			scopes = append(scopes, sc)
		}
		byScope[sc] = append(byScope[sc], d)
	}
	sort.Strings(scopes)

	var st SegmentStats
	st.SegmentID = len(e.segments)
	var firstFilterErr error

	for _, sc := range scopes {
		scopeDocs := byScope[sc]
		if len(scopeDocs) == 0 {
			continue
		}
		docs := make([]indexedDoc, len(scopeDocs))
		copy(docs, scopeDocs)
		docByRev := make(map[string]uint64, len(docs))
		termDocLists := make(map[string][]uint64)

		for i, d := range docs {
			docID := uint64(i)
			docByRev[d.revDigest] = docID
			for _, term := range d.allTerms {
				termDocLists[term] = append(termDocLists[term], docID)
			}
		}

		terms := make([]string, 0, len(termDocLists))
		for t := range termDocLists {
			terms = append(terms, t)
		}
		sort.Strings(terms)

		var filter *BinaryFuse8
		var filterErr error
		bypassPolicy := !e.filterPolicy.ShouldUseFilter(len(terms))
		if !bypassPolicy {
			filter, filterErr = BuildBinaryFuse8(terms)
			if filterErr != nil && firstFilterErr == nil {
				firstFilterErr = filterErr
			}
		}

		universe := uint64(len(docs))
		postings := make(map[string]*PostingContainer, len(terms))
		st.DocCount += len(docs)
		st.TermCount += len(terms)
		if filter != nil && !filter.FallbackAllTrue && !bypassPolicy {
			st.FilterBuilt = true
			st.FilterBytes += filter.ByteSize()
		}

		for _, t := range terms {
			pc, err := BuildPostingContainer(termDocLists[t], universe, docs, t)
			if err != nil {
				return SegmentStats{}, err
			}
			postings[t] = pc
			st.PostingBytes += pc.ByteSize()
			st.BlockImpactBytes += pc.BlockMetadataBytes()
			switch pc.Codec() {
			case CodecInlineSlice:
				st.InlineTerms++
			case CodecEliasFano:
				st.EliasFanoTerms++
			case CodecDenseBitset:
				st.DenseBitsetTerms++
			}
		}

		seg := &FrozenSegment{
			ID:                   len(e.segments),
			Scope:                sc,
			TokenizerVersion:     e.tokenizer.Version(),
			Docs:                 docs,
			DocByRev:             docByRev,
			Filter:               filter,
			FilterBypassedPolicy: bypassPolicy,
			Postings:             postings,
		}
		seg.Checksum = seg.computeCRC()
		e.segments = append(e.segments, seg)
	}

	e.delta = nil
	e.statsCache.invalidateAll()
	return st, firstFilterErr
}

// MemoryStats returns current codec memory statistics across frozen segments and delta.
func (e *Engine) MemoryStats() IndexMemoryStats {
	e.mu.RLock()
	defer e.mu.RUnlock()
	var st IndexMemoryStats
	st.FrozenSegments = len(e.segments)
	st.DeltaDocs = len(e.delta)
	st.RaBitQBytes = len(e.delta) * (e.rabitqDim / 8)
	for _, seg := range e.segments {
		st.FrozenDocs += len(seg.Docs)
		st.RaBitQBytes += len(seg.Docs) * (e.rabitqDim / 8)
		if seg.Filter != nil {
			st.FilterBytes += seg.Filter.ByteSize()
		}
		for _, pc := range seg.Postings {
			st.PostingBytes += pc.ByteSize()
			st.BlockImpactBytes += pc.BlockMetadataBytes()
			switch pc.Codec() {
			case CodecInlineSlice:
				st.InlineTerms++
			case CodecEliasFano:
				st.EliasFanoTerms++
				st.EliasFanoBytes += pc.ByteSize()
			case CodecDenseBitset:
				st.DenseBitsetTerms++
			}
		}
	}
	st.TotalCodecBytes = st.FilterBytes + st.PostingBytes + st.BlockImpactBytes + st.RaBitQBytes
	return st
}

// Segments exposes frozen segments for inspection and fault-injection tests.
func (e *Engine) Segments() []*FrozenSegment {
	e.mu.RLock()
	defer e.mu.RUnlock()
	cp := make([]*FrozenSegment, len(e.segments))
	copy(cp, e.segments)
	return cp
}

func (e *Engine) resolveScopedStatsLocked(snap factlog.Snapshot, reqCurrEpoch bool, bypassCache bool) (*ScopedSnapshotStats, bool) {
	// Validate all current segment CRCs before trusting cached bitmaps.
	allCRCsValid := true
	for _, seg := range e.segments {
		if !seg.VerifyCRC() {
			allCRCsValid = false
			break
		}
	}

	ivFrom, ivTo := e.log.TransitionFreeValidIntervalForScopes(snap.ValidAt, snap.KnownSeq, snap.Scopes)
	key := buildSnapshotStatsKey(ivFrom, ivTo, snap, reqCurrEpoch, e.log.PurgeGeneration(), len(e.segments), len(e.delta))
	if !bypassCache && allCRCsValid {
		if cached, hit := e.statsCache.lookup(key); hit {
			return cached, true
		}
	}

	visibleRevs := snap.ResolvedRevisions()
	numVis := len(visibleRevs)
	visIndexByRev := make(map[string]int, numVis)
	visDocs := make([]indexedDoc, numVis)
	visResolved := make([]bool, numVis)
	for i, r := range visibleRevs {
		visIndexByRev[r.ScopedBundleDigest] = i
	}

	segVisMasks := make([][]uint64, len(e.segments))
	segVisCounts := make([]int, len(e.segments))
	segDocToVisOrd := make([][]int, len(e.segments))
	segValid := make([]bool, len(e.segments))
	fallbackScans := 0

	for sIdx, seg := range e.segments {
		if !seg.VerifyCRC() {
			fallbackScans++
			continue
		}
		segValid[sIdx] = true
		mask := make([]uint64, (len(seg.Docs)+63)/64)
		ordMap := make([]int, len(seg.Docs))
		for i := range ordMap {
			ordMap[i] = -1
		}
		cnt := 0
		for revDig, visOrd := range visIndexByRev {
			if segDocID, ok := seg.DocByRev[revDig]; ok {
				visDocs[visOrd] = seg.Docs[segDocID]
				visResolved[visOrd] = true
				mask[segDocID>>6] |= uint64(1) << (segDocID & 63)
				ordMap[segDocID] = visOrd
				cnt++
			}
		}
		segVisMasks[sIdx] = mask
		segVisCounts[sIdx] = cnt
		segDocToVisOrd[sIdx] = ordMap
	}

	var deltaVisOrds []int
	for _, d := range e.delta {
		if visOrd, ok := visIndexByRev[d.revDigest]; ok && !visResolved[visOrd] {
			visDocs[visOrd] = d
			visResolved[visOrd] = true
			deltaVisOrds = append(deltaVisOrds, visOrd)
		}
	}
	sort.Ints(deltaVisOrds)

	var fallbackVisOrds []int
	for i, ok := range visResolved {
		if !ok {
			rev := visibleRevs[i]
			var customVec []float64
			modelVer := BuiltinProjectionModelVersion
			if vv, exists := e.versionedVectors[rev.ScopedBundleDigest]; exists && vv.RevDigest == rev.ScopedBundleDigest {
				customVec = vv.Vector
				if vv.ModelVersion != "" {
					modelVer = vv.ModelVersion
				} else {
					modelVer = DefaultEmbeddingModelVersion
				}
			}
			visDocs[i] = buildIndexedDoc(e.tokenizer, rev, customVec, modelVer, e.rabitqDim, true)
			visResolved[i] = true
			fallbackVisOrds = append(fallbackVisOrds, i)
		}
	}

	var avgLen [numBM25FFields]float64
	if numVis > 0 {
		for k := 0; k < numBM25FFields; k++ {
			totalLen := 0
			for i := 0; i < numVis; i++ {
				totalLen += visDocs[i].fieldLens[k]
			}
			avgLen[k] = float64(totalLen) / float64(numVis)
		}
	}

	stats := &ScopedSnapshotStats{
		Key:              key,
		Snapshot:         snap,
		VisibleRevs:      visibleRevs,
		VisIndexByRev:    visIndexByRev,
		VisDocs:          visDocs,
		SegmentBitmaps:   segVisMasks,
		SegmentVisCounts: segVisCounts,
		SegDocToVisOrd:   segDocToVisOrd,
		SegValid:         segValid,
		DeltaVisOrds:     deltaVisOrds,
		FallbackVisOrds:  fallbackVisOrds,
		FallbackScans:    fallbackScans,
		N:                numVis,
		AvgLen:           avgLen,
		Digest:           computeScopedStatsDigest(key, numVis, avgLen, visibleRevs),
		dfCache:          make(map[string]int),
	}

	if !bypassCache && allCRCsValid {
		e.statsCache.store(stats)
	}
	return stats, false
}

// Search executes accelerated pre-filtered AsOf + multi-field BM25F over frozen segments + mutable delta
// using SnapshotStatsCache, adaptive BinaryFuse8 rejection, hybrid postings, Block-Max WAND / MaxScore
// dynamic upper-bound pruning, and confidence-gated semantic candidate recall + late rescoring.
func (e *Engine) Search(req SearchRequest) (SearchResponse, error) {
	if req.TopK <= 0 {
		return SearchResponse{}, ErrInvalidTopK
	}
	cfg := DefaultBM25FConfig()
	if req.Config != nil {
		cfg = *req.Config
	}
	canPruneCfg, cfgErr := validateBM25FConfig(cfg)
	if cfgErr != nil {
		return SearchResponse{}, cfgErr
	}

	e.SyncDelta()

	e.mu.RLock()
	defer e.mu.RUnlock()

	snap, err := e.log.AsOf(req.AsOf)
	if err != nil {
		return SearchResponse{}, err
	}
	qTerms := e.tokenizer.UniqueTokens(req.Query)

	confThreshold := 0.55
	if req.Rescore != nil && req.Rescore.ConfidenceThreshold > 0 {
		confThreshold = req.Rescore.ConfidenceThreshold
	}

	stats, cacheHit := e.resolveScopedStatsLocked(snap, req.AsOf.RequireCurrentEpoch, req.ScopedStatsUnavailable)
	// Automatic safety rule: disable dynamic upper-bound pruning whenever ScopedStats is unavailable
	// or custom BM25F B_k falls outside [0, 1].
	usePruning := req.TopK > 0 && !req.DisablePruning && !req.ScopedStatsUnavailable && canPruneCfg

	resp := SearchResponse{
		Snapshot:    snap,
		QueryTokens: qTerms,
		Confidence: LexicalConfidence{
			Threshold: confThreshold,
		},
		Diagnostics: SearchDiagnostics{
			VisibleDocs:          stats.N,
			QueryTerms:           len(qTerms),
			ScopedStatsDigest:    stats.Digest,
			ScopedStatsCacheHit:  cacheHit,
			PruningEnabled:       usePruning,
			SegmentFallbackScans: stats.FallbackScans,
			DeltaDocsScanned:     len(stats.DeltaVisOrds),
		},
	}
	if stats.N == 0 || (len(qTerms) == 0 && (req.Rescore == nil || !req.Rescore.Enabled)) {
		return resp, nil
	}

	allowedScopeSet := make(map[string]bool, len(snap.Scopes))
	for _, sc := range snap.Scopes {
		allowedScopeSet[sc] = true
	}

	// Pre-verify BinaryFuse8 integrity and purge hygiene ONCE per visible authorized segment
	// (avoiding O(|qTerms| * |Filter|) CRC32 recomputation and purged/cross-scope filter oracle leaks).
	type segFilterMode uint8
	const (
		filterModeSkipSegment segFilterMode = iota
		filterModeBreakEven
		filterModeVerified
		filterModeFallback
	)
	segFilterModes := make([]segFilterMode, len(e.segments))
	for sIdx, seg := range e.segments {
		if !stats.SegValid[sIdx] || stats.SegmentVisCounts[sIdx] == 0 {
			segFilterModes[sIdx] = filterModeSkipSegment
			continue
		}
		if seg.Scope != "" && !allowedScopeSet[seg.Scope] {
			segFilterModes[sIdx] = filterModeSkipSegment
			continue
		}
		hasPurged := false
		if e.log != nil && e.log.PurgeGeneration() > 0 {
			for i := range seg.Docs {
				if r := seg.Docs[i].rev; r != nil && e.log.IsFactPurged(r.Scope, r.FactID) {
					hasPurged = true
					break
				}
			}
		}
		if seg.FilterBypassedPolicy {
			segFilterModes[sIdx] = filterModeBreakEven
		} else if !hasPurged && seg.Filter != nil && !seg.Filter.FallbackAllTrue && seg.Filter.Verify() == nil {
			segFilterModes[sIdx] = filterModeVerified
		} else {
			segFilterModes[sIdx] = filterModeFallback
		}
	}

	// Phase 1: Exact visible union DF & IDF calculation per query term using BinaryFuse8 + Hybrid Postings + Delta.
	type segTermHandle struct {
		term string
		pc   *PostingContainer
		df   int
	}
	segActiveTerms := make([][]segTermHandle, len(e.segments))
	termIDF := make(map[string]float64, len(qTerms))
	totalVisiblePostings := 0

	for _, term := range qTerms {
		df := 0
		for sIdx, seg := range e.segments {
			switch segFilterModes[sIdx] {
			case filterModeSkipSegment:
				continue
			case filterModeBreakEven:
				resp.Diagnostics.FilterBypassedBreakEven++
			case filterModeVerified:
				if !seg.Filter.MayContain(term) {
					resp.Diagnostics.FilterNegatives++
					continue
				}
				resp.Diagnostics.FilterPositives++
			case filterModeFallback:
				resp.Diagnostics.FilterBypassFallbacks++
			}

			pc, exists := seg.Postings[term]
			if !exists || pc.Len() == 0 {
				continue
			}
			segDF := pc.CountVisible(stats.SegmentBitmaps[sIdx], stats.SegmentVisCounts[sIdx])
			if segDF > 0 {
				df += segDF
				totalVisiblePostings += segDF
				segActiveTerms[sIdx] = append(segActiveTerms[sIdx], segTermHandle{
					term: term,
					pc:   pc,
					df:   segDF,
				})
			}
		}

		for _, visOrd := range stats.DeltaVisOrds {
			if docHasTerm(&stats.VisDocs[visOrd], term) {
				df++
				totalVisiblePostings++
			}
		}
		for _, visOrd := range stats.FallbackVisOrds {
			if docHasTerm(&stats.VisDocs[visOrd], term) {
				df++
				totalVisiblePostings++
			}
		}

		stats.setCachedDF(term, df)
		if df > 0 {
			termIDF[term] = math.Log(1.0 + (float64(stats.N-df)+0.5)/(float64(df)+0.5))
		}
	}

	// Clamp collector limit to visible documents so huge TopK (e.g. MaxInt32 or 9e12) never over-allocates,
	// while always keeping >= min(2, stats.N) candidates so Top-1 vs Top-2 margin is exact even when TopK == 1.
	collectorLimit := minInt(req.TopK, stats.N)
	if stats.N >= 2 && collectorLimit < 2 {
		collectorLimit = 2
	}
	if req.Rescore != nil && req.Rescore.Enabled {
		wide := minInt(maxInt(req.TopK*4, 32), stats.N)
		if wide > collectorLimit {
			collectorLimit = wide
		}
	}
	collector := newHitCollector(collectorLimit)
	evaluatedPostings := 0

	// Phase 2A: Score mutable delta and fallback docs first (seeding top-k threshold theta early).
	scoreDirectSlice := func(visOrds []int) {
		for _, visOrd := range visOrds {
			d := &stats.VisDocs[visOrd]
			var score int64
			matched := false
			for _, term := range qTerms {
				idf, ok := termIDF[term]
				if !ok || !docHasTerm(d, term) {
					continue
				}
				evaluatedPostings++
				u := computeBM25FPseudoTF(d, term, stats.AvgLen, cfg)
				if u <= 0 {
					continue
				}
				termScore := idf * ((cfg.K1 + 1.0) * u) / (cfg.K1 + u)
				score = saturatingAddInt64(score, saturatingFixedScore(termScore))
				matched = true
			}
			if matched {
				resp.Diagnostics.EvaluatedDocs++
				if score > 0 {
					collector.Consider(SearchHit{
						FactID:     d.rev.FactID,
						RevDigest:  d.revDigest,
						ScoreFixed: score,
						Score:      float64(score) / scoreFixedScale,
						Revision:   d.rev,
					})
				}
			}
		}
	}
	scoreDirectSlice(stats.DeltaVisOrds)
	scoreDirectSlice(stats.FallbackVisOrds)

	// Phase 2B: Score frozen segments via DAAT Block-Max WAND / MaxScore dynamic upper-bound pruning
	// computed dynamically from ScopedSnapshotStats{N, df, avglen} and strict `< theta` tie-safe thresholds!
	for sIdx, seg := range e.segments {
		if !stats.SegValid[sIdx] || len(segActiveTerms[sIdx]) == 0 {
			continue
		}
		visMask := stats.SegmentBitmaps[sIdx]
		ordMap := stats.SegDocToVisOrd[sIdx]

		cursors := make([]*bmwCursor, 0, len(segActiveTerms[sIdx]))
		for _, h := range segActiveTerms[sIdx] {
			idf := termIDF[h.term]
			firstDoc, ok := h.pc.NextVisibleFrom(0, visMask)
			if !ok {
				continue
			}
			blockMax, maxTerm := computeExactBlockUpperBounds(h.pc.blockStats, idf, stats.AvgLen, cfg)
			cursors = append(cursors, &bmwCursor{
				term:         h.term,
				idf:          idf,
				pc:           h.pc,
				visMask:      visMask,
				blockMax:     blockMax,
				maxTermScore: maxTerm,
				currDoc:      firstDoc,
				exhausted:    false,
				remainingDF:  h.df,
			})
		}

		if len(cursors) == 0 {
			continue
		}

		sort.Slice(cursors, func(i, j int) bool {
			if cursors[i].maxTermScore != cursors[j].maxTermScore {
				return cursors[i].maxTermScore < cursors[j].maxTermScore
			}
			return cursors[i].term < cursors[j].term
		})

		prefixMax := make([]int64, len(cursors))
		runSum := int64(0)
		for i, c := range cursors {
			runSum = saturatingAddInt64(runSum, c.maxTermScore)
			prefixMax[i] = runSum
		}

		for {
			theta := int64(0)
			if usePruning {
				theta = collector.Threshold()
			}

			nonEss := 0
			if usePruning && theta > 0 {
				// Strict `< theta` ensures equal-score candidates that could win tie-break are NEVER skipped!
				for nonEss < len(cursors) && prefixMax[nonEss] < theta {
					nonEss++
				}
				if nonEss == len(cursors) {
					maxRem := 0
					for _, c := range cursors {
						if !c.exhausted && c.remainingDF > maxRem {
							maxRem = c.remainingDF
						}
					}
					resp.Diagnostics.SkippedDocs += maxRem
					break
				}
			}

			candDoc := uint64(math.MaxUint64)
			for i := nonEss; i < len(cursors); i++ {
				if !cursors[i].exhausted && cursors[i].currDoc < candDoc {
					candDoc = cursors[i].currDoc
				}
			}
			if candDoc == math.MaxUint64 {
				maxRem := 0
				for i := 0; i < nonEss; i++ {
					if !cursors[i].exhausted && cursors[i].remainingDF > maxRem {
						maxRem = cursors[i].remainingDF
					}
				}
				resp.Diagnostics.SkippedDocs += maxRem
				break
			}

			candBlock := int(candDoc >> blockMaxDocShift)
			blockEnd := (uint64(candBlock+1) << blockMaxDocShift) - 1

			if usePruning && theta > 0 {
				var fullBlockUpper int64
				for _, c := range cursors {
					if !c.exhausted && c.currDoc <= blockEnd && candBlock < len(c.blockMax) {
						fullBlockUpper = saturatingAddInt64(fullBlockUpper, c.blockMax[candBlock])
					}
				}
				if fullBlockUpper < theta {
					nextBlockStart := uint64(candBlock+1) << blockMaxDocShift
					resp.Diagnostics.SkippedBlocks++
					resp.Diagnostics.SkippedDocs += countSetBitsInRange(visMask, candDoc, blockEnd)
					for i := nonEss; i < len(cursors); i++ {
						if !cursors[i].exhausted && cursors[i].currDoc <= blockEnd {
							cursors[i].advanceTo(nextBlockStart)
						}
					}
					continue
				}

				var candDocUpper int64
				for i := 0; i < nonEss; i++ {
					if !cursors[i].exhausted && candBlock < len(cursors[i].blockMax) {
						candDocUpper = saturatingAddInt64(candDocUpper, cursors[i].blockMax[candBlock])
					}
				}
				for i := nonEss; i < len(cursors); i++ {
					if !cursors[i].exhausted && cursors[i].currDoc == candDoc && candBlock < len(cursors[i].blockMax) {
						candDocUpper = saturatingAddInt64(candDocUpper, cursors[i].blockMax[candBlock])
					}
				}
				if candDocUpper < theta {
					resp.Diagnostics.SkippedDocs++
					for i := nonEss; i < len(cursors); i++ {
						if !cursors[i].exhausted && cursors[i].currDoc == candDoc {
							cursors[i].advanceTo(candDoc + 1)
						}
					}
					continue
				}
			}

			visOrd := ordMap[candDoc]
			d := &stats.VisDocs[visOrd]
			var exactScore int64

			for i := nonEss; i < len(cursors); i++ {
				c := cursors[i]
				if !c.exhausted && c.currDoc == candDoc {
					evaluatedPostings++
					u := computeBM25FPseudoTF(d, c.term, stats.AvgLen, cfg)
					if u > 0 {
						ts := c.idf * ((cfg.K1 + 1.0) * u) / (cfg.K1 + u)
						exactScore = saturatingAddInt64(exactScore, saturatingFixedScore(ts))
					}
					c.advanceTo(candDoc + 1)
				}
			}

			prunedMidDoc := false
			if nonEss > 0 {
				nonEssPrefixBlock := make([]int64, nonEss)
				acc := int64(0)
				for j := 0; j < nonEss; j++ {
					bm := cursors[j].maxTermScore
					if candBlock < len(cursors[j].blockMax) {
						bm = cursors[j].blockMax[candBlock]
					}
					acc = saturatingAddInt64(acc, bm)
					nonEssPrefixBlock[j] = acc
				}

				for j := nonEss - 1; j >= 0; j-- {
					if usePruning && theta > 0 && saturatingAddInt64(exactScore, nonEssPrefixBlock[j]) < theta {
						prunedMidDoc = true
						break
					}
					c := cursors[j]
					if c.exhausted {
						continue
					}
					if c.currDoc < candDoc {
						c.advanceTo(candDoc)
					}
					if !c.exhausted && c.currDoc == candDoc {
						evaluatedPostings++
						u := computeBM25FPseudoTF(d, c.term, stats.AvgLen, cfg)
						if u > 0 {
							ts := c.idf * ((cfg.K1 + 1.0) * u) / (cfg.K1 + u)
							exactScore += int64(math.Round(ts * scoreFixedScale))
						}
						c.advanceTo(candDoc + 1)
					}
				}
			}

			if prunedMidDoc {
				resp.Diagnostics.SkippedDocs++
				continue
			}

			resp.Diagnostics.EvaluatedDocs++
			if exactScore > 0 {
				rev := seg.Docs[candDoc].rev
				collector.Consider(SearchHit{
					FactID:     rev.FactID,
					RevDigest:  rev.ScopedBundleDigest,
					ScoreFixed: exactScore,
					Score:      float64(exactScore) / scoreFixedScale,
					Revision:   rev,
				})
			}
		}
	}

	if totalVisiblePostings > evaluatedPostings {
		resp.Diagnostics.SkippedPostings = totalVisiblePostings - evaluatedPostings
	}

	hits := collector.SortedResults()

	// Phase 3: Compute deterministic LexicalConfidence; if low, run SemanticCandidateProvider (recall)
	// followed by LateRescorer (verifying RevisionDigest & ModelVersion)!
	conf := computeLexicalConfidence(hits, qTerms, func(revDigest string) (*indexedDoc, bool) {
		if ord, ok := stats.VisIndexByRev[revDigest]; ok {
			return &stats.VisDocs[ord], true
		}
		return nil, false
	}, confThreshold)

	if req.Rescore != nil && req.Rescore.Enabled && !conf.HighConfidence {
		builtinAdapter := &builtinRaBitQAdapter{
			dim:       e.rabitqDim,
			tokenizer: e.tokenizer,
			lookupDoc: func(revDigest string, hasExplicitQueryVec bool) (*indexedDoc, VersionedVector, bool) {
				ord, ok := stats.VisIndexByRev[revDigest]
				if !ok {
					return nil, VersionedVector{}, false
				}
				d := &stats.VisDocs[ord]
				if vv, hasExplicit := e.versionedVectors[revDigest]; hasExplicit {
					return d, vv, true
				}
				if hasExplicitQueryVec {
					// Do not compare an external embedding query vector against an internal text n-gram hash signature.
					return d, VersionedVector{}, false
				}
				return d, VersionedVector{
					RevDigest:    d.revDigest,
					ModelVersion: d.modelVersion,
					Signature:    d.rabitq,
				}, true
			},
		}

		// Build merged candidate pool starting from lexical hits (or all visible docs if recall is enabled).
		mergedMap := make(map[string]LateRescoreCandidate, len(hits)+16)
		for _, h := range hits {
			mergedMap[h.RevDigest] = LateRescoreCandidate{
				Revision:     h.Revision,
				LexicalScore: h.Score,
			}
		}

		// Step 3A: SemanticCandidateProvider recall injection (solves zero-lexical-overlap queries!).
		provider := req.Rescore.CandidateProvider
		if provider == nil && (req.Rescore.EnableSemanticRecall || len(mergedMap) < maxInt(req.TopK, 5)) {
			provider = builtinAdapter
		}
		if provider != nil {
			recallLimit := req.Rescore.SemanticRecallLimit
			if recallLimit <= 0 {
				recallLimit = maxInt(req.TopK*3, 15)
			}
			recalled, rErr := provider.RecallCandidates(
				req.Query,
				req.Rescore.QueryVector,
				stats.VisibleRevs,
				req.Rescore.ExpectedModelVersion,
				recallLimit,
			)
			if rErr != nil {
				return SearchResponse{}, rErr
			}
			conf.RecallTriggered = true
			for _, sc := range recalled {
				// Enforce strict AsOf visibility: out-of-scope or non-visible revisions from an external
				// vector index are NEVER admitted into the candidate pool!
				ord, isVisible := stats.VisIndexByRev[sc.RevDigest]
				if !isVisible {
					continue
				}
				if existing, already := mergedMap[sc.RevDigest]; already {
					existing.SemanticSeed = sc.RecallScore
					mergedMap[sc.RevDigest] = existing
				} else {
					mergedMap[sc.RevDigest] = LateRescoreCandidate{
						Revision:     stats.VisibleRevs[ord],
						LexicalScore: 0,
						SemanticSeed: sc.RecallScore,
					}
					resp.Diagnostics.SemanticRecalledDocs++
				}
			}
		}

		// Step 3B: LateRescorer reranking with RevisionDigest & ModelVersion verification.
		mergedList := make([]LateRescoreCandidate, 0, len(mergedMap))
		for _, c := range mergedMap {
			mergedList = append(mergedList, c)
		}
		sort.Slice(mergedList, func(i, j int) bool {
			return mergedList[i].Revision.ScopedBundleDigest < mergedList[j].Revision.ScopedBundleDigest
		})

		rescorer := req.Rescore.CustomRescorer
		if rescorer == nil {
			rescorer = builtinAdapter
		}
		rescoredHits, rejectedStale, lErr := rescorer.Rescore(
			req.Query,
			req.Rescore.QueryVector,
			req.Rescore.ExpectedModelVersion,
			req.Rescore.BlendWeight,
			mergedList,
		)
		if lErr != nil {
			return SearchResponse{}, lErr
		}
		if req.TopK > 0 && len(rescoredHits) > req.TopK {
			rescoredHits = rescoredHits[:req.TopK]
		}
		hits = rescoredHits
		resp.Diagnostics.RejectedStaleVectors = rejectedStale
		conf.RescorerTriggered = true
	}

	if len(hits) > req.TopK {
		hits = hits[:req.TopK]
	}
	resp.Hits = hits
	resp.Confidence = conf
	return resp, nil
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func validateBM25FConfig(cfg BM25FConfig) (canPrune bool, err error) {
	if math.IsNaN(cfg.K1) || math.IsInf(cfg.K1, 0) || cfg.K1 < 0 {
		return false, ErrInvalidBM25FConfig
	}
	canPrune = true
	for k := 0; k < numBM25FFields; k++ {
		if math.IsNaN(cfg.Weights[k]) || math.IsInf(cfg.Weights[k], 0) || cfg.Weights[k] < 0 {
			return false, ErrInvalidBM25FConfig
		}
		if math.IsNaN(cfg.B[k]) || math.IsInf(cfg.B[k], 0) {
			return false, ErrInvalidBM25FConfig
		}
		if cfg.B[k] < 0 || cfg.B[k] > 1.0 {
			canPrune = false
		}
	}
	return canPrune, nil
}

func saturatingFixedScore(val float64) int64 {
	if math.IsNaN(val) || val <= 0 {
		return 0
	}
	scaled := math.Round(val * scoreFixedScale)
	const maxSafe = float64(math.MaxInt64 - 1024)
	if math.IsInf(scaled, 1) || scaled >= maxSafe {
		return math.MaxInt64 - 1024
	}
	return int64(scaled)
}

func saturatingFixedUpperBound(val float64) int64 {
	if math.IsNaN(val) || val <= 0 {
		return 0
	}
	scaled := math.Ceil(val * scoreFixedScale)
	const maxSafe = float64(math.MaxInt64 - 1024)
	if math.IsInf(scaled, 1) || scaled >= maxSafe {
		return math.MaxInt64 - 512
	}
	return int64(scaled) + 2
}

func saturatingAddInt64(a, b int64) int64 {
	if b <= 0 {
		return a
	}
	if a > math.MaxInt64-b {
		return math.MaxInt64
	}
	return a + b
}

func countSetBitsInRange(mask []uint64, lo, hi uint64) int {
	if lo > hi || len(mask) == 0 {
		return 0
	}
	cnt := 0
	startW := int(lo >> 6)
	endW := int(hi >> 6)
	if startW >= len(mask) {
		return 0
	}
	if endW >= len(mask) {
		endW = len(mask) - 1
	}
	for wIdx := startW; wIdx <= endW; wIdx++ {
		w := mask[wIdx]
		if wIdx == startW {
			w &= ^uint64(0) << (lo & 63)
		}
		if wIdx == endW && (hi&63) < 63 {
			w &= (uint64(1) << ((hi & 63) + 1)) - 1
		}
		cnt += bits.OnesCount64(w)
	}
	return cnt
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

type bmwCursor struct {
	term         string
	idf          float64
	pc           *PostingContainer
	visMask      []uint64
	blockMax     []int64
	maxTermScore int64
	currDoc      uint64
	exhausted    bool
	remainingDF  int
}

func (c *bmwCursor) advanceTo(target uint64) {
	if c.exhausted || c.currDoc >= target {
		return
	}
	if c.remainingDF > 0 {
		c.remainingDF--
	}
	nxt, ok := c.pc.NextVisibleFrom(target, c.visMask)
	if !ok {
		c.exhausted = true
		c.remainingDF = 0
		return
	}
	c.currDoc = nxt
}

func computeExactBlockUpperBounds(
	blocks []BlockImpactSummary,
	idf float64,
	avgLen [numBM25FFields]float64,
	cfg BM25FConfig,
) (blockMax []int64, maxTerm int64) {
	blockMax = make([]int64, len(blocks))
	for bIdx, bs := range blocks {
		if !bs.Present {
			continue
		}
		var uUpper float64
		for k := 0; k < numBM25FFields; k++ {
			if avgLen[k] == 0 || bs.MaxTF[k] == 0 {
				continue
			}
			normMin := 1.0 - cfg.B[k] + cfg.B[k]*(float64(bs.MinFieldLen[k])/avgLen[k])
			if normMin <= 0 {
				continue
			}
			uUpper += cfg.Weights[k] * float64(bs.MaxTF[k]) / normMin
		}
		if uUpper <= 0 {
			continue
		}
		rawUpper := idf * ((cfg.K1 + 1.0) * uUpper) / (cfg.K1 + uUpper)
		ub := saturatingFixedUpperBound(rawUpper)
		blockMax[bIdx] = ub
		if ub > maxTerm {
			maxTerm = ub
		}
	}
	return blockMax, maxTerm
}

// BruteForceSearch is an independent reference oracle that queries factlog.AsOf directly,
// re-tokenizes only the visible revisions on the fly, and computes exhaustive multi-field BM25F
// without consulting any frozen segments, SnapshotStatsCache, filters, hybrid postings, or pruning bounds.
func (e *Engine) BruteForceSearch(req SearchRequest) (SearchResponse, error) {
	if req.TopK <= 0 {
		return SearchResponse{}, ErrInvalidTopK
	}
	cfg := DefaultBM25FConfig()
	if req.Config != nil {
		cfg = *req.Config
	}
	if _, cfgErr := validateBM25FConfig(cfg); cfgErr != nil {
		return SearchResponse{}, cfgErr
	}

	snap, err := e.log.AsOf(req.AsOf)
	if err != nil {
		return SearchResponse{}, err
	}
	visibleRevs := snap.ResolvedRevisions()
	qTerms := e.tokenizer.UniqueTokens(req.Query)

	confThreshold := 0.55
	if req.Rescore != nil && req.Rescore.ConfidenceThreshold > 0 {
		confThreshold = req.Rescore.ConfidenceThreshold
	}

	resp := SearchResponse{
		Snapshot:    snap,
		QueryTokens: qTerms,
		Confidence:  LexicalConfidence{Threshold: confThreshold},
		Diagnostics: SearchDiagnostics{
			VisibleDocs: len(visibleRevs),
			QueryTerms:  len(qTerms),
		},
	}
	if len(visibleRevs) == 0 || len(qTerms) == 0 {
		return resp, nil
	}

	numVis := len(visibleRevs)
	docs := make([]indexedDoc, numVis)
	docByRev := make(map[string]*indexedDoc, numVis)
	for i, r := range visibleRevs {
		docs[i] = buildIndexedDoc(e.tokenizer, r, nil, BuiltinProjectionModelVersion, e.rabitqDim, false)
		docByRev[r.ScopedBundleDigest] = &docs[i]
	}

	var avgLen [numBM25FFields]float64
	for k := 0; k < numBM25FFields; k++ {
		total := 0
		for i := 0; i < numVis; i++ {
			total += docs[i].fieldLens[k]
		}
		avgLen[k] = float64(total) / float64(numVis)
	}

	scoresFixed := make([]int64, numVis)
	hasMatch := make([]bool, numVis)

	for _, term := range qTerms {
		var matched []int
		for i := 0; i < numVis; i++ {
			if docHasTerm(&docs[i], term) {
				matched = append(matched, i)
			}
		}
		df := len(matched)
		if df == 0 {
			continue
		}
		idf := math.Log(1.0 + (float64(numVis-df)+0.5)/(float64(df)+0.5))
		for _, i := range matched {
			u := computeBM25FPseudoTF(&docs[i], term, avgLen, cfg)
			if u <= 0 {
				continue
			}
			termScore := idf * ((cfg.K1 + 1.0) * u) / (cfg.K1 + u)
			scoresFixed[i] = saturatingAddInt64(scoresFixed[i], saturatingFixedScore(termScore))
			hasMatch[i] = true
		}
	}

	resp.Diagnostics.EvaluatedDocs = numVis
	rankLimit := minInt(req.TopK, numVis)
	if numVis >= 2 && rankLimit < 2 {
		rankLimit = 2
	}
	wideHits := rankHits(visibleRevs, scoresFixed, hasMatch, rankLimit)
	resp.Confidence = computeLexicalConfidence(wideHits, qTerms, func(revDigest string) (*indexedDoc, bool) {
		d, ok := docByRev[revDigest]
		return d, ok
	}, confThreshold)
	if len(wideHits) > req.TopK {
		wideHits = wideHits[:req.TopK]
	}
	resp.Hits = wideHits
	return resp, nil
}

func buildIndexedDoc(tok *LexicalTokenizer, rev *factlog.FactRevision, customVec []float64, modelVer string, rabitqDim int, withRaBitQ bool) indexedDoc {
	valueText := rev.Value
	if rev.Unit != "" {
		valueText += " " + rev.Unit
	}
	if rev.Exception != "" {
		valueText += " " + rev.Exception
	}
	if rev.Polarity == factlog.PolarityNegative {
		valueText += " negative"
	}

	rawFields := [numBM25FFields]string{
		rev.Attribute,
		valueText,
		rev.Entity,
		rev.Source,
	}

	var doc indexedDoc
	doc.rev = rev
	doc.revDigest = rev.ScopedBundleDigest
	doc.modelVersion = modelVer
	unionSet := make(map[string]struct{})

	for k := 0; k < numBM25FFields; k++ {
		tokens := tok.Tokenize(rawFields[k])
		doc.fieldLens[k] = len(tokens)
		if len(tokens) == 0 {
			continue
		}
		tf := make(map[string]int, len(tokens))
		for _, t := range tokens {
			tf[t]++
			unionSet[t] = struct{}{}
		}
		doc.fieldTF[k] = tf
	}

	doc.allTerms = make([]string, 0, len(unionSet))
	for t := range unionSet {
		doc.allTerms = append(doc.allTerms, t)
	}
	sort.Strings(doc.allTerms)

	if withRaBitQ {
		vec := customVec
		if len(vec) == 0 {
			composite := rev.Entity + " " + rev.Attribute + " " + valueText + " " + rev.Source
			vec = ProjectTextFeatureVector(composite, tok, rabitqDim)
		}
		doc.rabitq = QuantizeRaBitQ(vec, rabitqDim)
	}
	return doc
}

func docHasTerm(d *indexedDoc, term string) bool {
	for k := 0; k < numBM25FFields; k++ {
		if d.fieldTF[k] != nil && d.fieldTF[k][term] > 0 {
			return true
		}
	}
	return false
}

func computeBM25FPseudoTF(d *indexedDoc, term string, avgLen [numBM25FFields]float64, cfg BM25FConfig) float64 {
	var u float64
	for k := 0; k < numBM25FFields; k++ {
		if avgLen[k] == 0 || d.fieldTF[k] == nil {
			continue
		}
		tf := d.fieldTF[k][term]
		if tf == 0 {
			continue
		}
		norm := 1.0 - cfg.B[k] + cfg.B[k]*(float64(d.fieldLens[k])/avgLen[k])
		if norm <= 0 {
			continue
		}
		u += cfg.Weights[k] * float64(tf) / norm
	}
	return u
}

func isHitBetter(a, b SearchHit) bool {
	if a.ScoreFixed != b.ScoreFixed {
		return a.ScoreFixed > b.ScoreFixed
	}
	if a.FactID != b.FactID {
		return a.FactID < b.FactID
	}
	return a.RevDigest < b.RevDigest
}

type hitCollector struct {
	topK int
	heap []SearchHit
}

func newHitCollector(topK int) *hitCollector {
	capHint := 32
	if topK > 0 {
		capHint = topK
		if capHint > 1024 {
			capHint = 1024
		}
	}
	return &hitCollector{
		topK: topK,
		heap: make([]SearchHit, 0, capHint),
	}
}

func (c *hitCollector) Threshold() int64 {
	if c.topK <= 0 || len(c.heap) < c.topK {
		return 0
	}
	return c.heap[0].ScoreFixed
}

func (c *hitCollector) Consider(h SearchHit) {
	if c.topK <= 0 {
		c.heap = append(c.heap, h)
		return
	}
	if len(c.heap) < c.topK {
		c.heap = append(c.heap, h)
		c.siftUp(len(c.heap) - 1)
		return
	}
	if isHitBetter(h, c.heap[0]) {
		c.heap[0] = h
		c.siftDown(0)
	}
}

func (c *hitCollector) SortedResults() []SearchHit {
	out := make([]SearchHit, len(c.heap))
	copy(out, c.heap)
	sort.Slice(out, func(i, j int) bool {
		return isHitBetter(out[i], out[j])
	})
	for i := range out {
		out[i].Rank = i + 1
	}
	return out
}

func (c *hitCollector) siftUp(i int) {
	for i > 0 {
		parent := (i - 1) / 2
		if isHitBetter(c.heap[parent], c.heap[i]) {
			c.heap[parent], c.heap[i] = c.heap[i], c.heap[parent]
			i = parent
		} else {
			break
		}
	}
}

func (c *hitCollector) siftDown(i int) {
	n := len(c.heap)
	for {
		worst := i
		l := 2*i + 1
		r := 2*i + 2
		if l < n && isHitBetter(c.heap[worst], c.heap[l]) {
			worst = l
		}
		if r < n && isHitBetter(c.heap[worst], c.heap[r]) {
			worst = r
		}
		if worst == i {
			break
		}
		c.heap[i], c.heap[worst] = c.heap[worst], c.heap[i]
		i = worst
	}
}

func rankHits(visibleRevs []*factlog.FactRevision, scoresFixed []int64, hasMatch []bool, topK int) []SearchHit {
	col := newHitCollector(topK)
	for i, rev := range visibleRevs {
		if !hasMatch[i] || scoresFixed[i] <= 0 {
			continue
		}
		col.Consider(SearchHit{
			FactID:     rev.FactID,
			RevDigest:  rev.ScopedBundleDigest,
			ScoreFixed: scoresFixed[i],
			Score:      float64(scoresFixed[i]) / scoreFixedScale,
			Revision:   rev,
		})
	}
	return col.SortedResults()
}
