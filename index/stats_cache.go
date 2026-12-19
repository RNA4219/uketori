package index

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"strings"
	"sync"

	"github.com/RNA4219/uketori/factlog"
)

const maxSnapshotStatsCacheEntries = 128

// SnapshotStatsKey uniquely identifies an AsOf-scoped visibility and corpus-statistics snapshot
// over an exact transition-free valid-time interval [IntervalFrom, IntervalTo) (never arbitrary clock buckets).
// Note on security boundary: Pre-ranking AsOf statistical isolation guarantees zero score/IDF/avglen
// leakage from out-of-scope or superseded revisions, but does not prevent wall-clock timing side-channels.
type SnapshotStatsKey struct {
	IntervalFrom int64
	IntervalTo   int64
	KnownSeq     uint64
	ScopesCanon  string
	EpochsCanon  string
	PurgeGen     uint64
	SegmentCount int
	DeltaCount   int
	ReqCurrEpoch bool
}

// ScopedSnapshotStats holds cached VisibilityBitmaps and exact scoped BM25F corpus statistics
// (N, AvgLen, and lazy per-term union DF) together with a cryptographic integrity digest.
type ScopedSnapshotStats struct {
	Key              SnapshotStatsKey
	Snapshot         factlog.Snapshot
	VisibleRevs      []*factlog.FactRevision
	VisIndexByRev    map[string]int
	VisDocs          []indexedDoc
	SegmentBitmaps   [][]uint64
	SegmentVisCounts []int
	SegDocToVisOrd   [][]int
	SegValid         []bool
	DeltaVisOrds     []int
	FallbackVisOrds  []int
	FallbackScans    int
	N                int
	AvgLen           [numBM25FFields]float64
	Digest           string

	dfMu    sync.RWMutex
	dfCache map[string]int
}

func computeScopedStatsDigest(key SnapshotStatsKey, n int, avgLen [numBM25FFields]float64, visibleRevs []*factlog.FactRevision) string {
	h := sha256.New()
	h.Write([]byte("uketori:scoped-stats:v1\x00"))
	// Digest commits strictly to caller-authorized scope interval, epochs, visible doc count,
	// field averages, and visible revision digests (never global segment/delta/purge counters of foreign scopes).
	fmt.Fprintf(h, "[%d,%d)|%s|%s|%v|%d|",
		key.IntervalFrom, key.IntervalTo, key.ScopesCanon, key.EpochsCanon,
		key.ReqCurrEpoch, n)
	var b [8]byte
	for k := 0; k < numBM25FFields; k++ {
		binary.LittleEndian.PutUint64(b[:], math.Float64bits(avgLen[k]))
		h.Write(b[:])
	}
	for _, r := range visibleRevs {
		h.Write([]byte(r.ScopedBundleDigest))
		h.Write([]byte{0})
	}
	sum := h.Sum(nil)
	return hex.EncodeToString(sum)
}

func (s *ScopedSnapshotStats) getCachedDF(term string) (int, bool) {
	s.dfMu.RLock()
	v, ok := s.dfCache[term]
	s.dfMu.RUnlock()
	return v, ok
}

func (s *ScopedSnapshotStats) setCachedDF(term string, df int) {
	s.dfMu.Lock()
	s.dfCache[term] = df
	s.dfMu.Unlock()
}

// SnapshotStatsCache caches VisibilityBitmaps and ScopedSnapshotStats across repeated queries
// sharing the same (validAt, knownSeq, scopes, permissionEpochs, purgeGeneration) boundary.
type SnapshotStatsCache struct {
	mu      sync.RWMutex
	entries map[SnapshotStatsKey]*ScopedSnapshotStats
	order   []SnapshotStatsKey
	hits    int
	misses  int
}

func newSnapshotStatsCache() *SnapshotStatsCache {
	return &SnapshotStatsCache{
		entries: make(map[SnapshotStatsKey]*ScopedSnapshotStats),
	}
}

func (c *SnapshotStatsCache) lookup(k SnapshotStatsKey) (*ScopedSnapshotStats, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if ent, ok := c.entries[k]; ok {
		c.hits++
		return ent, true
	}
	c.misses++
	return nil, false
}

func (c *SnapshotStatsCache) store(ent *ScopedSnapshotStats) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, exists := c.entries[ent.Key]; !exists {
		if len(c.order) >= maxSnapshotStatsCacheEntries {
			evict := c.order[0]
			c.order = c.order[1:]
			delete(c.entries, evict)
		}
		c.order = append(c.order, ent.Key)
	}
	c.entries[ent.Key] = ent
}

func (c *SnapshotStatsCache) invalidateAll() {
	c.mu.Lock()
	c.entries = make(map[SnapshotStatsKey]*ScopedSnapshotStats)
	c.order = nil
	c.mu.Unlock()
}

func buildSnapshotStatsKey(ivFrom, ivTo int64, snap factlog.Snapshot, reqCurrEpoch bool, purgeGen uint64, segCount, deltaCount int) SnapshotStatsKey {
	scopesCanon := strings.Join(snap.Scopes, ",")
	var epParts []string
	for _, sc := range snap.Scopes {
		epParts = append(epParts, fmt.Sprintf("%s=%d", sc, snap.ScopeEpochs[sc]))
	}
	return SnapshotStatsKey{
		IntervalFrom: ivFrom,
		IntervalTo:   ivTo,
		KnownSeq:     snap.KnownSeq,
		ScopesCanon:  scopesCanon,
		EpochsCanon:  strings.Join(epParts, ","),
		PurgeGen:     purgeGen,
		SegmentCount: segCount,
		DeltaCount:   deltaCount,
		ReqCurrEpoch: reqCurrEpoch,
	}
}
