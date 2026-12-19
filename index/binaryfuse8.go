package index

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"math"
	"math/bits"
)

var (
	// ErrFilterBuildFailed indicates Binary Fuse 8 peeling did not converge within the fixed retry bound.
	ErrFilterBuildFailed = errors.New("index: Binary Fuse 8 construction failed within retry bound")
	// ErrFilterCorrupt indicates a Binary Fuse 8 integrity checksum failure.
	ErrFilterCorrupt = errors.New("index: Binary Fuse 8 CRC32 integrity mismatch")
)

const (
	defaultFuseSeed    uint64 = 0x756b65746f726938
	defaultFuseRetries int    = 16
	// DefaultMinFilterVocab is the default vocabulary break-even floor below which direct hash-table
	// dictionary lookup beats building and probing a Binary Fuse 8 filter.
	DefaultMinFilterVocab = 4096
)

// FilterBreakEvenPolicy evaluates whether building and probing a Binary Fuse 8 filter saves
// expected lookup time under (1 - pi)*(1 - f)*C_lookup > C_filter + C_build / Q.
type FilterBreakEvenPolicy struct {
	MinFilterVocab      int     `json:"min_filter_vocab"`
	PresenceRatePi      float64 `json:"presence_rate_pi"`
	FalsePositiveRateF  float64 `json:"false_positive_rate_f"`
	LookupCostNs        float64 `json:"lookup_cost_ns"`
	FilterCostNs        float64 `json:"filter_cost_ns"`
	BuildCostPerKeyNs   float64 `json:"build_cost_per_key_ns"`
	ExpectedTermProbesQ float64 `json:"expected_term_probes_q"`
}

// DefaultFilterBreakEvenPolicy returns the production break-even threshold (MinFilterVocab = 4096).
func DefaultFilterBreakEvenPolicy() FilterBreakEvenPolicy {
	return FilterBreakEvenPolicy{
		MinFilterVocab:      DefaultMinFilterVocab,
		PresenceRatePi:      0.15,
		FalsePositiveRateF:  1.0 / 256.0,
		LookupCostNs:        38.0,
		FilterCostNs:        8.0,
		BuildCostPerKeyNs:   65.0,
		ExpectedTermProbesQ: 50000000.0,
	}
}

// ShouldUseFilter returns true iff vocabSize >= MinFilterVocab and expected negative-rejection
// savings strictly exceed filter probe + amortized build cost.
func (p FilterBreakEvenPolicy) ShouldUseFilter(vocabSize int) bool {
	if p.MinFilterVocab < 0 || vocabSize <= 0 || vocabSize < p.MinFilterVocab {
		return false
	}
	q := p.ExpectedTermProbesQ
	if q <= 0 {
		q = 1.0
	}
	savings := (1.0 - p.PresenceRatePi) * (1.0 - p.FalsePositiveRateF) * p.LookupCostNs
	cost := p.FilterCostNs + (p.BuildCostPerKeyNs*float64(vocabSize))/q
	return savings > cost
}

// BinaryFuse8 implements an 8-bit 3-wise Binary Fuse static rejection filter (Graf & Lemire, 2022).
// A negative result proves absence in the verified immutable segment; a positive result (or corrupt/missing
// filter) MUST always proceed to exact term-dictionary verification.
type BinaryFuse8 struct {
	Seed               uint64  `json:"seed"`
	KeyCount           int     `json:"key_count"`
	SegmentLength      uint32  `json:"segment_length"`
	SegmentLengthShift uint8   `json:"segment_length_shift"`
	SegmentLengthMask  uint32  `json:"segment_length_mask"`
	SegmentCountLength uint32  `json:"segment_count_length"`
	Fingerprints       []uint8 `json:"fingerprints"`
	Checksum           uint32  `json:"checksum"`
	FallbackAllTrue    bool    `json:"fallback_all_true"`
}

// BuildBinaryFuse8 constructs a deterministic 8-bit Binary Fuse filter with fixed initial seed,
// bounded retries, 100% member positive verification, and CRC32 integrity tagging.
func BuildBinaryFuse8(keys []string) (*BinaryFuse8, error) {
	return BuildBinaryFuse8WithOpts(keys, defaultFuseSeed, defaultFuseRetries)
}

// BuildBinaryFuse8WithOpts constructs a Binary Fuse 8 filter with explicit seed and retry bound.
func BuildBinaryFuse8WithOpts(keys []string, initialSeed uint64, maxRetries int) (*BinaryFuse8, error) {
	if len(keys) == 0 {
		f := &BinaryFuse8{
			Seed:     initialSeed,
			KeyCount: 0,
		}
		f.Checksum = f.computeCRC()
		return f, nil
	}
	// Deduplicate exact key strings first so fallback KeyCount is always accurate.
	uniqKeys := make([]string, 0, len(keys))
	seenStr := make(map[string]struct{}, len(keys))
	for _, k := range keys {
		if _, dup := seenStr[k]; !dup {
			seenStr[k] = struct{}{}
			uniqKeys = append(uniqKeys, k)
		}
	}
	size := len(uniqKeys)
	if maxRetries <= 0 {
		return newFallbackFilter(size), ErrFilterBuildFailed
	}

	shift := computeFuseSegmentShift(size)
	segLen := uint32(1) << shift
	segMask := segLen - 1
	sizeFactor := computeFuseSizeFactor(size)

	capacity := uint32(math.Ceil(float64(size) * sizeFactor))
	totalSegments := (capacity + segLen - 1) / segLen
	if totalSegments < 4 {
		totalSegments = 4
	}
	minSegCountLen := uint32(math.Ceil(float64(size) * 1.125))
	for (totalSegments-2)*segLen < minSegCountLen {
		totalSegments++
	}
	segCountLen := (totalSegments - 2) * segLen
	arrayLen := totalSegments * segLen

	seed := initialSeed
	t2count := make([]uint32, arrayLen)
	t2hash := make([]uint64, arrayLen)
	alone := make([]uint32, 0, arrayLen)
	revHash := make([]uint64, 0, size)
	revSlot := make([]uint32, 0, size)

	for attempt := 0; attempt < maxRetries; attempt++ {
		if attempt > 0 {
			seed = splitMix64(seed + 0x9e3779b97f4a7c15)
			if attempt%6 == 0 {
				totalSegments++
				segCountLen = (totalSegments - 2) * segLen
				arrayLen = totalSegments * segLen
				t2count = make([]uint32, arrayLen)
				t2hash = make([]uint64, arrayLen)
				alone = make([]uint32, 0, arrayLen)
			}
		}

		// Map unique strings to 64-bit hashes under seed, deduplicating 64-bit hashes.
		hashes := make([]uint64, 0, size)
		seenH := make(map[uint64]struct{}, size)
		for _, k := range uniqKeys {
			h := hashKey64(k, seed)
			if _, collision := seenH[h]; !collision {
				seenH[h] = struct{}{}
				hashes = append(hashes, h)
			}
		}

		clear(t2count)
		clear(t2hash)
		alone = alone[:0]
		revHash = revHash[:0]
		revSlot = revSlot[:0]

		for _, h := range hashes {
			h0, h1, h2, _ := fuseLocations(h, segCountLen, shift, segMask)
			t2count[h0]++
			t2hash[h0] ^= h
			t2count[h1]++
			t2hash[h1] ^= h
			t2count[h2]++
			t2hash[h2] ^= h
		}

		for idx := uint32(0); idx < arrayLen; idx++ {
			if t2count[idx] == 1 {
				alone = append(alone, idx)
			}
		}

		for len(alone) > 0 {
			v := alone[len(alone)-1]
			alone = alone[:len(alone)-1]
			if t2count[v] != 1 {
				continue
			}
			h := t2hash[v]
			revHash = append(revHash, h)
			revSlot = append(revSlot, v)

			h0, h1, h2, _ := fuseLocations(h, segCountLen, shift, segMask)
			for _, slot := range [3]uint32{h0, h1, h2} {
				t2count[slot]--
				t2hash[slot] ^= h
				if t2count[slot] == 1 {
					alone = append(alone, slot)
				}
			}
		}

		if len(revHash) != len(hashes) {
			continue
		}

		fp := make([]uint8, arrayLen)
		for i := len(revHash) - 1; i >= 0; i-- {
			h := revHash[i]
			v := revSlot[i]
			h0, h1, h2, fbyte := fuseLocations(h, segCountLen, shift, segMask)
			fp[v] = fbyte ^ fp[h0] ^ fp[h1] ^ fp[h2]
		}

		filter := &BinaryFuse8{
			Seed:               seed,
			KeyCount:           size,
			SegmentLength:      segLen,
			SegmentLengthShift: shift,
			SegmentLengthMask:  segMask,
			SegmentCountLength: segCountLen,
			Fingerprints:       fp,
		}
		filter.Checksum = filter.computeCRC()

		// Mandatory 100% positive verification across all input keys before publishing.
		allPositive := true
		for _, k := range uniqKeys {
			if !filter.MayContain(k) {
				allPositive = false
				break
			}
		}
		if allPositive {
			return filter, nil
		}
	}

	return newFallbackFilter(size), ErrFilterBuildFailed
}

func newFallbackFilter(size int) *BinaryFuse8 {
	f := &BinaryFuse8{
		KeyCount:        size,
		FallbackAllTrue: true,
	}
	f.Checksum = f.computeCRC()
	return f
}

// Verify checks the filter's structural bounds and CRC32 checksum.
func (f *BinaryFuse8) Verify() error {
	if f == nil {
		return fmt.Errorf("%w: nil filter", ErrFilterCorrupt)
	}
	if f.KeyCount < 0 {
		return fmt.Errorf("%w: negative key count", ErrFilterCorrupt)
	}
	if !f.FallbackAllTrue && f.KeyCount > 0 {
		if len(f.Fingerprints) == 0 || f.SegmentLength == 0 || f.SegmentCountLength == 0 {
			return fmt.Errorf("%w: invalid non-empty filter dimensions", ErrFilterCorrupt)
		}
		if f.SegmentLengthShift < 2 || f.SegmentLengthShift > 24 ||
			f.SegmentLength != (uint32(1)<<f.SegmentLengthShift) ||
			f.SegmentLengthMask != f.SegmentLength-1 {
			return fmt.Errorf("%w: inconsistent segment shift/mask invariants", ErrFilterCorrupt)
		}
		maxSlot := (((uint64(f.SegmentCountLength)-1)>>f.SegmentLengthShift + 2) * uint64(f.SegmentLength)) + uint64(f.SegmentLengthMask)
		if maxSlot >= uint64(len(f.Fingerprints)) {
			return fmt.Errorf("%w: fingerprint array shorter than addressable segment range", ErrFilterCorrupt)
		}
	}
	if f.computeCRC() != f.Checksum {
		return ErrFilterCorrupt
	}
	return nil
}

// ByteSize returns the fingerprint array size in bytes.
func (f *BinaryFuse8) ByteSize() int {
	if f == nil {
		return 0
	}
	return len(f.Fingerprints)
}

// MayContain returns false ONLY when key is provably absent from a verified filter.
// If the filter is nil, in fallback mode, or fails integrity checks, MayContain safely returns true
// so the caller proceeds to exact dictionary lookup.
func (f *BinaryFuse8) MayContain(key string) bool {
	if f == nil || f.FallbackAllTrue {
		return true
	}
	if f.KeyCount == 0 {
		return false
	}
	if len(f.Fingerprints) == 0 || f.SegmentLength == 0 || f.SegmentCountLength == 0 ||
		f.SegmentLengthShift < 2 || f.SegmentLengthShift > 24 ||
		f.SegmentLength != (uint32(1)<<f.SegmentLengthShift) ||
		f.SegmentLengthMask != f.SegmentLength-1 {
		return true
	}
	h := hashKey64(key, f.Seed)
	h0, h1, h2, fbyte := fuseLocations(h, f.SegmentCountLength, f.SegmentLengthShift, f.SegmentLengthMask)
	fpLen := uint64(len(f.Fingerprints))
	if uint64(h0) >= fpLen || uint64(h1) >= fpLen || uint64(h2) >= fpLen {
		return true
	}
	return fbyte == (f.Fingerprints[h0] ^ f.Fingerprints[h1] ^ f.Fingerprints[h2])
}

func (f *BinaryFuse8) computeCRC() uint32 {
	h := crc32.NewIEEE()
	var hdr [30]byte
	binary.LittleEndian.PutUint64(hdr[0:8], f.Seed)
	binary.LittleEndian.PutUint64(hdr[8:16], uint64(f.KeyCount))
	binary.LittleEndian.PutUint32(hdr[16:20], f.SegmentLength)
	hdr[20] = f.SegmentLengthShift
	binary.LittleEndian.PutUint32(hdr[21:25], f.SegmentCountLength)
	if f.FallbackAllTrue {
		hdr[25] = 1
	}
	binary.LittleEndian.PutUint32(hdr[26:30], f.SegmentLengthMask)
	_, _ = h.Write(hdr[:])
	_, _ = h.Write(f.Fingerprints)
	return h.Sum32()
}

func computeFuseSegmentShift(size int) uint8 {
	if size <= 1 {
		return 2 // segmentLength = 4
	}
	s := int(math.Floor(math.Log(float64(size))/math.Log(3.33) + 2.25))
	if s < 2 {
		s = 2
	}
	if s > 18 {
		s = 18
	}
	return uint8(s)
}

func computeFuseSizeFactor(size int) float64 {
	if size <= 2 {
		return 4.0
	}
	f := 0.875 + 0.25*math.Log(1000000.0)/math.Log(float64(size))
	if f < 1.125 {
		return 1.125
	}
	return f
}

func fuseLocations(h uint64, segCountLen uint32, shift uint8, mask uint32) (h0, h1, h2 uint32, fp uint8) {
	hi, _ := bits.Mul64(h, uint64(segCountLen))
	h0 = uint32(hi)
	seg := h0 >> shift

	hMix := splitMix64(h)
	h1 = ((seg + 1) << shift) | (uint32(hMix) & mask)
	h2 = ((seg + 2) << shift) | (uint32(hMix>>32) & mask)

	fpMix := splitMix64(hMix ^ 0xd6e8feb86659fd93)
	fp = uint8(fpMix ^ (fpMix >> 32))
	return
}

func hashKey64(s string, seed uint64) uint64 {
	// Seeded 64-bit FNV-1a followed by SplitMix64 avalanche finalizer.
	h := uint64(14695981039346656037) ^ splitMix64(seed)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return splitMix64(h ^ uint64(len(s)))
}

func splitMix64(z uint64) uint64 {
	z += 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}
