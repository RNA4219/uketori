package index

import (
	"fmt"
	"math"
	"math/bits"
	"sort"
)

// PostingCodecID identifies the physical representation chosen for a frozen segment's posting list.
type PostingCodecID uint8

const (
	CodecEmpty       PostingCodecID = 0
	CodecInlineSlice PostingCodecID = 1 // 1 <= n <= 16
	CodecEliasFano   PostingCodecID = 2 // 16 < n < U/8
	CodecDenseBitset PostingCodecID = 3 // n > 16 && n >= U/8
)

// String returns the human-readable codec name.
func (c PostingCodecID) String() string {
	switch c {
	case CodecEmpty:
		return "empty"
	case CodecInlineSlice:
		return "inline_slice"
	case CodecEliasFano:
		return "elias_fano"
	case CodecDenseBitset:
		return "dense_bitset"
	default:
		return "unknown"
	}
}

const (
	inlinePostingCutoff = 16
	// BlockMaxDocSize is the fixed document-ID partition size (128 docs = 2 uint64 bitset words)
	// used for Block-Max WAND / MaxScore upper-bound pruning.
	BlockMaxDocSize  = 128
	blockMaxDocShift = 7
)

// BlockImpactSummary stores exact unrounded per-field upper-bound statistics for a single
// 128-document segment block [128*b, 128*b + 127]. Storing exact uint32 MaxTF and exact uint32
// MinFieldLen avoids lossy 8-bit fieldnorm quantization underestimation bugs.
type BlockImpactSummary struct {
	Present     bool                   `json:"present"`
	MaxTF       [numBM25FFields]uint32 `json:"max_tf"`
	MinFieldLen [numBM25FFields]uint32 `json:"min_field_len"`
}

// PostingContainer is a hybrid monotone docID container automatically selecting between
// inline uint32 slices (n <= 16), Elias-Fano (16 < n < U/8), and dense 64-bit bitsets (n >= U/8),
// paired with 128-doc block impact summaries for dynamic Block-Max WAND / MaxScore pruning.
type PostingContainer struct {
	codec      PostingCodecID
	n          int
	universe   uint64
	inline     []uint32
	ef         *EliasFano
	bitset     []uint64
	blockStats []BlockImpactSummary
}

// SelectPostingCodec chooses the optimal container representation for n postings in [0, universe).
func SelectPostingCodec(n int, universe uint64) PostingCodecID {
	if n <= 0 || universe == 0 {
		return CodecEmpty
	}
	if n <= inlinePostingCutoff && universe <= uint64(math.MaxUint32)+1 {
		return CodecInlineSlice
	}
	if universe <= 8 {
		return CodecDenseBitset
	}
	denseThreshold := universe >> 3
	if (universe & 7) != 0 {
		denseThreshold++
	}
	if universe <= uint64(math.MaxInt32) && uint64(n) >= denseThreshold {
		return CodecDenseBitset
	}
	return CodecEliasFano
}

// BuildPostingContainer encodes sorted strictly increasing docIDs in [0, universe) using the
// adaptive hybrid container policy alongside exact 128-doc block impact summaries.
func BuildPostingContainer(docIDs []uint64, universe uint64, docs []indexedDoc, term string) (*PostingContainer, error) {
	n := len(docIDs)
	if n == 0 {
		return &PostingContainer{
			codec:    CodecEmpty,
			n:        0,
			universe: universe,
		}, nil
	}
	if universe == 0 {
		return nil, ErrOutOfUniverse
	}
	for i, id := range docIDs {
		if i > 0 && id <= docIDs[i-1] {
			return nil, fmt.Errorf("%w: docIDs[%d]=%d <= docIDs[%d]=%d", ErrNotMonotone, i, id, i-1, docIDs[i-1])
		}
		if universe < math.MaxUint64 && id >= universe {
			return nil, fmt.Errorf("%w: docID %d >= universe %d", ErrOutOfUniverse, id, universe)
		}
	}

	codec := SelectPostingCodec(n, universe)
	pc := &PostingContainer{
		codec:    codec,
		n:        n,
		universe: universe,
	}

	if len(docs) > 0 && universe <= uint64(len(docs)) {
		numBlocks := int(((universe - 1) >> blockMaxDocShift) + 1)
		blocks := make([]BlockImpactSummary, numBlocks)
		for _, id := range docIDs {
			bIdx := int(id >> blockMaxDocShift)
			bs := &blocks[bIdx]
			d := &docs[id]
			if !bs.Present {
				bs.Present = true
				for k := 0; k < numBM25FFields; k++ {
					bs.MinFieldLen[k] = ^uint32(0)
				}
			}
			for k := 0; k < numBM25FFields; k++ {
				if d.fieldTF[k] == nil {
					continue
				}
				tf := d.fieldTF[k][term]
				if tf <= 0 {
					continue
				}
				if uint32(tf) > bs.MaxTF[k] {
					bs.MaxTF[k] = uint32(tf)
				}
				if uint32(d.fieldLens[k]) < bs.MinFieldLen[k] {
					bs.MinFieldLen[k] = uint32(d.fieldLens[k])
				}
			}
		}
		pc.blockStats = blocks
	}

	switch codec {
	case CodecInlineSlice:
		inl := make([]uint32, n)
		for i, id := range docIDs {
			inl[i] = uint32(id)
		}
		pc.inline = inl

	case CodecEliasFano:
		ef, err := EncodeEliasFano(docIDs, universe)
		if err != nil {
			return nil, err
		}
		pc.ef = ef

	case CodecDenseBitset:
		wordCount := int((universe + 63) >> 6)
		words := make([]uint64, wordCount)
		for _, id := range docIDs {
			words[id>>6] |= uint64(1) << (id & 63)
		}
		pc.bitset = words
	}

	return pc, nil
}

// Codec returns the chosen physical posting codec ID.
func (p *PostingContainer) Codec() PostingCodecID {
	if p == nil {
		return CodecEmpty
	}
	return p.codec
}

// Len returns the number of postings stored in the container.
func (p *PostingContainer) Len() int {
	if p == nil {
		return 0
	}
	return p.n
}

// ByteSize returns the encoded posting payload size in bytes (excluding transient runtime cursors).
func (p *PostingContainer) ByteSize() int {
	if p == nil {
		return 0
	}
	switch p.codec {
	case CodecInlineSlice:
		return 4 * len(p.inline)
	case CodecEliasFano:
		return p.ef.ByteSize()
	case CodecDenseBitset:
		return 8 * len(p.bitset)
	default:
		return 0
	}
}

// BlockMetadataBytes returns the memory footprint of the 128-doc Block-Max impact directory.
func (p *PostingContainer) BlockMetadataBytes() int {
	if p == nil {
		return 0
	}
	return len(p.blockStats) * 36
}

// Decode materializes all docIDs in ascending order.
func (p *PostingContainer) Decode() []uint64 {
	if p == nil || p.n == 0 {
		return nil
	}
	switch p.codec {
	case CodecInlineSlice:
		out := make([]uint64, len(p.inline))
		for i, v := range p.inline {
			out[i] = uint64(v)
		}
		return out
	case CodecEliasFano:
		return p.ef.Decode()
	case CodecDenseBitset:
		out := make([]uint64, 0, p.n)
		for wIdx, w := range p.bitset {
			base := uint64(wIdx) << 6
			for w != 0 {
				tz := uint64(bits.TrailingZeros64(w))
				out = append(out, base+tz)
				w &= w - 1
			}
		}
		return out
	default:
		return nil
	}
}

// Contains performs membership check for docID.
func (p *PostingContainer) Contains(docID uint64) bool {
	if p == nil || p.n == 0 || docID >= p.universe {
		return false
	}
	switch p.codec {
	case CodecDenseBitset:
		wIdx := int(docID >> 6)
		if wIdx >= len(p.bitset) {
			return false
		}
		return (p.bitset[wIdx]>>(docID&63))&1 == 1
	default:
		v, ok := p.NextGEQ(docID)
		return ok && v == docID
	}
}

// NextGEQ returns the smallest docID >= target in the container, or (0, false) if none exists.
func (p *PostingContainer) NextGEQ(target uint64) (uint64, bool) {
	if p == nil || p.n == 0 || target >= p.universe {
		return 0, false
	}
	switch p.codec {
	case CodecInlineSlice:
		if target > math.MaxUint32 {
			return 0, false
		}
		t32 := uint32(target)
		idx := sort.Search(len(p.inline), func(i int) bool {
			return p.inline[i] >= t32
		})
		if idx >= len(p.inline) {
			return 0, false
		}
		return uint64(p.inline[idx]), true

	case CodecEliasFano:
		v, _, ok := p.ef.NextGEQ(target)
		return v, ok

	case CodecDenseBitset:
		wIdx := int(target >> 6)
		if wIdx >= len(p.bitset) {
			return 0, false
		}
		bOff := target & 63
		w := p.bitset[wIdx] & (^uint64(0) << bOff)
		for {
			if w != 0 {
				cand := (uint64(wIdx) << 6) + uint64(bits.TrailingZeros64(w))
				if cand >= p.universe {
					return 0, false
				}
				return cand, true
			}
			wIdx++
			if wIdx >= len(p.bitset) {
				return 0, false
			}
			w = p.bitset[wIdx]
		}

	default:
		return 0, false
	}
}

// CountVisible computes the exact visible document frequency within this segment given a
// segment-local visible document bitmask visMask (1 bit per segment docID).
func (p *PostingContainer) CountVisible(visMask []uint64, visCount int) int {
	if p == nil || p.n == 0 || visCount == 0 {
		return 0
	}
	switch p.codec {
	case CodecInlineSlice:
		cnt := 0
		for _, id := range p.inline {
			wIdx := int(id >> 6)
			if wIdx < len(visMask) && (visMask[wIdx]>>(id&63))&1 == 1 {
				cnt++
			}
		}
		return cnt

	case CodecDenseBitset:
		limit := len(p.bitset)
		if len(visMask) < limit {
			limit = len(visMask)
		}
		cnt := 0
		for i := 0; i < limit; i++ {
			cnt += bits.OnesCount64(p.bitset[i] & visMask[i])
		}
		return cnt

	case CodecEliasFano:
		// If visible set is much sparser than postings, leapfrog via NextGEQ; else scan EF bitvector.
		cnt := 0
		if visCount*4 < p.n {
			for wIdx, vw := range visMask {
				base := uint64(wIdx) << 6
				for vw != 0 {
					tz := uint64(bits.TrailingZeros64(vw))
					docID := base + tz
					got, _, ok := p.ef.NextGEQ(docID)
					if !ok {
						return cnt
					}
					if got == docID {
						cnt++
						vw &= vw - 1
					} else {
						// Clear all bits strictly below got inside current word or jump ahead.
						if (got >> 6) > uint64(wIdx) {
							break
						}
						vw &= ^uint64(0) << (got & 63)
					}
				}
			}
			return cnt
		}
		idx := 0
		for wIdx, hw := range p.ef.highWords {
			basePos := uint64(wIdx) << 6
			for hw != 0 {
				tz := uint64(bits.TrailingZeros64(hw))
				pos := basePos + tz
				if pos >= p.ef.highBitLen || idx >= p.ef.n {
					break
				}
				docID := ((pos - uint64(idx)) << p.ef.lowWidth) | p.ef.getLow(idx)
				if uint64(len(visMask)) > (docID>>6) && (visMask[docID>>6]>>(docID&63))&1 == 1 {
					cnt++
				}
				idx++
				hw &= hw - 1
			}
		}
		return cnt

	default:
		return 0
	}
}

// NextVisibleFrom returns the smallest docID >= target that is both in the posting list and set in visMask.
func (p *PostingContainer) NextVisibleFrom(target uint64, visMask []uint64) (uint64, bool) {
	if p == nil || p.n == 0 || target >= p.universe {
		return 0, false
	}
	if p.codec == CodecDenseBitset {
		wIdx := int(target >> 6)
		if wIdx >= len(p.bitset) || wIdx >= len(visMask) {
			return 0, false
		}
		w := (p.bitset[wIdx] & visMask[wIdx]) & (^uint64(0) << (target & 63))
		for {
			if w != 0 {
				cand := (uint64(wIdx) << 6) + uint64(bits.TrailingZeros64(w))
				if cand >= p.universe {
					return 0, false
				}
				return cand, true
			}
			wIdx++
			if wIdx >= len(p.bitset) || wIdx >= len(visMask) {
				return 0, false
			}
			w = p.bitset[wIdx] & visMask[wIdx]
		}
	}

	cur := target
	for cur < p.universe {
		cand, ok := p.NextGEQ(cur)
		if !ok {
			return 0, false
		}
		if uint64(len(visMask)) > (cand>>6) && (visMask[cand>>6]>>(cand&63))&1 == 1 {
			return cand, true
		}
		if cand == math.MaxUint64 {
			return 0, false
		}
		// Advance cur to the next set bit in visMask >= cand+1!
		nextVis, hasVis := nextSetBit(visMask, cand+1, p.universe)
		if !hasVis {
			return 0, false
		}
		cur = nextVis
	}
	return 0, false
}

func nextSetBit(mask []uint64, from uint64, limit uint64) (uint64, bool) {
	if from >= limit {
		return 0, false
	}
	wIdx := int(from >> 6)
	if wIdx >= len(mask) {
		return 0, false
	}
	w := mask[wIdx] & (^uint64(0) << (from & 63))
	for {
		if w != 0 {
			cand := (uint64(wIdx) << 6) + uint64(bits.TrailingZeros64(w))
			if cand >= limit {
				return 0, false
			}
			return cand, true
		}
		wIdx++
		if wIdx >= len(mask) {
			return 0, false
		}
		w = mask[wIdx]
	}
}
