package index

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
)

var (
	// ErrNotMonotone indicates input sequence to Elias-Fano was not monotone non-decreasing.
	ErrNotMonotone = errors.New("index: Elias-Fano input sequence is not monotone")
	// ErrOutOfUniverse indicates an element exceeded the declared universe bound.
	ErrOutOfUniverse = errors.New("index: Elias-Fano value exceeds universe bound")
)

const efSelectQuantum = 256

// EliasFano is a compact quasi-succinct monotone integer sequence representation
// supporting O(1) random access via select1 and fast NextGEQ skipping via select0.
type EliasFano struct {
	n              int
	universe       uint64
	lowWidth       uint8
	highBitLen     uint64
	totalZeros     uint64
	maxVal         uint64
	lowWords       []uint64
	highWords      []uint64
	select1Samples []uint64
	select0Samples []uint64
}

// EncodeEliasFano encodes a monotone non-decreasing slice xs where every value is < universe
// (or <= math.MaxUint64 when universe == math.MaxUint64).
func EncodeEliasFano(xs []uint64, universe uint64) (*EliasFano, error) {
	if universe == 0 {
		return nil, ErrOutOfUniverse
	}
	n := len(xs)
	if n == 0 {
		return &EliasFano{
			n:        0,
			universe: universe,
		}, nil
	}

	for i, x := range xs {
		if i > 0 && x < xs[i-1] {
			return nil, fmt.Errorf("%w: xs[%d]=%d < xs[%d]=%d", ErrNotMonotone, i, x, i-1, xs[i-1])
		}
		if universe < math.MaxUint64 && x >= universe {
			return nil, fmt.Errorf("%w: value %d >= universe %d", ErrOutOfUniverse, x, universe)
		}
	}

	var l uint8
	if q := universe / uint64(n); q > 1 {
		l = uint8(bits.Len64(q) - 1)
		if l > 63 {
			l = 63
		}
	}

	maxElem := xs[n-1]
	upperBoundElem := universe - 1
	if maxElem > upperBoundElem {
		upperBoundElem = maxElem
	}
	maxUpper := upperBoundElem >> l
	highBitLen := maxUpper + uint64(n) + 1
	highWordCount := int((highBitLen + 63) / 64)
	highWords := make([]uint64, highWordCount)

	lowTotalBits := uint64(n) * uint64(l)
	lowWordCount := int((lowTotalBits + 63) / 64)
	var lowWords []uint64
	if lowWordCount > 0 {
		lowWords = make([]uint64, lowWordCount)
	}

	lowMask := (uint64(1) << l) - 1
	for i, x := range xs {
		if l > 0 {
			lowVal := x & lowMask
			bitOff := uint64(i) * uint64(l)
			wIdx := bitOff >> 6
			bIdx := bitOff & 63
			lowWords[wIdx] |= lowVal << bIdx
			if bIdx+uint64(l) > 64 {
				lowWords[wIdx+1] |= lowVal >> (64 - bIdx)
			}
		}
		highPos := (x >> l) + uint64(i)
		highWords[highPos>>6] |= uint64(1) << (highPos & 63)
	}

	// Build select1 and select0 sample directories every efSelectQuantum bits.
	totalZeros := highBitLen - uint64(n)
	s1Cap := (n + efSelectQuantum - 1) / efSelectQuantum
	s0Cap := int((totalZeros + efSelectQuantum - 1) / efSelectQuantum)
	s1Samples := make([]uint64, 0, s1Cap)
	s0Samples := make([]uint64, 0, s0Cap)

	onesSeen := 0
	zerosSeen := uint64(0)
	for pos := uint64(0); pos < highBitLen; pos++ {
		isOne := (highWords[pos>>6]>>(pos&63))&1 == 1
		if isOne {
			if onesSeen%efSelectQuantum == 0 {
				s1Samples = append(s1Samples, pos)
			}
			onesSeen++
		} else {
			if zerosSeen%efSelectQuantum == 0 {
				s0Samples = append(s0Samples, pos)
			}
			zerosSeen++
		}
	}

	return &EliasFano{
		n:              n,
		universe:       universe,
		lowWidth:       l,
		highBitLen:     highBitLen,
		totalZeros:     totalZeros,
		maxVal:         maxElem,
		lowWords:       lowWords,
		highWords:      highWords,
		select1Samples: s1Samples,
		select0Samples: s0Samples,
	}, nil
}

// Len returns the number of encoded integers.
func (ef *EliasFano) Len() int {
	if ef == nil {
		return 0
	}
	return ef.n
}

// Universe returns the universe bound specified at encoding time.
func (ef *EliasFano) Universe() uint64 {
	if ef == nil {
		return 0
	}
	return ef.universe
}

// ByteSize returns the in-memory footprint in bytes of the bitvectors and select directories.
func (ef *EliasFano) ByteSize() int {
	if ef == nil {
		return 0
	}
	return 8 * (len(ef.lowWords) + len(ef.highWords) + len(ef.select1Samples) + len(ef.select0Samples))
}

// Get returns the i-th integer (0 <= i < Len()) in O(1) using the select1 index.
func (ef *EliasFano) Get(i int) uint64 {
	if ef == nil || i < 0 || i >= ef.n {
		panic("index: EliasFano.Get index out of range")
	}
	p := ef.select1(i)
	if p < uint64(i) {
		panic("index: corrupt EliasFano high bitvector")
	}
	high := p - uint64(i)
	var highShifted uint64
	if ef.lowWidth < 64 {
		highShifted = high << ef.lowWidth
	}
	return highShifted | ef.getLow(i)
}

// Decode unpacks the complete monotone sequence into a slice.
func (ef *EliasFano) Decode() []uint64 {
	if ef == nil || ef.n == 0 {
		return nil
	}
	out := make([]uint64, ef.n)
	idx := 0
	for wIdx, w := range ef.highWords {
		basePos := uint64(wIdx) << 6
		for w != 0 {
			tz := uint64(bits.TrailingZeros64(w))
			pos := basePos + tz
			if pos >= ef.highBitLen || idx >= ef.n {
				break
			}
			high := pos - uint64(idx)
			out[idx] = (high << ef.lowWidth) | ef.getLow(idx)
			idx++
			w &= w - 1
		}
	}
	return out
}

// NextGEQ returns the smallest value >= target together with its index (val, idx, true),
// or (0, Len(), false) if all elements are strictly less than target.
func (ef *EliasFano) NextGEQ(target uint64) (val uint64, idx int, ok bool) {
	if ef == nil {
		return 0, 0, false
	}
	if ef.n == 0 || target > ef.maxVal || ef.lowWidth >= 64 {
		return 0, ef.n, false
	}
	if target == 0 {
		return ef.Get(0), 0, true
	}

	targetHigh := target >> ef.lowWidth
	var startPos uint64
	var i int
	currHigh := targetHigh

	if targetHigh > 0 {
		if targetHigh-1 >= ef.totalZeros {
			return 0, ef.n, false
		}
		zPos := ef.select0(targetHigh - 1)
		if zPos < targetHigh-1 {
			return 0, ef.n, false
		}
		onesBefore := zPos - (targetHigh - 1)
		if onesBefore >= uint64(ef.n) {
			return 0, ef.n, false
		}
		i = int(onesBefore)
		startPos = zPos + 1
	}

	for pos := startPos; pos < ef.highBitLen && i < ef.n; pos++ {
		wIdx := pos >> 6
		if wIdx >= uint64(len(ef.highWords)) {
			break
		}
		isOne := (ef.highWords[wIdx]>>(pos&63))&1 == 1
		if !isOne {
			currHigh++
			continue
		}
		if ef.lowWidth > 0 && currHigh >= (uint64(1)<<(64-ef.lowWidth)) {
			return 0, ef.n, false
		}
		v := (currHigh << ef.lowWidth) | ef.getLow(i)
		if v >= target {
			return v, i, true
		}
		i++
	}
	return 0, ef.n, false
}

func (ef *EliasFano) getLow(i int) uint64 {
	if ef.lowWidth == 0 || ef.lowWidth >= 64 {
		return 0
	}
	bitOff := uint64(i) * uint64(ef.lowWidth)
	wIdx := bitOff >> 6
	if wIdx >= uint64(len(ef.lowWords)) {
		return 0
	}
	bIdx := bitOff & 63
	mask := (uint64(1) << ef.lowWidth) - 1
	val := ef.lowWords[wIdx] >> bIdx
	if bIdx+uint64(ef.lowWidth) > 64 && wIdx+1 < uint64(len(ef.lowWords)) {
		val |= ef.lowWords[wIdx+1] << (64 - bIdx)
	}
	return val & mask
}

func (ef *EliasFano) select1(rank int) uint64 {
	sampleIdx := rank / efSelectQuantum
	if sampleIdx < 0 || sampleIdx >= len(ef.select1Samples) {
		return ef.highBitLen
	}
	rem := rank % efSelectQuantum
	startPos := ef.select1Samples[sampleIdx]
	if rem == 0 {
		return startPos
	}

	wIdx := int(startPos >> 6)
	if wIdx >= len(ef.highWords) {
		return ef.highBitLen
	}
	bIdx := startPos & 63
	w := ef.highWords[wIdx] & (^uint64(0) << bIdx)

	for {
		ones := bits.OnesCount64(w)
		if rem < ones {
			for rem > 0 {
				w &= w - 1
				rem--
			}
			return (uint64(wIdx) << 6) + uint64(bits.TrailingZeros64(w))
		}
		rem -= ones
		wIdx++
		if wIdx >= len(ef.highWords) {
			return ef.highBitLen
		}
		w = ef.highWords[wIdx]
	}
}

func (ef *EliasFano) select0(rank uint64) uint64 {
	sampleIdx := rank / efSelectQuantum
	if sampleIdx >= uint64(len(ef.select0Samples)) {
		return ef.highBitLen
	}
	rem := int(rank % efSelectQuantum)
	startPos := ef.select0Samples[int(sampleIdx)]
	if rem == 0 {
		return startPos
	}

	wIdx := int(startPos >> 6)
	if wIdx >= len(ef.highWords) {
		return ef.highBitLen
	}
	bIdx := startPos & 63
	inv := (^ef.highWords[wIdx]) & (^uint64(0) << bIdx)

	for {
		// Mask out any bits beyond highBitLen in the final word.
		wordBase := uint64(wIdx) << 6
		if wordBase >= ef.highBitLen {
			return ef.highBitLen
		}
		if wordBase+64 > ef.highBitLen {
			validBits := ef.highBitLen - wordBase
			inv &= (uint64(1) << validBits) - 1
		}
		zeros := bits.OnesCount64(inv)
		if rem < zeros {
			for rem > 0 {
				inv &= inv - 1
				rem--
			}
			return wordBase + uint64(bits.TrailingZeros64(inv))
		}
		rem -= zeros
		wIdx++
		if wIdx >= len(ef.highWords) {
			return ef.highBitLen
		}
		inv = ^ef.highWords[wIdx]
	}
}
