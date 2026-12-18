package render

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"
)

var (
	// ErrInvalidRenderUTF8 indicates non-UTF-8 input was passed to a tokenizer or renderer.
	ErrInvalidRenderUTF8 = errors.New("render: invalid UTF-8 input")
	// ErrTokenizerUnavailable indicates an external tokenizer endpoint failed or timed out.
	ErrTokenizerUnavailable = errors.New("render: external tokenizer unavailable")
)

// TokenizerCapabilities explicitly declares whether a tokenizer produces exact model token IDs,
// a heuristic byte estimate (L0_ESTIMATED), or a strict offline 1-byte=1-token upper bound.
type TokenizerCapabilities struct {
	ID                   string `json:"id"`
	ExactModelTokens     bool   `json:"exact_model_tokens"`
	ConservativeEstimate bool   `json:"conservative_estimate"`
	StrictUpperBound     bool   `json:"strict_upper_bound"`
	SupportsByteSpans    bool   `json:"supports_byte_spans"`
	Available            bool   `json:"available"`
}

// IsExact reports whether this tokenizer produces exact target-model token IDs (L1_TOKENIZED).
func (c TokenizerCapabilities) IsExact() bool {
	return c.ExactModelTokens && c.Available
}

// Tokenization holds the full-string token sequence, byte-to-token spans, and domain-separated digest.
type Tokenization struct {
	TokenizerID         string   `json:"tokenizer_id"`
	IDs                 []uint32 `json:"ids"`
	ByteSpans           [][2]int `json:"byte_spans"`
	CompleteTokenDigest string   `json:"complete_token_digest"`
}

// Count returns the number of tokens in the tokenized full payload.
func (t Tokenization) Count() int {
	return len(t.IDs)
}

// Tokenizer tokenizes a complete prompt string as a single unit (never by summing separate segments).
type Tokenizer interface {
	Capabilities() TokenizerCapabilities
	Tokenize(text string) (Tokenization, error)
}

// ComputeTokenDigest computes digest (4): domain-separated SHA-256 over tokenizer ID and exact token IDs.
func ComputeTokenDigest(tokenizerID string, ids []uint32) string {
	h := sha256.New()
	h.Write([]byte("uketori:tokens:v1\x00"))
	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], uint32(len(tokenizerID)))
	h.Write(lenBuf[:])
	h.Write([]byte(tokenizerID))
	binary.LittleEndian.PutUint32(lenBuf[:], uint32(len(ids)))
	h.Write(lenBuf[:])
	for _, id := range ids {
		binary.LittleEndian.PutUint32(lenBuf[:], id)
		h.Write(lenBuf[:])
	}
	sum := h.Sum(nil)
	return hex.EncodeToString(sum)
}

// ByteEstimator is a zero-dependency deterministic heuristic token estimator (Assurance L0_ESTIMATED)
// implementing count = ceil(ascii/3) + ceil(1.15 * non_ascii).
// Note: Because dense ASCII punctuation/identifiers can tokenize near 1 token/byte in some BPE vocabularies,
// ByteEstimator reports IsExact()==false and StrictUpperBound==false; use StrictByteUpperBoundTokenizer
// when an unconditional offline byte-fallback upper bound is required.
type ByteEstimator struct {
	id string
}

// NewByteEstimator creates the default conservative local byte estimator.
func NewByteEstimator() *ByteEstimator {
	return &ByteEstimator{id: "uketori-byte-estimator-v1"}
}

// Capabilities reports conservative estimator capabilities (never claiming exact model BPE parity).
func (b *ByteEstimator) Capabilities() TokenizerCapabilities {
	id := "uketori-byte-estimator-v1"
	if b != nil && b.id != "" {
		id = b.id
	}
	return TokenizerCapabilities{
		ID:                   id,
		ExactModelTokens:     false,
		ConservativeEstimate: true,
		SupportsByteSpans:    true,
		Available:            true,
	}
}

// EstimateCount returns ceil(ascii/3) + ceil(1.15 * non_ascii).
func EstimateCount(text string) int {
	if len(text) == 0 {
		return 0
	}
	ascii := 0
	nonASCII := 0
	for i := 0; i < len(text); i++ {
		if text[i] < 0x80 {
			ascii++
		} else {
			nonASCII++
		}
	}
	cASCII := int(math.Ceil(float64(ascii) / 3.0))
	cNon := int(math.Ceil(1.15 * float64(nonASCII)))
	return cASCII + cNon
}

// Tokenize partitions the full string deterministically into EstimateCount(text) token spans
// and derives context-sensitive synthetic token IDs covering every byte of text.
func (b *ByteEstimator) Tokenize(text string) (Tokenization, error) {
	if !utf8.ValidString(text) {
		return Tokenization{}, ErrInvalidRenderUTF8
	}
	caps := b.Capabilities()
	if len(text) == 0 {
		return Tokenization{
			TokenizerID:         caps.ID,
			CompleteTokenDigest: ComputeTokenDigest(caps.ID, nil),
		}, nil
	}

	target := EstimateCount(text)
	nBytes := len(text)
	cumWeight := make([]float64, nBytes+1)
	for i := 0; i < nBytes; i++ {
		w := 1.0 / 3.0
		if text[i] >= 0x80 {
			w = 1.15
		}
		cumWeight[i+1] = cumWeight[i] + w
	}
	totalW := cumWeight[nBytes]

	ids := make([]uint32, target)
	spans := make([][2]int, target)

	byteCursor := 0
	for t := 0; t < target; t++ {
		wStart := (float64(t) / float64(target)) * totalW
		wEnd := (float64(t+1) / float64(target)) * totalW

		for byteCursor+1 < nBytes && cumWeight[byteCursor+1] <= wStart {
			byteCursor++
		}
		startB := byteCursor
		endB := startB + 1
		for endB < nBytes && cumWeight[endB] < wEnd {
			endB++
		}
		if t == target-1 {
			endB = nBytes
		}
		spans[t] = [2]int{startB, endB}

		h := fnv.New32a()
		var ordBuf [4]byte
		// Include sub-byte ordinal when a high-weight non-ASCII byte produces >1 conservative token.
		binary.LittleEndian.PutUint32(ordBuf[:], uint32(t-startB))
		_, _ = h.Write(ordBuf[:])
		_, _ = h.Write([]byte(text[startB:endB]))
		ids[t] = h.Sum32()
	}

	return Tokenization{
		TokenizerID:         caps.ID,
		IDs:                 ids,
		ByteSpans:           spans,
		CompleteTokenDigest: ComputeTokenDigest(caps.ID, ids),
	}, nil
}

// MergePairTokenizer is a deterministic greedy multi-byte BPE-style tokenizer for testing
// cross-boundary merges where tokenize(A)+tokenize(B) != tokenize(A+B).
type MergePairTokenizer struct {
	id     string
	merges []string
}

// NewMergePairTokenizer creates a deterministic greedy longest-match vocabulary tokenizer.
func NewMergePairTokenizer(id string, merges []string) *MergePairTokenizer {
	if id == "" {
		id = "uketori-merge-pair-v1"
	}
	cp := append([]string(nil), merges...)
	return &MergePairTokenizer{id: id, merges: cp}
}

// Capabilities reports exact deterministic merge-table capabilities.
func (m *MergePairTokenizer) Capabilities() TokenizerCapabilities {
	return TokenizerCapabilities{
		ID:                   m.id,
		ExactModelTokens:     true,
		ConservativeEstimate: false,
		SupportsByteSpans:    true,
		Available:            true,
	}
}

// Tokenize greedily matches configured multi-byte merge pieces before single-byte fallback.
func (m *MergePairTokenizer) Tokenize(text string) (Tokenization, error) {
	if !utf8.ValidString(text) {
		return Tokenization{}, ErrInvalidRenderUTF8
	}
	var ids []uint32
	var spans [][2]int

	i := 0
	for i < len(text) {
		bestLen := 1
		bestVocabIdx := int(text[i]) + 1
		for mIdx, piece := range m.merges {
			if len(piece) > bestLen && strings.HasPrefix(text[i:], piece) {
				bestLen = len(piece)
				bestVocabIdx = 257 + mIdx
			}
		}
		ids = append(ids, uint32(bestVocabIdx))
		spans = append(spans, [2]int{i, i + bestLen})
		i += bestLen
	}

	return Tokenization{
		TokenizerID:         m.id,
		IDs:                 ids,
		ByteSpans:           spans,
		CompleteTokenDigest: ComputeTokenDigest(m.id, ids),
	}, nil
}

// LlamaCppTokenizer is an optional HTTP client for llama.cpp's POST /tokenize endpoint.
type LlamaCppTokenizer struct {
	BaseURL      string
	TokenizerID  string
	AddSpecial   bool
	ParseSpecial bool
	Timeout      time.Duration
	Client       *http.Client
}

// NewLlamaCppTokenizer configures an optional HTTP tokenizer targeting a llama-server instance.
func NewLlamaCppTokenizer(baseURL, tokenizerID string, timeout time.Duration) *LlamaCppTokenizer {
	if timeout <= 0 {
		timeout = 2 * time.Second
	}
	if tokenizerID == "" {
		tokenizerID = "llamacpp-http-v1"
	}
	return &LlamaCppTokenizer{
		BaseURL:      strings.TrimRight(baseURL, "/"),
		TokenizerID:  tokenizerID,
		AddSpecial:   false,
		ParseSpecial: true,
		Timeout:      timeout,
		Client:       &http.Client{Timeout: timeout},
	}
}

// Capabilities probes POST /tokenize with an empty payload to report live availability truthfully.
func (l *LlamaCppTokenizer) Capabilities() TokenizerCapabilities {
	caps := TokenizerCapabilities{
		ID:                   l.TokenizerID,
		ExactModelTokens:     true,
		ConservativeEstimate: false,
	}
	if l == nil || l.BaseURL == "" {
		return caps
	}
	ctx, cancel := context.WithTimeout(context.Background(), l.effectiveTimeout())
	defer cancel()
	res, err := l.tokenizeWithContext(ctx, "ok")
	if err != nil {
		caps.Available = false
		return caps
	}
	caps.Available = true
	caps.SupportsByteSpans = len(res.ByteSpans) == len(res.IDs)
	return caps
}

// Tokenize calls POST /tokenize on the configured llama.cpp server.
func (l *LlamaCppTokenizer) Tokenize(text string) (Tokenization, error) {
	if !utf8.ValidString(text) {
		return Tokenization{}, ErrInvalidRenderUTF8
	}
	if l == nil || l.BaseURL == "" {
		return Tokenization{}, fmt.Errorf("%w: empty base URL", ErrTokenizerUnavailable)
	}
	ctx, cancel := context.WithTimeout(context.Background(), l.effectiveTimeout())
	defer cancel()
	return l.tokenizeWithContext(ctx, text)
}

func (l *LlamaCppTokenizer) effectiveTimeout() time.Duration {
	if l.Timeout > 0 {
		return l.Timeout
	}
	return 2 * time.Second
}

func (l *LlamaCppTokenizer) tokenizeWithContext(ctx context.Context, text string) (Tokenization, error) {
	reqBody, err := json.Marshal(map[string]any{
		"content":       text,
		"add_special":   l.AddSpecial,
		"parse_special": l.ParseSpecial,
		"with_pieces":   true,
	})
	if err != nil {
		return Tokenization{}, err
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, l.BaseURL+"/tokenize", bytes.NewReader(reqBody))
	if err != nil {
		return Tokenization{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	client := l.Client
	if client == nil {
		client = &http.Client{Timeout: l.effectiveTimeout()}
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		return Tokenization{}, fmt.Errorf("%w: %v", ErrTokenizerUnavailable, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return Tokenization{}, fmt.Errorf("%w: HTTP %d", ErrTokenizerUnavailable, resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 16*1024*1024))
	if err != nil {
		return Tokenization{}, fmt.Errorf("%w: %v", ErrTokenizerUnavailable, err)
	}

	var envelope struct {
		Tokens []json.RawMessage `json:"tokens"`
	}
	if err := json.Unmarshal(body, &envelope); err != nil {
		return Tokenization{}, fmt.Errorf("%w: invalid response JSON: %v", ErrTokenizerUnavailable, err)
	}

	ids := make([]uint32, 0, len(envelope.Tokens))
	spans := make([][2]int, 0, len(envelope.Tokens))
	cursor := 0
	allPiecesMatched := true

	for _, rawTok := range envelope.Tokens {
		var plainID uint32
		if err := json.Unmarshal(rawTok, &plainID); err == nil {
			ids = append(ids, plainID)
			allPiecesMatched = false
			continue
		}

		var obj struct {
			ID    uint32          `json:"id"`
			Piece json.RawMessage `json:"piece"`
		}
		if err := json.Unmarshal(rawTok, &obj); err != nil {
			return Tokenization{}, fmt.Errorf("%w: malformed token entry", ErrTokenizerUnavailable)
		}
		ids = append(ids, obj.ID)

		pieceBytes, ok := decodeLlamaPiece(obj.Piece)
		if !ok {
			allPiecesMatched = false
			continue
		}
		if len(pieceBytes) == 0 {
			pos := cursor
			if pos >= len(text) && len(text) > 0 {
				pos = len(text) - 1
			}
			spans = append(spans, [2]int{pos, pos})
			continue
		}
		if cursor+len(pieceBytes) <= len(text) && text[cursor:cursor+len(pieceBytes)] == string(pieceBytes) {
			spans = append(spans, [2]int{cursor, cursor + len(pieceBytes)})
			cursor += len(pieceBytes)
		} else if idx := strings.Index(text[cursor:], string(pieceBytes)); idx >= 0 {
			start := cursor + idx
			spans = append(spans, [2]int{start, start + len(pieceBytes)})
			cursor = start + len(pieceBytes)
		} else {
			allPiecesMatched = false
		}
	}

	// If server omitted with_pieces (plain integer array), assign conservative proportional spans over text.
	if (!allPiecesMatched || len(spans) != len(ids)) && len(ids) > 0 && len(text) > 0 {
		spans = proportionalByteSpans(len(text), len(ids))
	}

	return Tokenization{
		TokenizerID:         l.TokenizerID,
		IDs:                 ids,
		ByteSpans:           spans,
		CompleteTokenDigest: ComputeTokenDigest(l.TokenizerID, ids),
	}, nil
}

func decodeLlamaPiece(raw json.RawMessage) ([]byte, bool) {
	if len(raw) == 0 {
		return nil, false
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return []byte(s), true
	}
	var arr []int
	if err := json.Unmarshal(raw, &arr); err == nil {
		out := make([]byte, len(arr))
		for i, v := range arr {
			if v < 0 || v > 255 {
				return nil, false
			}
			out[i] = byte(v)
		}
		return out, true
	}
	return nil, false
}

func proportionalByteSpans(textLen, tokenCount int) [][2]int {
	spans := make([][2]int, tokenCount)
	for i := 0; i < tokenCount; i++ {
		s := (i * textLen) / tokenCount
		e := ((i + 1) * textLen) / tokenCount
		if e <= s {
			if s < textLen {
				e = s + 1
			} else {
				s = textLen - 1
				e = textLen
			}
		}
		spans[i] = [2]int{s, e}
	}
	return spans
}

// StrictByteUpperBoundTokenizer enforces a strict offline byte-level upper bound (1 UTF-8 byte = 1 token
// plus FixedSpecialOverhead framing tokens) for fail-closed offline budgeting without an external BPE server.
type StrictByteUpperBoundTokenizer struct {
	id                   string
	FixedSpecialOverhead int
}

// NewStrictByteUpperBoundTokenizer creates a strict offline upper-bound tokenizer (default overhead=4 if <0).
func NewStrictByteUpperBoundTokenizer(fixedSpecialOverhead int) *StrictByteUpperBoundTokenizer {
	if fixedSpecialOverhead < 0 {
		fixedSpecialOverhead = 4
	}
	return &StrictByteUpperBoundTokenizer{
		id:                   "uketori-strict-byte-ub-v1",
		FixedSpecialOverhead: fixedSpecialOverhead,
	}
}

// Capabilities reports StrictUpperBound=true and ExactModelTokens=false (Assurance L0_ESTIMATED).
func (s *StrictByteUpperBoundTokenizer) Capabilities() TokenizerCapabilities {
	return TokenizerCapabilities{
		ID:                   s.id,
		ExactModelTokens:     false,
		ConservativeEstimate: true,
		StrictUpperBound:     true,
		SupportsByteSpans:    true,
		Available:            true,
	}
}

// Tokenize emits FixedSpecialOverhead framing tokens plus 1 token per UTF-8 byte.
func (s *StrictByteUpperBoundTokenizer) Tokenize(text string) (Tokenization, error) {
	if !utf8.ValidString(text) {
		return Tokenization{}, ErrInvalidRenderUTF8
	}
	if len(text) == 0 {
		return Tokenization{
			TokenizerID:         s.id,
			CompleteTokenDigest: ComputeTokenDigest(s.id, nil),
		}, nil
	}
	total := s.FixedSpecialOverhead + len(text)
	ids := make([]uint32, total)
	spans := make([][2]int, total)
	for i := 0; i < s.FixedSpecialOverhead; i++ {
		ids[i] = uint32(0xFF000000 + i)
		spans[i] = [2]int{0, 0}
	}
	for i := 0; i < len(text); i++ {
		ids[s.FixedSpecialOverhead+i] = uint32(text[i]) + 1
		spans[s.FixedSpecialOverhead+i] = [2]int{i, i + 1}
	}
	return Tokenization{
		TokenizerID:         s.id,
		IDs:                 ids,
		ByteSpans:           spans,
		CompleteTokenDigest: ComputeTokenDigest(s.id, ids),
	}, nil
}

// FixedGroupCostTokenizer is a deterministic mock additive tokenizer for exact combinatorial budget tests.
// It assigns BaseTokens to the non-evidence prompt shell and exact per-FactID token counts to each rendered group.
type FixedGroupCostTokenizer struct {
	id         string
	baseTokens int
	groupCosts map[string]int
}

// NewFixedGroupCostTokenizer constructs a deterministic mock additive tokenizer mapping FactID -> token count.
func NewFixedGroupCostTokenizer(baseTokens int, groupCosts map[string]int) *FixedGroupCostTokenizer {
	cp := make(map[string]int, len(groupCosts))
	for k, v := range groupCosts {
		cp[k] = v
	}
	return &FixedGroupCostTokenizer{
		id:         "uketori-fixed-cost-mock-v1",
		baseTokens: baseTokens,
		groupCosts: cp,
	}
}

// Capabilities reports mock exact deterministic capabilities for combinatorial verification.
func (f *FixedGroupCostTokenizer) Capabilities() TokenizerCapabilities {
	return TokenizerCapabilities{
		ID:                f.id,
		ExactModelTokens:  true,
		SupportsByteSpans: true,
		Available:         true,
	}
}

// Tokenize emits baseTokens for the prompt shell plus groupCosts[factID] tokens spanning each present group line.
func (f *FixedGroupCostTokenizer) Tokenize(text string) (Tokenization, error) {
	if !utf8.ValidString(text) {
		return Tokenization{}, ErrInvalidRenderUTF8
	}
	var ids []uint32
	var spans [][2]int

	for i := 0; i < f.baseTokens; i++ {
		end := 0
		if len(text) > 0 {
			end = 1
		}
		ids = append(ids, uint32(10+i))
		spans = append(spans, [2]int{0, end})
	}

	// Scan lines in deterministic byte order to locate rendered groups and emit their exact configured token costs.
	offset := 0
	for _, line := range strings.SplitAfter(text, "\n") {
		lineStart := offset
		lineEnd := offset + len(line)
		offset = lineEnd

		matchedID := ""
		matchedCost := 0
		for fid, cost := range f.groupCosts {
			if lineMatchesFactID(line, fid) {
				if matchedID == "" || len(fid) > len(matchedID) {
					matchedID = fid
					matchedCost = cost
				}
			}
		}
		if matchedID != "" && matchedCost > 0 {
			h := fnv.New32a()
			_, _ = h.Write([]byte(matchedID))
			baseID := h.Sum32()
			subSpans := proportionalByteSpans(lineEnd-lineStart, matchedCost)
			for k := 0; k < matchedCost; k++ {
				ids = append(ids, baseID+uint32(k))
				spans = append(spans, [2]int{lineStart + subSpans[k][0], lineStart + subSpans[k][1]})
			}
		}
	}

	return Tokenization{
		TokenizerID:         f.id,
		IDs:                 ids,
		ByteSpans:           spans,
		CompleteTokenDigest: ComputeTokenDigest(f.id, ids),
	}, nil
}

func lineMatchesFactID(line, fid string) bool {
	return strings.HasPrefix(line, "- Fact "+fid+" ") ||
		strings.HasPrefix(line, "fact(id="+fid+",") ||
		strings.HasPrefix(line, fid+"\t")
}
