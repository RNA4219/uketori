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
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"
	"unicode/utf8"
)

var (
	// ErrInvalidRenderUTF8 indicates non-UTF-8 input was passed to a tokenizer or renderer.
	ErrInvalidRenderUTF8 = errors.New("render: invalid UTF-8 input")
	// ErrTokenizerUnavailable indicates an external tokenizer endpoint failed or timed out.
	ErrTokenizerUnavailable = errors.New("render: external tokenizer unavailable")
	// ErrEndpointNotLoopback indicates an unauthenticated external HTTP endpoint was rejected to prevent SSRF/prompt exfiltration.
	ErrEndpointNotLoopback = errors.New("render: external HTTP endpoint must be loopback (127.0.0.1, ::1, or localhost)")
)

// ValidateLoopbackEndpoint strictly validates that rawURL uses http or https, carries no userinfo credentials,
// and targets a loopback address (127.0.0.1, ::1, or localhost resolving strictly to loopback IPs).
func ValidateLoopbackEndpoint(rawURL string, allowAuthenticatedRemote bool) (*url.URL, error) {
	trimmed := strings.TrimSpace(rawURL)
	if trimmed == "" {
		return nil, fmt.Errorf("%w: empty endpoint URL", ErrEndpointNotLoopback)
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrEndpointNotLoopback, err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return nil, fmt.Errorf("%w: unsupported scheme %q", ErrEndpointNotLoopback, u.Scheme)
	}
	if u.User != nil {
		return nil, fmt.Errorf("%w: URL userinfo credentials disallowed", ErrEndpointNotLoopback)
	}
	host := u.Hostname()
	if host == "" {
		return nil, fmt.Errorf("%w: missing hostname", ErrEndpointNotLoopback)
	}
	if allowAuthenticatedRemote {
		return u, nil
	}
	if ip := net.ParseIP(host); ip != nil {
		if !ip.IsLoopback() {
			return nil, fmt.Errorf("%w: IP %s is not loopback", ErrEndpointNotLoopback, host)
		}
		return u, nil
	}
	if !strings.EqualFold(host, "localhost") {
		return nil, fmt.Errorf("%w: host %q must be loopback", ErrEndpointNotLoopback, host)
	}
	ips, err := net.LookupIP(host)
	if err != nil || len(ips) == 0 {
		return nil, fmt.Errorf("%w: cannot verify localhost loopback resolution", ErrEndpointNotLoopback)
	}
	for _, ip := range ips {
		if !ip.IsLoopback() {
			return nil, fmt.Errorf("%w: localhost resolved to non-loopback IP %s", ErrEndpointNotLoopback, ip.String())
		}
	}
	return u, nil
}

// NewLoopbackHTTPClient returns an HTTP client hardened against redirect-based SSRF and DNS rebinding.
// Request timeouts should be governed by context.WithTimeout on each request.
func NewLoopbackHTTPClient(allowAuthenticatedRemote bool) *http.Client {
	dialer := &net.Dialer{Timeout: 5 * time.Second}
	transport := &http.Transport{
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			if allowAuthenticatedRemote {
				return dialer.DialContext(ctx, network, addr)
			}
			host, port, err := net.SplitHostPort(addr)
			if err != nil {
				return nil, fmt.Errorf("%w: invalid dial address %q", ErrEndpointNotLoopback, addr)
			}
			ips, err := net.DefaultResolver.LookupIPAddr(ctx, host)
			if err != nil || len(ips) == 0 {
				return nil, fmt.Errorf("%w: failed to resolve %q", ErrEndpointNotLoopback, host)
			}
			for _, ipAddr := range ips {
				if !ipAddr.IP.IsLoopback() {
					return nil, fmt.Errorf("%w: resolved non-loopback IP %s", ErrEndpointNotLoopback, ipAddr.IP.String())
				}
			}
			return dialer.DialContext(ctx, network, net.JoinHostPort(ips[0].IP.String(), port))
		},
	}
	return &http.Client{
		Transport: transport,
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
			return fmt.Errorf("%w: HTTP redirects disallowed on inference endpoints", ErrEndpointNotLoopback)
		},
	}
}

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
		wEnd := (float64(t+1) / float64(target)) * totalW

		if byteCursor >= nBytes {
			byteCursor = nBytes - 1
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

		if endB > startB && cumWeight[endB] <= wEnd+1e-12 && endB < nBytes {
			byteCursor = endB
		} else if endB > startB+1 {
			byteCursor = endB - 1
		}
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
// By default, only loopback endpoints (127.0.0.1, ::1, localhost) are permitted so prompt evidence
// is never exfiltrated to remote network hosts via an untrusted URL parameter.
type LlamaCppTokenizer struct {
	BaseURL                  string
	TokenizerID              string
	AddSpecial               bool
	ParseSpecial             bool
	AllowAuthenticatedRemote bool
	Timeout                  time.Duration
	Client                   *http.Client
}

// NewLlamaCppTokenizer configures an optional HTTP tokenizer targeting a local llama-server instance.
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
		Client:       NewLoopbackHTTPClient(false),
	}
}

// Capabilities probes POST /tokenize on a verified loopback endpoint to report live availability truthfully.
func (l *LlamaCppTokenizer) Capabilities() TokenizerCapabilities {
	tokID := "llamacpp-http-v1"
	if l != nil && l.TokenizerID != "" {
		tokID = l.TokenizerID
	}
	caps := TokenizerCapabilities{
		ID:                   tokID,
		ExactModelTokens:     true,
		ConservativeEstimate: false,
	}
	if l == nil || l.BaseURL == "" {
		return caps
	}
	if _, err := ValidateLoopbackEndpoint(l.BaseURL, l.AllowAuthenticatedRemote); err != nil {
		caps.Available = false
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
	caps.SupportsByteSpans = res.ByteSpans != nil && len(res.ByteSpans) == len(res.IDs)
	return caps
}

// Tokenize calls POST /tokenize on the configured llama.cpp server after loopback validation.
func (l *LlamaCppTokenizer) Tokenize(text string) (Tokenization, error) {
	return l.TokenizeContext(context.Background(), text)
}

// TokenizeContext calls POST /tokenize respecting caller context cancellation and strict loopback SSRF guards.
func (l *LlamaCppTokenizer) TokenizeContext(ctx context.Context, text string) (Tokenization, error) {
	if !utf8.ValidString(text) {
		return Tokenization{}, ErrInvalidRenderUTF8
	}
	if l == nil || l.BaseURL == "" {
		return Tokenization{}, fmt.Errorf("%w: empty base URL", ErrTokenizerUnavailable)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	reqCtx, cancel := context.WithTimeout(ctx, l.effectiveTimeout())
	defer cancel()
	return l.tokenizeWithContext(reqCtx, text)
}

func (l *LlamaCppTokenizer) effectiveTimeout() time.Duration {
	if l.Timeout > 0 {
		return l.Timeout
	}
	return 2 * time.Second
}

func (l *LlamaCppTokenizer) tokenizeWithContext(ctx context.Context, text string) (Tokenization, error) {
	u, err := ValidateLoopbackEndpoint(l.BaseURL, l.AllowAuthenticatedRemote)
	if err != nil {
		return Tokenization{}, fmt.Errorf("%w: %v", ErrTokenizerUnavailable, err)
	}
	endpoint := u.JoinPath("tokenize").String()

	reqBody, err := json.Marshal(map[string]any{
		"content":       text,
		"add_special":   l.AddSpecial,
		"parse_special": l.ParseSpecial,
		"with_pieces":   true,
	})
	if err != nil {
		return Tokenization{}, err
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(reqBody))
	if err != nil {
		return Tokenization{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	// Always enforce redirect-blocking loopback dialer unless AllowAuthenticatedRemote is explicitly enabled with custom client.
	client := NewLoopbackHTTPClient(l.AllowAuthenticatedRemote)
	if l.AllowAuthenticatedRemote && l.Client != nil {
		client = l.Client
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

	textBytes := []byte(text)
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

		if !allPiecesMatched {
			continue
		}
		pieceBytes, ok := decodeLlamaPiece(obj.Piece)
		if !ok {
			allPiecesMatched = false
			continue
		}
		if len(pieceBytes) == 0 {
			spans = append(spans, [2]int{cursor, cursor})
			continue
		}
		if bytes.HasPrefix(textBytes[cursor:], pieceBytes) {
			spans = append(spans, [2]int{cursor, cursor + len(pieceBytes)})
			cursor += len(pieceBytes)
		} else {
			allPiecesMatched = false
		}
	}

	// Never synthesize fake proportional spans when piece bytes do not reconstruct text byte-for-byte.
	if !allPiecesMatched || cursor != len(textBytes) || len(spans) != len(ids) {
		spans = nil
	}

	tokID := l.TokenizerID
	if tokID == "" {
		tokID = "llamacpp-http-v1"
	}
	return Tokenization{
		TokenizerID:         tokID,
		IDs:                 ids,
		ByteSpans:           spans,
		CompleteTokenDigest: ComputeTokenDigest(tokID, ids),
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
		ids = append(ids, uint32(10+i))
		spans = append(spans, [2]int{0, 0})
	}

	// Scan lines in deterministic byte order to locate rendered groups and emit their exact configured token costs
	// while covering any non-group shell/header lines with zero-added-cost span tokens so every byte is covered.
	offset := 0
	for _, line := range strings.SplitAfter(text, "\n") {
		if len(line) == 0 {
			continue
		}
		lineStart := offset
		lineEnd := offset + len(line)
		offset = lineEnd

		contentEnd := lineEnd
		for contentEnd > lineStart && (text[contentEnd-1] == '\n' || text[contentEnd-1] == '\r') {
			contentEnd--
		}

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
		if matchedID != "" && matchedCost > 0 && contentEnd > lineStart {
			h := fnv.New32a()
			_, _ = h.Write([]byte(matchedID))
			baseID := h.Sum32()
			subSpans := proportionalByteSpans(contentEnd-lineStart, matchedCost)
			for k := 0; k < matchedCost; k++ {
				s := lineStart + subSpans[k][0]
				e := lineStart + subSpans[k][1]
				if k == matchedCost-1 {
					e = contentEnd
				}
				ids = append(ids, baseID+uint32(k))
				spans = append(spans, [2]int{s, e})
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
	return strings.HasPrefix(line, "- Fact "+escapeInline(fid)+" ") ||
		strings.HasPrefix(line, "fact(id="+escapeDSL(fid)+",") ||
		strings.HasPrefix(line, escapeTSV(fid)+"\t")
}
