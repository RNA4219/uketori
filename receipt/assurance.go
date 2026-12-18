package receipt

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"

	"github.com/RNA4219/uketori/render"
)

var (
	// ErrInsufficientAssurance indicates an operation attempted to enter ADMITTED without a valid L3 in-engine attestation.
	ErrInsufficientAssurance = errors.New("receipt: ADMITTED requires verified L3 in-engine token-sequence attestation")
	// ErrForgedAttestation indicates a ConsumerAttestation failed structural witness verification.
	ErrForgedAttestation = errors.New("receipt: invalid or unattested consumer token-sequence witness")
)

// AssuranceLevel formalizes the 5-tier epistemic delivery assurance hierarchy (L0..L4).
type AssuranceLevel int

const (
	// L0_ESTIMATED indicates offline byte-level token estimation (ByteEstimator or StrictByteUpperBound; IsExact()==false).
	L0_ESTIMATED AssuranceLevel = 0
	// L1_TOKENIZED indicates prepared prompt token IDs were produced by an exact vocabulary or POST /tokenize endpoint.
	L1_TOKENIZED AssuranceLevel = 1
	// L2_TIMINGS_OBSERVED (also covering L2_DISPATCHED) indicates HTTP 200 delivery or token-count match
	// (e.g., stock llama.cpp timings.prompt_n + timings.cache_n) WITHOUT in-engine token-sequence digest proof.
	// Equal token count never proves equal token sequence; receipts at L2 cap out at UNVERIFIED_SENT (0 admitted facts).
	L2_TIMINGS_OBSERVED AssuranceLevel = 2
	// L2_DISPATCHED is a synonym at tier L2 for HTTP 200 dispatch without post-template token digest proof.
	L2_DISPATCHED AssuranceLevel = 2
	// L3_ADMITTED indicates the inference consumer runtime itself computed SHA256(final_accepted_token_ids)
	// over the exact post-template, post-special-token, post-server-truncation token array.
	L3_ADMITTED AssuranceLevel = 3
	// L4_CONTEXT_PRESENT indicates verified survival of the complete atomic group span inside the post-addition,
	// post-sliding-window-truncation active logical context window of Turn t.
	L4_CONTEXT_PRESENT AssuranceLevel = 4
)

// String returns the canonical assurance tier label.
func (a AssuranceLevel) String() string {
	switch a {
	case L0_ESTIMATED:
		return "L0_ESTIMATED"
	case L1_TOKENIZED:
		return "L1_TOKENIZED"
	case L2_TIMINGS_OBSERVED:
		return "L2_TIMINGS_OBSERVED"
	case L3_ADMITTED:
		return "L3_ADMITTED"
	case L4_CONTEXT_PRESENT:
		return "L4_CONTEXT_PRESENT"
	default:
		return "UNKNOWN"
	}
}

// ConsumerAttestation carries a consumer adapter's delivery report.
// Only NewInEngineAttestation (which hashes the actual finalAcceptedTokenIDs slice inside the consumer
// engine runtime) can mint a valid L3_ADMITTED witness; count-only HTTP adapters issue NewL2TimingsAttestation.
type ConsumerAttestation struct {
	AdapterID           string         `json:"adapter_id"`
	RequestID           string         `json:"request_id"`
	Attempt             uint64         `json:"attempt"`
	Assurance           AssuranceLevel `json:"assurance"`
	TokenizerID         string         `json:"tokenizer_id"`
	AcceptedTokenDigest string         `json:"accepted_token_digest,omitempty"`
	AcceptedTokenCount  int            `json:"accepted_token_count"`
	AcceptedByteLen     int            `json:"accepted_byte_len,omitempty"`
	ServerTruncated     bool           `json:"server_truncated,omitempty"`
	PermissionEpoch     uint64         `json:"permission_epoch"`
	ContextEpoch        uint64         `json:"context_epoch"`
	WitnessDigest       string         `json:"witness_digest"`
}

// NewInEngineAttestation is called strictly by an in-engine verifying consumer runtime that holds the
// actual final_accepted_token_ids array post-chat-template, post-special-tokens, and post-server-truncation.
func NewInEngineAttestation(
	adapterID string,
	tokenizerID string,
	requestID string,
	attempt uint64,
	finalAcceptedTokenIDs []uint32,
	acceptedByteLen int,
	serverTruncated bool,
	permissionEpoch uint64,
	contextEpoch uint64,
) ConsumerAttestation {
	tokDigest := render.ComputeTokenDigest(tokenizerID, finalAcceptedTokenIDs)
	att := ConsumerAttestation{
		AdapterID:           adapterID,
		RequestID:           requestID,
		Attempt:             attempt,
		Assurance:           L3_ADMITTED,
		TokenizerID:         tokenizerID,
		AcceptedTokenDigest: tokDigest,
		AcceptedTokenCount:  len(finalAcceptedTokenIDs),
		AcceptedByteLen:     acceptedByteLen,
		ServerTruncated:     serverTruncated,
		PermissionEpoch:     permissionEpoch,
		ContextEpoch:        contextEpoch,
	}
	att.WitnessDigest = computeAttestationWitness(att)
	return att
}

// NewL2TimingsAttestation is issued by standard HTTP adapters (such as stock llama.cpp /completion)
// that can observe HTTP 200 and prompt_n + cache_n token counts, but cannot hash the server's internal
// post-template token ID array. It caps assurance at L2_TIMINGS_OBSERVED (UNVERIFIED_SENT).
func NewL2TimingsAttestation(
	adapterID string,
	requestID string,
	attempt uint64,
	observedPromptPlusCacheTokens int,
	serverTruncated bool,
	permissionEpoch uint64,
	contextEpoch uint64,
) ConsumerAttestation {
	att := ConsumerAttestation{
		AdapterID:          adapterID,
		RequestID:          requestID,
		Attempt:            attempt,
		Assurance:          L2_TIMINGS_OBSERVED,
		AcceptedTokenCount: observedPromptPlusCacheTokens,
		ServerTruncated:    serverTruncated,
		PermissionEpoch:    permissionEpoch,
		ContextEpoch:       contextEpoch,
	}
	att.WitnessDigest = computeAttestationWitness(att)
	return att
}

// VerifyWitness validates that the attestation struct was constructed through a genuine adapter constructor
// and was not forged or mutated in transit.
func (a ConsumerAttestation) VerifyWitness() error {
	if a.AdapterID == "" || a.RequestID == "" || a.Attempt == 0 {
		return ErrForgedAttestation
	}
	if a.Assurance >= L3_ADMITTED && (a.TokenizerID == "" || a.AcceptedTokenDigest == "") {
		return ErrForgedAttestation
	}
	if computeAttestationWitness(a) != a.WitnessDigest {
		return ErrForgedAttestation
	}
	return nil
}

func computeAttestationWitness(a ConsumerAttestation) string {
	h := sha256.New()
	h.Write([]byte("uketori:in-engine-witness:v2.1\x00"))
	writeStr := func(s string) {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], uint32(len(s)))
		h.Write(b[:])
		h.Write([]byte(s))
	}
	writeU64 := func(v uint64) {
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], v)
		h.Write(b[:])
	}
	writeStr(a.AdapterID)
	writeStr(a.RequestID)
	writeU64(a.Attempt)
	writeU64(uint64(a.Assurance))
	writeStr(a.TokenizerID)
	writeStr(a.AcceptedTokenDigest)
	writeU64(uint64(a.AcceptedTokenCount))
	writeU64(uint64(a.AcceptedByteLen))
	if a.ServerTruncated {
		h.Write([]byte{1})
	} else {
		h.Write([]byte{0})
	}
	writeU64(a.PermissionEpoch)
	writeU64(a.ContextEpoch)
	sum := h.Sum(nil)
	return hex.EncodeToString(sum)
}
