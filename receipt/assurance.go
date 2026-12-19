package receipt

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"

	"github.com/RNA4219/uketori/render"
)

// MinAttestationKeyBytes is the minimum HMAC-SHA256 secret key length (128 bits) required to mint or verify L3 attestations.
const MinAttestationKeyBytes = 16

var (
	// ErrInsufficientAssurance indicates an operation attempted to enter ADMITTED without a valid L3 in-engine attestation
	// or attempted to promote an offline L0_ESTIMATED manifest to L3_ADMITTED.
	ErrInsufficientAssurance = errors.New("receipt: ADMITTED requires verified L3 HMAC in-engine token-sequence attestation on an exact L1 manifest")
	// ErrForgedAttestation indicates a ConsumerAttestation failed HMAC-SHA256 or structural witness verification.
	ErrForgedAttestation = errors.New("receipt: invalid, unauthenticated, or forged consumer token-sequence witness")
	// ErrMissingAttestationKey indicates an L3 attestation was minted or verified without a >= 16-byte HMAC secret key.
	ErrMissingAttestationKey = errors.New("receipt: L3 in-engine attestation requires a >= 16-byte HMAC secret key")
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
	// over the exact post-template, post-special-token, post-server-truncation token array and signed it with its HMAC key.
	L3_ADMITTED AssuranceLevel = 3
	// L4_CONTEXT_PRESENT indicates verified survival of the complete atomic group span inside the post-addition,
	// post-sliding-window-truncation active logical context window of Turn t.
	L4_CONTEXT_PRESENT AssuranceLevel = 4
)

// IsValid reports whether the assurance level is a defined tier in [L0_ESTIMATED..L4_CONTEXT_PRESENT].
func (a AssuranceLevel) IsValid() bool {
	return a >= L0_ESTIMATED && a <= L4_CONTEXT_PRESENT
}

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
// Only NewSignedInEngineAttestation (which hashes the actual finalAcceptedTokenIDs slice inside the consumer
// engine runtime and signs with a >= 16-byte HMAC-SHA256 secret shared with receipt.Store) can mint a valid
// L3_ADMITTED witness; count-only HTTP adapters issue NewL2TimingsAttestation.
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

// NewSignedInEngineAttestation is called strictly by an in-engine verifying consumer runtime that holds the
// actual final_accepted_token_ids array post-chat-template, post-special-tokens, and post-server-truncation,
// signing the witness with the consumer's >= 16-byte HMAC-SHA256 secret key.
func NewSignedInEngineAttestation(
	hmacKey []byte,
	adapterID string,
	tokenizerID string,
	requestID string,
	attempt uint64,
	finalAcceptedTokenIDs []uint32,
	acceptedByteLen int,
	serverTruncated bool,
	permissionEpoch uint64,
	contextEpoch uint64,
) (ConsumerAttestation, error) {
	if len(hmacKey) < MinAttestationKeyBytes {
		return ConsumerAttestation{}, ErrMissingAttestationKey
	}
	if adapterID == "" || tokenizerID == "" || requestID == "" || attempt == 0 || acceptedByteLen < 0 {
		return ConsumerAttestation{}, ErrForgedAttestation
	}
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
	att.WitnessDigest = computeHMACAttestationWitness(hmacKey, att)
	return att, nil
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
	att.WitnessDigest = computeL2StructuralWitness(att)
	return att
}

// VerifyWitnessWithKey validates structural bounds and verifies constant-time HMAC-SHA256 authentication
// using hmacKey whenever Assurance >= L3_ADMITTED.
func (a ConsumerAttestation) VerifyWitnessWithKey(hmacKey []byte) error {
	if !a.Assurance.IsValid() {
		return ErrForgedAttestation
	}
	if a.AdapterID == "" || a.RequestID == "" || a.Attempt == 0 || a.AcceptedTokenCount < 0 || a.AcceptedByteLen < 0 {
		return ErrForgedAttestation
	}
	if a.Assurance >= L3_ADMITTED {
		if a.TokenizerID == "" || a.AcceptedTokenDigest == "" {
			return ErrForgedAttestation
		}
		if len(hmacKey) < MinAttestationKeyBytes {
			return ErrMissingAttestationKey
		}
		gotMAC, err := hex.DecodeString(a.WitnessDigest)
		if err != nil {
			return ErrForgedAttestation
		}
		wantHex := computeHMACAttestationWitness(hmacKey, a)
		wantMAC, _ := hex.DecodeString(wantHex)
		if !hmac.Equal(gotMAC, wantMAC) {
			return ErrForgedAttestation
		}
		return nil
	}
	if computeL2StructuralWitness(a) != a.WitnessDigest {
		return ErrForgedAttestation
	}
	return nil
}

func encodeAttestationFields(a ConsumerAttestation) []byte {
	var out []byte
	appendStr := func(s string) {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], uint32(len(s)))
		out = append(out, b[:]...)
		out = append(out, s...)
	}
	appendU64 := func(v uint64) {
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], v)
		out = append(out, b[:]...)
	}
	appendStr(a.AdapterID)
	appendStr(a.RequestID)
	appendU64(a.Attempt)
	appendU64(uint64(a.Assurance))
	appendStr(a.TokenizerID)
	appendStr(a.AcceptedTokenDigest)
	appendU64(uint64(a.AcceptedTokenCount))
	appendU64(uint64(a.AcceptedByteLen))
	if a.ServerTruncated {
		out = append(out, 1)
	} else {
		out = append(out, 0)
	}
	appendU64(a.PermissionEpoch)
	appendU64(a.ContextEpoch)
	return out
}

func computeHMACAttestationWitness(hmacKey []byte, a ConsumerAttestation) string {
	mac := hmac.New(sha256.New, hmacKey)
	_, _ = mac.Write([]byte("uketori:l3-hmac-witness:v2.1\x00"))
	_, _ = mac.Write(encodeAttestationFields(a))
	return hex.EncodeToString(mac.Sum(nil))
}

func computeL2StructuralWitness(a ConsumerAttestation) string {
	h := sha256.New()
	_, _ = h.Write([]byte("uketori:l2-timings-witness:v2.1\x00"))
	_, _ = h.Write(encodeAttestationFields(a))
	return hex.EncodeToString(h.Sum(nil))
}
