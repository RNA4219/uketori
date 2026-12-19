package adapter

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/RNA4219/uketori/receipt"
	"github.com/RNA4219/uketori/render"
)

// DispatchRequest delivers a prepared FinalPrompt (or exact token stream) to an inference consumer.
type DispatchRequest struct {
	RequestID       string
	Attempt         uint64
	FinalPrompt     string
	PreparedTokens  []uint32
	MaxPredict      int
	PermissionEpoch uint64
	ContextEpoch    uint64
}

// DispatchOutcome pairs the consumer's completion output with its formal delivery ConsumerAttestation.
type DispatchOutcome struct {
	CompletionText string                      `json:"completion_text,omitempty"`
	AcceptedTokens []uint32                    `json:"accepted_tokens,omitempty"`
	PromptTokens   int                         `json:"prompt_tokens"`
	CachedTokens   int                         `json:"cached_tokens"`
	Attestation    receipt.ConsumerAttestation `json:"attestation"`
}

// ConsumerAdapter abstracts downstream LLM execution and epistemic admission attestation.
type ConsumerAdapter interface {
	AdapterID() string
	MaxAssurance() receipt.AssuranceLevel
	Dispatch(ctx context.Context, req DispatchRequest) (DispatchOutcome, error)
}

// InEngineVerifyingConsumer models an in-engine inference runtime or token-array verifying gateway
// where the consumer engine itself executes over final_accepted_token_ids (after template, special tokens,
// and server-side context-window truncation) and computes HMAC-signed SHA256(final_accepted_token_ids) in-engine (L3_ADMITTED).
type InEngineVerifyingConsumer struct {
	ID                     string
	Tokenizer              render.Tokenizer
	HMACKey                []byte
	PrependBOSToken        *uint32
	AppendEOSToken         *uint32
	ServerWrapperPrefix    string
	ServerWrapperSuffix    string
	MaxServerContextTokens int
	// MutateAcceptedTokensHook allows deterministic fault injection (e.g., mutating [101,205,308,442] -> [101,205,999,442]
	// while keeping token count == 4) to verify that L3 rejects equal-length mutated sequences!
	MutateAcceptedTokensHook func(tokens []uint32) []uint32
}

// NewInEngineVerifyingConsumerWithKey creates a deterministic L3-capable verifying consumer configured
// with a >= 16-byte HMAC-SHA256 secret key shared with receipt.Store.
func NewInEngineVerifyingConsumerWithKey(
	id string,
	tok render.Tokenizer,
	maxServerCtx int,
	hmacKey []byte,
) (*InEngineVerifyingConsumer, error) {
	if len(hmacKey) < receipt.MinAttestationKeyBytes {
		return nil, receipt.ErrMissingAttestationKey
	}
	if id == "" {
		id = "uketori-in-engine-verifying-consumer-v1"
	}
	if tok == nil {
		tok = render.NewMergePairTokenizer("uketori-exact-vocab-v1", nil)
	}
	if !tok.Capabilities().IsExact() {
		return nil, receipt.ErrInsufficientAssurance
	}
	return &InEngineVerifyingConsumer{
		ID:                     id,
		Tokenizer:              tok,
		HMACKey:                append([]byte(nil), hmacKey...),
		MaxServerContextTokens: maxServerCtx,
	}, nil
}

// NewInEngineVerifyingConsumer creates an InEngineVerifyingConsumer (caller must configure HMACKey via SetHMACKey
// or field assignment before Dispatch can mint signed L3_ADMITTED attestations).
func NewInEngineVerifyingConsumer(id string, tok render.Tokenizer, maxServerCtx int) *InEngineVerifyingConsumer {
	if id == "" {
		id = "uketori-in-engine-verifying-consumer-v1"
	}
	if tok == nil {
		tok = render.NewMergePairTokenizer("uketori-exact-vocab-v1", nil)
	}
	return &InEngineVerifyingConsumer{
		ID:                     id,
		Tokenizer:              tok,
		MaxServerContextTokens: maxServerCtx,
	}
}

// SetHMACKey configures the >= 16-byte consumer HMAC-SHA256 secret key.
func (c *InEngineVerifyingConsumer) SetHMACKey(hmacKey []byte) error {
	if c == nil {
		return errors.New("adapter: nil InEngineVerifyingConsumer")
	}
	if len(hmacKey) < receipt.MinAttestationKeyBytes {
		return receipt.ErrMissingAttestationKey
	}
	c.HMACKey = append([]byte(nil), hmacKey...)
	return nil
}

// AdapterID returns the consumer adapter identifier.
func (c *InEngineVerifyingConsumer) AdapterID() string {
	if c == nil {
		return ""
	}
	return c.ID
}

// MaxAssurance reports L3_ADMITTED because the consumer hashes finalAcceptedTokenIDs inside the runtime.
func (c *InEngineVerifyingConsumer) MaxAssurance() receipt.AssuranceLevel {
	return receipt.L3_ADMITTED
}

// Dispatch executes token intake inside the consumer runtime, always tokenizing the wrapped FinalPrompt
// directly with an exact target-model tokenizer (never blindly trusting caller PreparedTokens), applies any
// server-side special tokens or max_ctx truncation, and mints an HMAC-authenticated L3 ConsumerAttestation.
func (c *InEngineVerifyingConsumer) Dispatch(ctx context.Context, req DispatchRequest) (DispatchOutcome, error) {
	if c == nil {
		return DispatchOutcome{}, errors.New("adapter: nil InEngineVerifyingConsumer")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return DispatchOutcome{}, err
	}
	if c.Tokenizer == nil {
		return DispatchOutcome{}, receipt.ErrInsufficientAssurance
	}
	caps := c.Tokenizer.Capabilities()
	if !caps.IsExact() {
		return DispatchOutcome{}, fmt.Errorf("%w: tokenizer %q is not exact", receipt.ErrInsufficientAssurance, caps.ID)
	}
	if len(c.HMACKey) < receipt.MinAttestationKeyBytes {
		return DispatchOutcome{}, receipt.ErrMissingAttestationKey
	}

	wrapped := c.ServerWrapperPrefix + req.FinalPrompt + c.ServerWrapperSuffix
	effectiveBytes := len(wrapped)
	tRes, err := c.Tokenizer.Tokenize(wrapped)
	if err != nil {
		return DispatchOutcome{}, err
	}
	// If caller also provided PreparedTokens on an unwrapped prompt, verify exact agreement rather than trusting PreparedTokens.
	if c.ServerWrapperPrefix == "" && c.ServerWrapperSuffix == "" && len(req.PreparedTokens) > 0 {
		if !slices.Equal(tRes.IDs, req.PreparedTokens) {
			return DispatchOutcome{}, receipt.ErrTokenDigestMismatch
		}
	}

	finalTokens := append([]uint32(nil), tRes.IDs...)
	if c.PrependBOSToken != nil {
		finalTokens = append([]uint32{*c.PrependBOSToken}, finalTokens...)
	}
	if c.AppendEOSToken != nil {
		finalTokens = append(finalTokens, *c.AppendEOSToken)
	}

	truncated := false
	if c.MaxServerContextTokens > 0 && len(finalTokens) > c.MaxServerContextTokens {
		finalTokens = finalTokens[:c.MaxServerContextTokens]
		truncated = true
	}

	if c.MutateAcceptedTokensHook != nil {
		cp := make([]uint32, len(finalTokens))
		copy(cp, finalTokens)
		finalTokens = c.MutateAcceptedTokensHook(cp)
	}

	adapterID := c.ID
	if adapterID == "" {
		adapterID = "uketori-in-engine-verifying-consumer-v1"
	}
	att, err := receipt.NewSignedInEngineAttestation(
		c.HMACKey,
		adapterID,
		caps.ID,
		req.RequestID,
		req.Attempt,
		finalTokens,
		effectiveBytes,
		truncated,
		req.PermissionEpoch,
		req.ContextEpoch,
	)
	if err != nil {
		return DispatchOutcome{}, err
	}

	return DispatchOutcome{
		CompletionText: "ok",
		AcceptedTokens: finalTokens,
		PromptTokens:   len(finalTokens),
		Attestation:    att,
	}, nil
}
