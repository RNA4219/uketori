package adapter

import (
	"context"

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
	CompletionText  string                      `json:"completion_text,omitempty"`
	AcceptedTokens  []uint32                    `json:"accepted_tokens,omitempty"`
	PromptTokens    int                         `json:"prompt_tokens"`
	CachedTokens    int                         `json:"cached_tokens"`
	Attestation     receipt.ConsumerAttestation `json:"attestation"`
}

// ConsumerAdapter abstracts downstream LLM execution and epistemic admission attestation.
type ConsumerAdapter interface {
	AdapterID() string
	MaxAssurance() receipt.AssuranceLevel
	Dispatch(ctx context.Context, req DispatchRequest) (DispatchOutcome, error)
}

// InEngineVerifyingConsumer models an in-engine inference runtime or token-array verifying gateway
// where the consumer engine itself executes over final_accepted_token_ids (after template, special tokens,
// and server-side context-window truncation) and computes SHA256(final_accepted_token_ids) in-engine (L3_ADMITTED).
type InEngineVerifyingConsumer struct {
	ID                     string
	Tokenizer              render.Tokenizer
	PrependBOSToken        *uint32
	AppendEOSToken         *uint32
	ServerWrapperPrefix    string
	ServerWrapperSuffix    string
	MaxServerContextTokens int
	// MutateAcceptedTokensHook allows deterministic fault injection (e.g., mutating [101,205,308,442] -> [101,205,999,442]
	// while keeping token count == 4) to verify that L3 rejects equal-length mutated sequences!
	MutateAcceptedTokensHook func(tokens []uint32) []uint32
}

// NewInEngineVerifyingConsumer creates a deterministic L3-capable verifying consumer for in-engine execution and CI testing.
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

// AdapterID returns the consumer adapter identifier.
func (c *InEngineVerifyingConsumer) AdapterID() string {
	return c.ID
}

// MaxAssurance reports L3_ADMITTED because the consumer hashes finalAcceptedTokenIDs inside the runtime.
func (c *InEngineVerifyingConsumer) MaxAssurance() receipt.AssuranceLevel {
	return receipt.L3_ADMITTED
}

// Dispatch executes token intake inside the consumer runtime, applies any server-side wrapper, special tokens,
// or max_ctx truncation, and mints an honest in-engine L3 ConsumerAttestation over the actual accepted token array.
func (c *InEngineVerifyingConsumer) Dispatch(_ context.Context, req DispatchRequest) (DispatchOutcome, error) {
	tok := c.Tokenizer
	if tok == nil {
		tok = render.NewMergePairTokenizer("uketori-exact-vocab-v1", nil)
	}
	tokID := tok.Capabilities().ID

	var finalTokens []uint32
	effectiveBytes := len(req.FinalPrompt)

	if c.ServerWrapperPrefix != "" || c.ServerWrapperSuffix != "" || len(req.PreparedTokens) == 0 {
		wrapped := c.ServerWrapperPrefix + req.FinalPrompt + c.ServerWrapperSuffix
		effectiveBytes = len(wrapped)
		tRes, err := tok.Tokenize(wrapped)
		if err != nil {
			return DispatchOutcome{}, err
		}
		finalTokens = append(finalTokens, tRes.IDs...)
	} else {
		finalTokens = append(finalTokens, req.PreparedTokens...)
	}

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
		finalTokens = c.MutateAcceptedTokensHook(append([]uint32(nil), finalTokens...))
	}

	att := receipt.NewInEngineAttestation(
		c.ID,
		tokID,
		req.RequestID,
		req.Attempt,
		finalTokens,
		effectiveBytes,
		truncated,
		req.PermissionEpoch,
		req.ContextEpoch,
	)

	return DispatchOutcome{
		CompletionText: "ok",
		AcceptedTokens: finalTokens,
		PromptTokens:   len(finalTokens),
		Attestation:    att,
	}, nil
}
