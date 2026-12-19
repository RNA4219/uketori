package adapter

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"time"

	"github.com/RNA4219/uketori/receipt"
	"github.com/RNA4219/uketori/render"
)

var (
	// ErrLlamaCppDispatchFailed indicates an HTTP, SSRF validation, or timings validation failure communicating with llama-server.
	ErrLlamaCppDispatchFailed = errors.New("adapter: llama.cpp HTTP dispatch failed")
)

// LlamaCppStandardAdapter communicates with an unmodified local llama.cpp server (POST /completion).
//
// ASSURANCE BOUNDARY:
// Stock llama.cpp HTTP endpoints expose token counts via timings (prompt_n + cache_n), NOT a cryptographic
// SHA-256 digest of the server's internal post-template accepted token-ID array. Because equal token count
// never proves equal token sequence ([101,205,308,442] vs [101,205,999,442]), LlamaCppStandardAdapter
// strictly caps assurance at L2_TIMINGS_OBSERVED (advancing receipts to UNVERIFIED_SENT with 0 admitted facts,
// or INVALIDATED if server truncation / count mismatch is detected).
type LlamaCppStandardAdapter struct {
	ID                       string
	BaseURL                  string
	AddSpecial               bool
	AllowAuthenticatedRemote bool
	Timeout                  time.Duration
	Client                   *http.Client
}

// NewLlamaCppStandardAdapter configures an L2-capped standard HTTP adapter for local llama.cpp servers.
func NewLlamaCppStandardAdapter(baseURL string, timeout time.Duration) *LlamaCppStandardAdapter {
	if timeout <= 0 {
		timeout = 10 * time.Second
	}
	return &LlamaCppStandardAdapter{
		ID:         "llamacpp-standard-http-l2",
		BaseURL:    strings.TrimRight(baseURL, "/"),
		AddSpecial: false,
		Timeout:    timeout,
		Client:     render.NewLoopbackHTTPClient(false),
	}
}

// AdapterID returns the adapter identifier.
func (a *LlamaCppStandardAdapter) AdapterID() string {
	if a == nil {
		return ""
	}
	return a.ID
}

// MaxAssurance returns L2_TIMINGS_OBSERVED (never L3_ADMITTED on stock count-only HTTP servers).
func (a *LlamaCppStandardAdapter) MaxAssurance() receipt.AssuranceLevel {
	return receipt.L2_TIMINGS_OBSERVED
}

// Dispatch validates loopback SSRF constraints, sends FinalPrompt to POST /completion with explicit add_special,
// and validates timings.prompt_n + timings.cache_n + truncated strictly.
func (a *LlamaCppStandardAdapter) Dispatch(ctx context.Context, req DispatchRequest) (DispatchOutcome, error) {
	if a == nil || a.BaseURL == "" {
		return DispatchOutcome{}, fmt.Errorf("%w: empty base URL", ErrLlamaCppDispatchFailed)
	}
	u, err := render.ValidateLoopbackEndpoint(a.BaseURL, a.AllowAuthenticatedRemote)
	if err != nil {
		return DispatchOutcome{}, fmt.Errorf("%w: %v", ErrLlamaCppDispatchFailed, err)
	}
	if ctx == nil {
		ctx = context.Background()
	}

	nPredict := req.MaxPredict
	if nPredict <= 0 {
		nPredict = 1
	}

	payload, err := json.Marshal(map[string]any{
		"prompt":       req.FinalPrompt,
		"add_special":  a.AddSpecial,
		"n_predict":    nPredict,
		"temperature":  0.0,
		"cache_prompt": true,
		"stream":       false,
	})
	if err != nil {
		return DispatchOutcome{}, err
	}

	tmo := a.Timeout
	if tmo <= 0 {
		tmo = 10 * time.Second
	}
	reqCtx, cancel := context.WithTimeout(ctx, tmo)
	defer cancel()

	httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, u.JoinPath("completion").String(), bytes.NewReader(payload))
	if err != nil {
		return DispatchOutcome{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	client := render.NewLoopbackHTTPClient(a.AllowAuthenticatedRemote)
	if a.AllowAuthenticatedRemote && a.Client != nil {
		client = a.Client
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		return DispatchOutcome{}, fmt.Errorf("%w: %v", ErrLlamaCppDispatchFailed, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return DispatchOutcome{}, fmt.Errorf("%w: HTTP %d", ErrLlamaCppDispatchFailed, resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 16*1024*1024))
	if err != nil {
		return DispatchOutcome{}, fmt.Errorf("%w: %v", ErrLlamaCppDispatchFailed, err)
	}

	var parsed struct {
		Content         string `json:"content"`
		Truncated       bool   `json:"truncated"`
		TokensEvaluated *int   `json:"tokens_evaluated"`
		TokensCached    *int   `json:"tokens_cached"`
		Timings         *struct {
			PromptN *int `json:"prompt_n"`
			CacheN  *int `json:"cache_n"`
		} `json:"timings"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return DispatchOutcome{}, fmt.Errorf("%w: invalid response JSON: %v", ErrLlamaCppDispatchFailed, err)
	}

	promptN := 0
	cacheN := 0
	hasTimings := false
	if parsed.Timings != nil && (parsed.Timings.PromptN != nil || parsed.Timings.CacheN != nil) {
		if parsed.Timings.PromptN != nil {
			promptN = *parsed.Timings.PromptN
		}
		if parsed.Timings.CacheN != nil {
			cacheN = *parsed.Timings.CacheN
		}
		hasTimings = true
	} else if parsed.TokensEvaluated != nil || parsed.TokensCached != nil {
		if parsed.TokensEvaluated != nil {
			promptN = *parsed.TokensEvaluated
		}
		if parsed.TokensCached != nil {
			cacheN = *parsed.TokensCached
		}
		hasTimings = true
	}

	if !hasTimings || promptN < 0 || cacheN < 0 || promptN > math.MaxInt-cacheN {
		return DispatchOutcome{}, fmt.Errorf("%w: missing, negative, or overflowing timings counters", ErrLlamaCppDispatchFailed)
	}
	observedTotal := promptN + cacheN
	if len(req.FinalPrompt) > 0 && observedTotal <= 0 {
		return DispatchOutcome{}, fmt.Errorf("%w: non-empty prompt reported 0 evaluated+cached tokens", ErrLlamaCppDispatchFailed)
	}

	adapterID := a.ID
	if adapterID == "" {
		adapterID = "llamacpp-standard-http-l2"
	}
	att := receipt.NewL2TimingsAttestation(
		adapterID,
		req.RequestID,
		req.Attempt,
		observedTotal,
		parsed.Truncated,
		req.PermissionEpoch,
		req.ContextEpoch,
	)

	return DispatchOutcome{
		CompletionText: parsed.Content,
		PromptTokens:   promptN,
		CachedTokens:   cacheN,
		Attestation:    att,
	}, nil
}
