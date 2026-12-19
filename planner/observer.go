package planner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"time"

	"github.com/RNA4219/uketori/render"
)

var (
	// ErrUntrustedObserverEndpoint indicates a non-loopback endpoint was configured without explicit same-scope auth.
	ErrUntrustedObserverEndpoint = errors.New("planner: observer endpoint must be loopback or explicitly authenticated same-scope")
)

// CapabilityFlags encodes independent negotiated backend observation capabilities.
type CapabilityFlags uint32

const (
	CapNone                 CapabilityFlags = 0
	CapClientKnownLCP       CapabilityFlags = 1 << 0
	CapObservableSlots      CapabilityFlags = 1 << 1
	CapTimedReservation     CapabilityFlags = 1 << 2
	CapAdmissionReceipt     CapabilityFlags = 1 << 3
	CapActualPrefillTimings CapabilityFlags = 1 << 4
)

// Has reports whether flag f is enabled.
func (c CapabilityFlags) Has(f CapabilityFlags) bool {
	return c&f == f
}

// PhysicalKVKey captures all physical compatibility dimensions required before trusting a prefix cache hint.
type PhysicalKVKey struct {
	ModelWeightsID  string `json:"model_weights_id"`
	TokenizerID     string `json:"tokenizer_id"`
	Scope           string `json:"scope"`
	PermissionEpoch uint64 `json:"permission_epoch"`
	EngineEpoch     uint64 `json:"engine_epoch"`
	BlockSizeTokens int    `json:"block_size_tokens"`
}

// CompatibleWith checks whether an observed slot key strictly matches the active request's physical and security domain.
// Empty or zero security/model fields are NEVER treated as cross-tenant wildcards.
func (k PhysicalKVKey) CompatibleWith(req PhysicalKVKey) bool {
	if k.Scope != req.Scope {
		return false
	}
	if k.PermissionEpoch != req.PermissionEpoch {
		return false
	}
	if k.EngineEpoch != req.EngineEpoch {
		return false
	}
	if k.ModelWeightsID != req.ModelWeightsID {
		return false
	}
	if k.TokenizerID != req.TokenizerID {
		return false
	}
	if k.BlockSizeTokens > 0 && req.BlockSizeTokens > 0 && k.BlockSizeTokens != req.BlockSizeTokens {
		return false
	}
	return true
}

// SlotObservation represents a point-in-time cost hint for one inference server slot.
// It is never treated as proof of fact admission or truth.
type SlotObservation struct {
	SlotID            int           `json:"slot_id"`
	IsProcessing      bool          `json:"is_processing"`
	QueueWaitMs       float64       `json:"queue_wait_ms"`
	CachedTokens      []uint32      `json:"cached_tokens,omitempty"`
	DetokenizedPrompt string        `json:"detokenized_prompt,omitempty"`
	NCache            int           `json:"n_cache"`
	NPrompt           int           `json:"n_prompt"`
	UsableProbability float64       `json:"usable_probability"`
	Key               PhysicalKVKey `json:"key"`
	Stale             bool          `json:"stale"`
}

// ObserverSnapshot summarizes negotiated capabilities and observed slot hints.
type ObserverSnapshot struct {
	Capabilities CapabilityFlags   `json:"capabilities"`
	StateUnknown bool              `json:"state_unknown"`
	Reason       string            `json:"reason,omitempty"`
	Slots        []SlotObservation `json:"slots,omitempty"`
}

// PrefixObserver queries optional backend KV/prefix state.
type PrefixObserver interface {
	Observe(ctx context.Context, expectedKey PhysicalKVKey) ObserverSnapshot
}

// UnknownObserver is the default zero-assumption observer (unknown -> recompute + baseline order).
type UnknownObserver struct{}

// Observe always reports CapNone and StateUnknown=true.
func (UnknownObserver) Observe(context.Context, PhysicalKVKey) ObserverSnapshot {
	return ObserverSnapshot{
		Capabilities: CapNone,
		StateUnknown: true,
		Reason:       "no prefix observer configured (unknown -> recompute)",
	}
}

// StaticObserver provides deterministic slot observations for controlled testing and counterfactual simulation.
type StaticObserver struct {
	Snapshot ObserverSnapshot
}

// Observe returns a copy of the configured Snapshot.
func (s StaticObserver) Observe(context.Context, PhysicalKVKey) ObserverSnapshot {
	cp := s.Snapshot
	if len(s.Snapshot.Slots) > 0 {
		cp.Slots = make([]SlotObservation, len(s.Snapshot.Slots))
		copy(cp.Slots, s.Snapshot.Slots)
	}
	return cp
}

// LlamaCppTimings represents post-inference prefill/cache counters parsed from a llama.cpp completion response.
type LlamaCppTimings struct {
	PromptN     int     `json:"prompt_n"`
	PromptMs    float64 `json:"prompt_ms"`
	CacheN      int     `json:"cache_n"`
	PredictedN  int     `json:"predicted_n"`
	PredictedMs float64 `json:"predicted_ms"`
}

// ParseLlamaCppTimings extracts post-execution prompt/cache timings from a llama.cpp response payload.
func ParseLlamaCppTimings(respJSON []byte) (LlamaCppTimings, error) {
	var env struct {
		Timings *LlamaCppTimings `json:"timings"`
	}
	if err := json.Unmarshal(respJSON, &env); err != nil {
		return LlamaCppTimings{}, err
	}
	if env.Timings == nil {
		return LlamaCppTimings{}, errors.New("planner: timings object absent from response")
	}
	return *env.Timings, nil
}

// LlamaCppSlotsObserver polls llama.cpp's optional GET /slots endpoint and degrades cleanly
// to StateUnknown=true whenever slots are disabled, hidden, unreachable, or cross-domain.
type LlamaCppSlotsObserver struct {
	BaseURL                string
	AuthenticatedSameScope bool
	DefaultUsableProb      float64
	BusyQueuePenaltyMs     float64
	Key                    PhysicalKVKey
	Timeout                time.Duration
	Client                 *http.Client
}

// NewLlamaCppSlotsObserver creates a capability-negotiated GET /slots observer.
func NewLlamaCppSlotsObserver(baseURL string, key PhysicalKVKey, timeout time.Duration) *LlamaCppSlotsObserver {
	if timeout <= 0 {
		timeout = 500 * time.Millisecond
	}
	return &LlamaCppSlotsObserver{
		BaseURL:            strings.TrimRight(baseURL, "/"),
		DefaultUsableProb:  0.85,
		BusyQueuePenaltyMs: 60.0,
		Key:                key,
		Timeout:            timeout,
		Client:             render.NewLoopbackHTTPClient(false),
	}
}

// ValidateEndpoint enforces loopback-only access unless AuthenticatedSameScope is explicitly enabled.
func (o *LlamaCppSlotsObserver) ValidateEndpoint() error {
	if o == nil || o.BaseURL == "" {
		return ErrUntrustedObserverEndpoint
	}
	if _, err := render.ValidateLoopbackEndpoint(o.BaseURL, o.AuthenticatedSameScope); err != nil {
		return fmt.Errorf("%w: %v", ErrUntrustedObserverEndpoint, err)
	}
	return nil
}

// Observe queries GET /slots and falls back cleanly to StateUnknown=true on any failure or mismatch.
func (o *LlamaCppSlotsObserver) Observe(ctx context.Context, expectedKey PhysicalKVKey) ObserverSnapshot {
	if err := o.ValidateEndpoint(); err != nil {
		return ObserverSnapshot{
			Capabilities: CapNone,
			StateUnknown: true,
			Reason:       err.Error(),
		}
	}
	if !o.Key.CompatibleWith(expectedKey) {
		return ObserverSnapshot{
			Capabilities: CapNone,
			StateUnknown: true,
			Reason:       "observer physical/scope key incompatible with request (unknown -> recompute)",
		}
	}
	u, err := render.ValidateLoopbackEndpoint(o.BaseURL, o.AuthenticatedSameScope)
	if err != nil {
		return ObserverSnapshot{
			Capabilities: CapNone,
			StateUnknown: true,
			Reason:       err.Error(),
		}
	}

	if ctx == nil {
		ctx = context.Background()
	}
	tmo := o.Timeout
	if tmo <= 0 {
		tmo = 500 * time.Millisecond
	}
	reqCtx, cancel := context.WithTimeout(ctx, tmo)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, u.JoinPath("slots").String(), nil)
	if err != nil {
		return ObserverSnapshot{Capabilities: CapNone, StateUnknown: true, Reason: err.Error()}
	}
	client := render.NewLoopbackHTTPClient(o.AuthenticatedSameScope)
	if o.AuthenticatedSameScope && o.Client != nil {
		client = o.Client
	}
	resp, err := client.Do(req)
	if err != nil {
		return ObserverSnapshot{
			Capabilities: CapNone,
			StateUnknown: true,
			Reason:       fmt.Sprintf("GET /slots unreachable: %v", err),
		}
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return ObserverSnapshot{
			Capabilities: CapNone,
			StateUnknown: true,
			Reason:       fmt.Sprintf("GET /slots returned HTTP %d (disabled or unauthorized)", resp.StatusCode),
		}
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if err != nil {
		return ObserverSnapshot{Capabilities: CapNone, StateUnknown: true, Reason: err.Error()}
	}

	var rawSlots []struct {
		ID           int    `json:"id"`
		IsProcessing bool   `json:"is_processing"`
		Prompt       string `json:"prompt"`
		NCache       int    `json:"n_cache"`
		NPast        int    `json:"n_past"`
		NPrompt      int    `json:"n_prompt"`
		TokensCached []uint32 `json:"tokens_cached"`
	}
	if err := json.Unmarshal(body, &rawSlots); err != nil {
		return ObserverSnapshot{
			Capabilities: CapNone,
			StateUnknown: true,
			Reason:       fmt.Sprintf("invalid /slots JSON: %v", err),
		}
	}
	if len(rawSlots) == 0 {
		return ObserverSnapshot{
			Capabilities: CapObservableSlots,
			StateUnknown: true,
			Reason:       "empty /slots array",
		}
	}

	prob := o.DefaultUsableProb
	if math.IsNaN(prob) || math.IsInf(prob, 0) || prob <= 0 || prob > 1 {
		prob = 0.85
	}

	slots := make([]SlotObservation, 0, len(rawSlots))
	for _, rs := range rawSlots {
		nCache := rs.NCache
		if nCache == 0 && rs.NPast > 0 {
			nCache = rs.NPast
		}
		if nCache < 0 {
			nCache = 0
		}
		qWait := 0.0
		if rs.IsProcessing {
			qWait = o.BusyQueuePenaltyMs
			if math.IsNaN(qWait) || math.IsInf(qWait, 0) || qWait < 0 {
				qWait = 60.0
			}
		}
		slots = append(slots, SlotObservation{
			SlotID:            rs.ID,
			IsProcessing:      rs.IsProcessing,
			QueueWaitMs:       qWait,
			CachedTokens:      rs.TokensCached,
			DetokenizedPrompt: rs.Prompt,
			NCache:            nCache,
			NPrompt:           rs.NPrompt,
			UsableProbability: prob,
			Key:               o.Key,
		})
	}

	return ObserverSnapshot{
		Capabilities: CapObservableSlots | CapClientKnownLCP,
		StateUnknown: false,
		Slots:        slots,
	}
}
