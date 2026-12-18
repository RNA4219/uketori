package receipt

import (
	"strings"

	"github.com/RNA4219/uketori/factlog"
	"github.com/RNA4219/uketori/render"
)

// ContextInvalidationReason classifies why a previously L3_ADMITTED fact is no longer L4_CONTEXT_PRESENT.
type ContextInvalidationReason string

const (
	ReasonNone                     ContextInvalidationReason = ""
	ReasonNotPreviouslyAdmitted    ContextInvalidationReason = "not_previously_admitted"
	ReasonInsufficientAssurance    ContextInvalidationReason = "insufficient_receipt_assurance"
	ReasonContextShift             ContextInvalidationReason = "context_shift"
	ReasonSlidingWindowEviction    ContextInvalidationReason = "sliding_window_eviction"
	ReasonHistorySummarization     ContextInvalidationReason = "history_summarization"
	ReasonSessionFork              ContextInvalidationReason = "session_fork"
	ReasonModelChange              ContextInvalidationReason = "model_change"
	ReasonTemplateChange           ContextInvalidationReason = "template_change"
	ReasonPermissionChange         ContextInvalidationReason = "permission_change"
	ReasonFactRevisionOrRetraction ContextInvalidationReason = "fact_revision_or_retraction"
	ReasonContextRebuild           ContextInvalidationReason = "context_rebuild"
)

// RetainedTurn tracks one historical turn still present in a session's logical conversation window.
type RetainedTurn struct {
	TurnNumber     int      `json:"turn_number"`
	RequestID      string   `json:"request_id"`
	Attempt        uint64   `json:"attempt"`
	Payload        string   `json:"payload"`
	TokenIDs       []uint32 `json:"token_ids"`
	TemplateDigest string   `json:"template_digest,omitempty"`
	Summarized     bool     `json:"summarized,omitempty"`
}

// ConversationWindow models the active multi-turn logical conversation context window for a session.
// Past ADMITTED receipts alone never prove current presence; L4_CONTEXT_PRESENT requires survival in
// the final post-addition, post-sliding-window-truncation context of Turn t.
type ConversationWindow struct {
	SessionID                string                    `json:"session_id"`
	Scope                    string                    `json:"scope"`
	ContextEpoch             uint64                    `json:"context_epoch"`
	PermissionEpoch          uint64                    `json:"permission_epoch"`
	ModelID                  string                    `json:"model_id"`
	TemplateDigest           string                    `json:"template_digest"`
	ContextWindowLimitTokens int                       `json:"context_window_limit_tokens"`
	Turns                    []RetainedTurn            `json:"turns"`
	EvictedReceipts          map[string]ContextInvalidationReason `json:"evicted_receipts,omitempty"`
}

// NewConversationWindow initializes a tracked logical conversation window for multi-turn L4 verification.
func NewConversationWindow(sessionID, scope, modelID, templateDigest string, limitTokens int) *ConversationWindow {
	return &ConversationWindow{
		SessionID:                sessionID,
		Scope:                    scope,
		ContextEpoch:             1,
		PermissionEpoch:          1,
		ModelID:                  modelID,
		TemplateDigest:           templateDigest,
		ContextWindowLimitTokens: limitTokens,
		EvictedReceipts:          make(map[string]ContextInvalidationReason),
	}
}

// TotalRetainedTokens returns the current token count across all retained turns prior to appending Turn t.
func (w *ConversationWindow) TotalRetainedTokens() int {
	if w == nil {
		return 0
	}
	total := 0
	for _, t := range w.Turns {
		total += len(t.TokenIDs)
	}
	return total
}

// AppendAdmittedTurn appends a newly L3_ADMITTED turn to the window and applies prefix sliding-window
// eviction if ContextWindowLimitTokens is exceeded.
func (w *ConversationWindow) AppendAdmittedTurn(turnNumber int, rec *DeliveryReceipt, payload string, tokenIDs []uint32) {
	if w == nil || rec == nil {
		return
	}
	w.Turns = append(w.Turns, RetainedTurn{
		TurnNumber:     turnNumber,
		RequestID:      rec.Manifest.RequestID,
		Attempt:        rec.Manifest.Attempt,
		Payload:        payload,
		TokenIDs:       append([]uint32(nil), tokenIDs...),
		TemplateDigest: w.TemplateDigest,
	})
	w.enforceSlidingWindowLimit()
}

func (w *ConversationWindow) enforceSlidingWindowLimit() {
	if w.ContextWindowLimitTokens <= 0 {
		return
	}
	for len(w.Turns) > 1 && w.TotalRetainedTokens() > w.ContextWindowLimitTokens {
		dropped := w.Turns[0]
		w.Turns = w.Turns[1:]
		if dropped.RequestID != "" {
			w.EvictedReceipts[dropped.RequestID] = ReasonSlidingWindowEviction
		}
	}
}

// SummarizeHistory replaces retained turns up to upToTurnNumber with a compressed summary turn,
// recording ReasonHistorySummarization for the replaced receipts so omitted facts MUST be re-supplied in full.
func (w *ConversationWindow) SummarizeHistory(upToTurnNumber int, summaryPayload string, summaryTokens []uint32) {
	if w == nil {
		return
	}
	var remaining []RetainedTurn
	for _, rt := range w.Turns {
		if rt.TurnNumber <= upToTurnNumber {
			if rt.RequestID != "" {
				w.EvictedReceipts[rt.RequestID] = ReasonHistorySummarization
			}
		} else {
			remaining = append(remaining, rt)
		}
	}
	summaryTurn := RetainedTurn{
		TurnNumber:     upToTurnNumber,
		Payload:        summaryPayload,
		TokenIDs:       append([]uint32(nil), summaryTokens...),
		TemplateDigest: w.TemplateDigest,
		Summarized:     true,
	}
	w.Turns = append([]RetainedTurn{summaryTurn}, remaining...)
}

// TriggerContextTransition rotates ContextEpoch (or ModelID/TemplateDigest/PermissionEpoch) on
// session fork, model switch, template update, permission rotation, or full context rebuild.
func (w *ConversationWindow) TriggerContextTransition(reason ContextInvalidationReason, newModelID, newTemplateDigest string, newPermEpoch uint64) {
	if w == nil {
		return
	}
	for _, rt := range w.Turns {
		if rt.RequestID != "" {
			w.EvictedReceipts[rt.RequestID] = reason
		}
	}
	switch reason {
	case ReasonModelChange:
		w.ModelID = newModelID
		w.ContextEpoch++
	case ReasonTemplateChange:
		w.TemplateDigest = newTemplateDigest
		w.ContextEpoch++
	case ReasonPermissionChange:
		if newPermEpoch > w.PermissionEpoch {
			w.PermissionEpoch = newPermEpoch
		} else {
			w.PermissionEpoch++
		}
	default:
		// ContextShift, SessionFork, ContextRebuild, etc.
		w.Turns = nil
		w.ContextEpoch++
	}
}

// ContextMembershipProof reports whether a fact revision is provably L4_CONTEXT_PRESENT in Turn t's
// final post-addition, post-truncation logical context window.
type ContextMembershipProof struct {
	FactID              string                    `json:"fact_id"`
	RevDigest           string                    `json:"rev_digest"`
	Present             bool                      `json:"present"`
	Assurance           AssuranceLevel            `json:"assurance"`
	Reason              ContextInvalidationReason `json:"reason,omitempty"`
	SourceRequestID     string                    `json:"source_request_id,omitempty"`
	MustResupplyFull    bool                      `json:"must_resupply_full"`
}

// VerifyContextMembershipForTurn checks whether (factID, currentRevDigest) is provably L4_CONTEXT_PRESENT
// in Turn t's FINAL post-addition, post-sliding-window-truncation context (prior retained context + proposedTurnTokens).
func VerifyContextMembershipForTurn(
	store *Store,
	log *factlog.Log,
	validAt int64,
	win *ConversationWindow,
	factID string,
	currentRevDigest string,
	proposedTurnTokens int,
) ContextMembershipProof {
	fail := func(reason ContextInvalidationReason, level AssuranceLevel) ContextMembershipProof {
		return ContextMembershipProof{
			FactID:           factID,
			RevDigest:        currentRevDigest,
			Present:          false,
			Assurance:        level,
			Reason:           reason,
			MustResupplyFull: true,
		}
	}

	if store == nil || win == nil || factID == "" || currentRevDigest == "" {
		return fail(ReasonNotPreviouslyAdmitted, L0_ESTIMATED)
	}

	// 1. Permission epoch check against both receipt store and live authoritative factlog.
	if win.PermissionEpoch != store.ScopePermissionEpoch(win.Scope) {
		return fail(ReasonPermissionChange, L0_ESTIMATED)
	}
	if log != nil {
		if win.PermissionEpoch != log.ScopeEpoch(win.Scope) {
			return fail(ReasonPermissionChange, L0_ESTIMATED)
		}
		// 2. Verify currentRevDigest is STILL the active resolved unredacted revision in factlog!
		snap, err := log.AsOf(factlog.AsOfQuery{
			ValidAt:     validAt,
			LatestKnown: true,
			Scopes:      []string{win.Scope},
		})
		if err != nil {
			return fail(ReasonPermissionChange, L0_ESTIMATED)
		}
		stillActive := false
		for _, rev := range snap.ResolvedRevisions() {
			if rev.FactID == factID && rev.ScopedBundleDigest == currentRevDigest {
				stillActive = true
				break
			}
		}
		if !stillActive {
			return fail(ReasonFactRevisionOrRetraction, L0_ESTIMATED)
		}
	}

	// 3. Compute post-addition token overflow for Turn t:
	// If appending Turn t's proposedTurnTokens exceeds ContextWindowLimitTokens, compute how many oldest
	// turns/tokens at the front of win.Turns will be evicted by sliding-window truncation!
	priorTotal := win.TotalRetainedTokens()
	postAddTotal := priorTotal + proposedTurnTokens
	evictedTurnIdx := -1
	if win.ContextWindowLimitTokens > 0 && postAddTotal > win.ContextWindowLimitTokens {
		remTokens := postAddTotal
		for idx := 0; idx < len(win.Turns) && remTokens > win.ContextWindowLimitTokens; idx++ {
			remTokens -= len(win.Turns[idx].TokenIDs)
			evictedTurnIdx = idx
		}
		// Also check raw prefix token overflow even within a single surviving turn.
	}
	prefixTokenOverflow := 0
	if win.ContextWindowLimitTokens > 0 && postAddTotal > win.ContextWindowLimitTokens {
		prefixTokenOverflow = postAddTotal - win.ContextWindowLimitTokens
	}

	// 4. Locate a surviving retained turn holding an L3_ADMITTED receipt with verbatim span intact.
	cumTokensBefore := 0
	sawEvictedMatch := ContextInvalidationReason("")

	for idx, rt := range win.Turns {
		turnTokLen := len(rt.TokenIDs)
		if rt.Summarized || rt.RequestID == "" {
			cumTokensBefore += turnTokLen
			continue
		}
		rec, ok := store.Get(rt.RequestID, rt.Attempt)
		if !ok {
			cumTokensBefore += turnTokLen
			continue
		}

		// Does this receipt mention factID?
		var matchedSpan *AdmittedFact
		for i := range rec.AdmittedFacts {
			af := &rec.AdmittedFacts[i]
			if af.FactID == factID {
				if af.RevDigest == currentRevDigest {
					matchedSpan = af
				} else if sawEvictedMatch == "" {
					sawEvictedMatch = ReasonFactRevisionOrRetraction
				}
			}
		}
		if matchedSpan == nil {
			cumTokensBefore += turnTokLen
			continue
		}

		if rec.State != StateAdmitted || rec.Assurance < L3_ADMITTED {
			sawEvictedMatch = ReasonInsufficientAssurance
			cumTokensBefore += turnTokLen
			continue
		}
		if rec.Manifest.ContextEpoch != win.ContextEpoch {
			sawEvictedMatch = ReasonContextShift
			cumTokensBefore += turnTokLen
			continue
		}
		if rec.Manifest.PermissionEpoch != win.PermissionEpoch {
			sawEvictedMatch = ReasonPermissionChange
			cumTokensBefore += turnTokLen
			continue
		}
		if rec.Manifest.ModelID != "" && win.ModelID != "" && rec.Manifest.ModelID != win.ModelID {
			sawEvictedMatch = ReasonModelChange
			cumTokensBefore += turnTokLen
			continue
		}
		if rt.TemplateDigest != "" && win.TemplateDigest != "" && rt.TemplateDigest != win.TemplateDigest {
			sawEvictedMatch = ReasonTemplateChange
			cumTokensBefore += turnTokLen
			continue
		}

		// Check verbatim byte span survival inside rt.Payload.
		if matchedSpan.ByteStart < 0 || matchedSpan.ByteEnd > len(rt.Payload) || matchedSpan.ByteEnd <= matchedSpan.ByteStart {
			sawEvictedMatch = ReasonHistorySummarization
			cumTokensBefore += turnTokLen
			continue
		}
		verbatimSlice := rt.Payload[matchedSpan.ByteStart:matchedSpan.ByteEnd]
		if !strings.Contains(verbatimSlice, factID) || !strings.Contains(verbatimSlice, currentRevDigest) {
			sawEvictedMatch = ReasonHistorySummarization
			cumTokensBefore += turnTokLen
			continue
		}

		// Check post-addition, post-sliding-window-truncation survival on Turn t!
		absFactTokenStart := cumTokensBefore + matchedSpan.TokenStart
		if idx <= evictedTurnIdx || (prefixTokenOverflow > 0 && absFactTokenStart < prefixTokenOverflow) {
			sawEvictedMatch = ReasonSlidingWindowEviction
			cumTokensBefore += turnTokLen
			continue
		}

		return ContextMembershipProof{
			FactID:           factID,
			RevDigest:        currentRevDigest,
			Present:          true,
			Assurance:        L4_CONTEXT_PRESENT,
			SourceRequestID:  rt.RequestID,
			MustResupplyFull: false,
		}
	}

	if sawEvictedMatch != "" {
		return fail(sawEvictedMatch, L3_ADMITTED)
	}

	// Check historical receipts in store to surface the exact invalidation reason (summarized, evicted, etc.).
	for _, rec := range store.List() {
		for _, af := range rec.AdmittedFacts {
			if af.FactID == factID {
				if af.RevDigest != currentRevDigest {
					return fail(ReasonFactRevisionOrRetraction, rec.Assurance)
				}
				if reason, recorded := win.EvictedReceipts[rec.Manifest.RequestID]; recorded && reason != "" {
					return fail(reason, rec.Assurance)
				}
				return fail(ReasonSlidingWindowEviction, rec.Assurance)
			}
		}
	}

	return fail(ReasonNotPreviouslyAdmitted, L0_ESTIMATED)
}

// PlanTurnEvidenceWithL4Context determines which required AtomicFactGroups can be safely omitted
// because they are provably L4_CONTEXT_PRESENT in Turn t's FINAL post-addition, post-truncation context,
// and re-supplies in full any fact that was never admitted, summarized, revised, or pushed out of
// ContextWindowLimitTokens by adding Turn t's payload!
func PlanTurnEvidenceWithL4Context(
	store *Store,
	log *factlog.Log,
	renderer *render.Renderer,
	validAt int64,
	win *ConversationWindow,
	baseReq render.RenderRequest,
	requiredGroups []render.AtomicFactGroup,
) (rendered render.RenderResult, proofs []ContextMembershipProof, err error) {
	if renderer == nil {
		renderer = render.NewRenderer(nil)
	}

	mustInclude := make([]bool, len(requiredGroups))
	proofs = make([]ContextMembershipProof, len(requiredGroups))

	// Iterative fixed-point loop: start by testing omission against base Turn t shell size,
	// then re-render with all non-L4 facts included and re-verify that every omitted fact STILL
	// survives post-addition sliding-window truncation!
	for iter := 0; iter <= len(requiredGroups)+1; iter++ {
		var turnGroups []render.AtomicFactGroup
		for i, g := range requiredGroups {
			if mustInclude[i] {
				turnGroups = append(turnGroups, g)
			}
		}
		trialReq := baseReq
		trialReq.Groups = turnGroups
		if win != nil && win.ContextWindowLimitTokens > 0 && trialReq.Budget.MaxTotalContext == 0 {
			trialReq.Budget.MaxTotalContext = win.ContextWindowLimitTokens
		}
		trialRes, rErr := renderer.Render(trialReq)
		if rErr != nil {
			return render.RenderResult{}, nil, rErr
		}

		changed := false
		for i, g := range requiredGroups {
			pr := VerifyContextMembershipForTurn(store, log, validAt, win, g.FactID, g.RevDigest, trialRes.TotalTokens)
			proofs[i] = pr
			if !pr.Present && !mustInclude[i] {
				mustInclude[i] = true
				changed = true
			}
		}
		if !changed {
			return trialRes, proofs, nil
		}
	}

	// Final render with all required groups included.
	finalReq := baseReq
	finalReq.Groups = requiredGroups
	if win != nil && win.ContextWindowLimitTokens > 0 && finalReq.Budget.MaxTotalContext == 0 {
		finalReq.Budget.MaxTotalContext = win.ContextWindowLimitTokens
	}
	finalRes, err := renderer.Render(finalReq)
	return finalRes, proofs, err
}
