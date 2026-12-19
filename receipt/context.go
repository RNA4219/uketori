package receipt

import (
	"crypto/sha256"
	"encoding/hex"
	"strconv"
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

type evictedTurnRecord struct {
	requestID string
	attempt   uint64
	reason    ContextInvalidationReason
}

// ConversationWindow models the active multi-turn logical conversation context window for a session.
// Past ADMITTED receipts alone never prove current presence; L4_CONTEXT_PRESENT requires survival in
// the final post-addition, post-sliding-window-truncation context of Turn t.
type ConversationWindow struct {
	SessionID                string                               `json:"session_id"`
	Scope                    string                               `json:"scope"`
	ContextEpoch             uint64                               `json:"context_epoch"`
	PermissionEpoch          uint64                               `json:"permission_epoch"`
	ModelID                  string                               `json:"model_id"`
	TemplateDigest           string                               `json:"template_digest"`
	ContextWindowLimitTokens int                                  `json:"context_window_limit_tokens"`
	Turns                    []RetainedTurn                       `json:"turns"`
	EvictedReceipts          map[string]ContextInvalidationReason `json:"evicted_receipts,omitempty"`
	evictedHistory           []evictedTurnRecord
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

func (w *ConversationWindow) recordEviction(requestID string, attempt uint64, reason ContextInvalidationReason) {
	if w == nil || requestID == "" {
		return
	}
	if w.EvictedReceipts == nil {
		w.EvictedReceipts = make(map[string]ContextInvalidationReason)
	}
	w.EvictedReceipts[requestID] = reason
	w.evictedHistory = append(w.evictedHistory, evictedTurnRecord{
		requestID: requestID,
		attempt:   attempt,
		reason:    reason,
	})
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
	if w.EvictedReceipts == nil {
		w.EvictedReceipts = make(map[string]ContextInvalidationReason)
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
	if w == nil || w.ContextWindowLimitTokens <= 0 {
		return
	}
	for len(w.Turns) > 0 && w.TotalRetainedTokens() > w.ContextWindowLimitTokens {
		dropped := w.Turns[0]
		w.Turns = w.Turns[1:]
		w.recordEviction(dropped.RequestID, dropped.Attempt, ReasonSlidingWindowEviction)
	}
}

// SummarizeHistory replaces retained turns up to upToTurnNumber with a compressed summary turn,
// recording ReasonHistorySummarization for the replaced receipts so omitted facts MUST be re-supplied in full,
// and enforces ContextWindowLimitTokens on the post-summary window.
func (w *ConversationWindow) SummarizeHistory(upToTurnNumber int, summaryPayload string, summaryTokens []uint32) {
	if w == nil {
		return
	}
	if w.EvictedReceipts == nil {
		w.EvictedReceipts = make(map[string]ContextInvalidationReason)
	}
	var remaining []RetainedTurn
	for _, rt := range w.Turns {
		if rt.TurnNumber <= upToTurnNumber {
			w.recordEviction(rt.RequestID, rt.Attempt, ReasonHistorySummarization)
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
	w.enforceSlidingWindowLimit()
}

// TriggerContextTransition rotates ContextEpoch (or ModelID/TemplateDigest/PermissionEpoch) on
// session fork, model switch, template update, permission rotation, or full context rebuild,
// clearing invalidated turns from active window accounting while preserving their exact eviction reason.
func (w *ConversationWindow) TriggerContextTransition(reason ContextInvalidationReason, newModelID, newTemplateDigest string, newPermEpoch uint64) {
	if w == nil {
		return
	}
	if reason == ReasonNone {
		reason = ReasonContextShift
	}
	if w.EvictedReceipts == nil {
		w.EvictedReceipts = make(map[string]ContextInvalidationReason)
	}
	for _, rt := range w.Turns {
		w.recordEviction(rt.RequestID, rt.Attempt, reason)
	}
	w.Turns = nil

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
		w.ContextEpoch++
	}
}

// ContextMembershipProof reports whether a fact revision is provably L4_CONTEXT_PRESENT in Turn t's
// final post-addition, post-truncation logical context window.
type ContextMembershipProof struct {
	FactID           string                    `json:"fact_id"`
	RevDigest        string                    `json:"rev_digest"`
	Present          bool                      `json:"present"`
	Assurance        AssuranceLevel            `json:"assurance"`
	Reason           ContextInvalidationReason `json:"reason,omitempty"`
	SourceRequestID  string                    `json:"source_request_id,omitempty"`
	MustResupplyFull bool                      `json:"must_resupply_full"`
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

	if store == nil || win == nil || strings.TrimSpace(win.Scope) == "" || factID == "" || currentRevDigest == "" {
		return fail(ReasonNotPreviouslyAdmitted, L0_ESTIMATED)
	}
	// Fail closed when authoritative factlog is absent: L4_CONTEXT_PRESENT strictly requires
	// live verification of active revision, redaction status, and scope permission epoch.
	if log == nil {
		return fail(ReasonInsufficientAssurance, L0_ESTIMATED)
	}
	if proposedTurnTokens < 0 {
		return fail(ReasonSlidingWindowEviction, L0_ESTIMATED)
	}

	// 1. Context & permission epoch checks against both receipt store and live authoritative factlog.
	if win.ContextEpoch < store.ContextEpoch() {
		return fail(ReasonContextShift, L0_ESTIMATED)
	}
	liveLogEpoch := log.ScopeEpoch(win.Scope)
	if win.PermissionEpoch != store.ScopePermissionEpoch(win.Scope) || win.PermissionEpoch != liveLogEpoch {
		return fail(ReasonPermissionChange, L0_ESTIMATED)
	}

	// 2. Verify (win.Scope, factID) is unpurged and currentRevDigest is STILL the active resolved revision in factlog.
	if log.IsFactPurged(win.Scope, factID) || store.isFactPurged(win.Scope, factID) {
		return fail(ReasonFactRevisionOrRetraction, L0_ESTIMATED)
	}
	snap, err := log.AsOf(factlog.AsOfQuery{
		ValidAt:     validAt,
		LatestKnown: true,
		Scopes:      []string{win.Scope},
	})
	if err != nil {
		return fail(ReasonPermissionChange, L0_ESTIMATED)
	}
	var activeRev *factlog.FactRevision
	for _, rev := range snap.ResolvedRevisions() {
		if rev.FactID == factID && rev.ScopedBundleDigest == currentRevDigest {
			activeRev = rev
			break
		}
	}
	if activeRev == nil {
		return fail(ReasonFactRevisionOrRetraction, L0_ESTIMATED)
	}
	if activeRev.PermissionEpoch < liveLogEpoch {
		return fail(ReasonPermissionChange, L0_ESTIMATED)
	}

	// 3. Compute tamper-resistant post-addition token overflow for Turn t:
	// Use max(len(rt.TokenIDs), rec.Manifest.TotalTokens) per retained turn so a truncated TokenIDs slice
	// on an earlier turn can never undercount priorTotal to hide sliding-window eviction of later turns.
	turnEffectiveTokens := make([]int, len(win.Turns))
	priorTotal := 0
	for idx, rt := range win.Turns {
		tokLen := len(rt.TokenIDs)
		if !rt.Summarized && rt.RequestID != "" {
			if rec, ok := store.Get(rt.RequestID, rt.Attempt); ok && rec.Manifest.TotalTokens > tokLen {
				tokLen = rec.Manifest.TotalTokens
			}
		}
		turnEffectiveTokens[idx] = tokLen
		priorTotal += tokLen
	}

	postAddTotal := priorTotal + proposedTurnTokens
	evictedTurnIdx := -1
	prefixTokenOverflow := 0
	if win.ContextWindowLimitTokens > 0 && postAddTotal > win.ContextWindowLimitTokens {
		prefixTokenOverflow = postAddTotal - win.ContextWindowLimitTokens
		remTokens := postAddTotal
		for idx := 0; idx < len(win.Turns) && remTokens > win.ContextWindowLimitTokens; idx++ {
			remTokens -= turnEffectiveTokens[idx]
			evictedTurnIdx = idx
		}
	}

	// 4. Locate a surviving retained turn holding an L3_ADMITTED receipt with exact cryptographic payload & span intact.
	cumTokensBefore := 0
	sawEvictedMatch := ReasonNone

	for idx, rt := range win.Turns {
		turnTokLen := turnEffectiveTokens[idx]
		if rt.Summarized || rt.RequestID == "" {
			cumTokensBefore += turnTokLen
			continue
		}
		rec, ok := store.Get(rt.RequestID, rt.Attempt)
		if !ok || rec.Manifest.Scope != win.Scope {
			cumTokensBefore += turnTokLen
			continue
		}

		matchedSpan, manifestSpan, hadOtherRev := findReceiptFactSpans(rec, factID, currentRevDigest)
		if manifestSpan == nil && matchedSpan == nil {
			if hadOtherRev && sawEvictedMatch == ReasonNone {
				sawEvictedMatch = ReasonFactRevisionOrRetraction
			}
			cumTokensBefore += turnTokLen
			continue
		}

		// Check specific transition/epoch mismatches BEFORE state checks so receipts invalidated
		// by RevokeScopeEpoch / AdvanceContextEpoch (which clear rec.AdmittedFacts) report exact causes.
		if rec.Manifest.PermissionEpoch != win.PermissionEpoch {
			sawEvictedMatch = ReasonPermissionChange
			cumTokensBefore += turnTokLen
			continue
		}
		if rec.Manifest.ModelID != win.ModelID {
			sawEvictedMatch = ReasonModelChange
			cumTokensBefore += turnTokLen
			continue
		}
		if rt.TemplateDigest != win.TemplateDigest {
			sawEvictedMatch = ReasonTemplateChange
			cumTokensBefore += turnTokLen
			continue
		}
		if rec.Manifest.ContextEpoch != win.ContextEpoch {
			if recorded, exists := win.EvictedReceipts[rt.RequestID]; exists && recorded != ReasonNone {
				sawEvictedMatch = recorded
			} else {
				sawEvictedMatch = ReasonContextShift
			}
			cumTokensBefore += turnTokLen
			continue
		}

		if rec.State != StateAdmitted || rec.Assurance < L3_ADMITTED || !rec.Manifest.TokenizerExact ||
			matchedSpan == nil || manifestSpan == nil || !manifestSpan.CompleteAtomicGroup {
			sawEvictedMatch = ReasonInsufficientAssurance
			cumTokensBefore += turnTokLen
			continue
		}

		// Verify exact cryptographic payload commitment, token-stream commitment, span bounds, and canonical atomic slice.
		if !verifyRetainedTurnIntegrity(rt, rec.Manifest, *matchedSpan, *manifestSpan, activeRev) {
			sawEvictedMatch = ReasonHistorySummarization
			cumTokensBefore += turnTokLen
			continue
		}

		// Check post-addition, post-sliding-window-truncation survival on Turn t.
		absFactTokenStart := cumTokensBefore + matchedSpan.TokenStart
		absFactTokenEnd := cumTokensBefore + matchedSpan.TokenEnd
		if win.ContextWindowLimitTokens > 0 &&
			(proposedTurnTokens > win.ContextWindowLimitTokens ||
				idx <= evictedTurnIdx ||
				(prefixTokenOverflow > 0 && absFactTokenStart < prefixTokenOverflow) ||
				absFactTokenEnd > priorTotal) {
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

	if sawEvictedMatch != ReasonNone {
		return fail(sawEvictedMatch, L3_ADMITTED)
	}

	// 5. Consult window eviction history in reverse chronological order so the most recent transition/eviction wins.
	for i := len(win.evictedHistory) - 1; i >= 0; i-- {
		ev := win.evictedHistory[i]
		rec, ok := store.Get(ev.requestID, ev.attempt)
		if !ok || rec.Manifest.Scope != win.Scope || rec.Assurance < L3_ADMITTED {
			continue
		}
		matchedRev, found := findHistoricalAdmittedRev(rec, factID)
		if !found {
			continue
		}
		if matchedRev != currentRevDigest {
			return fail(ReasonFactRevisionOrRetraction, rec.Assurance)
		}
		if ev.reason != ReasonNone {
			return fail(ev.reason, rec.Assurance)
		}
		return fail(ReasonSlidingWindowEviction, rec.Assurance)
	}

	// Fallback: inspect store receipts in reverse order scoped strictly to win.Scope and >= L3_ADMITTED,
	// preferring receipts tracked in win.EvictedReceipts before general same-scope historical receipts.
	allReceipts := store.List()
	for pass := 0; pass < 2; pass++ {
		for i := len(allReceipts) - 1; i >= 0; i-- {
			rec := allReceipts[i]
			if rec.Manifest.Scope != win.Scope || rec.Assurance < L3_ADMITTED {
				continue
			}
			reason, tracked := win.EvictedReceipts[rec.Manifest.RequestID]
			if pass == 0 && !tracked {
				continue
			}
			if pass == 1 && tracked {
				continue
			}
			matchedRev, found := findHistoricalAdmittedRev(rec, factID)
			if !found {
				continue
			}
			if matchedRev != currentRevDigest {
				return fail(ReasonFactRevisionOrRetraction, rec.Assurance)
			}
			if tracked && reason != ReasonNone {
				return fail(reason, rec.Assurance)
			}
			if rec.Manifest.PermissionEpoch != win.PermissionEpoch {
				return fail(ReasonPermissionChange, rec.Assurance)
			}
			if rec.Manifest.ModelID != win.ModelID {
				return fail(ReasonModelChange, rec.Assurance)
			}
			if rec.Manifest.ContextEpoch != win.ContextEpoch {
				return fail(ReasonContextShift, rec.Assurance)
			}
			return fail(ReasonSlidingWindowEviction, rec.Assurance)
		}
	}

	return fail(ReasonNotPreviouslyAdmitted, L0_ESTIMATED)
}

func (s *Store) isFactPurged(scope, factID string) bool {
	if s == nil {
		return false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.isFactPurgedLocked(scope, factID)
}

func findReceiptFactSpans(rec *DeliveryReceipt, factID, revDigest string) (*AdmittedFact, *render.GroupSpan, bool) {
	var admittedMatch *AdmittedFact
	var manifestMatch *render.GroupSpan
	hadOtherRev := false

	for i := range rec.AdmittedFacts {
		af := &rec.AdmittedFacts[i]
		if af.FactID == factID {
			if af.RevDigest == revDigest {
				admittedMatch = af
			} else {
				hadOtherRev = true
			}
		}
	}
	for i := range rec.Manifest.GroupSpans {
		sp := &rec.Manifest.GroupSpans[i]
		if sp.FactID == factID {
			if sp.RevDigest == revDigest {
				manifestMatch = sp
			} else {
				hadOtherRev = true
			}
		}
	}
	return admittedMatch, manifestMatch, hadOtherRev
}

func findHistoricalAdmittedRev(rec *DeliveryReceipt, factID string) (string, bool) {
	for _, af := range rec.AdmittedFacts {
		if af.FactID == factID {
			return af.RevDigest, true
		}
	}
	if rec.Assurance >= L3_ADMITTED {
		for _, sp := range rec.Manifest.GroupSpans {
			if sp.CompleteAtomicGroup && sp.FactID == factID {
				return sp.RevDigest, true
			}
		}
	}
	return "", false
}

func verifyRetainedTurnIntegrity(
	rt RetainedTurn,
	m FinalManifest,
	admittedSpan AdmittedFact,
	manifestSpan render.GroupSpan,
	activeRev *factlog.FactRevision,
) bool {
	if admittedSpan.ByteStart != manifestSpan.ByteStart ||
		admittedSpan.ByteEnd != manifestSpan.ByteEnd ||
		admittedSpan.TokenStart != manifestSpan.TokenStart ||
		admittedSpan.TokenEnd != manifestSpan.TokenEnd {
		return false
	}
	if admittedSpan.ByteStart < 0 || admittedSpan.ByteEnd <= admittedSpan.ByteStart || admittedSpan.ByteEnd > len(rt.Payload) {
		return false
	}
	if admittedSpan.TokenStart < 0 || admittedSpan.TokenEnd <= admittedSpan.TokenStart || admittedSpan.TokenEnd > len(rt.TokenIDs) {
		return false
	}
	if len(rt.Payload) != m.PayloadByteLen || m.PayloadSHA256 == "" {
		return false
	}
	pSum := sha256.Sum256([]byte(rt.Payload))
	if hex.EncodeToString(pSum[:]) != m.PayloadSHA256 {
		return false
	}
	if len(rt.TokenIDs) != m.TotalTokens || m.TokenizerID == "" || m.CompleteTokenDigest == "" {
		return false
	}
	if render.ComputeTokenDigest(m.TokenizerID, rt.TokenIDs) != m.CompleteTokenDigest {
		return false
	}
	return matchesCanonicalAtomicSpan(rt.Payload, admittedSpan.ByteStart, admittedSpan.ByteEnd, activeRev)
}

func matchesCanonicalAtomicSpan(payload string, byteStart, byteEnd int, rev *factlog.FactRevision) bool {
	if rev == nil || byteStart < 0 || byteEnd <= byteStart || byteEnd > len(payload) {
		return false
	}
	g := render.GroupFromRevision(rev, false)
	slice := payload[byteStart:byteEnd]
	prefix := payload[:byteStart]
	spanTag := strconv.FormatInt(g.ByteSpan[0], 10) + ":" + strconv.FormatInt(g.ByteSpan[1], 10)

	proseExpected := "- Fact " + escapeProseInline(g.FactID) +
		" (rev=" + escapeProseInline(g.RevDigest) +
		"): For entity \"" + escapeProseInline(g.Entity) +
		"\", attribute \"" + escapeProseInline(g.Attribute) +
		"\" has polarity=" + escapeProseInline(g.Polarity) +
		", value=\"" + escapeProseInline(g.Value) +
		"\", unit=\"" + escapeProseInline(g.Unit) +
		"\", exception=\"" + escapeProseInline(g.Exception) +
		"\", provenance=" + escapeProseInline(g.ProvenanceURI) +
		"@" + escapeProseInline(g.ProvenanceRev) +
		"#" + spanTag + "."
	if slice == proseExpected && strings.Contains(prefix, "[Evidence]") {
		return true
	}

	dslExpected := "fact(id=" + escapeFactDSL(g.FactID) +
		",rev=" + escapeFactDSL(g.RevDigest) +
		",e=" + escapeFactDSL(g.Entity) +
		",a=" + escapeFactDSL(g.Attribute) +
		",pol=" + escapeFactDSL(g.Polarity) +
		",v=" + escapeFactDSL(g.Value) +
		",u=" + escapeFactDSL(g.Unit) +
		",exc=" + escapeFactDSL(g.Exception) +
		",src=" + escapeFactDSL(g.ProvenanceURI) +
		"@" + escapeFactDSL(g.ProvenanceRev) +
		"#" + spanTag + ")"
	if slice == dslExpected && strings.Contains(prefix, "[FactDSL v1 | atomic-tuple-grammar:") {
		return true
	}

	tsvExpected := escapeFactTSV(g.FactID) + "\t" +
		escapeFactTSV(g.RevDigest) + "\t" +
		escapeFactTSV(g.Entity) + "\t" +
		escapeFactTSV(g.Attribute) + "\t" +
		escapeFactTSV(g.Polarity) + "\t" +
		escapeFactTSV(g.Value) + "\t" +
		escapeFactTSV(g.Unit) + "\t" +
		escapeFactTSV(g.Exception) + "\t" +
		escapeFactTSV(g.ProvenanceURI) + "\t" +
		escapeFactTSV(g.ProvenanceRev) + "\t" +
		spanTag
	if slice == tsvExpected &&
		strings.Contains(prefix, "[FactTable TSV v1 | atomic-table-contract:") &&
		strings.Contains(prefix, "fact_id\trev_digest\tentity\tattribute\tpolarity\tvalue\tunit\texception\tprovenance_uri\tprovenance_rev\tbyte_span") {
		return true
	}

	return false
}

func escapeProseInline(s string) string {
	r := strings.ReplaceAll(s, `\`, `\\`)
	r = strings.ReplaceAll(r, `"`, `\"`)
	r = strings.ReplaceAll(r, "\r", `\r`)
	return strings.ReplaceAll(r, "\n", `\n`)
}

func escapeFactTSV(s string) string {
	r := strings.ReplaceAll(s, `\`, `\\`)
	r = strings.ReplaceAll(r, "\t", `\t`)
	r = strings.ReplaceAll(r, "\r", `\r`)
	return strings.ReplaceAll(r, "\n", `\n`)
}

func escapeFactDSL(s string) string {
	r := escapeFactTSV(s)
	for _, ch := range []string{",", "(", ")", "="} {
		r = strings.ReplaceAll(r, ch, `\`+ch)
	}
	return r
}

func clampTurnRequestBudget(req render.RenderRequest, win *ConversationWindow) render.RenderRequest {
	if win != nil && win.ContextWindowLimitTokens > 0 {
		if req.Budget.MaxTotalContext <= 0 || req.Budget.MaxTotalContext > win.ContextWindowLimitTokens {
			req.Budget.MaxTotalContext = win.ContextWindowLimitTokens
		}
	}
	return req
}

// PlanTurnEvidenceWithL4Context determines which required AtomicFactGroups can be safely omitted
// because they are provably L4_CONTEXT_PRESENT in Turn t's FINAL post-addition, post-truncation context,
// and re-supplies in full any fact that was never admitted, summarized, revised, or pushed out of
// ContextWindowLimitTokens by adding Turn t's payload.
//
// All required non-L4 facts are enforced as Mandatory on the rendered Turn t request so finite token
// budgets fail closed (render.ErrInsufficientBudget) rather than silently dropping required evidence.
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
	// then re-render with all non-L4 facts promoted to Mandatory=true and re-verify that every
	// omitted fact STILL survives post-addition sliding-window truncation.
	for iter := 0; iter <= len(requiredGroups)+1; iter++ {
		turnGroups := make([]render.AtomicFactGroup, 0, len(requiredGroups))
		for i, g := range requiredGroups {
			if mustInclude[i] {
				gCopy := g
				gCopy.Mandatory = true
				turnGroups = append(turnGroups, gCopy)
			}
		}

		trialReq := clampTurnRequestBudget(baseReq, win)
		trialReq.Groups = turnGroups
		trialRes, rErr := renderer.Render(trialReq)
		if rErr != nil {
			return render.RenderResult{}, nil, rErr
		}
		if len(trialRes.DroppedGroups) > 0 || len(trialRes.AdmittedGroups) != len(turnGroups) {
			return render.RenderResult{}, nil, render.ErrInsufficientBudget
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

	// Final render with all required groups promoted to Mandatory=true.
	finalGroups := make([]render.AtomicFactGroup, len(requiredGroups))
	for i, g := range requiredGroups {
		gCopy := g
		gCopy.Mandatory = true
		finalGroups[i] = gCopy
	}
	finalReq := clampTurnRequestBudget(baseReq, win)
	finalReq.Groups = finalGroups
	finalRes, err := renderer.Render(finalReq)
	if err != nil {
		return render.RenderResult{}, nil, err
	}
	if len(finalRes.DroppedGroups) > 0 || len(finalRes.AdmittedGroups) != len(finalGroups) {
		return render.RenderResult{}, nil, render.ErrInsufficientBudget
	}
	for i, g := range requiredGroups {
		proofs[i] = VerifyContextMembershipForTurn(store, log, validAt, win, g.FactID, g.RevDigest, finalRes.TotalTokens)
	}
	return finalRes, proofs, nil
}
