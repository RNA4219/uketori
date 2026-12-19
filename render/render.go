package render

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/RNA4219/uketori/factlog"
)

var (
	// ErrInsufficientBudget indicates mandatory atomic fact groups (or Unlimited/Full payload)
	// cannot fit within the requested token budget without violating atomic group completeness.
	ErrInsufficientBudget = errors.New("render: insufficient token budget for mandatory atomic groups")
	// ErrInvalidAtomicGroup indicates an AtomicFactGroup is missing required identifiers or UTF-8 validity.
	ErrInvalidAtomicGroup = errors.New("render: invalid atomic fact group")
	// ErrAtomicConstraintBroken indicates an internal post-render invariant check detected a missing qualifier.
	ErrAtomicConstraintBroken = errors.New("render: atomic fact group qualifier missing from rendered span")
)

// FormatKind enumerates prompt evidence serialization formats.
type FormatKind string

const (
	FormatAdaptive FormatKind = "adaptive"
	FormatProse    FormatKind = "prose"
	FormatTSV      FormatKind = "tsv"
	FormatFactDSL  FormatKind = "fact_dsl"
)

// Standard11Budgets lists the 11 standard evaluation budgets (0..8192 plus Full).
func Standard11Budgets() []BudgetSpec {
	return []BudgetSpec{
		TokensBudget(0),
		TokensBudget(32),
		TokensBudget(64),
		TokensBudget(128),
		TokensBudget(256),
		TokensBudget(512),
		TokensBudget(1024),
		TokensBudget(2048),
		TokensBudget(4096),
		TokensBudget(8192),
		FullBudget(0),
	}
}

// BudgetSpec defines an evidence token budget (either finite MaxAddedTokens or lossless Full mode).
type BudgetSpec struct {
	MaxAddedTokens   int  `json:"max_added_tokens"`
	Unlimited        bool `json:"unlimited"`
	MaxTotalContext  int  `json:"max_total_context,omitempty"`
}

// TokensBudget constructs a finite added-evidence token budget.
func TokensBudget(maxAdded int) BudgetSpec {
	return BudgetSpec{MaxAddedTokens: maxAdded}
}

// FullBudget constructs the lossless Full budget (optionally bounded by hard model context window maxContext).
func FullBudget(maxContext int) BudgetSpec {
	return BudgetSpec{Unlimited: true, MaxTotalContext: maxContext}
}

// ParseBudgetSpec parses "Full" / "full" or a non-negative integer string into a BudgetSpec.
func ParseBudgetSpec(s string) (BudgetSpec, error) {
	trimmed := strings.TrimSpace(s)
	if strings.EqualFold(trimmed, "full") {
		return FullBudget(0), nil
	}
	v, err := strconv.Atoi(trimmed)
	if err != nil || v < 0 {
		return BudgetSpec{}, fmt.Errorf("render: invalid budget %q", s)
	}
	return TokensBudget(v), nil
}

// Label returns the canonical display label ("0", "32", ..., "8192", "Full").
func (b BudgetSpec) Label() string {
	if b.Unlimited {
		return "Full"
	}
	return strconv.Itoa(b.MaxAddedTokens)
}

// AtomicFactGroup binds a claim value inseparably to its polarity, unit, exception, and provenance span.
// Truncation operates strictly at whole-group boundaries; qualifiers are NEVER stripped while retaining value.
type AtomicFactGroup struct {
	FactID                   string   `json:"fact_id"`
	RevDigest                string   `json:"rev_digest"`
	Entity                   string   `json:"entity"`
	Attribute                string   `json:"attribute"`
	Value                    string   `json:"value"`
	Unit                     string   `json:"unit"`
	Polarity                 string   `json:"polarity"`
	Exception                string   `json:"exception"`
	ProvenanceURI            string   `json:"provenance_uri"`
	ProvenanceRev            string   `json:"provenance_rev"`
	ByteSpan                 [2]int64 `json:"byte_span"`
	DependsOnRevs            []string `json:"depends_on_revs,omitempty"`
	MandatoryExceptionOfFact string   `json:"mandatory_exception_of_fact,omitempty"`
	Mandatory                bool     `json:"mandatory,omitempty"`
}

// GroupFromRevision converts a committed factlog.FactRevision into an AtomicFactGroup,
// preserving dependency and mandatory-exception links for budgeted closure selection.
func GroupFromRevision(rev *factlog.FactRevision, mandatory bool) AtomicFactGroup {
	if rev == nil {
		return AtomicFactGroup{}
	}
	pol := rev.Polarity
	if pol == "" {
		pol = factlog.PolarityAffirmative
	}
	var deps []string
	if len(rev.DependsOnRevs) > 0 {
		deps = append([]string(nil), rev.DependsOnRevs...)
	}
	return AtomicFactGroup{
		FactID:                   rev.FactID,
		RevDigest:                rev.ScopedBundleDigest,
		Entity:                   rev.Entity,
		Attribute:                rev.Attribute,
		Value:                    rev.Value,
		Unit:                     rev.Unit,
		Polarity:                 pol,
		Exception:                rev.Exception,
		ProvenanceURI:            rev.ProvenanceURI,
		ProvenanceRev:            rev.ProvenanceRev,
		ByteSpan:                 rev.ByteSpan,
		DependsOnRevs:            deps,
		MandatoryExceptionOfFact: rev.MandatoryExceptionOfFact,
		Mandatory:                mandatory,
	}
}

// Validate checks UTF-8 validity and required atomic identifiers.
func (g *AtomicFactGroup) Validate() error {
	fields := []string{
		g.FactID, g.RevDigest, g.Entity, g.Attribute, g.Value,
		g.Unit, g.Polarity, g.Exception, g.ProvenanceURI, g.ProvenanceRev,
		g.MandatoryExceptionOfFact,
	}
	for _, s := range fields {
		if !utf8.ValidString(s) {
			return ErrInvalidRenderUTF8
		}
	}
	for _, d := range g.DependsOnRevs {
		if !utf8.ValidString(d) {
			return ErrInvalidRenderUTF8
		}
	}
	if g.FactID == "" || g.RevDigest == "" || g.Entity == "" || g.Attribute == "" {
		return fmt.Errorf("%w: fact_id, rev_digest, entity, and attribute are required", ErrInvalidAtomicGroup)
	}
	if g.ByteSpan[0] < 0 || g.ByteSpan[1] < g.ByteSpan[0] {
		return fmt.Errorf("%w: invalid byte_span [%d, %d)", ErrInvalidAtomicGroup, g.ByteSpan[0], g.ByteSpan[1])
	}
	if g.Polarity == "" {
		g.Polarity = factlog.PolarityAffirmative
	}
	return nil
}

// GroupSpan records the exact byte interval and covering token interval of an admitted AtomicFactGroup
// inside the final rendered prompt string.
type GroupSpan struct {
	FactID              string `json:"fact_id"`
	RevDigest           string `json:"rev_digest"`
	ByteStart           int    `json:"byte_start"`
	ByteEnd             int    `json:"byte_end"`
	TokenStart          int    `json:"token_start"`
	TokenEnd            int    `json:"token_end"`
	CompleteAtomicGroup bool   `json:"complete_atomic_group"`
}

// FormatComparison summarizes full-payload token evaluation for one candidate format.
type FormatComparison struct {
	Format              FormatKind `json:"format"`
	AdmittedCount       int        `json:"admitted_count"`
	TotalTokens         int        `json:"total_tokens"`
	AddedEvidenceTokens int        `json:"added_evidence_tokens"`
}

// RenderRequest configures final prompt assembly, notice injection, and full-string retokenization.
type RenderRequest struct {
	SystemPrompt        string            `json:"system_prompt"`
	UserQuery           string            `json:"user_query"`
	Template            string            `json:"template,omitempty"`
	LineEnding          string            `json:"line_ending,omitempty"`
	Format              FormatKind        `json:"format"`
	Budget              BudgetSpec        `json:"budget"`
	Groups              []AtomicFactGroup `json:"groups"`
	Notice              string            `json:"notice,omitempty"`
	AlwaysIncludeNotice bool              `json:"always_include_notice,omitempty"`
}

// RenderResult contains the verified final prompt, exact tokenization, and per-revision spans.
type RenderResult struct {
	ChosenFormat        FormatKind            `json:"chosen_format"`
	BudgetLabel         string                `json:"budget_label"`
	FinalPrompt         string                `json:"final_prompt"`
	BasePromptTokens    int                   `json:"base_prompt_tokens"`
	TotalTokens         int                   `json:"total_tokens"`
	AddedEvidenceTokens int                   `json:"added_evidence_tokens"`
	NoticeIncluded      bool                  `json:"notice_included"`
	ConflictingSlots    int                   `json:"conflicting_slots,omitempty"`
	Tokenization        Tokenization          `json:"tokenization"`
	Capabilities        TokenizerCapabilities `json:"capabilities"`
	AdmittedGroups      []AtomicFactGroup     `json:"admitted_groups"`
	DroppedGroups       []AtomicFactGroup     `json:"dropped_groups,omitempty"`
	GroupSpans          []GroupSpan           `json:"group_spans"`
	Comparisons         []FormatComparison    `json:"comparisons,omitempty"`
}

// Renderer assembles prompts and evaluates format/budget trade-offs via full-string retokenization.
type Renderer struct {
	tokenizer Tokenizer
}

// NewRenderer creates a Renderer backed by tok (defaulting to ByteEstimator if tok is nil).
func NewRenderer(tok Tokenizer) *Renderer {
	if tok == nil {
		tok = NewByteEstimator()
	}
	return &Renderer{tokenizer: tok}
}

// Render produces the final wrapped prompt under the requested budget and format policy.
func (r *Renderer) Render(req RenderRequest) (RenderResult, error) {
	if !utf8.ValidString(req.SystemPrompt) || !utf8.ValidString(req.UserQuery) ||
		!utf8.ValidString(req.Template) || !utf8.ValidString(req.Notice) {
		return RenderResult{}, ErrInvalidRenderUTF8
	}
	if (!req.Budget.Unlimited && req.Budget.MaxAddedTokens < 0) || req.Budget.MaxTotalContext < 0 {
		return RenderResult{}, ErrInsufficientBudget
	}

	var candidateFormats []FormatKind
	switch req.Format {
	case "", FormatAdaptive:
		candidateFormats = []FormatKind{FormatProse, FormatFactDSL, FormatTSV}
	case FormatProse, FormatFactDSL, FormatTSV:
		candidateFormats = []FormatKind{req.Format}
	default:
		return RenderResult{}, fmt.Errorf("render: unsupported format %q", req.Format)
	}

	groups := make([]AtomicFactGroup, len(req.Groups))
	mandatoryCount := 0
	for i := range req.Groups {
		g := req.Groups[i]
		if err := g.Validate(); err != nil {
			return RenderResult{}, err
		}
		if g.Mandatory {
			mandatoryCount++
		}
		groups[i] = g
	}

	nl := detectLineEnding(req)
	tok := r.tokenizer
	if tok == nil {
		tok = NewByteEstimator()
	}
	caps := tok.Capabilities()

	basePrompt, _, _ := assemblePrompt(req, nl, FormatProse, nil, false)
	baseTok, err := tok.Tokenize(basePrompt)
	if err != nil {
		return RenderResult{}, err
	}

	// Budget 0 rule: fail-closed if mandatory groups exist (or AlwaysIncludeNotice requires notice tokens);
	// otherwise emit 0 added evidence tokens.
	if !req.Budget.Unlimited && req.Budget.MaxAddedTokens == 0 {
		if mandatoryCount > 0 || (req.AlwaysIncludeNotice && req.Notice != "") {
			return RenderResult{}, ErrInsufficientBudget
		}
		if req.Budget.MaxTotalContext > 0 && baseTok.Count() > req.Budget.MaxTotalContext {
			return RenderResult{}, ErrInsufficientBudget
		}
		chosen := req.Format
		if chosen == "" || chosen == FormatAdaptive {
			chosen = FormatProse
		}
		var dropped []AtomicFactGroup
		if len(groups) > 0 {
			dropped = append([]AtomicFactGroup(nil), groups...)
		}
		return RenderResult{
			ChosenFormat:        chosen,
			BudgetLabel:         req.Budget.Label(),
			FinalPrompt:         basePrompt,
			BasePromptTokens:    baseTok.Count(),
			TotalTokens:         baseTok.Count(),
			AddedEvidenceTokens: 0,
			NoticeIncluded:      false,
			Tokenization:        baseTok,
			Capabilities:        caps,
			DroppedGroups:       dropped,
		}, nil
	}

	var best *RenderResult
	var comparisons []FormatComparison

	for _, fmtKind := range candidateFormats {
		cand, err := r.evaluateFormat(req, nl, fmtKind, groups, baseTok, tok, caps)
		if err != nil {
			if errors.Is(err, ErrInsufficientBudget) {
				continue
			}
			return RenderResult{}, err
		}
		comparisons = append(comparisons, FormatComparison{
			Format:              fmtKind,
			AdmittedCount:       len(cand.AdmittedGroups),
			TotalTokens:         cand.TotalTokens,
			AddedEvidenceTokens: cand.AddedEvidenceTokens,
		})
		if best == nil ||
			len(cand.AdmittedGroups) > len(best.AdmittedGroups) ||
			(len(cand.AdmittedGroups) == len(best.AdmittedGroups) && cand.TotalTokens < best.TotalTokens) {
			cCopy := cand
			best = &cCopy
		}
	}

	if best == nil {
		return RenderResult{}, ErrInsufficientBudget
	}
	best.Comparisons = comparisons
	return *best, nil
}

func (r *Renderer) evaluateFormat(
	req RenderRequest,
	nl string,
	fmtKind FormatKind,
	groups []AtomicFactGroup,
	baseTok Tokenization,
	tok Tokenizer,
	caps TokenizerCapabilities,
) (RenderResult, error) {
	// Build candidate prefixes from full set down to mandatory-only set, preserving input group order.
	// Mandatory groups are NEVER dropped; optional groups are shed from the tail one by one.
	optionalIndices := make([]int, 0, len(groups))
	for i, g := range groups {
		if !g.Mandatory {
			optionalIndices = append(optionalIndices, i)
		}
	}

	maxDrop := len(optionalIndices)
	if req.Budget.Unlimited {
		// Lossless Full budget must never drop any candidate group.
		maxDrop = 0
	}

	for dropCount := 0; dropCount <= maxDrop; dropCount++ {
		dropSet := make(map[int]struct{}, dropCount)
		for d := 0; d < dropCount; d++ {
			idxToDrop := optionalIndices[len(optionalIndices)-1-d]
			dropSet[idxToDrop] = struct{}{}
		}

		admitted := make([]AtomicFactGroup, 0, len(groups)-dropCount)
		var dropped []AtomicFactGroup
		for i, g := range groups {
			if _, isDropped := dropSet[i]; isDropped {
				dropped = append(dropped, g)
			} else {
				admitted = append(admitted, g)
			}
		}

		includeNotice := req.Notice != "" && (req.AlwaysIncludeNotice || len(dropped) > 0)
		fullPrompt, rawSpans, noticeUsed := assemblePrompt(req, nl, fmtKind, admitted, includeNotice)
		fullTok, err := tok.Tokenize(fullPrompt)
		if err != nil {
			return RenderResult{}, err
		}

		added := fullTok.Count() - baseTok.Count()
		if added < 0 {
			added = 0
		}

		fitsAdded := req.Budget.Unlimited || added <= req.Budget.MaxAddedTokens
		fitsTotal := req.Budget.MaxTotalContext <= 0 || fullTok.Count() <= req.Budget.MaxTotalContext
		if (!fitsAdded || !fitsTotal) && len(admitted) == 0 && includeNotice && !req.AlwaysIncludeNotice {
			// Preserve budget monotonicity when 0 mandatory groups exist and notice alone exceeds a tiny budget > 0.
			fullPrompt, rawSpans, noticeUsed = assemblePrompt(req, nl, fmtKind, nil, false)
			fullTok, err = tok.Tokenize(fullPrompt)
			if err != nil {
				return RenderResult{}, err
			}
			added = fullTok.Count() - baseTok.Count()
			if added < 0 {
				added = 0
			}
			fitsAdded = req.Budget.Unlimited || added <= req.Budget.MaxAddedTokens
			fitsTotal = req.Budget.MaxTotalContext <= 0 || fullTok.Count() <= req.Budget.MaxTotalContext
		}
		if !fitsAdded || !fitsTotal {
			continue
		}

		// Map exact byte intervals to token intervals and verify atomic completeness on every admitted group.
		groupSpans, err := bindAndVerifyGroupSpans(fmtKind, fullPrompt, admitted, rawSpans, fullTok)
		if err != nil {
			return RenderResult{}, err
		}

		return RenderResult{
			ChosenFormat:        fmtKind,
			BudgetLabel:         req.Budget.Label(),
			FinalPrompt:         fullPrompt,
			BasePromptTokens:    baseTok.Count(),
			TotalTokens:         fullTok.Count(),
			AddedEvidenceTokens: added,
			NoticeIncluded:      noticeUsed,
			Tokenization:        fullTok,
			Capabilities:        caps,
			AdmittedGroups:      admitted,
			DroppedGroups:       dropped,
			GroupSpans:          groupSpans,
		}, nil
	}

	return RenderResult{}, ErrInsufficientBudget
}

func detectLineEnding(req RenderRequest) string {
	if req.LineEnding == "\r\n" || req.LineEnding == "\n" {
		return req.LineEnding
	}
	probe := req.Template + req.SystemPrompt + req.UserQuery
	if strings.Contains(probe, "\r\n") {
		withoutCRLF := strings.ReplaceAll(probe, "\r\n", "")
		if !strings.Contains(withoutCRLF, "\n") {
			return "\r\n"
		}
	}
	return "\n"
}

func assemblePrompt(
	req RenderRequest,
	nl string,
	fmtKind FormatKind,
	admitted []AtomicFactGroup,
	includeNotice bool,
) (fullPrompt string, byteSpans [][2]int, noticeUsed bool) {
	evBlock, relSpans := renderEvidenceBlock(fmtKind, admitted, nl)
	noticeText := ""
	if includeNotice && req.Notice != "" {
		noticeText = req.Notice
		noticeUsed = true
	}

	tmpl := req.Template
	if tmpl == "" {
		tmpl = "[System]" + nl + "{{SYSTEM}}" + nl + "{{EVIDENCE}}{{NOTICE}}[Query]" + nl + "{{QUERY}}"
	}

	// Locate exact evidence insertion offset before substituting {{EVIDENCE}}.
	var out strings.Builder
	out.Grow(len(tmpl) + len(req.SystemPrompt) + len(evBlock) + len(noticeText) + len(req.UserQuery) + 32)

	evByteOffset := -1
	evRendered := ""
	if len(admitted) > 0 {
		evRendered = evBlock + nl
	}
	noticeRendered := ""
	if noticeUsed {
		noticeRendered = "[Notice] " + escapeInlineNewlines(noticeText) + nl
	}

	rest := tmpl
	for len(rest) > 0 {
		nextIdx := -1
		nextTag := ""
		for _, tag := range []string{"{{SYSTEM}}", "{{EVIDENCE}}", "{{NOTICE}}", "{{QUERY}}"} {
			if idx := strings.Index(rest, tag); idx >= 0 && (nextIdx == -1 || idx < nextIdx) {
				nextIdx = idx
				nextTag = tag
			}
		}
		if nextIdx < 0 {
			out.WriteString(rest)
			break
		}
		out.WriteString(rest[:nextIdx])
		switch nextTag {
		case "{{SYSTEM}}":
			out.WriteString(req.SystemPrompt)
		case "{{EVIDENCE}}":
			if evByteOffset < 0 {
				evByteOffset = out.Len()
			}
			out.WriteString(evRendered)
		case "{{NOTICE}}":
			out.WriteString(noticeRendered)
		case "{{QUERY}}":
			out.WriteString(req.UserQuery)
		}
		rest = rest[nextIdx+len(nextTag):]
	}

	if evByteOffset < 0 && len(admitted) > 0 {
		out.WriteString(nl)
		evByteOffset = out.Len()
		out.WriteString(evRendered)
	}
	if !strings.Contains(tmpl, "{{NOTICE}}") && noticeUsed {
		out.WriteString(noticeRendered)
	}

	finalStr := out.String()
	absSpans := make([][2]int, len(relSpans))
	for i, sp := range relSpans {
		absSpans[i] = [2]int{evByteOffset + sp[0], evByteOffset + sp[1]}
	}
	return finalStr, absSpans, noticeUsed
}

func renderEvidenceBlock(fmtKind FormatKind, groups []AtomicFactGroup, nl string) (string, [][2]int) {
	if len(groups) == 0 {
		return "", nil
	}
	var b strings.Builder
	spans := make([][2]int, len(groups))

	switch fmtKind {
	case FormatProse:
		b.WriteString("[Evidence]")
		b.WriteString(nl)
		for i, g := range groups {
			if i > 0 {
				b.WriteString(nl)
			}
			start := b.Len()
			b.WriteString("- Fact ")
			b.WriteString(escapeInline(g.FactID))
			b.WriteString(" (rev=")
			b.WriteString(escapeInline(g.RevDigest))
			b.WriteString("): For entity \"")
			b.WriteString(escapeInline(g.Entity))
			b.WriteString("\", attribute \"")
			b.WriteString(escapeInline(g.Attribute))
			b.WriteString("\" has polarity=")
			b.WriteString(escapeInline(g.Polarity))
			b.WriteString(", value=\"")
			b.WriteString(escapeInline(g.Value))
			b.WriteString("\", unit=\"")
			b.WriteString(escapeInline(g.Unit))
			b.WriteString("\", exception=\"")
			b.WriteString(escapeInline(g.Exception))
			b.WriteString("\", provenance=")
			b.WriteString(escapeInline(g.ProvenanceURI))
			b.WriteString("@")
			b.WriteString(escapeInline(g.ProvenanceRev))
			b.WriteString("#")
			b.WriteString(strconv.FormatInt(g.ByteSpan[0], 10))
			b.WriteString(":")
			b.WriteString(strconv.FormatInt(g.ByteSpan[1], 10))
			b.WriteString(".")
			spans[i] = [2]int{start, b.Len()}
		}

	case FormatFactDSL:
		b.WriteString("[FactDSL v1 | atomic-tuple-grammar: fact(id=ID,rev=REV,e=ENTITY,a=ATTR,pol=POLARITY,v=VALUE,u=UNIT,exc=EXCEPTION,src=URI@PROV_REV#START:END)]")
		b.WriteString(nl)
		for i, g := range groups {
			if i > 0 {
				b.WriteString(nl)
			}
			start := b.Len()
			b.WriteString("fact(id=")
			b.WriteString(escapeDSL(g.FactID))
			b.WriteString(",rev=")
			b.WriteString(escapeDSL(g.RevDigest))
			b.WriteString(",e=")
			b.WriteString(escapeDSL(g.Entity))
			b.WriteString(",a=")
			b.WriteString(escapeDSL(g.Attribute))
			b.WriteString(",pol=")
			b.WriteString(escapeDSL(g.Polarity))
			b.WriteString(",v=")
			b.WriteString(escapeDSL(g.Value))
			b.WriteString(",u=")
			b.WriteString(escapeDSL(g.Unit))
			b.WriteString(",exc=")
			b.WriteString(escapeDSL(g.Exception))
			b.WriteString(",src=")
			b.WriteString(escapeDSL(g.ProvenanceURI))
			b.WriteByte('@')
			b.WriteString(escapeDSL(g.ProvenanceRev))
			b.WriteByte('#')
			b.WriteString(strconv.FormatInt(g.ByteSpan[0], 10))
			b.WriteByte(':')
			b.WriteString(strconv.FormatInt(g.ByteSpan[1], 10))
			b.WriteByte(')')
			spans[i] = [2]int{start, b.Len()}
		}

	case FormatTSV:
		b.WriteString("[FactTable TSV v1 | atomic-table-contract: every row carries complete polarity, unit, exception, and provenance; tab and newline characters inside cells are backslash-escaped]")
		b.WriteString(nl)
		b.WriteString("fact_id\trev_digest\tentity\tattribute\tpolarity\tvalue\tunit\texception\tprovenance_uri\tprovenance_rev\tbyte_span")
		b.WriteString(nl)
		for i, g := range groups {
			if i > 0 {
				b.WriteString(nl)
			}
			start := b.Len()
			b.WriteString(escapeTSV(g.FactID))
			b.WriteByte('\t')
			b.WriteString(escapeTSV(g.RevDigest))
			b.WriteByte('\t')
			b.WriteString(escapeTSV(g.Entity))
			b.WriteByte('\t')
			b.WriteString(escapeTSV(g.Attribute))
			b.WriteByte('\t')
			b.WriteString(escapeTSV(g.Polarity))
			b.WriteByte('\t')
			b.WriteString(escapeTSV(g.Value))
			b.WriteByte('\t')
			b.WriteString(escapeTSV(g.Unit))
			b.WriteByte('\t')
			b.WriteString(escapeTSV(g.Exception))
			b.WriteByte('\t')
			b.WriteString(escapeTSV(g.ProvenanceURI))
			b.WriteByte('\t')
			b.WriteString(escapeTSV(g.ProvenanceRev))
			b.WriteByte('\t')
			b.WriteString(strconv.FormatInt(g.ByteSpan[0], 10))
			b.WriteByte(':')
			b.WriteString(strconv.FormatInt(g.ByteSpan[1], 10))
			spans[i] = [2]int{start, b.Len()}
		}
	}

	return b.String(), spans
}

func bindAndVerifyGroupSpans(
	fmtKind FormatKind,
	fullPrompt string,
	admitted []AtomicFactGroup,
	rawSpans [][2]int,
	tok Tokenization,
) ([]GroupSpan, error) {
	if len(admitted) != len(rawSpans) {
		return nil, ErrAtomicConstraintBroken
	}
	if len(admitted) == 0 {
		return nil, nil
	}
	if tok.ByteSpans != nil && len(tok.ByteSpans) != len(tok.IDs) {
		return nil, fmt.Errorf("%w: tokenizer ByteSpans/IDs length mismatch (%d != %d)", ErrAtomicConstraintBroken, len(tok.ByteSpans), len(tok.IDs))
	}

	out := make([]GroupSpan, len(admitted))
	for i, g := range admitted {
		bs, be := rawSpans[i][0], rawSpans[i][1]
		if bs < 0 || be <= bs || be > len(fullPrompt) {
			return nil, ErrAtomicConstraintBroken
		}
		slice := fullPrompt[bs:be]
		if !verifyAtomicSliceContainsQualifiers(fmtKind, slice, g) {
			return nil, fmt.Errorf("%w: fact_id=%s rev=%s", ErrAtomicConstraintBroken, g.FactID, g.RevDigest)
		}

		tStart := 0
		tEnd := len(tok.IDs)
		if tok.ByteSpans != nil {
			tStart = -1
			tEnd = -1
			covLo := -1
			covHi := -1
			for tIdx, tsp := range tok.ByteSpans {
				// Any token overlapping >= 1 byte of [bs, be) (or an interior zero-width special token) belongs to token_span.
				posOverlap := tsp[1] > tsp[0] && tsp[1] > bs && tsp[0] < be
				zeroInterior := tsp[0] == tsp[1] && tsp[0] > bs && tsp[0] < be
				if posOverlap || zeroInterior {
					if tStart < 0 {
						tStart = tIdx
					}
					tEnd = tIdx + 1
					if posOverlap {
						segLo := max(bs, tsp[0])
						segHi := min(be, tsp[1])
						if covLo < 0 {
							covLo = segLo
							covHi = segHi
						} else if segLo <= covHi {
							if segHi > covHi {
								covHi = segHi
							}
						}
					}
				}
			}
			if tStart < 0 || tEnd <= tStart || covLo != bs || covHi != be {
				return nil, fmt.Errorf("%w: incomplete token byte-span coverage [%d,%d) vs [%d,%d) for fact_id=%s",
					ErrAtomicConstraintBroken, covLo, covHi, bs, be, g.FactID)
			}
		} else if len(tok.IDs) == 0 {
			return nil, fmt.Errorf("%w: empty token stream for non-empty admitted group fact_id=%s", ErrAtomicConstraintBroken, g.FactID)
		}

		out[i] = GroupSpan{
			FactID:              g.FactID,
			RevDigest:           g.RevDigest,
			ByteStart:           bs,
			ByteEnd:             be,
			TokenStart:          tStart,
			TokenEnd:            tEnd,
			CompleteAtomicGroup: true,
		}
	}
	return out, nil
}

func verifyAtomicSliceContainsQualifiers(fmtKind FormatKind, renderedSlice string, g AtomicFactGroup) bool {
	esc := escapeTSV
	switch fmtKind {
	case FormatProse:
		esc = escapeInline
	case FormatFactDSL:
		esc = escapeDSL
	case FormatTSV:
		esc = escapeTSV
	}
	spanTag := strconv.FormatInt(g.ByteSpan[0], 10) + ":" + strconv.FormatInt(g.ByteSpan[1], 10)
	checks := []string{
		esc(g.FactID),
		esc(g.RevDigest),
		esc(g.Entity),
		esc(g.Attribute),
		esc(g.Polarity),
		esc(g.Value),
		esc(g.Unit),
		esc(g.Exception),
		esc(g.ProvenanceURI),
		esc(g.ProvenanceRev),
		spanTag,
	}
	for _, want := range checks {
		if want == "" {
			continue
		}
		if !strings.Contains(renderedSlice, want) {
			return false
		}
	}
	return true
}

func escapeInlineNewlines(s string) string {
	r := strings.ReplaceAll(s, "\r", `\r`)
	return strings.ReplaceAll(r, "\n", `\n`)
}

func escapeInline(s string) string {
	r := strings.ReplaceAll(s, `\`, `\\`)
	r = strings.ReplaceAll(r, `"`, `\"`)
	r = strings.ReplaceAll(r, "\r", `\r`)
	return strings.ReplaceAll(r, "\n", `\n`)
}

func escapeTSV(s string) string {
	r := strings.ReplaceAll(s, `\`, `\\`)
	r = strings.ReplaceAll(r, "\t", `\t`)
	r = strings.ReplaceAll(r, "\r", `\r`)
	return strings.ReplaceAll(r, "\n", `\n`)
}

func escapeDSL(s string) string {
	r := escapeTSV(s)
	for _, ch := range []string{",", "(", ")", "="} {
		r = strings.ReplaceAll(r, ch, `\`+ch)
	}
	return r
}
