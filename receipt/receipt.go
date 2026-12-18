package receipt

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"os"
	"path/filepath"
	"sort"
	"sync"

	"github.com/RNA4219/uketori/factlog"
	"github.com/RNA4219/uketori/render"
)

var (
	// ErrReceiptNotFound indicates no prepared manifest exists for (request_id, attempt).
	ErrReceiptNotFound = errors.New("receipt: manifest not found for request_id and attempt")
	// ErrAttemptRegression indicates a prepare call reused or decreased attempt with a different manifest.
	ErrAttemptRegression = errors.New("receipt: stale or conflicting attempt number (increment attempt+1)")
	// ErrManifestMutated indicates the payload or token sequence changed after Prepare.
	ErrManifestMutated = errors.New("receipt: post-prepare payload mutation or truncation detected (re-prepare with attempt+1)")
	// ErrReceiptInvalidated indicates an operation targeted an already invalidated receipt.
	ErrReceiptInvalidated = errors.New("receipt: receipt is invalidated")
	// ErrTokenDigestMismatch indicates consumer-reported accepted_token_digest or token count did not match FinalManifest.
	ErrTokenDigestMismatch = errors.New("receipt: consumer accepted_token_digest or token count mismatch")
	// ErrEpochMismatch indicates permission_epoch or context_epoch changed or mismatched FinalManifest.
	ErrEpochMismatch = errors.New("receipt: permission or context epoch mismatch or revoked")
	// ErrConflictingAck indicates a duplicate admission ACK contradicted an already admitted receipt.
	ErrConflictingAck = errors.New("receipt: conflicting duplicate admission ACK")
	// ErrCorruptReceiptJournal indicates a CRC32 or JSON framing failure in receipts.jsonl.
	ErrCorruptReceiptJournal = errors.New("receipt: corrupt receipt journal (fail-closed)")
)

// State enumerates the Two-Phase Delivery receipt states.
type State string

const (
	StatePrepared       State = "PREPARED"
	StateDispatched     State = "DISPATCHED"
	StateAdmitted       State = "ADMITTED"
	StateUnverifiedSent State = "UNVERIFIED_SENT"
	StateInvalidated    State = "INVALIDATED"
)

// AdmittedFact identifies one atomic fact revision verified inside an L3_ADMITTED final payload.
type AdmittedFact struct {
	FactID     string `json:"fact_id"`
	RevDigest  string `json:"rev_digest"`
	ByteStart  int    `json:"byte_start"`
	ByteEnd    int    `json:"byte_end"`
	TokenStart int    `json:"token_start"`
	TokenEnd   int    `json:"token_end"`
}

// FinalManifest captures the immutable post-template, post-notice, post-truncation prompt commitment.
type FinalManifest struct {
	RequestID           string             `json:"request_id"`
	Attempt             uint64             `json:"attempt"`
	SnapshotSeq         uint64             `json:"snapshot_seq"`
	ValidAt             int64              `json:"valid_at"`
	Scope               string             `json:"scope"`
	PermissionEpoch     uint64             `json:"permission_epoch"`
	ContextEpoch        uint64             `json:"context_epoch"`
	ModelID             string             `json:"model_id,omitempty"`
	BackendRevision     string             `json:"backend_revision,omitempty"`
	TokenizerID         string             `json:"tokenizer_id"`
	TokenizerExact      bool               `json:"tokenizer_exact"`
	PayloadSHA256       string             `json:"payload_sha256"`
	PayloadByteLen      int                `json:"payload_byte_len"`
	TotalTokens         int                `json:"total_tokens"`
	CompleteTokenDigest string             `json:"complete_token_digest"`
	GroupSpans          []render.GroupSpan `json:"group_spans"`
	ManifestDigest      string             `json:"manifest_digest"`
}

// ComputeDigest returns a deterministic SHA-256 commitment over all FinalManifest fields.
func (m FinalManifest) ComputeDigest() string {
	h := sha256.New()
	h.Write([]byte("uketori:manifest:v1\x00"))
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
	writeStr(m.RequestID)
	writeU64(m.Attempt)
	writeU64(m.SnapshotSeq)
	writeU64(uint64(m.ValidAt))
	writeStr(m.Scope)
	writeU64(m.PermissionEpoch)
	writeU64(m.ContextEpoch)
	writeStr(m.ModelID)
	writeStr(m.BackendRevision)
	writeStr(m.TokenizerID)
	if m.TokenizerExact {
		h.Write([]byte{1})
	} else {
		h.Write([]byte{0})
	}
	writeStr(m.PayloadSHA256)
	writeU64(uint64(m.PayloadByteLen))
	writeU64(uint64(m.TotalTokens))
	writeStr(m.CompleteTokenDigest)
	writeU64(uint64(len(m.GroupSpans)))
	for _, sp := range m.GroupSpans {
		writeStr(sp.FactID)
		writeStr(sp.RevDigest)
		writeU64(uint64(sp.ByteStart))
		writeU64(uint64(sp.ByteEnd))
		writeU64(uint64(sp.TokenStart))
		writeU64(uint64(sp.TokenEnd))
		if sp.CompleteAtomicGroup {
			h.Write([]byte{1})
		} else {
			h.Write([]byte{0})
		}
	}
	sum := h.Sum(nil)
	return hex.EncodeToString(sum)
}

// DeliveryReceipt tracks the lifecycle and epistemic AssuranceLevel of one (request_id, attempt) commitment.
type DeliveryReceipt struct {
	Manifest           FinalManifest  `json:"manifest"`
	State              State          `json:"state"`
	Assurance          AssuranceLevel `json:"assurance"`
	AdapterID          string         `json:"adapter_id,omitempty"`
	AdmittedFacts      []AdmittedFact `json:"admitted_facts"`
	DuplicateAckCount  int            `json:"duplicate_ack_count,omitempty"`
	InvalidationReason string         `json:"invalidation_reason,omitempty"`
}

// PrepareRequest creates a FinalManifest after render.Render finishes all wrapping, notices, and truncation.
type PrepareRequest struct {
	RequestID       string
	Attempt         uint64
	SnapshotSeq     uint64
	ValidAt         int64
	Scope           string
	PermissionEpoch uint64
	ContextEpoch    uint64
	ModelID         string
	BackendRevision string
	Rendered        render.RenderResult
}

// AdmissionAck represents the downstream consumer's final input acceptance confirmation.
// For strict L3_ADMITTED assurance, prefer RecordAdmissionWithAttestation using an in-engine ConsumerAttestation.
type AdmissionAck struct {
	RequestID           string               `json:"request_id"`
	Attempt             uint64               `json:"attempt"`
	AcceptedTokenDigest string               `json:"accepted_token_digest"`
	AcceptedTokenCount  int                  `json:"accepted_token_count,omitempty"`
	AcceptedByteLen     int                  `json:"accepted_byte_len,omitempty"`
	PermissionEpoch     uint64               `json:"permission_epoch"`
	ContextEpoch        uint64               `json:"context_epoch"`
	ConsumerVerified    bool                 `json:"consumer_verified"`
	Attestation         *ConsumerAttestation `json:"attestation,omitempty"`
}

type receiptKey struct {
	RequestID string
	Attempt   uint64
}

type journalEntry struct {
	Kind         string           `json:"kind"` // "receipt" | "scope_epoch" | "context_epoch"
	Receipt      *DeliveryReceipt `json:"receipt,omitempty"`
	Scope        string           `json:"scope,omitempty"`
	Epoch        uint64           `json:"epoch,omitempty"`
	ContextEpoch uint64           `json:"context_epoch,omitempty"`
	CRC32        uint32           `json:"crc32"`
}

// Store manages Two-Phase Delivery receipts in memory or backed by an append-only CRC32 journal.
type Store struct {
	mu                sync.RWMutex
	journalPath       string
	file              *os.File
	didTruncateTail   bool
	liveEpochSource   func(scope string) uint64
	receipts          map[receiptKey]*DeliveryReceipt
	highestByReq      map[string]uint64
	scopeEpochs       map[string]uint64
	contextEpoch      uint64
}

// NewMemoryStore creates an in-memory Two-Phase Delivery receipt store.
func NewMemoryStore() *Store {
	return &Store{
		receipts:     make(map[receiptKey]*DeliveryReceipt),
		highestByReq: make(map[string]uint64),
		scopeEpochs:  make(map[string]uint64),
		contextEpoch: 1,
	}
}

// OpenStore opens or recovers a durable receipt store backed by <dir>/receipts.jsonl.
// Crash recovery truncates ONLY an incomplete torn trailing line (missing final newline at EOF)
// and fails closed (ErrCorruptReceiptJournal) on any mid-journal checksum or JSON corruption.
func OpenStore(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	jPath := filepath.Join(dir, "receipts.jsonl")
	s := NewMemoryStore()
	s.journalPath = jPath

	if err := s.replayJournal(true); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(jPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, err
	}
	s.file = f
	return s, nil
}

// BindPermissionEpochSource attaches a live authoritative scope-epoch oracle (e.g., factlog.Log.ScopeEpoch)
// so both MarkDispatched (pre-dispatch) and RecordAdmission (pre-admit) re-verify current permissions!
func (s *Store) BindPermissionEpochSource(fn func(scope string) uint64) {
	s.mu.Lock()
	s.liveEpochSource = fn
	s.mu.Unlock()
}

// DidTruncateIncompleteTail reports whether receipt journal crash recovery truncated a torn trailing line.
func (s *Store) DidTruncateIncompleteTail() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.didTruncateTail
}

// Close closes the underlying journal file handle if disk-backed.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.file == nil {
		return nil
	}
	err := s.file.Close()
	s.file = nil
	return err
}

// Verify checks the integrity of every journal entry on disk without allowing tail truncation.
func (s *Store) Verify() error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.journalPath == "" {
		return nil
	}
	tmp := NewMemoryStore()
	tmp.journalPath = s.journalPath
	return tmp.replayJournal(false)
}

func (s *Store) replayJournal(allowTornTail bool) error {
	data, err := os.ReadFile(s.journalPath)
	if errors.Is(err, os.ErrNotExist) || len(data) == 0 {
		return nil
	}
	if err != nil {
		return err
	}

	offset := 0
	lineNo := 0
	for offset < len(data) {
		lineNo++
		nlIdx := bytes.IndexByte(data[offset:], '\n')
		hasNewline := nlIdx >= 0
		var rawLine []byte
		nextOffset := len(data)
		if hasNewline {
			rawLine = data[offset : offset+nlIdx]
			nextOffset = offset + nlIdx + 1
		} else {
			rawLine = data[offset:]
		}

		trimmed := bytes.TrimSpace(rawLine)
		if len(trimmed) == 0 {
			offset = nextOffset
			continue
		}

		var entry journalEntry
		decodeErr := factlog.DecodeStrictJSON(trimmed, &entry)
		crcOK := false
		if decodeErr == nil {
			gotCRC := entry.CRC32
			entry.CRC32 = 0
			wantCRC, cErr := computeEntryCRC(entry)
			if cErr == nil && gotCRC == wantCRC {
				entry.CRC32 = gotCRC
				crcOK = true
			}
		}

		if decodeErr != nil || !crcOK {
			// Only an incomplete unterminated final line at EOF may be truncated during crash recovery.
			if allowTornTail && !hasNewline && nextOffset == len(data) {
				if err := os.Truncate(s.journalPath, int64(offset)); err != nil {
					return err
				}
				s.didTruncateTail = true
				return nil
			}
			return fmt.Errorf("%w: corruption on line %d", ErrCorruptReceiptJournal, lineNo)
		}

		s.applyJournalEntryLocked(entry)
		offset = nextOffset
	}
	return nil
}

func (s *Store) applyJournalEntryLocked(entry journalEntry) {
	switch entry.Kind {
	case "receipt":
		if entry.Receipt == nil {
			return
		}
		cp := cloneReceipt(entry.Receipt)
		rk := receiptKey{RequestID: cp.Manifest.RequestID, Attempt: cp.Manifest.Attempt}
		s.receipts[rk] = cp
		if cp.Manifest.Attempt > s.highestByReq[cp.Manifest.RequestID] {
			s.highestByReq[cp.Manifest.RequestID] = cp.Manifest.Attempt
		}
		if cp.Manifest.PermissionEpoch > s.scopeEpochs[cp.Manifest.Scope] {
			s.scopeEpochs[cp.Manifest.Scope] = cp.Manifest.PermissionEpoch
		}
		if cp.Manifest.ContextEpoch > s.contextEpoch {
			s.contextEpoch = cp.Manifest.ContextEpoch
		}
	case "scope_epoch":
		s.revokeScopeEpochLocked(entry.Scope, entry.Epoch)
	case "context_epoch":
		s.advanceContextEpochLocked(entry.ContextEpoch)
	}
}

func (s *Store) persistEntryLocked(entry journalEntry) error {
	if s.file == nil {
		return nil
	}
	entry.CRC32 = 0
	crc, err := computeEntryCRC(entry)
	if err != nil {
		return err
	}
	entry.CRC32 = crc
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(entry); err != nil {
		return err
	}
	if _, err := s.file.Write(buf.Bytes()); err != nil {
		return err
	}
	return s.file.Sync()
}

func computeEntryCRC(entry journalEntry) (uint32, error) {
	entry.CRC32 = 0
	b, err := json.Marshal(entry)
	if err != nil {
		return 0, err
	}
	return crc32.ChecksumIEEE(b), nil
}

// ScopePermissionEpoch returns the active permission epoch for scope (minimum 1),
// consulting any bound live permission source as well.
func (s *Store) ScopePermissionEpoch(scope string) uint64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.effectiveScopeEpochLocked(scope)
}

func (s *Store) scopeEpochLocked(scope string) uint64 {
	if ep, ok := s.scopeEpochs[scope]; ok && ep >= 1 {
		return ep
	}
	return 1
}

func (s *Store) effectiveScopeEpochLocked(scope string) uint64 {
	ep := s.scopeEpochLocked(scope)
	if s.liveEpochSource != nil {
		if live := s.liveEpochSource(scope); live > ep {
			ep = live
		}
	}
	return ep
}

// ContextEpoch returns the current active context/session epoch (minimum 1).
func (s *Store) ContextEpoch() uint64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.contextEpoch < 1 {
		return 1
	}
	return s.contextEpoch
}

// Prepare commits a FinalManifest in state PREPARED with 0 admitted facts and L0/L1 assurance.
func (s *Store) Prepare(req PrepareRequest) (*DeliveryReceipt, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if req.RequestID == "" || req.Attempt == 0 || req.Scope == "" {
		return nil, errors.New("receipt: request_id, attempt >= 1, and scope are required")
	}
	tokID := req.Rendered.Tokenization.TokenizerID
	tokDigest := req.Rendered.Tokenization.CompleteTokenDigest
	if tokID == "" || tokDigest == "" {
		return nil, errors.New("receipt: rendered tokenization and complete_token_digest are required")
	}

	activeScopeEp := s.effectiveScopeEpochLocked(req.Scope)
	permEpoch := req.PermissionEpoch
	if permEpoch == 0 {
		permEpoch = activeScopeEp
	}
	if permEpoch < activeScopeEp {
		return nil, fmt.Errorf("%w: prepare permission_epoch %d < active %d", ErrEpochMismatch, permEpoch, activeScopeEp)
	}
	if permEpoch > s.scopeEpochs[req.Scope] {
		s.scopeEpochs[req.Scope] = permEpoch
	}

	ctxEpoch := req.ContextEpoch
	if ctxEpoch == 0 {
		ctxEpoch = s.contextEpoch
	}
	if ctxEpoch < s.contextEpoch {
		return nil, fmt.Errorf("%w: prepare context_epoch %d < active %d", ErrEpochMismatch, ctxEpoch, s.contextEpoch)
	}
	if ctxEpoch > s.contextEpoch {
		s.contextEpoch = ctxEpoch
	}

	pSum := sha256.Sum256([]byte(req.Rendered.FinalPrompt))
	spans := make([]render.GroupSpan, len(req.Rendered.GroupSpans))
	copy(spans, req.Rendered.GroupSpans)

	tokExact := req.Rendered.Capabilities.IsExact()
	prepAssurance := L0_ESTIMATED
	if tokExact {
		prepAssurance = L1_TOKENIZED
	}

	manifest := FinalManifest{
		RequestID:           req.RequestID,
		Attempt:             req.Attempt,
		SnapshotSeq:         req.SnapshotSeq,
		ValidAt:             req.ValidAt,
		Scope:               req.Scope,
		PermissionEpoch:     permEpoch,
		ContextEpoch:        ctxEpoch,
		ModelID:             req.ModelID,
		BackendRevision:     req.BackendRevision,
		TokenizerID:         tokID,
		TokenizerExact:      tokExact,
		PayloadSHA256:       hex.EncodeToString(pSum[:]),
		PayloadByteLen:      len(req.Rendered.FinalPrompt),
		TotalTokens:         req.Rendered.TotalTokens,
		CompleteTokenDigest: tokDigest,
		GroupSpans:          spans,
	}
	manifest.ManifestDigest = manifest.ComputeDigest()

	rk := receiptKey{RequestID: req.RequestID, Attempt: req.Attempt}
	if existing, exists := s.receipts[rk]; exists {
		if existing.Manifest.ManifestDigest == manifest.ManifestDigest {
			return cloneReceipt(existing), nil
		}
		return nil, ErrAttemptRegression
	}
	if highest := s.highestByReq[req.RequestID]; req.Attempt <= highest {
		return nil, ErrAttemptRegression
	}

	for prevAtt := uint64(1); prevAtt < req.Attempt; prevAtt++ {
		prevKey := receiptKey{RequestID: req.RequestID, Attempt: prevAtt}
		if prevRec, ok := s.receipts[prevKey]; ok {
			if prevRec.State == StatePrepared || prevRec.State == StateDispatched {
				prevRec.State = StateInvalidated
				prevRec.AdmittedFacts = nil
				prevRec.InvalidationReason = fmt.Sprintf("superseded by attempt %d", req.Attempt)
				if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: prevRec}); err != nil {
					return nil, err
				}
			}
		}
	}

	rec := &DeliveryReceipt{
		Manifest:      manifest,
		State:         StatePrepared,
		Assurance:     prepAssurance,
		AdmittedFacts: nil,
	}
	if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
		return nil, err
	}
	s.receipts[rk] = rec
	s.highestByReq[req.RequestID] = req.Attempt
	return cloneReceipt(rec), nil
}

// VerifyOutgoingPayload checks that the exact payload leaving for dispatch has not been mutated,
// wrapped, or truncated after Prepare.
func (s *Store) VerifyOutgoingPayload(requestID string, attempt uint64, actualPrompt string, tok render.Tokenizer) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	rec, ok := s.receipts[receiptKey{RequestID: requestID, Attempt: attempt}]
	if !ok {
		return ErrReceiptNotFound
	}
	if rec.State == StateInvalidated {
		return ErrReceiptInvalidated
	}

	pSum := sha256.Sum256([]byte(actualPrompt))
	pHex := hex.EncodeToString(pSum[:])
	mutated := len(actualPrompt) != rec.Manifest.PayloadByteLen || pHex != rec.Manifest.PayloadSHA256

	if !mutated && tok != nil {
		tRes, err := tok.Tokenize(actualPrompt)
		if err != nil || tRes.CompleteTokenDigest != rec.Manifest.CompleteTokenDigest || tRes.Count() != rec.Manifest.TotalTokens {
			mutated = true
		}
	}

	if mutated {
		rec.State = StateInvalidated
		rec.AdmittedFacts = nil
		rec.InvalidationReason = "post-prepare payload mutation or truncation"
		_ = s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec})
		return ErrManifestMutated
	}
	return nil
}

// MarkDispatched performs a live pre-dispatch permission/context epoch re-check (Property 6) and records
// network transmission. Backends without verifiable in-engine digest attestation advance to UNVERIFIED_SENT (L2).
func (s *Store) MarkDispatched(requestID string, attempt uint64, verifiableConsumer bool) (*DeliveryReceipt, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	rec, ok := s.receipts[receiptKey{RequestID: requestID, Attempt: attempt}]
	if !ok {
		return nil, ErrReceiptNotFound
	}
	if rec.State == StateInvalidated {
		return cloneReceipt(rec), ErrReceiptInvalidated
	}

	// Pre-dispatch live permission & context epoch re-check (Formal Property 6).
	activePerm := s.effectiveScopeEpochLocked(rec.Manifest.Scope)
	if rec.Manifest.PermissionEpoch != activePerm || rec.Manifest.ContextEpoch != s.contextEpoch {
		rec.State = StateInvalidated
		rec.AdmittedFacts = nil
		rec.InvalidationReason = "permission or context epoch revoked prior to dispatch"
		_ = s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec})
		return cloneReceipt(rec), ErrEpochMismatch
	}

	if rec.State == StateAdmitted {
		return cloneReceipt(rec), nil
	}

	if verifiableConsumer {
		rec.State = StateDispatched
	} else {
		rec.State = StateUnverifiedSent
	}
	if rec.Assurance < L2_DISPATCHED {
		rec.Assurance = L2_DISPATCHED
	}
	rec.AdmittedFacts = nil
	if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
		return nil, err
	}
	return cloneReceipt(rec), nil
}

// RecordAdmissionWithAttestation verifies a typed ConsumerAttestation witness and enforces the v2.1 P0 rule:
//   - Stock HTTP adapters reporting L2_TIMINGS_OBSERVED (equal token count without in-engine token-sequence digest)
//     NEVER enter ADMITTED; they cap out at UNVERIFIED_SENT with 0 facts marked admitted (or INVALIDATED if truncated).
//   - Only a valid L3_ADMITTED in-engine attestation whose post-template, post-special-token, post-truncation
//     token-sequence SHA-256 and token count match FinalManifest advances to ADMITTED!
func (s *Store) RecordAdmissionWithAttestation(att ConsumerAttestation) (*DeliveryReceipt, error) {
	if err := att.VerifyWitness(); err != nil {
		return nil, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	rk := receiptKey{RequestID: att.RequestID, Attempt: att.Attempt}
	rec, ok := s.receipts[rk]
	if !ok {
		return nil, ErrReceiptNotFound
	}
	if rec.State == StateInvalidated {
		return cloneReceipt(rec), ErrReceiptInvalidated
	}

	m := rec.Manifest

	// Idempotent duplicate L3 attestation check BEFORE mutation (Formal Property 3).
	if rec.State == StateAdmitted {
		if att.Assurance >= L3_ADMITTED &&
			att.AcceptedTokenDigest == m.CompleteTokenDigest &&
			att.AcceptedTokenCount == m.TotalTokens &&
			att.PermissionEpoch == m.PermissionEpoch &&
			att.ContextEpoch == m.ContextEpoch &&
			!att.ServerTruncated {
			rec.DuplicateAckCount++
			if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
				return nil, err
			}
			return cloneReceipt(rec), nil
		}
		return cloneReceipt(rec), ErrConflictingAck
	}

	// Pre-admit live permission & context epoch re-check (Formal Property 6).
	activePermEpoch := s.effectiveScopeEpochLocked(m.Scope)
	if att.PermissionEpoch != m.PermissionEpoch || m.PermissionEpoch != activePermEpoch ||
		att.ContextEpoch != m.ContextEpoch || m.ContextEpoch != s.contextEpoch {
		rec.State = StateInvalidated
		rec.AdmittedFacts = nil
		rec.InvalidationReason = "epoch mismatch or revoked before admission"
		_ = s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec})
		return cloneReceipt(rec), ErrEpochMismatch
	}

	// Server-side truncation or token-count mismatch ALWAYS invalidates (even at L2!).
	if att.ServerTruncated || (att.AcceptedTokenCount > 0 && att.AcceptedTokenCount != m.TotalTokens) ||
		(att.AcceptedByteLen > 0 && att.AcceptedByteLen != m.PayloadByteLen) {
		rec.State = StateInvalidated
		rec.AdmittedFacts = nil
		rec.AdapterID = att.AdapterID
		rec.InvalidationReason = "server truncation or accepted token/byte count mismatch"
		_ = s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec})
		return cloneReceipt(rec), ErrTokenDigestMismatch
	}

	// CRITICAL v2.1 P0 RULE: L2_TIMINGS_OBSERVED (token count match without in-engine token array digest)
	// caps out at UNVERIFIED_SENT with 0 facts marked admitted!
	if att.Assurance < L3_ADMITTED {
		rec.State = StateUnverifiedSent
		rec.Assurance = L2_TIMINGS_OBSERVED
		rec.AdapterID = att.AdapterID
		rec.AdmittedFacts = nil
		if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
			return nil, err
		}
		return cloneReceipt(rec), nil
	}

	// L3_ADMITTED check: TokenizerID, exact token count, and exact SHA256(final_accepted_token_ids) MUST match!
	if (att.TokenizerID != "" && att.TokenizerID != m.TokenizerID) ||
		att.AcceptedTokenCount != m.TotalTokens ||
		att.AcceptedTokenDigest == "" ||
		att.AcceptedTokenDigest != m.CompleteTokenDigest {
		rec.State = StateInvalidated
		rec.AdmittedFacts = nil
		rec.AdapterID = att.AdapterID
		rec.InvalidationReason = "in-engine post-template token sequence digest mismatch"
		_ = s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec})
		return cloneReceipt(rec), ErrTokenDigestMismatch
	}

	admitted := extractEligibleCompleteGroups(m, m.PayloadByteLen, m.TotalTokens)
	rec.State = StateAdmitted
	rec.Assurance = L3_ADMITTED
	rec.AdapterID = att.AdapterID
	rec.AdmittedFacts = admitted
	if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
		return nil, err
	}
	return cloneReceipt(rec), nil
}

// RecordAdmission processes an AdmissionAck (delegating to RecordAdmissionWithAttestation when an
// adapter attestation witness is attached).
func (s *Store) RecordAdmission(ack AdmissionAck) (*DeliveryReceipt, error) {
	if ack.Attestation != nil {
		return s.RecordAdmissionWithAttestation(*ack.Attestation)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	rk := receiptKey{RequestID: ack.RequestID, Attempt: ack.Attempt}
	rec, ok := s.receipts[rk]
	if !ok {
		return nil, ErrReceiptNotFound
	}
	if rec.State == StateInvalidated {
		return cloneReceipt(rec), ErrReceiptInvalidated
	}

	if !ack.ConsumerVerified {
		rec.State = StateUnverifiedSent
		if rec.Assurance < L2_TIMINGS_OBSERVED {
			rec.Assurance = L2_TIMINGS_OBSERVED
		}
		rec.AdmittedFacts = nil
		if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
			return nil, err
		}
		return cloneReceipt(rec), nil
	}

	m := rec.Manifest
	if rec.State == StateAdmitted {
		if ack.AcceptedTokenDigest == m.CompleteTokenDigest &&
			ack.PermissionEpoch == m.PermissionEpoch &&
			ack.ContextEpoch == m.ContextEpoch {
			rec.DuplicateAckCount++
			if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
				return nil, err
			}
			return cloneReceipt(rec), nil
		}
		return cloneReceipt(rec), ErrConflictingAck
	}

	activePermEpoch := s.effectiveScopeEpochLocked(m.Scope)
	if ack.PermissionEpoch != m.PermissionEpoch || m.PermissionEpoch != activePermEpoch ||
		ack.ContextEpoch != m.ContextEpoch || m.ContextEpoch != s.contextEpoch {
		rec.State = StateInvalidated
		rec.AdmittedFacts = nil
		rec.InvalidationReason = "epoch mismatch or revoked before admission"
		_ = s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec})
		return cloneReceipt(rec), ErrEpochMismatch
	}

	lengthMismatch := (ack.AcceptedTokenCount > 0 && ack.AcceptedTokenCount != m.TotalTokens) ||
		(ack.AcceptedByteLen > 0 && ack.AcceptedByteLen != m.PayloadByteLen)
	if ack.AcceptedTokenDigest == "" || ack.AcceptedTokenDigest != m.CompleteTokenDigest || lengthMismatch {
		rec.State = StateInvalidated
		rec.AdmittedFacts = nil
		rec.InvalidationReason = "accepted_token_digest or accepted length mismatch"
		_ = s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec})
		return cloneReceipt(rec), ErrTokenDigestMismatch
	}

	acceptedBytes := m.PayloadByteLen
	if ack.AcceptedByteLen > 0 {
		acceptedBytes = ack.AcceptedByteLen
	}
	acceptedTokens := m.TotalTokens
	if ack.AcceptedTokenCount > 0 {
		acceptedTokens = ack.AcceptedTokenCount
	}

	rec.State = StateAdmitted
	rec.Assurance = L3_ADMITTED
	rec.AdmittedFacts = extractEligibleCompleteGroups(m, acceptedBytes, acceptedTokens)
	if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
		return nil, err
	}
	return cloneReceipt(rec), nil
}

func extractEligibleCompleteGroups(m FinalManifest, acceptedBytes, acceptedTokens int) []AdmittedFact {
	admitted := make([]AdmittedFact, 0, len(m.GroupSpans))
	for _, sp := range m.GroupSpans {
		if !sp.CompleteAtomicGroup || sp.FactID == "" || sp.RevDigest == "" {
			continue
		}
		if sp.ByteStart < 0 || sp.ByteEnd <= sp.ByteStart || sp.ByteEnd > acceptedBytes {
			continue
		}
		if sp.TokenStart < 0 || sp.TokenEnd <= sp.TokenStart || sp.TokenEnd > acceptedTokens {
			continue
		}
		admitted = append(admitted, AdmittedFact{
			FactID:     sp.FactID,
			RevDigest:  sp.RevDigest,
			ByteStart:  sp.ByteStart,
			ByteEnd:    sp.ByteEnd,
			TokenStart: sp.TokenStart,
			TokenEnd:   sp.TokenEnd,
		})
	}
	return admitted
}

// RevokeScopeEpoch advances scope's active permission epoch and invalidates all receipts under older epochs.
func (s *Store) RevokeScopeEpoch(scope string, newEpoch uint64) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	cur := s.effectiveScopeEpochLocked(scope)
	if newEpoch <= cur {
		newEpoch = cur + 1
	}
	if err := s.persistEntryLocked(journalEntry{
		Kind:  "scope_epoch",
		Scope: scope,
		Epoch: newEpoch,
	}); err != nil {
		return 0, err
	}
	return s.revokeScopeEpochLocked(scope, newEpoch), nil
}

func (s *Store) revokeScopeEpochLocked(scope string, newEpoch uint64) int {
	if newEpoch > s.scopeEpochs[scope] {
		s.scopeEpochs[scope] = newEpoch
	}
	invalidated := 0
	for _, rec := range s.receipts {
		if rec.Manifest.Scope == scope && rec.Manifest.PermissionEpoch < newEpoch && rec.State != StateInvalidated {
			rec.State = StateInvalidated
			rec.AdmittedFacts = nil
			rec.InvalidationReason = fmt.Sprintf("scope %s epoch revoked to %d", scope, newEpoch)
			invalidated++
		}
	}
	return invalidated
}

// AdvanceContextEpoch rotates the session/context epoch and invalidates receipts bound to older context epochs.
func (s *Store) AdvanceContextEpoch(newContextEpoch uint64) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if newContextEpoch <= s.contextEpoch {
		newContextEpoch = s.contextEpoch + 1
	}
	if err := s.persistEntryLocked(journalEntry{
		Kind:         "context_epoch",
		ContextEpoch: newContextEpoch,
	}); err != nil {
		return 0, err
	}
	return s.advanceContextEpochLocked(newContextEpoch), nil
}

func (s *Store) advanceContextEpochLocked(newContextEpoch uint64) int {
	if newContextEpoch > s.contextEpoch {
		s.contextEpoch = newContextEpoch
	}
	invalidated := 0
	for _, rec := range s.receipts {
		if rec.Manifest.ContextEpoch < newContextEpoch && rec.State != StateInvalidated {
			rec.State = StateInvalidated
			rec.AdmittedFacts = nil
			rec.InvalidationReason = fmt.Sprintf("context epoch rotated to %d", newContextEpoch)
			invalidated++
		}
	}
	return invalidated
}

// Get retrieves a copy of the receipt for (requestID, attempt).
func (s *Store) Get(requestID string, attempt uint64) (*DeliveryReceipt, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	rec, ok := s.receipts[receiptKey{RequestID: requestID, Attempt: attempt}]
	if !ok {
		return nil, false
	}
	return cloneReceipt(rec), true
}

// List returns all tracked receipts sorted deterministically by (RequestID, Attempt).
func (s *Store) List() []*DeliveryReceipt {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]*DeliveryReceipt, 0, len(s.receipts))
	for _, r := range s.receipts {
		out = append(out, cloneReceipt(r))
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Manifest.RequestID != out[j].Manifest.RequestID {
			return out[i].Manifest.RequestID < out[j].Manifest.RequestID
		}
		return out[i].Manifest.Attempt < out[j].Manifest.Attempt
	})
	return out
}

func cloneReceipt(r *DeliveryReceipt) *DeliveryReceipt {
	if r == nil {
		return nil
	}
	cp := *r
	if len(r.Manifest.GroupSpans) > 0 {
		cp.Manifest.GroupSpans = append([]render.GroupSpan(nil), r.Manifest.GroupSpans...)
	}
	if len(r.AdmittedFacts) > 0 {
		cp.AdmittedFacts = append([]AdmittedFact(nil), r.AdmittedFacts...)
	}
	return &cp
}
