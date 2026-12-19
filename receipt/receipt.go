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
	// ErrPurgedFact indicates a receipt references a legally purged/redacted fact and cannot be dispatched or admitted.
	ErrPurgedFact = errors.New("receipt: manifest references a legally purged/redacted fact")
	// ErrConflictingAck indicates a duplicate admission ACK contradicted an already recorded receipt state.
	ErrConflictingAck = errors.New("receipt: conflicting duplicate admission ACK")
	// ErrCorruptReceiptJournal indicates a CRC32 or JSON framing failure in receipts.jsonl.
	ErrCorruptReceiptJournal = errors.New("receipt: corrupt receipt journal (fail-closed)")
	// ErrReadOnlyStore indicates a write transition was attempted on a read-only receipt store.
	ErrReadOnlyStore = errors.New("receipt: store opened in read-only mode")
	// ErrStoreOutOfSync indicates receipts.jsonl is behind or inconsistent with authoritative factlog WAL state.
	ErrStoreOutOfSync = errors.New("receipt: receipt journal out of sync with authoritative factlog (run reconcile)")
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
	AssuranceName      string         `json:"assurance_name,omitempty"`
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

// AdmissionAck represents a downstream delivery notification.
// Reaching StateAdmitted (L3_ADMITTED) strictly requires an HMAC-authenticated in-engine ConsumerAttestation
// over an exact L1 manifest; unattested ACKs (ConsumerVerified=false) cap out at StateUnverifiedSent (L2).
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

type purgedFactRef struct {
	Scope  string
	FactID string
}

type journalEntry struct {
	Kind         string           `json:"kind"` // "receipt" | "scope_epoch" | "context_epoch" | "fact_purge"
	Receipt      *DeliveryReceipt `json:"receipt,omitempty"`
	Scope        string           `json:"scope,omitempty"`
	Epoch        uint64           `json:"epoch,omitempty"`
	ContextEpoch uint64           `json:"context_epoch,omitempty"`
	FactID       string           `json:"fact_id,omitempty"`
	CRC32        uint32           `json:"crc32"`
}

// Store manages Two-Phase Delivery receipts in memory or backed by an append-only CRC32 journal.
type Store struct {
	mu               sync.RWMutex
	journalPath      string
	file             *os.File
	readOnly         bool
	closed           bool
	releaseFileLock  func()
	didTruncateTail  bool
	attestationKey   []byte
	liveEpochSource  func(scope string) uint64
	livePurgeChecker func(scope, factID string) bool
	purgedFacts      map[purgedFactRef]struct{}
	receipts         map[receiptKey]*DeliveryReceipt
	highestByReq     map[string]uint64
	scopeEpochs      map[string]uint64
	contextEpoch     uint64
}

// NewMemoryStore creates an in-memory Two-Phase Delivery receipt store.
func NewMemoryStore() *Store {
	return &Store{
		purgedFacts:  make(map[purgedFactRef]struct{}),
		receipts:     make(map[receiptKey]*DeliveryReceipt),
		highestByReq: make(map[string]uint64),
		scopeEpochs:  make(map[string]uint64),
		contextEpoch: 1,
	}
}

// OpenStore opens or recovers a writable durable receipt store backed by <dir>/receipts.jsonl
// under an exclusive cross-process lockfile. Crash recovery truncates ONLY an incomplete torn trailing
// line (missing final newline at EOF) and fails closed (ErrCorruptReceiptJournal) on mid-journal corruption.
func OpenStore(dir string) (*Store, error) {
	absDir, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	absDir = filepath.Clean(absDir)
	if err := os.MkdirAll(absDir, 0o755); err != nil {
		return nil, err
	}

	lockPath := filepath.Join(absDir, "receipts.write.lock")
	releaseLock, err := factlog.AcquireExclusiveLockFile(lockPath, factlog.DefaultLockTimeout)
	if err != nil {
		return nil, err
	}

	jPath := filepath.Join(absDir, "receipts.jsonl")
	s := NewMemoryStore()
	s.journalPath = jPath
	s.releaseFileLock = releaseLock

	if err := s.replayJournal(true); err != nil {
		releaseLock()
		return nil, err
	}
	f, err := os.OpenFile(jPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		releaseLock()
		return nil, err
	}
	s.file = f
	return s, nil
}

// OpenStoreReadOnly opens <dir>/receipts.jsonl strictly read-only without acquiring a writer lock
// and without truncating torn trailing lines (any torn or corrupt line fails closed with ErrCorruptReceiptJournal).
func OpenStoreReadOnly(dir string) (*Store, error) {
	absDir, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	jPath := filepath.Join(filepath.Clean(absDir), "receipts.jsonl")
	s := NewMemoryStore()
	s.journalPath = jPath
	s.readOnly = true
	if err := s.replayJournal(false); err != nil {
		return nil, err
	}
	return s, nil
}

// SetAttestationKey configures the >= 16-byte HMAC-SHA256 consumer secret key required to verify L3_ADMITTED attestations.
func (s *Store) SetAttestationKey(hmacKey []byte) error {
	if len(hmacKey) < MinAttestationKeyBytes {
		return ErrMissingAttestationKey
	}
	s.mu.Lock()
	s.attestationKey = append([]byte(nil), hmacKey...)
	s.mu.Unlock()
	return nil
}

// BindPermissionEpochSource attaches a live authoritative scope-epoch oracle (e.g., factlog.Log.ScopeEpoch)
// so both MarkDispatched (pre-dispatch) and RecordAdmission (pre-admit) re-verify current permissions!
func (s *Store) BindPermissionEpochSource(fn func(scope string) uint64) {
	s.mu.Lock()
	s.liveEpochSource = fn
	s.mu.Unlock()
}

// BindFactPurgeChecker attaches a live authoritative legal-redaction oracle (e.g., factlog.Log.IsFactPurged)
// so receipts referencing a purged fact are blocked before dispatch, admission, or duplicate ACK replay.
func (s *Store) BindFactPurgeChecker(fn func(scope, factID string) bool) {
	s.mu.Lock()
	s.livePurgeChecker = fn
	s.mu.Unlock()
}

// DidTruncateIncompleteTail reports whether receipt journal crash recovery truncated a torn trailing line.
func (s *Store) DidTruncateIncompleteTail() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.didTruncateTail
}

// Close closes the underlying journal file handle and releases any exclusive writer lockfile.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	var err error
	if s.file != nil {
		err = s.file.Close()
		s.file = nil
	}
	if s.releaseFileLock != nil {
		s.releaseFileLock()
		s.releaseFileLock = nil
	}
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

		if decodeErr != nil || !crcOK || !isValidJournalEntry(entry) {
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

func isValidJournalEntry(entry journalEntry) bool {
	switch entry.Kind {
	case "receipt":
		if entry.Receipt == nil {
			return false
		}
		if !entry.Receipt.Assurance.IsValid() {
			return false
		}
		if entry.Receipt.Manifest.ComputeDigest() != entry.Receipt.Manifest.ManifestDigest {
			return false
		}
		return true
	case "scope_epoch":
		return entry.Scope != "" && entry.Epoch >= 1
	case "context_epoch":
		return entry.ContextEpoch >= 1
	case "fact_purge":
		return entry.Scope != "" && entry.FactID != ""
	default:
		return false
	}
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
	case "fact_purge":
		s.invalidatePurgedFactLocked(entry.Scope, entry.FactID)
	}
}

func (s *Store) persistEntryLocked(entry journalEntry) error {
	if s.readOnly {
		return ErrReadOnlyStore
	}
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

func (s *Store) invalidateAndPersistLocked(rec *DeliveryReceipt, reason string, cause error) (*DeliveryReceipt, error) {
	rec.State = StateInvalidated
	rec.AdmittedFacts = nil
	rec.InvalidationReason = reason
	if pErr := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); pErr != nil {
		return cloneReceipt(rec), errors.Join(cause, pErr)
	}
	return cloneReceipt(rec), cause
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

func (s *Store) isFactPurgedLocked(scope, factID string) bool {
	if _, ok := s.purgedFacts[purgedFactRef{Scope: scope, FactID: factID}]; ok {
		return true
	}
	if s.livePurgeChecker != nil && s.livePurgeChecker(scope, factID) {
		return true
	}
	return false
}

func (s *Store) hasPurgedManifestFactLocked(m FinalManifest) (string, bool) {
	for _, sp := range m.GroupSpans {
		if s.isFactPurgedLocked(m.Scope, sp.FactID) {
			return sp.FactID, true
		}
	}
	return "", false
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

	if s.readOnly {
		return nil, ErrReadOnlyStore
	}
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

	for _, sp := range req.Rendered.GroupSpans {
		if s.isFactPurgedLocked(req.Scope, sp.FactID) {
			return nil, fmt.Errorf("%w: cannot prepare purged fact %s in scope %s", ErrPurgedFact, sp.FactID, req.Scope)
		}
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
			if prevRec.State == StatePrepared || prevRec.State == StateDispatched || prevRec.State == StateUnverifiedSent {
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
		_, err := s.invalidateAndPersistLocked(rec, "post-prepare payload mutation or truncation", ErrManifestMutated)
		return err
	}
	return nil
}

// MarkDispatched performs live pre-dispatch permission/context epoch and purge re-checks (Property 6)
// and records network transmission.
func (s *Store) MarkDispatched(requestID string, attempt uint64, verifiableConsumer bool) (*DeliveryReceipt, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.readOnly {
		return nil, ErrReadOnlyStore
	}
	rec, ok := s.receipts[receiptKey{RequestID: requestID, Attempt: attempt}]
	if !ok {
		return nil, ErrReceiptNotFound
	}
	if rec.State == StateInvalidated {
		return cloneReceipt(rec), ErrReceiptInvalidated
	}

	// Pre-dispatch live permission, context epoch, and legal-redaction re-check (Formal Property 6).
	activePerm := s.effectiveScopeEpochLocked(rec.Manifest.Scope)
	if rec.Manifest.PermissionEpoch != activePerm || rec.Manifest.ContextEpoch != s.contextEpoch {
		return s.invalidateAndPersistLocked(rec, "permission or context epoch revoked prior to dispatch", ErrEpochMismatch)
	}
	if purgedID, purged := s.hasPurgedManifestFactLocked(rec.Manifest); purged {
		return s.invalidateAndPersistLocked(rec, fmt.Sprintf("fact %s legally purged prior to dispatch", purgedID), ErrPurgedFact)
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

// RecordAdmissionWithAttestation verifies a typed ConsumerAttestation using the Store's configured
// attestation HMAC key (required for L3_ADMITTED).
func (s *Store) RecordAdmissionWithAttestation(att ConsumerAttestation) (*DeliveryReceipt, error) {
	s.mu.RLock()
	key := append([]byte(nil), s.attestationKey...)
	s.mu.RUnlock()
	return s.RecordAdmissionWithKey(att, key)
}

// RecordAdmissionWithKey verifies a typed ConsumerAttestation against hmacKey and enforces:
//   - L2_TIMINGS_OBSERVED (equal token count without in-engine token-sequence digest) caps out at UNVERIFIED_SENT (0 admitted facts).
//   - L3_ADMITTED requires: (1) valid >= 16-byte HMAC-SHA256 witness, (2) Manifest.TokenizerExact == true (L0_ESTIMATED
//     manifests can NEVER promote to L3_ADMITTED!), (3) unrevoked live epochs & unpurged facts, and (4) exact
//     post-template, post-special-token, post-truncation token-sequence SHA-256 + token count match!
func (s *Store) RecordAdmissionWithKey(att ConsumerAttestation, hmacKey []byte) (*DeliveryReceipt, error) {
	if err := att.VerifyWitnessWithKey(hmacKey); err != nil {
		return nil, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.readOnly {
		return nil, ErrReadOnlyStore
	}
	rk := receiptKey{RequestID: att.RequestID, Attempt: att.Attempt}
	rec, ok := s.receipts[rk]
	if !ok {
		return nil, ErrReceiptNotFound
	}
	if rec.State == StateInvalidated {
		return cloneReceipt(rec), ErrReceiptInvalidated
	}

	m := rec.Manifest

	// Live permission, context epoch, and legal-redaction check BEFORE duplicate ACK replay!
	activePermEpoch := s.effectiveScopeEpochLocked(m.Scope)
	if att.PermissionEpoch != m.PermissionEpoch || m.PermissionEpoch != activePermEpoch ||
		att.ContextEpoch != m.ContextEpoch || m.ContextEpoch != s.contextEpoch {
		return s.invalidateAndPersistLocked(rec, "epoch mismatch or revoked before admission", ErrEpochMismatch)
	}
	if purgedID, purged := s.hasPurgedManifestFactLocked(m); purged {
		return s.invalidateAndPersistLocked(rec, fmt.Sprintf("fact %s legally purged before admission", purgedID), ErrPurgedFact)
	}

	// Idempotent duplicate L3 attestation check (Formal Property 3).
	if rec.State == StateAdmitted {
		if att.Assurance >= L3_ADMITTED &&
			att.AcceptedTokenDigest == m.CompleteTokenDigest &&
			att.AcceptedTokenCount == m.TotalTokens &&
			!att.ServerTruncated {
			rec.DuplicateAckCount++
			if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
				return nil, err
			}
			return cloneReceipt(rec), nil
		}
		return cloneReceipt(rec), ErrConflictingAck
	}

	// Server-side truncation or token/byte-count mismatch ALWAYS invalidates (even at L2!).
	if att.ServerTruncated || (att.AcceptedTokenCount > 0 && att.AcceptedTokenCount != m.TotalTokens) ||
		(att.AcceptedByteLen > 0 && att.AcceptedByteLen != m.PayloadByteLen) {
		rec.AdapterID = att.AdapterID
		return s.invalidateAndPersistLocked(rec, "server truncation or accepted token/byte count mismatch", ErrTokenDigestMismatch)
	}

	// L2_TIMINGS_OBSERVED caps out at UNVERIFIED_SENT with 0 facts marked admitted!
	if att.Assurance < L3_ADMITTED {
		if rec.State == StateUnverifiedSent {
			rec.DuplicateAckCount++
		}
		rec.State = StateUnverifiedSent
		rec.Assurance = L2_TIMINGS_OBSERVED
		rec.AdapterID = att.AdapterID
		rec.AdmittedFacts = nil
		if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
			return nil, err
		}
		return cloneReceipt(rec), nil
	}

	// Offline L0_ESTIMATED manifests (TokenizerExact == false) can NEVER promote to L3_ADMITTED!
	if !m.TokenizerExact {
		return cloneReceipt(rec), ErrInsufficientAssurance
	}

	// L3_ADMITTED check: TokenizerID, exact token count, and exact SHA256(final_accepted_token_ids) MUST match!
	if (att.TokenizerID != "" && att.TokenizerID != m.TokenizerID) ||
		att.AcceptedTokenCount != m.TotalTokens ||
		att.AcceptedTokenDigest == "" ||
		att.AcceptedTokenDigest != m.CompleteTokenDigest {
		rec.AdapterID = att.AdapterID
		return s.invalidateAndPersistLocked(rec, "in-engine post-template token sequence digest mismatch", ErrTokenDigestMismatch)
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

// RecordAdmission processes an AdmissionAck:
//   - If ack.Attestation != nil, delegates to RecordAdmissionWithAttestation (verifying HMAC witness for L3).
//   - If ack.ConsumerVerified == true without a cryptographic Attestation witness, fails closed with ErrInsufficientAssurance
//     (preventing unattested caller self-echo from minting L3_ADMITTED).
//   - If ack.ConsumerVerified == false, performs live epoch, purge, and (when supplied) digest/count consistency checks,
//     capping valid unverified ACKs at StateUnverifiedSent (L2_TIMINGS_OBSERVED, 0 admitted facts).
func (s *Store) RecordAdmission(ack AdmissionAck) (*DeliveryReceipt, error) {
	if ack.Attestation != nil {
		return s.RecordAdmissionWithAttestation(*ack.Attestation)
	}
	if ack.ConsumerVerified {
		return nil, ErrInsufficientAssurance
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.readOnly {
		return nil, ErrReadOnlyStore
	}
	rk := receiptKey{RequestID: ack.RequestID, Attempt: ack.Attempt}
	rec, ok := s.receipts[rk]
	if !ok {
		return nil, ErrReceiptNotFound
	}
	if rec.State == StateInvalidated {
		return cloneReceipt(rec), ErrReceiptInvalidated
	}
	if rec.State == StateAdmitted {
		// Never downgrade an already L3_ADMITTED receipt via an unverified ACK.
		return cloneReceipt(rec), ErrConflictingAck
	}

	m := rec.Manifest
	permEp := ack.PermissionEpoch
	if permEp == 0 {
		permEp = m.PermissionEpoch
	}
	ctxEp := ack.ContextEpoch
	if ctxEp == 0 {
		ctxEp = m.ContextEpoch
	}

	activePermEpoch := s.effectiveScopeEpochLocked(m.Scope)
	if permEp != m.PermissionEpoch || m.PermissionEpoch != activePermEpoch ||
		ctxEp != m.ContextEpoch || m.ContextEpoch != s.contextEpoch {
		return s.invalidateAndPersistLocked(rec, "epoch mismatch or revoked before unverified delivery ack", ErrEpochMismatch)
	}
	if purgedID, purged := s.hasPurgedManifestFactLocked(m); purged {
		return s.invalidateAndPersistLocked(rec, fmt.Sprintf("fact %s legally purged before delivery ack", purgedID), ErrPurgedFact)
	}

	lengthMismatch := (ack.AcceptedTokenCount > 0 && ack.AcceptedTokenCount != m.TotalTokens) ||
		(ack.AcceptedByteLen > 0 && ack.AcceptedByteLen != m.PayloadByteLen)
	digestMismatch := ack.AcceptedTokenDigest != "" && ack.AcceptedTokenDigest != m.CompleteTokenDigest

	if rec.State == StateUnverifiedSent {
		if lengthMismatch || digestMismatch {
			return cloneReceipt(rec), ErrConflictingAck
		}
		rec.DuplicateAckCount++
		if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
			return nil, err
		}
		return cloneReceipt(rec), nil
	}

	if lengthMismatch || digestMismatch {
		return s.invalidateAndPersistLocked(rec, "accepted_token_digest or accepted length mismatch", ErrTokenDigestMismatch)
	}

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

// InvalidatePurgedFact durably records legal erasure of (scope, factID) in the receipt journal and
// immediately invalidates all non-invalidated receipts (PREPARED, DISPATCHED, UNVERIFIED_SENT, ADMITTED)
// referencing (scope, factID).
func (s *Store) InvalidatePurgedFact(scope, factID string) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.readOnly {
		return 0, ErrReadOnlyStore
	}
	if scope == "" || factID == "" {
		return 0, errors.New("receipt: scope and fact_id required for purge invalidation")
	}
	if err := s.persistEntryLocked(journalEntry{
		Kind:   "fact_purge",
		Scope:  scope,
		FactID: factID,
	}); err != nil {
		return 0, err
	}
	return s.invalidatePurgedFactLocked(scope, factID), nil
}

func (s *Store) invalidatePurgedFactLocked(scope, factID string) int {
	s.purgedFacts[purgedFactRef{Scope: scope, FactID: factID}] = struct{}{}
	invalidated := 0
	for _, rec := range s.receipts {
		if rec.State == StateInvalidated || rec.Manifest.Scope != scope {
			continue
		}
		matched := false
		for _, sp := range rec.Manifest.GroupSpans {
			if sp.FactID == factID {
				matched = true
				break
			}
		}
		if !matched {
			for _, af := range rec.AdmittedFacts {
				if af.FactID == factID {
					matched = true
					break
				}
			}
		}
		if matched {
			rec.State = StateInvalidated
			rec.AdmittedFacts = nil
			rec.InvalidationReason = fmt.Sprintf("fact %s legally purged in scope %s", factID, scope)
			invalidated++
		}
	}
	return invalidated
}

// RevokeScopeEpoch advances scope's active permission epoch and invalidates all receipts under older epochs.
func (s *Store) RevokeScopeEpoch(scope string, newEpoch uint64) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.readOnly {
		return 0, ErrReadOnlyStore
	}
	if scope == "" {
		return 0, errors.New("receipt: scope is required for epoch revocation")
	}
	persistedCur := s.scopeEpochLocked(scope)
	if newEpoch <= persistedCur {
		newEpoch = s.effectiveScopeEpochLocked(scope) + 1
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

	if s.readOnly {
		return 0, ErrReadOnlyStore
	}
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
	cp.AssuranceName = cp.Assurance.String()
	if len(r.Manifest.GroupSpans) > 0 {
		cp.Manifest.GroupSpans = append([]render.GroupSpan(nil), r.Manifest.GroupSpans...)
	}
	if r.AdmittedFacts != nil {
		cp.AdmittedFacts = append([]AdmittedFact(nil), r.AdmittedFacts...)
	} else {
		cp.AdmittedFacts = []AdmittedFact{}
	}
	return &cp
}

// ReconcileReport summarizes cross-store consistency verification or repair between factlog WAL and receipts.jsonl.
type ReconcileReport struct {
	WalSeq                    uint64   `json:"wal_seq"`
	SyncedScopeEpochs         int      `json:"synced_scope_epochs"`
	SyncedPurgedFacts         int      `json:"synced_purged_facts"`
	InvalidatedEpochReceipts  int      `json:"invalidated_epoch_receipts"`
	InvalidatedPurgedReceipts int      `json:"invalidated_purged_receipts"`
	InvalidatedOrphanReceipts int      `json:"invalidated_orphan_receipts"`
	TotalInvalidatedReceipts  int      `json:"total_invalidated_receipts"`
	Clean                     bool     `json:"clean"`
	DriftReasons              []string `json:"drift_reasons,omitempty"`
}

// CheckConsistencyWithFactLog inspects cross-store invariants between s and lg without mutating disk or memory state.
// If any unreconciled epoch rotation, unreconciled legal purge, or orphan/future-sequence receipt exists,
// it returns a populated ReconcileReport and a non-nil error wrapping ErrStoreOutOfSync (plus ErrEpochMismatch or ErrPurgedFact when applicable).
func (s *Store) CheckConsistencyWithFactLog(lg *factlog.Log) (ReconcileReport, error) {
	if lg == nil {
		return ReconcileReport{}, errors.New("receipt: nil factlog for consistency check")
	}
	walSeq := lg.CurrentSeq()
	walEpochs := lg.AllScopeEpochs()
	walPurges := lg.AllPurgedFacts()

	s.mu.RLock()
	defer s.mu.RUnlock()

	rep := ReconcileReport{
		WalSeq: walSeq,
		Clean:  true,
	}
	var causes []error

	scopes := make([]string, 0, len(walEpochs))
	for sc := range walEpochs {
		scopes = append(scopes, sc)
	}
	sort.Strings(scopes)
	for _, sc := range scopes {
		walEp := walEpochs[sc]
		persistedEp := s.scopeEpochLocked(sc)
		if walEp > persistedEp {
			rep.Clean = false
			rep.SyncedScopeEpochs++
			rep.DriftReasons = append(rep.DriftReasons,
				fmt.Sprintf("scope %q WAL epoch %d > receipt journal epoch %d", sc, walEp, persistedEp))
			causes = append(causes, ErrEpochMismatch)
		}
	}

	for _, pf := range walPurges {
		if _, ok := s.purgedFacts[purgedFactRef{Scope: pf.Scope, FactID: pf.FactID}]; !ok {
			rep.Clean = false
			rep.SyncedPurgedFacts++
			rep.DriftReasons = append(rep.DriftReasons,
				fmt.Sprintf("purged fact (%s, %s) at WAL seq %d missing from receipt journal", pf.Scope, pf.FactID, pf.Seq))
			causes = append(causes, ErrPurgedFact)
		}
	}

	keys := s.sortedKeysLocked()
	for _, rk := range keys {
		rec := s.receipts[rk]
		if rec == nil || rec.State == StateInvalidated {
			continue
		}
		walEp := lg.ScopeEpoch(rec.Manifest.Scope)
		if rec.Manifest.PermissionEpoch < walEp {
			rep.Clean = false
			rep.InvalidatedEpochReceipts++
			rep.DriftReasons = append(rep.DriftReasons,
				fmt.Sprintf("receipt %s#%d remains %s under revoked epoch %d < %d",
					rec.Manifest.RequestID, rec.Manifest.Attempt, rec.State, rec.Manifest.PermissionEpoch, walEp))
			causes = append(causes, ErrEpochMismatch)
			continue
		}
		if purgedID, ok := receiptReferencesPurgedFact(rec, lg); ok {
			rep.Clean = false
			rep.InvalidatedPurgedReceipts++
			rep.DriftReasons = append(rep.DriftReasons,
				fmt.Sprintf("receipt %s#%d remains %s for purged fact %s",
					rec.Manifest.RequestID, rec.Manifest.Attempt, rec.State, purgedID))
			causes = append(causes, ErrPurgedFact)
			continue
		}
		if orphanWhy, isOrphan := checkOrphanAgainstFactLog(rec, lg, walSeq); isOrphan {
			rep.Clean = false
			rep.InvalidatedOrphanReceipts++
			rep.DriftReasons = append(rep.DriftReasons,
				fmt.Sprintf("receipt %s#%d remains %s with %s",
					rec.Manifest.RequestID, rec.Manifest.Attempt, rec.State, orphanWhy))
		}
	}
	rep.TotalInvalidatedReceipts = rep.InvalidatedEpochReceipts + rep.InvalidatedPurgedReceipts + rep.InvalidatedOrphanReceipts
	if !rep.Clean {
		joined := []error{ErrStoreOutOfSync}
		joined = append(joined, deduplicateErrors(causes)...)
		return rep, fmt.Errorf("%w: %s", errors.Join(joined...), rep.DriftReasons[0])
	}
	return rep, nil
}

// ReconcileWithFactLog durably synchronizes receipts.jsonl with authoritative factlog WAL state,
// healing any crash gap where a process terminated after committing RotateScopeEpoch or PurgeFact
// to wal.log (or after WAL tail truncation) before updating receipts.jsonl.
//
// Callers taking locks on both stores MUST open writable factlog.Log (wal.write.lock) BEFORE
// receipt.OpenStore (receipts.write.lock) to preserve global deadlock-free lock ordering.
func (s *Store) ReconcileWithFactLog(lg *factlog.Log) (ReconcileReport, error) {
	if lg == nil {
		return ReconcileReport{}, errors.New("receipt: nil factlog for reconciliation")
	}
	walSeq := lg.CurrentSeq()
	walEpochs := lg.AllScopeEpochs()
	walPurges := lg.AllPurgedFacts()

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.readOnly {
		return ReconcileReport{}, ErrReadOnlyStore
	}

	rep := ReconcileReport{
		WalSeq: walSeq,
		Clean:  true,
	}

	// 1. Synchronize all WAL scope epochs missing from receipts.jsonl.
	scopes := make([]string, 0, len(walEpochs))
	for sc := range walEpochs {
		scopes = append(scopes, sc)
	}
	sort.Strings(scopes)
	for _, sc := range scopes {
		walEp := walEpochs[sc]
		persistedEp := s.scopeEpochLocked(sc)
		if walEp > persistedEp {
			rep.Clean = false
			rep.SyncedScopeEpochs++
			rep.DriftReasons = append(rep.DriftReasons,
				fmt.Sprintf("synced scope %q epoch %d -> %d", sc, persistedEp, walEp))
			if err := s.persistEntryLocked(journalEntry{
				Kind:  "scope_epoch",
				Scope: sc,
				Epoch: walEp,
			}); err != nil {
				return rep, err
			}
			rep.InvalidatedEpochReceipts += s.revokeScopeEpochLocked(sc, walEp)
		}
	}

	// 2. Synchronize all WAL legal fact purges missing from receipts.jsonl.
	for _, pf := range walPurges {
		ref := purgedFactRef{Scope: pf.Scope, FactID: pf.FactID}
		_, alreadyPersisted := s.purgedFacts[ref]
		hasActiveRef := s.hasActiveReceiptReferencingFactLocked(pf.Scope, pf.FactID)
		if !alreadyPersisted || hasActiveRef {
			rep.Clean = false
			rep.SyncedPurgedFacts++
			rep.DriftReasons = append(rep.DriftReasons,
				fmt.Sprintf("synced purged fact (%s, %s) from WAL seq %d", pf.Scope, pf.FactID, pf.Seq))
			if err := s.persistEntryLocked(journalEntry{
				Kind:   "fact_purge",
				Scope:  pf.Scope,
				FactID: pf.FactID,
			}); err != nil {
				return rep, err
			}
			rep.InvalidatedPurgedReceipts += s.invalidatePurgedFactLocked(pf.Scope, pf.FactID)
		}
	}

	// 3. Sweep remaining non-invalidated receipts for stale epochs, purged facts, future SnapshotSeq, or orphan revisions.
	keys := s.sortedKeysLocked()
	for _, rk := range keys {
		rec := s.receipts[rk]
		if rec == nil || rec.State == StateInvalidated {
			continue
		}
		walEp := lg.ScopeEpoch(rec.Manifest.Scope)
		if rec.Manifest.PermissionEpoch < walEp {
			rep.Clean = false
			rep.InvalidatedEpochReceipts++
			reason := fmt.Sprintf("reconcile: manifest permission_epoch %d < WAL scope epoch %d", rec.Manifest.PermissionEpoch, walEp)
			rep.DriftReasons = append(rep.DriftReasons, fmt.Sprintf("%s#%d: %s", rec.Manifest.RequestID, rec.Manifest.Attempt, reason))
			rec.State = StateInvalidated
			rec.AdmittedFacts = nil
			rec.InvalidationReason = reason
			if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
				return rep, err
			}
			continue
		}
		if purgedID, ok := receiptReferencesPurgedFact(rec, lg); ok {
			rep.Clean = false
			rep.InvalidatedPurgedReceipts++
			reason := fmt.Sprintf("reconcile: fact %s legally purged in WAL", purgedID)
			rep.DriftReasons = append(rep.DriftReasons, fmt.Sprintf("%s#%d: %s", rec.Manifest.RequestID, rec.Manifest.Attempt, reason))
			rec.State = StateInvalidated
			rec.AdmittedFacts = nil
			rec.InvalidationReason = reason
			if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
				return rep, err
			}
			continue
		}
		if orphanWhy, isOrphan := checkOrphanAgainstFactLog(rec, lg, walSeq); isOrphan {
			rep.Clean = false
			rep.InvalidatedOrphanReceipts++
			reason := "reconcile: " + orphanWhy
			rep.DriftReasons = append(rep.DriftReasons, fmt.Sprintf("%s#%d: %s", rec.Manifest.RequestID, rec.Manifest.Attempt, reason))
			rec.State = StateInvalidated
			rec.AdmittedFacts = nil
			rec.InvalidationReason = reason
			if err := s.persistEntryLocked(journalEntry{Kind: "receipt", Receipt: rec}); err != nil {
				return rep, err
			}
		}
	}

	rep.TotalInvalidatedReceipts = rep.InvalidatedEpochReceipts + rep.InvalidatedPurgedReceipts + rep.InvalidatedOrphanReceipts
	return rep, nil
}

func (s *Store) sortedKeysLocked() []receiptKey {
	keys := make([]receiptKey, 0, len(s.receipts))
	for k := range s.receipts {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].RequestID != keys[j].RequestID {
			return keys[i].RequestID < keys[j].RequestID
		}
		return keys[i].Attempt < keys[j].Attempt
	})
	return keys
}

func (s *Store) hasActiveReceiptReferencingFactLocked(scope, factID string) bool {
	for _, rec := range s.receipts {
		if rec == nil || rec.State == StateInvalidated || rec.Manifest.Scope != scope {
			continue
		}
		for _, sp := range rec.Manifest.GroupSpans {
			if sp.FactID == factID {
				return true
			}
		}
		for _, af := range rec.AdmittedFacts {
			if af.FactID == factID {
				return true
			}
		}
	}
	return false
}

func receiptReferencesPurgedFact(rec *DeliveryReceipt, lg *factlog.Log) (string, bool) {
	for _, sp := range rec.Manifest.GroupSpans {
		if lg.IsFactPurged(rec.Manifest.Scope, sp.FactID) {
			return sp.FactID, true
		}
	}
	for _, af := range rec.AdmittedFacts {
		if lg.IsFactPurged(rec.Manifest.Scope, af.FactID) {
			return af.FactID, true
		}
	}
	return "", false
}

func checkOrphanAgainstFactLog(rec *DeliveryReceipt, lg *factlog.Log, walSeq uint64) (string, bool) {
	if rec.Manifest.SnapshotSeq > walSeq {
		return fmt.Sprintf("manifest snapshot_seq %d exceeds WAL current_seq %d", rec.Manifest.SnapshotSeq, walSeq), true
	}
	if rec.Manifest.SnapshotSeq > 0 {
		for _, sp := range rec.Manifest.GroupSpans {
			if sp.RevDigest == "" {
				continue
			}
			rev, ok := lg.LookupRevision(sp.RevDigest)
			if !ok {
				return fmt.Sprintf("missing WAL revision %s for fact %s", sp.RevDigest, sp.FactID), true
			}
			if rev.FactID != sp.FactID || rev.Scope != rec.Manifest.Scope || rev.Seq > rec.Manifest.SnapshotSeq {
				return fmt.Sprintf("WAL revision %s metadata mismatch for fact %s", sp.RevDigest, sp.FactID), true
			}
		}
	}
	return "", false
}

func deduplicateErrors(errs []error) []error {
	var out []error
	for _, e := range errs {
		if e == nil {
			continue
		}
		seen := false
		for _, ex := range out {
			if ex == e {
				seen = true
				break
			}
		}
		if !seen {
			out = append(out, e)
		}
	}
	return out
}
