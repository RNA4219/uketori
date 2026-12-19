package factlog

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unicode/utf8"
)

var (
	// ErrIdempotencyConflict indicates a reused client_event_id was submitted with a different canonical payload.
	ErrIdempotencyConflict = errors.New("factlog: idempotency conflict (client_event_id reused with different payload)")
	// ErrCASConflict indicates expected_previous_rev did not match the latest revision for (entity, attribute, scope).
	ErrCASConflict = errors.New("factlog: compare-and-swap conflict on expected_previous_rev")
	// ErrInvalidEvent indicates an input event violated schema, UTF-8, or interval constraints.
	ErrInvalidEvent = errors.New("factlog: invalid fact event")
	// ErrWriterBusy indicates another writer handle is already open for the same store directory.
	ErrWriterBusy = errors.New("factlog: active writer already open for store directory")
	// ErrReplicaLag indicates the log sequence has not yet reached the caller's min_system_seq.
	ErrReplicaLag = errors.New("factlog: current system sequence below requested min_system_seq")
	// ErrPermissionEpochRevoked indicates a caller presented a stale permission epoch even on a historical AsOf query.
	ErrPermissionEpochRevoked = errors.New("factlog: caller permission epoch revoked by current ACL state")
	// ErrExternalAnchorMismatch indicates HeadAnchorDigest did not match an external rollback-detection anchor.
	ErrExternalAnchorMismatch = errors.New("factlog: head anchor mismatch (possible whole-tail WAL rollback)")
	// ErrCrossScopeDependency indicates an unapproved cross-scope mandatory exception or dependency under CrossScopeRejectIngest.
	ErrCrossScopeDependency = errors.New("factlog: unapproved cross-scope mandatory exception or dependency")
)

// CrossScopePolicy governs how mandatory exceptions or dependencies spanning different scopes are handled.
type CrossScopePolicy string

const (
	// CrossScopeWithholdBase (default) narrows a base rule's effective visibility to callers holding BOTH
	// the base scope and all active mandatory exception/dependency scopes (unless ScopedSummaryApproved is true),
	// returning neither the incomplete base rule nor any error/existence hint to unprivileged callers.
	CrossScopeWithholdBase CrossScopePolicy = "withhold_base"
	// CrossScopeRejectIngest rejects ingestion of cross-scope mandatory exceptions/dependencies unless approved.
	CrossScopeRejectIngest CrossScopePolicy = "reject_ingest"
)

const openEndedSeq = math.MaxUint64

var (
	activeWritersMu sync.Mutex
	activeWriters   = make(map[string]struct{})
)

// ResolutionStatus indicates the outcome of resolving a (entity, attribute, scope) slot at (valid_at, known_seq).
type ResolutionStatus string

const (
	StatusResolved ResolutionStatus = "resolved"
	StatusConflict ResolutionStatus = "conflict"
	StatusRedacted ResolutionStatus = "redacted"
)

// SlotKey uniquely identifies a scoped attribute slot.
type SlotKey struct {
	Entity    string `json:"entity"`
	Attribute string `json:"attribute"`
	Scope     string `json:"scope"`
}

type authoritySlotKey struct {
	Entity    string
	Attribute string
	Scope     string
	Source    string
}

type bitemporalSlice struct {
	ValidFrom int64
	ValidTo   int64
	SysFrom   uint64
	SysTo     uint64
	Rev       *FactRevision
}

type idempotencyEntry struct {
	PayloadDigest string
	Result        CommitResult
}

type purgeRecord struct {
	Seq    uint64
	Reason string
}

type scopedFactKey struct {
	Scope  string
	FactID string
}

// Config controls Log opening and cross-scope mandatory exception governance.
type Config struct {
	ReadOnly         bool
	CrossScopePolicy CrossScopePolicy
}

// IngestRequest submits one or more authoritative fact events atomically.
type IngestRequest struct {
	ClientEventID string      `json:"client_event_id,omitempty"`
	Events        []FactEvent `json:"events"`
}

// CommitResult summarizes a committed or idempotently replayed WAL transaction.
type CommitResult struct {
	Seq              uint64          `json:"seq"`
	TxHash           string          `json:"tx_hash"`
	ClientEventID    string          `json:"client_event_id,omitempty"`
	PayloadDigest    string          `json:"payload_digest"`
	IdempotentReplay bool            `json:"idempotent_replay"`
	Revisions        []*FactRevision `json:"revisions"`
}

// AsOfQuery specifies a deterministic bi-temporal MVCC point query.
// Current ACL/permission epochs and legal redactions (PurgeFact) are ALWAYS enforced even when querying
// historical KnownSeq snapshots: a revoked caller credential or redacted fact cannot be bypassed via time-travel.
type AsOfQuery struct {
	ValidAt             int64             `json:"valid_at"`
	KnownSeq            uint64            `json:"known_seq"`
	LatestKnown         bool              `json:"latest_known,omitempty"`
	Scopes              []string          `json:"scopes"`
	CallerScopeEpochs   map[string]uint64 `json:"caller_scope_epochs,omitempty"`
	MinSystemSeq        uint64            `json:"min_system_seq,omitempty"`
	RequireCurrentEpoch bool              `json:"require_current_epoch,omitempty"`
}

// SlotResolution describes the MVCC resolution for one (entity, attribute, scope) slot.
type SlotResolution struct {
	Entity     string           `json:"entity"`
	Attribute  string           `json:"attribute"`
	Scope      string           `json:"scope"`
	Status     ResolutionStatus `json:"status"`
	Winner     *FactRevision    `json:"winner,omitempty"`
	Candidates []*FactRevision  `json:"candidates,omitempty"`
}

// Snapshot is an immutable bi-temporal query answer resolved at a concrete (ValidAt, KnownSeq).
type Snapshot struct {
	ValidAt       int64             `json:"valid_at"`
	KnownSeq      uint64            `json:"known_seq"`
	CurrentLogSeq uint64            `json:"current_log_seq"`
	Scopes        []string          `json:"scopes"`
	ScopeEpochs   map[string]uint64 `json:"scope_epochs"`
	Slots         []SlotResolution  `json:"slots"`
	byKey         map[SlotKey]int   `json:"-"`
}

// Get looks up a single resolved or conflicting slot in O(1).
func (s Snapshot) Get(entity, attribute, scope string) (SlotResolution, bool) {
	if s.byKey != nil {
		if idx, ok := s.byKey[SlotKey{Entity: entity, Attribute: attribute, Scope: scope}]; ok {
			return s.Slots[idx], true
		}
		return SlotResolution{}, false
	}
	for _, sl := range s.Slots {
		if sl.Entity == entity && sl.Attribute == attribute && sl.Scope == scope {
			return sl, true
		}
	}
	return SlotResolution{}, false
}

// ResolvedRevisions returns all non-conflicting, non-redacted winning revisions in deterministic order.
func (s Snapshot) ResolvedRevisions() []*FactRevision {
	out := make([]*FactRevision, 0, len(s.Slots))
	for _, sl := range s.Slots {
		if sl.Status == StatusResolved && sl.Winner != nil {
			out = append(out, sl.Winner)
		}
	}
	return out
}

// Log is a single-writer, multi-reader durable bi-temporal fact ledger backed by a hash-chained WAL.
type Log struct {
	mu               sync.RWMutex
	dir              string
	absDir           string
	readOnly         bool
	crossScopePolicy CrossScopePolicy
	closed           bool
	releaseFileLock  func()
	wal              *walEngine
	allRevs          []*FactRevision
	revByDigest      map[string]*FactRevision
	latestSlotRev    map[SlotKey]string
	knownSlots       map[SlotKey]map[string]struct{} // SlotKey -> set of Source names
	slicesByAuth     map[authoritySlotKey][]bitemporalSlice
	scopeEpochs      map[string]uint64
	epochHistory     map[string][]epochPoint
	purgedFacts      map[scopedFactKey]purgeRecord
	idempotency      map[string]idempotencyEntry
	purgeGen         uint64
}

type epochPoint struct {
	Seq   uint64
	Epoch uint64
}

// Open opens or recovers a durable bi-temporal fact log in dir.
func Open(dir string, cfg ...Config) (*Log, error) {
	var c Config
	if len(cfg) > 0 {
		c = cfg[0]
	}
	absDir, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	absDir = filepath.Clean(absDir)

	if c.CrossScopePolicy == "" {
		c.CrossScopePolicy = CrossScopeWithholdBase
	}
	var releaseLock func()
	if !c.ReadOnly {
		if err := os.MkdirAll(absDir, 0o755); err != nil {
			return nil, err
		}
		activeWritersMu.Lock()
		if _, exists := activeWriters[absDir]; exists {
			activeWritersMu.Unlock()
			return nil, fmt.Errorf("%w: %s", ErrWriterBusy, dir)
		}
		activeWriters[absDir] = struct{}{}
		activeWritersMu.Unlock()

		lockPath := filepath.Join(absDir, "wal.write.lock")
		rel, lockErr := AcquireExclusiveLockFile(lockPath, DefaultLockTimeout)
		if lockErr != nil {
			releaseWriter(absDir)
			return nil, lockErr
		}
		releaseLock = rel
	}

	walPath := filepath.Join(absDir, "wal.log")
	walEng, txs, err := openWAL(walPath, c.ReadOnly)
	if err != nil {
		if !c.ReadOnly {
			if releaseLock != nil {
				releaseLock()
			}
			releaseWriter(absDir)
		}
		return nil, err
	}

	l := &Log{
		dir:              dir,
		absDir:           absDir,
		readOnly:         c.ReadOnly,
		crossScopePolicy: c.CrossScopePolicy,
		releaseFileLock:  releaseLock,
		wal:              walEng,
		revByDigest:      make(map[string]*FactRevision),
		latestSlotRev:    make(map[SlotKey]string),
		knownSlots:       make(map[SlotKey]map[string]struct{}),
		slicesByAuth:     make(map[authoritySlotKey][]bitemporalSlice),
		scopeEpochs:      make(map[string]uint64),
		epochHistory:     make(map[string][]epochPoint),
		purgedFacts:      make(map[scopedFactKey]purgeRecord),
		idempotency:      make(map[string]idempotencyEntry),
	}

	for _, tx := range txs {
		l.applyCommittedTxLocked(tx)
	}
	return l, nil
}

func releaseWriter(absDir string) {
	activeWritersMu.Lock()
	delete(activeWriters, absDir)
	activeWritersMu.Unlock()
}

// Close flushes and closes the underlying WAL file and releases the single-writer guard.
func (l *Log) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return nil
	}
	l.closed = true
	err := l.wal.close()
	if !l.readOnly {
		if l.releaseFileLock != nil {
			l.releaseFileLock()
			l.releaseFileLock = nil
		}
		releaseWriter(l.absDir)
	}
	return err
}

// DidTruncateIncompleteTail reports whether crash recovery truncated an uncommitted trailing WAL transaction.
func (l *Log) DidTruncateIncompleteTail() bool {
	l.mu.RLock()
	defer l.mu.RUnlock()
	return l.wal != nil && l.wal.didTruncate
}

// CurrentSeq returns the latest durably committed system sequence s.
func (l *Log) CurrentSeq() uint64 {
	l.mu.RLock()
	defer l.mu.RUnlock()
	if l.wal == nil {
		return 0
	}
	return l.wal.lastSeq
}

// CurrentTxHash returns the latest WAL hash-chain tip digest.
func (l *Log) CurrentTxHash() string {
	l.mu.RLock()
	defer l.mu.RUnlock()
	if l.wal == nil {
		return zeroHash64
	}
	return l.wal.lastTxHash
}

// PurgeGeneration returns the monotonic legal-redaction counter for cache invalidation.
func (l *Log) PurgeGeneration() uint64 {
	l.mu.RLock()
	defer l.mu.RUnlock()
	return l.purgeGen
}

// HeadAnchorDigest computes a domain-separated SHA-256 anchor over (CurrentSeq, CurrentTxHash).
// While the internal WAL hash chain detects mid-log tampering, detecting whole-tail rollback
// (truncation of complete trailing transactions) requires comparing HeadAnchorDigest against an external anchor.
func (l *Log) HeadAnchorDigest() string {
	l.mu.RLock()
	defer l.mu.RUnlock()
	seq := uint64(0)
	txHash := zeroHash64
	if l.wal != nil {
		seq = l.wal.lastSeq
		txHash = l.wal.lastTxHash
	}
	var enc canonicalEncoder
	enc.writeDomain("uketori:head-anchor:v1")
	enc.writeUint64(seq)
	enc.writeString(txHash)
	return enc.sumHex()
}

// VerifyExternalAnchor verifies that the log has not suffered a whole-tail rollback relative to an external anchor.
func (l *Log) VerifyExternalAnchor(minExpectedSeq uint64, expectedAnchorDigest string) error {
	curSeq := l.CurrentSeq()
	curAnchor := l.HeadAnchorDigest()
	if curSeq < minExpectedSeq {
		return fmt.Errorf("%w: current seq %d < anchored seq %d", ErrExternalAnchorMismatch, curSeq, minExpectedSeq)
	}
	if curSeq == minExpectedSeq && expectedAnchorDigest != "" && curAnchor != expectedAnchorDigest {
		return fmt.Errorf("%w: seq %d digest %s != anchored %s", ErrExternalAnchorMismatch, curSeq, curAnchor, expectedAnchorDigest)
	}
	return nil
}

// ScopeEpoch returns the current active permission epoch for scope (minimum 1).
func (l *Log) ScopeEpoch(scope string) uint64 {
	l.mu.RLock()
	defer l.mu.RUnlock()
	return l.scopeEpochLocked(scope)
}

// AllScopeEpochs returns a copy of all known scopes and their active permission epochs.
func (l *Log) AllScopeEpochs() map[string]uint64 {
	l.mu.RLock()
	defer l.mu.RUnlock()
	out := make(map[string]uint64, len(l.scopeEpochs)+len(l.knownSlots))
	for sc, ep := range l.scopeEpochs {
		if ep < 1 {
			ep = 1
		}
		out[sc] = ep
	}
	for sk := range l.knownSlots {
		if _, ok := out[sk.Scope]; !ok {
			out[sk.Scope] = l.scopeEpochLocked(sk.Scope)
		}
	}
	return out
}

func (l *Log) scopeEpochLocked(scope string) uint64 {
	if ep, ok := l.scopeEpochs[scope]; ok && ep >= 1 {
		return ep
	}
	return 1
}

func (l *Log) scopeEpochAsOfLocked(scope string, knownSeq uint64) uint64 {
	hist := l.epochHistory[scope]
	ep := uint64(1)
	for _, pt := range hist {
		if pt.Seq <= knownSeq {
			ep = pt.Epoch
		} else {
			break
		}
	}
	return ep
}

// Verify re-scans the entire WAL on disk and validates every frame header, CRC32, sequence, and SHA-256 hash chain.
func (l *Log) Verify() error {
	l.mu.RLock()
	defer l.mu.RUnlock()
	if l.closed || l.wal == nil {
		return errors.New("factlog: log is closed")
	}
	return l.wal.verifyAll()
}

// PurgedFact describes a durably committed legal redaction tombstone in the WAL.
type PurgedFact struct {
	Scope  string `json:"scope"`
	FactID string `json:"fact_id"`
	Seq    uint64 `json:"seq"`
	Reason string `json:"reason,omitempty"`
}

// IsFactPurged reports whether (scope, factID) has been legally purged/redacted.
func (l *Log) IsFactPurged(scope, factID string) bool {
	l.mu.RLock()
	defer l.mu.RUnlock()
	_, ok := l.purgedFacts[scopedFactKey{Scope: scope, FactID: factID}]
	return ok
}

// AllPurgedFacts returns a deterministically ordered snapshot of all committed legal redaction tombstones.
func (l *Log) AllPurgedFacts() []PurgedFact {
	l.mu.RLock()
	defer l.mu.RUnlock()
	out := make([]PurgedFact, 0, len(l.purgedFacts))
	for k, rec := range l.purgedFacts {
		out = append(out, PurgedFact{
			Scope:  k.Scope,
			FactID: k.FactID,
			Seq:    rec.Seq,
			Reason: rec.Reason,
		})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Scope != out[j].Scope {
			return out[i].Scope < out[j].Scope
		}
		return out[i].FactID < out[j].FactID
	})
	return out
}

// AllCommittedRevisions returns a snapshot slice of all committed fact revisions in commit order.
func (l *Log) AllCommittedRevisions() []*FactRevision {
	l.mu.RLock()
	defer l.mu.RUnlock()
	out := make([]*FactRevision, len(l.allRevs))
	copy(out, l.allRevs)
	return out
}

// LookupRevision returns a committed revision by its immutable ScopedBundleDigest.
func (l *Log) LookupRevision(revDigest string) (*FactRevision, bool) {
	l.mu.RLock()
	defer l.mu.RUnlock()
	r, ok := l.revByDigest[revDigest]
	return r, ok
}

// RotateScopeEpoch durably increments the permission epoch for scope in the WAL.
func (l *Log) RotateScopeEpoch(scope, clientEventID string) (newEpoch uint64, seq uint64, err error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed || l.readOnly {
		return 0, 0, errors.New("factlog: log is closed or read-only")
	}
	if scope == "" || !utf8.ValidString(scope) || strings.ContainsRune(scope, '\x00') {
		return 0, 0, fmt.Errorf("%w: invalid scope", ErrInvalidEvent)
	}
	if !utf8.ValidString(clientEventID) {
		return 0, 0, ErrInvalidUTF8
	}
	nextEpoch := l.scopeEpochLocked(scope) + 1
	var enc canonicalEncoder
	enc.writeDomain("uketori:epoch-rotate:v1")
	enc.writeString(scope)
	enc.writeUint64(nextEpoch)
	payloadDigest := enc.sumHex()

	if clientEventID != "" {
		if prev, exists := l.idempotency[clientEventID]; exists {
			if prev.PayloadDigest == payloadDigest {
				return l.scopeEpochLocked(scope), prev.Result.Seq, nil
			}
			return 0, 0, ErrIdempotencyConflict
		}
	}

	tx, err := l.wal.appendTx(clientEventID, payloadDigest, []walRecordPayload{
		{
			Kind:  walRecordEpoch,
			Scope: scope,
			Epoch: nextEpoch,
		},
	})
	if err != nil {
		return 0, 0, err
	}
	l.applyCommittedTxLocked(tx)
	return nextEpoch, tx.Seq, nil
}

// PurgeFact durably records a legal redaction/deletion tombstone that suppresses value disclosure across all queries.
func (l *Log) PurgeFact(factID, scope, reason, clientEventID string) (uint64, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed || l.readOnly {
		return 0, errors.New("factlog: log is closed or read-only")
	}
	if factID == "" || scope == "" || strings.ContainsRune(factID, '\x00') || strings.ContainsRune(scope, '\x00') {
		return 0, fmt.Errorf("%w: valid fact_id and scope required for purge", ErrInvalidEvent)
	}
	if !utf8.ValidString(factID) || !utf8.ValidString(scope) || !utf8.ValidString(reason) || !utf8.ValidString(clientEventID) {
		return 0, ErrInvalidUTF8
	}
	var enc canonicalEncoder
	enc.writeDomain("uketori:purge:v1")
	enc.writeString(factID)
	enc.writeString(scope)
	enc.writeString(reason)
	payloadDigest := enc.sumHex()

	if clientEventID != "" {
		if prev, exists := l.idempotency[clientEventID]; exists {
			if prev.PayloadDigest == payloadDigest {
				return prev.Result.Seq, nil
			}
			return 0, ErrIdempotencyConflict
		}
	}

	tx, err := l.wal.appendTx(clientEventID, payloadDigest, []walRecordPayload{
		{
			Kind:   walRecordPurge,
			FactID: factID,
			Scope:  scope,
			Reason: reason,
		},
	})
	if err != nil {
		return 0, err
	}
	l.applyCommittedTxLocked(tx)
	return tx.Seq, nil
}

// Ingest validates, checks idempotency and CAS preconditions, durably commits to the WAL, and updates MVCC indices.
func (l *Log) Ingest(req IngestRequest) (CommitResult, error) {
	l.mu.Lock()
	defer l.mu.Unlock()

	if l.closed || l.readOnly {
		return CommitResult{}, errors.New("factlog: log is closed or read-only")
	}
	if len(req.Events) == 0 {
		return CommitResult{}, fmt.Errorf("%w: empty events slice", ErrInvalidEvent)
	}
	if !utf8.ValidString(req.ClientEventID) {
		return CommitResult{}, ErrInvalidUTF8
	}

	normalized := make([]FactEvent, len(req.Events))
	for i, ev := range req.Events {
		norm, err := l.normalizeAndValidateEventLocked(ev)
		if err != nil {
			return CommitResult{}, err
		}
		normalized[i] = norm
	}

	// Enforce CrossScopeRejectIngest policy when configured.
	if l.crossScopePolicy == CrossScopeRejectIngest {
		if err := l.checkCrossScopeIngestLocked(normalized); err != nil {
			return CommitResult{}, err
		}
	}

	payloadDigest := ComputeRequestPayloadDigest(normalized)
	if req.ClientEventID != "" {
		if prev, exists := l.idempotency[req.ClientEventID]; exists {
			if prev.PayloadDigest == payloadDigest {
				replay := prev.Result
				replay.IdempotentReplay = true
				return replay, nil
			}
			return CommitResult{}, ErrIdempotencyConflict
		}
	}

	// Verify per-(entity, attribute, scope) expected_previous_rev CAS across the atomic batch.
	workingLatest := make(map[SlotKey]string, len(normalized))
	getLatest := func(k SlotKey) string {
		if v, ok := workingLatest[k]; ok {
			return v
		}
		return l.latestSlotRev[k]
	}

	nextSeq := l.wal.lastSeq + 1
	walRecords := make([]walRecordPayload, 0, len(normalized))

	for i, ev := range normalized {
		slot := SlotKey{Entity: ev.Entity, Attribute: ev.Attribute, Scope: ev.Scope}
		prevRev := getLatest(slot)
		if ev.ExpectedPreviousRev != nil && *ev.ExpectedPreviousRev != prevRev {
			return CommitResult{}, fmt.Errorf("%w: slot (%s,%s,%s) expected %q, current is %q",
				ErrCASConflict, ev.Entity, ev.Attribute, ev.Scope, *ev.ExpectedPreviousRev, prevRev)
		}

		rawDigest := ComputeRawDigest(ev.RawSource, ev.ProvenanceURI, ev.ProvenanceRev, ev.ByteSpan)
		canonicalDigest := ComputeCanonicalFactDigest(ev)
		bundleDigest := ComputeScopedBundleDigest(ev, rawDigest, canonicalDigest)

		deps := append([]string(nil), ev.DependsOnRevs...)
		sort.Strings(deps)

		rev := &FactRevision{
			Seq:                      nextSeq,
			RecordIndex:              i,
			FactID:                   ev.FactID,
			Op:                       ev.Op,
			Entity:                   ev.Entity,
			Attribute:                ev.Attribute,
			Value:                    ev.Value,
			CanonicalDecimal:         ev.CanonicalDecimal,
			Unit:                     ev.Unit,
			Polarity:                 ev.Polarity,
			Exception:                ev.Exception,
			ProvenanceURI:            ev.ProvenanceURI,
			ProvenanceRev:            ev.ProvenanceRev,
			ByteSpan:                 ev.ByteSpan,
			RawSource:                ev.RawSource,
			Source:                   ev.Source,
			AuthorityPriority:        ev.AuthorityPriority,
			Scope:                    ev.Scope,
			PermissionEpoch:          ev.PermissionEpoch,
			DependsOnRevs:            deps,
			MandatoryExceptionOfFact: ev.MandatoryExceptionOfFact,
			ScopedSummaryApproved:    ev.ScopedSummaryApproved,
			ValidFrom:                ev.ValidFrom,
			ValidTo:                  ev.ValidTo,
			ObservedAt:               ev.ObservedAt,
			PublishedAt:              ev.PublishedAt,
			PreviousSlotRev:          prevRev,
			RawDigest:                rawDigest,
			CanonicalFactDigest:      canonicalDigest,
			ScopedBundleDigest:       bundleDigest,
		}
		workingLatest[slot] = bundleDigest
		walRecords = append(walRecords, walRecordPayload{
			Kind: walRecordFact,
			Fact: rev,
		})
	}

	tx, err := l.wal.appendTx(req.ClientEventID, payloadDigest, walRecords)
	if err != nil {
		return CommitResult{}, err
	}
	res := l.applyCommittedTxLocked(tx)
	return res, nil
}

func (l *Log) normalizeAndValidateEventLocked(ev FactEvent) (FactEvent, error) {
	fields := []string{
		ev.FactID, string(ev.Op), ev.Entity, ev.Attribute, ev.Value,
		ev.CanonicalDecimal, ev.Unit, ev.Polarity, ev.Exception,
		ev.ProvenanceURI, ev.ProvenanceRev, ev.RawSource, ev.Source, ev.Scope,
		ev.MandatoryExceptionOfFact,
	}
	for _, s := range fields {
		if !utf8.ValidString(s) {
			return FactEvent{}, ErrInvalidUTF8
		}
	}
	for _, dep := range ev.DependsOnRevs {
		if !utf8.ValidString(dep) || strings.ContainsRune(dep, '\x00') {
			return FactEvent{}, ErrInvalidUTF8
		}
	}
	if ev.ExpectedPreviousRev != nil && !utf8.ValidString(*ev.ExpectedPreviousRev) {
		return FactEvent{}, ErrInvalidUTF8
	}
	if strings.ContainsRune(ev.FactID, '\x00') || strings.ContainsRune(ev.Scope, '\x00') || strings.ContainsRune(ev.MandatoryExceptionOfFact, '\x00') {
		return FactEvent{}, fmt.Errorf("%w: identifier fields cannot contain NUL byte", ErrInvalidEvent)
	}
	if ev.Op == "" {
		ev.Op = OpAssert
	}
	if ev.Op != OpAssert && ev.Op != OpRetract {
		return FactEvent{}, fmt.Errorf("%w: unsupported op %q", ErrInvalidEvent, ev.Op)
	}
	if ev.FactID == "" || ev.Entity == "" || ev.Attribute == "" || ev.Scope == "" {
		return FactEvent{}, fmt.Errorf("%w: fact_id, entity, attribute, and scope are required", ErrInvalidEvent)
	}
	if ev.ValidFrom >= ev.ValidTo {
		return FactEvent{}, fmt.Errorf("%w: valid interval [%d, %d) must have valid_from < valid_to", ErrInvalidEvent, ev.ValidFrom, ev.ValidTo)
	}
	if ev.ByteSpan[0] < 0 || ev.ByteSpan[1] < ev.ByteSpan[0] {
		return FactEvent{}, fmt.Errorf("%w: invalid byte_span [%d, %d)", ErrInvalidEvent, ev.ByteSpan[0], ev.ByteSpan[1])
	}
	if ev.Source == "" {
		ev.Source = "default"
	}
	if ev.Polarity == "" {
		ev.Polarity = PolarityAffirmative
	}
	if ev.PermissionEpoch == 0 {
		ev.PermissionEpoch = l.scopeEpochLocked(ev.Scope)
	}
	return ev, nil
}

func (l *Log) applyCommittedTxLocked(tx committedTx) CommitResult {
	var revs []*FactRevision
	for _, rec := range tx.Records {
		switch rec.Kind {
		case walRecordFact:
			if rec.Fact == nil {
				continue
			}
			rev := rec.Fact
			l.allRevs = append(l.allRevs, rev)
			l.revByDigest[rev.ScopedBundleDigest] = rev

			slot := SlotKey{Entity: rev.Entity, Attribute: rev.Attribute, Scope: rev.Scope}
			l.latestSlotRev[slot] = rev.ScopedBundleDigest
			if l.knownSlots[slot] == nil {
				l.knownSlots[slot] = make(map[string]struct{})
			}
			l.knownSlots[slot][rev.Source] = struct{}{}

			if rev.PermissionEpoch > l.scopeEpochs[rev.Scope] {
				l.scopeEpochs[rev.Scope] = rev.PermissionEpoch
			}

			l.applyBitemporalSplitLocked(rev)
			revs = append(revs, rev)

		case walRecordEpoch:
			if rec.Epoch > l.scopeEpochs[rec.Scope] {
				l.scopeEpochs[rec.Scope] = rec.Epoch
			}
			l.epochHistory[rec.Scope] = append(l.epochHistory[rec.Scope], epochPoint{
				Seq:   tx.Seq,
				Epoch: rec.Epoch,
			})

		case walRecordPurge:
			pKey := scopedFactKey{Scope: rec.Scope, FactID: rec.FactID}
			l.purgedFacts[pKey] = purgeRecord{Seq: tx.Seq, Reason: rec.Reason}
			l.purgeGen++
		}
	}

	res := CommitResult{
		Seq:           tx.Seq,
		TxHash:        tx.TxHash,
		ClientEventID: tx.ClientEventID,
		PayloadDigest: tx.PayloadDigest,
		Revisions:     revs,
	}
	if tx.ClientEventID != "" {
		l.idempotency[tx.ClientEventID] = idempotencyEntry{
			PayloadDigest: tx.PayloadDigest,
			Result:        res,
		}
	}
	return res
}

func appendUniqueSlot(list []SlotKey, s SlotKey) []SlotKey {
	for _, existing := range list {
		if existing == s {
			return list
		}
	}
	return append(list, s)
}

// applyBitemporalSplitLocked splits any currently open [v0, v1) x [s0, inf) slices for the same
// (entity, attribute, scope, source) that overlap rev's valid interval [rev.ValidFrom, rev.ValidTo),
// closing the overlapped slice at s_new = rev.Seq without mutating historical answers for known_seq < rev.Seq.
func (l *Log) applyBitemporalSplitLocked(rev *FactRevision) {
	ak := authoritySlotKey{
		Entity:    rev.Entity,
		Attribute: rev.Attribute,
		Scope:     rev.Scope,
		Source:    rev.Source,
	}
	existing := l.slicesByAuth[ak]
	sNew := rev.Seq
	ev0, ev1 := rev.ValidFrom, rev.ValidTo

	updated := make([]bitemporalSlice, 0, len(existing)+3)
	for _, sl := range existing {
		if sl.SysTo != openEndedSeq || sl.ValidTo <= ev0 || sl.ValidFrom >= ev1 {
			updated = append(updated, sl)
			continue
		}
		// Close existing slice at sNew so queries for knownSeq in [sl.SysFrom, sNew) remain unchanged.
		closed := sl
		closed.SysTo = sNew
		if closed.SysFrom < closed.SysTo {
			updated = append(updated, closed)
		}
		// Carry forward non-overlapping valid-time remainders for [sNew, openEndedSeq).
		if sl.ValidFrom < ev0 {
			updated = append(updated, bitemporalSlice{
				ValidFrom: sl.ValidFrom,
				ValidTo:   ev0,
				SysFrom:   sNew,
				SysTo:     openEndedSeq,
				Rev:       sl.Rev,
			})
		}
		if sl.ValidTo > ev1 {
			updated = append(updated, bitemporalSlice{
				ValidFrom: ev1,
				ValidTo:   sl.ValidTo,
				SysFrom:   sNew,
				SysTo:     openEndedSeq,
				Rev:       sl.Rev,
			})
		}
	}

	// Add the new slice (both assertions and retraction tombstones are preserved for auditability).
	updated = append(updated, bitemporalSlice{
		ValidFrom: ev0,
		ValidTo:   ev1,
		SysFrom:   sNew,
		SysTo:     openEndedSeq,
		Rev:       rev,
	})
	l.slicesByAuth[ak] = updated
}

// AsOf executes a deterministic bi-temporal MVCC point query across allowed scopes.
func (l *Log) AsOf(q AsOfQuery) (Snapshot, error) {
	l.mu.RLock()
	defer l.mu.RUnlock()

	if l.closed {
		return Snapshot{}, errors.New("factlog: log is closed")
	}

	curSeq := uint64(0)
	if l.wal != nil {
		curSeq = l.wal.lastSeq
	}
	if q.MinSystemSeq > curSeq {
		return Snapshot{}, fmt.Errorf("%w: have seq=%d, need min_system_seq=%d", ErrReplicaLag, curSeq, q.MinSystemSeq)
	}

	knownSeq := q.KnownSeq
	if q.LatestKnown {
		knownSeq = curSeq
	}

	scopeSet := make(map[string]struct{}, len(q.Scopes))
	sortedScopes := make([]string, 0, len(q.Scopes))
	scopeEpochs := make(map[string]uint64, len(q.Scopes))
	for _, sc := range q.Scopes {
		if sc == "" {
			continue
		}
		curEpoch := l.scopeEpochLocked(sc)
		if callerEp, provided := q.CallerScopeEpochs[sc]; provided && callerEp < curEpoch {
			return Snapshot{}, fmt.Errorf("%w: scope %q caller_epoch=%d < active_epoch=%d",
				ErrPermissionEpochRevoked, sc, callerEp, curEpoch)
		}
		if _, dup := scopeSet[sc]; !dup {
			scopeSet[sc] = struct{}{}
			sortedScopes = append(sortedScopes, sc)
			scopeEpochs[sc] = curEpoch
		}
	}
	sort.Strings(sortedScopes)

	snap := Snapshot{
		ValidAt:       q.ValidAt,
		KnownSeq:      knownSeq,
		CurrentLogSeq: curSeq,
		Scopes:        sortedScopes,
		ScopeEpochs:   scopeEpochs,
		byKey:         make(map[SlotKey]int),
	}
	if len(scopeSet) == 0 {
		return snap, nil
	}

	// Compute active cross-scope mandatory exception scopes per base FactID at (q.ValidAt, knownSeq).
	// Under CrossScopeWithholdBase (default), if base fact A has an active mandatory exception C in a
	// scope NOT held by the caller (and A does not carry ScopedSummaryApproved=true), A is silently withheld
	// so the caller sees neither incomplete A nor any existence/error hint of restricted C.
	requiredExceptionScopes := l.activeExceptionScopesAtLocked(q.ValidAt, knownSeq)

	// Gather matching candidate slots in allowed scopes.
	slotKeys := make([]SlotKey, 0, len(l.knownSlots))
	for sk := range l.knownSlots {
		if _, allowed := scopeSet[sk.Scope]; allowed {
			slotKeys = append(slotKeys, sk)
		}
	}
	sort.Slice(slotKeys, func(i, j int) bool {
		if slotKeys[i].Scope != slotKeys[j].Scope {
			return slotKeys[i].Scope < slotKeys[j].Scope
		}
		if slotKeys[i].Entity != slotKeys[j].Entity {
			return slotKeys[i].Entity < slotKeys[j].Entity
		}
		return slotKeys[i].Attribute < slotKeys[j].Attribute
	})

	for _, sk := range slotKeys {
		activeEpoch := l.scopeEpochLocked(sk.Scope)
		sources := l.knownSlots[sk]
		var activeRevs []*FactRevision
		sawPurgedActive := false

		for src := range sources {
			ak := authoritySlotKey{
				Entity:    sk.Entity,
				Attribute: sk.Attribute,
				Scope:     sk.Scope,
				Source:    src,
			}
			for _, sl := range l.slicesByAuth[ak] {
				if q.ValidAt >= sl.ValidFrom && q.ValidAt < sl.ValidTo &&
					knownSeq >= sl.SysFrom && knownSeq < sl.SysTo {
					if sl.Rev != nil && sl.Rev.Op == OpAssert {
						if _, factPurged := l.purgedFacts[scopedFactKey{Scope: sk.Scope, FactID: sl.Rev.FactID}]; factPurged {
							sawPurgedActive = true
							break
						}
						if q.RequireCurrentEpoch && sl.Rev.PermissionEpoch < activeEpoch {
							break
						}
						if l.shouldWithholdCrossScopeLocked(sl.Rev, scopeSet, requiredExceptionScopes) {
							break
						}
						activeRevs = append(activeRevs, sl.Rev)
					}
					break
				}
			}
		}

		if len(activeRevs) == 0 {
			if sawPurgedActive {
				idx := len(snap.Slots)
				snap.Slots = append(snap.Slots, SlotResolution{
					Entity:    sk.Entity,
					Attribute: sk.Attribute,
					Scope:     sk.Scope,
					Status:    StatusRedacted,
				})
				snap.byKey[sk] = idx
			}
			continue
		}

		res := resolveMultiAuthority(sk, activeRevs)
		idx := len(snap.Slots)
		snap.Slots = append(snap.Slots, res)
		snap.byKey[sk] = idx
	}

	return snap, nil
}

func resolveMultiAuthority(sk SlotKey, revs []*FactRevision) SlotResolution {
	maxPrio := revs[0].AuthorityPriority
	for _, r := range revs[1:] {
		if r.AuthorityPriority > maxPrio {
			maxPrio = r.AuthorityPriority
		}
	}
	top := make([]*FactRevision, 0, len(revs))
	for _, r := range revs {
		if r.AuthorityPriority == maxPrio {
			top = append(top, r)
		}
	}
	sort.Slice(top, func(i, j int) bool {
		if top[i].Source != top[j].Source {
			return top[i].Source < top[j].Source
		}
		return top[i].ScopedBundleDigest < top[j].ScopedBundleDigest
	})

	if len(top) == 1 {
		return SlotResolution{
			Entity:     sk.Entity,
			Attribute:  sk.Attribute,
			Scope:      sk.Scope,
			Status:     StatusResolved,
			Winner:     top[0],
			Candidates: top,
		}
	}

	base := top[0]
	for _, r := range top[1:] {
		if !sameCanonicalClaim(base, r) {
			return SlotResolution{
				Entity:     sk.Entity,
				Attribute:  sk.Attribute,
				Scope:      sk.Scope,
				Status:     StatusConflict,
				Winner:     nil,
				Candidates: top,
			}
		}
	}

	return SlotResolution{
		Entity:     sk.Entity,
		Attribute:  sk.Attribute,
		Scope:      sk.Scope,
		Status:     StatusResolved,
		Winner:     top[0],
		Candidates: top,
	}
}

func sameCanonicalClaim(a, b *FactRevision) bool {
	if a.Value != b.Value ||
		a.CanonicalDecimal != b.CanonicalDecimal ||
		a.Unit != b.Unit ||
		a.Polarity != b.Polarity ||
		a.Exception != b.Exception ||
		a.MandatoryExceptionOfFact != b.MandatoryExceptionOfFact ||
		len(a.DependsOnRevs) != len(b.DependsOnRevs) {
		return false
	}
	for i := range a.DependsOnRevs {
		if a.DependsOnRevs[i] != b.DependsOnRevs[i] {
			return false
		}
	}
	return true
}

func (l *Log) checkCrossScopeIngestLocked(batch []FactEvent) error {
	batchFacts := make(map[string]FactEvent, len(batch))
	for _, ev := range batch {
		batchFacts[ev.FactID] = ev
	}
	for _, ev := range batch {
		if ev.Op != OpAssert {
			continue
		}
		if ev.MandatoryExceptionOfFact != "" {
			if baseEv, inBatch := batchFacts[ev.MandatoryExceptionOfFact]; inBatch {
				if baseEv.Scope != ev.Scope && !baseEv.ScopedSummaryApproved {
					return fmt.Errorf("%w: exception %s (scope=%s) modifies base %s (scope=%s)",
						ErrCrossScopeDependency, ev.FactID, ev.Scope, baseEv.FactID, baseEv.Scope)
				}
			}
			for _, r := range l.allRevs {
				if r.FactID == ev.MandatoryExceptionOfFact && r.Op == OpAssert && r.Scope != ev.Scope && !r.ScopedSummaryApproved {
					return fmt.Errorf("%w: exception %s (scope=%s) modifies base %s (scope=%s)",
						ErrCrossScopeDependency, ev.FactID, ev.Scope, r.FactID, r.Scope)
				}
			}
		}
		for _, depDig := range ev.DependsOnRevs {
			if depRev, ok := l.revByDigest[depDig]; ok && depRev.Scope != ev.Scope && !ev.ScopedSummaryApproved {
				return fmt.Errorf("%w: fact %s (scope=%s) depends on revision in scope %s",
					ErrCrossScopeDependency, ev.FactID, ev.Scope, depRev.Scope)
			}
		}
	}
	return nil
}

func (l *Log) activeExceptionScopesAtLocked(validAt int64, knownSeq uint64) map[string][]string {
	out := make(map[string][]string)
	for _, slices := range l.slicesByAuth {
		for _, sl := range slices {
			if validAt >= sl.ValidFrom && validAt < sl.ValidTo &&
				knownSeq >= sl.SysFrom && knownSeq < sl.SysTo {
				if sl.Rev != nil && sl.Rev.Op == OpAssert && sl.Rev.MandatoryExceptionOfFact != "" {
					if _, purged := l.purgedFacts[scopedFactKey{Scope: sl.Rev.Scope, FactID: sl.Rev.FactID}]; !purged {
						out[sl.Rev.MandatoryExceptionOfFact] = append(out[sl.Rev.MandatoryExceptionOfFact], sl.Rev.Scope)
					}
				}
				break
			}
		}
	}
	return out
}

func (l *Log) shouldWithholdCrossScopeLocked(rev *FactRevision, callerScopes map[string]struct{}, reqExcScopes map[string][]string) bool {
	if rev.ScopedSummaryApproved {
		return false
	}
	for _, reqSc := range reqExcScopes[rev.FactID] {
		if _, has := callerScopes[reqSc]; !has {
			return true
		}
	}
	for _, depDig := range rev.DependsOnRevs {
		if depRev, ok := l.revByDigest[depDig]; ok {
			if _, has := callerScopes[depRev.Scope]; !has {
				return true
			}
		}
	}
	return false
}

// TransitionFreeValidInterval returns the exact half-open interval [lo, hi) containing validAt
// within which ZERO valid-time [v0, v1) slice transitions occur at knownSeq across the log.
func (l *Log) TransitionFreeValidInterval(validAt int64, knownSeq uint64) (lo, hi int64) {
	return l.transitionFreeValidIntervalInternal(validAt, knownSeq, nil, false)
}

// TransitionFreeValidIntervalForScopes returns the exact half-open interval [lo, hi) containing validAt
// within which ZERO valid-time [v0, v1) visibility transitions occur at knownSeq for the caller's
// authorized scopes (preventing cross-tenant valid-time boundary leakage into scoped cache digests).
func (l *Log) TransitionFreeValidIntervalForScopes(validAt int64, knownSeq uint64, scopes []string) (lo, hi int64) {
	return l.transitionFreeValidIntervalInternal(validAt, knownSeq, scopes, true)
}

func (l *Log) transitionFreeValidIntervalInternal(validAt int64, knownSeq uint64, scopes []string, restrictScopes bool) (lo, hi int64) {
	l.mu.RLock()
	defer l.mu.RUnlock()

	lo = math.MinInt64
	hi = math.MaxInt64
	if restrictScopes && len(scopes) == 0 {
		return lo, hi
	}

	var scopeSet map[string]struct{}
	var baseFactIDsInScope map[string]struct{}
	if restrictScopes {
		scopeSet = make(map[string]struct{}, len(scopes))
		for _, sc := range scopes {
			if sc != "" {
				scopeSet[sc] = struct{}{}
			}
		}
		if len(scopeSet) == 0 {
			return lo, hi
		}
		baseFactIDsInScope = make(map[string]struct{})
		for _, r := range l.allRevs {
			if _, ok := scopeSet[r.Scope]; ok {
				if _, purged := l.purgedFacts[scopedFactKey{Scope: r.Scope, FactID: r.FactID}]; !purged {
					baseFactIDsInScope[r.FactID] = struct{}{}
				}
			}
		}
	}

	for ak, slices := range l.slicesByAuth {
		_, inCallerScope := scopeSet[ak.Scope]
		for _, sl := range slices {
			if knownSeq < sl.SysFrom || knownSeq >= sl.SysTo {
				continue
			}
			if sl.Rev != nil {
				if _, purged := l.purgedFacts[scopedFactKey{Scope: sl.Rev.Scope, FactID: sl.Rev.FactID}]; purged {
					continue
				}
			}
			if restrictScopes && !inCallerScope {
				// Only an active mandatory cross-scope exception targeting a base fact in caller's scope
				// can affect visibility in caller's scope; unrelated foreign-tenant timestamps must never leak.
				if sl.Rev == nil || sl.Rev.Op != OpAssert || sl.Rev.MandatoryExceptionOfFact == "" {
					continue
				}
				if _, affectsCallerBase := baseFactIDsInScope[sl.Rev.MandatoryExceptionOfFact]; !affectsCallerBase {
					continue
				}
			}
			for _, pt := range [2]int64{sl.ValidFrom, sl.ValidTo} {
				if pt <= validAt && pt > lo {
					lo = pt
				}
				if pt > validAt && pt < hi {
					hi = pt
				}
			}
		}
	}
	return lo, hi
}
