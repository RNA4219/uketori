package factlog

import (
	"bytes"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestBitemporal55CellGoldTable(t *testing.T) {
	dir := t.TempDir()
	l, err := Open(dir)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer l.Close()

	// s=1 writes A on [0,10)
	if _, err := l.Ingest(IngestRequest{
		ClientEventID: "ev-1",
		Events: []FactEvent{{
			FactID:    "f1",
			Op:        OpAssert,
			Entity:    "service.alpha",
			Attribute: "tier",
			Value:     "A",
			Scope:     "tenant:core",
			ValidFrom: 0,
			ValidTo:   10,
		}},
	}); err != nil {
		t.Fatalf("s=1 ingest: %v", err)
	}

	// s=2 corrects [3,7) to B
	if _, err := l.Ingest(IngestRequest{
		ClientEventID: "ev-2",
		Events: []FactEvent{{
			FactID:    "f1",
			Op:        OpAssert,
			Entity:    "service.alpha",
			Attribute: "tier",
			Value:     "B",
			Scope:     "tenant:core",
			ValidFrom: 3,
			ValidTo:   7,
		}},
	}); err != nil {
		t.Fatalf("s=2 ingest: %v", err)
	}

	// s=3 retracts [5,6)
	if _, err := l.Ingest(IngestRequest{
		ClientEventID: "ev-3",
		Events: []FactEvent{{
			FactID:    "f1",
			Op:        OpRetract,
			Entity:    "service.alpha",
			Attribute: "tier",
			Scope:     "tenant:core",
			ValidFrom: 5,
			ValidTo:   6,
		}},
	}); err != nil {
		t.Fatalf("s=3 retract: %v", err)
	}

	// s=4 writes C on [5,6)
	if _, err := l.Ingest(IngestRequest{
		ClientEventID: "ev-4",
		Events: []FactEvent{{
			FactID:    "f1",
			Op:        OpAssert,
			Entity:    "service.alpha",
			Attribute: "tier",
			Value:     "C",
			Scope:     "tenant:core",
			ValidFrom: 5,
			ValidTo:   6,
		}},
	}); err != nil {
		t.Fatalf("s=4 ingest: %v", err)
	}

	gold := []string{
		"-----------",
		"AAAAAAAAAA-",
		"AAABBBBAAA-",
		"AAABB-BAAA-",
		"AAABBCBAAA-",
	}

	checkMatrix := func(lg *Log) {
		t.Helper()
		for s := uint64(0); s <= 4; s++ {
			for v := int64(0); v <= 10; v++ {
				snap, err := lg.AsOf(AsOfQuery{
					ValidAt:  v,
					KnownSeq: s,
					Scopes:   []string{"tenant:core"},
				})
				if err != nil {
					t.Fatalf("AsOf(v=%d,s=%d): %v", v, s, err)
				}
				got := "-"
				if sl, ok := snap.Get("service.alpha", "tier", "tenant:core"); ok && sl.Status == StatusResolved && sl.Winner != nil {
					got = sl.Winner.Value
				}
				want := string(gold[s][v])
				if got != want {
					t.Fatalf("cell (v=%d, s=%d): got %q, want %q", v, s, got, want)
				}
			}
		}
	}

	checkMatrix(l)

	// Explicitly check v=5 across s=0..4 and v=7 at s=4.
	wantV5 := map[uint64]string{0: "-", 1: "A", 2: "B", 3: "-", 4: "C"}
	for s, want := range wantV5 {
		snap, err := l.AsOf(AsOfQuery{ValidAt: 5, KnownSeq: s, Scopes: []string{"tenant:core"}})
		if err != nil {
			t.Fatal(err)
		}
		got := "-"
		if sl, ok := snap.Get("service.alpha", "tier", "tenant:core"); ok && sl.Winner != nil {
			got = sl.Winner.Value
		}
		if got != want {
			t.Fatalf("v=5, s=%d: got %q, want %q", s, got, want)
		}
	}
	snapV7, _ := l.AsOf(AsOfQuery{ValidAt: 7, KnownSeq: 4, Scopes: []string{"tenant:core"}})
	if sl, ok := snapV7.Get("service.alpha", "tier", "tenant:core"); !ok || sl.Winner == nil || sl.Winner.Value != "A" {
		t.Fatalf("v=7, s=4: expected A, got %+v", sl)
	}

	// Reopen from WAL and re-verify all 55 cells and WAL integrity.
	if err := l.Verify(); err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if err := l.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	reopened, err := Open(dir)
	if err != nil {
		t.Fatalf("Reopen: %v", err)
	}
	defer reopened.Close()
	checkMatrix(reopened)
}

func TestWALCrashTruncationAndMidLogFailClosed(t *testing.T) {
	dir := t.TempDir()
	l, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	for i, val := range []string{"v1", "v2", "v3"} {
		if _, err := l.Ingest(IngestRequest{
			Events: []FactEvent{{
				FactID:    "f1",
				Op:        OpAssert,
				Entity:    "node",
				Attribute: "state",
				Value:     val,
				Scope:     "s1",
				ValidFrom: int64(i * 10),
				ValidTo:   int64((i + 1) * 10),
			}},
		}); err != nil {
			t.Fatal(err)
		}
	}
	if err := l.Close(); err != nil {
		t.Fatal(err)
	}

	walPath := filepath.Join(dir, "wal.log")
	cleanWAL, err := os.ReadFile(walPath)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Append an incomplete trailing transaction (valid BEGIN + RECORD, missing END).
	dirTail := t.TempDir()
	tailWALPath := filepath.Join(dirTail, "wal.log")
	var partial []byte
	partial = append(partial, cleanWAL...)
	beginBytes, _ := marshalJSONLine(walBeginPayload{
		Type:     "BEGIN",
		Seq:      4,
		PrevHash: l.CurrentTxHash(),
	})
	var tmpBuf = make([]byte, 0, 256)
	_ = tmpBuf
	// Write a genuine BEGIN frame for seq=4 followed by 5 torn bytes.
	var frameBuf = newWALTestFrame(t, frameBegin, 4, beginBytes)
	partial = append(partial, frameBuf...)
	partial = append(partial, []byte{0x02, 0x04, 0x00, 0x00, 0x00}...)
	if err := os.WriteFile(tailWALPath, partial, 0o644); err != nil {
		t.Fatal(err)
	}

	recovered, err := Open(dirTail)
	if err != nil {
		t.Fatalf("expected clean tail truncation recovery, got: %v", err)
	}
	if !recovered.DidTruncateIncompleteTail() {
		t.Fatalf("expected DidTruncateIncompleteTail() == true")
	}
	if recovered.CurrentSeq() != 3 {
		t.Fatalf("expected recovered seq=3, got %d", recovered.CurrentSeq())
	}
	_ = recovered.Close()

	// 2. Corrupt 1 byte in the middle of committed WAL -> MUST fail closed with ErrCorruptWAL.
	dirMid := t.TempDir()
	midWALPath := filepath.Join(dirMid, "wal.log")
	corruptMid := append([]byte(nil), cleanWAL...)
	corruptMid[len(walMagicHeader)+25] ^= 0xFF
	if err := os.WriteFile(midWALPath, corruptMid, 0o644); err != nil {
		t.Fatal(err)
	}
	if badLog, err := Open(dirMid); !errors.Is(err, ErrCorruptWAL) {
		if badLog != nil {
			_ = badLog.Close()
		}
		t.Fatalf("expected ErrCorruptWAL on mid-log corruption, got: %v", err)
	}

	// 3. Corrupt payload length beyond MaxFramePayloadBytes at tail -> MUST fail closed.
	dirLen := t.TempDir()
	lenWALPath := filepath.Join(dirLen, "wal.log")
	corruptLen := append([]byte(nil), cleanWAL...)
	var oversizeHdr [walFrameHeaderLen]byte
	oversizeHdr[0] = frameBegin
	binary.LittleEndian.PutUint64(oversizeHdr[1:9], 4)
	binary.LittleEndian.PutUint32(oversizeHdr[9:13], MaxFramePayloadBytes+100)
	corruptLen = append(corruptLen, oversizeHdr[:]...)
	if err := os.WriteFile(lenWALPath, corruptLen, 0o644); err != nil {
		t.Fatal(err)
	}
	if badLog, err := Open(dirLen); !errors.Is(err, ErrCorruptWAL) {
		if badLog != nil {
			_ = badLog.Close()
		}
		t.Fatalf("expected ErrCorruptWAL on length limit violation, got: %v", err)
	}
}

func TestIdempotencyCASConflictsAndDigests(t *testing.T) {
	dir := t.TempDir()
	l, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()

	emptyPrev := ""
	ev := FactEvent{
		FactID:              "lat-p99",
		Op:                  OpAssert,
		Entity:              "gateway",
		Attribute:           "p99_latency",
		Value:               "11.0",
		CanonicalDecimal:    "11.0",
		Unit:                "ms",
		Polarity:            PolarityAffirmative,
		Exception:           "excludes before 09:00",
		ProvenanceURI:       "doc://slo/2026",
		ProvenanceRev:       "r1",
		ByteSpan:            [2]int64{10, 42},
		RawSource:           "gateway p99_latency = 11.0 ms (excludes before 09:00)",
		Source:              "telemetry-a",
		AuthorityPriority:   10,
		Scope:               "prod",
		ValidFrom:           0,
		ValidTo:             100,
		ExpectedPreviousRev: &emptyPrev,
	}

	res1, err := l.Ingest(IngestRequest{ClientEventID: "req-100", Events: []FactEvent{ev}})
	if err != nil {
		t.Fatalf("first ingest: %v", err)
	}
	if res1.IdempotentReplay || res1.Seq != 1 {
		t.Fatalf("unexpected first result: %+v", res1)
	}

	// Idempotent replay with identical payload -> no new seq, IdempotentReplay=true.
	resReplay, err := l.Ingest(IngestRequest{ClientEventID: "req-100", Events: []FactEvent{ev}})
	if err != nil {
		t.Fatalf("replay ingest: %v", err)
	}
	if !resReplay.IdempotentReplay || resReplay.Seq != 1 || l.CurrentSeq() != 1 {
		t.Fatalf("expected idempotent replay at seq=1, got %+v (curSeq=%d)", resReplay, l.CurrentSeq())
	}

	// Reusing client_event_id with mutated payload -> ErrIdempotencyConflict.
	evMut := ev
	evMut.Value = "12.0"
	if _, err := l.Ingest(IngestRequest{ClientEventID: "req-100", Events: []FactEvent{evMut}}); !errors.Is(err, ErrIdempotencyConflict) {
		t.Fatalf("expected ErrIdempotencyConflict, got %v", err)
	}

	// Stale expected_previous_rev ("") -> ErrCASConflict.
	if _, err := l.Ingest(IngestRequest{ClientEventID: "req-101", Events: []FactEvent{evMut}}); !errors.Is(err, ErrCASConflict) {
		t.Fatalf("expected ErrCASConflict, got %v", err)
	}

	// Valid CAS update with shifted whitespace byte span -> CanonicalFactDigest stays equal, ScopedBundleDigest updates!
	prevRev := res1.Revisions[0].ScopedBundleDigest
	evSpanShift := ev
	evSpanShift.ExpectedPreviousRev = &prevRev
	evSpanShift.ByteSpan = [2]int64{12, 44}
	evSpanShift.RawSource = "  gateway p99_latency = 11.0 ms (excludes before 09:00)"
	res2, err := l.Ingest(IngestRequest{ClientEventID: "req-102", Events: []FactEvent{evSpanShift}})
	if err != nil {
		t.Fatalf("valid CAS update: %v", err)
	}
	r1 := res1.Revisions[0]
	r2 := res2.Revisions[0]
	if r1.CanonicalFactDigest != r2.CanonicalFactDigest {
		t.Fatalf("expected identical CanonicalFactDigest across whitespace/span shift")
	}
	if r1.RawDigest == r2.RawDigest || r1.ScopedBundleDigest == r2.ScopedBundleDigest {
		t.Fatalf("expected RawDigest and ScopedBundleDigest to update when byte span shifted")
	}

	// Multi-authority conflict preservation: equal priority authority contradicts telemetry-a.
	_, err = l.Ingest(IngestRequest{
		ClientEventID: "req-103",
		Events: []FactEvent{{
			FactID:            "lat-p99-b",
			Op:                OpAssert,
			Entity:            "gateway",
			Attribute:         "p99_latency",
			Value:             "19.5",
			CanonicalDecimal:  "19.5",
			Unit:              "ms",
			Source:            "telemetry-b",
			AuthorityPriority: 10,
			Scope:             "prod",
			ValidFrom:         0,
			ValidTo:           100,
		}},
	})
	if err != nil {
		t.Fatalf("authority-b ingest: %v", err)
	}

	snap, err := l.AsOf(AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"prod"}})
	if err != nil {
		t.Fatal(err)
	}
	sl, ok := snap.Get("gateway", "p99_latency", "prod")
	if !ok || sl.Status != StatusConflict || sl.Winner != nil || len(sl.Candidates) != 2 {
		t.Fatalf("expected StatusConflict with 2 candidates, got %+v", sl)
	}

	// Strict JSON decoder rejects duplicate keys and invalid UTF-8.
	var dummy map[string]any
	if err := DecodeStrictJSON([]byte(`{"a":1,"a":2}`), &dummy); !errors.Is(err, ErrDuplicateJSONKey) {
		t.Fatalf("expected ErrDuplicateJSONKey, got %v", err)
	}
	if err := DecodeStrictJSON([]byte{0xff, 0xfe}, &dummy); !errors.Is(err, ErrInvalidUTF8) {
		t.Fatalf("expected ErrInvalidUTF8, got %v", err)
	}

	// Verify HeadAnchorDigest & whole-tail rollback detection against external anchor.
	anchorSeq := l.CurrentSeq()
	anchorDigest := l.HeadAnchorDigest()
	if err := l.VerifyExternalAnchor(anchorSeq, anchorDigest); err != nil {
		t.Fatalf("VerifyExternalAnchor valid: %v", err)
	}
	if err := l.VerifyExternalAnchor(anchorSeq+1, anchorDigest); !errors.Is(err, ErrExternalAnchorMismatch) {
		t.Fatalf("expected ErrExternalAnchorMismatch on rolled-back seq, got %v", err)
	}

	// Enforce current ACL epoch and legal PurgeFact redaction even on historical KnownSeq=1 queries!
	if _, _, err := l.RotateScopeEpoch("prod", "rot-prod-1"); err != nil {
		t.Fatalf("RotateScopeEpoch: %v", err)
	}
	if _, err := l.AsOf(AsOfQuery{
		ValidAt:           50,
		KnownSeq:          1,
		Scopes:            []string{"prod"},
		CallerScopeEpochs: map[string]uint64{"prod": 1}, // stale revoked credential!
	}); !errors.Is(err, ErrPermissionEpochRevoked) {
		t.Fatalf("expected ErrPermissionEpochRevoked on historical query with stale caller epoch, got %v", err)
	}

	if _, err := l.PurgeFact("lat-p99", "prod", "gdpr-erasure", "purge-1"); err != nil {
		t.Fatalf("PurgeFact: %v", err)
	}
	histAfterPurge, err := l.AsOf(AsOfQuery{
		ValidAt:           50,
		KnownSeq:          1, // historical s=1 before purge!
		Scopes:            []string{"prod"},
		CallerScopeEpochs: map[string]uint64{"prod": 2},
	})
	if err != nil {
		t.Fatalf("historical AsOf after purge: %v", err)
	}
	purgedSlot, ok := histAfterPurge.Get("gateway", "p99_latency", "prod")
	if !ok || purgedSlot.Status != StatusRedacted || purgedSlot.Winner != nil {
		t.Fatalf("expected StatusRedacted with nil Winner on historical query after PurgeFact, got %+v", purgedSlot)
	}
}

func newWALTestFrame(t *testing.T, fType uint8, seq uint64, payload []byte) []byte {
	t.Helper()
	var dst bytes.Buffer
	if err := writeFrame(&dst, fType, seq, payload); err != nil {
		t.Fatal(err)
	}
	return dst.Bytes()
}

func TestCrossScopeMandatoryExceptionPolicies(t *testing.T) {
	// 1. Default policy: CrossScopeWithholdBase (zero-leak withholding for unprivileged public callers).
	dirWithhold := t.TempDir()
	lg, err := Open(dirWithhold)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	_, err = lg.Ingest(IngestRequest{
		Events: []FactEvent{
			{
				FactID: "rule-A", Op: OpAssert, Entity: "api", Attribute: "access_rule",
				Value: "all endpoints open", Scope: "public", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "exc-C", Op: OpAssert, Entity: "api", Attribute: "admin_override_exception",
				Value: "closed during lockdown", Scope: "restricted",
				MandatoryExceptionOfFact: "rule-A", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		t.Fatalf("ingest under CrossScopeWithholdBase: %v", err)
	}

	// Unprivileged caller ("public" only) must see NEITHER rule-A nor exc-C, and NO error hint!
	pubSnap, err := lg.AsOf(AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"public"}})
	if err != nil {
		t.Fatalf("public AsOf must not leak error: %v", err)
	}
	if len(pubSnap.Slots) != 0 {
		t.Fatalf("expected unprivileged public caller to see 0 facts (withheld incomplete base rule), got %+v", pubSnap.Slots)
	}

	// Privileged caller ("public" + "restricted") sees both rule-A and exc-C!
	privSnap, err := lg.AsOf(AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"public", "restricted"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(privSnap.ResolvedRevisions()) != 2 {
		t.Fatalf("expected privileged caller to see both facts, got %d", len(privSnap.ResolvedRevisions()))
	}

	// Explicit ScopedSummaryApproved=true revision allows safe self-contained public disclosure.
	_, err = lg.Ingest(IngestRequest{
		Events: []FactEvent{{
			FactID: "rule-A", Op: OpAssert, Entity: "api", Attribute: "access_rule",
			Value: "endpoints open subject to operational holds", Scope: "public",
			ScopedSummaryApproved: true, ValidFrom: 0, ValidTo: 100,
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	approvedSnap, err := lg.AsOf(AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"public"}})
	if err != nil || len(approvedSnap.ResolvedRevisions()) != 1 {
		t.Fatalf("expected approved public summary to be visible, got err=%v revs=%d", err, len(approvedSnap.ResolvedRevisions()))
	}

	// 2.Strict policy: CrossScopeRejectIngest rejects unapproved cross-scope mandatory exception at ingest.
	dirReject := t.TempDir()
	lgRej, err := Open(dirReject, Config{CrossScopePolicy: CrossScopeRejectIngest})
	if err != nil {
		t.Fatal(err)
	}
	defer lgRej.Close()

	_, err = lgRej.Ingest(IngestRequest{
		Events: []FactEvent{
			{
				FactID: "rule-A", Op: OpAssert, Entity: "api", Attribute: "access_rule",
				Value: "all endpoints open", Scope: "public", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "exc-C", Op: OpAssert, Entity: "api", Attribute: "admin_override_exception",
				Value: "closed during lockdown", Scope: "restricted",
				MandatoryExceptionOfFact: "rule-A", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if !errors.Is(err, ErrCrossScopeDependency) {
		t.Fatalf("expected ErrCrossScopeDependency under CrossScopeRejectIngest, got %v", err)
	}
}

func TestHardenedWALPurgeSlotIsolationAndScopedIntervals(t *testing.T) {
	// 1. Mid-log length corruption > fileSize must NEVER truncate committed transactions.
	dir := t.TempDir()
	lg, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		if _, err := lg.Ingest(IngestRequest{
			ClientEventID: "ev-" + string(rune('a'+i)),
			Events: []FactEvent{{
				FactID: "f1", Op: OpAssert, Entity: "svc", Attribute: "mode",
				Value: "active", Scope: "prod", ValidFrom: 0, ValidTo: 100,
			}},
		}); err != nil {
			t.Fatal(err)
		}
	}
	if err := lg.Close(); err != nil {
		t.Fatal(err)
	}

	rawWAL, err := os.ReadFile(filepath.Join(dir, "wal.log"))
	if err != nil {
		t.Fatal(err)
	}

	dirOverflowMid := t.TempDir()
	corruptMidLen := append([]byte(nil), rawWAL...)
	// Overwrite txn 1 BEGIN payloadLen to exceed fileSize while staying <= MaxFramePayloadBytes.
	binary.LittleEndian.PutUint32(corruptMidLen[len(walMagicHeader)+9:len(walMagicHeader)+13], uint32(len(rawWAL)+5000))
	if err := os.WriteFile(filepath.Join(dirOverflowMid, "wal.log"), corruptMidLen, 0o644); err != nil {
		t.Fatal(err)
	}
	if bad, err := Open(dirOverflowMid); !errors.Is(err, ErrCorruptWAL) {
		if bad != nil {
			_ = bad.Close()
		}
		t.Fatalf("expected ErrCorruptWAL on mid-log pLen > fileSize, got %v", err)
	}

	// Corrupt final byte inside committed END frame -> must fail closed with ErrCorruptWAL.
	dirCorruptEnd := t.TempDir()
	corruptEnd := append([]byte(nil), rawWAL...)
	corruptEnd[len(corruptEnd)-3] ^= 0xFF
	if err := os.WriteFile(filepath.Join(dirCorruptEnd, "wal.log"), corruptEnd, 0o644); err != nil {
		t.Fatal(err)
	}
	if bad, err := Open(dirCorruptEnd); !errors.Is(err, ErrCorruptWAL) {
		if bad != nil {
			_ = bad.Close()
		}
		t.Fatalf("expected ErrCorruptWAL on corrupted committed END frame, got %v", err)
	}

	// 2. Case-insensitive duplicate JSON keys and malformed byte_span array lengths rejected.
	var ev FactEvent
	if err := DecodeStrictJSON([]byte(`{"fact_id":"a","FACT_ID":"b","entity":"e","attribute":"k","value":"v","scope":"s","valid_from":0,"valid_to":10}`), &ev); !errors.Is(err, ErrDuplicateJSONKey) {
		t.Fatalf("expected case-insensitive ErrDuplicateJSONKey, got %v", err)
	}
	if err := DecodeStrictJSON([]byte(`{"fact_id":"a","entity":"e","attribute":"k","value":"v","scope":"s","byte_span":[1],"valid_from":0,"valid_to":10}`), &ev); !errors.Is(err, ErrInvalidJSON) {
		t.Fatalf("expected ErrInvalidJSON on 1-element byte_span, got %v", err)
	}
	if err := DecodeStrictJSON([]byte(`{"fact_id":"a","entity":"e","attribute":"k","value":"v","scope":"s","byte_span":[1,2,3],"valid_from":0,"valid_to":10}`), &ev); !errors.Is(err, ErrInvalidJSON) {
		t.Fatalf("expected ErrInvalidJSON on 3-element byte_span, got %v", err)
	}

	// 3. CanonicalFactDigest binds DependsOnRevs and MandatoryExceptionOfFact.
	baseEv := FactEvent{FactID: "f1", Op: OpAssert, Entity: "e", Attribute: "a", Value: "v", Polarity: PolarityAffirmative}
	withDep := baseEv
	withDep.DependsOnRevs = []string{"rev-dep-1"}
	withExc := baseEv
	withExc.MandatoryExceptionOfFact = "base-rule-1"
	d0 := ComputeCanonicalFactDigest(baseEv)
	d1 := ComputeCanonicalFactDigest(withDep)
	d2 := ComputeCanonicalFactDigest(withExc)
	if d0 == d1 || d0 == d2 || d1 == d2 {
		t.Fatalf("expected distinct CanonicalFactDigest across dependency/exception links: %s / %s / %s", d0, d1, d2)
	}

	// 4. PurgeFact redacts the purged fact_id without poisoning the slot for future distinct fact_id writes,
	// and TransitionFreeValidIntervalForScopes prevents cross-tenant valid-time boundary leakage.
	dirPurge := t.TempDir()
	lp, err := Open(dirPurge)
	if err != nil {
		t.Fatal(err)
	}
	defer lp.Close()

	if _, err := lp.Ingest(IngestRequest{Events: []FactEvent{{
		FactID: "bad-claim-1", Op: OpAssert, Entity: "policy", Attribute: "sla",
		Value: "old-redacted", Scope: "public", ValidFrom: 0, ValidTo: 100,
	}}}); err != nil {
		t.Fatal(err)
	}
	if _, err := lp.PurgeFact("bad-claim-1", "public", "legal-redaction", ""); err != nil {
		t.Fatal(err)
	}
	if !lp.IsFactPurged("public", "bad-claim-1") || lp.IsFactPurged("public", "fresh-claim-2") {
		t.Fatalf("unexpected IsFactPurged state")
	}
	if _, err := lp.Ingest(IngestRequest{Events: []FactEvent{{
		FactID: "fresh-claim-2", Op: OpAssert, Entity: "policy", Attribute: "sla",
		Value: "new-valid", Scope: "public", ValidFrom: 0, ValidTo: 100,
	}}}); err != nil {
		t.Fatal(err)
	}

	curSnap, err := lp.AsOf(AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"public"}})
	if err != nil {
		t.Fatal(err)
	}
	if sl, ok := curSnap.Get("policy", "sla", "public"); !ok || sl.Status != StatusResolved || sl.Winner == nil || sl.Winner.FactID != "fresh-claim-2" {
		t.Fatalf("expected fresh-claim-2 to resolve cleanly on slot after purging bad-claim-1, got %+v", sl)
	}
	histSnap, err := lp.AsOf(AsOfQuery{ValidAt: 50, KnownSeq: 1, Scopes: []string{"public"}})
	if err != nil {
		t.Fatal(err)
	}
	if sl, ok := histSnap.Get("policy", "sla", "public"); !ok || sl.Status != StatusRedacted || sl.Winner != nil {
		t.Fatalf("expected historical s=1 query for bad-claim-1 to remain StatusRedacted, got %+v", sl)
	}

	loBefore, hiBefore := lp.TransitionFreeValidIntervalForScopes(50, lp.CurrentSeq(), []string{"public"})
	if _, err := lp.Ingest(IngestRequest{Events: []FactEvent{{
		FactID: "secret-1", Op: OpAssert, Entity: "vault", Attribute: "window",
		Value: "classified", Scope: "tenant:secret", ValidFrom: 42, ValidTo: 57,
	}}}); err != nil {
		t.Fatal(err)
	}
	loAfter, hiAfter := lp.TransitionFreeValidIntervalForScopes(50, lp.CurrentSeq(), []string{"public"})
	if loBefore != loAfter || hiBefore != hiAfter || loAfter != 0 || hiAfter != 100 {
		t.Fatalf("foreign tenant valid-time boundaries leaked into public interval: before=[%d,%d) after=[%d,%d)", loBefore, hiBefore, loAfter, hiAfter)
	}
}
