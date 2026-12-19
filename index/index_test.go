package index

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/RNA4219/uketori/factlog"
)

func TestTokenizerFeatures(t *testing.T) {
	tok := NewLexicalTokenizer()
	if tok.Version() != CurrentTokenizerVersion {
		t.Fatalf("unexpected version %s", tok.Version())
	}

	tokens := tok.Tokenize("getUserID_v2 c++!=0 東京都渋谷区 11.0ms")
	wantSub := []string{
		"getuserid_v2", "get", "user", "id", "v", "2",
		"c++!=0", "c", "0",
		"東", "京", "都", "渋", "谷", "区",
		"東京", "京都", "都渋", "渋谷", "谷区",
		"11.0ms", "11", "ms",
	}
	for _, w := range wantSub {
		if !slices.Contains(tokens, w) {
			t.Fatalf("missing expected token %q in %v", w, tokens)
		}
	}
}

func TestEliasFanoSetOracle(t *testing.T) {
	// 1. Empty sequence
	efEmpty, err := EncodeEliasFano(nil, 100)
	if err != nil || efEmpty.Len() != 0 || len(efEmpty.Decode()) != 0 {
		t.Fatalf("empty EF failed: err=%v len=%d", err, efEmpty.Len())
	}
	if _, _, ok := efEmpty.NextGEQ(0); ok {
		t.Fatalf("expected NextGEQ=false on empty EF")
	}

	// 2. Singleton and MaxUint64 universe
	maxSet := []uint64{0, 42, 1 << 40, math.MaxUint64 - 1}
	efMax, err := EncodeEliasFano(maxSet, math.MaxUint64)
	if err != nil {
		t.Fatalf("max-universe EF encode: %v", err)
	}
	if got := efMax.Decode(); !slices.Equal(got, maxSet) {
		t.Fatalf("max-universe decode mismatch: got %v want %v", got, maxSet)
	}
	for idx, want := range maxSet {
		if got := efMax.Get(idx); got != want {
			t.Fatalf("Get(%d)=%d, want %d", idx, got, want)
		}
	}
	if v, idx, ok := efMax.NextGEQ((1 << 40) + 1); !ok || v != math.MaxUint64-1 || idx != 3 {
		t.Fatalf("max-universe NextGEQ mismatch: v=%d idx=%d ok=%v", v, idx, ok)
	}

	// 3. Exhaustive 1,022 non-empty/all subsets across U=1..9 against brute-force oracle
	roundtrips := 0
	for u := uint64(1); u <= 9; u++ {
		limit := 1 << u
		for mask := 0; mask < limit; mask++ {
			var xs []uint64
			for x := uint64(0); x < u; x++ {
				if (mask>>x)&1 == 1 {
					xs = append(xs, x)
				}
			}
			ef, err := EncodeEliasFano(xs, u)
			if err != nil {
				t.Fatalf("EncodeEliasFano(U=%d, xs=%v): %v", u, xs, err)
			}
			if got := ef.Decode(); !slices.Equal(got, xs) {
				t.Fatalf("Decode(U=%d): got %v want %v", u, got, xs)
			}
			for i, want := range xs {
				if got := ef.Get(i); got != want {
					t.Fatalf("Get(%d) on U=%d: got %d want %d", i, u, got, want)
				}
			}
			// Verify NextGEQ for every probe 0..u+1 against brute-force oracle.
			for probe := uint64(0); probe <= u+1; probe++ {
				gotV, gotIdx, gotOK := ef.NextGEQ(probe)
				wantV, wantIdx, wantOK := bruteNextGEQ(xs, probe)
				if gotOK != wantOK || (gotOK && (gotV != wantV || gotIdx != wantIdx)) {
					t.Fatalf("NextGEQ(probe=%d, xs=%v): got (%d,%d,%v), want (%d,%d,%v)",
						probe, xs, gotV, gotIdx, gotOK, wantV, wantIdx, wantOK)
				}
			}
			roundtrips++
		}
	}
	if roundtrips != 1022 {
		t.Fatalf("expected 1022 exhaustive subset checks, got %d", roundtrips)
	}

	// 4. Larger multi-quantum sequence (> 1,000 elements) to exercise select1/select0 sample jumps.
	large := make([]uint64, 1200)
	var cur uint64 = 7
	for i := range large {
		large[i] = cur
		cur += uint64((i%11)+1)
	}
	efLarge, err := EncodeEliasFano(large, cur+100)
	if err != nil {
		t.Fatalf("large EF encode: %v", err)
	}
	if !slices.Equal(efLarge.Decode(), large) {
		t.Fatalf("large EF decode mismatch")
	}
	for probe := uint64(0); probe <= cur+10; probe += 13 {
		gotV, gotIdx, gotOK := efLarge.NextGEQ(probe)
		wantV, wantIdx, wantOK := bruteNextGEQ(large, probe)
		if gotOK != wantOK || (gotOK && (gotV != wantV || gotIdx != wantIdx)) {
			t.Fatalf("large NextGEQ(%d): got (%d,%d,%v) want (%d,%d,%v)",
				probe, gotV, gotIdx, gotOK, wantV, wantIdx, wantOK)
		}
	}
}

func bruteNextGEQ(xs []uint64, target uint64) (uint64, int, bool) {
	for i, x := range xs {
		if x >= target {
			return x, i, true
		}
	}
	return 0, len(xs), false
}

func TestBinaryFuse8FPRAndFallbacks(t *testing.T) {
	const n = 20000
	keys := make([]string, n)
	for i := 0; i < n; i++ {
		keys[i] = fmt.Sprintf("term_key_%06d", i)
	}
	bf, err := BuildBinaryFuse8(keys)
	if err != nil {
		t.Fatalf("BuildBinaryFuse8(%d): %v", n, err)
	}
	if err := bf.Verify(); err != nil {
		t.Fatalf("Verify: %v", err)
	}

	// 100% true positive check
	for _, k := range keys {
		if !bf.MayContain(k) {
			t.Fatalf("false negative on member key %q", k)
		}
	}

	// Measure false positive rate across 50,000 disjoint non-member keys: must be < 1%.
	const probes = 50000
	fpCount := 0
	for i := 0; i < probes; i++ {
		q := fmt.Sprintf("absent_probe_%06d", i)
		if bf.MayContain(q) {
			fpCount++
		}
	}
	fpr := float64(fpCount) / float64(probes)
	if fpr >= 0.01 {
		t.Fatalf("expected FPR < 1%%, got %.4f%% (%d/%d)", fpr*100, fpCount, probes)
	}

	// Forced build failure (maxRetries=0) -> safe fallback filter returning true.
	fallbackBF, err := BuildBinaryFuse8WithOpts(keys[:10], 1, 0)
	if err == nil || !fallbackBF.FallbackAllTrue || !fallbackBF.MayContain("anything") {
		t.Fatalf("expected safe fallback filter on retry exhaustion")
	}

	// Corrupted CRC detection.
	bf.Fingerprints[0] ^= 0xFF
	if err := bf.Verify(); err == nil {
		t.Fatalf("expected ErrFilterCorrupt on mutated fingerprint")
	}
}

func TestAcceleratedIndexMatchesBruteForceAndZeroScopeLeakage(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	eng := NewEngine(lg)
	smallSegPolicy := DefaultFilterBreakEvenPolicy()
	smallSegPolicy.MinFilterVocab = 1
	eng.SetFilterBreakEvenPolicy(smallSegPolicy)

	// Segment 0: public facts + secret-tenant facts sharing vocabulary "quantum_kernel"
	_, err = lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "pub-1", Op: factlog.OpAssert, Entity: "router_core", Attribute: "latency_budget",
				Value: "11.0", Unit: "ms", Exception: "excludes warmup", Source: "slo_spec",
				Scope: "tenant:public", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "pub-2", Op: factlog.OpAssert, Entity: "東京ノード", Attribute: "quantum_kernel",
				Value: "enabled camelCaseMode", Source: "ops_jp",
				Scope: "tenant:public", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "sec-1", Op: factlog.OpAssert, Entity: "classified_cluster", Attribute: "quantum_kernel",
				Value: "quantum_kernel ultra_secret", Source: "vault",
				Scope: "tenant:secret", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "sec-2", Op: factlog.OpAssert, Entity: "classified_cluster_2", Attribute: "quantum_kernel",
				Value: "quantum_kernel ultra_secret_2", Source: "vault",
				Scope: "tenant:secret", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := eng.FreezeSegment(); err != nil {
		t.Fatalf("FreezeSegment 0: %v", err)
	}

	// Segment 1: backdated correction on pub-1 [30, 70) + another CJK fact
	_, err = lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "pub-1", Op: factlog.OpAssert, Entity: "router_core", Attribute: "latency_budget",
				Value: "8.5", Unit: "ms", Source: "slo_spec",
				Scope: "tenant:public", ValidFrom: 30, ValidTo: 70,
			},
			{
				FactID: "pub-3", Op: factlog.OpAssert, Entity: "渋谷ゲートウェイ", Attribute: "maxThroughput_v2",
				Value: "c++20 fast_path", Source: "ops_jp",
				Scope: "tenant:public", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := eng.FreezeSegment(); err != nil {
		t.Fatalf("FreezeSegment 1: %v", err)
	}

	// Mutable Delta (unfrozen!): tie-breaking equal-text facts + delta update
	_, err = lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "tie-b", Op: factlog.OpAssert, Entity: "cache_tier", Attribute: "eviction_policy",
				Value: "lru_segmented", Source: "arch",
				Scope: "tenant:public", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "tie-a", Op: factlog.OpAssert, Entity: "cache_tier_2", Attribute: "eviction_policy",
				Value: "lru_segmented", Source: "arch",
				Scope: "tenant:public", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Verify ZERO out-of-scope df leakage: compare tenant:public score with vs without a clean single-tenant log!
	dirClean := t.TempDir()
	lgClean, err := factlog.Open(dirClean)
	if err != nil {
		t.Fatal(err)
	}
	defer lgClean.Close()
	for _, rev := range lg.AllCommittedRevisions() {
		if rev.Scope != "tenant:public" {
			continue
		}
		_, err := lgClean.Ingest(factlog.IngestRequest{
			Events: []factlog.FactEvent{{
				FactID: rev.FactID, Op: rev.Op, Entity: rev.Entity, Attribute: rev.Attribute,
				Value: rev.Value, Unit: rev.Unit, Exception: rev.Exception, Source: rev.Source,
				Scope: rev.Scope, ValidFrom: rev.ValidFrom, ValidTo: rev.ValidTo,
			}},
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	engClean := NewEngine(lgClean)

	leakReq := SearchRequest{
		Query: "quantum_kernel ultra_secret router_core",
		AsOf:  factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:public"}},
		TopK:  10,
	}
	resMultiTenant, err := eng.Search(leakReq)
	if err != nil {
		t.Fatal(err)
	}
	resSingleTenant, err := engClean.BruteForceSearch(leakReq)
	if err != nil {
		t.Fatal(err)
	}
	if len(resMultiTenant.Hits) != len(resSingleTenant.Hits) {
		t.Fatalf("scope leak in hit count: %d vs %d", len(resMultiTenant.Hits), len(resSingleTenant.Hits))
	}
	for i := range resMultiTenant.Hits {
		if resMultiTenant.Hits[i].FactID != resSingleTenant.Hits[i].FactID ||
			resMultiTenant.Hits[i].ScoreFixed != resSingleTenant.Hits[i].ScoreFixed {
			t.Fatalf("scope df/avglen leakage detected at rank %d: got (%s,%d) vs clean (%s,%d)",
				i, resMultiTenant.Hits[i].FactID, resMultiTenant.Hits[i].ScoreFixed,
				resSingleTenant.Hits[i].FactID, resSingleTenant.Hits[i].ScoreFixed)
		}
	}

	// Verify 100% match between accelerated Segment+Delta Search and BruteForceSearch across queries & timestamps.
	queries := []string{
		"latency_budget ms",
		"東京 camelCase",
		"渋谷 c++20 throughput",
		"lru_segmented eviction",
		"quantum_kernel",
		"nonexistent_symbol_xyz",
	}
	for _, validAt := range []int64{10, 50, 85} {
		for _, q := range queries {
			sReq := SearchRequest{
				Query: q,
				AsOf:  factlog.AsOfQuery{ValidAt: validAt, LatestKnown: true, Scopes: []string{"tenant:public"}},
				TopK:  10,
			}
			accel, err := eng.Search(sReq)
			if err != nil {
				t.Fatal(err)
			}
			brute, err := eng.BruteForceSearch(sReq)
			if err != nil {
				t.Fatal(err)
			}
			assertSameHits(t, q, accel.Hits, brute.Hits)
		}
	}

	// Fault injection: corrupt BinaryFuse8 CRC in segment 0 and segment CRC in segment 1 -> must fall back safely & still match 100%!
	segs := eng.Segments()
	segs[0].Filter.Fingerprints[0] ^= 0xAA
	segs[1].Checksum ^= 0xDEADBEEF
	for _, q := range queries {
		sReq := SearchRequest{
			Query: q,
			AsOf:  factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:public"}},
			TopK:  10,
		}
		accel, err := eng.Search(sReq)
		if err != nil {
			t.Fatal(err)
		}
		brute, err := eng.BruteForceSearch(sReq)
		if err != nil {
			t.Fatal(err)
		}
		assertSameHits(t, "corrupt-fallback:"+q, accel.Hits, brute.Hits)
	}
}

func assertSameHits(t *testing.T, label string, a, b []SearchHit) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("[%s] hit length mismatch: accel=%d brute=%d", label, len(a), len(b))
	}
	for i := range a {
		if a[i].FactID != b[i].FactID || a[i].RevDigest != b[i].RevDigest || a[i].ScoreFixed != b[i].ScoreFixed {
			t.Fatalf("[%s] rank %d mismatch: accel=(%s,%s,%d) brute=(%s,%s,%d)",
				label, i+1,
				a[i].FactID, a[i].RevDigest, a[i].ScoreFixed,
				b[i].FactID, b[i].RevDigest, b[i].ScoreFixed)
		}
	}
}

func TestHybridPostingsAndBlockMaxWANDPruningParity(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	// Build a 640-document corpus (5 x 128-doc blocks) exercising all 3 hybrid codecs:
	// - DenseBitset (n >= U/8 = 80): "common_cluster" appears in 520 docs
	// - EliasFano (16 < n < 80): "regional_mesh" appears in 40 docs
	// - InlineSlice (n <= 16): "needle_identifier_v9" appears in 5 docs (including very short high-density fields!)
	events := make([]factlog.FactEvent, 0, 640)
	for i := 0; i < 640; i++ {
		val := fmt.Sprintf("baselinefiller_%d", i%37)
		// Vary field lengths wildly (1 token to 25 tokens) to stress-test exact MinFieldLen block bounds!
		if i%3 == 0 {
			val += " padding_alpha padding_beta padding_gamma padding_delta padding_epsilon padding_zeta"
		}
		if i < 520 {
			val += " common_cluster"
		}
		if i%16 == 0 {
			val += " regional_mesh"
		}
		if i == 7 || i == 199 || i == 333 || i == 511 || i == 638 {
			val = "needle_identifier_v9 common_cluster" // ultra-short high-BM25F impact doc!
		}
		events = append(events, factlog.FactEvent{
			FactID:    fmt.Sprintf("doc-%04d", i),
			Op:        factlog.OpAssert,
			Entity:    fmt.Sprintf("host-%04d", i),
			Attribute: "runtime_profile",
			Value:     val,
			Source:    "fleet",
			Scope:     "prod",
			ValidFrom: 0,
			ValidTo:   100,
		})
	}
	if _, err := lg.Ingest(factlog.IngestRequest{Events: events}); err != nil {
		t.Fatal(err)
	}

	eng := NewEngine(lg)
	smallSegPolicy := DefaultFilterBreakEvenPolicy()
	smallSegPolicy.MinFilterVocab = 1
	eng.SetFilterBreakEvenPolicy(smallSegPolicy)
	st, err := eng.FreezeSegment()
	if err != nil {
		t.Fatalf("FreezeSegment: %v", err)
	}
	if st.InlineTerms == 0 || st.EliasFanoTerms == 0 || st.DenseBitsetTerms == 0 {
		t.Fatalf("expected all 3 hybrid posting codecs to be exercised, got inline=%d ef=%d bitset=%d",
			st.InlineTerms, st.EliasFanoTerms, st.DenseBitsetTerms)
	}

	queries := []string{
		"needle_identifier_v9 common_cluster",
		"regional_mesh common_cluster",
		"common_cluster padding_alpha",
		"needle_identifier_v9 regional_mesh common_cluster baselinefiller_3",
	}
	totalSkippedDocs := 0
	totalSkippedPostings := 0
	for _, topK := range []int{1, 3, 5, 10, 25} {
		for _, q := range queries {
			req := SearchRequest{
				Query: q,
				AsOf:  factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"prod"}},
				TopK:  topK,
			}
			prunedResp, err := eng.Search(req)
			if err != nil {
				t.Fatal(err)
			}
			bruteResp, err := eng.BruteForceSearch(req)
			if err != nil {
				t.Fatal(err)
			}
			assertSameHits(t, fmt.Sprintf("BMW(k=%d,q=%s)", topK, q), prunedResp.Hits, bruteResp.Hits)
			totalSkippedDocs += prunedResp.Diagnostics.SkippedDocs
			totalSkippedPostings += prunedResp.Diagnostics.SkippedPostings
		}
	}
	if totalSkippedDocs == 0 || totalSkippedPostings == 0 {
		t.Fatalf("expected Block-Max WAND / MaxScore to skip non-competitive docs/postings, got skippedDocs=%d skippedPostings=%d",
			totalSkippedDocs, totalSkippedPostings)
	}
}

func TestConfidenceGatedRaBitQRescorerAvoidsFusionTax(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	_, err = lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "exact-id", Op: factlog.OpAssert, Entity: "auth_service", Attribute: "error_code",
				Value: "ERR_TOKEN_EXPIRED_498 strict_revocation", Source: "spec", Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "sem-target", Op: factlog.OpAssert, Entity: "billing_worker", Attribute: "retry_policy",
				Value: "exponential backoff jitter ceiling", Source: "spec", Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "sem-distractor", Op: factlog.OpAssert, Entity: "mail_worker", Attribute: "retry_policy",
				Value: "fixed interval queue", Source: "spec", Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	eng := NewEngine(lg)
	smallSegPolicy := DefaultFilterBreakEvenPolicy()
	smallSegPolicy.MinFilterVocab = 1
	eng.SetFilterBreakEvenPolicy(smallSegPolicy)
	revs := lg.AllCommittedRevisions()
	// Register synthetic semantic vectors where sem-target aligns strongly with queryVec,
	// while also trying to pull exact-id query toward sem-target if fusion were ungated!
	semVec := make([]float64, DefaultRaBitQDim)
	otherVec := make([]float64, DefaultRaBitQDim)
	for i := 0; i < DefaultRaBitQDim; i++ {
		if i%2 == 0 {
			semVec[i] = 1.0
			otherVec[i] = -0.8
		} else {
			semVec[i] = 0.5
			otherVec[i] = 0.6
		}
	}
	eng.RegisterVector(revs[0].ScopedBundleDigest, otherVec) // exact-id
	eng.RegisterVector(revs[1].ScopedBundleDigest, semVec)   // sem-target
	eng.RegisterVector(revs[2].ScopedBundleDigest, otherVec) // sem-distractor
	if _, err := eng.FreezeSegment(); err != nil {
		t.Fatal(err)
	}

	// 1. High-confidence exact identifier query ("ERR_TOKEN_EXPIRED_498"):
	// Even when QueryVector points straight at semVec, confidence gate MUST bypass fusion (zero Fusion Tax)!
	highConfResp, err := eng.Search(SearchRequest{
		Query: "ERR_TOKEN_EXPIRED_498",
		AsOf:  factlog.AsOfQuery{ValidAt: 10, LatestKnown: true, Scopes: []string{"prod"}},
		TopK:  3,
		Rescore: &RescoreConfig{
			Enabled:             true,
			ConfidenceThreshold: 0.60,
			BlendWeight:         0.50,
			QueryVector:         semVec,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !highConfResp.Confidence.HighConfidence || highConfResp.Confidence.RescorerTriggered {
		t.Fatalf("expected high lexical confidence to bypass rescorer, got %+v", highConfResp.Confidence)
	}
	if len(highConfResp.Hits) == 0 || highConfResp.Hits[0].FactID != "exact-id" {
		t.Fatalf("exact identifier rank corrupted: %+v", highConfResp.Hits)
	}

	// 2. Low-confidence tied/ambiguous query ("retry_policy unseen_paraphrase_term"):
	// Top-1 and Top-2 lexical scores on retry_policy are nearly tied and term coverage is 1/2 (50%),
	// so confidence < 0.60 -> gated 1-bit RaBitQ rescorer activates and promotes sem-target to Rank 1!
	lowConfResp, err := eng.Search(SearchRequest{
		Query: "retry_policy unseen_paraphrase_term",
		AsOf:  factlog.AsOfQuery{ValidAt: 10, LatestKnown: true, Scopes: []string{"prod"}},
		TopK:  3,
		Rescore: &RescoreConfig{
			Enabled:             true,
			ConfidenceThreshold: 0.60,
			BlendWeight:         0.45,
			QueryVector:         semVec,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if lowConfResp.Confidence.HighConfidence || !lowConfResp.Confidence.RescorerTriggered {
		t.Fatalf("expected low lexical confidence to trigger 1-bit RaBitQ rescorer, got %+v", lowConfResp.Confidence)
	}
	if len(lowConfResp.Hits) == 0 || lowConfResp.Hits[0].FactID != "sem-target" || !lowConfResp.Hits[0].Rescored {
		t.Fatalf("expected RaBitQ rescorer to promote sem-target to rank 1, got %+v", lowConfResp.Hits)
	}
}

func TestSnapshotStatsCacheFilterBreakEvenAndZeroLexicalSemanticRecall(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	// Zero-lexical-overlap Japanese pair:
	// Document: "運送遅延に伴う損害賠償規定" vs Query: "配送が遅れた場合の補償"
	_, err = lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "legal-comp", Op: factlog.OpAssert, Entity: "約款第12条", Attribute: "運送規定",
				Value: "運送遅延に伴う損害賠償規定 上限額算定基準", Source: "legal", Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
			{
				FactID: "stale-vec-doc", Op: factlog.OpAssert, Entity: "約款第99条", Attribute: "旧規定",
				Value: "倉庫保管温度基準", Source: "legal", Scope: "prod", ValidFrom: 0, ValidTo: 100,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Default engine has MinFilterVocab = 4096 -> small segment must bypass BinaryFuse8 automatically!
	eng := NewEngine(lg)
	revs := lg.AllCommittedRevisions()
	targetVec := make([]float64, DefaultRaBitQDim)
	for i := range targetVec {
		targetVec[i] = float64((i%7)-3) + 0.5
	}
	eng.RegisterVersionedVector(revs[0].ScopedBundleDigest, "embed-v2", targetVec)
	// Register a STALE model-version vector ("embed-v1" != "embed-v2") on revs[1] pointing identically at targetVec!
	eng.RegisterVersionedVector(revs[1].ScopedBundleDigest, "embed-v1-stale", targetVec)

	st, err := eng.FreezeSegment()
	if err != nil {
		t.Fatal(err)
	}
	if st.FilterBuilt || st.FilterBytes != 0 {
		t.Fatalf("expected small segment (terms=%d < 4096) to bypass BinaryFuse8 build, got %+v", st.TermCount, st)
	}

	// 1. Pure lexical search on "配送が遅れた場合の補償" has 0 shared CJK bigrams/unigrams except none -> low confidence;
	// With SemanticCandidateProvider + LateRescorer(ExpectedModelVersion: "embed-v2"), legal-comp is recalled & ranked #1,
	// while stale-vec-doc (with stale model version "embed-v1-stale") is rejected!
	semResp, err := eng.Search(SearchRequest{
		Query: "配送が遅れた場合の補償",
		AsOf:  factlog.AsOfQuery{ValidAt: 10, LatestKnown: true, Scopes: []string{"prod"}},
		TopK:  5,
		Rescore: &RescoreConfig{
			Enabled:              true,
			EnableSemanticRecall: true,
			ExpectedModelVersion: "embed-v2",
			ConfidenceThreshold:  0.60,
			BlendWeight:          0.50,
			QueryVector:          targetVec,
		},
	})
	if err != nil {
		t.Fatalf("semantic recall search: %v", err)
	}
	if !semResp.Confidence.RecallTriggered || !semResp.Confidence.RescorerTriggered {
		t.Fatalf("expected both semantic recall and late rescorer to trigger, got %+v", semResp.Confidence)
	}
	if len(semResp.Hits) != 1 || semResp.Hits[0].FactID != "legal-comp" {
		t.Fatalf("expected legal-comp recalled at rank 1 and stale model rejected, got hits=%+v", semResp.Hits)
	}
	if semResp.Diagnostics.ScopedStatsCacheHit {
		t.Fatalf("expected first query on snapshot to be cache miss")
	}

	// 2. Second query on identical (validAt, knownSeq, scope, epoch) hits SnapshotStatsCache!
	secondResp, err := eng.Search(SearchRequest{
		Query: "運送遅延",
		AsOf:  factlog.AsOfQuery{ValidAt: 10, LatestKnown: true, Scopes: []string{"prod"}},
		TopK:  5,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !secondResp.Diagnostics.ScopedStatsCacheHit || secondResp.Diagnostics.FilterBypassedBreakEven == 0 {
		t.Fatalf("expected ScopedStatsCacheHit=true and FilterBypassedBreakEven>0, got %+v", secondResp.Diagnostics)
	}

	// 3. When ScopedStatsUnavailable=true, dynamic pruning automatically disables itself safely.
	noStatsResp, err := eng.Search(SearchRequest{
		Query:                  "運送遅延",
		AsOf:                   factlog.AsOfQuery{ValidAt: 10, LatestKnown: true, Scopes: []string{"prod"}},
		TopK:                   5,
		ScopedStatsUnavailable: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if noStatsResp.Diagnostics.PruningEnabled {
		t.Fatalf("expected dynamic pruning to disable automatically when ScopedStatsUnavailable=true")
	}
}

func TestTransitionFreeIntervalStatsCacheNoBucketCollision(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	// Fact A valid [10:00, 10:30) -> [600, 630), Fact B valid [10:30, 11:00) -> [630, 660).
	_, err = lg.Ingest(factlog.IngestRequest{
		Events: []factlog.FactEvent{
			{
				FactID: "slot-A", Op: factlog.OpAssert, Entity: "schedule", Attribute: "active_tariff",
				Value: "morning_tariff_window", Scope: "prod", ValidFrom: 600, ValidTo: 630,
			},
			{
				FactID: "slot-B", Op: factlog.OpAssert, Entity: "schedule", Attribute: "active_tariff",
				Value: "midday_tariff_window", Scope: "prod", ValidFrom: 630, ValidTo: 660,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	eng := NewEngine(lg)
	if _, err := eng.FreezeSegment(); err != nil {
		t.Fatal(err)
	}

	// 10:10 (610) -> populates exact transition-free interval [600, 630).
	r1010, err := eng.Search(SearchRequest{
		Query: "tariff_window",
		AsOf:  factlog.AsOfQuery{ValidAt: 610, LatestKnown: true, Scopes: []string{"prod"}},
		TopK:  5,
	})
	if err != nil || len(r1010.Hits) != 1 || r1010.Hits[0].FactID != "slot-A" || r1010.Diagnostics.ScopedStatsCacheHit {
		t.Fatalf("unexpected 10:10 result: hits=%+v diag=%+v err=%v", r1010.Hits, r1010.Diagnostics, err)
	}

	// 10:20 (620) -> MUST safely hit the [600, 630) transition-free cache entry!
	r1020, err := eng.Search(SearchRequest{
		Query: "tariff_window",
		AsOf:  factlog.AsOfQuery{ValidAt: 620, LatestKnown: true, Scopes: []string{"prod"}},
		TopK:  5,
	})
	if err != nil || len(r1020.Hits) != 1 || r1020.Hits[0].FactID != "slot-A" || !r1020.Diagnostics.ScopedStatsCacheHit {
		t.Fatalf("expected 10:20 to hit [600,630) cache entry for slot-A, got hits=%+v diag=%+v", r1020.Hits, r1020.Diagnostics)
	}

	// 10:15 (615) vs 10:45 (645) -> MUST NOT collide (unlike an arbitrary 1-hour 10:00..11:00 clock bucket)!
	r1015, _ := eng.Search(SearchRequest{
		Query: "tariff_window",
		AsOf:  factlog.AsOfQuery{ValidAt: 615, LatestKnown: true, Scopes: []string{"prod"}},
		TopK:  5,
	})
	r1045, err := eng.Search(SearchRequest{
		Query: "tariff_window",
		AsOf:  factlog.AsOfQuery{ValidAt: 645, LatestKnown: true, Scopes: []string{"prod"}},
		TopK:  5,
	})
	if err != nil {
		t.Fatal(err)
	}
	if r1045.Diagnostics.ScopedStatsCacheHit {
		t.Fatalf("10:45 [630,660) must NOT collide with cached [600,630) entry!")
	}
	if r1015.Diagnostics.ScopedStatsDigest == r1045.Diagnostics.ScopedStatsDigest {
		t.Fatalf("expected distinct ScopedStatsDigest across 10:30 transition boundary")
	}
	if len(r1045.Hits) != 1 || r1045.Hits[0].FactID != "slot-B" {
		t.Fatalf("expected slot-B at 10:45, got %+v", r1045.Hits)
	}
}

func TestHardenedIndexScopeFilterIsolationTopKAndCodecs(t *testing.T) {
	dir := t.TempDir()
	lg, err := factlog.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lg.Close()

	// Populate > 4100 terms in tenant:secret and 1 fact in tenant:public, plus [42, 57) secret valid window.
	events := make([]factlog.FactEvent, 0, 825)
	for i := 0; i < 822; i++ {
		events = append(events, factlog.FactEvent{
			FactID:    fmt.Sprintf("sec-%d", i),
			Op:        factlog.OpAssert,
			Entity:    "vault",
			Attribute: fmt.Sprintf("sec_attr_%d", i),
			Value:     fmt.Sprintf("secw_%d_0 secw_%d_1 secw_%d_2 secw_%d_3 secw_%d_4", i, i, i, i, i),
			Scope:     "tenant:secret",
			ValidFrom: 42,
			ValidTo:   57,
		})
	}
	events = append(events,
		factlog.FactEvent{
			FactID: "sec-codeword", Op: factlog.OpAssert, Entity: "vault", Attribute: "codeword",
			Value: "nightfall_secret_omega", Scope: "tenant:secret", ValidFrom: 42, ValidTo: 57,
		},
		factlog.FactEvent{
			FactID: "pub-1", Op: factlog.OpAssert, Entity: "portal", Attribute: "welcome",
			Value: "public_hello_banner", Scope: "tenant:public", ValidFrom: 0, ValidTo: 1000,
		},
	)
	if _, err := lg.Ingest(factlog.IngestRequest{Events: events}); err != nil {
		t.Fatal(err)
	}

	eng := NewEngine(lg)
	if _, err := eng.FreezeSegment(); err != nil {
		t.Fatalf("FreezeSegment: %v", err)
	}

	// 1. TopK <= 0 rejected; TopK = math.MaxInt32 succeeds cleanly without panicking or over-allocating.
	for _, badK := range []int{0, -1, -100} {
		if _, err := eng.Search(SearchRequest{
			Query: "public_hello_banner",
			AsOf:  factlog.AsOfQuery{ValidAt: 10, LatestKnown: true, Scopes: []string{"tenant:public"}},
			TopK:  badK,
		}); !errors.Is(err, ErrInvalidTopK) {
			t.Fatalf("expected ErrInvalidTopK for topK=%d, got %v", badK, err)
		}
	}
	hugeResp, err := eng.Search(SearchRequest{
		Query: "public_hello_banner",
		AsOf:  factlog.AsOfQuery{ValidAt: 10, LatestKnown: true, Scopes: []string{"tenant:public"}},
		TopK:  math.MaxInt32,
	})
	if err != nil || len(hugeResp.Hits) != 1 {
		t.Fatalf("huge TopK failed: err=%v hits=%d", err, len(hugeResp.Hits))
	}

	// 2. Zero cross-scope BinaryFuse8 vocabulary oracle leakage and zero timestamp digest leakage.
	rSecretProbe, err := eng.Search(SearchRequest{
		Query: "nightfall_secret_omega",
		AsOf:  factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:public"}},
		TopK:  5,
	})
	if err != nil {
		t.Fatal(err)
	}
	rAbsentProbe, err := eng.Search(SearchRequest{
		Query: "totally_nonexistent_token_999",
		AsOf:  factlog.AsOfQuery{ValidAt: 50, LatestKnown: true, Scopes: []string{"tenant:public"}},
		TopK:  5,
	})
	if err != nil {
		t.Fatal(err)
	}
	if rSecretProbe.Diagnostics.FilterPositives != rAbsentProbe.Diagnostics.FilterPositives ||
		rSecretProbe.Diagnostics.FilterNegatives != rAbsentProbe.Diagnostics.FilterNegatives {
		t.Fatalf("cross-scope filter oracle leak: secret=%+v vs absent=%+v", rSecretProbe.Diagnostics, rAbsentProbe.Diagnostics)
	}

	d10, _ := eng.Search(SearchRequest{
		Query: "public_hello_banner",
		AsOf:  factlog.AsOfQuery{ValidAt: 10, LatestKnown: true, Scopes: []string{"tenant:public"}},
		TopK:  5,
	})
	d42, _ := eng.Search(SearchRequest{
		Query: "public_hello_banner",
		AsOf:  factlog.AsOfQuery{ValidAt: 42, LatestKnown: true, Scopes: []string{"tenant:public"}},
		TopK:  5,
	})
	d57, _ := eng.Search(SearchRequest{
		Query: "public_hello_banner",
		AsOf:  factlog.AsOfQuery{ValidAt: 57, LatestKnown: true, Scopes: []string{"tenant:public"}},
		TopK:  5,
	})
	if d10.Diagnostics.ScopedStatsDigest != d42.Diagnostics.ScopedStatsDigest ||
		d42.Diagnostics.ScopedStatsDigest != d57.Diagnostics.ScopedStatsDigest {
		t.Fatalf("cross-scope valid-time boundary leaked into scoped_stats_digest: %s / %s / %s",
			d10.Diagnostics.ScopedStatsDigest, d42.Diagnostics.ScopedStatsDigest, d57.Diagnostics.ScopedStatsDigest)
	}

	// 3. BinaryFuse8 SegmentLengthMask integrity check + 12,500-key transition convergence + 64-bit docIDs.
	midKeys := make([]string, 12500)
	for i := range midKeys {
		midKeys[i] = fmt.Sprintf("transition_vocab_%05d", i)
	}
	bf12k, err := BuildBinaryFuse8(midKeys)
	if err != nil || bf12k.FallbackAllTrue {
		t.Fatalf("expected 12.5k BinaryFuse8 build convergence, err=%v fallback=%v", err, bf12k.FallbackAllTrue)
	}
	bf12k.SegmentLengthMask = 0
	if err := bf12k.Verify(); !errors.Is(err, ErrFilterCorrupt) {
		t.Fatalf("expected ErrFilterCorrupt when SegmentLengthMask tampered, got %v", err)
	}

	bigDocIDs := []uint64{5, uint64(math.MaxUint32) + 42}
	pc64, err := BuildPostingContainer(bigDocIDs, uint64(math.MaxUint32)+100, nil, "t")
	if err != nil {
		t.Fatalf("BuildPostingContainer 64-bit: %v", err)
	}
	if pc64.Codec() != CodecEliasFano {
		t.Fatalf("expected CodecEliasFano for >32-bit universe, got %s", pc64.Codec())
	}
	if got, ok := pc64.NextGEQ(uint64(math.MaxUint32) + 10); !ok || got != uint64(math.MaxUint32)+42 {
		t.Fatalf("64-bit NextGEQ truncated: got=%d ok=%v", got, ok)
	}

	// 4. Invalid negative BM25F K1 rejected.
	badCfg := DefaultBM25FConfig()
	badCfg.K1 = -0.5
	if _, err := eng.Search(SearchRequest{
		Query:  "public_hello_banner",
		AsOf:   factlog.AsOfQuery{ValidAt: 10, LatestKnown: true, Scopes: []string{"tenant:public"}},
		TopK:   5,
		Config: &badCfg,
	}); !errors.Is(err, ErrInvalidBM25FConfig) {
		t.Fatalf("expected ErrInvalidBM25FConfig, got %v", err)
	}
}
