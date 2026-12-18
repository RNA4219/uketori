package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/RNA4219/uketori/bench"
	"github.com/RNA4219/uketori/factlog"
	"github.com/RNA4219/uketori/index"
	"github.com/RNA4219/uketori/planner"
	"github.com/RNA4219/uketori/receipt"
	"github.com/RNA4219/uketori/render"
)

func main() {
	code := runCLI(os.Args[1:], os.Stdin, os.Stdout, os.Stderr)
	os.Exit(code)
}

func runCLI(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
		printUsage(stderr)
		if len(args) == 0 {
			return 2
		}
		return 0
	}

	sub := args[0]
	subArgs := args[1:]

	var err error
	switch sub {
	case "ingest":
		err = cmdIngest(subArgs, stdin, stdout)
	case "asof":
		err = cmdAsOf(subArgs, stdout)
	case "search":
		err = cmdSearch(subArgs, stdout)
	case "render":
		err = cmdRender(subArgs, stdout)
	case "prepare", "plan":
		err = cmdPrepare(subArgs, stdout)
	case "admit", "record-admission":
		err = cmdAdmit(subArgs, stdout)
	case "inspect":
		err = cmdInspect(subArgs, stdout)
	case "verify":
		err = cmdVerify(subArgs, stdout)
	case "bench":
		err = cmdBench(subArgs, stdout)
	default:
		fmt.Fprintf(stderr, "uketori: unknown subcommand %q\n", sub)
		printUsage(stderr)
		return 2
	}

	if err != nil {
		fmt.Fprintf(stderr, "uketori %s error: %v\n", sub, err)
		return 1
	}
	return 0
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, `uketori — Zero-dependency Bi-Temporal Fact-to-Prompt & Two-Phase Delivery Engine

Usage:
  uketori <subcommand> [flags]

Subcommands:
  ingest     Commit authoritative fact assertions/retractions or epoch rotations to the WAL
  asof       Query bi-temporal MVCC state at (valid_at, known_seq, scope)
  search     Run pre-filtered BM25F search (BinaryFuse8 + Hybrid Postings + Block-Max WAND)
  render     Assemble and tokenize atomic fact groups under adaptive format & token budget
  prepare    Plan, render, and persist a Two-Phase Delivery FinalManifest (state=PREPARED)
  admit      Verify consumer token digest & epochs to advance a receipt to ADMITTED
  inspect    Inspect WAL state, active scope epochs, revisions, and delivery receipts
  verify     Cryptographically verify WAL hash chain, frame CRCs, and receipt journal
  bench      Run the deterministic 5-part falsification benchmark suite`)
}

func writeJSON(w io.Writer, v any) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		return err
	}
	_, err := w.Write(buf.Bytes())
	return err
}

func splitScopes(raw string) []string {
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	parts := strings.Split(raw, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		s := strings.TrimSpace(p)
		if s != "" {
			out = append(out, s)
		}
	}
	return out
}

func cmdIngest(args []string, stdin io.Reader, stdout io.Writer) error {
	fs := flag.NewFlagSet("ingest", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	inputPath := fs.String("input", "", "input JSON/JSONL file path or '-' for stdin")
	clientEventID := fs.String("client-event-id", "", "optional idempotency key")
	rotateScope := fs.String("rotate-epoch", "", "rotate permission epoch for specified scope")
	purgeFactID := fs.String("purge-fact", "", "legally redact/purge fact_id (requires --scope)")
	purgeReason := fs.String("purge-reason", "redacted", "reason recorded for purge")

	// Inline single-event convenience flags
	factID := fs.String("fact-id", "", "fact identifier")
	op := fs.String("op", "assert", "operation: assert or retract")
	entity := fs.String("entity", "", "entity identifier")
	attr := fs.String("attr", "", "attribute name")
	val := fs.String("value", "", "fact value")
	unit := fs.String("unit", "", "measurement unit")
	polarity := fs.String("polarity", "affirmative", "polarity: affirmative, negative, uncertain")
	exception := fs.String("exception", "", "atomic exception/caveat")
	provURI := fs.String("provenance-uri", "", "source URI")
	provRev := fs.String("provenance-rev", "", "source revision")
	byteStart := fs.Int64("byte-start", 0, "provenance byte start")
	byteEnd := fs.Int64("byte-end", 0, "provenance byte end")
	source := fs.String("source", "default", "authority source identifier")
	priority := fs.Int("priority", 0, "authority priority")
	scope := fs.String("scope", "", "access scope")
	validFrom := fs.Int64("valid-from", 0, "valid interval start (inclusive)")
	validTo := fs.Int64("valid-to", 0, "valid interval end (exclusive)")
	expectedPrev := fs.String("expected-prev-rev", "<none>", "CAS expected previous revision digest (use empty string for initial slot)")
	jsonFlag := fs.Bool("json", true, "emit JSON output")
	_ = jsonFlag

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}

	lg, err := factlog.Open(*storeDir)
	if err != nil {
		return err
	}
	defer lg.Close()

	if *rotateScope != "" {
		newEp, seq, err := lg.RotateScopeEpoch(*rotateScope, *clientEventID)
		if err != nil {
			return err
		}
		// Keep receipt store epoch synchronized if present.
		if rs, rErr := receipt.OpenStore(*storeDir); rErr == nil {
			_, _ = rs.RevokeScopeEpoch(*rotateScope, newEp)
			_ = rs.Close()
		}
		return writeJSON(stdout, map[string]any{
			"action":    "rotate_epoch",
			"scope":     *rotateScope,
			"new_epoch": newEp,
			"seq":       seq,
		})
	}

	if *purgeFactID != "" {
		if *scope == "" {
			return errors.New("--scope is required with --purge-fact")
		}
		seq, err := lg.PurgeFact(*purgeFactID, *scope, *purgeReason, *clientEventID)
		if err != nil {
			return err
		}
		return writeJSON(stdout, map[string]any{
			"action":  "purge_fact",
			"fact_id": *purgeFactID,
			"scope":   *scope,
			"seq":     seq,
		})
	}

	var req factlog.IngestRequest
	if *inputPath != "" {
		var raw []byte
		if *inputPath == "-" {
			raw, err = io.ReadAll(stdin)
		} else {
			raw, err = os.ReadFile(*inputPath)
		}
		if err != nil {
			return err
		}
		req, err = parseIngestPayload(raw, *clientEventID)
		if err != nil {
			return err
		}
	} else {
		var casPtr *string
		if *expectedPrev != "<none>" {
			v := *expectedPrev
			casPtr = &v
		}
		req = factlog.IngestRequest{
			ClientEventID: *clientEventID,
			Events: []factlog.FactEvent{{
				FactID:              *factID,
				Op:                  factlog.OpKind(*op),
				Entity:              *entity,
				Attribute:           *attr,
				Value:               *val,
				Unit:                *unit,
				Polarity:            *polarity,
				Exception:           *exception,
				ProvenanceURI:       *provURI,
				ProvenanceRev:       *provRev,
				ByteSpan:            [2]int64{*byteStart, *byteEnd},
				Source:              *source,
				AuthorityPriority:   *priority,
				Scope:               *scope,
				ValidFrom:           *validFrom,
				ValidTo:             *validTo,
				ExpectedPreviousRev: casPtr,
			}},
		}
	}

	res, err := lg.Ingest(req)
	if err != nil {
		return err
	}
	return writeJSON(stdout, res)
}

func parseIngestPayload(raw []byte, defaultClientEventID string) (factlog.IngestRequest, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return factlog.IngestRequest{}, errors.New("empty ingest input")
	}

	// Support full IngestRequest JSON object, single FactEvent JSON object, JSON array, or JSONL lines.
	if trimmed[0] == '[' {
		var evs []factlog.FactEvent
		if err := factlog.DecodeStrictJSON(trimmed, &evs); err != nil {
			return factlog.IngestRequest{}, err
		}
		return factlog.IngestRequest{ClientEventID: defaultClientEventID, Events: evs}, nil
	}

	var fullReq factlog.IngestRequest
	if err := factlog.DecodeStrictJSON(trimmed, &fullReq); err == nil && len(fullReq.Events) > 0 {
		if fullReq.ClientEventID == "" {
			fullReq.ClientEventID = defaultClientEventID
		}
		return fullReq, nil
	}

	var single factlog.FactEvent
	if err := factlog.DecodeStrictJSON(trimmed, &single); err == nil && single.FactID != "" {
		return factlog.IngestRequest{
			ClientEventID: defaultClientEventID,
			Events:        []factlog.FactEvent{single},
		}, nil
	}

	// Parse as JSONL (one FactEvent per non-empty line).
	var evs []factlog.FactEvent
	sc := bufio.NewScanner(bytes.NewReader(trimmed))
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var ev factlog.FactEvent
		if err := factlog.DecodeStrictJSON(line, &ev); err != nil {
			return factlog.IngestRequest{}, err
		}
		evs = append(evs, ev)
	}
	if err := sc.Err(); err != nil {
		return factlog.IngestRequest{}, err
	}
	return factlog.IngestRequest{
		ClientEventID: defaultClientEventID,
		Events:        evs,
	}, nil
}

func cmdAsOf(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("asof", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	validAt := fs.Int64("valid-at", 0, "valid time point")
	knownSeq := fs.Int64("known-seq", -1, "system sequence s (-1 for latest committed)")
	scopes := fs.String("scope", "", "comma-separated allowed scopes")
	minSeq := fs.Uint64("min-seq", 0, "minimum required system sequence")
	reqEpoch := fs.Bool("require-current-epoch", false, "exclude revisions written under revoked epochs")
	jsonFlag := fs.Bool("json", true, "emit JSON output")
	_ = jsonFlag

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}

	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()

	q := factlog.AsOfQuery{
		ValidAt:             *validAt,
		Scopes:              splitScopes(*scopes),
		MinSystemSeq:        *minSeq,
		RequireCurrentEpoch: *reqEpoch,
	}
	if *knownSeq < 0 {
		q.LatestKnown = true
	} else {
		q.KnownSeq = uint64(*knownSeq)
	}

	snap, err := lg.AsOf(q)
	if err != nil {
		return err
	}
	return writeJSON(stdout, snap)
}

func cmdSearch(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	query := fs.String("query", "", "lexical search query")
	validAt := fs.Int64("valid-at", 0, "valid time point")
	knownSeq := fs.Int64("known-seq", -1, "system sequence s (-1 for latest)")
	scopes := fs.String("scope", "", "comma-separated allowed scopes")
	topK := fs.Int("top-k", 10, "maximum ranked hits")
	freeze := fs.Bool("freeze", true, "freeze delta into an accelerated segment before searching")
	rescore := fs.Bool("rescore", false, "enable confidence-gated 1-bit RaBitQ rescorer")
	confThresh := fs.Float64("confidence-threshold", 0.55, "lexical confidence gating threshold")
	jsonFlag := fs.Bool("json", true, "emit JSON output")
	_ = jsonFlag

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *storeDir == "" || *query == "" {
		return errors.New("--store and --query are required")
	}

	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()

	eng := index.NewEngine(lg)
	if *freeze {
		_, _ = eng.FreezeSegment()
	}

	asOf := factlog.AsOfQuery{
		ValidAt: *validAt,
		Scopes:  splitScopes(*scopes),
	}
	if *knownSeq < 0 {
		asOf.LatestKnown = true
	} else {
		asOf.KnownSeq = uint64(*knownSeq)
	}

	sReq := index.SearchRequest{
		Query: *query,
		AsOf:  asOf,
		TopK:  *topK,
	}
	if *rescore {
		sReq.Rescore = &index.RescoreConfig{
			Enabled:             true,
			ConfidenceThreshold: *confThresh,
			BlendWeight:         0.35,
		}
	}

	resp, err := eng.Search(sReq)
	if err != nil {
		return err
	}
	return writeJSON(stdout, resp)
}

func cmdRender(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("render", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	query := fs.String("query", "", "optional BM25F query to select candidate facts (omit to render all visible AsOf facts)")
	validAt := fs.Int64("valid-at", 0, "valid time point")
	knownSeq := fs.Int64("known-seq", -1, "system sequence s (-1 for latest)")
	scopes := fs.String("scope", "", "comma-separated allowed scopes")
	topK := fs.Int("top-k", 20, "max candidate facts when --query is set")
	formatStr := fs.String("format", "adaptive", "format: adaptive, prose, tsv, fact_dsl")
	budgetStr := fs.String("budget", "Full", "added evidence token budget (0..8192 or Full)")
	sysPrompt := fs.String("system", "Answer strictly using verified evidence.", "system prompt")
	userQuery := fs.String("user-query", "Summarize applicable facts.", "user query")
	notice := fs.String("notice", "", "optional truncation or policy notice")
	alwaysNotice := fs.Bool("always-notice", false, "always include --notice even when no facts were dropped")
	mandatoryAll := fs.Bool("mandatory", false, "mark selected facts as mandatory (fail-closed if budget insufficient)")
	llamaURL := fs.String("llama-url", "", "optional llama.cpp server base URL for POST /tokenize")
	jsonFlag := fs.Bool("json", true, "emit JSON output")
	_ = jsonFlag

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}
	budget, err := render.ParseBudgetSpec(*budgetStr)
	if err != nil {
		return err
	}

	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()

	groups, _, err := selectGroupsFromStore(lg, *query, *validAt, *knownSeq, splitScopes(*scopes), *topK, *mandatoryAll)
	if err != nil {
		return err
	}

	tok := chooseTokenizer(*llamaURL)
	res, err := render.NewRenderer(tok).Render(render.RenderRequest{
		SystemPrompt:        *sysPrompt,
		UserQuery:           *userQuery,
		Format:              render.FormatKind(*formatStr),
		Budget:              budget,
		Groups:              groups,
		Notice:              *notice,
		AlwaysIncludeNotice: *alwaysNotice,
	})
	if err != nil {
		return err
	}
	return writeJSON(stdout, res)
}

func cmdPrepare(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("prepare", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	requestID := fs.String("request-id", "", "unique delivery request_id")
	attempt := fs.Uint64("attempt", 1, "monotonic attempt number (>= 1)")
	query := fs.String("query", "", "optional BM25F search query")
	validAt := fs.Int64("valid-at", 0, "valid time point")
	knownSeq := fs.Int64("known-seq", -1, "system sequence s (-1 for latest)")
	scope := fs.String("scope", "", "single target scope for manifest")
	topK := fs.Int("top-k", 20, "max candidate facts")
	formatStr := fs.String("format", "adaptive", "format: adaptive, prose, tsv, fact_dsl")
	budgetStr := fs.String("budget", "Full", "added evidence token budget (0..8192 or Full)")
	sysPrompt := fs.String("system", "Answer strictly using verified evidence.", "system prompt")
	userQuery := fs.String("user-query", "Summarize applicable facts.", "user query")
	notice := fs.String("notice", "", "optional truncation or policy notice")
	alwaysNotice := fs.Bool("always-notice", false, "always include --notice")
	mandatoryAll := fs.Bool("mandatory", false, "mark candidate facts mandatory")
	plannerMode := fs.String("planner-mode", "shadow", "planner mode: shadow or active")
	modelID := fs.String("model-id", "unspecified-model", "target model identifier")
	llamaURL := fs.String("llama-url", "", "optional llama.cpp server URL for /tokenize and /slots")
	jsonFlag := fs.Bool("json", true, "emit JSON output")
	_ = jsonFlag

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *storeDir == "" || *requestID == "" || *scope == "" {
		return errors.New("--store, --request-id, and --scope are required")
	}
	budget, err := render.ParseBudgetSpec(*budgetStr)
	if err != nil {
		return err
	}

	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()

	groups, snap, err := selectGroupsFromStore(lg, *query, *validAt, *knownSeq, []string{*scope}, *topK, *mandatoryAll)
	if err != nil {
		return err
	}

	tok := chooseTokenizer(*llamaURL)
	permEpoch := lg.ScopeEpoch(*scope)
	kvKey := planner.PhysicalKVKey{
		ModelWeightsID:  *modelID,
		TokenizerID:     tok.Capabilities().ID,
		Scope:           *scope,
		PermissionEpoch: permEpoch,
		EngineEpoch:     1,
		BlockSizeTokens: 16,
	}

	var obs planner.PrefixObserver = planner.UnknownObserver{}
	if *llamaURL != "" {
		obs = planner.NewLlamaCppSlotsObserver(*llamaURL, kvKey, 500*time.Millisecond)
	}

	cands := make([]planner.Candidate, len(groups))
	for i, g := range groups {
		cands[i] = planner.Candidate{
			Group:          g,
			RelevanceScore: float64(len(groups) - i),
		}
	}

	baseRenderReq := render.RenderRequest{
		SystemPrompt:        *sysPrompt,
		UserQuery:           *userQuery,
		Format:              render.FormatKind(*formatStr),
		Budget:              budget,
		Notice:              *notice,
		AlwaysIncludeNotice: *alwaysNotice,
	}

	planRes, err := planner.NewPlanner(tok, obs).Plan(context.Background(), planner.PlanRequest{
		Mode:                 planner.Mode(*plannerMode),
		Candidates:           cands,
		EnforceEdgePlacement: true,
		Key:                  kvKey,
		RenderBase:           baseRenderReq,
	})
	if err != nil {
		return err
	}

	baseRenderReq.Groups = planRes.OrderedGroups
	rendered, err := render.NewRenderer(tok).Render(baseRenderReq)
	if err != nil {
		return err
	}

	recStore, err := receipt.OpenStore(*storeDir)
	if err != nil {
		return err
	}
	defer recStore.Close()

	// Synchronize store scope epoch with factlog epoch if higher.
	if permEpoch > recStore.ScopePermissionEpoch(*scope) {
		_, _ = recStore.RevokeScopeEpoch(*scope, permEpoch)
	}

	rec, err := recStore.Prepare(receipt.PrepareRequest{
		RequestID:       *requestID,
		Attempt:         *attempt,
		SnapshotSeq:     snap.KnownSeq,
		ValidAt:         *validAt,
		Scope:           *scope,
		PermissionEpoch: recStore.ScopePermissionEpoch(*scope),
		ContextEpoch:    recStore.ContextEpoch(),
		ModelID:         *modelID,
		Rendered:        rendered,
	})
	if err != nil {
		return err
	}

	return writeJSON(stdout, map[string]any{
		"receipt":  rec,
		"rendered": rendered,
		"plan":     planRes,
	})
}

func cmdAdmit(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("admit", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	requestID := fs.String("request-id", "", "delivery request_id")
	attempt := fs.Uint64("attempt", 1, "attempt number")
	acceptedDigest := fs.String("accepted-token-digest", "", "consumer-confirmed complete_token_digest")
	acceptedTokens := fs.Int("accepted-tokens", 0, "optional consumer-confirmed accepted token count")
	acceptedBytes := fs.Int("accepted-bytes", 0, "optional consumer-confirmed accepted byte length")
	permEpoch := fs.Uint64("permission-epoch", 1, "consumer-confirmed permission epoch")
	ctxEpoch := fs.Uint64("context-epoch", 1, "consumer-confirmed context epoch")
	unverified := fs.Bool("unverified", false, "mark dispatch to an unverified consumer (records UNVERIFIED_SENT, 0 facts admitted)")
	jsonFlag := fs.Bool("json", true, "emit JSON output")
	_ = jsonFlag

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *storeDir == "" || *requestID == "" {
		return errors.New("--store and --request-id are required")
	}

	// Ensure receipt store reflects latest WAL scope epochs.
	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()

	recStore, err := receipt.OpenStore(*storeDir)
	if err != nil {
		return err
	}
	defer recStore.Close()

	if existing, ok := recStore.Get(*requestID, *attempt); ok {
		walEp := lg.ScopeEpoch(existing.Manifest.Scope)
		if walEp > recStore.ScopePermissionEpoch(existing.Manifest.Scope) {
			_, _ = recStore.RevokeScopeEpoch(existing.Manifest.Scope, walEp)
		}
	}

	rec, err := recStore.RecordAdmission(receipt.AdmissionAck{
		RequestID:           *requestID,
		Attempt:             *attempt,
		AcceptedTokenDigest: *acceptedDigest,
		AcceptedTokenCount:  *acceptedTokens,
		AcceptedByteLen:     *acceptedBytes,
		PermissionEpoch:     *permEpoch,
		ContextEpoch:        *ctxEpoch,
		ConsumerVerified:    !*unverified,
	})
	if err != nil {
		return err
	}
	return writeJSON(stdout, rec)
}

func cmdInspect(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	requestID := fs.String("request-id", "", "optional filter by request_id")
	jsonFlag := fs.Bool("json", true, "emit JSON output")
	_ = jsonFlag

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}

	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()

	recStore, err := receipt.OpenStore(*storeDir)
	if err != nil {
		return err
	}
	defer recStore.Close()

	allRevs := lg.AllCommittedRevisions()
	scopesSeen := make(map[string]uint64)
	for _, r := range allRevs {
		scopesSeen[r.Scope] = lg.ScopeEpoch(r.Scope)
	}

	allReceipts := recStore.List()
	if *requestID != "" {
		filtered := make([]*receipt.DeliveryReceipt, 0)
		for _, r := range allReceipts {
			if r.Manifest.RequestID == *requestID {
				filtered = append(filtered, r)
			}
		}
		allReceipts = filtered
	}

	return writeJSON(stdout, map[string]any{
		"store":               *storeDir,
		"current_seq":         lg.CurrentSeq(),
		"current_tx_hash":     lg.CurrentTxHash(),
		"committed_revisions": len(allRevs),
		"scope_epochs":        scopesSeen,
		"context_epoch":       recStore.ContextEpoch(),
		"receipts":            allReceipts,
	})
}

func cmdVerify(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	jsonFlag := fs.Bool("json", true, "emit JSON output")
	_ = jsonFlag

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}

	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()
	if err := lg.Verify(); err != nil {
		return err
	}

	recStore, err := receipt.OpenStore(*storeDir)
	if err != nil {
		return err
	}
	defer recStore.Close()
	if err := recStore.Verify(); err != nil {
		return err
	}

	return writeJSON(stdout, map[string]any{
		"valid":               true,
		"wal_seq":             lg.CurrentSeq(),
		"wal_tip_hash":        lg.CurrentTxHash(),
		"committed_revisions": len(lg.AllCommittedRevisions()),
		"verified_receipts":   len(recStore.List()),
	})
}

func cmdBench(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	jsonFlag := fs.Bool("json", true, "emit JSON report")
	_ = jsonFlag
	if err := fs.Parse(args); err != nil {
		return err
	}

	rep, err := bench.RunAll()
	if err != nil {
		return err
	}
	if err := writeJSON(stdout, rep); err != nil {
		return err
	}
	if !rep.AllPassed {
		return errors.New("one or more falsification benchmark invariants failed")
	}
	return nil
}

func selectGroupsFromStore(
	lg *factlog.Log,
	query string,
	validAt int64,
	knownSeq int64,
	scopes []string,
	topK int,
	mandatory bool,
) ([]render.AtomicFactGroup, factlog.Snapshot, error) {
	asOf := factlog.AsOfQuery{
		ValidAt: validAt,
		Scopes:  scopes,
	}
	if knownSeq < 0 {
		asOf.LatestKnown = true
	} else {
		asOf.KnownSeq = uint64(knownSeq)
	}

	if strings.TrimSpace(query) != "" {
		eng := index.NewEngine(lg)
		_, _ = eng.FreezeSegment()
		sResp, err := eng.Search(index.SearchRequest{
			Query: query,
			AsOf:  asOf,
			TopK:  topK,
		})
		if err != nil {
			return nil, factlog.Snapshot{}, err
		}
		groups := make([]render.AtomicFactGroup, len(sResp.Hits))
		for i, h := range sResp.Hits {
			groups[i] = render.GroupFromRevision(h.Revision, mandatory)
		}
		return groups, sResp.Snapshot, nil
	}

	snap, err := lg.AsOf(asOf)
	if err != nil {
		return nil, factlog.Snapshot{}, err
	}
	revs := snap.ResolvedRevisions()
	if topK > 0 && len(revs) > topK {
		revs = revs[:topK]
	}
	groups := make([]render.AtomicFactGroup, len(revs))
	for i, r := range revs {
		groups[i] = render.GroupFromRevision(r, mandatory)
	}
	return groups, snap, nil
}

func chooseTokenizer(llamaURL string) render.Tokenizer {
	if strings.TrimSpace(llamaURL) != "" {
		lt := render.NewLlamaCppTokenizer(llamaURL, "llamacpp-http-v1", 2*time.Second)
		if lt.Capabilities().Available {
			return lt
		}
	}
	return render.NewByteEstimator()
}
