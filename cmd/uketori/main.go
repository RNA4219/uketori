package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/RNA4219/uketori/bench"
	"github.com/RNA4219/uketori/factlog"
	"github.com/RNA4219/uketori/index"
	"github.com/RNA4219/uketori/planner"
	"github.com/RNA4219/uketori/receipt"
	"github.com/RNA4219/uketori/render"
)

type flagUsageError struct {
	err error
}

func (e flagUsageError) Error() string { return e.err.Error() }
func (e flagUsageError) Unwrap() error { return e.err }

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
	if args[0] == "-v" || args[0] == "--version" {
		if err := cmdVersion(args[1:], stdout, stderr); err != nil {
			fmt.Fprintf(stderr, "uketori version error: %v\n", err)
			var uErr flagUsageError
			if errors.As(err, &uErr) {
				return 2
			}
			return 1
		}
		return 0
	}

	sub := args[0]
	subArgs := args[1:]

	var err error
	switch sub {
	case "ingest":
		err = cmdIngest(subArgs, stdin, stdout, stderr)
	case "asof":
		err = cmdAsOf(subArgs, stdout, stderr)
	case "search":
		err = cmdSearch(subArgs, stdout, stderr)
	case "render":
		err = cmdRender(subArgs, stdout, stderr)
	case "prepare", "plan":
		err = cmdPrepare(subArgs, stdout, stderr)
	case "admit", "record-admission":
		err = cmdAdmit(subArgs, stdout, stderr)
	case "reconcile":
		err = cmdReconcile(subArgs, stdout, stderr)
	case "inspect":
		err = cmdInspect(subArgs, stdout, stderr)
	case "verify":
		err = cmdVerify(subArgs, stdout, stderr)
	case "bench":
		err = cmdBench(subArgs, stdout, stderr)
	case "version":
		err = cmdVersion(subArgs, stdout, stderr)
	default:
		fmt.Fprintf(stderr, "uketori: unknown subcommand %q\n", sub)
		printUsage(stderr)
		return 2
	}

	if err != nil {
		fmt.Fprintf(stderr, "uketori %s error: %v\n", sub, err)
		var uErr flagUsageError
		if errors.As(err, &uErr) {
			return 2
		}
		return 1
	}
	return 0
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, `uketori — Zero-dependency Bi-Temporal Fact-to-Prompt & Two-Phase Delivery Engine

Usage:
  uketori <subcommand> [flags]

Subcommands:
  ingest     Commit authoritative fact assertions/retractions, purges, or epoch rotations to the WAL
  asof       Query bi-temporal MVCC state at (valid_at, known_seq, scope)
  search     Run pre-filtered BM25F search (BinaryFuse8 + Hybrid Postings + Block-Max WAND)
  render     Select dependency-closed atomic fact groups and render under adaptive format & budget
  prepare    Plan, render, and persist a Two-Phase Delivery FinalManifest (state=PREPARED)
  admit      Verify consumer attestation or delivery receipt against live epochs and digests
  reconcile  Repair cross-store drift between authoritative WAL and receipts.jsonl after an interrupted write
  inspect    Inspect WAL state, active scope epochs, revisions, and delivery receipts
  verify     Cryptographically verify WAL hash chain, frame CRCs, and receipt journal (read-only)
  bench      Run the deterministic 8-part falsification benchmark suite
  version    Print build version, VCS revision, Go toolchain, and target platform`)
}

func parseFlagsStrict(fs *flag.FlagSet, args []string, jsonFlag *bool, stderr io.Writer) (bool, error) {
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fs.SetOutput(stderr)
			fmt.Fprintf(stderr, "Usage of uketori %s:\n", fs.Name())
			fs.PrintDefaults()
			return true, nil
		}
		return false, flagUsageError{err: err}
	}
	if fs.NArg() > 0 {
		return false, flagUsageError{err: fmt.Errorf("unexpected positional arguments: %v", fs.Args())}
	}
	if jsonFlag != nil && !*jsonFlag {
		return false, errors.New("only --json=true machine-readable JSON output is supported")
	}
	return false, nil
}

func isFlagPassed(fs *flag.FlagSet, name string) bool {
	found := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == name {
			found = true
		}
	})
	return found
}

func requireExistingStoreDir(dir string) error {
	info, err := os.Stat(dir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("store directory does not exist: %s", dir)
		}
		return err
	}
	if !info.IsDir() {
		return fmt.Errorf("store path is not a directory: %s", dir)
	}
	return nil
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

func cmdIngest(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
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

	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}

	modeCount := 0
	if *rotateScope != "" {
		modeCount++
	}
	if *purgeFactID != "" {
		modeCount++
	}
	if *inputPath != "" {
		modeCount++
	}
	if *factID != "" {
		modeCount++
	}
	if modeCount > 1 {
		return errors.New("--rotate-epoch, --purge-fact, --input, and --fact-id are mutually exclusive")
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
		rep, err := reconcileReceiptStoreUnderWALLock(*storeDir, lg)
		if err != nil {
			return err
		}
		return writeJSON(stdout, map[string]any{
			"action":               "rotate_epoch",
			"scope":                *rotateScope,
			"new_epoch":            newEp,
			"seq":                  seq,
			"invalidated_receipts": rep.TotalInvalidatedReceipts,
		})
	}

	if *purgeFactID != "" {
		if strings.TrimSpace(*scope) == "" {
			return errors.New("--scope is required with --purge-fact")
		}
		seq, err := lg.PurgeFact(*purgeFactID, *scope, *purgeReason, *clientEventID)
		if err != nil {
			return err
		}
		rep, err := reconcileReceiptStoreUnderWALLock(*storeDir, lg)
		if err != nil {
			return err
		}
		return writeJSON(stdout, map[string]any{
			"action":               "purge_fact",
			"fact_id":              *purgeFactID,
			"scope":                *scope,
			"seq":                  seq,
			"invalidated_receipts": rep.TotalInvalidatedReceipts,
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
	if needsReceiptStoreSync(*storeDir, lg) {
		if _, err := reconcileReceiptStoreUnderWALLock(*storeDir, lg); err != nil {
			return err
		}
	}
	return writeJSON(stdout, res)
}

func needsReceiptStoreSync(storeDir string, lg *factlog.Log) bool {
	if _, err := os.Stat(filepath.Join(storeDir, "receipts.jsonl")); err == nil {
		return true
	}
	if len(lg.AllPurgedFacts()) > 0 {
		return true
	}
	for _, ep := range lg.AllScopeEpochs() {
		if ep > 1 {
			return true
		}
	}
	return false
}

func reconcileReceiptStoreUnderWALLock(storeDir string, lg *factlog.Log) (receipt.ReconcileReport, error) {
	rs, err := receipt.OpenStore(storeDir)
	if err != nil {
		return receipt.ReconcileReport{}, err
	}
	rep, recErr := rs.ReconcileWithFactLog(lg)
	closeErr := rs.Close()
	if recErr != nil {
		return rep, recErr
	}
	if closeErr != nil {
		return rep, closeErr
	}
	return rep, nil
}

func parseIngestPayload(raw []byte, defaultClientEventID string) (factlog.IngestRequest, error) {
	if !utf8.Valid(raw) {
		return factlog.IngestRequest{}, factlog.ErrInvalidUTF8
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return factlog.IngestRequest{}, errors.New("empty ingest input")
	}

	if trimmed[0] == '[' {
		var evs []factlog.FactEvent
		if err := factlog.DecodeStrictJSON(trimmed, &evs); err != nil {
			return factlog.IngestRequest{}, err
		}
		return factlog.IngestRequest{ClientEventID: defaultClientEventID, Events: evs}, nil
	}

	if trimmed[0] != '{' {
		return factlog.IngestRequest{}, fmt.Errorf("%w: expected JSON object, array, or JSONL", factlog.ErrInvalidJSON)
	}

	// Determine whether input is a single top-level JSON object (possibly multi-line pretty-printed)
	// vs multi-object JSONL stream, so single-object duplicate keys / syntax errors never fall through!
	isSingleTopObject := false
	{
		probeDec := json.NewDecoder(bytes.NewReader(trimmed))
		var firstVal json.RawMessage
		if err := probeDec.Decode(&firstVal); err == nil {
			var secondVal json.RawMessage
			if err2 := probeDec.Decode(&secondVal); err2 == io.EOF {
				isSingleTopObject = true
			}
		}
	}

	if isSingleTopObject {
		var topFields map[string]json.RawMessage
		if err := factlog.DecodeStrictJSON(trimmed, &topFields); err != nil {
			return factlog.IngestRequest{}, err
		}
		hasEventsField := false
		for k := range topFields {
			if strings.EqualFold(k, "events") {
				hasEventsField = true
				break
			}
		}
		if hasEventsField {
			var fullReq factlog.IngestRequest
			if err := factlog.DecodeStrictJSON(trimmed, &fullReq); err != nil {
				return factlog.IngestRequest{}, err
			}
			if fullReq.ClientEventID == "" {
				fullReq.ClientEventID = defaultClientEventID
			}
			return fullReq, nil
		}
		var single factlog.FactEvent
		if err := factlog.DecodeStrictJSON(trimmed, &single); err != nil {
			return factlog.IngestRequest{}, err
		}
		return factlog.IngestRequest{
			ClientEventID: defaultClientEventID,
			Events:        []factlog.FactEvent{single},
		}, nil
	}

	// Parse as JSONL (one FactEvent JSON object per non-empty line).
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

func cmdAsOf(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("asof", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	validAt := fs.Int64("valid-at", 0, "valid time point")
	knownSeq := fs.Int64("known-seq", -1, "system sequence s (-1 for latest committed)")
	scopes := fs.String("scope", "", "comma-separated allowed scopes")
	minSeq := fs.Uint64("min-seq", 0, "minimum required system sequence")
	reqEpoch := fs.Bool("require-current-epoch", false, "exclude revisions written under revoked epochs")
	jsonFlag := fs.Bool("json", true, "emit JSON output")

	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}
	if err := requireExistingStoreDir(*storeDir); err != nil {
		return err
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
	if snap.Slots == nil {
		snap.Slots = []factlog.SlotResolution{}
	}
	return writeJSON(stdout, snap)
}

func cmdSearch(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	query := fs.String("query", "", "lexical search query")
	validAt := fs.Int64("valid-at", 0, "valid time point")
	knownSeq := fs.Int64("known-seq", -1, "system sequence s (-1 for latest)")
	scopes := fs.String("scope", "", "comma-separated allowed scopes")
	topK := fs.Int("top-k", 10, "maximum ranked hits (>= 1)")
	freeze := fs.Bool("freeze", true, "freeze delta into an accelerated segment before searching")
	rescore := fs.Bool("rescore", false, "enable confidence-gated 1-bit RaBitQ rescorer")
	confThresh := fs.Float64("confidence-threshold", 0.55, "lexical confidence gating threshold")
	reqEpoch := fs.Bool("require-current-epoch", false, "exclude revisions written under revoked epochs")
	jsonFlag := fs.Bool("json", true, "emit JSON output")

	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
		return err
	}
	if *storeDir == "" || *query == "" {
		return errors.New("--store and --query are required")
	}
	if *topK <= 0 {
		return index.ErrInvalidTopK
	}
	if err := requireExistingStoreDir(*storeDir); err != nil {
		return err
	}

	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()

	eng := index.NewEngine(lg)
	if *freeze {
		if _, err := eng.FreezeSegment(); err != nil && !errors.Is(err, index.ErrFilterBuildFailed) {
			return err
		}
	}

	asOf := factlog.AsOfQuery{
		ValidAt:             *validAt,
		Scopes:              splitScopes(*scopes),
		RequireCurrentEpoch: *reqEpoch,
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
	if resp.Hits == nil {
		resp.Hits = []index.SearchHit{}
	}
	return writeJSON(stdout, resp)
}

func cmdRender(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("render", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	query := fs.String("query", "", "optional BM25F query to select candidate facts (omit to consider all visible AsOf facts)")
	validAt := fs.Int64("valid-at", 0, "valid time point")
	knownSeq := fs.Int64("known-seq", -1, "system sequence s (-1 for latest)")
	scopes := fs.String("scope", "", "comma-separated allowed scopes")
	topK := fs.Int("top-k", 20, "max candidate facts when --query is set")
	formatStr := fs.String("format", "adaptive", "format: adaptive, prose, tsv, fact_dsl")
	budgetStr := fs.String("budget", "Full", "added evidence token budget (0..8192 or Full)")
	maxTotalCtx := fs.Int("max-total-context", 0, "optional total prompt token ceiling (B_total, 0 for unconstrained)")
	sysPrompt := fs.String("system", "Answer strictly using verified evidence.", "system prompt")
	userQuery := fs.String("user-query", "Summarize applicable facts.", "user query")
	notice := fs.String("notice", "", "optional truncation or policy notice")
	alwaysNotice := fs.Bool("always-notice", false, "always include --notice even when no facts were dropped")
	mandatoryAll := fs.Bool("mandatory", false, "mark selected facts as mandatory (fail-closed if budget insufficient)")
	reqEpoch := fs.Bool("require-current-epoch", false, "exclude revisions written under revoked epochs")
	llamaURL := fs.String("llama-url", "", "optional loopback llama.cpp server base URL for POST /tokenize")
	reqExactTok := fs.Bool("require-exact-tokenizer", false, "fail closed if --llama-url tokenizer is unreachable")
	jsonFlag := fs.Bool("json", true, "emit JSON output")

	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}
	if err := requireExistingStoreDir(*storeDir); err != nil {
		return err
	}
	topKExplicit := isFlagPassed(fs, "top-k")
	if (strings.TrimSpace(*query) != "" || topKExplicit) && *topK <= 0 {
		return index.ErrInvalidTopK
	}
	budget, err := render.ParseBudgetSpec(*budgetStr)
	if err != nil {
		return err
	}
	if *maxTotalCtx < 0 {
		return render.ErrInsufficientBudget
	}
	budget.MaxTotalContext = *maxTotalCtx

	tok, err := chooseVerifiedTokenizer(*llamaURL, *reqExactTok, stderr)
	if err != nil {
		return err
	}

	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()

	evCands, _, conflictCount, err := selectCandidatesFromStore(
		lg, *query, *validAt, *knownSeq, splitScopes(*scopes), *topK, topKExplicit, *mandatoryAll, *reqEpoch, stderr,
	)
	if err != nil {
		return err
	}

	selRes, err := render.NewRenderer(tok).SelectAndRender(render.RenderRequest{
		SystemPrompt:        *sysPrompt,
		UserQuery:           *userQuery,
		Format:              render.FormatKind(*formatStr),
		Budget:              budget,
		Notice:              *notice,
		AlwaysIncludeNotice: *alwaysNotice,
	}, evCands, nil)
	if err != nil {
		return err
	}
	selRes.Rendered.ConflictingSlots = conflictCount
	return writeJSON(stdout, selRes.Rendered)
}

func cmdPrepare(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("prepare", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	requestID := fs.String("request-id", "", "unique delivery request_id")
	attempt := fs.Uint64("attempt", 1, "monotonic attempt number (>= 1)")
	query := fs.String("query", "", "optional BM25F search query")
	validAt := fs.Int64("valid-at", 0, "valid time point")
	knownSeq := fs.Int64("known-seq", -1, "system sequence s (-1 for latest)")
	scope := fs.String("scope", "", "single target scope for manifest")
	topK := fs.Int("top-k", 20, "max candidate facts when --query is set")
	formatStr := fs.String("format", "adaptive", "format: adaptive, prose, tsv, fact_dsl")
	budgetStr := fs.String("budget", "Full", "added evidence token budget (0..8192 or Full)")
	maxTotalCtx := fs.Int("max-total-context", 0, "optional total prompt token ceiling (B_total, 0 for unconstrained)")
	sysPrompt := fs.String("system", "Answer strictly using verified evidence.", "system prompt")
	userQuery := fs.String("user-query", "Summarize applicable facts.", "user query")
	notice := fs.String("notice", "", "optional truncation or policy notice")
	alwaysNotice := fs.Bool("always-notice", false, "always include --notice")
	mandatoryAll := fs.Bool("mandatory", false, "mark candidate facts mandatory")
	reqEpoch := fs.Bool("require-current-epoch", true, "require facts to belong to current unrevoked permission epoch")
	plannerMode := fs.String("planner-mode", "shadow", "planner mode: shadow or active")
	modelID := fs.String("model-id", "unspecified-model", "target model identifier")
	llamaURL := fs.String("llama-url", "", "optional loopback llama.cpp server URL for /tokenize and /slots")
	reqExactTok := fs.Bool("require-exact-tokenizer", false, "fail closed if --llama-url tokenizer is unreachable")
	jsonFlag := fs.Bool("json", true, "emit JSON output")

	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
		return err
	}
	if *storeDir == "" || *requestID == "" || strings.TrimSpace(*scope) == "" {
		return errors.New("--store, --request-id, and --scope are required")
	}
	if err := requireExistingStoreDir(*storeDir); err != nil {
		return err
	}
	parsedScopes := splitScopes(*scope)
	if len(parsedScopes) != 1 {
		return fmt.Errorf("prepare requires a single target --scope, got %v", parsedScopes)
	}
	targetScope := parsedScopes[0]

	modeVal := planner.Mode(*plannerMode)
	if modeVal != planner.ModeShadow && modeVal != planner.ModeActive {
		return fmt.Errorf("%w: %q", planner.ErrInvalidPlannerMode, *plannerMode)
	}

	topKExplicit := isFlagPassed(fs, "top-k")
	if (strings.TrimSpace(*query) != "" || topKExplicit) && *topK <= 0 {
		return index.ErrInvalidTopK
	}
	budget, err := render.ParseBudgetSpec(*budgetStr)
	if err != nil {
		return err
	}
	if *maxTotalCtx < 0 {
		return render.ErrInsufficientBudget
	}
	budget.MaxTotalContext = *maxTotalCtx

	tok, err := chooseVerifiedTokenizer(*llamaURL, *reqExactTok, stderr)
	if err != nil {
		return err
	}

	// Acquire locks in strict global order (1: factlog wal.write.lock -> 2: receipt receipts.write.lock)
	// BEFORE reading candidates so no concurrent epoch rotation or legal purge can commit in a TOCTOU window
	// between AsOf snapshot selection and FinalManifest Prepare persistence.
	lg, err := factlog.Open(*storeDir)
	if err != nil {
		return err
	}
	defer lg.Close()

	recStore, err := receipt.OpenStore(*storeDir)
	if err != nil {
		return err
	}
	defer recStore.Close()

	if _, err := recStore.ReconcileWithFactLog(lg); err != nil {
		return err
	}
	recStore.BindPermissionEpochSource(lg.ScopeEpoch)
	recStore.BindFactPurgeChecker(lg.IsFactPurged)

	evCands, snap, conflictCount, err := selectCandidatesFromStore(
		lg, *query, *validAt, *knownSeq, []string{targetScope}, *topK, topKExplicit, *mandatoryAll, *reqEpoch, stderr,
	)
	if err != nil {
		return err
	}

	baseRenderReq := render.RenderRequest{
		SystemPrompt:        *sysPrompt,
		UserQuery:           *userQuery,
		Format:              render.FormatKind(*formatStr),
		Budget:              budget,
		Notice:              *notice,
		AlwaysIncludeNotice: *alwaysNotice,
	}

	// Step 1: Select a dependency-closed, exception-closed, budget-feasible subset via SelectAndRender!
	renderer := render.NewRenderer(tok)
	selRes, err := renderer.SelectAndRender(baseRenderReq, evCands, nil)
	if err != nil {
		return err
	}

	permEpoch := lg.ScopeEpoch(targetScope)
	engineEpoch := snap.KnownSeq
	if engineEpoch < 1 {
		engineEpoch = 1
	}
	kvKey := planner.PhysicalKVKey{
		ModelWeightsID:  *modelID,
		TokenizerID:     tok.Capabilities().ID,
		Scope:           targetScope,
		PermissionEpoch: permEpoch,
		EngineEpoch:     engineEpoch,
		BlockSizeTokens: 16,
	}

	var obs planner.PrefixObserver = planner.UnknownObserver{}
	if strings.TrimSpace(*llamaURL) != "" {
		obs = planner.NewLlamaCppSlotsObserver(*llamaURL, kvKey, 500*time.Millisecond)
	}

	planCands, constraints := buildPlannerCandidatesAndConstraints(selRes.SelectedCandidates)
	planBaseReq := baseRenderReq
	if len(selRes.DroppedCandidates) > 0 && *notice != "" {
		planBaseReq.AlwaysIncludeNotice = true
	}

	// Step 2: Optimize ordering across selected closed candidates subject to precedence & Lost-in-the-Middle guards.
	planRes, err := planner.NewPlanner(tok, obs).Plan(context.Background(), planner.PlanRequest{
		Mode:                 modeVal,
		Candidates:           planCands,
		Constraints:          constraints,
		EnforceEdgePlacement: true,
		Key:                  kvKey,
		RenderBase:           planBaseReq,
	})
	if err != nil {
		return err
	}

	// Step 3: Render final prompt with every closed selected group marked Mandatory so Render never sheds an exception!
	rendered := selRes.Rendered
	if len(planRes.OrderedGroups) > 0 {
		orderedMandatory := make([]render.AtomicFactGroup, len(planRes.OrderedGroups))
		for i, g := range planRes.OrderedGroups {
			g.Mandatory = true
			orderedMandatory[i] = g
		}
		finalReq := planBaseReq
		finalReq.Groups = orderedMandatory
		if rOut, rErr := renderer.Render(finalReq); rErr == nil {
			rendered = rOut
			if len(selRes.DroppedCandidates) > 0 && len(rendered.DroppedGroups) == 0 {
				for _, dc := range selRes.DroppedCandidates {
					rendered.DroppedGroups = append(rendered.DroppedGroups, dc.Group)
				}
			}
		}
	}
	rendered.ConflictingSlots = conflictCount

	rec, err := recStore.Prepare(receipt.PrepareRequest{
		RequestID:       *requestID,
		Attempt:         *attempt,
		SnapshotSeq:     snap.KnownSeq,
		ValidAt:         *validAt,
		Scope:           targetScope,
		PermissionEpoch: recStore.ScopePermissionEpoch(targetScope),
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

func cmdAdmit(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("admit", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	requestID := fs.String("request-id", "", "delivery request_id")
	attempt := fs.Uint64("attempt", 1, "attempt number")
	attestationFile := fs.String("attestation-file", "", "path to HMAC-signed ConsumerAttestation JSON for L3_ADMITTED")
	consumerKeyHex := fs.String("consumer-key-hex", "", "hex-encoded >= 16-byte consumer HMAC-SHA256 secret key for L3 verification")
	requireL3 := fs.Bool("require-l3", false, "fail closed unless a valid L3 HMAC attestation promotes the receipt to ADMITTED")
	acceptedDigest := fs.String("accepted-token-digest", "", "reported complete_token_digest (unattested CLI calls cap at UNVERIFIED_SENT L2)")
	acceptedTokens := fs.Int("accepted-tokens", 0, "optional reported accepted token count")
	acceptedBytes := fs.Int("accepted-bytes", 0, "optional reported accepted byte length")
	permEpoch := fs.Uint64("permission-epoch", 0, "optional reported permission epoch (defaults to manifest epoch if omitted)")
	ctxEpoch := fs.Uint64("context-epoch", 0, "optional reported context epoch (defaults to manifest epoch if omitted)")
	unverified := fs.Bool("unverified", false, "record dispatch to an unverified consumer (UNVERIFIED_SENT, 0 facts admitted)")
	jsonFlag := fs.Bool("json", true, "emit JSON output")

	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
		return err
	}
	if *storeDir == "" || *requestID == "" {
		return errors.New("--store and --request-id are required")
	}
	if err := requireExistingStoreDir(*storeDir); err != nil {
		return err
	}
	if isFlagPassed(fs, "accepted-tokens") && *acceptedTokens <= 0 {
		return errors.New("--accepted-tokens must be >= 1 when specified")
	}
	if isFlagPassed(fs, "accepted-bytes") && *acceptedBytes <= 0 {
		return errors.New("--accepted-bytes must be >= 1 when specified")
	}
	if *attestationFile != "" && *unverified {
		return errors.New("--attestation-file and --unverified are mutually exclusive")
	}

	// Acquire locks in canonical global order (1: factlog wal.write.lock -> 2: receipt receipts.write.lock)
	// and reconcile any prior interrupted WAL/receipt transition before evaluating admission.
	lg, err := factlog.Open(*storeDir)
	if err != nil {
		return err
	}
	defer lg.Close()

	recStore, err := receipt.OpenStore(*storeDir)
	if err != nil {
		return err
	}
	defer recStore.Close()

	if _, err := recStore.ReconcileWithFactLog(lg); err != nil {
		return err
	}
	recStore.BindPermissionEpochSource(lg.ScopeEpoch)
	recStore.BindFactPurgeChecker(lg.IsFactPurged)

	if *attestationFile != "" {
		rawAtt, err := os.ReadFile(*attestationFile)
		if err != nil {
			return err
		}
		var att receipt.ConsumerAttestation
		if err := factlog.DecodeStrictJSON(bytes.TrimSpace(rawAtt), &att); err != nil {
			return err
		}
		var keyBytes []byte
		if strings.TrimSpace(*consumerKeyHex) != "" {
			keyBytes, err = hex.DecodeString(strings.TrimSpace(*consumerKeyHex))
			if err != nil {
				return fmt.Errorf("invalid --consumer-key-hex: %w", err)
			}
		}
		rec, err := recStore.RecordAdmissionWithKey(att, keyBytes)
		if err != nil {
			return err
		}
		if *requireL3 && (rec.State != receipt.StateAdmitted || rec.Assurance < receipt.L3_ADMITTED) {
			return receipt.ErrInsufficientAssurance
		}
		return writeJSON(stdout, rec)
	}

	if *requireL3 || strings.TrimSpace(*consumerKeyHex) != "" {
		return receipt.ErrInsufficientAssurance
	}

	rec, err := recStore.RecordAdmission(receipt.AdmissionAck{
		RequestID:           *requestID,
		Attempt:             *attempt,
		AcceptedTokenDigest: *acceptedDigest,
		AcceptedTokenCount:  *acceptedTokens,
		AcceptedByteLen:     *acceptedBytes,
		PermissionEpoch:     *permEpoch,
		ContextEpoch:        *ctxEpoch,
		ConsumerVerified:    false,
	})
	if err != nil {
		return err
	}
	return writeJSON(stdout, rec)
}

func cmdReconcile(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("reconcile", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	jsonFlag := fs.Bool("json", true, "emit JSON output")

	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}
	if err := requireExistingStoreDir(*storeDir); err != nil {
		return err
	}

	// Canonical lock order: factlog writer lock -> receipt writer lock.
	lg, err := factlog.Open(*storeDir)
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

	rep, err := recStore.ReconcileWithFactLog(lg)
	if err != nil {
		return err
	}
	if err := recStore.Verify(); err != nil {
		return err
	}

	return writeJSON(stdout, map[string]any{
		"store":                       *storeDir,
		"reconciled":                  true,
		"was_already_clean":           rep.Clean,
		"did_truncate_wal_tail":       lg.DidTruncateIncompleteTail(),
		"did_truncate_receipt_tail":   recStore.DidTruncateIncompleteTail(),
		"wal_seq":                     rep.WalSeq,
		"synced_scope_epochs":         rep.SyncedScopeEpochs,
		"synced_purged_facts":         rep.SyncedPurgedFacts,
		"invalidated_epoch_receipts":  rep.InvalidatedEpochReceipts,
		"invalidated_purged_receipts": rep.InvalidatedPurgedReceipts,
		"invalidated_orphan_receipts": rep.InvalidatedOrphanReceipts,
		"total_invalidated_receipts":  rep.TotalInvalidatedReceipts,
		"drift_reasons":               rep.DriftReasons,
	})
}

func cmdInspect(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	requestID := fs.String("request-id", "", "optional filter by request_id")
	jsonFlag := fs.Bool("json", true, "emit JSON output")

	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}
	if err := requireExistingStoreDir(*storeDir); err != nil {
		return err
	}

	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()

	recStore, err := receipt.OpenStoreReadOnly(*storeDir)
	if err != nil {
		return err
	}
	defer recStore.Close()

	allRevs := lg.AllCommittedRevisions()
	scopesSeen := lg.AllScopeEpochs()

	allReceipts := recStore.List()
	if allReceipts == nil {
		allReceipts = []*receipt.DeliveryReceipt{}
	}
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

func cmdVerify(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	storeDir := fs.String("store", "", "path to store directory")
	jsonFlag := fs.Bool("json", true, "emit JSON output")

	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
		return err
	}
	if *storeDir == "" {
		return errors.New("--store is required")
	}
	if err := requireExistingStoreDir(*storeDir); err != nil {
		return err
	}

	lg, err := factlog.Open(*storeDir, factlog.Config{ReadOnly: true})
	if err != nil {
		return err
	}
	defer lg.Close()
	if err := lg.Verify(); err != nil {
		return err
	}

	recStore, err := receipt.OpenStoreReadOnly(*storeDir)
	if err != nil {
		return err
	}
	defer recStore.Close()
	if err := recStore.Verify(); err != nil {
		return err
	}
	if _, err := recStore.CheckConsistencyWithFactLog(lg); err != nil {
		return err
	}

	allReceipts := recStore.List()

	return writeJSON(stdout, map[string]any{
		"valid":               true,
		"wal_seq":             lg.CurrentSeq(),
		"wal_tip_hash":        lg.CurrentTxHash(),
		"head_anchor_digest":  lg.HeadAnchorDigest(),
		"committed_revisions": len(lg.AllCommittedRevisions()),
		"verified_receipts":   len(allReceipts),
	})
}

func cmdBench(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	jsonFlag := fs.Bool("json", true, "emit JSON report")
	if help, err := parseFlagsStrict(fs, args, jsonFlag, stderr); err != nil || help {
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

func selectCandidatesFromStore(
	lg *factlog.Log,
	query string,
	validAt int64,
	knownSeq int64,
	scopes []string,
	topK int,
	topKExplicit bool,
	mandatory bool,
	requireCurrentEpoch bool,
	stderr io.Writer,
) ([]render.EvidenceCandidate, factlog.Snapshot, int, error) {
	asOf := factlog.AsOfQuery{
		ValidAt:             validAt,
		Scopes:              scopes,
		RequireCurrentEpoch: requireCurrentEpoch,
	}
	if knownSeq < 0 {
		asOf.LatestKnown = true
	} else {
		asOf.KnownSeq = uint64(knownSeq)
	}

	snap, err := lg.AsOf(asOf)
	if err != nil {
		return nil, factlog.Snapshot{}, 0, err
	}

	conflictCount := 0
	for _, sl := range snap.Slots {
		if sl.Status == factlog.StatusConflict {
			conflictCount++
		}
	}
	if conflictCount > 0 && stderr != nil {
		fmt.Fprintf(stderr, "uketori warning: %d conflicting multi-authority slot(s) withheld from resolved evidence\n", conflictCount)
	}

	allVisible := snap.ResolvedRevisions()
	visByDigest := make(map[string]*factlog.FactRevision, len(allVisible))
	exceptionsByBaseID := make(map[string][]*factlog.FactRevision)
	for _, r := range allVisible {
		visByDigest[r.ScopedBundleDigest] = r
		if r.MandatoryExceptionOfFact != "" {
			exceptionsByBaseID[r.MandatoryExceptionOfFact] = append(exceptionsByBaseID[r.MandatoryExceptionOfFact], r)
		}
	}

	type seedRev struct {
		rev     *factlog.FactRevision
		utility float64
	}
	var seeds []seedRev

	if strings.TrimSpace(query) != "" {
		eng := index.NewEngine(lg)
		if _, err := eng.FreezeSegment(); err != nil && !errors.Is(err, index.ErrFilterBuildFailed) {
			return nil, factlog.Snapshot{}, 0, err
		}
		sResp, err := eng.Search(index.SearchRequest{
			Query: query,
			AsOf:  asOf,
			TopK:  topK,
		})
		if err != nil {
			return nil, factlog.Snapshot{}, 0, err
		}
		for _, h := range sResp.Hits {
			u := h.Score
			if u <= 0 {
				u = 1e-6
			}
			seeds = append(seeds, seedRev{rev: h.Revision, utility: u})
		}
	} else {
		revs := allVisible
		if topKExplicit && topK > 0 && len(revs) > topK {
			revs = revs[:topK]
		}
		for i, r := range revs {
			seeds = append(seeds, seedRev{
				rev:     r,
				utility: float64(len(revs)-i) + 1.0,
			})
		}
	}

	// Transitively pull active visible mandatory exceptions and active visible dependency revisions
	// into the candidate pool so SelectAndRender never misses an active visible exception or prerequisite.
	addedDigests := make(map[string]int, len(seeds)*2)
	cands := make([]render.EvidenceCandidate, 0, len(seeds))
	queue := make([]*factlog.FactRevision, 0, len(seeds))

	addCandidate := func(r *factlog.FactRevision, util float64, isMand bool) {
		if r == nil {
			return
		}
		if _, exists := addedDigests[r.ScopedBundleDigest]; exists {
			return
		}
		addedDigests[r.ScopedBundleDigest] = len(cands)
		g := render.GroupFromRevision(r, isMand)
		cands = append(cands, render.EvidenceCandidate{
			Group:             g,
			Utility:           util,
			CanonicalClaimKey: r.CanonicalFactDigest,
			DependsOn:         append([]string(nil), r.DependsOnRevs...),
			ExceptionTo:       r.MandatoryExceptionOfFact,
		})
		queue = append(queue, r)
	}

	for _, s := range seeds {
		addCandidate(s.rev, s.utility, mandatory)
	}
	for len(queue) > 0 {
		curr := queue[0]
		queue = queue[1:]
		for _, excRev := range exceptionsByBaseID[curr.FactID] {
			addCandidate(excRev, 0.5, false)
		}
		for _, depDig := range curr.DependsOnRevs {
			if depRev, ok := visByDigest[depDig]; ok {
				addCandidate(depRev, 0.5, false)
			}
		}
	}

	return cands, snap, conflictCount, nil
}

func buildPlannerCandidatesAndConstraints(selected []render.EvidenceCandidate) ([]planner.Candidate, []planner.PrecedenceConstraint) {
	n := len(selected)
	cands := make([]planner.Candidate, n)
	idToIndices := make(map[string][]int, n*2)
	addIdx := func(k string, idx int) {
		if k == "" {
			return
		}
		for _, ex := range idToIndices[k] {
			if ex == idx {
				return
			}
		}
		idToIndices[k] = append(idToIndices[k], idx)
	}
	for i, sc := range selected {
		cands[i] = planner.Candidate{
			Group:              sc.Group,
			RelevanceScore:     sc.Utility,
			CriticalEdgeAnchor: sc.ExceptionTo != "" || sc.Group.MandatoryExceptionOfFact != "",
		}
		addIdx(sc.Group.FactID, i)
		addIdx(sc.Group.RevDigest, i)
	}

	adj := make([][]int, n)
	canReach := func(src, dst int) bool {
		if src == dst {
			return true
		}
		vis := make([]bool, n)
		q := []int{src}
		vis[src] = true
		for len(q) > 0 {
			u := q[0]
			q = q[1:]
			for _, v := range adj[u] {
				if v == dst {
					return true
				}
				if !vis[v] {
					vis[v] = true
					q = append(q, v)
				}
			}
		}
		return false
	}

	var constraints []planner.PrecedenceConstraint
	tryAddConstraint := func(kind planner.ConstraintKind, beforeKey string, afterIdx int, afterRev string) {
		targets := idToIndices[beforeKey]
		if len(targets) == 0 {
			return
		}
		for _, bIdx := range targets {
			if canReach(afterIdx, bIdx) {
				return
			}
		}
		for _, bIdx := range targets {
			adj[bIdx] = append(adj[bIdx], afterIdx)
		}
		constraints = append(constraints, planner.PrecedenceConstraint{
			Kind:     kind,
			BeforeID: beforeKey,
			AfterID:  afterRev,
		})
	}

	for i, sc := range selected {
		excBase := sc.ExceptionTo
		if excBase == "" {
			excBase = sc.Group.MandatoryExceptionOfFact
		}
		if excBase != "" {
			tryAddConstraint(planner.ConstraintPremiseBeforeException, excBase, i, sc.Group.RevDigest)
		}
	}
	for i, sc := range selected {
		for _, dep := range sc.DependsOn {
			tryAddConstraint(planner.ConstraintCauseBeforeEffect, dep, i, sc.Group.RevDigest)
		}
	}
	return cands, constraints
}

func chooseVerifiedTokenizer(llamaURL string, requireExact bool, stderr io.Writer) (render.Tokenizer, error) {
	trimmed := strings.TrimSpace(llamaURL)
	if trimmed == "" {
		return render.NewByteEstimator(), nil
	}
	// Block non-loopback SSRF endpoints immediately BEFORE opening any socket!
	if _, err := render.ValidateLoopbackEndpoint(trimmed, false); err != nil {
		return nil, err
	}
	lt := render.NewLlamaCppTokenizer(trimmed, "llamacpp-http-v1", 2*time.Second)
	if lt.Capabilities().Available {
		return lt, nil
	}
	if requireExact {
		return nil, fmt.Errorf("%w: %s", render.ErrTokenizerUnavailable, trimmed)
	}
	if stderr != nil {
		fmt.Fprintf(stderr, "uketori warning: loopback tokenizer %s unreachable; degrading to L0_ESTIMATED ByteEstimator\n", trimmed)
	}
	return render.NewByteEstimator(), nil
}
