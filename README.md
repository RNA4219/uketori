# uketori (受取)

Zero-dependency Bi-Temporal Fact-to-Prompt, Dependency-Closed Selection & Two-Phase Delivery Engine in Go 1.26 (`CGO_ENABLED=0`).

`uketori` separates authoritative versioned facts from derived search indexes, dependency-closed subset selection, prompt formatting, physical KV-cache cost hints, downstream token admission receipts, and multi-turn active context membership. Built exclusively on the Go 1.26 standard library with zero third-party modules, it compiles into a single static CLI binary across Linux, macOS, and Windows.

- [English Documentation](#english-documentation)
- [日本語ドキュメント (Japanese Documentation)](#日本語ドキュメント)

---

## English Documentation

### 1. Six Distinct Events & Epistemic Assurance Hierarchy (`L0..L4`)

Context assembly pipelines for language models routinely conflate six independent events.

1. Retrieved: A document or fact entered the candidate search list.
2. Dispatched: Bytes were written to an HTTP socket or local IPC pipe.
3. Admitted (`L3_ADMITTED`): The exact final token-ID sequence (post-chat-template, post-special-tokens, and post-server-truncation) was accepted and hashed inside the inference consumer runtime.
4. Present in Current Context (`L4_CONTEXT_PRESENT`): A previously admitted complete atomic fact span still survives verbatim in Turn `t`'s post-addition, post-sliding-window-truncation logical context window, under unrevoked permissions and an un-superseded fact revision.
5. Physically Reused: An inference worker reused resident KV-cache blocks rather than recomputing prefill.
6. Answered Accurately: The model attended to the evidence and generated a truthful response.

`uketori` formalizes five monotonic assurance tiers (`receipt.AssuranceLevel`) so count-only HTTP observations or past turn admissions never masquerade as current context presence.

| Tier | Constant | Evidence Required | Receipt / Omission Eligibility |
| :--- | :--- | :--- | :--- |
| `L0` | `L0_ESTIMATED` | Offline `ByteEstimator` (`IsExact()==false`) or `StrictByteUpperBoundTokenizer` (1 byte = 1 token + framing overhead) | `PREPARED` only |
| `L1` | `L1_TOKENIZED` | Exact model vocabulary or `POST /tokenize` confirmed prepared token IDs | `PREPARED` only |
| `L2` | `L2_TIMINGS_OBSERVED` | HTTP 200 or stock `llama.cpp` `timings.prompt_n + timings.cache_n` token-count match (equal count never proves equal token sequence) | Caps at `UNVERIFIED_SENT` (`0` facts marked admitted) |
| `L3` | `L3_ADMITTED` | Exact `L1` manifest + in-engine consumer runtime computes HMAC-SHA256 signed `SHA256(final_accepted_token_ids)` post-template, post-special-tokens, and post-truncation (`adapter.InEngineVerifyingConsumer`) | Advances to `ADMITTED` (all 6 formal receipt properties) |
| `L4` | `L4_CONTEXT_PRESENT` | `VerifyContextMembershipForTurn` proves verbatim span survival in Turn `t`'s post-addition, post-truncation window + active revision & epoch in `factlog` | Eligible for multi-turn omission; otherwise re-supplied in full |

```text
+-------------------+     AsOf(v, s, scope)     +-------------------------------------------+
|      factlog      | ------------------------> |                   index                   |
| Authoritative WAL |                           | Exact Interval StatsCache + BinaryFuse8   |
| Bi-Temporal MVCC  |                           | Hybrid Postings + BMW BM25F + 1b RaBitQ   |
+-------------------+                           +-------------------------------------------+
          |                                                           |
          | Cross-Scope Exception Governance                          v
          |                                     +-------------------------------------------+
          |                                     |             planner & render              |
          |                                     | Iterative Dinkelbach JCA Prefix Ordering  |
          |                                     | Dependency & Exception-Closed Subset      |
          |                                     +-------------------------------------------+
          |                                                           |
          v                                                           v
+-------------------+   L0..L4 Attestations     +-------------------------------------------+
|      receipt      | <------------------------ |                  adapter                  |
| 6 Formal Invars   |                           | InEngineVerifyingConsumer (L3_ADMITTED)   |
| L4 Turn Verifier  |                           | LlamaCppStandardAdapter   (L2 Capped)     |
+-------------------+                           +-------------------------------------------+
```

### 2. Formal Guarantees & Explicit Non-Guarantees

#### What `uketori` Guarantees

- Authoritative Single-Writer Log (`factlog`): All mutations are serialized through an OS-kernel-managed cross-process exclusive lock (`flock` on Linux/macOS, `LockFileEx` on Windows; `CGO_ENABLED=0` with inode identity verification so abrupt `SIGKILL` crashes auto-release locks without stale-lockfile deadlocks) and a binary/JSONL-framed write-ahead log (`BEGIN(seq, prev_hash)` -> length-prefixed CRC32-checked records -> `END(seq, records_digest)`) flushed via `Sync()` before acknowledgment. Recovery truncates only an uncommitted trailing transaction after the final committed `END` record and fails closed (`ErrCorruptWAL`) on any mid-log checksum, sequence, hash-chain, or frame-length violation.
- Bi-Temporal Reproducibility & Current ACL Enforcement: Every revision occupies half-open valid time `[v0, v1)` and system sequence `[s0, s1)`. Historical `AsOf` queries remain immutable across backdated corrections while strictly enforcing current permission epochs and legal `(scope, fact_id)` `PurgeFact` redactions (`StatusRedacted` without poisoning future distinct `fact_id` writes on the same slot). Cross-scope mandatory exceptions default to `CrossScopeWithholdBase`, withholding incomplete public base rules from unprivileged callers without leaking error hints about restricted exceptions.
- Transition-Free Scoped Statistical & Filter Isolation (`index`): Frozen segments and Binary Fuse 8 filters are partitioned per `Scope`, and `SnapshotStatsCache` keys visibility bitmaps and scoped statistics (`N`, `df`, `avglen`) by the exact scope-restricted transition-free valid-time interval `[prev_boundary, next_boundary)` derived from committed `{v0, v1}` endpoints (never arbitrary clock buckets). Out-of-scope facts never influence `df`, BM25F scores, or filter/interval diagnostics. Adaptive Binary Fuse 8 break-even (`MinFilterVocab = 4096`) bypasses filter construction on small segments, while `SemanticCandidateProvider` (recall) and `LateRescorer` (verifying `RevisionDigest` and `ModelVersion`) activate only when lexical confidence falls below threshold.
- Dependency-Closed & Atomic Rendering (`render`): `Polarity`, `Unit`, `Exception`, and `Provenance` are bound inseparably to `Value`. `SelectAndRender` maximizes `Coverage(S) - alpha*Redundancy(S) - beta*Energy(S)` subject to separate `EvidenceBudget` and `TotalPromptBudget` (`--max-total-context`) limits via full-string retokenization, never emitting a base rule without its active visible exceptions and qualifying conditions. Optional HTTP tokenizers and observers enforce strict loopback-only SSRF and redirect guards.
- Six Formal Receipt Properties, Two-Store Crash Reconciliation & Multi-Turn `L4` Safety (`receipt`): Enforces Soundness, non-vacuous Completeness, Idempotency, Isolation, CRC32 Receipt-Journal Crash Recovery (with non-mutating `OpenStoreReadOnly` for `verify`/`inspect` and deterministic `ReconcileWithFactLog` / `uketori reconcile` under canonical `wal -> receipt` lock ordering to heal interrupted epoch/purge/rollback transitions), and Live Pre-Dispatch / Pre-Admit Permission & `PurgeFact` Re-Checks. Offline `L0_ESTIMATED` manifests and unattested ACKs never promote to `L3_ADMITTED`. Multi-turn `VerifyContextMembershipForTurn` fails closed when `factlog` is absent, verifies full `PayloadSHA256`, `CompleteTokenDigest`, and canonical escaped atomic spans (`Prose` / `FactDSL` / `TSV`), promotes required non-`L4` turn facts to `Mandatory` under finite budgets, and re-supplies facts evicted by Turn `t` sliding-window overflow, history summarization, session fork, model/template switch, or fact revision.
- Iterative Dinkelbach Cost-Quality Optimization (`planner`): Solves fractional `Joules per Correct Answer` (`E / q`) via iterative Dinkelbach convergence subject to precedence constraints and Lost-in-the-Middle edge placement, paired with aggregate `ComputeJCA` (`+Inf` at zero correct answers) and session-stratified paired bootstrap confidence intervals.

#### What `uketori` Explicitly Does Not Guarantee

- World Truth or Model Comprehension: Ledger consistency and `L3`/`L4` token proof do not guarantee external factual truth, deterministic GPU floating-point logits, or hallucination-free model generation.
- Timing Side-Channel Immunity: Pre-ranking `AsOf` isolation prevents score and IDF statistical leakage, not wall-clock or microarchitectural timing side-channels.
- Whole-Tail Rollback Without External Anchoring: Internal hash chains detect mid-log tampering; detecting truncation of complete trailing transactions requires comparing `HeadAnchorDigest()` against an external anchor.
- Power-Loss Hardware Atomicity Across Unverified Filesystems: Physical power-cut durability of directory entries and drive write caches depends on the host OS, filesystem, and storage controller; network-shared filesystems are unsupported.

### 3. Domain-Separated Digest Hierarchy

`uketori` uses length-prefixed, fixed-order little-endian canonical binary framing (distinct from RFC 8785 lexical JSON canonicalization) to compute domain-separated SHA-256 digests.

| Digest | Domain Tag | Bound Inputs | Purpose |
| :--- | :--- | :--- | :--- |
| `RawDigest` | `uketori:raw:v1` | Raw source excerpt, provenance URI/revision, byte span | Detects any raw source or citation-offset change |
| `CanonicalFactDigest` | `uketori:fact:v1` | Operation, `fact_id`, entity, attribute, value, decimal, unit, polarity, exception, `depends_on_revs`, `mandatory_exception_of_fact` | Identifies semantic claim equivalence across whitespace shifts |
| `ScopedBundleDigest` | `uketori:bundle:v1` | `CanonicalFactDigest`, `RawDigest`, scope, permission epoch, authority, priority, cross-scope exception links, valid interval | Immutable revision address (`RevisionDigest`) |
| `CompleteTokenDigest` | `uketori:tokens:v1` | `tokenizer_id`, token count, exact final 32-bit token ID sequence | Verifies `L3_ADMITTED` in-engine prompt token sequence |
| `HeadAnchorDigest` | `uketori:head-anchor:v1` | `current_seq`, `current_tx_hash` | Detects whole-tail WAL rollback against an external anchor |

### 4. CLI Usage & Verification

#### Build & Test (Go 1.26+, Zero External Dependencies)

```bash
CGO_ENABLED=0 go vet ./...
CGO_ENABLED=0 go test -v -count=1 ./...
CGO_ENABLED=0 go build ./cmd/uketori
```

#### End-to-End Lifecycle (`ingest` -> `asof` -> `search` -> `prepare` -> `admit` -> `verify`)

```bash
# 1. Ingest authoritative bi-temporal facts via stdin JSONL
cat << 'EOF' | ./uketori ingest --store ./demo_store --input - --client-event-id batch-001
{"fact_id":"slo-lat","op":"assert","entity":"edge_gateway","attribute":"p99_latency","value":"11.0","unit":"ms","polarity":"affirmative","exception":"excludes before 09:00","provenance_uri":"doc://slo/2026","provenance_rev":"v1","byte_span":[0,48],"scope":"tenant:prod","valid_from":0,"valid_to":100}
{"fact_id":"slo-err","op":"assert","entity":"edge_gateway","attribute":"error_budget","value":"0.05","unit":"%","polarity":"negative","exception":"never exceed during steady state","provenance_uri":"doc://slo/2026","provenance_rev":"v1","byte_span":[49,96],"scope":"tenant:prod","valid_from":0,"valid_to":100}
EOF

# 2. Bi-temporal MVCC point query at valid_at=25
./uketori asof --store ./demo_store --valid-at 25 --scope tenant:prod

# 3. Pre-filtered multi-field BM25F search (Exact Interval StatsCache + Hybrid Postings + Block-Max WAND)
./uketori search --store ./demo_store --query "p99_latency ms" --valid-at 25 --scope tenant:prod --top-k 5

# 4. Adaptive header-amortized rendering across prose, fact_dsl, and tsv
./uketori render --store ./demo_store --valid-at 25 --scope tenant:prod --format adaptive --budget 256

# 5. Prepare a Two-Phase Delivery FinalManifest (state = PREPARED, 0 facts marked admitted)
./uketori prepare --store ./demo_store --request-id req-001 --attempt 1 --valid-at 25 --scope tenant:prod --budget 512

# 6. Record delivery receipt:
# 6a. Unattested CLI confirmation caps at UNVERIFIED_SENT (Assurance L2 = 2, 0 facts marked admitted)
./uketori admit --store ./demo_store --request-id req-001 --attempt 1 \
  --accepted-token-digest <COMPLETE_TOKEN_DIGEST>

# 6b. In-engine HMAC-attested confirmation on an exact L1 manifest advances to ADMITTED (Assurance L3 = 3)
# ./uketori admit --store ./demo_store --request-id req-l1 --attempt 1 \
#   --attestation-file ./consumer_attestation.json --consumer-key-hex <32_BYTE_HMAC_KEY_HEX> --require-l3

# 7. Inspect store metadata, reconcile any interrupted WAL/receipt transition, verify journals, and check version
./uketori inspect --store ./demo_store --request-id req-001
./uketori reconcile --store ./demo_store
./uketori verify --store ./demo_store
./uketori version
```

### 5. Deterministic Falsification Benchmarks (8 Suites)

Run `./uketori bench` (or `go test -v ./bench`) to execute all eight deterministic falsification suites against neutral buggy reference baselines.

```bash
./uketori bench
```

| Benchmark Suite | Invariant Tested | `uketori` Result | Comparative Baseline Result |
| :--- | :--- | :--- | :--- |
| 1. Bi-Temporal 55-Cell Gold Matrix | `v=0..10 x s=0..4` interval splitting, backdated correction, retraction, re-assertion, multi-authority conflict | `0` / 55 mismatches (`StatusConflict` preserved) | `latest_only_temporal_baseline`: 16 / 55 mismatches |
| 2. Delivery Receipt Mutation Matrix | 240 states (`0..160` budgets, `64` vs `160` notice truncation, lost/duplicate ACK, revoked epoch, unverified `L2` consumer) + equal-length token mutation `[101,205,999,442]` | `0` / 240 phantom violations, non-empty Completeness verified, equal-length mutation rejected | `early_commit_ledger_baseline`: 236 / 240 violations |
| 3. Same-ID Update & Epoch Rotation | 12 updates on identical `fact_id`, historical `asof` replay, live permission-epoch revocation | `0` stale reads, `0` historical mismatches, `0` revoked admissions | `stale_corpus_dict_baseline`: 11 / 12 stale reads |
| 4. Accelerated Index vs Brute-Force | 1,065 revisions (`>=4,096` segment vocab), Elias-Fano 1,022-subset oracle, Block-Max WAND dynamic bounds, single-tenant isolation check | `0` top-k score/rank discrepancies, `0` scope leaks, `0` filter false negatives, `<1%` FPR | 100% parity with exhaustive `BruteForceSearch` |
| 5. Adaptive Renderer 11-Budget Suite | All 11 budgets (`0..8192, Full`) & header-amortized crossover via full-string retokenization | `0` budget overruns, `0` broken atomic groups, `prose` (`n=1`) -> `fact_dsl` (`n=3`) -> `tsv` (`n=20`) | Fixed single-format baselines waste header or row tokens |
| 6. Multi-Turn `L4` Context Membership | Positive `L4_CONTEXT_PRESENT` survival + post-addition Turn `t` window overflow, history summarization drop, and fact revision | `0` / 4 violations (valid `L4` omission + 3 drops re-supplied in full) | `past_admission_omission_baseline`: 3 / 3 drop violations |
| 7. Dependency-Closed Subset Selection | `{A=30, B=25 synonym, C=40 exception to A, D=15 condition of C, E=20}` at `budget=85` + non-additive BPE merges | Selects `{A, C, D}` (`85` tok, `0` missing exceptions) | `naive_topk_baseline`: selects `{A, B, E}` (misses exception `C`) |
| 8. BinaryFuse8 Break-Even (`1k/10k/100k`) | `(1-pi)(1-f)C_lookup > C_filter + C_build/Q` policy + session-stratified paired bootstrap CI | Bypasses `1k`, engages `10k` & `100k` (`<1%` FPR), bootstrap CI verified | Unconditional small-segment filter builds waste latency |

### 6. License

Released under the [MIT License](LICENSE). Copyright (c) 2026 RNA4219.

---

## 日本語ドキュメント

Go 1.26 標準ライブラリのみ（外部依存ゼロ、`CGO_ENABLED=0`）で動作する、Bi-Temporal Fact→Prompt 変換、依存・例外関係を満たす根拠集合選択、および2段階送達確認（`L0..L4` 保証階層）エンジンです。

### 1. 6つの独立した事象と5段階の保証階層（`L0..L4`）

言語モデル向けのコンテキスト組み立て基盤では、次の6つの異なる事象を厳密に区別する必要があります。

1. 検索候補への選出（Retrieved）：検索エンジンが文書や事実を上位候補に含めた状態。
2. 送信（Dispatched）：HTTPソケットやプロセス間通信へバイト列を書き出した状態。
3. 最終入力への採用（`L3_ADMITTED`）：チャットテンプレート、特殊トークン、サーバー側切り詰めをすべて適用した後の最終トークンID配列に対し、推論エンジン内部で `SHA256(final_accepted_token_ids)` が一致検証された状態。
4. 現ターン論理コンテキスト内の生存（`L4_CONTEXT_PRESENT`）：過去に採用された原子事実スパンが、ターン `t` の新規入力追加およびスライディングウィンドウ切り詰め後においても要約や欠落なく全文保持され、かつ権限エポックと最新リビジョンが有効である状態。
5. 物理KVの再利用（Physically Reused）：推論ワーカーが既存のKVキャッシュブロックを再利用し、prefill再計算を省略した状態。
6. 正確な回答（Answered Accurately）：モデルが根拠を正しく参照し、事実と整合する出力を生成した状態。

標準HTTPの `llama.cpp`（`/completion` の `timings.prompt_n + timings.cache_n`）や未署名のCLI自己申告はトークン列の推論内部到達を証明できず、同一長のトークン置換（例として `[101, 205, 308, 442]` と `[101, 205, 999, 442]`）も区別できません。そのため `LlamaCppStandardAdapter` および未署名 `admit` は保証レベルを `L2_TIMINGS_OBSERVED`（`UNVERIFIED_SENT`、送達確定数 `0`）に制限し、厳密な `L1` マニフェストに対して推論ランタイム内部で最終トークン配列ダイジェストを算出しHMAC-SHA256署名した `InEngineVerifyingConsumer` のみが `L3_ADMITTED` を発行します。また、過去のターンで `ADMITTED` になった履歴単独では根拠の省略を許可せず、ターン `t` 追加後の最終ウィンドウに対する `L4_CONTEXT_PRESENT` 証明が成立しない限り、原子事実グループ全体を再供給します。

### 2. パッケージ構成と主な機能

- `factlog`：OSカーネル管理のプロセス間排他ロック（Linux/macOSの `flock`、Windowsの `LockFileEx`、`CGO_ENABLED=0` かつinode一致検証つきで `SIGKILL` 異常終了時もロックファイル残留デッドロックを起こさず自動解放）、`BEGIN(seq, prev_hash)` からCRC32検証レコード、`END(seq, records_digest)`、`Sync()` までを備えた追記専用WAL、冪等キー検証、`(entity, attribute, scope)` 単位のCAS、および `[v0, v1)` × `[s0, s1)` のBi-Temporal MVCCを提供します。過去時点の `AsOf` 照会に対しても現在の権限エポックと `(scope, fact_id)` 単位の削除（`PurgeFact` による `StatusRedacted`、同一スロットへの後続別ID書き込みは阻害しない）を強制し、スコープをまたぐ必須例外は既定の `CrossScopeWithholdBase` によって存在秘匿のまま未承認公開を抑止します。末尾トランザクション全体のロールバック検知には外部アンカーとの照合用 `HeadAnchorDigest()` を提供します。
- `index`：スコープ別に分離された不変セグメントとBinary Fuse 8フィルタ、閲覧許可スコープ内の `{v0, v1}` 境界のみから遷移ゼロ区間 `[prev_boundary, next_boundary)` を厳密に導出する `SnapshotStatsCache`、語彙数4,096未満の小セグメントでフィルタ構築を自動迂回する適応型Binary Fuse 8、ハイブリッド転置リスト（インライン配列、Elias–Fano、密ビットセット）、128文書ブロック単位の厳密な最小フィールド長に基づくBlock-Max WAND / MaxScore動的枝刈り、および低語彙信頼度時にのみ候補注入（`SemanticCandidateProvider`）とリビジョン・モデルバージョン照合つき再採点（`LateRescorer` / 1-bit非対称RaBitQ）を起動する2段構成を実装しています。
- `render`：極性、単位、例外条件、出典範囲を値と不可分な `AtomicFactGroup` として扱い、CLIおよびライブラリの双方で `SelectAndRender` によって冗長性を抑えつつ基本規則と有効な例外・条件の一括包含条件（`Closure(S) ⊆ S`）を全文再トークン化と `EvidenceBudget` / `TotalPromptBudget`（`--max-total-context`）分離のもとで最適化します。HTTP連携時はループバック限定のSSRF・リダイレクト防止を強制します。
- `receipt` / `adapter`：健全性、非空完全性、冪等性、分離性、CRC32ジャーナル障害復旧（`verify`/`inspect` 用の非破壊 `OpenStoreReadOnly`、および正準ロック順序 `wal -> receipt` のもとで中断されたエポック回転・削除・孤立レシートを修復する `uketori reconcile` / 自動リコンサイルを含む）、送信前・採用前のライブ権限および `PurgeFact` 再検証という6つの形式特性を強制し、`PayloadSHA256`・`CompleteTokenDigest`・正規エスケープスパン完全一致および有限予算下での必須昇格を伴う多ターン会話窓での `L4_CONTEXT_PRESENT` 検証を提供します。
- `planner` / `bench`：反復Dinkelbach法による `Joules per Correct Answer` 順序最適化、正答ゼロ時に `+Inf` を返す集計 `ComputeJCA`、セッション単位の対ブートストラップ信頼区間、および全8スイートの決定論的反証ベンチマークを提供します。

### 3. 保証の範囲と非保証事項

- 保証する事項：同一のWAL権威ログ、指定時点、閲覧スコープ、設定のもとでの選択・描画・送達記録の決定論的再現性。中間ログおよび受領ジャーナル破損時のフェイルクローズ停止。スコープ外の事実が文書頻度 `df` やBM25Fスコアに一切漏洩しないこと（ただし実行時間などのタイミングサイドチャネル防止は対象外）。加速索引と総当たりBM25Fのtop-k順位および固定小数点スコアの100%一致。
- 保証しない事項：外部主張の現実世界での真偽、GPU推論出力のビット単位一致、モデルの幻覚ゼロ保証、外部アンカーなしのWAL末尾全体切り詰め検知、および未検証ファイルシステムやネットワーク共有FSにおける電源断時のOSディレクトリエントリ永続性。

### 4. ビルドとベンチマーク実行手順

```bash
CGO_ENABLED=0 go vet ./...
CGO_ENABLED=0 go test -v -count=1 ./...
CGO_ENABLED=0 go build ./cmd/uketori
./uketori version
./uketori bench
```

### 5. ライセンス

[MIT License](LICENSE) のもとで公開されています（`Copyright (c) 2026 RNA4219`）。
