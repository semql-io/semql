# Changelog

All notable changes to the `semql` packages are recorded here. The eight
packages version in lockstep. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); this file starts at 0.6.0
(0.5.0 and earlier predate it — see the git history).

## [Unreleased]

### Changed

- Bump federation artifacts to version 5 for final masked-output constants and
  compact NULL-aware predicate truth.
  Upgrade compiler and executor together and recompile stored plans.
- Bump compiled-query artifacts to version 2 so exact Decimal bindings survive
  JSON without reinterpreting host-owned dictionary parameters. Upgrade compiler
  and executor together and recompile stored version-0 or version-1 queries.
- Document existing predicate normalization/placement and physical rewrite
  premises: CNF alone does not permit movement across authorization scopes,
  outer joins or aggregation stages. Clarify returned-row authorization
  containment versus backend evaluation-order security barriers.
- Semantic comparison refuses unsupported or missing required aggregation-input
  meaning, including hidden nodes and population operations. New-versus-legacy
  artifacts without that capability are `not_established`, not inferred equal
  or different from absent metadata.

### Fixed

- Preserve exact decimal residuals across JSON round-trips and reject malformed
  codec metadata or non-integer artifact versions. Preflight every staged
  fragment version before the first database call.
- Apply field authorization consistently to dimension input aliases, retain
  canonical identity through residual dependencies, and preserve output aliases.
- Keep denied and unknown declarations indistinguishable in view, alias, rollup
  and staged-key diagnostics. Build suggestions from visible names without
  reconstructing catalog models; inactive private qualifiers remain recognizable
  without authorizing their resolution or execution.
- Preserve final measure masks and masking metadata in raw-row federation,
  including empty aggregates and custom constants, without fetching inputs
  needed only for masked outputs.
- Restore catalog base predicates and security context requirements when
  compiling a host-transformed logical plan.
- Preserve foreign-only and mixed Boolean request predicates after federated
  LEFT lookup joins and before final aggregation, including flat filters and
  NULL tests; retain residual field dependencies in both execution modes.
  Explicit multi-backend `left_joins` now refuse rather than being ignored.
- Reduce foreign federation scans with proven NULL-rejecting source-local
  conjuncts while retaining post-join residuals in both modes. NULL-accepting
  restrictions stay merge-only unless a same-source conjunct rejects absent
  rows. Required flat filters must run on their owning backend; unsafe or
  missing scope now refuses before execution, with no residual-reference waiver.
  See the rewrite-correctness migration guide for safe scoping remediation.
- Exclude incompatible ClickHouse contains/exact fractional-decimal predicates
  from foreign pushdown and its NULL-rejection proof; required scope refuses
  rather than scanning unrestricted data. Preserve integer filter precision
  with exact ClickHouse integer parameters, including integral decimal literals.
  Bound compact integral decimals before integer expansion, and preserve custom
  placeholder codecs and driver types. Unproved custom numeric pushdown remains
  merge-only; required scope refuses.
- Keep automatic semi-join planning invariant under size hints for nullable
  foreign filters; require equivalent predicates and nonmultiplying lookups.
- Preserve matching-row occurrences in federation fallbacks and COUNT's zero
  identity on empty qualifying input without changing SUM's NULL identity or
  an absent symmetric fact's NULL count. Preserve distinct dimension-only
  result projections separately from internal row bags.
- Keep foreign PostgreSQL `contains` at the merge; Unicode case matching is not
  proven equivalent across backends. Refuse protected
  predicates whose owning-backend truth is not equivalent, rather than exporting
  protected values or silently changing matching semantics.
- Lower masked NULL-test predicates without exponential synthetic CNF expansion,
  preserving absent-row and three-valued Boolean behavior.
- Validate public ungrouped row limits before federation decomposition and
  align ungrouped TimeWindow metadata with its filter-only SQL behavior.
- Preserve zoned timestamp instants through merge-key validation and async
  streaming, including distinct DST-fold instants and offset-aware duplicate
  keys; refuse ambiguous or lossy adapter values instead of guessing.
- Declare timezone-result and timezone-database runtime dependencies so
  timezone-aware federation results work without incidental development or
  operating-system timezone packages.
- Parenthesize computed Boolean operands in the shared filter emitter, retaining
  their intended truth under comparisons, membership and NULL tests.
- Preserve masked-field predicate truth without exporting protected raw
  values, project temporal residuals without bucketing, and resolve all
  merge coordinates after dependency-driven alias collisions.
- Keep generated residual/raw-row projections above physical-source unions,
  retaining declared scan columns, per-source mappings, authorization and
  owning-window pruning in both federation modes.
- Apply viewer/policy cube and field visibility (including view aliases)
  before federation's value-validating resolution.
- Prune physical sources only on the resolved owning time axis, including both
  comparison periods. Preserve view-time ordering, ranking and output names
  through logical-plan round-trips. Discover unused authorized catalog references
  without introducing joins, bindings or physical table-name alias substitution.
- Resolve native output-alias ordering against emitted coordinates, including
  accepted duplicate alias targets and dimension synonyms. Keep comparison
  projection, metadata and semantic ordering aligned; reject collisions between
  dimension aliases and generated comparison facets.
- Keep grouped federation windows with no granularity filter-only: do not add a
  timestamp output or grouping key. Independently selected timestamps keep their
  aliases and grouping; foreign windows retain their source-local population.
- Preserve sub-day and offset-equivalent DATE-window bounds without changing
  ordinary DATE predicates. DATE buckets remain zone-free calendar coordinates,
  including ClickHouse Date32 ranges and microsecond-precise window endpoints.
- Preserve owning timezone/week-start buckets in raw-row federation without
  collapsing source occurrences. Dense spines use the same bucket policy and
  half-open interval, including empty ranges and shortened DST hours.
  Unsupported multi-backend raw-row dense filling refuses before execution.
- Normalize previous-period bounds as instants before arithmetic; refuse
  unrepresentable intervals without disclosing or clipping endpoint values.
- Bind offset-free PostgreSQL/DuckDB timestamp windows as UTC and ClickHouse
  windows as exact UTC microseconds. Keep uncertain-precision source pruning
  conservative; refuse lossy SemQL-owned normalization.
- Require an explicit bucket timezone for clock-dependent built-in timestamp
  spines; keep DATE/calendar, BigQuery UTC and custom-strategy contracts separate.
  Decline PostgreSQL/DuckDB timestamp-window rollups without clock-alignment proof.
- Materialize and stream unzoned ClickHouse DateTime64 civil coordinates and
  Date32 dates losslessly; refuse unsupported precision or timezone erasure.
- Preserve literal output aliases through federated ordering, HAVING and
  semantic evidence, including qualified-looking and explicit time labels.
  Resolve cohort view keys and metrics by their owning declarations without
  changing public labels. Ungrouped time filters do not claim bucketed results.
- Refuse cross-source equality on masked keys instead of changing membership or
  exporting protected identities. Keep hidden and missing staged view keys
  indistinguishable, including requests with two invalid keys.
- Preserve duplicate-bearing fragment inputs and AVG results when catalog names
  overlap generated state names. Fall back to base tables when time-rollup
  bucket coverage, clock alignment or boundary precision is unproven.
- Preserve empty semi-join scalar identities, HAVING and pagination instead of
  returning no rows unconditionally. Keep public empty membership lists invalid.
- Preserve native masked aggregate cardinality on empty and populated input;
  mask every supported comparison facet and retain selected masks during filling.
- Match comparison groups before masking their public dimension values, avoiding
  cross-products between groups with identical displayed masks. Keep HAVING
  bindings aligned with emitted metrics and semantic analysis.
- Resolve symmetric bridge-field synonyms to canonical fragment coordinates
  while retaining requested output aliases; reuse an already-selected bridge key.
- Regroup native symmetric SUM/COUNT states at the requested bridge grain,
  including one global result without dimensions. Preserve absent-fact NULLs,
  apply final masks after grouping and rank/limit the regrouped results.
- Keep view declarations separate from output labels through logical-plan
  round-trips. Prevent synonyms from bypassing masks or canonical precedence,
  and reject aliases targeting unselected same-named fields. Recompile stored
  logical view plans from the original query and trusted catalog/views.
- Preserve mapped schemas when every physical partition is pruned and render
  multi-source unions as valid subqueries.
- Resolve PostgreSQL DB-API physical types through the driver's registry,
  preserving BIGINT width, `name` text, the full unsigned OID range and
  empty/all-NULL fragment schemas at merge.
- Project raw dependencies rather than aggregate aliases or `* AS measure`
  through physical-source unions; preserve original COUNT input/NULL semantics
  when describing stored rollup counts.
- Preserve COUNT's zero identity for empty stored-state reaggregation, and
  avoid applying catalog measure FILTER again to already-filtered rollup states.

### Added

- Real-backend original-tree/CNF execution coverage with independent bag and
  membership oracles for duplicates, NULLs, LEFT JOIN placement and viewer scope.
- Aggregate owning-source locality and explicit row-occurrence, distinct-value,
  duplicate-insensitive or operand-defined weighting in compiled analysis,
  including hidden operands. Output grain remains separate from input identity.
- Measure-local filtered populations and explicit observed-fact unions of
  independently filtered, authorized symmetric inputs. Catalog SQL remains
  opaque; source locality/weighting remain independent of physical derivation.
- Record actual population join kinds, distinguishing native INNER membership
  from federated lookup LEFT membership, including unmatched/scoped-out lookups.
  Symmetric lineage retains supported bridge-declared join directions.
- Independent native-backend aggregation oracles for unequal join repetition,
  equal-valued distinct entities, absent/NULL/empty populations and skewed
  sum/non-NULL-count average recomposition; public artifact compatibility and
  graph-integrity coverage. See `docs/migrations/rewrite-correctness.md`.
- Bounded deterministic native DuckDB/PostgreSQL/ClickHouse metamorphic cases:
  independent three-valued membership, complete original/CNF bags and actual
  TRUE/FALSE/UNKNOWN UNION ALL reconstruction; SUM/non-NULL-COUNT mean states
  include fixed empty, all-NULL, uneven, duplicate and unauthorized witnesses.
  Explicit per-backend limits remain 32 generated predicates, 16 generated
  state cases, depth three and 24 rows under every Hypothesis profile; this
  does not establish arbitrary SQL equivalence or order/limit rewrites.
- Optional versioned metric-contract registries round-trip with catalogs and
  validate canonical field references without changing ordinary compilation.
- Pure `check_semantics` and `Catalog.check_semantics` distinguish structural
  validity, declared constraints, partial intent alignment and lowering support.
  Mandatory unproved obligations fail closed; independently confirmed intent
  remains host-owned, and construction advice never rewrites queries.
- Composite source grain/FD declarations support conditional finite-closure
  proofs. Serializable check annotations reference existing analysis node IDs;
  catalog assumptions remain separate from unverified runtime data quality.
- Existing federation mean lowering carries sufficient SUM/non-NULL COUNT state
  through fragment and merge construction, retaining filters and NULL semantics.
- An executable metric-contract demo covers six analytical counterexamples.

## [0.14.0] - 2026-10-23

### Added

- Single-hop `CohortQuery` specifications and `compile_cohort_query` select a
  bounded unique-member relation, retain selection-time attributes, and compile
  independently authorized named measurements and NULL-preserving comparisons.
- `semql_engine.run_cohort` validates membership before dependent I/O, binds exact
  composite identities, preserves missing members and child column metadata, and
  exposes row-match presence/coverage plus stage provenance. Execution is staged
  for same- and cross-backend queries; no snapshot or finalized-metric rollup is
  implied.
- JSON-safe `DecimalLiteral` filter values preserve exact decimal member keys
  without converting them to floating point.
- Opt-in cohort generation contracts reuse TOOL/STRICT nested-query profiles.
  The default `PlannerResponse` remains unchanged.

## [0.13.0] - 2026-10-23

### Added

- The planner's default structured response is `PlannerResponse` with four
  outcomes: a nonempty plan, typed context requests, user clarification, or
  bounded cannot-plan diagnostics. Query repair now returns that same response
  contract instead of treating an empty `QueryPlan` as failure.
- Partitioned ranking selects grouped results after aggregation, derived
  projections, and HAVING. Exact-N uses deterministic group-key tie breakers;
  include-ties selects all rows at the Nth score boundary.
- Profiled generation contracts pair decoder schemas with matching prompt
  guidance and report schema removals or weakened constraints. Host-owned,
  correlated continuation accepts only confirmed typed decisions and reapplies
  current authorization before compiling.

### Changed

- Canonical semantic query inputs now reject unknown fields. `QueryPlan` is
  immutable and extra-forbid; planner failure/context states belong in the
  `PlannerResponse` outcome protocol.
- Lookup outcomes distinguish authoritative misses, unavailable sources,
  ambiguity, and fuzzy suggestions; candidate truncation no longer implies a
  unique resolution.
- Partitioned ranking defaults nulls to last and runs before final global caps.
  Comparison, dense-time fill, and multi-backend federation remain unsupported;
  semantic SQL parsing does not round-trip ranking.

### Fixed

- Ranking resolves view-qualified measure/time references and final ordering
  against grouped outputs, including dimension synonyms and output aliases.
- Continuation accepts canonical generated-output references without treating
  them as catalog fields, and rejects conflicting duplicate context results.
- Lookup certainty counts distinct canonical keys rather than duplicate values.
- Profiled LangChain tools export complete schemas and validate supplied fields
  before default expansion; saved-query tools bind their own query. Repair
  examples preserve omitted fields, and exported saved-query schemas are isolated.

## [0.12.0] - 2026-10-23

### Fixed

- Query specs now recursively freeze their collections, including filters,
  Boolean children, derived operands, aliases, and saved-query roles. Validated
  copies reject invalid query shapes instead of bypassing model invariants.
- `compile_plan` restores projection roles and masking policy from the trusted
  catalog before authorization and emission, so forged field policy cannot
  expose raw values while reporting masked metadata. Physical optimizer
  expressions, source rewrites, and aliases remain supported.

### Changed

- Query/spec collection attributes are read-only `Sequence`/`Mapping` values.
  List/dict constructor inputs and serialized arrays/objects remain supported;
  use validated `model_copy(update=...)` or query rewrites instead of in-place
  mutation. All eight packages advance together to `0.12.0`.

## [0.11.1] - 2026-10-23

### Fixed

- Semantic SQL parsing preserves nested AND/OR grouping and compound NOT
  instead of flattening or silently discarding predicates (#13).
- Compiled Boolean predicates preserve SQL precedence through normalization,
  direct plan emission, policy-isolation predicates, and null-safe comparison
  helpers (#14).
- AND-composing tenant isolation with an OR-based `security_sql` or ScopeFn
  policy now groups the policy correctly, preventing rows from other tenants
  from satisfying its disjunctive branch.
- Unknown references inside Boolean trees and unsupported predicate operands
  now produce parse diagnostics. HAVING rejects unrepresentable Boolean
  structure; BETWEEN extraction cannot discard or relocate windows.
- Semantic SQL rejects LIKE/NOT LIKE instead of treating SQL patterns as
  escaped, case-insensitive substring filters. `query_to_sql` likewise rejects
  `contains`; use `SemanticQuery` directly for that operator. The parser prompt
  and SQL grammar documentation describe the supported boundary.

## [0.11.0] - 2026-10-04

### Added

- Deterministic adaptive query-generator prompts select relevant authorized
  cubes, compose fenced conversation/reference context, and incorporate safe
  diagnostic repair guidance. The host retains model, retry, validation,
  execution, and external-reference authorization ownership; complete-prompt
  budget fit is reported explicitly.
- Separate model-facing query-repair and prompt-improvement hatches preserve
  fenced original prompts, failed outputs, and safe diagnostics. Query repair
  requests `QueryPlan`; prompt improvement requests bounded `PromptAugmentation`
  proposals, accepted only through viewer-aware compilation and selected-scope
  checks. The host owns model calls and approval; full-prompt budgets remain explicit.

### Fixed

- JWKS document expiry now invalidates parsed signing keys too, including
  caching-disabled verification, key removal/replacement, and refresh failures.
- Prompt and provider-tool discovery honor dynamic catalog policies. Reusable
  descriptions exclude viewer-specific fields and policy-dependent cubes even
  when first rendered without a viewer; authorized overlays take precedence.
- Structural prompt-budget trimming preserves protected cube fields.
- Dense time fill retains the final intersecting bucket and complete derived
  projections, aliases, and schema. Comparison joins preserve NULL group
  identity, and completed-output filters execute before final ordering/limits.
- Catalog reconstruction retains runtime overrides; wire round-trips preserve
  entity write declarations and mutation/list admission limits.
- Frozen catalog/identity collections now prevent nested mutation and input
  aliasing. Validated copies retain value semantics; unsupported mutable value
  graphs are deliberately unhashable rather than producing unstable keys.
- Engine adapters carry physical column schema through numeric merges,
  including decimal precision/scale and empty/all-NULL fragments. Ambiguous or
  unsupported schemas fail explicitly instead of silently becoming text.
- Async fragment failures cancel and drain sibling work; acquired adapter row
  iterators close on exhaustion, errors, and explicit early stream closure.
- Cached mutable cells are isolated on insertion and retrieval; unsupported
  opaque values are not cached, without adding cache-only copies to uncached runs.

See [the migration guide](docs/migrations/core-library-defect-repairs.md) for
immutable collection APIs, catalog spec schema 2, backend strategies, and adapter
schema/resource ownership contracts.

## [0.9.0] - 2026-10-02

### Added

- Trusted additive instructions on prompt builders and catalog conveniences,
  query-aware retrieval for the Query Generator, and authorized current-query
  context for runnable drilldown suggestions.

### Changed

- Prompt role contracts now track current `SemanticQuery` capabilities and
  typed outputs. Presenter and drilldown guidance preserves evidence, units,
  null semantics, authorization, and untrusted-data boundaries.
- `PromptBudget` honors `protected_cubes` and surfaces an explicit
  `fits`/`token_count`/`count_source` summary. Untrimmable content, including
  at a zero budget, remains intact and reports inability to fit rather than
  becoming an empty prompt. The existing `apply_budget` helper now forwards
  the same options.
- Field-description trimming uses a Markdown line regex; cube headers are
  detected via the rendered dialect label, and protected cubes are never
  removed.

## [0.8.0] - 2026-10-02

### Added

- Artifact-local semantic analysis on compiled and federated artifacts, with
  typed logical lineage, result population/grain, binding dependencies, time
  policies, declared assumptions, and separate physical recipes.
- `compare_analysis` for structured expression/result comparison with
  `equivalent`, `different`, and `not_established` outcomes. Host-supplied catalog
  namespace/revision and private context attestations govern equivalence;
  local ID strings are not persistent metric identities.
- Executable binding manifests and version checks before cache/adapter access,
  exact output correspondence, and materialized one-side merge-key validation.
  Runtime analysis follows the current artifact through sync/async execution,
  iterators, and synchronous cache hits.
- Safe public diagnostic rendering, separate from lossless sensitive internal
  error payloads. Typed execution failures remain catchable as `EngineError`.
- Opt-in Testcontainers provisioning for PostgreSQL/ClickHouse conformance via
  `just test-conformance`, also enabled in the full-suite CI job.

### Changed

- Symmetric federation now uses observed qualifying facts. Dimension-only
  entities absent from every fact are excluded; one-sided and present-all-null
  facts retain membership.
- `enrich_all` requires semantic analysis and returns `EnrichedResult`, matching
  lookup inputs by qualified identity rather than unaliased field names.
  Original references/grain are preserved and attached fields carry provenance.
- Federated executable format is version 3. Unsupported stored executable
  versions must be recompiled. Legacy analysis is unavailable, not certified.
- Duplicate semantic projections reject; presentation may display an existing
  output more than once. Logical plans are documented as privileged
  host/optimizer inputs.

### Fixed

- Multi-backend inline-derived requests reject explicitly instead of dropping
  outputs; final federation aliases and requested output order are preserved.
- Rollups sum stored partial counts instead of counting rollup rows.
- Dense time-spine endpoints are typed for executable temporal expressions.
- Static validation shares known unsupported-shape decisions with compilation.
- Built-in MCP/logging errors no longer expose raw SQL, parameter values, or
  arbitrary exception messages through diagnostic payloads.
- Authorization-scoped result comparisons require private context evidence;
  predicate lineage remains acyclic and describes only executed filter values.
- Cache hits preserve merge-key validation evidence from the execution that
  produced the cached rows, while returning the current artifact's analysis.

## [0.7.0]

### Added

- **Federated `HAVING`.** Post-aggregation filters in the distributive
  federated compile path, with end-to-end coverage.
- **`collapse_unrequested_grain` transform.** Top-N grain collapse for
  dimensions the query didn't request.
- **`key_cast` in `sql_enricher`.** Enrich against non-text primary-key
  reference tables by casting the join key.
- **Nova-safe `SemanticQuery` schema projection.** A projected schema and
  `llm_json_schema` variant for tool-schema-constrained LLM APIs.
- **`SemanticQuery`→SQL serializer** and a SQL-path planner prompt.

### Changed

- Visualization decision correctness and output improvements.

### Fixed

- Dependency bumps: `pyjwt[crypto]` `>=2.13.0`, plus the python and actions
  dependency groups.

## [0.6.0]

### Added

- **Cross-source Auto-Planner.** Routes filter-only cross-backend filters,
  choosing between a `semi_join` and a `bridge_merge` by operator and size
  hint, with cost-based selection between the two strategies.
- **Cross-backend primitives.** A semi-join value-list primitive (filter a
  backend by a value list from another, no join) and cross-backend
  symmetric aggregation in the federated compile path.
- **Resolution stage.** Maps free-text filter phrases to canonical keys.
- `QualifiedRef` type for `cube.field` references, with `_resolve` routed
  through it; `JoinPath` type carrying ambiguity + fan-out flags.
- Cross-cube `InlineDerived` over reachable joins.
- A compile-path warnings channel.
- `SemanticQuery.tool_json_schema` and a `Bedrock Converse` root-`$ref`
  schema flattener (moved to core), for tool-schema-constrained LLM APIs.
- Field-ref codegen in the CLI.
- MCP Apps visualisation surface (beta) and a `ShapeStats` decision hook.

### Changed

- Repository moved to the `semql-io` GitHub org; project URLs now point at
  `github.com/semql-io/semql`.
- `DerivedTable.sql` now refuses a top-level `WITH`.

### Fixed

- Filter-only cross-source merge now INNER-joins at the bridge (was LEFT,
  which inflated results) — Gap C.
- `semql-mcp` now pins `semql-prompt` in lockstep (`>=0.6.0,<0.7`); the
  prior `<0.3` pin made the published `semql-mcp` unresolvable.

### Security

- Resolved 13 findings from a security audit: THREAT_MODEL restructure plus
  code fixes across the viewer-filter MCP/prompt surfaces and plan auth.
- Added an auth-containment property and bijective bind-params to the test
  suite; documented the accepted MCP tool-listing metadata disclosure.

### Testing / infra

- Tiered CI (fast PR lane / merge gate / nightly) with a per-package
  coverage ratchet; branch coverage and test-tier markers.
- DuckDB-backed metamorphic test suite; pathology guards for CNF blowup,
  deep nesting, and prompt scale; dialect-validity pinned to every backend.
- Module-boundary enforcement (`tach`) and a frozen-model discipline lint.
- `actionlint` + `zizmor` workflow linting and weekly Dependabot updates.
- OIDC Trusted Publishing release workflow (see `docs/RELEASING.md`).
