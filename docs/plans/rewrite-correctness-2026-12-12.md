# Rewrite correctness and NULL-aware execution evidence

Date: 2026-12-12
Base: origin/main at 5b57ed4
Branch: feat/rewrite-correctness
Status: PR #25 open; holistic-review reproductions and repairs authorized, engine coverage floor remains 85%.

## Accepted scope

Adopt explicit contracts for existing transformations, distinguish aggregate locality/population/weighting from output grain, add adversarial execution evidence, document the authorization guarantee precisely, and add a bounded NULL-aware metamorphic suite. The first complete slice is predicate normalization and movement. Use implementation subagents serially, review each slice, verify it and commit before the next slice. Deliver one PR. Do not merge, tag, bump versions, or release.

Preserve the original dirty checkout and all existing worktrees. Start from the latest default branch in a new isolated worktree. At the starting baseline, the metric-contract and reliable-integration PRs were open and were excluded rather than silently incorporated. PR #23 merged while this work was in progress; its new default-branch state is integrated explicitly before publication.

## Meaning and constraints

- Output grain describes one result row; aggregate locality describes the source entities/rows contributing to a measure; population describes which members qualify; weighting describes how contributions count. Distinct values are not distinct entities.
- Catalog primary-key/cardinality declarations remain trusted premises, not runtime uniqueness evidence. Do not add mandatory database probes to the pure compiler.
- Preserve result bags, NULL/empty-input behavior, applicable errors, output meaning, and authorization through transformations. Do not promise evaluation-order/error equivalence for arbitrary volatile or unsafe catalog SQL.
- Cube-local authorization predicates constrain returned rows against outer Boolean composition. Ordinary nesting is not a portable database security barrier. Backend evaluation-order protection requires deployment controls and appropriate execution roles; no new universal SQL workaround is in scope.
- Reuse existing logical plans, semantic analysis/comparison, tests, and backend provisioning. No general optimizer, rewrite registry/framework, solver dependency, new expression algebra, or new entity-local aggregate syntax.

## Serial implementation slices

### 1. Predicate contracts and adversarial execution

Document the existing CNF rules and predicate placement/fragment assignment, with explicit applicability and negative cases (especially right-side predicates around left joins). Put durable contracts next to the owning implementation; cover the other existing physical transformations' premises without adding a second convention/framework. Correct inaccurate claims that CNF shape alone permits movement. Add real execution coverage for original versus normalized predicates, independent bag/membership expectations, NULLs, duplicates, unmatched joins, and viewer scope. Fix defects exposed by these tests without broadening into a new optimizer. Clarify README authorization guarantees without weakening the existing outer-OR guarantee.

### 2. Aggregate locality, population, and weighting

Extend existing semantic descriptors only as needed to expose current executable aggregation meaning. Preserve this meaning through supported physical strategies, hidden operands, comparison/serialization, and federation. Distinguish source/entity identity from value distinctness and avoid describing entity deduplication that the compiler does not perform. Unknown semantics must not be certified equivalent; handle required-semantic/version compatibility conservatively. Keep logical meaning distinct from derivation and trusted assumptions. Add independent execution oracles for skewed fanout/weighting, repeated equal values on distinct entities, unmatched/absent population, NULLs, empty inputs, and decomposed averages. Include relevant existing rewrite premises and documentation.

### 3. Bounded NULL-aware metamorphic execution

Generate deterministic supported predicates with explicit bounds on tree depth, expression count, data size, and runtime/example count. Use the same authorized population for TRUE, FALSE, and UNKNOWN partitions, recombine bags with UNION ALL, and compare complete multisets to the original. Exercise normalization before/after via actual emitted SQL, not SQL-text equality or mocked execution. Retain independent membership/numeric oracles. Add bounded aggregate-state properties (SUM plus non-NULL COUNT for AVG), not invalid averages of averages. Exclude volatile/error-producing expressions and unsupported ordering/limit transformations explicitly. Use real DuckDB plus provisioned PostgreSQL/ClickHouse through existing conformance support; do not claim unexecuted backend coverage. Make required provisioned coverage fail closed and ensure the focused suite has an explicit CI path rather than only being collected in a skipped tier.

## Verification and review

For each slice: implementation agent does not run checks mid-flight. Parent runs the narrowest relevant execution tests and static checks after implementation; a Large reviewer checks source/contracts and evidence. Resolve actionable findings, rerun affected checks once after each fix, and commit the verified slice using selective commit tooling. Before commits run the repository's canonical just check; use real pinned PostgreSQL and ClickHouse containers when available. Public surface changes also get API-breakage comparison against the base. Finish with integrated checks, actual CLI/demo or throwaway public-API execution proof, and a final Large review. Do not suppress coverage gates or claim optional skips as passes. Record exact verification results and limitations here.

## PR publication

Keep the cleaned user intent private outside Git. Draft a short problem/benefit introduction, verify it matches the final implementation, and obtain explicit approval of that exact introduction before publication. Raise one PR with risks, assumptions, verification and remaining limitations visible and supporting implementation evidence in a details block. No merge/release authorization is implied.

## CI economy amendment

The user explicitly requested economical CI usage during implementation. Reuse the existing semql-engine coverage job to provision PostgreSQL/ClickHouse on PRs; main already runs external backends in its full-suite job. Add no runner/job/backend matrix. Bound generated examples and reuse module-scoped backend lifecycles. Batch publication into one final push/PR rather than triggering remote checks for intermediate local commits. Do not repeatedly rerun successful CI or dispatch workflows merely to inspect status.

## Aggregate implementation decisions

Current-source inspection established that `SemanticNode.source_ref` already identifies owning cubes for predicate inputs, while `grain_refs` describes grouping; aggregate nodes currently omit source locality. Extend the existing descriptor rather than introducing a second catalog registry or expression model. Use owning-source locality plus an explicit weighting descriptor, with per-measure population references where inputs differ.

Weighting must describe executable semantics: ordinary aggregates consume row occurrences (including supported join repetition); distinct aggregates consume distinct expression values, not distinct entity identities; extrema are duplicate-insensitive; ratios derive their meaning from operand aggregates. Do not relabel a joined average as a once-per-entity average or silently change its query semantics. A source primary key is a trusted identity declaration, not evidence that the execution deduplicates that source.

Measure-local filters and independently filtered symmetric fact inputs require their own population meaning. Preserve common authorized restrictions, and do not attach another fact's local filter to a measure it does not constrain. Hidden ratio operands must carry their own locality, weighting and population. Reference trusted catalog filter declarations without publishing raw SQL or request values in public analysis.

Update comparison/serialization and required-semantic compatibility together. Unknown weighting or unsupported required semantics must never become equivalent by being ignored. Legacy artifacts must not be treated as evidence for newly required properties they do not describe. Keep derivation (rollup, decomposed mean, partition or federation execution) separate from logical aggregation meaning.

The bounded representation is `SemanticNode.source_ref` for aggregate ownership plus an additive `weighting` vocabulary: `row_occurrences`, `distinct_values`, `duplicate_insensitive`, and `operand_defined`. Keep `grain_refs` for output grouping. Mark newly emitted aggregation-input semantics as required so older readers cannot ignore the added meaning. The comparator must not certify absent/unknown required aggregation inputs, including unprojected operands. This is descriptive analysis of existing supported execution, not a new user-selected aggregation mode.

Independently filtered symmetric facts also require additive `SemanticPopulation.input_population_refs`: the observed-fact result population links the union of fact populations, rather than conjoining fact-local predicates. Each aggregate references its own fact-plus-bridge restrictions. The same required capability covers this graph extension; comparison must follow local population references, validate dangling references/cycles, and normalize union inputs without depending on allocation order.

Native inner joins and the existing federated LEFT-lookup contract can admit different populations when bridge rows are absent or filtered. Retain those witnesses and describe the actual join/population meaning; do not certify equivalence from matching measure labels or compare only the matching groups. State-decomposition equivalence tests must align join semantics explicitly and still check the complete bag. Reuse existing join descriptors if population lineage needs this distinction; do not silently change federation's established lookup contract.

The selected representation is `SemanticPopulation.joins`, containing existing `SemanticJoin` descriptors and covered by `aggregation_inputs`. Record actual merge-side preservation and normalize directed relationship meaning, including bridge-declared reverse joins. Rollup analysis must retain original resolved logical fields; physical-source unions project raw expression dependencies rather than semantic measure aliases or `* AS name`.

## Bounded metamorphic design

Parenthesize the complete predicate explicitly before the test-only `IS NULL` wrapper; do not rely on an expression renderer to protect a compound AND/OR operand. A small DuckDB SQLGlot probe verified repeated named bindings through wrapped UNION ALL and a compound UNKNOWN branch. PostgreSQL/ClickHouse placeholder shapes were render-checked only; the final suite must execute those backends.

Use at most 32 deterministic generated predicate examples per backend and 16 generated aggregate-state examples, plus three fixed cases per property. Predicate depth is at most three and total fixture data never exceeds 24 rows. Include fixed NULL, duplicate and unauthorized-row witnesses independently of generated data. Keep the supported leaf vocabulary to typed, total comparisons, membership and NULL tests on small nullable integers; no division, casts, volatility, arbitrary raw SQL or order/limit transformations.

Execute original supplied trees and their CNF forms through `compile_plan`. Check their selected bags against a small independent three-valued evaluator over the fixture rows. For TLP, partition the same compiled authorized relation into TRUE, FALSE and UNKNOWN. The UNKNOWN branch is SQL `predicate IS NULL`, not `NOT (predicate OR NOT predicate)`; the latter remains UNKNOWN and does not select these rows. SQLGlot may wrap the emitted predicate in test-only partition ASTs without adding a production expression algebra. Retain bindings and backend-native placeholder rendering; do not substitute fake backends.

Check each branch's expected membership as well as UNION ALL bag reconstruction. For averages, combine SUM and non-NULL COUNT states with explicit zero-count handling, never average partial averages. Exercise empty, all-NULL and uneven partitions. Reuse existing disposable backend fixtures and bound generation independently of the larger nightly profile so CI cost cannot grow accidentally.

Keep native provider NULL semantics observable: do not alter server settings or weaken the independent three-valued membership oracle to hide a mismatch. Any confirmed backend lowering defect is repaired through the existing dialect strategy and covered by the same bounded execution witnesses.

Row-mode compiler limits must remain nonbinding for the bounded fixture; do not claim a LIMIT rewrite. Compile the predicate-free authorized reference separately so its parameter map contains no unused predicate bindings (DuckDB rejects surplus bindings). Execute SQLGlot-built UNION ALL over the three partition queries with appropriate subquery wrapping; compare complete projected row tuples, including duplicate multiplicities, not just counts or sets.

## Verification evidence

### Predicate slice

- `SEMQL_CONFORMANCE_TESTCONTAINERS=1 just check`: passed Ruff, mypy (286 files), Pyright and all structural boundaries; 3,911 tests passed, 124 skipped, one expected failure, 77 snapshots. PostgreSQL 16.14 and ClickHouse 26.8.2.7 executed through native drivers alongside DuckDB. The new skips are explicitly inapplicable DuckDB-only cells for tests requiring a genuinely foreign PostgreSQL/ClickHouse fragment, not missing provisioned services.
- Focused masked/temporal/collision/physical-source/BIGINT execution regressions: 186 passed, 92 inapplicable cells skipped.
- Public API smoke executed original and CNF plans after JSON round-trip, preserving an authorized duplicate bag; independent total 40, count 3 and average 40/3 matched.
- API comparison against origin/main: no breaking changes in the three checked packages.
- Large source review findings were repaired before commit: masked predicate truth, temporal dependencies, alias collisions, visibility ordering, physical-source schema separation and empty routing, valid fixture construction, and PostgreSQL physical-type normalization. Production source follow-ups reported no remaining actionable findings in their reviewed deltas.

Execution exposed and repaired invalid multi-source UNION SQL and PostgreSQL empty/all-NULL materialization metadata, rather than weakening or skipping those cases. The first predicate slice is verified; aggregate descriptors and the bounded generated suite remain subsequent serial slices.

### Aggregate slice

- Focused aggregation-input, safe-rendering and complete native backend conformance modules: 545 passed, 125 explicitly inapplicable cells skipped. Required PostgreSQL/ClickHouse containers and DuckDB executed; the run completed in 20.48 seconds.
- API comparison against origin/main: no breaking changes in the three checked packages.
- Follow-up partition regressions: 23 passed, including live PostgreSQL unquoted/quoted case distinctions and skewed partition means. Snowflake and opt-in SQL Server use compile-time lineage/schema binding checks only; neither is claimed as live backend evidence.
- Native oracles cover repeated equal values on distinct entities, joined row weighting versus represented/whole populations, hidden operands, independently filtered symmetric facts in both join-declaration directions, lookup-missing NULL buckets, uneven non-NULL mean states, and filtered/empty rollup COUNT identity.
- Large follow-up source review passed after repairing detected symmetric-shape reconstruction, renderer coverage, physical raw dependencies, original rollup inputs/FILTER handling, and dialect-aware identifier projection.
- Final required-backend `just check`: 4,006 passed, 130 explicitly skipped, one expected failure, 77 snapshots; Ruff, mypy (287 files), Pyright and all structural checks passed. Core branch-aware coverage rounded to 92%. This run includes the final identifier/dialect repairs.

### Required-provider preflight

With both provider variables unset, `SEMQL_CONFORMANCE_REQUIRED=1 SEMQL_CONFORMANCE_TESTCONTAINERS= uv run pytest --collect-only -q packages/semql-engine/tests/test_semantic_backend_conformance.py` exited with pytest usage status 4 and named both missing providers. The gate executes before collection; no database operation occurred. Optional local runs retain their existing skip behavior, while explicitly configured container startup failures already propagate as failures.

### Public API execution

A throwaway `uv run python` smoke executed original and CNF logical plans after JSON serialization through the public APIs against native in-memory DuckDB. Both retained the independently expected authorized duplicate bag while excluding other owners, tenants and inactive rows. Aggregate execution returned total 40, non-NULL count 3 and mean 40/3; serialized analysis retained aggregate ownership, row-occurrence weighting, population references and equivalent result comparison under the same explicitly attested context.

### Native nullable membership probe

The implementation agent's authorized isolated probe reused the pinned ClickHouse 26.8.2.7 fixture with unchanged settings. `SELECT x, x IN (1,2), x NOT IN (1,2)` returned `[(None, None, None), (1, 1, 0), (3, 0, 1)]`. Nullable membership already matched the independent three-valued model; no speculative production repair or fixture setting change was made.

### Bounded metamorphic slice

The focused required-provider command passed all six property tests (two properties across DuckDB, PostgreSQL and ClickHouse), with 625 unrelated cases deselected, in 10.86 seconds. Generated bounds are 32 predicate cases and 16 state cases per backend, each with three fixed cases; the whole fixture is capped at 24 rows. Actual execution checks original/CNF bags, each independent three-valued membership partition, native UNION ALL reconstruction and non-NULL-count mean recombination.

### Final review repair

The final Large source review found PostgreSQL `name` and `oid` registry types were not accepted by merge materialization. A new native regression first failed with `physical_schema_unsupported` for `name`. Mapping `name` to VARCHAR and unsigned 32-bit `oid` to BIGINT then passed all four populated/empty and distributive/raw-row cases, preserving OID 4,000,000,000 through an actual PostgreSQL-to-DuckDB join. The scoped source follow-up passed with no remaining actionable findings; the bounded oracles, required-provider guard and CI wiring also had no actionable review findings.

### Final slice verification before base integration

- Required native `just check`: 4,016 passed, 130 explicit skips, one expected failure, 77 snapshots; Ruff, mypy (287 files), Pyright and structural checks passed.
- Exact engine coverage-job command with required native providers: 787 passed, 126 explicit skips; branch-aware coverage 85.10%, above the unchanged 83% floor.
- API comparison against the starting default-branch revision (5b57ed4) passed for all three checked packages. All slice reviews and final source follow-ups passed after repairs.

### Default-branch advancement

The live pre-publication check found PR #23 merged and main at `9736f5ebd3a3ab6766b2545e78cf1f057b899f4f`; no PR exists for this feature branch. Preserve the three verified implementation commits, integrate the newly merged default branch without rewriting or discarding user work, and verify compatibility before the single push/PR. This updates the base, not the accepted feature scope.

### Main compatibility integration

The newly merged metric checker now shares the comparison reader's known-semantic/input validation instead of merely whitelisting `aggregation_inputs`. Population evidence requires named segments across every union input, detects forbidden segments in any input, preserves fact-local checks and leaves incoherent global temporal claims unproved. The focused metric/aggregation/catalog modules passed 126 tests; the Large integration-source review passed.

The default branch also replaced AVG component-name tuples with a private sufficient-state descriptor. Alias finalization now preserves its logical component definitions separately from emitted column coordinates, and merge recipes consume those resolved coordinates. Existing native skewed-mean and alias-coordinate cases passed 26 tests with 10 explicitly inapplicable cells skipped; the scoped source follow-up passed.

### Final integrated verification

- Required-backend `just check`: 4,083 passed, 130 explicitly skipped, one expected failure and 77 snapshots; Ruff, mypy (294 files), Pyright and structural boundaries passed. Core branch-aware coverage rounded to 92%.
- Exact engine coverage-job command with required native providers: 788 passed, 126 explicitly skipped; branch-aware coverage 85.10%, above the unchanged 83% floor.
- API comparison against integrated `origin/main` (`9736f5e`): no breaking changes in the three checked packages.
- The real `demos/metric_contracts_demo.py` completed all six independent counterexamples and the unsafe-fanout, time-axis and cohort checks. Source-stage cohort alignment correctly remains `not_established`.
- The full run includes the metric-checker integration, AVG coordinate-carrier repair and strict-typing fixes. No checks or coverage gates were disabled.

### Coverage ratchet

Raise the engine package's CI floor from 83% to 85%. Re-evaluating the retained native engine run with `uv run coverage report --fail-under=85 --precision=2` passed at 85.10%, without rerunning the tests, adding exclusions or changing the measured source set. This supersedes retaining the prior 83% floor; other package floors and the existing CI job matrix are unchanged.

The optional-provider path used by the prior main-branch coverage job passed 362 tests but skipped 552 and reached only 83.89%, correctly failing the new 85% threshold. Require the same native providers in the existing engine coverage job on every workflow trigger, not only PRs. This preserves the measured native-provider path and fail-closed preflight without adding jobs, changing tests or lowering the floor. The PR run at `19fa311473` already passed the 85% gate and all other applicable jobs; the trigger correction receives its own workflow validation.

Actionlint and zizmor both passed for the updated workflow.

## Review repairs

Address the eight inline findings on PR #25 with public-API execution regressions. Repair partition dependency resolution and logical-field mappings, including computed fields, shared inputs and segment-only columns. Restore safe foreign pushdown without losing post-join residuals or allowing null-accepting predicates to manufacture qualifying unmatched rows. Require backend-local enforcement of `required_filters`; remove the dead population lookup and distinguish configuration preflight from provider-startup failure. Implement and review serially, commit verified slices locally and update this single PR after integrated proof; retain the 85% engine floor.

### Partition repair proof

Canonical alias/identifier-context resolution is shared from `_resolve.py`. Physical table templates use validated identifier context only; dependency discovery separately recognizes inactive foreign references without expanding active joins, requiring unused context values or allocating discarded bindings. Raw-input mappings honor computed single-input fields, explicit/default shared-input mappings, segment inputs, SQL query scopes and dialect-specific identifier identity while preserving original spelling. Ambiguous or conflicting explicit declarations have typed remediation; the two-argument emitter API remains supported.

Focused partition/security/backend/scope/injection/tenancy modules passed 404 tests. Native physical-source, empty-source and skewed-mean callers passed 54 cases with 24 explicitly inapplicable cells skipped. Ruff, mypy and Pyright passed for eight affected files, and API comparison against main found no breaking changes. Large scoped reviews cleared the mapping, scope, binding and tenant-namespace repairs before commit.

### Federation repair obligations

NULL rejection alone does not establish source/merge equivalence. Cloned predicates must preserve string matching, numeric precision and computed-expression precedence as well as post-join truth. Keep incompatible clauses merge-only and exclude them from both the pushdown proof and backend required-filter enforcement. Preserve the original flat-filter guard contract and valid Boolean trees for singleton fragment predicates.

Execution regressions must cover wildcard-bearing `contains`, adjacent integers above the exact Float64 range, compound Boolean dimensions, grouped NULL predicates, actual foreign scan contents and final independent LEFT-join bags in both federation modes. Missing or unsafe required scope must refuse before adapter execution, not rely on a residual-reference waiver.

### Federation repair proof

The repaired routing retains foreign residuals and clones only compatible NULL-rejecting scalar conjunctions. Owning-backend guards use safely routed original flat filters, not residual references. Incompatible ClickHouse string/fractional-decimal or unproved custom numeric predicates remain merge-only; required scope refuses when it cannot be enforced safely. Built-in integer bindings preserve exact values, bound integral decimals before expansion and leave custom codecs untouched. Compound Boolean operands and singleton fragment WHERE representations preserve their respective SQL and model contracts.

Final local verification passed 563 focused core/compiler/security/federation/backend tests and 13 snapshots, plus 27 engine caller tests. Ruff, mypy and Pyright passed for six affected files. API comparison against `9736f5e` found no breaks in the three checked packages; the actual metric-contract demo passed its six independent counterexamples and additional checks. The required-provider preflight refused missing configuration before collection with expected exit 4. Scoped Large follow-ups cleared all reported repairs.

The final local native rerun encountered an unresponsive shared Docker API during provider setup; it did not count unavailable providers as passing or skipped. No shared-runtime restart was attempted. Publication uses the existing mandatory-native CI lane for final PostgreSQL/ClickHouse execution evidence; the PR's exact-head checks are authoritative. The engine floor remains 85%, without new CI jobs, providers, exclusions or matrix entries.

## Holistic-review repair amendment

The user authorized reproducing and fixing all eleven distinct concerns from the
whole-tree review at `45ffd4b1ea3c4970f87692d4b13036afd0128f76`, with serial
implementation agents, reviews, local commits between slices, and an update to
the same PR. The findings are source-backed hypotheses until reproduced; retain
negative evidence if a claim is disproved. Issue #24 supplies context, not approval
to implement its unrelated proposed features.

Use direct Medium implementation agents and direct Large reviewers serially:

1. Canonical field identity and confidentiality: protected dimension aliases,
   canonical/alias residual deduplication, and raw-row measure masking.
2. Predicate equivalence and planning: automatic semi-join NULL membership,
   incompatible protected predicate truth, PostgreSQL pattern escaping, and
   linear-size masked NULL-test lowering.
3. Physical sources: discovery-only inactive foreign dependencies and native
   pruning restricted to the window's actual owning cube and time axis.
4. Native symmetric aggregation: regroup safe fact states at the requested
   output grain without averaging finalized averages, changing population, or
   losing masking and empty/NULL identities.
5. Filter-only federation windows: preserve half-open bounds without adding an
   output timestamp or grouping key unless separately requested.

For each slice, reproduce the alleged consumer-visible failure before editing,
then cover the corrected behavior and directly affected callers after the last
edit. Use small deterministic fixtures and independent membership/numeric oracles.
Do not run large suites between slices. Review and commit verified slices locally;
batch the final push and use the existing CI jobs and unchanged coverage floors.

Evaluate MiniPG or a comparable Docker-free PostgreSQL provider for disposable
testing. Prefer an available native PostgreSQL 16.14 installation if it exercises
the existing DSN-backed conformance fixture without new dependencies or altered
SQL. Keep ClickHouse evidence separate; PostgreSQL alternatives do not replace it.
Do not restart shared Docker, weaken mandatory-provider checks, change backend
settings to hide semantic mismatches, or introduce new CI jobs during this repair.

The existing approved PR introduction still describes the repair intent. Keep it
unchanged; publish exact verification results and compatibility effects in the
supporting details. No merge, release, version bump, tag, or issue closure is
authorized.

### Docker-free provider evaluation

MiniPG exposes an ordinary PostgreSQL DSN and can fetch other PostgreSQL majors,
so it can feed the existing conformance fixture without SQL translation. Its
[current README](https://github.com/progrium/minipg#platforms) describes an early
hypervisor-based implementation and marks Apple Silicon execution as untested;
the website defaults to PostgreSQL 18. It was assessed, not executed here.

The workstation already has Homebrew PostgreSQL 16.14 and the official
ClickHouse 26.8.2.7 binary, matching the pinned CI versions. Separate temporary
data directories and loopback-only supervised servers provide a simpler
Docker-free alternative. Real driver queries returned PostgreSQL 16.14 and
ClickHouse 26.8.2.7. Existing `SEMQL_CONFORMANCE_POSTGRES` and
`SEMQL_CONFORMANCE_CLICKHOUSE` inputs select these providers; no dependency,
fixture substitution, backend SQL translation or CI matrix change is needed.

A direct two-row pattern probe confirmed the suspected backend distinction:
PostgreSQL's default ILIKE escape convention and DuckDB's default convention
disagree on a literal backslash pattern. The predicate slice must preserve the
chosen result contract rather than assume identical operator spelling implies
equivalent filtering. Shared Docker was not restarted.

### Masking contract clarification

A selected metric whose own declaration is masked must produce its final mask,
without fetching raw inputs solely for that masked output. Applying the mask
per raw row is not equivalent for COUNT, custom constants, or empty input.

An explicitly unmasked catalog ratio retains the native compiler's authorized
derived-output semantics, even when an operand's standalone output is masked.
Do not introduce transitive mask propagation or refuse that ratio merely because
of its operand's standalone mask. Internal operands independently needed by an
authorized derived output remain calculation inputs; they must not be reused as
the returned value of a separately selected masked metric. Test mixed selections
and preserve final output masking metadata. This distinguishes output masking
from a new confidential-computation or operand-flow policy.

### Canonical identity and masking repair proof

Public-API reproductions confirmed unauthorized dimension aliases, duplicate
canonical/synonym residual coordinates, and raw-row federation returning actual
values for selected masked SUM/COUNT/AVG/ratio outputs. Follow-up adversarial
cases exposed cross-kind authorization collisions, canonical-name redirection,
dropped fact scans, mask/output-name collisions, and consumer-version coupling.
Authorization now checks each occurrence's actual kind; canonical declarations
take precedence over synonyms. Row-presence dependencies retain fact population
and guards without retrieving values needed only for a masked output.

Federation artifact version 4 represents final masks explicitly with the
`masked` merge operation. The engine has an independent supported-version
constant; old artifacts must be recompiled and compiler/executor upgraded
together. A historical renderer rejects the new operation instead of silently
aggregating it. Default NULL masks have a materializable physical type.
Authorized unmasked ratios retain their existing derived-output semantics.

Final targeted verification after these changes: Ruff, mypy and Pyright passed
all 14 touched code/test files; 311 compiler/security/federation/engine-caller
tests passed. Native PostgreSQL/ClickHouse regressions passed 408 cases, with
204 explicitly inapplicable DuckDB cells skipped. The cases cover sync/async
execution, inline/pluggable merge, empty/grouped/ungrouped masks, custom
constants, mixed ratios, alias/canonical collisions, retained source guards,
HAVING/ORDER output coordinates and semantic lineage. Interleaved symmetric
measure selections retain request order through recipes, metadata and clauses;
mapping is by qualified identity, not a zip against fact-order outputs.
API comparison against the current default branch reported no breaking changes.

### Predicate equivalence and planning repair proof

Independent native reproductions confirmed all four defects: automatic
semi-join selection lost unmatched/NULL-key facts under small/unknown hints;
protected ClickHouse string, fractional-decimal and custom numeric predicates
used incompatible truth; PostgreSQL backslash patterns removed qualifying rows
before the merge; and widths 4/8/10 produced 16/256/1024 synthetic clauses.
A bounded width-16 subprocess exceeded its deadline before repair.

Automatic planning now shares source/merge equivalence and NULL-rejection
premises and requires nonmultiplying lookups. Incompatible protected predicates
refuse before execution without exposing raw values. Backslash patterns remain
merge-only. Original NULL tests lower to compact merge truth operations;
ordinary comparison UNKNOWN remains UNKNOWN under Boolean composition.

The coordinated artifact version is now 5, including independent executor
guards and legacy-v3/v4 rejection across execution, streaming, cohort and
semi-join paths. Query filter vocabulary and package release versions are
unchanged. Final targeted checks passed 420 compiler/caller tests, 702 native
cases with 564 explicitly inapplicable backend cells skipped, Ruff/mypy/Pyright
for 15 files and API comparison against main. The bounded 16-leaf subprocess
checks and native full-row, multiplicity, privacy, Boolean and matching oracles
all passed. Native payload-growth assertions cover the generated residual;
the separate wide-request test retains a full-artifact size/deadline guard.

A native timezone-aware result regression exposed DuckDB's missing `pytz`
runtime requirement during `fetchall`. Declare it and `tzdata` in `semql-engine`
through the package manager rather than stripping timezone information or
depending on incidental development or system timezone packages. `tzdata`
supplies the standard-library decoder's database on Windows/minimal systems.
These are narrow runtime dependencies, not new backend providers or frameworks.

Follow-up native oracles exposed fallback defects beyond the original four:
collapsing duplicate lookup occurrences changed `(SUM, COUNT, AVG)` from
`(100, 4, 25)` to `(90, 3, 30)`, and ordinary COUNT returned NULL instead of zero
over empty qualifying input. Preserve source row bags, represent ordinary
partial-count recomposition explicitly, and retain distinct dimension-only
result projections separately. Existing absent symmetric fact counts remain
NULL; do not introduce an implicit zero-fill policy.

The public ungrouped row cap is validated before federation decomposition.
Native and federated ungrouped TimeWindows retain filtering without phantom
bucket columns; internal bag-preserving fragments of grouped queries retain
their owning backend's bucket and clock. UTC-aware native fixtures exercise
this distinction.

Zoned ClickHouse timestamp materialization preserves instants, and merge-key
validation compares UTC instants rather than Python's fold-sensitive local-time
equality. Materialized execution and lazy async streaming share prepared
decoding, including ambiguity/precision refusal and cleanup/cancellation.
Both final test commands ran with `PYTHONTZPATH=''`, exercising the declared
timezone-data package instead of a system database. Large follow-up source
review cleared all predicate-slice findings after these repairs.

### Physical-source discovery and pruning repair proof

Bounded native PostgreSQL/ClickHouse reproductions confirmed discarded catalog
expressions could fail inactive-qualifier resolution, and a window on another
cube or time axis could incorrectly prune sources. Discovery now uses the
authorized source catalog without adding joins, bindings or table-template
aliases. Physical pruning is restricted to the canonical owning routing axis.

Follow-up regressions cover renamed views through direct and logical-plan
compilation, canonical analysis bindings, explicit/previous comparison periods,
and current-empty/prior-empty/both-empty routing. Ordering and ranking use
the unique projected time coordinate, preventing legal measure output aliases
from capturing the canonical axis during plan round-trips. Explicit measure
output aliases retain precedence in both ordinary and ranked final ordering;
opposing chronology/revenue fixtures cover canonical-looking and view aliases.
Independent full row-bag, total and count oracles retain the existing NULL
percentage change for a missing comparison operand.

Follow-up alias regressions retain accepted duplicate targets and input synonyms,
resolve native output coordinates by canonical field identity, keep comparison
CTE/join names canonical and reject duplicate completed comparison columns.
Comparison SQL and analysis share resolved output coordinates instead of
independently guessing alias precedence.

Final targeted checks passed 496 compiler/plan/partition/view/comparison/security
tests, with one existing expected failure, and 246 native PostgreSQL/ClickHouse
cases, with 117 explicitly inapplicable backend cells skipped. Ruff, mypy and
Pyright passed for nine affected files; API comparison against the current
default branch found no breaking changes.
Large follow-up source review cleared the physical-source, time-view and output
coordinate repairs, including the final comparison facet boundary.

### Native symmetric-grain repair proof

Independent DuckDB/PostgreSQL/ClickHouse probes reproduced repeated bridge
attributes producing multiple identity rows rather than one requested group,
and dimension-free requests returning per-identity rows rather than a global
aggregate. Native additive fact states now regroup at requested grain while
preserving each fact's authorized/filter population and missing-fact NULLs.
Masks apply at the final grouped stage; ranking, ordering and row bounds follow
that stage. Existing AVG fallback behavior is unchanged.

Follow-up witnesses cover canonical/synonym precedence, selected canonical alias
targets, literal and masked grouping, view-label/declaration separation, protected
ordering, ranking refusals and canonical authorization restoration through plan
round-trips. `ColumnRef.input_ref` retains view request spelling while field
identity remains canonical. Stored logical view plans require recompilation
from their original query and trusted catalog/views.

Expanded view-boundary witnesses reproduce six additional alias/HAVING/ranking,
stale-plan and grouping failures across DuckDB, PostgreSQL and ClickHouse.
Aliases bind the selected declaration, including alias-only view targets;
ranking and analysis share emitted coordinates. Reconstructed plans refuse
changed or unresolved view declarations before using their stored projections.
Literal view grouping preserves populated and empty groups, while malformed
alias targets retain the compiler's typed error contract. Custom backends retain
their existing expression-grouping behavior unless they opt into positional
grouping.

Additional independent witnesses cover masked comparison groups, expression
grouping with wrapped strategies, bare-view and qualified-looking HAVING aliases,
and altered same-declaration view coordinates. Comparisons retain private raw
grouping coordinates until period matching, then mask the public dimension;
two masked groups no longer cross-multiply. HAVING analysis consumes the emitted
metric binding. Inconsistent stored view coordinates refuse compilation.
Nonliteral expression grouping preserves `group_by_alias=False`; wrapped
strategies can group literals without a new required capability.

Comparison projections use separate private coordinates and canonical
Project-declaration/role bindings for public aliases, masks, metric facets,
clauses and metadata. Protected dimension values cannot substitute for metrics
with colliding labels. Order-only Aggregate transformations preserve Project
output order; incompatible declarations refuse, while legitimate physical
expression rewrites remain supported. Existing catalog-ratio comparison
controls also cover computed-kind catalog Measure plans.

Final targeted checks passed 690 compiler/plan/alias/security/analysis/backend
callers with one existing expected failure, and 1,165 native conformance cases
with 146 explicitly inapplicable cells skipped. The prior-only comparison
oracle preserves NULL percentage change for a missing current operand.
Ruff, mypy and Pyright passed for nine changed files; API comparison against
the current default branch found no breaks.

### Filter-only federation window repair proof

Initial native execution reproduced missing-column distributive failures and
timestamp-split raw-row groups for grouped windows with no granularity.
Both federation modes now keep these windows filter-only through fragments,
merge projections, public metadata and semantic analysis. Independently
selected timestamps retain their aliases and grouping, and the original
owning window still drives physical pruning.

Existing source-local foreign windows retain absent/out-of-window host facts
through LEFT lookup for both filter-only and bucketed windows. This boundary is
established by the existing fully-pruned foreign-source regression; the repair
does not invent a filter-only membership policy. Actual request predicates
continue to use post-join truth semantics and typed temporal dependencies.

Follow-up native DATE fixtures reproduced timestamp bounds being coerced to
DATE, including non-midnight upper/lower endpoints. Raw fragments now use the
ordinary TimeWindow path independently of projected dependency types. DATE
endpoints normalize to UTC before binding and use explicit timestamp comparison
coordinates, preserving offset-equivalent instants. DATE buckets use the
model's zone-free calendar contract rather than session-zoned overloads.
Ordinary DATE predicates, declared projection types/roles and global codecs
remain unchanged. Predicates and dense time spines share each effective
normalized interval; comparison periods normalize independently. UTC conversion
overflow or underflow produces a structured compile refusal without disclosing
the endpoint or clamping it. Comparison witnesses retain actual bucket matching,
including both unmatched period rows rather than relative bucket alignment.

Targeted verification passed 762 federation/compiler/analysis/planning/engine
callers and 475 native cases, with 50 explicitly inapplicable cells skipped.
Cases cover both modes and owners, selected timestamps, aliases, sub-day and
offset-equivalent bounds, exact exclusive ends, empty ranges/inputs, buckets,
calendar coordinates, temporal residuals, physical pruning, masks, scopes and
required-filter refusals. Ruff, mypy and Pyright passed for four changed files;
API comparison found no breaking changes.

## Final integration acceptance

The complete-tree review and integrated caller checks exposed further
interactions to close before publication. These extend existing correctness
guarantees, not the unrelated operators proposed in issue #24.

| Area | Required observable behavior |
|---|---|
| Canonical consumers | Cohort view keys, attributes, metrics and units resolve owning declarations while preserving public labels. |
| Output coordinates | ORDER/HAVING carry exact emitted aliases, including qualified-looking labels, without reparsing them as input references. |
| Single-fragment evidence | Top-level federation analysis agrees with the emitted fragment's columns and selected declarations. |
| Clause authorization | Output aliases authorize their selected declarations; they cannot bypass field protection or become unrelated input fields. |
| Result grain | Ungrouped temporal predicates do not create unreturned or ungrouped grain nodes. |
| Empty membership | Semi-joins preserve scalar aggregate identities, final masks, HAVING and pagination for an empty qualifying population. |
| Native masks | Scalar and comparison outputs preserve aggregate cardinality, final masks and masking metadata without retrieving protected inputs solely for masking. |
| Protected bridges | Unsupported masked equality keys refuse before execution rather than joining public mask constants or exporting protected raw keys. |
| Fragment bags | Aggregate rollups cannot replace row-preserving occurrence bags. |
| AVG state | Synthetic declarations cannot collide with catalog fields before resolution; independent SUM/non-NULL COUNT weighting remains intact. |
| Time rollups | Boundaries must cover complete stored buckets under the owning clock; partial or unproven substitutions decline. |
| Scalar equivalence | Unproven cross-backend Unicode matching remains merge-only, with required/protected shapes refusing safely. |
| Wire values | Exact decimal residuals survive actual JSON serialization and restoration without float conversion. |
| DATE representation | Supported bounds retain range and precision; unsupported backend or UTC ranges refuse structurally. |
| Bucket policy | Raw-row buckets retain the owning timezone and week start without changing occurrence multiplicity. |
| Dense ranges | Spines use the aggregate's bucket policy and emit no bucket for an empty half-open interval. |
| Dense federation | Unsupported genuine multi-backend raw dense fill refuses before execution rather than contradicting its analysis. |
| Comparison intervals | Previous-period arithmetic uses common instant semantics and structured overflow/underflow refusals. |

Continue serial implementation, scoped execution checks and source review,
with local commits between completed slices. Preserve the 85% engine coverage
floor and existing native-provider CI job; publish one update to the same PR
only after integrated proof and final review.

### Canonical consumer closure

Cohort references now use owning declarations while retaining view-local output
labels and masked-identity refusals. Merge clauses carry exact selected output
coordinates; stale or wrong-role coordinates refuse instead of losing a prefix.
Semantic clauses consume those same resolved coordinates. Single-fragment
federation retains the emitter's analysis. Ungrouped time policies describe only
the effective filtering interval, not a phantom output bucket.

Explicit time aliases remain explicit even when equal to the underlying field
name; absent aliases alone receive the bucket suffix. Ordered and unordered
execution and JSON restoration share that rule across both merge modes.

Verification passed 703 compiler/consumer tests and 140 native cases, with
52 inapplicable cells skipped. Ruff, mypy and Pyright passed for 15 affected
files; API comparison found no breaking changes. Scoped Large source review
reported no remaining actionable findings in these five repairs.

### Empty-population and native-mask closure

Empty staged semi-joins now execute the ordinary outer query over an empty
population, preserving scalar identities, grouped bags, HAVING and pagination.
Public nonempty membership validation remains unchanged. Native masked
aggregates preserve cardinality without fetching inputs solely for a masked
output; supported comparison facets and dense filling retain final masks.
Explicitly unmasked catalog ratios retain authorized operand semantics.

Verification passed 538 compiler/caller tests and nine snapshots, with one
existing expected failure, plus 529 native cases with 44 inapplicable cells
skipped. Ruff, mypy and Pyright passed for ten affected files; API comparison
found no breaking changes. Scoped Large source review cleared both repairs.
Four obsolete SQL-shape snapshots of incorrect per-entity symmetric output and
their dedicated fixture were removed; independent native regrouping oracles
remain.

### Bag, state and rollup closure

Cross-source equality rejects masked keys before execution without exporting
protected identities. Staged key diagnostics respect viewer/policy visibility
before resolution and preserve identical hidden/missing view-key classification
even when both keys are invalid. Authorized kind and type diagnostics remain.

Row-preserving fragments retain source occurrences rather than reading
collapsed aggregate rollups. AVG component declarations avoid catalog names
and aliases while retaining logical SUM/non-NULL COUNT input meaning.
Time-rollup selection requires proven bucket coverage, common clocks and exact
boundaries; otherwise the valid query reads its base table. Native PostgreSQL
session-clock and submicrosecond counterexamples are covered without changing
the original bounds.

Final verification passed 620 compiler/caller tests and 300 native cases,
with 105 inapplicable cells skipped. Ruff, mypy and Pyright passed for nine
affected files; API comparison found no breaking changes. Scoped Large source
review reported no remaining actionable findings after paired-invalid-key
diagnostic closure. Native empty SUM expectations retain each backend's ordinary
identity rather than imposing a new cross-backend default.

### Predicate and wire closure

Foreign PostgreSQL `contains` stays merge-only when source/merge Unicode truth
is not proven equivalent. Protected or required-source predicates refuse before
execution when they cannot be evaluated safely; automatic planning uses the
same premise.

Exact decimal residuals survive real JSON serialization and materialized
execution without float conversion. Compiled-query wire version 2 records only
actual Decimal bindings in explicit `decimal_params` metadata, preserving
host-owned dictionary parameters, including colliding decimal-looking
dictionaries. Legacy parameter meanings remain readable; engine execution
requires current compiled fragments. Strict integer versions and upfront checks
across all staged inputs prevent coercion and partial execution before a stale
later fragment is rejected. Federation remains version 5.

Final targeted checks passed 705 compiler/caller tests and 157 native cases,
with 314 inapplicable backend cells skipped. Ruff, mypy and Pyright passed for
13 affected files; API comparison found no breaking Python API changes.
Scoped Large source review cleared the predicate, codec-collision and staged
version-boundary findings after their repairs.

### Temporal lowering and civil-result closure

DATE-axis windows preserve exact microsecond bounds without narrowing native
ClickHouse Date/Date32 ranges. Raw-row fragments compute their owning clock's
buckets without changing row multiplicity. Calendar DATE coordinates remain
zone-free; previous-period arithmetic normalizes instants before computing
duration and bounds, with structured unrepresentable-interval refusals.

Dense spines share the aggregate bucket policy, retain empty half-open ranges
and cover shortened civil hours, including interior offset changes and
transitions exactly at coarse interval boundaries. Ordinary intervals remain
grain-sized; only changed-offset intervals refine. Native independent full-bag
fixtures cover Los Angeles, Lord Howe and Pyongyang, including a six-month
two-transition interval. BigQuery checks validate generated ASTs, not service
execution. Four-argument custom spine strategies retain their contract;
unsupported genuine multi-backend raw-row dense filling refuses before I/O.
CompareSplit retains explicit versus previous-period provenance through
compile_plan.

Prepared engine codecs retain Date32 dates and unzoned DateTime64(0–6) civil
coordinates across materialization, merge keys and lazy streams, including
NULL/empty results and nested native wrappers. Unsupported precision,
incompatible cells and timezone erasure refuse; explicitly zoned instant and
cleanup behavior remain intact. Real JSON-restored native ClickHouse cases
exercise synchronous and asynchronous run/stream paths.

Final targeted verification passed 990 compiler/engine-caller tests and four
snapshots, with two unsupported matrix cells skipped and one existing expected
failure. Native PostgreSQL/ClickHouse/DuckDB selections passed 577 cases, with
185 inapplicable backend cells skipped. Ruff, mypy and Pyright passed for the
16 affected code/test files (the final bounded-row fixture correction also
passed its own static checks). API comparison found no breaking Python API
changes. Scoped Large source review reported no remaining P1/P2 findings.
Full integrated proof and final whole-tree review remain required before
publication.

### Post-closure visibility and discovery

The complete eight-package source review found a diagnostic reconstruction
failure: pruning hidden fields from a valid Cube could invalidate its rollups,
required filters, drill paths or physical mappings, leaking private declaration
names through validation errors. Diagnostics now consume visible-name
collections without constructing replacement Cube/View models. Viewer-bound
views retain submitted local names; every alias target is visibility-gated
before resolution, and denied cubes cannot enter native rollup routing.

Inactive qualifier recognition remains separate from authorized execution and
diagnostic vocabularies. The original recognition namespace reaches native,
single-backend, distributive, raw-row and symmetric delegates without allowing
denied cube resolution, joins, context expansion or hint disclosure. Public
positive controls execute independent revenue/bag oracles.

Final scoped checks passed 1,229 compiler/caller tests; Ruff, mypy and Pyright
passed for seven affected files, and Python API comparison found no breaks.
Direct Large source review cleared the visibility/discovery closure and its
direct callers. Symmetric bridge-coordinate and native ClickHouse normalized
time-binding findings still require closure before integrated publication.

### Post-closure symmetric bridge coordinates

Resolve requested bridge dimensions to canonical declarations before fragment
metadata lookup and automatic key inclusion. Accepted synonyms no longer cause
StopIteration or duplicate an already-selected bridge key. Output aliases and
order remain separate from source coordinates; masks, authorization, analysis
lineage and discovery-only namespace delegation retain their contracts.

Independent full-bag SUM/COUNT fixtures cover unequal fact multiplicities,
one-sided and NULL populations, scopes, selected-key synonyms and qualified
output labels. Native masked-grain expectations group raw coordinates before
masking; federated expectations retain their existing masked-output grouping.
Neither full-bag oracle is weakened to require the two contracts to coincide.

Final checks passed 1,089 compiler/engine-caller tests and 48 native cases,
with 24 inapplicable native matrix cells skipped. Ruff, mypy and Pyright passed
for four affected files; Python API comparison found no breaks. Scoped Large
source review cleared the coordinate repair and both regression-oracle
corrections. Native ClickHouse normalized time binding remains the final known
integration failure before final verification/publication.

### Post-closure instant-window and clock contracts

Timestamp windows use common instants without silently discarding precision.
Built-in PostgreSQL/DuckDB codecs make offset-free bounds explicitly UTC while
preserving backend-owned fractional digits; ClickHouse uses integer UTC
microseconds. Custom codecs and ordinary scalar predicates remain separate.
SemQL-owned parsing refuses nonzero discarded fractions and CPython's lossy
zero-whole-second fractional offsets. Partition routing keeps uncertain
intersections rather than excluding backend-visible boundary rows.

Dense timestamp filling requires a proven shared aggregate/spine clock.
Clock-dependent built-ins refuse missing cube timezones; DATE/calendar,
BigQuery's UTC premise and custom public spine strategies retain their contracts.
Known naive-UTC fixture storage is exposed as UTC instants before applying a
bucket clock. PostgreSQL/DuckDB timestamp-window rollups require clock-alignment proof
even for offset-free bounds; otherwise the valid query reads its base table.

Independent exact bags cover explicit/previous comparisons, date-only and
offset-equivalent endpoints, one/two microseconds, empty windows, lossless
trailing zeroes, precision refusals, PostgreSQL session clocks and boundary
rounding, physical-source provenance, populated/empty dense windows and DST
folds. UTC-intended ClickHouse fixtures declare their physical clocks explicitly.
Materialized timestamps remain aware instants; their display timezone need not
equal the source timezone. Numeric totals, membership and multiplicity remain
exact, with rational percentage oracles using only representation tolerances.

Final local verification passed 2,208 compiler/caller tests and 13 snapshots,
with two unsupported matrix cells skipped and one existing expected failure.
The complete engine package, with required native PostgreSQL/ClickHouse providers,
passed 4,636 tests with 1,474 explicit skips and 87.30% branch-aware coverage,
above the unchanged 85% floor. Ruff, mypy, project-wide Pyright, boundaries and
API comparison passed; the pipeline demo and all six actual metric-contract
demo oracles completed. Final Large source review found no remaining actionable
P1/P2 findings in its inspected eight-package context.

Outside canonical checks, strict Pyright on the demo reports two pre-existing
unused `tail` assignments. Mypy on the optional AWS probe reports missing
`boto3`/`botocore` imports and a dependent Any return. These unrelated optional
checks were not repaired or used to widen the project's dependency set.

Genuine bound built-in parameter/truncation delegates retain their codec and
calendar ownership, including ClickHouse Date32 range and exact microsecond
windows. Overridden parameter codecs and public custom spine implementations
remain host-owned rather than being inferred from a wrapper's class.

Comparison HAVING/ORDER references use the selected-output namespace, including
qualified-looking comparison facets. Input declarations, predicates, time axes,
derived operands and every alias target still pass viewer visibility checks.
Inactive private declarations remain discovery-only: native and federated
oracles verify that they do not introduce scans, bindings or exposed identities.
UTC calendar assertions compare aware instants in the declared clock instead
of assuming the merge session renders UTC.
