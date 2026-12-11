# Rewrite correctness and NULL-aware execution evidence

Date: 2026-12-12
Base: origin/main at 5b57ed4
Branch: feat/rewrite-correctness
Status: implementation authorized; evidence will be recorded as work completes.

## Accepted scope

Adopt explicit contracts for existing transformations, distinguish aggregate locality/population/weighting from output grain, add adversarial execution evidence, document the authorization guarantee precisely, and add a bounded NULL-aware metamorphic suite. The first complete slice is predicate normalization and movement. Use implementation subagents serially, review each slice, verify it and commit before the next slice. Deliver one PR. Do not merge, tag, bump versions, or release.

Preserve the original dirty checkout and all existing worktrees. Start from the latest default branch in a new isolated worktree. The open metric-contract and reliable-integration PRs are not the base and must not be silently incorporated.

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

## Bounded metamorphic design

Use at most 32 deterministic generated predicate examples per backend and 16 aggregate-state examples, with predicate depth at most three and at most 24 generated rows. Include fixed NULL, duplicate and unauthorized-row witnesses independently of generated data. Keep the supported leaf vocabulary to typed, total comparisons, membership and NULL tests on small nullable integers; no division, casts, volatility, arbitrary raw SQL or order/limit transformations.

Execute original supplied trees and their CNF forms through `compile_plan`. Check their selected bags against a small independent three-valued evaluator over the fixture rows. For TLP, partition the same compiled authorized relation into TRUE, FALSE and UNKNOWN. The UNKNOWN branch is SQL `predicate IS NULL`, not `NOT (predicate OR NOT predicate)`; the latter remains UNKNOWN and does not select these rows. SQLGlot may wrap the emitted predicate in test-only partition ASTs without adding a production expression algebra. Retain bindings and backend-native placeholder rendering; do not substitute fake backends.

Check each branch's expected membership as well as UNION ALL bag reconstruction. For averages, combine SUM and non-NULL COUNT states with explicit zero-count handling, never average partial averages. Exercise empty, all-NULL and uneven partitions. Reuse existing disposable backend fixtures and bound generation independently of the larger nightly profile so CI cost cannot grow accidentally.

## Verification evidence

### Predicate slice

- `SEMQL_CONFORMANCE_TESTCONTAINERS=1 just check`: passed Ruff, mypy (286 files), Pyright and all structural boundaries; 3,911 tests passed, 124 skipped, one expected failure, 77 snapshots. PostgreSQL 16.14 and ClickHouse 26.8.2.7 executed through native drivers alongside DuckDB. The new skips are explicitly inapplicable DuckDB-only cells for tests requiring a genuinely foreign PostgreSQL/ClickHouse fragment, not missing provisioned services.
- Focused masked/temporal/collision/physical-source/BIGINT execution regressions: 186 passed, 92 inapplicable cells skipped.
- Public API smoke executed original and CNF plans after JSON round-trip, preserving an authorized duplicate bag; independent total 40, count 3 and average 40/3 matched.
- API comparison against origin/main: no breaking changes in the three checked packages.
- Large source review findings were repaired before commit: masked predicate truth, temporal dependencies, alias collisions, visibility ordering, physical-source schema separation and empty routing, valid fixture construction, and PostgreSQL physical-type normalization. Production source follow-ups reported no remaining actionable findings in their reviewed deltas.

Execution exposed and repaired invalid multi-source UNION SQL and PostgreSQL empty/all-NULL materialization metadata, rather than weakening or skipping those cases. The first predicate slice is verified; aggregate descriptors and the bounded generated suite remain subsequent serial slices.
