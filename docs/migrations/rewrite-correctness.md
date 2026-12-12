# Rewrite correctness and aggregate input contracts

This change describes existing executable aggregation semantics more precisely;
it does not add entity-local aggregate syntax or change a joined average into an
entity-deduplicated average. Query input schemas and release versions are unchanged.

## Compiled-query artifact upgrade

Compiled queries now use wire version **2**, independently of the federation
version below. Upgrade compiler and executor together and recompile stored
version-0 or version-1 queries before execution. Older payloads remain readable
with their original parameter meanings, but the engine requires current
compiled fragments and checks every staged input before the first database
call.

Exact Python `Decimal` bindings record their parameter names in `decimal_params`
and use tagged, finite decimal strings. Only those named bindings decode as
Decimal; host-owned dictionaries, including dictionaries with `kind="decimal"`,
remain dictionaries. Residual decimal predicates preserve the same exact values
through JSON without a float conversion. Non-integer artifact versions and
malformed codec metadata refuse rather than being coerced.

## Federation artifact upgrade

Federation artifacts now use version **5**. Upgrade `semql` and `semql-engine`
together and recompile stored version-3 or version-4 plans; changing a serialized
version number is not a migration. Third-party executors must understand final
mask constants, compact NULL-aware truth operations, partial-count recomposition,
distinct result projections and exact output coordinates in ORDER/HAVING before
accepting these plans. A qualified-looking
output label is one literal coordinate, not a catalog reference whose prefix
can be discarded. These operations do not extend the query's public filter
vocabulary.

Masked measures retain their output mask and masking metadata after federation,
including raw-row execution, empty inputs, and custom mask constants. A mask is
applied to the final aggregate output, not once per contributing row. A selected
masked measure does not fetch its raw inputs solely to produce that mask.

An explicitly unmasked catalog ratio keeps the native compiler's existing
derived-output contract. Its independently authorized calculation inputs may be
needed even when an operand's standalone output is masked. Selecting that
standalone operand alongside the ratio must still return the operand's mask,
not an internal calculation value. This is output masking, not a new transitive
masking policy.

Zoned ClickHouse timestamps retain their instants through materialized and
streaming execution. Adapters must supply offset-aware values for ambiguous
local clocks; ambiguous/nonexistent naive clocks and unsupported precision
refuse instead of being guessed or truncated. Runtime timezone dependencies
are included by `semql-engine`, without requiring a system timezone database.

Public ungrouped limits apply before federation decomposition. Ungrouped
TimeWindows filter rows without adding a bucket column, matching native SQL
and semantic analysis; internal fragments of grouped queries still preserve
their requested time buckets.

A grouped TimeWindow with `granularity=None` is also filter-only in both
federation modes. It adds no timestamp output or grouping key. A timestamp
selected independently as a dimension keeps its output alias and grouping;
actual bucketed windows still add their requested bucket.

Foreign TimeWindows retain their existing source-local semantics through LEFT
lookup, including absent or out-of-window host rows. Granularity does not move
that window into a post-join filter. Explicit request predicates retain their
post-join truth semantics and typed temporal dependencies.

DATE-axis windows preserve timestamp precision in their bounds, including
offset-equivalent instants and exclusive endpoints. DATE buckets remain
zone-free calendar coordinates rather than inheriting a database session's
timezone. Dense spines use the same normalized interval as their predicates.
Endpoints outside the supported UTC timestamp range produce a compile error.
Ordinary DATE predicates and declared DATE output types are unchanged.
ClickHouse DATE-axis window bounds retain exact microseconds and native
Date/Date32 range; calendar truncation does not narrow Date32 through Date.

Raw-row federation buckets timestamps on their owning source, retaining that
source's timezone and week-start policy without collapsing duplicate rows.
Dense spines use the same bucket expression and half-open interval as the
aggregate, including empty intervals, partial buckets and shortened DST hours.
Genuine multi-backend raw-row dense filling is unsupported and now refuses
before execution instead of producing output that contradicts its analysis.
Existing four-argument custom time-spine strategies remain supported.

Previous-period arithmetic normalizes endpoints to common instants before
computing duration and prior bounds. Equivalent instants with different offsets
produce an empty interval. Unrepresentable prior intervals raise a structured
compile error without exposing or clipping endpoints; explicit comparison ranges
and existing calendar-bucket period matching remain unchanged.

Built-in PostgreSQL and DuckDB timestamp windows bind offset-free endpoints as
UTC without discarding backend-owned fractional digits. Built-in ClickHouse
windows bind exact integer UTC microseconds. Ordinary scalar filters and custom
parameter codecs keep their existing contracts. SemQL-owned normalization
refuses fractional precision or offsets that Python cannot represent losslessly;
partition routing retains potentially relevant sources when endpoint precision
cannot be established instead of pruning through truncated values.

Clock-dependent built-in timestamp spines require an explicit `Cube.timezone`;
an unproven implicit clock raises `time_spine_clock_unproven`. DATE/calendar
spines, BigQuery's built-in UTC convention and custom public spine implementations
retain their separate contracts. A timestamp SQL expression used with a bucket
timezone must represent instants. For known naive-UTC PostgreSQL/DuckDB storage,
expose it as such—for example, `{t}.created_at AT TIME ZONE 'UTC'`—rather than
assuming the cube's bucket timezone assigns a storage timezone.

Unzoned ClickHouse DateTime64(0–6) values retain their naive civil coordinates
through JSON-restored execution, merge keys and synchronous/asynchronous streams.
Date32 remains a date. NULL/empty results retain their declared physical types.
Precision above six digits, incompatible cells and timezone-erasing conversions
refuse rather than truncate or guess. Explicitly zoned timestamps retain the
instant-preserving behavior described above.

## Physical-source time windows

Source pruning applies only when the window resolves to that cube's declared
routing time dimension. A different time dimension or another cube's window
still filters its own rows without pruning unrelated sources. Comparisons retain
sources for both effective periods, including when one or both periods are empty.

View time names retain their projected output names, ordering and ranking across
direct compilation and logical-plan round-trips, while semantic analysis records
the underlying canonical time axis. Unused catalog expressions can reference
other visible cubes without introducing joins or unused parameter bindings.
Physical table templates remain context-only; cube aliases cannot redirect them.

Native ordering resolves accepted output aliases to the columns actually
returned, including when multiple alias names target the same selected field.
Comparison names must be unique across dimensions, time and generated measure
facets; conflicting aliases now fail compilation. Canonical dimension names and
unambiguous synonyms remain valid comparison order references. SQL ordering and
semantic analysis use the same resolved comparison output coordinate.

## Logical-plan view projections

`ColumnRef.field_name` and `field` identify the underlying catalog declaration;
`alias` names the output. The optional `input_ref` retains the original view
reference when needed for a lossless plan-to-query round-trip. Non-view
constructors retain their existing defaults.

Recompile previously stored logical view plans from the original semantic query
and trusted catalog/views. Their old view-local field labels do not reliably
identify the owning declaration; guessing names is not a migration. Rebuild
logical view plans whenever their view mappings change; mismatched or unresolved
stored view references now fail compilation. This is separate from the federation
artifact upgrade above. Logical plans remain privileged host inputs, not an
untrusted query interface.

HAVING, ordering and ranking bind aliases to their selected declarations,
including view targets used only by an alias. Their emitted coordinates and
semantic analysis remain aligned when multiple alias names target one field.
Literal view dimensions preserve one populated group and no empty group,
without confusing constants with GROUP BY positions. Nonliteral expression
grouping retains `group_by_alias=False`, including with wrapped strategies.

Comparison periods match their internal grouping keys before masking the public
dimension values. Distinct groups that share the same displayed mask no longer
cross-multiply during period matching.

## Native symmetric output grain

Native symmetric SUM/COUNT states now regroup at the requested bridge grain.
Distinct bridge identities with the same selected attributes contribute to one
group; without dimensions there is one global aggregate. Independent fact
filters, authorization and observed-fact/bridge membership are preserved.
An absent fact's partial COUNT remains NULL, not implicitly zero-filled.

Masks apply to final grouped metric outputs, including custom constants and
empty inputs, without fetching protected inputs solely to produce a mask.
Ranking, ordering and limits apply after regrouping. This does not add
non-additive symmetric aggregation or change existing AVG fallback behavior.

Symmetric bridge dimensions accept their declared input synonyms, including an
already-selected bridge key. Fragment coordinates remain canonical while public
output aliases, ordering, metadata and analysis retain the requested labels.
Existing masking populations are unchanged: native symmetric queries group raw
bridge values before masking displayed labels; federation may group already
masked bridge outputs. These are not asserted as equivalent result grains.

## Predicate and authorization contracts

Viewer-bound diagnostics use visible submitted names, including view-local
labels and every alias target. Hidden and unknown declarations retain the same
error classification without exposing private hints or catalog-validation
details. Denied cubes cannot enter native rollup routing. Trusted inactive SQL
qualifiers remain recognizable during physical-source discovery, including
through federation, without authorizing those cubes or expanding their context.

Automatic semi-join planning now requires the same predicate-equivalence and
NULL-extension premises as ordinary federation, plus a nonmultiplying lookup.
Source-size hints cannot select a different qualifying population.

Fallback fragments retain matching-row occurrences, even when a lookup has
duplicate labels. Ordinary partial COUNT recomposition returns zero over empty
qualifying input; SUM remains NULL. This does not zero-fill absent symmetric
fact states, whose existing NULL behavior is retained. Dimension-only queries
keep their requested distinct result grain separately from internal row bags.

Foreign PostgreSQL `contains` remains merge-only because Unicode case matching
is not proven equivalent to DuckDB's matching, even for an ASCII pattern.
A protected residual predicate whose owning-backend truth is not equivalent
now refuses
with `residual_predicate_not_equivalent` before execution; it does not export
the protected raw value. Use equivalent supported predicates or a catalog
definition with compatible semantics. Backend-local required filters still
must execute safely on their owning source.

Masked NULL-test residuals use compact internal truth operations, preserving
missing foreign rows, real NULLs and Boolean negation without synthetic
exponential CNF expansion.

CNF normalization preserves supported Boolean predicates under SQL's three-valued
logic. Normalization alone does **not** authorize predicate movement: a
transformation must retain its owning source, WHERE/ON/HAVING stage, applicable
authorization, NULL behavior and bag multiplicity. A right-side WHERE predicate
on a LEFT JOIN is not interchangeable with an ON predicate. Unsupported shapes
remain typed refusals, including explicit multi-backend `left_joins`.

Federation retains request predicates after supported lookup joins and before
final aggregation, including masked/temporal dependencies and physical-source
unions. Foreign source-local CNF conjuncts also filter their owning backend when
their conjunction rejects an all-NULL extended row; the original post-join
residual remains. Equality, inequality, membership and their negations normally
reject NULL, as does IS NOT NULL. IS NULL or NOT(IS NOT NULL) alone must stay
post-join: prefiltering an existing non-NULL match would manufacture an unmatched
row that passes the residual. A NULL-accepting conjunct can be pushed together
with another same-source conjunct that rejects the absent row, for example
`flag IS NULL AND id IS NOT NULL`. Mixed-source OR clauses remain merge-only.

Eligibility also requires equivalent source and merge predicate lowering.
Foreign ClickHouse `contains` remains merge-only: its native literal search differs from
the residual's ILIKE wildcard and Unicode case behavior. Such a clause cannot
justify pushing another NULL-accepting conjunct, including under NOT or OR.
Foreign ClickHouse fractional `DecimalLiteral` predicates likewise remain merge-only
rather than rounding an exact decimal through Float64. A required flat filter
using only these incompatible predicates refuses; use an equivalent supported
source scope, such as an exact integer tenant key, without discarding the
required scope or changing the intended membership.

Built-in ClickHouse integer filter parameters, including integral `DecimalLiteral`
values, now bind losslessly as Int64/UInt64 (or Int256/UInt256 for wider values),
not Float64. Integers outside the backend's exact 256-bit range refuse with
`CompileError`. Integral decimals are compared against these bounds **before**
integer conversion, so compact finite literals such as `1e1000000000` refuse
without an exponent-sized allocation. Generic floating-point parameters retain
Float64. Public logical binding types and placeholder APIs are unchanged.

Custom ClickHouse placeholder methods retain their declared driver types and
parameter values; the compiler does not overwrite an exact `Decimal(38,0)` codec
with a built-in integer codec. Foreign numeric value predicates using an overridden
placeholder method remain merge-only because source/merge codec equivalence is not
established; required scope refuses rather than performing an unrestricted scan.
Overrides of other strategy methods may retain the built-in placeholder method
and its proven integer binding path. NULL tests do not bind values and remain
eligible under the ordinary NULL-rejection rules.

Computed Boolean field operands are parenthesized before all filter operators,
preserving expressions such as `(a AND b) = false` in ordinary and federated
owning-backend SQL.

`Cube.required_filters` retains its **flat `filters` only** contract and must be
enforced in the actual owning-backend SQL. A projected dependency, merge residual
or `where` tree alone does not satisfy it. Safe original flat filters remain flat
when routed, even alongside several Boolean conjuncts. A required foreign filter
that cannot safely run before the LEFT join now raises `CompileError` before any
fragment executes, rather than fetching an unrestricted foreign source. For
remediation, supply the intended source scope as an original flat filter (for
example tenant equality). If NULL membership is also needed, combine it with a
genuine same-source absent-row-rejecting restriction. If the question truly needs
unmatched rows and only an unsafe required filter, use a separately authorized,
appropriately scoped catalog/query design; do not remove the required scope or
change join meaning merely to bypass the refusal.

Catalog base predicates and security requirements are restored when compiling a
trusted host-transformed logical plan. Logical plans remain privileged host
input, not an untrusted planner interface.

Cube-local authorization constrains **returned rows** even when an outer request
uses OR. Ordinary nested SQL is not a portable security barrier against leaky
functions, unsafe casts, backend flattening or evaluation reordering. Deployment
roles and backend-specific controls remain necessary for that stronger threat
model. No evaluation-order/error equivalence is promised for arbitrary volatile
or unsafe catalog SQL.

## Four separate aggregate properties

Each emitted aggregate `SemanticNode`, including hidden catalog/inline ratio
operands, describes:

- `source_ref`: its owning logical cube, not a physical rollup table or an
  assertion that the cube is deduplicated by primary key.
- `population_ref`: the input rows/members admitted by applicable request,
  authorization, bridge and measure-local restrictions.
- `weighting`: how qualifying contributions count (table below).
- `grain_refs`: output grouping, **not** input/entity identity.

| Weighting | Current executable meaning |
| --- | --- |
| `row_occurrences` | Ordinary SUM, COUNT, AVG and quantiles consume qualifying row occurrences. Supported joins can repeat contributions; NULL handling remains separately described. |
| `distinct_values` | COUNT DISTINCT deduplicates expression values, not source entities. |
| `duplicate_insensitive` | MIN/MAX are insensitive to duplicate contributions. |
| `operand_defined` | Catalog ratios and inline arithmetic derive meaning from their ordered aggregate operands. Inspect each operand's own population and weighting. |

For example, capacities 100, 100 and 300 belong to three distinct represented
model IDs. If the first model occurs three times in a join and the other two
occur once, the joined AVG is **140**. The represented-model mean is **500/3**;
AVG of distinct capacity values is **200**. A fourth unused model of capacity
900 changes the whole-model-universe mean to **350**, not the joined result.
None of those populations or weightings is interchangeable.

A measure's FILTER gets its own population with an opaque declaration reference
such as `catalog:orders.paid_amount:filter`. Analysis never publishes that
catalog predicate's SQL/literals or request values. A ratio's numerator and
denominator can therefore reference different populations. FILTER changes the
measure's contributions, not which result groups exist.

## Independent symmetric fact populations

For supported symmetric aggregation, each fact aggregates its own filtered,
authorized bag with the applicable bridge restrictions. A filter on one fact
does not constrain another fact's measure. Each aggregate points to that
fact-local population (or its measure-FILTER refinement).

The global result population has `inclusion="observed_facts"` and
`input_population_refs` identifying the independently qualifying fact-member
populations. This operation is an **order-insensitive union of observed keys**,
not a conjunction of every fact's filters and not the entire bridge universe.
`inclusion="query_rows"` describes a source/join row population constrained by
its predicates and source-local policy references; it has no population inputs.
Its `joins` reuse the directed `SemanticJoin` descriptor, including join kind
and relationship in `source_ref` → `target_ref` direction. Source-local
authorization/base predicates constrain that cube's scan, not necessarily the
preserved side of an outer join. The symmetric fact populations retain their
own bridge join, and support bridge-declared one-to-many relationships as well
as fact-declared many-to-one relationships. Merge-stage HAVING remains separate
from pre-aggregate input membership.

## Logical meaning versus physical derivation

Supported rollup reaggregation, physical partitions, raw-row federation and
distributive federation retain owning-source locality and weighting. Population
meaning is preserved **when the executed join/population semantics match**.
Generic federation uses lookup LEFT joins: a fact whose lookup is absent or
removed by that lookup's authorization/base predicate survives in a NULL lookup
bucket. A native INNER join drops that fact. Analysis records the actual join
kind in input populations and the result contract; equal results on one
complete fixture do not prove those different contracts equivalent. A RIGHT
descriptor can express a merge LEFT whose preserved host is `target_ref`;
relationship direction remains tied to the descriptor's source and target.

Physical recipes stay in `derivations`. A stored COUNT reaggregated with SUM is
still logically a count of original row occurrences, with the original
COUNT(*)/COUNT(expression) NULL policy, not a sum of stored rows. COUNT retains
its zero identity on empty input. Stored measure states already incorporate
their catalog FILTER, which is not reapplied to rollup columns. Physical-source
UNIONs project raw column dependencies once, leaving computed expressions,
measure FILTER and COUNT(*) above the UNION. Decomposed AVG merges SUM plus
**non-NULL operand COUNT** and divides only after combining those states; it
does not average fragment averages or use COUNT(*). Existing unsupported
rollups/aggregates remain refusals.

### Physical-source column mappings

`semql.partition.emit_physical_sources` retains its two-argument form, resolving
the local cube name and alias for dependencies only. Its default table resolver
has no identifier context and refuses unresolved table placeholders. An optional
`resolve_sql` callback supplies emitted table identifier context. The compiler
treats `TimePartitionedSource.table` placeholders as validated **identifier context
only**, not semantic cube references. Neither active nor inactive cube names
or aliases can supply or override `{tenant_schema}`; missing or unsafe context
is refused, including when routing selects no source rows. A separate optional
`resolve_dependency_sql` callback can recognize inactive foreign
qualifiers during discovery only; those names must not override active aliases
or identifier context, or impersonate local inputs when inactive aliases are
shared. Discovery does not look up or bind security-context values; only emitted
authorization predicates validate and register those parameters.

`TimePartitionedSource.column_renames` keys remain **declared logical field
names**, not arbitrary raw column names. A mapping targets the field's single
local raw input, including inside computed SQL. For example, with
`region.sql="UPPER({o}.region_code)"`, `{"region": "legacy_region_code"}`
projects `legacy_region_code AS region_code`; UPPER still runs once above the
UNION. Unmapped inputs retain their SQL identifier spelling and quoting, not
necessarily their logical field names. Catalog placeholders use the normal
compiler resolver, including cube names, aliases, identifier context and bound
security context. Dependency discovery does not allocate bindings for discarded
expressions; only emitted authorization predicates register context parameters.

When several fields consume the same raw input, one explicit mapping applies
to all of them and supersedes implicit defaults, independent of field order.
For `amount.sql="{o}.amount"` and `revenue.sql="{o}.amount"`,
`{"revenue": "amt"}` supplies both fields. Two explicit mappings for that input
must identify the same physical column; otherwise compilation raises
`ContractError(reason="physical_source_rename_conflict")`. Remove one mapping
or make them agree.

A mapping on a field with zero or multiple local raw inputs raises
`ContractError(reason="physical_source_rename_ambiguous")`: a single physical
column cannot identify which input to replace. Declare the raw inputs as cube
fields and map those **logical field names** instead, removing the computed
field's mapping. Computed fields with a single local input remain supported;
references to other joined cubes are not local inputs. Segment predicates,
measure FILTER and source policies also contribute raw dependencies to each
arm, even when their columns are not exposed as dimensions. Nested-query local
columns are not partition inputs; correlated references to the owning cube
remain inputs unless an inner source shadows that cube's alias.

Primary keys, relationships and cardinalities remain trusted catalog premises,
recorded separately in assumptions where applicable. They are not runtime
uniqueness evidence, and no mandatory database validation or I/O is added to the
pure compiler. Existing additive unsafe-fanout refusals remain in force.

## Additive artifact compatibility

The analysis schema remains version 1. Producers that emit aggregation inputs
add `"aggregation_inputs"` to `required_semantics`; readers must understand this
capability before certifying comparison. Older comparators that honor required
capabilities return `not_established` rather than silently ignoring the added
meaning. Preserve the capability marker and all graph references during storage
or transport; do not strip them to obtain an equivalence result.

The current comparator:

- validates locality, population and known weighting for every required
  aggregate, including hidden/unprojected nodes;
- validates known population operations and their inputs, and follows
  `input_population_refs` through artifact-local ID renaming;
- validates known population join kinds/relationships, preserving outer-join
  orientation separately from relationship direction;
- raises typed contract failures for dangling/cyclic references, including
  unprojected populations;
- returns `not_established` for missing/unknown required inputs or capabilities;
- returns `not_established` when a new input-aware artifact is compared with a
  legacy artifact lacking this capability, rather than inferring equivalence
  **or difference solely from missing metadata**;
- preserves legacy-versus-legacy descriptor comparison when neither claims the
  new capability or carries unmarked new input semantics.

Known, fully described locality/weighting/population differences remain
meaningful differences. Comparison still requires compatible trusted catalog
context and, for bound result semantics, private context evidence or explicit
host attestation. It is descriptor comparison, not a proof that arbitrary SQL
expressions are equivalent or that deployed data satisfies catalog declarations.

## Bounded native execution evidence

`packages/semql-engine/tests/test_semantic_backend_conformance.py` reuses one
module-scoped native provider lifecycle per DuckDB, PostgreSQL and ClickHouse.
The generated cases add no backend emulation, dependencies or provider settings.
Each predicate case compiles the supplied tree and its CNF through `compile_plan`,
executes both, and compares full projected row-tuple multisets to an independent
three-valued evaluator. Fixed NULL, duplicate and unauthorized witnesses accompany
the generated data. SQLGlot test-only wrappers partition the same authorized
relation into `p`, `NOT (p)` and **`(p) IS NULL`**; an executed `UNION ALL` must
reconstruct a separately compiled, predicate-free authorized baseline, with native
bound parameters preserved.

Average-state cases independently check overall AVG and each partition's SUM and
COUNT(value), then combine sums and **non-NULL counts**, not partial averages or
COUNT(*). Zero combined count means NULL AVG; a zero-count partition contributes
neutral state despite backend-specific all-NULL SUM behavior. Concrete empty,
all-NULL and uneven cases retain duplicate and unauthorized-row evidence.

Explicit deterministic Hypothesis settings cap each backend at 32 generated
predicate examples and 16 generated state examples, each with three additional
fixed cases. Binary predicates have depth at most three (15 nodes/eight leaves);
fixture data never exceeds 24 rows. The nightly profile cannot raise these caps.
Leaves use small nullable integers, scalar comparisons, nonempty integer
membership and NULL tests with AND/OR/NOT. Row-query limits are nonbinding.
Division, casts, volatile/error-producing expressions, arbitrary catalog SQL and
order/limit rewrites are excluded. These are bounded regression oracles, not an
equivalence theorem, runtime proof of catalog declarations, or stronger
evaluation-order authorization isolation.

Run the focused cases with required external providers:

```sh
SEMQL_CONFORMANCE_REQUIRED=1 SEMQL_CONFORMANCE_TESTCONTAINERS=1 \
  uv run pytest --no-cov packages/semql-engine/tests/test_semantic_backend_conformance.py \
  -k bounded_metamorphic
```

Existing provider URLs may be used instead of Testcontainers. Required mode fails
before collection if either external provider is missing and containers are not
enabled; optional local runs retain explicit external-provider skips.

## PostgreSQL scalar metadata

DB-API physical types are resolved through the connection's own registry, not
globally assumed numeric type IDs. PostgreSQL `name` materializes as VARCHAR;
its unsigned 32-bit `oid` materializes as BIGINT, preserving values above the
signed 32-bit range. Native populated and empty-fragment regressions cover both
raw-row and distributive federation without falling back to coercion.

## Empty populations and masked aggregates

An empty staged semi-join still executes the outer query's empty population.
Global aggregates retain that query's native empty-input identities; grouped
output has no groups. HAVING and pagination retain their normal effect.
Empty staged `NOT IN` does not restrict the outer query. Public `Filter`
membership lists remain nonempty.

Native masked aggregates preserve their global or grouped cardinality, even
with empty input, without reading protected inputs solely for a masked output.
Supported comparison facets all receive the final mask and matching metadata;
dense filling does not replace a selected mask. An explicitly unmasked catalog
ratio retains its existing authorized calculation semantics.

## Cross-source identities and rollup selection

Cross-source equality keys must be unmasked for the current viewer. Otherwise
federation and staged semi-joins refuse before execution: comparing public
masks changes membership, while exporting the protected raw identity is not
supported. Use an authorized unmasked key instead. Masked non-key outputs and
protected predicate truth remain supported. Hidden and missing staged view
keys share viewer-safe diagnostics, including when both keys are invalid.

Row-preserving queries and fragments do not read aggregate rollups that have
collapsed source occurrences. Time-rollup routing also requires proven whole
bucket coverage, compatible binding and grouping clocks, and exact boundary
precision. Unproven or partial bounds fall back to the base table; they do not
make an otherwise valid query fail. Direct `pick_rollup` callers can pass the
compiler's strategy overrides with the optional keyword-only `dialects` argument.

In particular, offset-free PostgreSQL/DuckDB timestamp-window bounds bind as UTC;
they no longer establish alignment with session-clock bucket truncation.
Timestamp-window rollups without clock proof fall back to the base table.
Ordinary predicates and DATE/calendar rollup eligibility remain separate.
