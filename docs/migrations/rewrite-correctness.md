# Rewrite correctness and aggregate input contracts

This change describes existing executable aggregation semantics more precisely;
it does not add entity-local aggregate syntax or change a joined average into an
entity-deduplicated average. Query input schemas and release versions are unchanged.

## Predicate and authorization contracts

CNF normalization preserves supported Boolean predicates under SQL's three-valued
logic. Normalization alone does **not** authorize predicate movement: a
transformation must retain its owning source, WHERE/ON/HAVING stage, applicable
authorization, NULL behavior and bag multiplicity. A right-side WHERE predicate
on a LEFT JOIN is not interchangeable with an ON predicate. Unsupported shapes
remain typed refusals, including explicit multi-backend `left_joins`.

Federation retains request predicates after supported lookup joins and before
final aggregation, including masked/temporal dependencies and physical-source
unions. Catalog base predicates and security requirements are restored when
compiling a trusted host-transformed logical plan. Logical plans remain
privileged host input, not an untrusted planner interface.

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
