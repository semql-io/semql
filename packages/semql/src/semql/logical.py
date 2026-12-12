"""LogicalPlan IR — the middle representation between a
``SemanticQuery`` and the sqlglot ``exp.Select`` AST the compiler
emits.

The node vocabulary is small on purpose.  Each node is a frozen
dataclass so plan→plan transforms are pure functions and the plan
is hashable for memoisation in tests.

Two layers of dataclass:

- *Pure data nodes* (``Scan``, ``Join``, ``Filter``, ``TimeBreakdown``,
  ``OrderBy``, ``Limit``, ``ColumnRef``, ``Aggregate``, ``Project``,
  ``CompareSplit``) describe the query shape.
- *Aggregator nodes* (``LogicalPlan``) bundle a query into a unit the
  emitter reads.

``Filter.expr`` carries the spec's ``BoolExpr | Filter`` tree, NOT a
resolved SQL string.  This is the meaningful change from the
intermediate scaffolding: plan-level transforms (CNF normalization,
predicate pushdown) operate on the tree without round-tripping
through sqlglot.  The existing ``_compile_where_tree`` helper in
``compile.py`` keeps its emission logic; the wire-up (Stage 2) just
passes the plan-stored tree to it.

Stage 4 introduces ``apply_rollup_to_plan`` — a plan→plan transform
that replaces one ``Scan`` with a synthetic one pointing at the
rollup's physical table, leaving the original catalog untouched.
"""

from __future__ import annotations

import heapq
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC
from typing import Literal, cast

from semql._resolve import _ResolvedFields, walk_query_fields
from semql.cnf import to_cnf
from semql.errors import CompileError, ContractError, JoinPathError
from semql.instant import parse_microsecond_instant
from semql.model import (
    Cube,
    Dialect,
    Dimension,
    GranularityLiteral,
    Measure,
    PartitionedScan,
    Provenance,
    Rollup,
    TimeDimension,
    TimePartitionedSource,
    View,
)
from semql.model import Join as ModelJoin
from semql.partition import select_physical_sources
from semql.spec import BoolExpr, Filter, PartitionRank, SemanticQuery, TimeWindow

# Aggregates whose value is inflated when a join duplicates the rows of the
# cube the measure lives on. The single basis shared by the fan-out guard
# (``compile._check_fan_out``) and the symmetric-aggregation detector.
# ``min`` / ``max`` / ``count_distinct`` are duplication-invariant; ``avg`` /
# ``ratio`` / quantiles are distorted only by *uneven* duplication and are
# handled separately.
FAN_OUT_SENSITIVE_AGGS: frozenset[str] = frozenset({"sum", "count"})


# ---------------------------------------------------------------------------
# Pure data nodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnRef:
    """A projected output column — the (cube, field, alias) triple.

    ``kind`` is the role the column plays in the output: ``dimension``,
    ``time``, ``measure``, or ``computed`` (a derived or inline
    measure).  Carrying it on the plan lets the emitter skip the
    re-derivation it otherwise has to do per column.

    ``field`` is the resolved :class:`Measure` / :class:`Dimension` /
    :class:`TimeDimension` from the catalog. Carrying the resolved
    object (not just the field name) means the emitter can render
    the column's SQL straight from ``field.sql`` without a re-lookup.
    ``None`` for the synthetic time-breakdown column whose field
    name is a derived bucket name (``"created_at_month"``) — the
    emitter reads ``time_breakdown.granularity`` from the plan's
    :class:`Aggregate.time` node instead.
    """

    cube: Cube
    field_name: str
    alias: str
    kind: Literal["dimension", "time", "measure", "computed"]
    field: Measure | Dimension | TimeDimension | None = None
    # Retain view request spelling for a lossless plan -> query reconstruction.
    # field_name/field identify the owning declaration; alias names the output.
    input_ref: str | None = None

    @property
    def provenance(self) -> Provenance:
        """How much this output column can be trusted, derived from
        :attr:`kind`: a catalog measure is ``VERIFIED``, a derived/inline
        measure is ``COMPOSED``, a raw dimension or time bucket is
        ``DIMENSION``."""
        if self.kind == "measure":
            return Provenance.VERIFIED
        if self.kind == "computed":
            return Provenance.COMPOSED
        return Provenance.DIMENSION


@dataclass(frozen=True)
class Scan:
    cube: Cube
    alias: str

    def __repr__(self) -> str:
        return f"Scan({self.cube.name} as {self.alias})"


@dataclass(frozen=True)
class Join:
    left: Cube
    right: Cube
    on: str
    kind: Literal["inner", "left"]
    model: ModelJoin

    def __repr__(self) -> str:
        return f"Join({self.left.name} -> {self.right.name}, kind={self.kind})"


@dataclass(frozen=True)
class Predicate:
    """A predicate that ANDs into the WHERE clause at emission time.

    ``expr`` is the spec tree, not a SQL string.  Holding the tree
    lets plan-level transforms (CNF, pushdown) operate on the
    logical form; the emitter resolves field types and binds values
    when it walks the tree.

    Named ``Predicate`` (not ``Filter``) to avoid colliding with
    :class:`semql.spec.Filter` in the public surface — that name is
    reserved for the spec's predicate value type.
    """

    expr: BoolExpr | Filter

    def __repr__(self) -> str:
        return f"Predicate({self.expr!r})"


@dataclass(frozen=True)
class TimeBreakdown:
    cube: Cube
    field_name: str
    granularity: GranularityLiteral

    def __repr__(self) -> str:
        return f"TimeBreakdown({self.cube.name}.{self.field_name} @ {self.granularity})"


@dataclass(frozen=True)
class Aggregate:
    group_by: list[str]  # cube-qualified refs
    measures: list[str]  # cube-qualified refs
    time: TimeBreakdown | None
    derived: tuple[object, ...]  # InlineDerived list; tuple for hashability

    def __repr__(self) -> str:
        return (
            f"Aggregate(group_by={self.group_by}, measures={self.measures}, "
            f"time={self.time}, derived={list(self.derived)})"
        )


@dataclass(frozen=True)
class Project:
    columns: list[ColumnRef]

    def __repr__(self) -> str:
        cols = ", ".join(f"{c.kind}:{c.alias}" for c in self.columns)
        return f"Project([{cols}])"


@dataclass(frozen=True)
class OrderBy:
    keys: list[tuple[str, Literal["asc", "desc"]]]

    def __repr__(self) -> str:
        return f"OrderBy({self.keys})"


@dataclass(frozen=True)
class Limit:
    limit: int | None
    offset: int | None

    def __repr__(self) -> str:
        return f"Limit(limit={self.limit}, offset={self.offset})"


@dataclass(frozen=True)
class CompareSplit:
    """Compare-mode wrapper.  The plan is a *template* — the emitter
    instantiates it twice with different time-window ranges.

    ``current_range`` is the range from ``plan.time_window``; ``prior_range``
    is either the explicit ``range`` on ``CompareWindow`` (mode='explicit')
    or ``previous_period`` (current_range duration, shifted back).

    The inner ``plan`` is stored once and shared; it's frozen and
    immutable, so a shared reference is safe.
    """

    plan: LogicalPlan
    current_range: tuple[str, str]
    prior_range: tuple[str, str]
    # Existing host-constructed splits with authoritative ranges are explicit
    # unless their producer retains previous-period provenance.
    mode: Literal["previous_period", "explicit"] = "explicit"

    def __repr__(self) -> str:
        return (
            f"CompareSplit(mode={self.mode!r}, current_range={self.current_range}, "
            f"prior_range={self.prior_range})"
        )


@dataclass(frozen=True)
class FactAgg:
    """One fact cube in a :class:`SymmetricAgg`, pre-aggregated to the
    conformed-dimension grain.

    ``key_sql`` is the ``{alias}``-placeholder SQL for the fact's side of
    the join to the shared bridge cube (e.g. ``"{o}.identity_id"``); the
    emitter groups the fact by it and joins fact subqueries on it."""

    cube: Cube
    key_sql: str

    def __repr__(self) -> str:
        return f"FactAgg({self.cube.name}, key={self.key_sql})"


@dataclass(frozen=True)
class SymmetricAgg:
    """Fan-safe multi-fact aggregation. Two or more fact cubes that each
    carry an additive measure and share a conformed bridge cube get
    pre-aggregated to the bridge grain in their own subqueries, then
    FULL OUTER JOINed on the conformed key and joined to the bridge —
    avoiding the chasm-trap cross-product a flat join would produce.

    ``bridge_key_sql`` is the bridge's side of the conformed join
    (e.g. ``"{u}.id"``)."""

    facts: tuple[FactAgg, ...]
    bridge: Cube
    bridge_key_sql: str

    def __repr__(self) -> str:
        facts = ", ".join(f.cube.name for f in self.facts)
        return f"SymmetricAgg(facts=[{facts}], bridge={self.bridge.name})"


# ---------------------------------------------------------------------------
# Top-level plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JoinDiagnostic:
    """A soft observation about how a query's join graph resolved.

    Emitted per non-root target cube the planner routed to. ``target`` is
    that cube's name; ``is_ambiguous`` / ``has_one_to_many`` mirror the
    :class:`JoinPath` flags for the chosen route. Carried on the plan and
    turned into human-readable :attr:`CompiledQuery.warnings` by the
    compiler (W3/ktx-C4) — the plan itself stays neutral about presentation.
    """

    target: str
    is_ambiguous: bool
    has_one_to_many: bool


@dataclass(frozen=True)
class LogicalPlan:
    scans: list[Scan]
    joins: list[Join]
    filters: list[Predicate]
    aggregate: Aggregate | None
    project: Project
    order: OrderBy
    limit: Limit
    touched: list[Cube]
    root: Cube
    time_window: TimeWindow | None
    compare: CompareSplit | None = None
    # Carry-through query state that the emitter still reads from the
    # source ``SemanticQuery`` rather than walking the plan: post-agg
    # ``having`` predicates, named ``segments``, and output
    # ``aliases``.  Held here (tuples for immutability) so the plan is
    # a *lossless* representation of the query — ``compile_plan`` can
    # reconstruct the query faithfully instead of silently dropping
    # them.  Not rendered in ``__repr__`` to
    # keep the plan-snapshot contract stable.
    having: tuple[Filter, ...] = ()
    segments: tuple[str, ...] = ()
    aliases: tuple[tuple[str, str], ...] = ()
    # Multi-fact symmetric aggregation. Set when the query is a
    # conformed-dimension chasm trap the emitter can answer fan-safely
    # (two+ additive-measure facts sharing one bridge cube). ``None`` for
    # every other plan — kept out of ``__repr__`` to preserve the
    # plan-snapshot contract, exactly like ``having`` / ``segments``.
    symmetric: SymmetricAgg | None = None
    # Soft join-graph observations (ambiguous / fan-out routes), one per
    # non-root target the planner resolved. Derived planner state like
    # ``symmetric`` — kept out of ``__repr__`` so the plan-snapshot
    # contract is unchanged. The compiler turns these into
    # ``CompiledQuery.warnings`` (W3/ktx-C4).
    join_diagnostics: tuple[JoinDiagnostic, ...] = ()
    rank: PartitionRank | None = None

    def __repr__(self) -> str:
        lines = [
            f"LogicalPlan(root={self.root.name})",
            f"  scans=[{', '.join(repr(s) for s in self.scans)}]",
            f"  joins=[{', '.join(repr(j) for j in self.joins)}]",
            f"  filters=[{', '.join(repr(f) for f in self.filters)}]",
            f"  aggregate={self.aggregate!r}",
            f"  project={self.project!r}",
            f"  order={self.order!r}",
            f"  limit={self.limit!r}",
            f"  time_window={self.time_window!r}",
            f"  compare={self.compare!r}",
        ]
        if self.rank is not None:
            lines.append(f"  rank={self.rank!r}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def to_logical_plan(
    query: SemanticQuery,
    catalog: dict[str, Cube],
    *,
    views: dict[str, View] | None = None,
    resolved: _ResolvedFields | None = None,
) -> LogicalPlan:
    """Lower a ``SemanticQuery`` to a ``LogicalPlan`` IR.

    This stage handles field resolution, join path discovery, and
    logical structure (aggregation vs ungrouped), but does NOT emit
    backend-specific SQL.

    Pass a pre-computed ``resolved`` (``_ResolvedFields``) to skip
    resolution — used by ``_CompileEnv`` so it can run this
    builder *after* its own resolution pass without redoing the
    work.
    """
    if resolved is None:
        views_map = views or {}
        resolved, diagnostics = walk_query_fields(query, catalog, views_map=views_map)
        if diagnostics:
            lines = [f"  - {d.message}" for d in diagnostics]
            raise CompileError(
                f"SemanticQuery has {len(diagnostics)} resolution errors:\n" + "\n".join(lines)
            )

    if not resolved.touched:
        raise CompileError("Could not determine any cubes from the query.")

    # Route and reconstruct plans with canonical identity. Output naming is
    # carried independently by Project, so a renamed view is not a new axis.
    time_window = query.time_dimension
    time_reference: tuple[str, str] | None = None
    if time_window is not None and resolved.time_cube is not None and resolved.time_dim is not None:
        canonical_time_ref = f"{resolved.time_cube.name}.{resolved.time_dim.name}"
        if time_window.dimension != canonical_time_ref:
            # Output alias keys keep their request meaning. Only references
            # to this renamed input axis follow its canonical declaration.
            if time_window.dimension not in query.aliases:
                time_reference = (time_window.dimension, canonical_time_ref)
            time_window = time_window.model_copy(update={"dimension": canonical_time_ref})

    # 1. Join graph (delegates to the existing BFS helper).
    left_join_cubes = set(query.left_joins)
    cubes_in_from, join_edges = build_join_graph(
        resolved.touched, catalog, left_join_cubes=left_join_cubes
    )
    # Soft join-graph diagnostics: re-walk each resolved route from the same
    # root/forbid-transit the builder used and record ambiguous or fan-out
    # paths. Cheap (join graphs are tiny) and keeps ``build_join_graph``'s
    # return shape untouched.
    join_diagnostics = _collect_join_diagnostics(
        cubes_in_from, resolved.touched, catalog, left_join_cubes
    )

    # 2. Scans & Joins.
    scans = [Scan(cube=c, alias=c.alias) for c in cubes_in_from]
    joins: list[Join] = []
    for left, right, j in join_edges:
        joins.append(
            Join(
                left=left,
                right=right,
                on=j.on,
                kind="left" if right.name in left_join_cubes else "inner",
                model=j,
            )
        )

    # 3. Filters — normalise truth structure, not placement. CNF exposes
    # conjuncts but grants no movement across scope, outer joins or
    # aggregation; consumers must preserve those premises (see cnf.py).
    # A tree already in CNF is rebuilt structurally equal to itself.
    filters: list[Predicate] = [Predicate(expr=to_cnf(f)) for f in query.filters]
    if query.where is not None:
        filters.append(Predicate(expr=to_cnf(query.where)))

    # 4. Aggregate. ``ungrouped=True`` is row-listing mode — no
    # GROUP BY, no measure aggregation; the emitter still needs the
    # Project to render correctly.  In that case ``aggregate`` is
    # None and the emitter skips the GROUP BY stage.
    aggregate: Aggregate | None = None
    if not query.ungrouped:
        time_breakdown: TimeBreakdown | None = None
        if (
            query.time_dimension is not None
            and query.time_dimension.granularity is not None
            and resolved.time_cube is not None
            and resolved.time_dim is not None
        ):
            time_breakdown = TimeBreakdown(
                cube=resolved.time_cube,
                field_name=resolved.time_dim.name,
                granularity=query.time_dimension.granularity,
            )
        aggregate = Aggregate(
            group_by=list(query.dimensions),
            measures=list(query.measures),
            time=time_breakdown,
            derived=tuple(query.derived_measures),
        )

    # 5. Project — ColumnRef per output column.  Carrying kind lets
    # the emitter skip per-column re-derivation.
    collisions = output_column_collisions(
        [dim.name for _, dim in resolved.dim_fields],
        [m.name for _, m in resolved.measure_fields],
    )
    project_cols: list[ColumnRef] = []
    for ref, (cube, dim) in zip(query.dimensions, resolved.dim_fields, strict=True):
        alias = output_alias(cube.name, dim.name, collisions)
        declaration_cube, declaration = resolved.view_declarations.get(ref, (cube, dim))
        project_cols.append(
            ColumnRef(
                cube=declaration_cube,
                field_name=declaration.name,
                alias=alias,
                kind="dimension",
                field=cast(Dimension, declaration),
                input_ref=ref if ref in resolved.view_declarations else None,
            )
        )
    if aggregate is not None and aggregate.time is not None and resolved.time_cube is not None:
        # The time-breakdown column's "field" is the source
        # TimeDimension — the emitter reads the granularity from
        # ``aggregate.time.granularity`` and renders the truncation
        # expression itself.  Carrying the source TimeDimension on
        # the ColumnRef keeps the resolved-field invariant uniform.
        project_cols.append(
            ColumnRef(
                cube=resolved.time_cube,
                field_name=aggregate.time.field_name,
                alias=(
                    f"{resolved.time_output_name or aggregate.time.field_name}_"
                    f"{aggregate.time.granularity}"
                ),
                kind="time",
                field=resolved.time_dim,
            )
        )
    for ref, (cube, m) in zip(query.measures, resolved.measure_fields, strict=True):
        alias = output_alias(cube.name, m.name, collisions)
        declaration_cube, declaration = resolved.view_declarations.get(ref, (cube, m))
        project_cols.append(
            ColumnRef(
                cube=declaration_cube,
                field_name=declaration.name,
                alias=alias,
                kind="measure",
                field=cast(Measure, declaration),
                input_ref=ref if ref in resolved.view_declarations else None,
            )
        )
    project = Project(columns=project_cols)

    if time_reference is not None:
        time_output = next((col for col in project_cols if col.kind == "time"), None)
        if time_output is not None:
            # Ordering/ranking consume grouped output coordinates, not input
            # declarations. The canonical field may itself be a measure alias;
            # the actual time output is unique under the output-alias contract.
            time_reference = (time_reference[0], time_output.alias)

    # 6. Order / Limit. Carry the time-axis rewrite through every reference
    # reconstructed by compile_plan, while Project retains its view label.
    order = OrderBy(
        keys=[
            (
                time_reference[1]
                if time_reference is not None and ref == time_reference[0]
                else ref,
                direction,
            )
            for ref, direction in query.order
        ]
    )
    rank = query.rank
    if time_reference is not None and rank is not None:
        requested, target = time_reference
        if requested in rank.partition_by or any(item.field == requested for item in rank.order_by):
            rank = rank.model_copy(
                update={
                    "partition_by": [
                        target if ref == requested else ref for ref in rank.partition_by
                    ],
                    "order_by": [
                        item.model_copy(update={"field": target})
                        if item.field == requested
                        else item
                        for item in rank.order_by
                    ],
                }
            )
    limit = Limit(limit=query.limit, offset=query.offset)

    # 7. Build the inner LogicalPlan (the template).  When
    # compare-mode wraps it, the outer plan carries the
    # ``CompareSplit`` and a reference to this inner plan.
    inner = LogicalPlan(
        scans=scans,
        joins=joins,
        filters=filters,
        aggregate=aggregate,
        project=project,
        order=order,
        limit=limit,
        touched=resolved.touched,
        root=cubes_in_from[0],
        time_window=time_window,
        having=tuple(query.having),
        segments=tuple(query.segments),
        aliases=tuple(query.aliases.items()),
    )

    # 8. Compare-mode wrapper.  The emitter reads the inner plan
    # twice, binding each range to the inner select it builds.
    compare: CompareSplit | None = None
    if query.compare is not None and query.time_dimension is not None:
        current_range = query.time_dimension.range
        if query.compare.mode == "previous_period":
            # Subtract instants, never offset-local wall clocks. This is also
            # the authoritative interval for emission and physical routing.
            try:
                cs = parse_microsecond_instant(current_range[0]).astimezone(UTC)
                ce = parse_microsecond_instant(current_range[1]).astimezone(UTC)
                prior_start = cs - (ce - cs)
            except (ValueError, OverflowError):
                raise ContractError(
                    "Previous-period comparison cannot represent its UTC intervals. "
                    "Use representable bounds or an explicit comparison range.",
                    reason="comparison_range_unrepresentable",
                    operation="previous_period",
                    stage="compile",
                ) from None
            current_range = (cs.isoformat(), ce.isoformat())
            prior_range: tuple[str, str] = (prior_start.isoformat(), cs.isoformat())
        else:
            assert query.compare.range is not None
            prior_range = query.compare.range
        compare = CompareSplit(
            plan=inner,
            current_range=current_range,
            prior_range=prior_range,
            mode=query.compare.mode,
        )

    symmetric = _detect_symmetric_agg(query, resolved, join_edges, cubes_in_from)

    return LogicalPlan(
        scans=scans,
        joins=joins,
        filters=filters,
        aggregate=aggregate,
        project=project,
        order=order,
        limit=limit,
        touched=resolved.touched,
        root=cubes_in_from[0],
        time_window=time_window,
        compare=compare,
        having=tuple(query.having),
        segments=tuple(query.segments),
        aliases=tuple(query.aliases.items()),
        symmetric=symmetric,
        rank=rank,
        join_diagnostics=join_diagnostics,
    )


# Conformed-key join shape the symmetric detector understands: a single
# ``{a}.col = {b}.col`` equality. Anything more complex falls back to the
# chasm-trap refusal in ``_check_fan_out``.
_CONFORMED_KEY_RE = re.compile(
    r"^\s*\{(?P<a_alias>\w+)\}\.(?P<a_col>\w+)\s*=\s*\{(?P<b_alias>\w+)\}\.(?P<b_col>\w+)\s*$"
)


def _detect_symmetric_agg(
    query: SemanticQuery,
    resolved: _ResolvedFields,
    join_edges: list[tuple[Cube, Cube, ModelJoin]],
    cubes_in_from: list[Cube],
) -> SymmetricAgg | None:
    """Recognise the fan-safe multi-fact shape, or ``None`` to fall back
    to the chasm-trap refusal.

    Matches only the conservative v1 shape: two or more fact cubes that
    each carry an additive (``sum`` / ``count``) measure and are all the
    *many* side of a join to one shared bridge cube; that bridge is the
    only non-fact cube; dimensions (if any) are on the bridge; no time
    breakdown, no where-tree, derived measures, segments, having,
    compare, or ungrouped. Every excluded shape stays a refusal so the
    emitter never has to handle a half-supported query.

    Rewrite premises: declared many-to-one keys/cardinality are trusted,
    not runtime uniqueness evidence. Each fact retains its own filtered,
    authorized row bag before aggregation; facts are not value-deduplicated.
    The population is keys observed in at least one fact and admitted by the
    bridge, not the entire bridge universe. Never move a fact predicate
    after its aggregation or turn a bridge predicate into a fact filter."""
    if (
        query.ungrouped
        or query.where is not None
        or query.derived_measures
        or query.segments
        or query.having
        or query.compare is not None
        or query.time_dimension is not None
    ):
        return None

    # Fact cubes = distinct cubes carrying a measure. All measures must be
    # additive; a non-additive measure (avg / count_distinct / …) is left
    # to the refusal so we never mix a handled and unhandled measure.
    fact_names: list[str] = []
    fact_by_name: dict[str, Cube] = {}
    for cube, m in resolved.measure_fields:
        if m.agg not in FAN_OUT_SENSITIVE_AGGS:
            return None
        if cube.name not in fact_by_name:
            fact_by_name[cube.name] = cube
            fact_names.append(cube.name)
    if len(fact_names) < 2:
        return None

    # ``parents[X]`` = cubes X joins to on its many side (same basis the
    # chasm-trap guard uses). The bridge is a cube every fact shares as a
    # many-side parent.
    parents: dict[str, set[str]] = {}
    on_by_pair: dict[tuple[str, str], str] = {}
    for left, right, join in join_edges:
        names = {left.name, right.name}
        if join.to not in names or len(names) != 2:
            continue
        declarer = (names - {join.to}).pop()
        on_by_pair[(declarer, join.to)] = join.on
        if join.relationship == "many_to_one":
            parents.setdefault(declarer, set()).add(join.to)
        elif join.relationship == "one_to_many":
            parents.setdefault(join.to, set()).add(declarer)

    shared: set[str] = set(parents.get(fact_names[0], set()))
    for name in fact_names[1:]:
        shared &= parents.get(name, set())
    shared -= set(fact_names)
    if len(shared) != 1:
        return None
    bridge_name = next(iter(shared))
    bridge = next((c for c in cubes_in_from if c.name == bridge_name), None)
    if bridge is None:
        return None

    # The bridge must be the *only* non-fact cube; another joined cube
    # would change the row grain in ways this v1 emit path doesn't model.
    if {c.name for c in cubes_in_from} != set(fact_names) | {bridge_name}:
        return None

    # Every projected dimension must live on the bridge.
    if any(cube.name != bridge_name for cube, _dim in resolved.dim_fields):
        return None

    # Parse each fact↔bridge conformed key from the declared join ``on``.
    facts: list[FactAgg] = []
    bridge_key_sql: str | None = None
    for name in fact_names:
        on = on_by_pair.get((name, bridge_name))
        if on is None:
            return None
        match = _CONFORMED_KEY_RE.match(on)
        if match is None:
            return None
        fact_cube = fact_by_name[name]
        groups = match.groupdict()
        aliases = {groups["a_alias"]: groups["a_col"], groups["b_alias"]: groups["b_col"]}
        if fact_cube.alias not in aliases or bridge.alias not in aliases:
            return None
        fact_key_sql = f"{{{fact_cube.alias}}}.{aliases[fact_cube.alias]}"
        this_bridge_key = f"{{{bridge.alias}}}.{aliases[bridge.alias]}"
        if bridge_key_sql is None:
            bridge_key_sql = this_bridge_key
        elif bridge_key_sql != this_bridge_key:
            # Facts conform on different bridge columns — out of scope.
            return None
        facts.append(FactAgg(cube=fact_cube, key_sql=fact_key_sql))

    if bridge_key_sql is None:
        return None
    return SymmetricAgg(facts=tuple(facts), bridge=bridge, bridge_key_sql=bridge_key_sql)


def output_column_collisions(
    dim_field_names: Sequence[str],
    measure_field_names: Sequence[str],
) -> set[str]:
    """Resolved field names that appear more than once across the
    projected dimensions + measures.

    The collision set is computed on *resolved field names* — not the
    query's ref locals — so referencing a dimension by an input-alias
    (``orders.territory`` for the ``region`` dimension) can't defeat the
    prefix. This is the single basis shared by the plan's projection and
    the emitter; the convention used to exist twice."""
    counts = Counter([*dim_field_names, *measure_field_names])
    return {n for n, c in counts.items() if c > 1}


def output_alias(cube_name: str, field_name: str, collisions: set[str]) -> str:
    """The output-column alias for a projected field: cube-prefixed when
    the field name collides across cubes, else the bare field name."""
    return f"{cube_name}_{field_name}" if field_name in collisions else field_name


# ---------------------------------------------------------------------------
# Graph helpers (unchanged)
# ---------------------------------------------------------------------------


def _collect_join_diagnostics(
    cubes_in_from: list[Cube],
    touched: list[Cube],
    catalog: dict[str, Cube],
    left_join_cubes: set[str],
) -> tuple[JoinDiagnostic, ...]:
    """Re-resolve each touched target from the FROM root and record the
    ambiguous / fan-out routes, mirroring :func:`build_join_graph`'s own
    root choice (``cubes_in_from[0]``) and transit rules so the diagnostics
    describe the *same* routes the planner emitted. A single-cube query (no
    joins) yields nothing."""
    if len(cubes_in_from) < 2:
        return ()
    root = cubes_in_from[0]
    forbid = frozenset(left_join_cubes)
    diags: list[JoinDiagnostic] = []
    for c in touched:
        if c.name == root.name:
            continue
        try:
            jp = find_join_path_detailed(root.name, c.name, catalog, forbid_transit=forbid)
        except JoinPathError:
            continue  # a target reachable only via re-rooting — build_join_graph owns that error
        if jp.is_ambiguous or jp.has_one_to_many:
            diags.append(
                JoinDiagnostic(
                    target=c.name,
                    is_ambiguous=jp.is_ambiguous,
                    has_one_to_many=jp.has_one_to_many,
                )
            )
    return tuple(diags)


def build_join_graph(
    touched: list[Cube],
    catalog: dict[str, Cube],
    *,
    left_join_cubes: set[str] | None = None,
) -> tuple[list[Cube], list[tuple[Cube, Cube, ModelJoin]]]:
    left_set: set[str] = left_join_cubes or set()
    # Root the FROM clause at a cube that is *not* left-joined, so the
    # left-joined cubes land on the ``right`` side of an edge and the
    # logical plan stamps them ``kind="left"`` (the spine pattern: keep
    # all root rows, optionally match the fact). Falls back to the first
    # touched cube when none qualifies — unchanged for the no-left-join
    # default, where every edge is an inner join.
    root = next((c for c in touched if c.name not in left_set), touched[0])
    rerooted = bool(left_set) and root.name != touched[0].name
    join_edges: list[tuple[Cube, Cube, ModelJoin]] = []
    cubes_in_from: list[Cube] = [root]
    for c in touched:
        if c is root:
            continue
        try:
            # Always bidirectional: the join graph is undirected for
            # reachability, and the weighted Dijkstra penalises fan-out
            # rather than relying on declaration direction. This lets a
            # child-cube measure resolve against a parent-cube dimension
            # even when only the parent declares the join. ``forbid_transit``
            # still bars routing a target *through* a LEFT-joined cube — the
            # chasm-trap protection the spine pattern depends on.
            path = find_join_path(root.name, c.name, catalog, forbid_transit=frozenset(left_set))
        except JoinPathError:
            # When ``left_joins`` re-rooted the FROM clause off ``touched[0]``,
            # a non-left target that the *un*-re-rooted root could have reached
            # is now stranded because it sits only behind a left-joined cube
            # (e.g. spine → left-fact → target). Such a target would emit NULL
            # dimensions for unmatched spine rows, so refuse with the real
            # cause rather than a bare "no join path". A target that the old
            # root also could not reach is a genuine no-path — let it stand.
            if (
                rerooted
                and c.name not in left_set
                and _old_root_reached(touched[0].name, c.name, catalog, frozenset(left_set))
            ):
                raise CompileError(
                    f"Cannot place cube {c.name!r} in this query: ``left_joins`` "
                    f"({', '.join(sorted(left_set))}) forces the FROM root to "
                    f"{root.name!r}, but {c.name!r} is only reachable through a "
                    "left-joined cube. A cube reached only via a LEFT-joined cube "
                    "produces NULL dimensions for unmatched spine rows. Drop the "
                    f"intermediate cube from left_joins, or declare a direct join "
                    f"to {c.name!r}."
                ) from None
            raise
        cursor = root
        for next_name, j in path:
            tgt = catalog[next_name]
            if tgt not in cubes_in_from:
                join_edges.append((cursor, tgt, j))
                cubes_in_from.append(tgt)
            cursor = tgt
    return cubes_in_from, join_edges


def _old_root_reached(
    old_root: str, target: str, catalog: dict[str, Cube], forbid_transit: frozenset[str]
) -> bool:
    """Whether the un-re-rooted root (``touched[0]``) could reach ``target``
    under the same transit rules the live walk used. Distinguishes a target
    stranded by the ``left_joins`` re-root from a genuine no-path."""
    try:
        find_join_path(old_root, target, catalog, forbid_transit=forbid_transit)
    except JoinPathError:
        return False
    return True


# Dijkstra edge weight for a join traversal that fans out the source rows
# (moves toward the "many" side). A SUM/COUNT across such an edge
# over-counts, so the planner prefers fan-out-free routes by an order of
# magnitude — the ktx M2 cost model (docs/specs/ktx-ports.md C6).
_FAN_OUT_EDGE_WEIGHT = 10
_SAFE_EDGE_WEIGHT = 1


def _edge_weight(relationship: str, *, forward: bool) -> int:
    """Cost of traversing one join edge in a given direction.

    ``relationship`` is declared from the declaring cube to ``Join.to``:
    ``many_to_one`` means the declarer is the "many" side; ``one_to_many``
    means ``Join.to`` is. An edge fans out — and so costs
    ``_FAN_OUT_EDGE_WEIGHT`` — when the traversal moves *toward* the many
    side:

    - forward (declarer → to): fans out iff ``one_to_many``;
    - reverse (to → declarer): fans out iff ``many_to_one``.

    ``one_to_one`` never fans out. This is the single fan-out model shared
    with ``_check_fan_out`` and the cost planner."""
    fans_out = (relationship == "one_to_many") if forward else (relationship == "many_to_one")
    return _FAN_OUT_EDGE_WEIGHT if fans_out else _SAFE_EDGE_WEIGHT


@dataclass(frozen=True)
class JoinPath:
    """A resolved join route between two cubes, with cost-model metadata.

    ``edges`` is the chosen shortest route as ``((next_cube, join), ...)``
    from root to target — the same shape :func:`find_join_path` returns,
    empty when root == target.

    ``is_ambiguous`` is True when two or more *distinct* minimum-cost paths
    connect the cubes. The planner still returns one route (its
    deterministic tie-break), but an ambiguous flag means the catalog is
    under-specified: two equally-cheap join routes carry the same measure
    to the same dimension, and which one the compiler picked is an
    implementation detail rather than a modelled decision. Callers surface
    this as a soft warning (W3/C4).

    ``has_one_to_many`` is True when any edge on the chosen route traverses
    toward the "many" side (fans out per :func:`_edge_weight`) — the signal
    that a SUM/COUNT carried across it may over-count.
    """

    edges: tuple[tuple[str, ModelJoin], ...]
    is_ambiguous: bool
    has_one_to_many: bool


def find_join_path(
    root: str,
    target: str,
    catalog: dict[str, Cube],
    *,
    bidirectional: bool = True,
    forbid_transit: frozenset[str] = frozenset(),
) -> list[tuple[str, ModelJoin]]:
    """Weighted shortest join path from ``root`` to ``target`` (Dijkstra).

    Thin unwrapper over :func:`find_join_path_detailed`: returns just the
    chosen route as ``[(next_cube, join), ...]``. Prefer the detailed form
    when you also need the ambiguity / fan-out flags. Raises
    :class:`JoinPathError` if no path exists."""
    return list(
        find_join_path_detailed(
            root, target, catalog, bidirectional=bidirectional, forbid_transit=forbid_transit
        ).edges
    )


def find_join_path_detailed(
    root: str,
    target: str,
    catalog: dict[str, Cube],
    *,
    bidirectional: bool = True,
    forbid_transit: frozenset[str] = frozenset(),
) -> JoinPath:
    """Weighted shortest join path (Dijkstra) with ambiguity + fan-out flags.

    The join graph is undirected for *reachability* — a catalog join is
    declared on one cube but resolves a query from either side, so a
    measure on the "many" child aggregated by a dimension on the "one"
    parent finds its path even though only the parent declares the join
    (``bidirectional=True``, the default). Edges are *weighted* by fan-out
    (:func:`_edge_weight`), so when several paths connect the cubes the
    planner picks the one that doesn't multiply rows.

    ``forbid_transit`` names cubes a path may *end* at but must not pass
    *through* — the LEFT-joined cubes. A non-left target reachable only by
    transiting a left-joined cube would emit NULL dimensions for unmatched
    spine rows (the chasm trap); forbidding transit makes that path
    disappear so the caller refuses rather than emit it. The ``root`` is a
    starting point, never a transit, so it is always free to expand.

    Returns a :class:`JoinPath`; raises :class:`JoinPathError` if no path
    exists. Alongside the shortest route it reports:

    - ``is_ambiguous`` — whether two or more distinct minimum-cost routes
      exist (counted with a standard shortest-path count over the Dijkstra
      settle order; every edge weight is ≥ 1 so a node settles only after
      all its equal-or-shorter predecessors, making the count exact);
    - ``has_one_to_many`` — whether any chosen edge fans out."""
    if root == target:
        return JoinPath(edges=(), is_ambiguous=False, has_one_to_many=False)
    # Build the weighted adjacency once: forward edges from every declared
    # join, plus reverse edges when traversal is allowed both ways.
    adj: dict[str, list[tuple[str, ModelJoin, int]]] = {}
    for name, cube in catalog.items():
        for j in cube.joins:
            adj.setdefault(name, []).append((j.to, j, _edge_weight(j.relationship, forward=True)))
            if bidirectional:
                adj.setdefault(j.to, []).append(
                    (name, j, _edge_weight(j.relationship, forward=False))
                )
    # Dijkstra with predecessor tracking + shortest-path counting. The
    # monotonic ``order`` counter is the heap tie-breaker so it never
    # compares the ``str`` payload against equal-distance frontiers in a
    # nondeterministic way; ``prev`` is set only on a *strictly* improving
    # relaxation, so the chosen representative route is stable. ``count``
    # tallies distinct minimum-cost routes: reset on improvement, summed on
    # an equal-cost tie.
    best: dict[str, int] = {root: 0}
    count: dict[str, int] = {root: 1}
    prev: dict[str, tuple[str, ModelJoin, int]] = {}
    order = 0
    pq: list[tuple[int, int, str]] = [(0, order, root)]
    while pq:
        dist, _, current = heapq.heappop(pq)
        if dist > best.get(current, dist):
            continue
        # A LEFT-joined cube may be an endpoint but not a through-node: don't
        # expand its neighbours (unless it's the root we started from).
        if current in forbid_transit and current != root:
            continue
        for neighbour, join, weight in adj.get(current, ()):
            new_dist = dist + weight
            prior = best.get(neighbour)
            if prior is None or new_dist < prior:
                best[neighbour] = new_dist
                count[neighbour] = count[current]
                prev[neighbour] = (current, join, weight)
                order += 1
                heapq.heappush(pq, (new_dist, order, neighbour))
            elif new_dist == prior:
                count[neighbour] += count[current]
    if target not in best:
        raise JoinPathError(
            f"No join path from cube {root!r} to {target!r}. "
            "Declare a Join in the catalog or restructure the query.",
            root_cube=root,
            target_cube=target,
        )
    # Reconstruct the chosen route back-to-front via ``prev``.
    edges_rev: list[tuple[str, ModelJoin]] = []
    has_one_to_many = False
    node = target
    while node != root:
        pred, join, weight = prev[node]
        edges_rev.append((node, join))
        if weight == _FAN_OUT_EDGE_WEIGHT:
            has_one_to_many = True
        node = pred
    return JoinPath(
        edges=tuple(reversed(edges_rev)),
        is_ambiguous=count.get(target, 0) >= 2,
        has_one_to_many=has_one_to_many,
    )


# ---------------------------------------------------------------------------
# Plan→plan transforms
# ---------------------------------------------------------------------------


def apply_rollup_to_plan(
    plan: LogicalPlan,
    cube: Cube,
    rollup: Rollup,
) -> LogicalPlan:
    """Return a new ``LogicalPlan`` with the matched ``Scan`` rewritten
    to read the rollup's physical table.

    The original plan and the original catalog are untouched.  The
    transformed plan carries a synthetic Cube — a model_copy of the
    original with ``table`` pointing at the rollup and field SQLs
    rewritten to the rollup's bucketed columns.

    The transform is paired with the existing ``pick_rollup`` selector
    (in ``semql.rollup``) — the caller is expected to have already
    verified the rollup covers the query.  The transform itself does
    not re-verify; it just performs the structural rewrite.

    The synthetic Cube uses the same name and alias as the original
    so downstream emission sees an unchanged view of "this is the
    orders cube" — the only difference is where the FROM points and
    which columns the field SQLs reference.
    """
    # Build the synthetic cube (the rewrite of `cube` reading the
    # rollup table).  Mirrors ``apply_rollup`` in semql.rollup but
    # the result is a *single cube value* — we don't touch a
    # catalog dict.
    alias = cube.alias
    new_measures: list[Measure] = []
    for m in cube.measures:
        if m.name in rollup.measures:
            new_measures.append(m.model_copy(update={"sql": f"{{{alias}}}.{m.name}"}))

    new_dims: list[Dimension] = []
    for d in cube.dimensions:
        if d.name in rollup.dimensions:
            new_dims.append(d.model_copy(update={"sql": f"{{{alias}}}.{d.name}"}))

    new_time_dims: list[TimeDimension] = []
    if rollup.time_dimension is not None and rollup.granularity is not None:
        bucket_col = f"{rollup.time_dimension}_{rollup.granularity}"
        for td in cube.time_dimensions:
            if td.name == rollup.time_dimension:
                new_time_dims.append(
                    td.model_copy(
                        update={
                            "sql": f"{{{alias}}}.{bucket_col}",
                            "granularities": (rollup.granularity,),
                        }
                    )
                )

    new_cube = cube.model_copy(
        update={
            "table": rollup.physical_table,
            "source": None,
            "measures": new_measures,
            "dimensions": new_dims,
            "time_dimensions": new_time_dims,
            "joins": [],
            "segments": [],
            "rollups": [],
        }
    )

    # Replace the matched Scan with a Scan reading the synthetic
    # cube.  Scans are matched by cube name — the caller's
    # pick_rollup already verified the query references this cube.
    new_scans: list[Scan] = []
    for scan in plan.scans:
        if scan.cube.name == cube.name:
            new_scans.append(Scan(cube=new_cube, alias=scan.alias))
        else:
            new_scans.append(scan)

    # Joins in the plan reference the original cube by name in their
    # ``left`` / ``right`` slots.  A rollup routing applies only when
    # the cube is single (Phase 1 — ``pick_rollup`` refuses
    # multi-cube queries), so the joins list is empty in practice.
    # We still rebuild it defensively to keep the dataclass
    # invariants intact.
    new_joins: list[Join] = list(plan.joins)

    return replace(plan, scans=new_scans, joins=new_joins)


def partition_scans(plan: LogicalPlan) -> dict[Dialect, LogicalPlan]:
    """Partition a ``LogicalPlan`` by the backend of each ``Scan``'s cube.

    Returns a dict keyed by ``Dialect`` whose values are fresh
    ``LogicalPlan`` instances, each containing only the scans /
    joins that touch cubes on that backend.  Cross-backend joins in
    the original plan are dropped from the per-partition output
    (the federation merge step stitches the per-partition fragments
    together via ``MergeSpec`` and ``BridgeJoin``).

    A single-backend plan returns a one-entry dict whose value is
    the input plan (no rewrap needed for the common case).

    This helper partitions source topology only. Filters, projections and
    aggregate state are not routed, so its multi-backend outputs are not
    independently executable fragments. The federation builder separately
    owns predicate assignment, residual dependencies and merge semantics.
    """
    by_dialect: dict[Dialect, list[Scan]] = {}
    for scan in plan.scans:
        by_dialect.setdefault(scan.cube.dialect, []).append(scan)

    if len(by_dialect) == 1:
        (single,) = by_dialect.values()
        # Single-backend: no partitioning needed.
        return {single[0].cube.dialect: plan}

    out: dict[Dialect, LogicalPlan] = {}
    for dialect, scans in by_dialect.items():
        scanned_names = {s.cube.name for s in scans}
        # Joins touching this partition: only ones whose BOTH sides
        # are on this backend are kept.  Cross-backend joins are
        # bridges handled by the merge step.
        kept_joins = [
            j for j in plan.joins if j.left.name in scanned_names and j.right.name in scanned_names
        ]
        # This helper partitions source topology only: filters and projections
        # are deliberately unchanged. It is not an executable fragment router.
        # The federation builder must separately assign predicates/dependencies
        # and preserve join null extension and aggregation stage.
        out[dialect] = replace(plan, scans=scans, joins=kept_joins)
    return out


def physical_sources_for_plan(plan: LogicalPlan, cube: Cube) -> list[TimePartitionedSource]:
    """Retain sources needed by either comparison arm, in declaration order.

    CompareSplit owns period calculation. Both native emission and the plan
    transform consume its effective ranges without widening across the gap
    or dropping the separate row-level predicates for current and prior.
    """
    window = plan.time_window
    if plan.compare is None or window is None:
        return select_physical_sources(cube, window)
    names = {
        source.name
        for bounds in (plan.compare.current_range, plan.compare.prior_range)
        for source in select_physical_sources(cube, window.model_copy(update={"range": bounds}))
    }
    return [source for source in cube.physical_sources if source.name in names]


def apply_partition_to_plan(plan: LogicalPlan, cube: Cube) -> LogicalPlan:
    """Route a time-partitioned cube through the matching physical
    sources. Pure plan→plan transform.

    Mirrors :func:`apply_rollup_to_plan` in shape — the matched
    ``Scan`` is replaced with a ``Scan`` whose cube is a fresh
    :meth:`Cube.model_copy` carrying a :class:`PartitionedScan` on its
    ``partitioned_scan`` slot. The cube retains its canonical
    ``physical_sources`` and ``time_partition`` declaration; emission
    uses that declaration with the plan's time window to read the
    selected physical tables.

    The original cube, the original catalog, and the input plan
    are all untouched.  A future plan transform can keep
    inspecting the "un-routed" path without confusing it with the
    routed one.

    Empty-match case: when no source's range intersects the
    query's ``TimeWindow.range``, the synthetic cube carries
    ``PartitionedScan(is_empty=True)`` and the emitter emits a
    zero-row subquery (``SELECT 1 WHERE FALSE``) so the outer
    query predicates still apply and the result is empty by
    construction.
    """
    # Late import — partition module imports model; logical is the
    # other side of the cycle.  The function is invoked after both
    # modules are fully imported (the test harness / catalog
    # construction always happens after the import graph is
    # complete).
    if not cube.physical_sources:
        raise ValueError(
            f"apply_partition_to_plan: cube {cube.name!r} has no "
            f"physical_sources — nothing to route."
        )
    if cube.time_partition is None:
        raise ValueError(
            f"apply_partition_to_plan: cube {cube.name!r} declares "
            f"physical_sources but no time_partition."
        )

    matched = physical_sources_for_plan(plan, cube)
    if not matched:
        partitioned = PartitionedScan(sources=(), is_empty=True)
    else:
        # Stable ordering — same source declaration order on every
        # call.  ``select_physical_sources`` already returns
        # declaration order, but enforce it again for the
        # contract.
        ordered = tuple(next(s for s in cube.physical_sources if s.name == m.name) for m in matched)
        partitioned = PartitionedScan(sources=ordered, is_empty=False)

    # The routed metadata supplements, but does not replace, the
    # cube's canonical physical_sources/time_partition declaration.
    # The source-consistency validators require that declaration, and
    # the emitter uses it to resolve the matched partition tables.
    new_cube = cube.model_copy(update={"partitioned_scan": partitioned})

    new_scans: list[Scan] = []
    for scan in plan.scans:
        if scan.cube.name == cube.name:
            new_scans.append(Scan(cube=new_cube, alias=scan.alias))
        else:
            new_scans.append(scan)

    return replace(plan, scans=new_scans)


__all__ = [
    "Aggregate",
    "ColumnRef",
    "CompareSplit",
    "Join",
    "JoinDiagnostic",
    "JoinPath",
    "Limit",
    "LogicalPlan",
    "OrderBy",
    "Predicate",
    "Project",
    "Rollup",  # re-export for callers of apply_rollup_to_plan
    "Scan",
    "TimeBreakdown",
    "apply_partition_to_plan",
    "physical_sources_for_plan",
    "apply_rollup_to_plan",
    "find_join_path",
    "find_join_path_detailed",
    "partition_scans",
    "to_logical_plan",
]
