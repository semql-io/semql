"""Cross-source compilation: emit per-backend fragments + a structured
merge plan when a query's touched cubes span backends.

The sans-io counterpart of :func:`semql.compile.compile_query` for
federated queries. Each fragment is a normal :class:`CompiledQuery` for
its backend; the cross-fragment merge is described structurally by
:class:`MergeSpec` (dimensions, bridge joins, per-measure re-aggregation
recipes, residual predicates). This module is dialect-agnostic — it
emits no merge SQL. The executor's package (``semql_engine.merge``)
renders the spec to DuckDB SQL, the federation lingua franca; a custom
executor may consume the spec however it likes.

v1 restrictions, refused with :class:`FederationError`:

- Measures must live on a single "primary" backend partition. Dim
  cubes on other backends contribute lookup attributes only. The one
  exception is cross-backend *symmetric aggregation*: two or more
  additive (``sum`` / ``count``) measures on different backends that
  all conform to one shared bridge cube and group by a bridge
  dimension. Those pre-aggregate per fact on their own backend and
  LEFT-join onto the bridge at the merge — fan-safe because each fact
  reaches the grouping grain before the cross-fragment join (see
  :func:`_detect_cross_backend_symmetric`).
- Bridge joins between partitions must be equality on a single column
  pair, with both sides declared as ``Dimension``\\s on their cubes
  (the federation layer cannot project columns the catalog hasn't
  named).
- ``q.compare`` and explicit ``q.left_joins`` are not supported across
  backends. Lookup bridges preserve primary rows via LEFT joins.
- Aggregations: ``sum`` / ``count`` distribute (sum-of-sums at merge);
  ``avg`` is decomposed into ``(sum, count)`` in the primary fragment
  and recomposed at the merge step. ``count_distinct`` / ``min`` /
  ``max`` / ``ratio`` need raw rows; refused in sans-io. The in-process
  executor (``semql_engine``) can handle these via raw-row streaming —
  call it via its own helper instead.

Single-backend queries should call :func:`compile_query` directly.
:func:`compile_federated_query` will also succeed on single-backend
queries (returning a degenerate one-fragment plan), but the simpler
type is preferred whenever federation isn't needed.

Predicate placement contract: CNF is a truth-preserving decomposition, not
a pushdown license. Primary-only clauses filter the preserved fragment.
Foreign-only conjunctions may also filter their owning fragment when they
reject an all-NULL extended row; every non-primary clause still remains
after merge joins, before merge aggregation. Their dependencies must survive
fragment projection/grouping. Pushing a NULL-accepting foreign conjunction
would manufacture qualifying unmatched rows from rejected existing matches.
Authorization stays inside each owning fragment. Distributive refinement
of the primary grain must retain residual dependencies and recompose the
supported aggregate states; raw_rows retains the full source bag. Trusted
catalog key/cardinality premises still apply; no runtime probes or arbitrary
volatile/unsafe SQL evaluation-order guarantee is implied.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from decimal import Decimal
from itertools import chain
from typing import TYPE_CHECKING, Literal, Protocol, cast, final, get_args

from semql._resolve import (
    _ResolvedFields,
    field_reference_matches,
    find_field,
    resolve_field,
    resolve_query_fields,
)
from semql.analysis import (
    CatalogContext,
    SemanticAnalysis,
    SemanticAssumption,
    SemanticDerivation,
    SemanticJoin,
    build_analysis,
)
from semql.backend import dialect_for
from semql.cnf import to_cnf as core_to_cnf
from semql.compile import (
    ColumnMeta,
    CompiledQuery,
    _humanize,  # pyright: ignore[reportPrivateUsage]
    _validate_query_invariants,  # pyright: ignore[reportPrivateUsage]
    compile_federated_fragment,
    compile_query,
    field_is_masked,
    infer_measure_storage_type,
    uses_builtin_clickhouse_placeholder,
    visible_query_catalog,
)
from semql.errors import CompileError, FederationError
from semql.logical import (
    FactAgg,
    SymmetricAgg,
    output_alias,
    output_column_collisions,
    to_logical_plan,
)
from semql.model import Cube, Dialect, Dimension, Join, Measure, Segment, TimeDimension
from semql.refs import cube_of, field_of, is_qualified
from semql.spec import BoolExpr, DecimalLiteral, Filter, FilterOp, SemanticQuery, TimeWindow

FederationMode = Literal["distributive", "raw_rows"]
"""Federation compile-path selector.

- ``"distributive"`` (default) — fragments aggregate locally (SUM /
  COUNT / decomposed AVG); merge re-aggregates with SUM. Refuses
  ``count_distinct`` / ``min`` / ``max`` / ``ratio`` because they
  don't distribute under SUM.
- ``"raw_rows"`` — fragments emit ungrouped rows; merge applies the
  full aggregation. Lifts the non-distributive-agg restriction.
  Costs more bytes (full join cardinality on the wire) so callers
  should opt in deliberately.

Both modes apply ``having`` at the merge, against the re-aggregated
measure aliases (binary comparison ops only).
"""

if TYPE_CHECKING:
    from semql.backend import DialectStrategy
    from semql.introspect import PolicyFn, ScopeFn
    from semql.model import AuthContext, View


# ---------------------------------------------------------------------------
# Public IR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FragmentColumn:
    fragment_index: int  # 0-based into FederatedPlan.fragments
    column_name: str  # name in that fragment's output


@dataclass(frozen=True)
class BridgeJoin:
    left: FragmentColumn
    right: FragmentColumn
    # ``left`` preserves host rows; request WHERE predicates remain post-join
    # residuals, never a reason to promote a lookup join. ``inner`` and
    # ``full_outer`` remain representable for explicit physical merge plans.
    join_kind: Literal["left", "inner", "full_outer"] = "left"


@dataclass(frozen=True)
class DimensionOutput:
    output_name: str
    sources: list[FragmentColumn]  # COALESCE order for full-outer
    column_meta: ColumnMeta
    # Time bucketing grain, set only for a time dimension the *merge*
    # buckets (raw_rows mode renders ``date_trunc(grain, source)``).
    # ``None`` for ordinary dimensions and for distributive-mode time
    # columns, which the fragment already bucketed — those pass through
    # under their own name. Carried on the spec so a renderer can
    # reconstruct the bucket without the original SemanticQuery.
    time_grain: str | None = None


# How the merge re-aggregates a measure column. Spans both federation
# modes: distributive folds count into ``sum`` (fragment pre-counted),
# while raw_rows streams the un-aggregated source and applies the real
# aggregate at the merge — so the raw aggregates (``avg``, the
# percentiles) appear here too. Every value is a recipe a renderer can
# turn into a merge-side expression from the ``*_source`` columns alone.
MergeAgg = Literal[
    "sum",  # SUM(source)
    "count",  # COUNT(source) -- raw_rows
    "count_recomposed",  # COALESCE(SUM(partial_count), 0)
    "min",  # MIN(source)
    "max",  # MAX(source)
    "avg",  # AVG(source) -- raw_rows
    "count_distinct",  # COUNT(DISTINCT source)
    "median",  # PERCENTILE_CONT(0.5)  -- raw_rows
    "p75",  # PERCENTILE_CONT(0.75) -- raw_rows
    "p90",  # PERCENTILE_CONT(0.90) -- raw_rows
    "p95",  # PERCENTILE_CONT(0.95) -- raw_rows
    "avg_recomposed",  # SUM(sum_src) / NULLIF(SUM(cnt_src), 0)
    "ratio",  # agg(num) / NULLIF(agg(den), 0)
    "passthrough",  # single-fragment; no re-aggregation
    "masked",  # final constant after aggregation; never an aggregate of raw inputs
]


@dataclass(frozen=True)
class MeasureOutput:
    output_name: str
    merge_agg: MergeAgg
    column_meta: ColumnMeta
    source: FragmentColumn | None = None
    sum_source: FragmentColumn | None = None  # avg_recomposed
    count_source: FragmentColumn | None = None  # avg_recomposed
    numerator: FragmentColumn | None = None  # ratio
    denominator: FragmentColumn | None = None  # ratio
    # Per-side aggregates for ``ratio`` — the merge applies these to the
    # raw numerator / denominator columns before dividing. ``None`` for
    # every other ``merge_agg``.
    numerator_agg: MergeAgg | None = None
    denominator_agg: MergeAgg | None = None
    # Final projection mask, never an input to aggregation. ``column_meta.masked``
    # distinguishes a NULL mask from an unmasked output. Custom values retain
    # compile_query's string-literal semantics.
    mask_value: str | None = None


# The aggregates a raw-rows fragment streams un-applied for the merge to
# apply. Every member is a ``MergeAgg`` literal; the set is the merge's
# supported raw aggregates (``ratio`` recomposes from these, never
# itself). Used to narrow a cube measure's ``agg`` string into the typed
# ``MergeAgg`` recorded on the spec — replaces the old ``type: ignore``.
_RAW_MERGE_AGGS: frozenset[str] = frozenset(
    {"sum", "count", "count_distinct", "avg", "min", "max", "median", "p75", "p90", "p95"}
)


def _as_merge_agg(agg: str) -> MergeAgg:
    if agg not in _RAW_MERGE_AGGS:
        raise FederationError(
            f"agg={agg!r} has no raw-rows merge recipe.", reason="unsupported_agg"
        )
    return cast("MergeAgg", agg)


# A cross-partition residual clause resolved to fragment coordinates.
# Each literal is ``(negated, fragment_index, column_name, op, values)``.
# ``op`` is a query filter operation or the internal ``is_true`` /
# ``is_not_false`` total Boolean tests for protected NULL-test projections.
# A clause is an OR of literals; the spec holds an AND of clauses. Plain
# hashable tuples so :class:`MergeSpec` stays frozen, and self-contained
# so a renderer emits the post-join WHERE with no catalog lookup.
_ResolvedCrossLiteral = tuple[bool, int, str, str, tuple[object, ...]]
_ResolvedCrossClause = tuple[_ResolvedCrossLiteral, ...]
_RESIDUAL_FILTER_OPS: frozenset[str] = frozenset((*get_args(FilterOp), "is_true", "is_not_false"))


@dataclass(frozen=True)
class MergeSpec:
    primary_index: int
    bridges: list[BridgeJoin]
    dimensions: list[DimensionOutput]
    measures: list[MeasureOutput]
    having: list[Filter]
    order_by: list[tuple[str, Literal["asc", "desc"]]]
    limit: int | None
    offset: int | None
    mode: Literal["distributive", "raw_rows"]
    cross_partition_clauses: tuple[_ResolvedCrossClause, ...] = ()
    merge_key_requirements: tuple[MergeKeyRequirement, ...] = ()
    observed_fact_sources: tuple[FragmentColumn, ...] = ()
    analysis: SemanticAnalysis = field(default_factory=SemanticAnalysis.unavailable)
    # Internal fragments preserve occurrences. A dimension-only request still
    # projects a distinct result unless the caller explicitly requested raw rows.
    distinct: bool = False


@dataclass(frozen=True)
class MergeKeyRequirement:
    fragment_index: int
    columns: tuple[str, ...]
    nulls_equal: bool = False


# Format version of the federation plan IR.  Bumped when the
# fragment / merge_spec shape changes in a way an out-of-tree executor
# would need to know about (``MergeSpec`` travels across package
# versions — see the executor's ``ANN401`` note).  Stamped on every
# :class:`FederatedPlan` so a consumer can detect a compiler / executor
# skew instead of mis-reading a changed shape.
#
# v2: ``FederatedPlan.merge`` (the rendered DuckDB ``MergePlan``) was
#
# v3 adds exact materialized merge-key requirements, observed-fact
# membership sources, and shared semantic analysis on federation artifacts.
# v4 adds the explicit ``masked`` merge operation and MeasureOutput.mask_value.
# v5 adds ``is_true`` / ``is_not_false`` residual operations for protected
# NULL-test truth, including its missing-lookup default without Boolean expansion;
# ``count_recomposed`` restores COUNT's zero identity; ``MergeSpec.distinct``
# separates requested dimension-only grain from internal fragment row bags.
# Exact residual values use DecimalLiteral's tagged string representation.
# Consumers declare their supported version independently.
FEDERATED_PLAN_VERSION = 5


@dataclass(frozen=True)
class FederatedPlan:
    """A query that touches cubes on multiple backends.

    ``fragments[i]`` is a :class:`CompiledQuery` to run against its
    respective backend. An executor loads each result into a DuckDB
    table named ``frag_i`` and applies ``merge_spec`` to produce the
    final shape. The plan is dialect-agnostic: it carries the structured
    :class:`MergeSpec`, not merge SQL — rendering the DuckDB merge SQL
    lives in ``semql_engine.merge`` (a custom executor may consume the
    spec however it likes).

    ``columns`` and ``column_meta`` describe the final output shape
    after the merge — same role they play on :class:`CompiledQuery`.

    Frozen — like every other node in the federation IR.  Derive a
    tweaked plan with :func:`dataclasses.replace`, never by attribute
    assignment, so the fragments can't silently desync from the spec.
    ``version`` carries :data:`FEDERATED_PLAN_VERSION`.
    """

    fragments: list[CompiledQuery]
    merge_spec: MergeSpec
    columns: list[str]
    column_meta: list[ColumnMeta]
    version: int = FEDERATED_PLAN_VERSION
    analysis: SemanticAnalysis = field(default_factory=SemanticAnalysis.unavailable)

    def model_dump(self) -> dict[str, object]:
        return {
            "version": self.version,
            "fragments": [fragment.model_dump() for fragment in self.fragments],
            "merge_spec": _merge_spec_dump(self.merge_spec),
            "columns": list(self.columns),
            "column_meta": [meta.model_dump() for meta in self.column_meta],
            "analysis": self.analysis.model_dump(mode="json"),
        }

    @classmethod
    def model_validate(cls, data: dict[str, object]) -> FederatedPlan:
        return cls(
            fragments=[
                CompiledQuery.model_validate(item)
                for item in cast(list[dict[str, object]], data["fragments"])
            ],
            merge_spec=_merge_spec_validate(cast(dict[str, object], data["merge_spec"])),
            columns=list(cast(list[str], data.get("columns", []))),
            column_meta=[
                ColumnMeta.model_validate(item)
                for item in cast(list[dict[str, object]], data.get("column_meta", []))
            ],
            analysis=SemanticAnalysis.model_validate(cast(dict[str, object], data["analysis"]))
            if "analysis" in data
            else SemanticAnalysis.unavailable(),
            version=_wire_int(data.get("version", 0), field="FederatedPlan.version"),
        )


# ---------------------------------------------------------------------------
# Bridge join parsing — v1 supports only ``{a}.col = {b}.col`` shape.
# ---------------------------------------------------------------------------


_BRIDGE_RE = re.compile(
    r"^\s*\{(?P<la>[a-z_][a-z0-9_]*)\}\.(?P<lc>[a-z_][a-z0-9_]*)\s*"
    r"=\s*"
    r"\{(?P<ra>[a-z_][a-z0-9_]*)\}\.(?P<rc>[a-z_][a-z0-9_]*)\s*$"
)


@dataclass(frozen=True)
class _Bridge:
    """A cross-backend join edge with its keys extracted into structured form.

    ``left_cube`` is the cube the ``Join`` is declared on; ``right_cube``
    is its target. ``left_col`` / ``right_col`` are the column names on
    each side. ``left_dim`` / ``right_dim`` are the dimension names that
    expose those columns (the catalog must declare them — see module
    docstring)."""

    left_cube: Cube
    right_cube: Cube
    left_col: str
    right_col: str
    left_dim: str
    right_dim: str
    relationship: Literal["one_to_one", "one_to_many", "many_to_one"]


def _find_dim_for_column(cube: Cube, alias: str, column: str) -> str:
    """Find the dimension on ``cube`` whose ``sql`` exposes ``{alias}.column``.

    Used to translate a bridge join's column reference into a
    Dimension name the per-fragment sub-query can project. We compare
    the dimension's ``sql`` after substituting the alias — exact text
    match. Returns the dimension name. Raises :class:`FederationError`
    if no dimension exposes that column."""
    target = f"{alias}.{column}"
    for d in cube.dimensions:
        # Dimension SQL uses {alias} placeholders; substitute and trim
        # whitespace for the comparison. A user can write ``{o}.id`` or
        # ``{o}. id`` — normalise.
        rendered = d.sql.replace("{" + alias + "}", alias).strip()
        if rendered == target:
            return d.name
    raise FederationError(
        f"Cube {cube.name!r}: bridge join references column {target!r} "
        f"but no dimension on this cube exposes that column. Declare a "
        f"Dimension with sql={target!r} so the federation layer can "
        f"project the join key.",
        reason="join_key_not_a_dimension",
    )


def _parse_bridge(left_cube: Cube, right_cube: Cube, join: Join) -> _Bridge:
    """Parse a cross-backend ``Join`` into structured bridge keys.

    Refuses anything more complex than ``{a}.col = {b}.col``."""
    m = _BRIDGE_RE.match(join.on)
    if m is None:
        raise FederationError(
            f"Cross-backend join from {left_cube.name!r} to "
            f"{right_cube.name!r}: ``on`` must be a single column "
            f"equality of the form ``{{a}}.col = {{b}}.col``. Got: "
            f"{join.on!r}.",
            reason="bridge_join_not_simple_equality",
        )
    la, lc, ra, rc = m.group("la", "lc", "ra", "rc")
    if {la, ra} != {left_cube.alias, right_cube.alias}:
        raise FederationError(
            f"Cross-backend join from {left_cube.name!r} to "
            f"{right_cube.name!r}: aliases in ``on`` ({la!r}, {ra!r}) "
            f"don't match the cubes' aliases "
            f"({left_cube.alias!r}, {right_cube.alias!r}).",
            reason="bridge_alias_mismatch",
        )
    # Normalise so left/right match left_cube/right_cube.
    if la == right_cube.alias:
        la, lc, ra, rc = ra, rc, la, lc

    left_dim = _find_dim_for_column(left_cube, left_cube.alias, lc)
    right_dim = _find_dim_for_column(right_cube, right_cube.alias, rc)
    _check_bridge_key_types(left_cube, left_dim, right_cube, right_dim)
    return _Bridge(
        left_cube=left_cube,
        right_cube=right_cube,
        left_col=lc,
        right_col=rc,
        left_dim=left_dim,
        right_dim=right_dim,
        relationship=join.relationship,
    )


def _require_unmasked_key(cube: Cube, dimension: Dimension, viewer: AuthContext | None) -> None:
    """Public masks cannot carry equality identity across a fragment boundary."""
    if field_is_masked(dimension, viewer):
        raise FederationError(
            f"Cross-source equality requires {cube.name}.{dimension.name}, which is masked "
            "for the current viewer. Comparing its public mask would change membership; "
            "exporting the protected raw key is not supported.",
            reason="masked_bridge_key",
        )


def _accepted_types(dim: Dimension) -> set[str]:
    """The set of types a dimension is willing to be compared as: its own
    declared ``type`` plus any ``coerce_to`` opt-in."""
    types: set[str] = {dim.type}
    if dim.coerce_to is not None:
        types.add(dim.coerce_to)
    return types


def _check_bridge_key_types(
    left_cube: Cube,
    left_dim: str,
    right_cube: Cube,
    right_dim: str,
) -> None:
    """Refuse a cross-backend bridge join whose two keys have
    incompatible declared types.

    The merge equates the keys with a bare ``a.k = b.k``; if the types
    differ the underlying engine coerces one side silently, which can
    drop or invent matches (a ``uuid`` compared as text, a number read
    from a string). We refuse unless the catalog author opts in via
    ``Dimension.coerce_to`` on one side — see :func:`_accepted_types`."""
    left = _dim_by_name(left_cube, left_dim)
    right = _dim_by_name(right_cube, right_dim)
    if _accepted_types(left) & _accepted_types(right):
        return
    raise FederationError(
        f"Cross-backend join from {left_cube.name!r} to {right_cube.name!r}: join key "
        f"{left_cube.name}.{left_dim} (type={left.type!r}) would be silently coerced to "
        f"compare with {right_cube.name}.{right_dim} (type={right.type!r}). Make the types "
        f"match, or opt in by setting coerce_to={right.type!r} on {left_cube.name}.{left_dim} "
        f"(or coerce_to={left.type!r} on {right_cube.name}.{right_dim}).",
        reason="cross_cube_type_coercion",
    )


def _dim_by_name(cube: Cube, name: str) -> Dimension:
    """Look up a declared dimension by name. The caller has already
    resolved ``name`` via :func:`_find_dim_for_column`, so it always
    exists; the guard is defensive."""
    for d in cube.dimensions:
        if d.name == name:
            return d
    raise FederationError(  # pragma: no cover — name came from this cube's dimensions
        f"Cube {cube.name!r}: bridge key dimension {name!r} not found.",
        reason="join_key_not_a_dimension",
    )


# ---------------------------------------------------------------------------
# Partitioning + sub-query synthesis
# ---------------------------------------------------------------------------


def _find_bridges(
    touched: list[Cube],
    catalog: dict[str, Cube],
) -> list[_Bridge]:
    """Walk every join declared on a touched cube; keep the ones that
    cross a backend boundary into another touched cube. A join's
    reverse direction is treated as the same bridge — we de-duplicate
    by ``(min, max)`` of the cube names."""
    in_scope = {c.name for c in touched}
    by_name = {c.name: c for c in touched}
    seen: set[tuple[str, str]] = set()
    bridges: list[_Bridge] = []
    for cube in touched:
        for j in cube.joins:
            if j.to not in in_scope:
                continue
            target = by_name[j.to]
            if target.dialect == cube.dialect:
                continue
            key = tuple(sorted((cube.name, target.name)))
            if key in seen:
                continue
            seen.add((key[0], key[1]))
            bridges.append(_parse_bridge(cube, target, j))
    return bridges


def _resolve_field_to_cube(ref: str, catalog: dict[str, Cube]) -> Cube:
    """Identify the cube that owns the field referenced by ``ref``.

    ``ref`` is the qualified ``cube.field`` form used in
    ``SemanticQuery.measures`` / ``dimensions`` / ``filters``."""
    if is_qualified(ref):
        cube_name = cube_of(ref)
        if cube_name in catalog:
            return catalog[cube_name]
    raise FederationError(
        f"Reference {ref!r} must be qualified as ``cube.field`` and resolve to a known cube.",
        reason="unqualified_or_unknown_reference",
    )


_AVG_DECOMP_SUM_SUFFIX = "__avg_sum"
_AVG_DECOMP_COUNT_SUFFIX = "__avg_count"

_MEAN_STATE_RECIPE = "sum_count_recomposition"


@dataclass(frozen=True)
class _MeanState:
    """Sufficient state, not finalized averages or a new metric definition.

    Both components retain the original input expression and filters. COUNT
    observes only non-NULL inputs, so SUM/COUNT recomposes SQL AVG even when
    fragment groups have unequal sizes or contain NULLs.
    """

    components: tuple[Measure, Measure]
    # Physical coordinates can change independently of the component definitions.
    columns: tuple[str, str]
    merge_agg: Literal["avg_recomposed"] = "avg_recomposed"


def _decompose_avg_measure(m: Measure, reserved_names: set[str]) -> _MeanState:
    """Allocate declarations before lookup, separately from physical output names."""

    def reserve(suffix: str) -> str:
        name = m.name + suffix
        while name in reserved_names:
            name += "_"
        reserved_names.add(name)
        return name

    sum_name = reserve(_AVG_DECOMP_SUM_SUFFIX)
    count_name = reserve(_AVG_DECOMP_COUNT_SUFFIX)
    sum_m = m.model_copy(
        update={
            "name": sum_name,
            "agg": "sum",
            "display_name": None,
            "format": None,
            "unit": m.unit,
            "display_unit": None,
        }
    )
    count_m = m.model_copy(
        update={
            "name": count_name,
            "agg": "count",
            "display_name": None,
            "format": None,
            "unit": "count",
            "display_unit": None,
        }
    )
    return _MeanState(components=(sum_m, count_m), columns=(sum_m.name, count_m.name))


@final
@dataclass
class _PartitionPlan:
    """The per-backend sub-query we'll compile into a fragment.

    Carries enough metadata to drive the merge step: which dims are
    "projected" (visible in the final output), which are bridge keys
    (consumed by joins, not projected), which measure names came from
    avg-decomposition (need recomposing), and which measure names are
    pass-through.
    """

    dialect: Dialect
    cubes: list[Cube]
    sub_query: SemanticQuery
    # Map from the original measure ref ("orders.revenue") to the
    # column name(s) in the fragment's output.
    measure_columns: dict[str, str]
    # Original avg measure ref → sufficient state consumed by both lowerings.
    avg_columns: dict[str, _MeanState]
    # Map from the original dim ref ("customers.region") to the column
    # name in the fragment's output. Only dims this partition owns.
    dim_columns: dict[str, str]
    # Bridge dim columns this fragment exposes (column names in the
    # fragment output). Keyed by the dim ref ("orders.customer_id")
    # so the merge step can wire them up.
    bridge_columns: dict[str, str]
    predicate_projections: dict[
        str, tuple[Filter | TimeWindow, Dimension | Measure | TimeDimension | Segment]
    ] = field(
        default_factory=dict[
            str, tuple[Filter | TimeWindow, Dimension | Measure | TimeDimension | Segment]
        ]
    )


def _synthetic_dimension_name(cube: Cube, name: str, extra: Sequence[Dimension] = ()) -> str:
    """Internal coordinates must not shadow any declared name or input synonym."""
    while find_field(cube, name) is not None or any(dimension.name == name for dimension in extra):
        name += "_"
    return name


def _append_dimension(dimensions: list[str], ref: str, catalog: dict[str, Cube]) -> str:
    """Reuse a resolved coordinate for an internal dependency, not user projections."""
    owner, field = resolve_field(ref, catalog)
    for selected in dimensions:
        selected_owner, selected_field = resolve_field(selected, catalog)
        if selected_owner.name == owner.name and selected_field.name == field.name:
            return selected
    dimensions.append(ref)
    return ref


def _build_partition_sub_query(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    partition_cubes: list[Cube],
    primary_partition: Dialect,
    bridges: list[_Bridge],
) -> _PartitionPlan:
    """Construct the ``SemanticQuery`` that will compile into this
    partition's fragment.

    Includes:
    - Dimensions this partition owns (from ``q.dimensions``).
    - Time dimension if it resolves to a cube in this partition.
    - Measures (only on the primary partition).
    - Request predicates are routed after partition construction.
    - Extra "bridge" dimensions for every join key on a bridge that
      touches a cube in this partition — so the merge step can join
      fragments on those columns.
    - Segments whose cube lives in this partition.

    The where-tree is routed separately, after all partitions are
    built (``_route_predicates``), because a cross-partition
    clause has to force-project columns across several fragments at
    once.  Refuses queries with measures on non-primary partitions.
    """
    partition_names = {c.name for c in partition_cubes}
    dialect = partition_cubes[0].dialect
    is_primary = dialect is primary_partition
    preserve_rows = not is_primary or q.ungrouped

    sub_measures: list[str] = []
    measure_columns: dict[str, str] = {}
    avg_columns: dict[str, _MeanState] = {}
    # Synthetic Measures we add to the cube for avg decomposition.
    synthetic_measures: dict[str, list[Measure]] = {}
    reserved_names: set[str] | None = None

    for ref in q.measures:
        owner = _resolve_field_to_cube(ref, catalog)
        if owner.name not in partition_names:
            if is_primary:
                # measure resolves to a non-primary partition — refused
                raise FederationError(
                    f"Measure {ref!r} resolves to cube {owner.name!r} on "
                    f"backend {owner.dialect.value!r}, which is not the "
                    f"primary measure partition {primary_partition.value!r}. "
                    f"All measures must live on a single backend in v1; the "
                    f"in-process executor can lift this restriction.",
                    reason="measure_on_non_primary_partition",
                )
            continue
        # ref belongs to this partition.
        m_name = field_of(ref)
        m = next(x for x in owner.measures if x.name == m_name)
        if m.agg in ("sum", "count"):
            sub_measures.append(ref)
            measure_columns[ref] = m_name
        elif m.agg == "avg":
            if reserved_names is None:
                reserved_names = {
                    field.name
                    for cube in catalog.values()
                    for field in chain(
                        cube.measures, cube.dimensions, cube.time_dimensions, cube.segments
                    )
                }
                reserved_names.update(
                    alias
                    for cube in catalog.values()
                    for dimension in cube.dimensions
                    for alias in dimension.aliases
                )
            state = _decompose_avg_measure(m, reserved_names)
            sum_m, count_m = state.components
            synthetic_measures.setdefault(owner.name, []).extend([sum_m, count_m])
            sub_measures.append(f"{owner.name}.{sum_m.name}")
            sub_measures.append(f"{owner.name}.{count_m.name}")
            avg_columns[ref] = state
        else:
            raise FederationError(
                f"Measure {ref!r} uses agg={m.agg!r}, which is not "
                f"distributive across sources. v1 supports sum, count, "
                f"and avg; the in-process executor handles the rest via "
                f"raw-row streaming.",
                reason=f"non_distributive_aggregation:{m.agg}",
            )

    sub_dimensions: list[str] = []
    dim_columns: dict[str, str] = {}
    for ref in q.dimensions:
        owner = _resolve_field_to_cube(ref, catalog)
        if owner.name in partition_names:
            sub_dimensions.append(ref)
            dim_columns[ref] = field_of(ref)

    # Filtering belongs to the owning fragment, including foreign lookups.
    # Only a bucket introduces an output/grouping coordinate. Separately
    # requested timestamp dimensions keep their ordinary projection above.
    sub_time_dim: TimeWindow | None = None
    time_projections: dict[
        str, tuple[Filter | TimeWindow, Dimension | Measure | TimeDimension | Segment]
    ] = {}
    if q.time_dimension is not None:
        td_cube = _resolve_field_to_cube(q.time_dimension.dimension, catalog)
        if td_cube.name in partition_names:
            sub_time_dim = q.time_dimension
        if (
            td_cube.name in partition_names
            and not q.ungrouped
            and q.time_dimension.granularity is not None
        ):
            td_name = field_of(q.time_dimension.dimension)
            dim_columns[q.time_dimension.dimension] = f"{td_name}_{q.time_dimension.granularity}"
            if preserve_rows:
                # Keep owning-backend bucketing (timezone/week-start included)
                # while preserving every matching lookup occurrence. A normal
                # ungrouped TimeWindow only filters and does not project a bucket.
                _owner, td_field = resolve_field(q.time_dimension.dimension, catalog)
                assert isinstance(td_field, TimeDimension)
                name = _synthetic_dimension_name(td_cube, f"__bucket_{td_name}")
                synthetic = Dimension(
                    name=name,
                    sql=td_field.sql,
                    type=td_field.type,
                    required_roles=td_field.required_roles,
                    display_name=td_field.display_name or _humanize(td_field.name),
                )
                ref = f"{td_cube.name}.{name}"
                index = next(
                    i for i, cube in enumerate(partition_cubes) if cube.name == td_cube.name
                )
                partition_cubes[index] = td_cube.model_copy(
                    update={"dimensions": [*td_cube.dimensions, synthetic]}
                )
                dim_columns[q.time_dimension.dimension] = name
                time_projections[ref] = (q.time_dimension, td_field)
                sub_time_dim = q.time_dimension.model_copy(update={"granularity": None})

    # Segments route to the partition owning the segment's cube. A
    # segment's SQL references a single cube's alias, so it always
    # belongs to exactly one partition — the compiler applies it
    # inside that fragment; the merge step never re-applies it.
    sub_segments = [s for s in q.segments if cube_of(s) in partition_names]

    # Bridge keys. For every bridge that touches a cube in this
    # partition, expose the appropriate side as a dimension.
    bridge_columns: dict[str, str] = {}
    for b in bridges:
        if b.left_cube.name in partition_names:
            ref = f"{b.left_cube.name}.{b.left_dim}"
            _append_dimension(sub_dimensions, ref, catalog)
            bridge_columns[ref] = b.left_dim
        if b.right_cube.name in partition_names:
            ref = f"{b.right_cube.name}.{b.right_dim}"
            _append_dimension(sub_dimensions, ref, catalog)
            bridge_columns[ref] = b.right_dim

    # Bridge-key resolution above uses the original declaration vocabulary.
    # Add compiler-owned bucket coordinates only after resolving those keys.
    sub_dimensions.extend(time_projections)

    # If we synthesised measures (avg decomposition), splice them into
    # a model_copy of the owning cube so the compiler can resolve them.
    if synthetic_measures:
        for cube in list(partition_cubes):
            extra = synthetic_measures.get(cube.name)
            if not extra:
                continue
            patched = cube.model_copy(update={"measures": [*cube.measures, *extra]})
            # Replace in the partition list and let _scoped_catalog
            # pick up the patched version.
            partition_cubes[partition_cubes.index(cube)] = patched

    sub_query = SemanticQuery(
        measures=sub_measures,
        dimensions=sub_dimensions,
        time_dimension=sub_time_dim,
        segments=sub_segments,
        # Dimension-only foreign fragments are physical join inputs, not
        # distinct user projections: equal lookup values can be separate
        # matching rows, and each must weight the primary aggregate.
        ungrouped=preserve_rows,
        # ``where`` is routed after partition construction
        # (``_route_predicates``); HAVING stays a merge-only
        # concern (``MergeSpec.having``) — fragments never see it in
        # multi-backend plans.
        order=[],
        # Ordering & limits happen at merge.
    )
    return _PartitionPlan(
        dialect=dialect,
        cubes=partition_cubes,
        sub_query=sub_query,
        measure_columns=measure_columns,
        avg_columns=avg_columns,
        dim_columns=dim_columns,
        bridge_columns=bridge_columns,
        predicate_projections=time_projections,
    )


def _scoped_catalog(partition_cubes: list[Cube]) -> dict[str, Cube]:
    """Return a catalog restricted to one partition's cubes, with
    intra-partition joins preserved and cross-partition joins stripped.

    The compiler will BFS the join graph during sub-query compilation
    and would otherwise stumble on joins pointing at cubes that aren't
    in this fragment's scope."""
    in_scope = {c.name for c in partition_cubes}
    scoped: dict[str, Cube] = {}
    for c in partition_cubes:
        local_joins = [j for j in c.joins if j.to in in_scope]
        if local_joins != list(c.joins):
            scoped[c.name] = c.model_copy(update={"joins": local_joins})
        else:
            scoped[c.name] = c
    return scoped


# ---------------------------------------------------------------------------
# Merge SQL emission
# ---------------------------------------------------------------------------


class _MergePartition(Protocol):
    """The slice of a partition plan the merge assembler reads — shared by
    the distributive and raw-rows plans so one assembler serves both."""

    dialect: Dialect
    cubes: list[Cube]
    dim_columns: dict[str, str]
    bridge_columns: dict[str, str]
    predicate_projections: dict[
        str, tuple[Filter | TimeWindow, Dimension | Measure | TimeDimension | Segment]
    ]


def _build_merge_joins(
    partitions: Sequence[_MergePartition],
    bridges: list[_Bridge],
    primary_idx: int,
) -> list[BridgeJoin]:
    """Resolve the bridge graph into an ordered list of merge joins.

    BFS out from the primary partition so each :class:`BridgeJoin` has
    its ``left`` (host) side already joined when the ``right`` (new) side
    is added — the renderer joins them in this order. Raises if the
    partitions don't form a connected graph.

    Request filters never change join kind. In particular IS NULL must see
    genuine unmatched rows, not rows made unmatched by filtering the lookup.
    """
    cube_to_idx = {c.name: i for i, p in enumerate(partitions) for c in p.cubes}
    bridge_joins: list[BridgeJoin] = []
    joined: set[int] = {primary_idx}
    pending = list(bridges)
    while pending:
        progress = False
        remaining: list[_Bridge] = []
        for b in pending:
            left_idx, right_idx = cube_to_idx[b.left_cube.name], cube_to_idx[b.right_cube.name]
            if left_idx in joined and right_idx not in joined:
                new_idx, host_idx = right_idx, left_idx
            elif right_idx in joined and left_idx not in joined:
                new_idx, host_idx = left_idx, right_idx
            else:
                remaining.append(b)
                continue
            if host_idx == cube_to_idx[b.left_cube.name]:
                h_cube, h_dim = b.left_cube.name, b.left_dim
                n_cube, n_dim = b.right_cube.name, b.right_dim
            else:
                h_cube, h_dim = b.right_cube.name, b.right_dim
                n_cube, n_dim = b.left_cube.name, b.left_dim
            host_col = partitions[host_idx].bridge_columns[f"{h_cube}.{h_dim}"]
            new_col = partitions[new_idx].bridge_columns[f"{n_cube}.{n_dim}"]
            # Filtering is a merge-WHERE concern, after null extension.
            bridge_joins.append(
                BridgeJoin(
                    left=FragmentColumn(host_idx, host_col),
                    right=FragmentColumn(new_idx, new_col),
                    join_kind="left",
                )
            )
            joined.add(new_idx)
            progress = True
        pending = remaining
        if not progress and pending:
            raise FederationError(
                "Federated plan has disconnected backend partitions.",
                reason="disconnected_partitions",
            )
    return bridge_joins


# (output alias, fragment source column, bucket grain or None) for the
# query's time dimension at the merge. Grain None = the fragment already
# bucketed (distributive passthrough); set = the merge buckets (raw_rows).
_TimeOutput = tuple[str, FragmentColumn, str | None]


def _ordered_measure_outputs(
    q: SemanticQuery, catalog: dict[str, Cube], outputs: Mapping[str, MeasureOutput]
) -> list[MeasureOutput]:
    """Project physical measure recipes in request order, never fact-group order."""
    ordered: list[MeasureOutput] = []
    for ref in q.measures:
        cube, measure = resolve_field(ref, catalog)
        assert isinstance(measure, Measure)
        ordered.append(outputs[f"{cube.name}.{measure.name}"])
    return ordered


def _merge_output_clauses(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    dimensions: Sequence[DimensionOutput],
    measures: Mapping[str, MeasureOutput],
) -> tuple[list[Filter], list[tuple[str, Literal["asc", "desc"]]]]:
    """Resolve physical targets without rewriting the logical query or its analysis."""
    if not q.having and not q.order:
        return [], []
    projections: list[tuple[Cube, Dimension | TimeDimension | Measure, str]] = []
    for index, ref in enumerate(q.dimensions):
        cube, field = resolve_field(ref, catalog)
        assert isinstance(field, Dimension)
        projections.append((cube, field, dimensions[index].output_name))
    if q.time_dimension is not None and len(dimensions) > len(q.dimensions):
        cube, field = resolve_field(q.time_dimension.dimension, catalog)
        assert isinstance(field, TimeDimension)
        projections.append((cube, field, dimensions[len(q.dimensions)].output_name))
    for ref in q.measures:
        cube, field = resolve_field(ref, catalog)
        assert isinstance(field, Measure)
        output = measures[f"{cube.name}.{field.name}"]
        projections.append((cube, field, output.output_name))

    def target(reference: str, *, measure_only: bool) -> str:
        # Every accepted alias identifies a selected declaration, even when
        # another alias owns its emitted coordinate. Never reinterpret a
        # dimension alias as a same-spelled measure in HAVING.
        if reference in q.aliases:
            owner, declaration = resolve_field(q.aliases[reference], catalog)
            matches = [
                projection
                for projection in projections
                if projection[0].name == owner.name
                and projection[1].name == declaration.name
                and projection[1].kind == declaration.kind
            ]
        else:
            matches = [projection for projection in projections if projection[2] == reference]
            if not matches:
                matches = [
                    projection
                    for projection in projections
                    if field_reference_matches(reference, projection[0], projection[1])
                ]
        if measure_only:
            matches = [projection for projection in matches if isinstance(projection[1], Measure)]
        if len(matches) != 1:
            if measure_only:
                raise FederationError(
                    f"HAVING references {reference!r}, which is not a unique selected measure.",
                    reason="having_unknown_measure",
                )
            raise FederationError(
                f"ORDER BY references {reference!r}, which is not a unique selected field.",
                reason="order_ambiguous_field" if matches else "order_unknown_field",
            )
        return matches[0][2]

    # These clauses address completed outputs, not catalog declarations.
    # Keep the entire coordinate, including dots in user-supplied labels.
    having = [
        predicate.model_copy(update={"dimension": target(predicate.dimension, measure_only=True)})
        for predicate in q.having
    ]
    order: list[tuple[str, Literal["asc", "desc"]]] = []
    for reference, direction in q.order:
        physical = target(reference, measure_only=False)
        order.append((physical, direction))
    return having, order


def _output_name(q: SemanticQuery, ref: str) -> str:
    """Return an explicit alias, or the projection's default output coordinate."""
    for name, target in q.aliases.items():
        if target == ref:
            return name
    default_name = field_of(ref)
    window = q.time_dimension
    if (
        window is not None
        and window.dimension == ref
        and window.granularity is not None
        and not q.ungrouped
    ):
        default_name += "_" + window.granularity
    return default_name


def _output_meta(meta: ColumnMeta, name: str) -> ColumnMeta:
    return meta if meta.name == name else dc_replace(meta, name=name)


def _build_merge_spec(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    primary_partition: Dialect,
    partitions: Sequence[_MergePartition],
    bridges: list[_Bridge],
    output_column_meta: list[ColumnMeta],
    *,
    mode: Literal["distributive", "raw_rows"],
    measure_outputs: Mapping[str, MeasureOutput],
    time_output: _TimeOutput | None,
    cross_partition_clauses: _Cnf | None = None,
) -> MergeSpec:
    """Assemble the structured :class:`MergeSpec` — the authoritative,
    dialect-agnostic federation plan. No SQL: rendering DuckDB merge SQL
    from this spec lives in ``semql_engine.merge`` (see PHILOSOPHY — the
    core compiler plans, the executor's package renders the dialect).

    Universal across both federation modes; the mode-specific pieces
    (measure re-aggregation, time bucketing) arrive pre-built as
    ``measure_outputs`` / ``time_output``. Output column order is
    dimensions, then the time column, then measures — the contract the
    renderer's positional GROUP BY relies on.
    """
    cube_to_idx = {c.name: i for i, p in enumerate(partitions) for c in p.cubes}
    primary_idx = next(i for i, p in enumerate(partitions) if p.dialect == primary_partition)

    dimension_outputs: list[DimensionOutput] = []
    for position, ref in enumerate(q.dimensions):
        idx = cube_to_idx[_resolve_field_to_cube(ref, catalog).name]
        col = partitions[idx].dim_columns[ref]
        alias = _output_name(q, ref)
        meta = _output_meta(output_column_meta[position], alias)
        dimension_outputs.append(
            DimensionOutput(output_name=alias, sources=[FragmentColumn(idx, col)], column_meta=meta)
        )

    if time_output is not None:
        time_alias, time_source, time_grain = time_output
        meta = output_column_meta[len(q.dimensions)]
        dimension_outputs.append(
            DimensionOutput(
                output_name=time_alias,
                sources=[time_source],
                column_meta=meta,
                time_grain=time_grain,
            )
        )

    bridge_joins = _build_merge_joins(partitions, bridges, primary_idx)
    resolved_cross = _resolve_cross_clauses(cross_partition_clauses or [], cube_to_idx, partitions)
    key_requirements: list[MergeKeyRequirement] = []
    for bridge in bridges:
        unique_sides: list[tuple[Cube, str]] = []
        if bridge.relationship in ("one_to_one", "one_to_many"):
            unique_sides.append((bridge.left_cube, bridge.left_dim))
        if bridge.relationship in ("one_to_one", "many_to_one"):
            unique_sides.append((bridge.right_cube, bridge.right_dim))
        for cube, dim in unique_sides:
            fragment_index = cube_to_idx[cube.name]
            key_column = partitions[fragment_index].bridge_columns[f"{cube.name}.{dim}"]
            requirement = MergeKeyRequirement(fragment_index, (key_column,))
            if requirement not in key_requirements:
                key_requirements.append(requirement)

    ordered_measures = _ordered_measure_outputs(q, catalog, measure_outputs)
    having, order = _merge_output_clauses(q, catalog, dimension_outputs, measure_outputs)

    return MergeSpec(
        primary_index=primary_idx,
        bridges=bridge_joins,
        dimensions=dimension_outputs,
        measures=ordered_measures,
        having=having,
        order_by=order,
        limit=q.limit,
        offset=q.offset,
        mode=mode,
        cross_partition_clauses=resolved_cross,
        merge_key_requirements=tuple(key_requirements),
        distinct=not q.measures and not q.ungrouped,
    )


def _build_distributive_spec(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    primary_partition: Dialect,
    partitions: list[_PartitionPlan],
    bridges: list[_Bridge],
    output_column_meta: list[ColumnMeta],
    *,
    cross_partition_clauses: _Cnf | None = None,
) -> MergeSpec:
    """Distributive merge spec: the primary pre-aggregates SUM / COUNT /
    decomposed AVG. The merge sums partial states, restoring COUNT's zero
    identity with ``count_recomposed`` and recomposing averages separately.
    Delegates assembly to
    :func:`_build_merge_spec`."""
    cube_to_idx = {c.name: i for i, p in enumerate(partitions) for c in p.cubes}

    time_output: _TimeOutput | None = None
    if (
        q.time_dimension is not None
        and q.time_dimension.granularity is not None
        and not q.ungrouped
    ):
        idx = cube_to_idx[_resolve_field_to_cube(q.time_dimension.dimension, catalog).name]
        td_col = partitions[idx].dim_columns[q.time_dimension.dimension]
        # Distributive buckets in the fragment; the merge passes the
        # column through (grain None).
        time_output = (
            _output_name(q, q.time_dimension.dimension),
            FragmentColumn(idx, td_col),
            None,
        )

    measure_outputs: dict[str, MeasureOutput] = {}
    for position, ref in enumerate(q.measures, start=len(output_column_meta) - len(q.measures)):
        owner, measure = resolve_field(ref, catalog)
        assert isinstance(measure, Measure)
        canonical_ref = f"{owner.name}.{measure.name}"
        idx = cube_to_idx[owner.name]
        plan = partitions[idx]
        output_name = _output_name(q, ref)
        meta = _output_meta(output_column_meta[position], output_name)
        if meta.masked:
            measure_outputs[canonical_ref] = MeasureOutput(
                output_name=output_name,
                merge_agg="masked",
                column_meta=meta,
                mask_value=measure.mask_value,
            )
        elif ref in plan.avg_columns:
            state = plan.avg_columns[ref]
            sum_col, count_col = state.columns
            measure_outputs[canonical_ref] = MeasureOutput(
                output_name=output_name,
                merge_agg=state.merge_agg,
                sum_source=FragmentColumn(idx, sum_col),
                count_source=FragmentColumn(idx, count_col),
                column_meta=meta,
                mask_value=measure.mask_value,
            )
        else:
            col = plan.measure_columns[ref]
            measure_outputs[canonical_ref] = MeasureOutput(
                output_name=output_name,
                merge_agg="count_recomposed" if measure.agg == "count" else "sum",
                source=FragmentColumn(idx, col),
                column_meta=meta,
                mask_value=measure.mask_value,
            )

    return _build_merge_spec(
        q,
        catalog,
        primary_partition,
        partitions,
        bridges,
        output_column_meta,
        mode="distributive",
        measure_outputs=measure_outputs,
        time_output=time_output,
        cross_partition_clauses=cross_partition_clauses,
    )


def _resolve_cross_clauses(
    clauses: _Cnf,
    cube_to_idx: dict[str, int],
    partitions: Sequence[_MergePartition],
) -> tuple[_ResolvedCrossClause, ...]:
    """Resolve a cross-partition CNF clause list to fragment coordinates.

    Resolve against final collision-aware fragment aliases, never bare field
    names guessed before residual dependencies changed the projection.
    """
    out: list[_ResolvedCrossClause] = []
    for clause in clauses:
        resolved: list[_ResolvedCrossLiteral] = []
        for neg, f in clause:
            cube_name = cube_of(f.dimension)
            idx = cube_to_idx[cube_name]
            partition = partitions[idx]
            col = partition.dim_columns[f.dimension]
            projection = partition.predicate_projections.get(f.dimension)
            if (
                projection is not None
                and isinstance(projection[0], Filter)
                and projection[0].op in ("is_null", "not_null")
            ):
                # The source projects a total Boolean for a real row. A missing
                # lookup has no truth cell: IS NULL defaults TRUE, IS NOT NULL
                # defaults FALSE. Keep that default inside a single literal,
                # including under NOT, rather than distributing synthetic trees.
                op = "is_not_false" if projection[0].op == "is_null" else "is_true"
                resolved.append((neg, idx, col, op, ()))
            else:
                resolved.append((neg, idx, col, f.op, tuple(f.values)))
        out.append(tuple(resolved))
    return tuple(out)


# ---------------------------------------------------------------------------
# Raw-row mode — lifts non-distributive aggregations and having
# ---------------------------------------------------------------------------


# Synthetic-dim name prefix for a measure's raw source SQL in raw_rows mode.
_RAW_MEASURE_PREFIX = "__rm_"


def _raw_measure_col(measure_name: str) -> str:
    """Output-column name carrying a measure's raw source value."""
    return _RAW_MEASURE_PREFIX + measure_name


@final
@dataclass
class _RawRowPartitionPlan:
    """Per-backend sub-query for raw-row federation."""

    dialect: Dialect
    cubes: list[Cube]
    sub_query: SemanticQuery
    raw_measure_columns: dict[str, tuple[str, str]]
    ratio_measure_columns: dict[str, tuple[str, str, str, str]]
    dim_columns: dict[str, str]
    bridge_columns: dict[str, str]
    time_col: str | None = None
    time_dim_ref: str | None = None
    predicate_projections: dict[
        str, tuple[Filter | TimeWindow, Dimension | Measure | TimeDimension | Segment]
    ] = field(
        default_factory=dict[
            str, tuple[Filter | TimeWindow, Dimension | Measure | TimeDimension | Segment]
        ]
    )


# ---------------------------------------------------------------------------
# CNF conversion — splits a where-tree across federation partitions
# ---------------------------------------------------------------------------


_CnfLiteral = tuple[bool, Filter]
_CnfClause = list[_CnfLiteral]
_Cnf = list[_CnfClause]


def _literal_to_tuple(lit: BoolExpr | Filter) -> _CnfLiteral:
    """Map a core-CNF literal to federation's ``(negated, Filter)`` form.

    The core engine emits a literal as either a bare ``Filter`` or a
    ``BoolExpr(op="not", children=[Filter])`` — the only two literal
    shapes :func:`semql.cnf.to_cnf` produces."""
    if isinstance(lit, Filter):
        return (False, lit)
    inner = lit.children[0]
    if lit.op != "not" or not isinstance(inner, Filter):  # pragma: no cover - guard
        raise FederationError(
            f"unexpected CNF literal shape: {lit!r}",
            reason="cnf_internal",
        )
    return (True, inner)


def _clause_node_to_clause(node: BoolExpr | Filter) -> _CnfClause:
    """Flatten one top-level AND child (a literal or an OR of literals)
    into a list of ``(negated, Filter)`` literals."""
    if isinstance(node, BoolExpr) and node.op == "or":
        return [_literal_to_tuple(c) for c in node.children]
    return [_literal_to_tuple(node)]


def _to_cnf(node: BoolExpr | Filter) -> _Cnf:
    """Normalise ``node`` to CNF via the shared :func:`semql.cnf.to_cnf`
    engine, then flatten its ``AND(OR(...), ...)`` tree into the
    ``(negated, Filter)`` clause list the router and emitters consume.

    Delegating to the core engine drops a duplicate CNF implementation and
    gives federation its dedup + idempotence (``a OR a`` → ``a``) for free.
    """
    normalised = core_to_cnf(node)
    if isinstance(normalised, BoolExpr) and normalised.op == "and":
        return [_clause_node_to_clause(child) for child in normalised.children]
    return [_clause_node_to_clause(normalised)]


def _clause_to_boolexpr(clause: _CnfClause) -> BoolExpr | Filter:
    def lit(neg: bool, f: Filter) -> BoolExpr | Filter:
        return BoolExpr(op="not", children=[f]) if neg else f

    if len(clause) == 1:
        return lit(*clause[0])
    return BoolExpr(op="or", children=[lit(n, f) for n, f in clause])


def _partition_for_dim(
    dim_ref: str,
    cube_to_partition: dict[str, int],
) -> int | None:
    cube_name = cube_of(dim_ref)
    return cube_to_partition.get(cube_name)


def _clauses_to_boolexpr(clauses: _Cnf) -> BoolExpr | Filter:
    branches = [_clause_to_boolexpr(c) for c in clauses]
    if len(branches) == 1:
        return branches[0]
    return BoolExpr(op="and", children=branches)


def _query_predicate(q: SemanticQuery) -> BoolExpr | Filter | None:
    """Combine both request predicate surfaces before placement."""
    terms: list[BoolExpr | Filter] = list(q.filters)
    if q.where is not None:
        terms.append(q.where)
    if not terms:
        return None
    return terms[0] if len(terms) == 1 else BoolExpr(op="and", children=terms)


def _source_merge_predicate_equivalent(
    filt: Filter,
    owner: Cube,
    fld: Dimension | Measure | TimeDimension | Segment,
    dialects: dict[Dialect, DialectStrategy] | None,
) -> bool:
    """Shared premise for source filtering and protected truth projection."""
    if owner.dialect is Dialect.POSTGRES and filt.op == "contains":
        # PostgreSQL and DuckDB ILIKE disagree on Unicode case folding even
        # for ASCII patterns (e.g. i against İ), as well as backslash escaping.
        # An ASCII pattern proves nothing about the source haystack. A residual
        # cannot restore rows removed by unproven source filtering.
        return False
    if owner.dialect is Dialect.CLICKHOUSE:
        if (
            (isinstance(fld, Measure) or isinstance(fld, Dimension) and fld.type == "number")
            and filt.op not in ("is_null", "not_null")
            and not uses_builtin_clickhouse_placeholder(dialect_for(owner.dialect, dialects))
        ):
            # A custom numeric codec is host-owned. Preserve it, but do not
            # assume its precision/coercion agrees with the merge's binding.
            return False
        # Source contains is a literal, byte-case-insensitive search; the
        # residual uses DuckDB ILIKE, with wildcard/Unicode semantics. Even
        # retaining the residual cannot recover source rows it would remove.
        if filt.op == "contains":
            return False
        # Integral decimals use the exact integer binder. Fractional exact
        # decimals must not be rounded through the existing Float64 path.
        if filt.op not in ("is_null", "not_null"):
            for value in filt.values:
                if isinstance(value, DecimalLiteral):
                    number = Decimal(value.value)
                    if number != number.to_integral_value():
                        return False
    return True


def _pushdown_scalar_filter(
    filt: Filter,
    catalog: dict[str, Cube],
    dialects: dict[Dialect, DialectStrategy] | None,
) -> bool:
    """Require equivalent source/merge scalar lowering before NULL proof."""
    owner, fld = resolve_field(filt.dimension, catalog)
    return isinstance(fld, (Dimension, TimeDimension)) and _source_merge_predicate_equivalent(
        filt, owner, fld, dialects
    )


def _safe_foreign_conjunction(
    clauses: _Cnf,
    catalog: dict[str, Cube],
    dialects: dict[Dialect, DialectStrategy] | None,
) -> _Cnf:
    """Select scalar conjuncts that together reject a NULL-extended row.

    Scalar comparisons/membership are UNKNOWN on absent fields, even under
    NOT. Only positive IS NULL and negated IS NOT NULL are TRUE. An OR is
    non-TRUE if none of its literals is TRUE; one such conjunct suffices.
    Leave incompatible lowering and measure/segment clauses merge-only,
    excluding them from the proof as well as pushdown. Independent safe
    scope filters remain eligible. No catalog expressions execute.
    """
    scalar_clauses: _Cnf = []
    null_rejecting = False
    for clause in clauses:
        if not all(_pushdown_scalar_filter(filt, catalog, dialects) for _negated, filt in clause):
            continue
        scalar_clauses.append(clause)
        true_on_null = any(
            (filt.op == "is_null" and not negated) or (filt.op == "not_null" and negated)
            for negated, filt in clause
        )
        if not true_on_null:
            null_rejecting = True
    return scalar_clauses if null_rejecting else []


def _route_where_clauses(
    where: BoolExpr | Filter,
    cube_to_idx: dict[str, int],
    catalog: dict[str, Cube],
    dialects: dict[Dialect, DialectStrategy] | None,
) -> tuple[dict[int, _Cnf], _Cnf]:
    """Clone proven-safe foreign conjuncts, retaining every foreign residual."""
    per_partition: dict[int, _Cnf] = {}
    foreign: dict[int, _Cnf] = {}
    cross: _Cnf = []
    for clause in _to_cnf(where):
        idxs: set[int] = set()
        for _negated, lit in clause:
            owner_idx = _partition_for_dim(lit.dimension, cube_to_idx)
            if owner_idx is None:
                raise FederationError(
                    f"where: dimension {lit.dimension!r} resolutions error.",
                    reason="where_references_untouched_cube",
                )
            idxs.add(owner_idx)
        if idxs == {0}:
            per_partition.setdefault(0, []).append(clause)
        else:
            cross.append(clause)
            if len(idxs) == 1:
                foreign.setdefault(next(iter(idxs)), []).append(clause)
    for idx, clauses in foreign.items():
        if safe_clauses := _safe_foreign_conjunction(clauses, catalog, dialects):
            per_partition[idx] = safe_clauses
    return per_partition, cross


def _route_predicates[Partition: (_PartitionPlan, _RawRowPartitionPlan)](
    where: BoolExpr | Filter,
    partitions: list[Partition],
    viewer: AuthContext | None,
    flat_filters: Sequence[Filter],
    dialects: dict[Dialect, DialectStrategy] | None,
) -> tuple[list[Partition], _Cnf]:
    """Retain post-join truth without exporting masked source values.

    Ordinary dimensions retain their source values. Time dependencies use
    typed, unbucketed synthetic dimensions. Masked fields project only the
    underlying leaf's three-valued truth, bound by the fragment compiler.
    NULL tests need an explicit absent-row truth: a missing projected
    IS NULL is TRUE, while a missing projected IS NOT NULL is FALSE.
    Both modes refine their fragment grain before final merge aggregation.
    """
    p: Partition
    cube: Cube
    cube_to_idx = {c.name: i for i, p in enumerate(partitions) for c in p.cubes}
    catalog = {c.name: c for p in partitions for c in p.cubes}
    per_partition, cross = _route_where_clauses(where, cube_to_idx, catalog, dialects)
    flat_keys = {f.model_dump_json() for f in flat_filters}
    leaves: dict[int, dict[str, Filter]] = {}
    for clause in cross:
        for _negated, filt in clause:
            leaves.setdefault(cube_to_idx[cube_of(filt.dimension)], {})[filt.model_dump_json()] = (
                filt
            )
    replacements: dict[str, Filter] = {}
    out: list[Partition] = []
    for idx, p in enumerate(partitions):
        cubes = list(p.cubes)
        cube_indices = {cube.name: i for i, cube in enumerate(cubes)}
        source_catalog = {cube.name: cube for cube in p.cubes}
        names = {
            fld.name
            for cube in cubes
            for fld in chain(cube.dimensions, cube.time_dimensions, cube.measures, cube.segments)
        }
        names.update(alias for cube in cubes for dim in cube.dimensions for alias in dim.aliases)
        dimensions = list(p.sub_query.dimensions)
        dim_columns = dict(p.dim_columns)
        projections = dict(p.predicate_projections)
        temporal_refs: dict[str, str] = {}
        for key, filt in leaves.get(idx, {}).items():
            cube_idx = cube_indices[cube_of(filt.dimension)]
            cube = cubes[cube_idx]
            _owner, fld = resolve_field(filt.dimension, source_catalog)
            masked = isinstance(fld, (Dimension, Measure)) and field_is_masked(fld, viewer)
            if isinstance(fld, TimeDimension) and filt.dimension in temporal_refs:
                replacements[key] = filt.model_copy(
                    update={"dimension": temporal_refs[filt.dimension]}
                )
                continue
            if masked or not isinstance(fld, Dimension):
                if not isinstance(fld, TimeDimension) and not _source_merge_predicate_equivalent(
                    filt, cube, fld, dialects
                ):
                    raise FederationError(
                        f"Cannot preserve protected predicate truth for {filt.dimension!r} "
                        f"with operator {filt.op!r} on {cube.dialect.value!r}. "
                        "Use a source backend and parameter codec equivalent to the merge, "
                        "or an authorized unmasked field so the merge can evaluate it.",
                        reason="residual_predicate_not_equivalent",
                    )
                name = f"__where_{len(names)}"
                while name in names:
                    name += "_"
                names.add(name)
                temporal = isinstance(fld, TimeDimension)
                synthetic = Dimension(
                    name=name,
                    sql=fld.sql,
                    type=fld.type if isinstance(fld, TimeDimension) else "bool",
                    required_roles=fld.required_roles,
                )
                ref = f"{cube.name}.{name}"
                cubes[cube_idx] = cube.model_copy(
                    update={"dimensions": [*cube.dimensions, synthetic]}
                )
                source_catalog[cube.name] = cubes[cube_idx]
                if temporal:
                    temporal_refs[filt.dimension] = ref
                    replacements[key] = filt.model_copy(update={"dimension": ref})
                else:
                    projections[ref] = (filt, fld)
                    replacements[key] = Filter(dimension=ref, op="eq", values=[True])
            else:
                ref = _append_dimension(dimensions, f"{cube.name}.{fld.name}", source_catalog)
                if ref != filt.dimension:
                    replacements[key] = filt.model_copy(update={"dimension": ref})
            if ref not in dimensions:
                dimensions.append(ref)
            dim_columns[ref] = field_of(ref)
        updates: dict[str, object] = {"dimensions": dimensions}
        clauses = per_partition.get(idx)
        if clauses:
            # Preserve the original flat-only required-filter contract.
            # A WHERE-tree leaf must not become a flat-filter waiver merely
            # because CNF happened to reduce it to a singleton.
            local_filters = list(p.sub_query.filters)
            local_where: _Cnf = []
            for clause in clauses:
                if (
                    len(clause) == 1
                    and not clause[0][0]
                    and clause[0][1].model_dump_json() in flat_keys
                ):
                    local_filters.append(clause[0][1])
                else:
                    local_where.append(clause)
            updates["filters"] = local_filters
            if local_where:
                local = _clauses_to_boolexpr(local_where)
                if p.sub_query.where is not None:
                    local = BoolExpr(op="and", children=[p.sub_query.where, local])
                updates["where"] = (
                    local
                    if isinstance(local, BoolExpr)
                    else BoolExpr(op="and", children=[local, local])
                )
        out.append(
            dc_replace(
                p,
                cubes=cubes,
                sub_query=p.sub_query.model_copy(update=updates),
                dim_columns=dim_columns,
                predicate_projections=projections,
            )
        )
    return out, [
        [(negated, replacements.get(filt.model_dump_json(), filt)) for negated, filt in clause]
        for clause in cross
    ]


def _finalize_partition_columns[Partition: (_PartitionPlan, _RawRowPartitionPlan)](
    partitions: list[Partition], fragments: list[CompiledQuery]
) -> list[Partition]:
    """Resolve every coordinate from emitted columns, after all dependencies exist."""
    out: list[Partition] = []
    for p, fragment in zip(partitions, fragments, strict=True):
        n_dims = len(p.sub_query.dimensions)
        aliases = dict(zip(p.sub_query.dimensions, fragment.columns[:n_dims], strict=True))
        source_catalog = {cube.name: cube for cube in p.cubes}
        for ref in p.sub_query.dimensions:
            owner, resolved = resolve_field(ref, source_catalog)
            aliases[f"{owner.name}.{resolved.name}"] = aliases[ref]
        dim_columns = {**p.dim_columns, **aliases}
        for ref, (projection, _field) in p.predicate_projections.items():
            if isinstance(p, _PartitionPlan) and isinstance(projection, TimeWindow):
                dim_columns[projection.dimension] = aliases[ref]
        n_time = len(fragment.columns) - n_dims - len(p.sub_query.measures)
        if p.sub_query.time_dimension is not None and n_time:
            dim_columns[p.sub_query.time_dimension.dimension] = fragment.columns[n_dims]
        bridge_columns = {ref: aliases[ref] for ref in p.bridge_columns}
        if isinstance(p, _PartitionPlan):
            offset = n_dims + n_time
            measure_aliases = dict(
                zip(p.sub_query.measures, fragment.columns[offset:], strict=True)
            )
            out.append(
                dc_replace(
                    p,
                    dim_columns=dim_columns,
                    bridge_columns=bridge_columns,
                    measure_columns={ref: measure_aliases[ref] for ref in p.measure_columns},
                    avg_columns={
                        ref: dc_replace(
                            state,
                            columns=(
                                measure_aliases[f"{cube_of(ref)}.{state.components[0].name}"],
                                measure_aliases[f"{cube_of(ref)}.{state.components[1].name}"],
                            ),
                        )
                        for ref, state in p.avg_columns.items()
                    },
                )
            )
        else:
            out.append(
                dc_replace(
                    p,
                    dim_columns=dim_columns,
                    bridge_columns=bridge_columns,
                    raw_measure_columns={
                        ref: (aliases[f"{cube_of(ref)}.{col}"] if col else "", agg)
                        for ref, (col, agg) in p.raw_measure_columns.items()
                    },
                    ratio_measure_columns={
                        ref: (
                            aliases[f"{cube_of(ref)}.{num}"] if num else "",
                            num_agg,
                            aliases[f"{cube_of(ref)}.{den}"] if den else "",
                            den_agg,
                        )
                        for ref, (num, num_agg, den, den_agg) in p.ratio_measure_columns.items()
                    },
                    time_col=(
                        aliases[f"{cube_of(p.time_dim_ref)}.{p.time_col}"]
                        if p.time_col is not None and p.time_dim_ref is not None
                        else p.time_col
                    ),
                )
            )
    return out


_RAW_TIME_PREFIX = "__rt_"


def _raw_time_col(time_dim_name: str) -> str:
    return _RAW_TIME_PREFIX + time_dim_name


def _projected_measure_sql(m: Measure) -> str:
    is_count_star = m.agg == "count" and m.sql.strip() == "*"
    body = "1" if is_count_star else m.sql
    if m.filter:
        return f"CASE WHEN {m.filter} THEN {body} ELSE NULL END"
    return body


def _build_partition_sub_query_raw_rows(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    partition_cubes: list[Cube],
    primary_partition: Dialect,
    bridges: list[_Bridge],
    viewer: AuthContext | None,
) -> _RawRowPartitionPlan:
    partition_names = {c.name for c in partition_cubes}
    dialect = partition_cubes[0].dialect
    is_primary = dialect is primary_partition
    raw_measure_columns: dict[str, tuple[str, str]] = {}
    ratio_measure_columns: dict[str, tuple[str, str, str, str]] = {}
    synthetic_dims: dict[str, list[Dimension]] = {}
    projected_raw: dict[tuple[str, str], str] = {}
    measure_owners: dict[str, Cube] = {}

    def _register_raw(owner_cube_name: str, m: Measure) -> tuple[str, str]:
        is_count_star_no_filter = m.agg == "count" and m.sql.strip() == "*" and not m.filter
        if is_count_star_no_filter:
            return ("", "count")
        key = (owner_cube_name, m.name)
        raw_col = projected_raw.get(key)
        if raw_col is None:
            extra = synthetic_dims.setdefault(owner_cube_name, [])
            raw_col = _synthetic_dimension_name(
                catalog[owner_cube_name], _raw_measure_col(m.name), extra
            )
            projected_raw[key] = raw_col
            extra.append(Dimension(name=raw_col, sql=_projected_measure_sql(m), type="number"))
        return (raw_col, m.agg)

    for ref in q.measures:
        owner = _resolve_field_to_cube(ref, catalog)
        if owner.name not in partition_names:
            if is_primary:
                raise FederationError(
                    f"Measure {ref!r} non-primary partition.", reason="measure_non_primary"
                )
            continue
        measure_owners.setdefault(owner.name, owner)
        m_name = field_of(ref)
        m = next(x for x in owner.measures if x.name == m_name)
        if field_is_masked(m, viewer):
            # No input is needed solely to emit a final mask. A separately
            # authorized, unmasked catalog ratio may still require this
            # measure internally, but must not supply the masked output.
            raw_measure_columns[ref] = ("", "sum")
            continue
        if m.agg == "ratio":
            assert m.numerator is not None and m.denominator is not None
            num_m = next(x for x in owner.measures if x.name == m.numerator)
            den_m = next(x for x in owner.measures if x.name == m.denominator)
            if num_m.agg == "ratio" or den_m.agg == "ratio":
                raise FederationError(
                    "Nested ratio measures are not supported in raw_rows federation.",
                    reason="nested_ratio_in_raw_rows",
                )
            num_col, num_agg = _register_raw(owner.name, num_m)
            den_col, den_agg = _register_raw(owner.name, den_m)
            ratio_measure_columns[ref] = (num_col, num_agg, den_col, den_agg)
            continue
        raw_col, agg = _register_raw(owner.name, m)
        raw_measure_columns[ref] = (raw_col, agg)

    sub_dimensions: list[str] = []
    dim_columns: dict[str, str] = {}
    for ref in q.dimensions:
        owner = _resolve_field_to_cube(ref, catalog)
        if owner.name in partition_names:
            sub_dimensions.append(ref)
            dim_columns[ref] = field_of(ref)

    time_col: str | None = None
    time_dim_ref: str | None = None
    time_projections: dict[
        str, tuple[Filter | TimeWindow, Dimension | Measure | TimeDimension | Segment]
    ] = {}
    sub_time_dim: TimeWindow | None = None
    if q.time_dimension is not None:
        td_cube = _resolve_field_to_cube(q.time_dimension.dimension, catalog)
        if td_cube.name in partition_names:
            # Window bounds use the ordinary timestamp binding contract,
            # independently of the declared DATE/time projection type.
            sub_time_dim = q.time_dimension.model_copy(
                update={"granularity": None, "fill_nulls_with": None}
            )
            if not q.ungrouped and q.time_dimension.granularity is not None:
                _, td_field = resolve_field(q.time_dimension.dimension, catalog)
                assert isinstance(td_field, TimeDimension)
                td_name = td_field.name
                time_dimensions = synthetic_dims.setdefault(td_cube.name, [])
                raw_name = _synthetic_dimension_name(
                    td_cube, _raw_time_col(td_name), time_dimensions
                )
                time_dimensions.append(
                    Dimension(
                        name=raw_name,
                        sql=td_field.sql,
                        type=td_field.type,
                        required_roles=td_field.required_roles,
                    )
                )
                # Compute the owning backend's actual bucket per occurrence,
                # without GROUP BY or DISTINCT. Merge only groups these already
                # bucketed coordinates; it cannot reconstruct a source clock.
                time_col = raw_name
                time_dim_ref = q.time_dimension.dimension
                bucket_ref = f"{td_cube.name}.{raw_name}"
                time_projections[bucket_ref] = (q.time_dimension, td_field)
                sub_dimensions.append(bucket_ref)

    if synthetic_dims:
        for i, cube in enumerate(partition_cubes):
            if extra := synthetic_dims.get(cube.name):
                partition_cubes[i] = cube.model_copy(
                    update={"dimensions": [*cube.dimensions, *extra]}
                )

    sub_segments = [s for s in q.segments if cube_of(s) in partition_names]
    partition_catalog = {cube.name: cube for cube in partition_cubes}
    bridge_columns: dict[str, str] = {}
    for b in bridges:
        if b.left_cube.name in partition_names:
            ref = f"{b.left_cube.name}.{b.left_dim}"
            _append_dimension(sub_dimensions, ref, partition_catalog)
            bridge_columns[ref] = b.left_dim
        if b.right_cube.name in partition_names:
            ref = f"{b.right_cube.name}.{b.right_dim}"
            _append_dimension(sub_dimensions, ref, partition_catalog)
            bridge_columns[ref] = b.right_dim

    for ref, (col, _) in raw_measure_columns.items():
        if col:
            sub_dimensions.append(f"{_resolve_field_to_cube(ref, catalog).name}.{col}")
    for _, (num_col, _, den_col, _) in ratio_measure_columns.items():
        for cube_name in partition_names:
            for col in (num_col, den_col):
                if col and any(d.name == col for d in synthetic_dims.get(cube_name, [])):
                    qualified = f"{cube_name}.{col}"
                    if qualified not in sub_dimensions:
                        sub_dimensions.append(qualified)

    # Even a masked or COUNT(*) output depends on its owning relation's row
    # bag, authorization and required filters. Keep that scan without exporting
    # the protected expression, its NULLness, or its measure-local filter.
    dimension_owners = {cube_of(ref) for ref in sub_dimensions}
    presence_refs: list[str] = []
    for owner_name in measure_owners:
        if owner_name in dimension_owners:
            continue
        index = next(i for i, cube in enumerate(partition_cubes) if cube.name == owner_name)
        cube = partition_cubes[index]
        name = _synthetic_dimension_name(cube, "__row_presence")
        presence = Dimension(name=name, sql="1", type="number")
        partition_cubes[index] = cube.model_copy(
            update={"dimensions": [*cube.dimensions, presence]}
        )
        presence_refs.append(f"{owner_name}.{name}")

    sub_query = SemanticQuery(
        measures=[],
        dimensions=[*presence_refs, *sub_dimensions],
        time_dimension=sub_time_dim,
        segments=sub_segments,
        ungrouped=True,
    )
    return _RawRowPartitionPlan(
        dialect=dialect,
        cubes=partition_cubes,
        sub_query=sub_query,
        raw_measure_columns=raw_measure_columns,
        ratio_measure_columns=ratio_measure_columns,
        dim_columns=dim_columns,
        bridge_columns=bridge_columns,
        time_col=time_col,
        time_dim_ref=time_dim_ref,
        predicate_projections=time_projections,
    )


def _build_raw_rows_spec(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    primary_partition: Dialect,
    partitions: list[_RawRowPartitionPlan],
    bridges: list[_Bridge],
    output_column_meta: list[ColumnMeta],
    *,
    cross_partition_clauses: _Cnf | None = None,
) -> MergeSpec:
    """Raw-rows merge spec: fragments stream ungrouped rows with source
    buckets, so the merge applies the full aggregation and HAVING. The
    measure ``merge_agg`` carries the raw aggregate (``sum`` / ``avg`` /
    a percentile / …); ``ratio`` records its per-side aggregates.
    Delegates assembly to :func:`_build_merge_spec`."""
    cube_to_idx = {c.name: i for i, p in enumerate(partitions) for c in p.cubes}

    time_output: _TimeOutput | None = None
    if (
        q.time_dimension is not None
        and q.time_dimension.granularity is not None
        and not q.ungrouped
    ):
        idx = cube_to_idx[_resolve_field_to_cube(q.time_dimension.dimension, catalog).name]
        plan = partitions[idx]
        assert plan.time_col is not None
        time_output = (
            _output_name(q, q.time_dimension.dimension),
            FragmentColumn(idx, plan.time_col),
            None,
        )

    measure_outputs: dict[str, MeasureOutput] = {}
    for position, ref in enumerate(q.measures, start=len(output_column_meta) - len(q.measures)):
        owner, measure = resolve_field(ref, catalog)
        assert isinstance(measure, Measure)
        canonical_ref = f"{owner.name}.{measure.name}"
        idx = cube_to_idx[owner.name]
        plan = partitions[idx]
        output_name = _output_name(q, ref)
        meta = _output_meta(output_column_meta[position], output_name)
        if meta.masked:
            measure_outputs[canonical_ref] = MeasureOutput(
                output_name=output_name,
                merge_agg="masked",
                column_meta=meta,
                mask_value=measure.mask_value,
            )
        elif ref in plan.ratio_measure_columns:
            num_col, num_agg, den_col, den_agg = plan.ratio_measure_columns[ref]
            measure_outputs[canonical_ref] = MeasureOutput(
                output_name=output_name,
                merge_agg="ratio",
                numerator=FragmentColumn(idx, num_col),
                denominator=FragmentColumn(idx, den_col),
                numerator_agg=_as_merge_agg(num_agg),
                denominator_agg=_as_merge_agg(den_agg),
                column_meta=meta,
                mask_value=measure.mask_value,
            )
        else:
            col, agg = plan.raw_measure_columns[ref]
            measure_outputs[canonical_ref] = MeasureOutput(
                output_name=output_name,
                merge_agg=_as_merge_agg(agg),
                source=FragmentColumn(idx, col),
                column_meta=meta,
                mask_value=measure.mask_value,
            )

    return _build_merge_spec(
        q,
        catalog,
        primary_partition,
        partitions,
        bridges,
        output_column_meta,
        mode="raw_rows",
        measure_outputs=measure_outputs,
        time_output=time_output,
        cross_partition_clauses=cross_partition_clauses,
    )


def _merge_meta_for_dim(
    ref: str,
    partitions: Sequence[_MergePartition],
    fragments: list[CompiledQuery],
    cube_to_idx: dict[str, int],
) -> ColumnMeta:
    """Output ColumnMeta for a merged dimension — inherits the fragment's
    column meta (kind/unit/display) under the unqualified output name."""
    idx = cube_to_idx[cube_of(ref)]
    col = partitions[idx].dim_columns[ref]
    for cm in fragments[idx].column_meta:
        if cm.name == col:
            return ColumnMeta(
                name=field_of(ref),
                kind=cm.kind,
                display_name=cm.display_name,
                unit=cm.unit,
                display_unit=cm.display_unit,
                format=cm.format,
                storage_type=cm.storage_type,
                masked=cm.masked,
                ordinal=cm.ordinal,
            )
    return ColumnMeta(name=field_of(ref), kind="dimension")


def _merge_meta_for_measure(
    ref: str, catalog: dict[str, Cube], viewer: AuthContext | None
) -> ColumnMeta:
    """Output ColumnMeta for a merged measure — carries the cube measure's
    unit/format so the merged result presents like a single-source query."""
    owner = _resolve_field_to_cube(ref, catalog)
    m_name = field_of(ref)
    m = next(x for x in owner.measures if x.name == m_name)
    return ColumnMeta(
        name=m_name,
        kind="measure",
        display_name=m.display_name or m_name.replace("_", " ").title(),
        unit=m.unit,
        display_unit=m.display_unit,
        format=m.format,
        storage_type=infer_measure_storage_type(m.agg),
        masked=field_is_masked(m, viewer),
    )


def _merge_output_columns(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    partitions: Sequence[_MergePartition],
    fragments: list[CompiledQuery],
    *,
    time_output: tuple[str, ColumnMeta] | None,
    viewer: AuthContext | None,
) -> tuple[list[str], list[ColumnMeta]]:
    """The user-facing output columns + meta for a merged plan: dims, then
    the (mode-specific) time column, then measures. Shared by both
    pipelines — only ``time_output`` differs (raw-rows buckets the name)."""
    cube_to_idx = {c.name: i for i, p in enumerate(partitions) for c in p.cubes}
    columns = [_output_name(q, r) for r in q.dimensions]
    meta = [
        _output_meta(_merge_meta_for_dim(r, partitions, fragments, cube_to_idx), _output_name(q, r))
        for r in q.dimensions
    ]
    if time_output is not None:
        col, cm = time_output
        columns.append(col)
        meta.append(cm)
    for r in q.measures:
        output_name = _output_name(q, r)
        columns.append(output_name)
        meta.append(_output_meta(_merge_meta_for_measure(r, catalog, viewer), output_name))
    if not columns:
        raise CompileError("Compiled query has no SELECT projections.")
    return columns, meta


def _compile_raw_rows(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    grouped: dict[Dialect, list[Cube]],
    backend_order: list[Dialect],
    primary_partition: Dialect,
    bridges: list[_Bridge],
    *,
    context: dict[str, str] | None,
    group_by_alias: bool,
    having_alias: bool,
    dialects: dict[Dialect, DialectStrategy] | None,
    viewer: AuthContext | None,
    policy: PolicyFn | None,
    scope_fns: dict[str, ScopeFn] | None,
    catalog_context: CatalogContext | None,
    discovery_catalog: dict[str, Cube],
) -> FederatedPlan:
    partitions = [
        _build_partition_sub_query_raw_rows(
            q, catalog, list(grouped[b]), primary_partition, bridges, viewer
        )
        for b in backend_order
    ]
    cross_partition_clauses: _Cnf = []
    predicate = _query_predicate(q)
    if predicate is not None:
        partitions, cross_partition_clauses = _route_predicates(
            predicate, partitions, viewer, q.filters, dialects
        )

    fragments = [
        compile_federated_fragment(
            p.sub_query,
            _scoped_catalog(p.cubes),
            p.predicate_projections,
            context=context,
            group_by_alias=group_by_alias,
            having_alias=having_alias,
            dialects=dialects,
            viewer=viewer,
            policy=policy,
            scope_fns=scope_fns,
            _allow_unbounded_ungrouped=True,
            catalog_context=catalog_context,
            source_catalog=catalog,
            source_time_window=q.time_dimension,
            discovery_catalog=discovery_catalog,
        )
        for p in partitions
    ]
    partitions = _finalize_partition_columns(partitions, fragments)

    time_output: tuple[str, ColumnMeta] | None = None
    if (
        q.time_dimension is not None
        and q.time_dimension.granularity is not None
        and not q.ungrouped
    ):
        time_name = _output_name(q, q.time_dimension.dimension)
        _, time_field = resolve_field(q.time_dimension.dimension, catalog)
        assert isinstance(time_field, TimeDimension)
        time_output = (
            time_name,
            ColumnMeta(
                name=time_name,
                kind="time",
                display_name=time_field.display_name or _humanize(time_field.name),
                storage_type="time",
                masked=field_is_masked(time_field, viewer),
            ),
        )
    output_columns, output_column_meta = _merge_output_columns(
        q, catalog, partitions, fragments, time_output=time_output, viewer=viewer
    )

    merge_spec = _build_raw_rows_spec(
        q,
        catalog,
        primary_partition,
        partitions,
        bridges,
        output_column_meta,
        cross_partition_clauses=cross_partition_clauses,
    )
    return FederatedPlan(
        fragments=fragments,
        merge_spec=merge_spec,
        columns=output_columns,
        column_meta=output_column_meta,
    )


# ---------------------------------------------------------------------------
# Cross-backend symmetric aggregation
#
# The federated twin of :func:`semql.logical._detect_symmetric_agg`. Two or
# more additive-measure facts that conform to one shared bridge cube, but live
# on *different* backends, can still be combined safely: pre-aggregate each
# fact to the conformed key on its own backend, then LEFT-join per-fact
# aggregates onto the bridge. The executor applies observed-fact membership
# using each fact key, excluding bridge-only entities without dropping
# one-sided or all-null fact rows. Each fact is aggregated before the merge,
# so the cross-fragment join cannot multiply measures. The bridge remains
# primary to preserve its declared join semantics and dimensions.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SymmetricFact:
    cube: Cube
    key_dim: str  # dimension on the fact exposing its conformed key to the bridge
    measure_refs: tuple[str, ...]  # qualified measure refs owned by this fact


@dataclass(frozen=True)
class _CrossBackendSymmetric:
    bridge: Cube
    bridge_key_dim: str  # dimension on the bridge exposing the conformed key
    facts: tuple[_SymmetricFact, ...]


def _detect_cross_backend_symmetric(
    q: SemanticQuery, catalog: dict[str, Cube], touched: list[Cube]
) -> _CrossBackendSymmetric | None:
    """Recognise the cross-backend symmetric shape, or ``None`` to fall back
    to the ``measures_span_backends`` refusal.

    Conservative on purpose — mirrors the single-backend detector: two or more
    fact cubes each carrying an additive (``sum`` / ``count``) measure, all the
    *many* side of a join to one shared bridge cube that is the only non-fact
    touched cube; every projected dimension on the bridge; conformed keys are
    simple ``{a}.col = {b}.col`` equality on the same bridge column; no time
    breakdown, where-tree, derived measures, segments, compare, or
    ungrouped. HAVING is fine — it applies at the merge, against the
    re-aggregated measure aliases. Anything outside that stays a refusal
    so the emit path never sees a half-supported query."""
    if (
        q.ungrouped
        or q.where is not None
        or q.derived_measures
        or q.segments
        or q.compare is not None
        or q.time_dimension is not None
    ):
        return None
    if not q.measures:
        return None
    # Require a grouping dimension on the bridge. Without one the bridge isn't
    # even referenced (so it never enters ``touched``), and pure cross-backend
    # totals are two independent scalar aggregates — a simpler plan than this
    # symmetric one. Refuse that here; it can grow its own path later.
    if not q.dimensions:
        return None

    fact_order: list[str] = []
    fact_by_name: dict[str, Cube] = {}
    measures_by_fact: dict[str, list[str]] = {}
    for ref in q.measures:
        owner = _resolve_field_to_cube(ref, catalog)
        m_name = field_of(ref)
        m = next((x for x in owner.measures if x.name == m_name), None)
        if m is None or m.agg not in ("sum", "count"):
            return None
        if owner.name not in fact_by_name:
            fact_by_name[owner.name] = owner
            fact_order.append(owner.name)
        measures_by_fact.setdefault(owner.name, []).append(ref)
    if len(fact_order) < 2:
        return None
    # Must genuinely span backends — otherwise a non-federated path applies.
    if len({fact_by_name[n].dialect for n in fact_order}) < 2:
        return None

    # Shared many-side parent (the bridge), from declared joins among touched
    # cubes — same basis as the chasm-trap guard.
    in_scope = {c.name for c in touched}
    parents: dict[str, set[str]] = {}
    join_by_pair: dict[tuple[str, str], Join] = {}
    for cube in touched:
        for j in cube.joins:
            if j.to not in in_scope:
                continue
            join_by_pair[(cube.name, j.to)] = j
            if j.relationship == "many_to_one":
                parents.setdefault(cube.name, set()).add(j.to)
            elif j.relationship == "one_to_many":
                parents.setdefault(j.to, set()).add(cube.name)
    shared = set(parents.get(fact_order[0], set()))
    for name in fact_order[1:]:
        shared &= parents.get(name, set())
    shared -= set(fact_order)
    if len(shared) != 1:
        return None
    bridge_name = next(iter(shared))
    if bridge_name not in catalog:
        return None
    bridge = catalog[bridge_name]
    # The bridge must be the only non-fact touched cube.
    if {c.name for c in touched} != set(fact_order) | {bridge_name}:
        return None
    # Every projected dimension must live on the bridge.
    for ref in q.dimensions:
        if _resolve_field_to_cube(ref, catalog).name != bridge_name:
            return None

    facts: list[_SymmetricFact] = []
    bridge_key_dims: set[str] = set()
    for name in fact_order:
        fact_cube = fact_by_name[name]
        fwd = join_by_pair.get((name, bridge_name))
        rev = join_by_pair.get((bridge_name, name))
        # _parse_bridge validates simple equality + key-type compatibility. A
        # non-simple join means the shape isn't eligible (fall back to the
        # generic refusal); a real type-coercion hazard is worth surfacing.
        try:
            if fwd is not None:
                br = _parse_bridge(fact_cube, bridge, fwd)
                fact_dim, bridge_dim = br.left_dim, br.right_dim
            elif rev is not None:
                br = _parse_bridge(bridge, fact_cube, rev)
                fact_dim, bridge_dim = br.right_dim, br.left_dim
            else:
                return None
        except FederationError as exc:
            if exc.reason == "cross_cube_type_coercion":
                raise
            return None
        bridge_key_dims.add(bridge_dim)
        facts.append(
            _SymmetricFact(
                cube=fact_cube, key_dim=fact_dim, measure_refs=tuple(measures_by_fact[name])
            )
        )
    # All facts must conform on the same bridge column.
    if len(bridge_key_dims) != 1:
        return None
    return _CrossBackendSymmetric(
        bridge=bridge, bridge_key_dim=bridge_key_dims.pop(), facts=tuple(facts)
    )


def _compile_cross_backend_symmetric(
    q: SemanticQuery,
    sym: _CrossBackendSymmetric,
    catalog: dict[str, Cube],
    *,
    context: dict[str, str] | None,
    group_by_alias: bool,
    having_alias: bool,
    dialects: dict[Dialect, DialectStrategy] | None,
    views: dict[str, View] | None,
    viewer: AuthContext | None,
    policy: PolicyFn | None,
    scope_fns: dict[str, ScopeFn] | None,
    catalog_context: CatalogContext | None,
    discovery_catalog: dict[str, Cube],
) -> FederatedPlan:
    """Emit bridge-primary fact aggregates with observed-fact membership.

    The merge applies the existing bridge joins, then excludes bridge-only
    rows using the non-null fact-key sources recorded on its MergeSpec.
    """
    # Symmetric lowering also splits facts sharing the bridge's backend into
    # separate fragments. Their keys cross a merge boundary just like remote keys.
    _require_unmasked_key(sym.bridge, _dim_by_name(sym.bridge, sym.bridge_key_dim), viewer)
    for fact in sym.facts:
        _require_unmasked_key(fact.cube, _dim_by_name(fact.cube, fact.key_dim), viewer)

    def _compile(sub: SemanticQuery, cubes: list[Cube]) -> CompiledQuery:
        return compile_query(
            sub,
            _scoped_catalog(cubes),
            context=context,
            group_by_alias=group_by_alias,
            having_alias=having_alias,
            dialects=dialects,
            views=views,
            viewer=viewer,
            policy=policy,
            scope_fns=scope_fns,
            catalog_context=catalog_context,
            _discovery_catalog=discovery_catalog,
        )

    # Fragment 0 (primary): the bridge, projecting requested dims + the
    # conformed key (needed for the join, not necessarily output).
    bridge_key_ref = f"{sym.bridge.name}.{sym.bridge_key_dim}"
    # Fragment coordinates belong to declarations, not input synonyms or
    # outer output aliases. Canonicalize before deciding whether the key
    # needs a hidden projection, so a selected key synonym is reused.
    bridge_columns = [(ref, resolve_field(ref, catalog)[1].name) for ref in q.dimensions]
    bridge_dims = [f"{sym.bridge.name}.{name}" for _, name in bridge_columns]
    if bridge_key_ref not in bridge_dims:
        bridge_dims.append(bridge_key_ref)
    bridge_filters = [f for f in q.filters if cube_of(f.dimension) == sym.bridge.name]
    bridge_frag = _compile(
        SemanticQuery(measures=[], dimensions=bridge_dims, filters=bridge_filters),
        [sym.bridge],
    )
    fragments: list[CompiledQuery] = [bridge_frag]

    bridges: list[BridgeJoin] = []
    measure_outputs: dict[str, MeasureOutput] = {}
    for idx, fact in enumerate(sym.facts, start=1):
        fact_key_ref = f"{fact.cube.name}.{fact.key_dim}"
        fact_filters = [f for f in q.filters if cube_of(f.dimension) == fact.cube.name]
        frag = _compile(
            SemanticQuery(
                measures=list(fact.measure_refs),
                dimensions=[fact_key_ref],
                filters=fact_filters,
            ),
            [fact.cube],
        )
        fragments.append(frag)
        bridges.append(
            BridgeJoin(
                left=FragmentColumn(0, sym.bridge_key_dim),
                right=FragmentColumn(idx, fact.key_dim),
            )
        )
        for ref in fact.measure_refs:
            owner, measure = resolve_field(ref, catalog)
            assert isinstance(measure, Measure)
            canonical_ref = f"{owner.name}.{measure.name}"
            m_name = measure.name
            output_name = _output_name(q, ref)
            meta = _output_meta(next(m for m in frag.column_meta if m.name == m_name), output_name)
            # Each fragment already aggregated to the conformed key; the merge
            # sums per group (identity when grouping by the key, a real fold
            # when grouping by a coarser bridge dimension). Unlike ordinary
            # COUNT recomposition, an absent fact state must stay NULL here:
            # the symmetric population contract does not zero-fill missing facts.
            measure_outputs[canonical_ref] = MeasureOutput(
                output_name=output_name,
                merge_agg="masked" if meta.masked else "sum",
                source=None if meta.masked else FragmentColumn(idx, m_name),
                column_meta=meta,
                mask_value=measure.mask_value,
            )

    dimension_outputs: list[DimensionOutput] = []
    for ref, source_name in bridge_columns:
        alias = _output_name(q, ref)
        meta = _output_meta(
            next(m for m in bridge_frag.column_meta if m.name == source_name), alias
        )
        dimension_outputs.append(
            DimensionOutput(
                output_name=alias,
                sources=[FragmentColumn(0, source_name)],
                column_meta=meta,
            )
        )

    ordered_measures = _ordered_measure_outputs(q, catalog, measure_outputs)
    having, order = _merge_output_clauses(q, catalog, dimension_outputs, measure_outputs)

    merge_spec = MergeSpec(
        primary_index=0,
        bridges=bridges,
        dimensions=dimension_outputs,
        measures=ordered_measures,
        having=having,
        order_by=order,
        limit=q.limit,
        offset=q.offset,
        mode="distributive",
        cross_partition_clauses=(),
        merge_key_requirements=(
            MergeKeyRequirement(fragment_index=0, columns=(sym.bridge_key_dim,)),
        ),
        observed_fact_sources=tuple(
            FragmentColumn(i, fact.key_dim) for i, fact in enumerate(sym.facts, start=1)
        ),
    )

    output_columns = [d.output_name for d in dimension_outputs]
    output_columns += [m.output_name for m in ordered_measures]
    output_column_meta = [d.column_meta for d in dimension_outputs]
    output_column_meta += [m.column_meta for m in ordered_measures]
    return FederatedPlan(
        fragments=fragments,
        merge_spec=merge_spec,
        columns=output_columns,
        column_meta=output_column_meta,
    )


def _merge_spec_dump(spec: MergeSpec) -> dict[str, object]:
    return {
        "primary_index": spec.primary_index,
        "bridges": [
            {
                "left": {
                    "fragment_index": b.left.fragment_index,
                    "column_name": b.left.column_name,
                },
                "right": {
                    "fragment_index": b.right.fragment_index,
                    "column_name": b.right.column_name,
                },
                "join_kind": b.join_kind,
            }
            for b in spec.bridges
        ],
        "dimensions": [
            {
                "output_name": d.output_name,
                "sources": [
                    {"fragment_index": s.fragment_index, "column_name": s.column_name}
                    for s in d.sources
                ],
                "column_meta": d.column_meta.model_dump(),
                "time_grain": d.time_grain,
            }
            for d in spec.dimensions
        ],
        "measures": [
            {
                "output_name": m.output_name,
                "merge_agg": m.merge_agg,
                "column_meta": m.column_meta.model_dump(),
                "source": _fragment_column_dump(m.source),
                "sum_source": _fragment_column_dump(m.sum_source),
                "count_source": _fragment_column_dump(m.count_source),
                "numerator": _fragment_column_dump(m.numerator),
                "denominator": _fragment_column_dump(m.denominator),
                "numerator_agg": m.numerator_agg,
                "denominator_agg": m.denominator_agg,
                "mask_value": m.mask_value,
            }
            for m in spec.measures
        ],
        "having": [f.model_dump(mode="json") for f in spec.having],
        "order_by": [list(item) for item in spec.order_by],
        "limit": spec.limit,
        "offset": spec.offset,
        "mode": spec.mode,
        "distinct": spec.distinct,
        "cross_partition_clauses": [
            [_cross_literal_dump(literal) for literal in clause]
            for clause in spec.cross_partition_clauses
        ],
        "merge_key_requirements": [
            {
                "fragment_index": r.fragment_index,
                "columns": list(r.columns),
                "nulls_equal": r.nulls_equal,
            }
            for r in spec.merge_key_requirements
        ],
        "observed_fact_sources": [
            {"fragment_index": s.fragment_index, "column_name": s.column_name}
            for s in spec.observed_fact_sources
        ],
        "analysis": spec.analysis.model_dump(mode="json"),
    }


def _cross_literal_dump(literal: _ResolvedCrossLiteral) -> list[object]:
    negated, fragment_index, column_name, op, values = literal
    encoded: list[object] = []
    for value in values:
        if isinstance(value, DecimalLiteral):
            encoded.append(value.model_dump(mode="json"))
        elif isinstance(value, (str, int, float, bool)):
            encoded.append(value)
        else:
            raise ValueError("Unsupported residual filter value.")
    return [negated, fragment_index, column_name, op, encoded]


def _cross_literal_validate(data: object) -> _ResolvedCrossLiteral:
    if not isinstance(data, (list, tuple)) or len(cast(Sequence[object], data)) != 5:
        raise ValueError("Residual filter literal must contain five items.")
    literal = cast(Sequence[object], data)
    negated, fragment_index, column_name, op, raw_values = literal
    if not isinstance(negated, bool) or not isinstance(column_name, str):
        raise ValueError("Residual filter requires a Boolean negation and string column.")
    if not isinstance(op, str) or op not in _RESIDUAL_FILTER_OPS:
        raise ValueError("Unsupported residual filter operation.")
    if not isinstance(raw_values, (list, tuple)):
        raise ValueError("Residual filter values must be an array.")
    values: list[str | int | float | bool | DecimalLiteral] = []
    for value in cast(Sequence[object], raw_values):
        if isinstance(value, dict):
            payload = cast(dict[str, object], value)
            if payload.get("kind") != "decimal":
                raise ValueError("Unsupported residual filter value tag.")
            try:
                values.append(DecimalLiteral.model_validate(payload))
            except ValueError:
                raise ValueError("Invalid residual decimal literal.") from None
        elif isinstance(value, (str, int, float, bool)):
            values.append(value)
        else:
            raise ValueError("Unsupported residual filter value.")
    if op in ("is_true", "is_not_false"):
        # These compact truth tests are private merge operations, not FilterOp.
        if values:
            raise ValueError("Residual truth tests do not accept values.")
    elif op not in ("is_null", "not_null") and not values:
        raise ValueError("Residual comparison and membership require values.")
    return (
        negated,
        _wire_int(fragment_index, field="MergeSpec.cross_partition_clauses[].fragment_index"),
        column_name,
        op,
        tuple(values),
    )


def _cross_clauses_validate(data: object) -> tuple[_ResolvedCrossClause, ...]:
    if not isinstance(data, (list, tuple)):
        raise ValueError("Residual clauses must be an array.")
    clauses: list[_ResolvedCrossClause] = []
    for clause in cast(Sequence[object], data):
        if not isinstance(clause, (list, tuple)) or not clause:
            raise ValueError("Residual clause must be a nonempty array.")
        clauses.append(
            tuple(_cross_literal_validate(item) for item in cast(Sequence[object], clause))
        )
    return tuple(clauses)


def _fragment_column_dump(source: FragmentColumn | None) -> dict[str, object] | None:
    if source is None:
        return None
    return {"fragment_index": source.fragment_index, "column_name": source.column_name}


def _wire_int(value: object, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field} must be an integer.")
    return value


def _fragment_column_validate(data: object) -> FragmentColumn | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("FragmentColumn must be an object.")
    payload = cast(dict[str, object], data)
    fragment_index = payload.get("fragment_index")
    column_name = payload.get("column_name")
    if not isinstance(column_name, str):
        raise ValueError("FragmentColumn.column_name must be a string.")
    return FragmentColumn(
        fragment_index=_wire_int(fragment_index, field="FragmentColumn.fragment_index"),
        column_name=column_name,
    )


def _merge_spec_validate(data: dict[str, object]) -> MergeSpec:
    return MergeSpec(
        primary_index=_wire_int(data["primary_index"], field="MergeSpec.primary_index"),
        bridges=[
            BridgeJoin(
                left=cast(FragmentColumn, _fragment_column_validate(item["left"])),
                right=cast(FragmentColumn, _fragment_column_validate(item["right"])),
                join_kind=cast(
                    Literal["left", "inner", "full_outer"], item.get("join_kind", "left")
                ),
            )
            for item in cast(list[dict[str, object]], data.get("bridges", []))
        ],
        dimensions=[
            DimensionOutput(
                output_name=str(item["output_name"]),
                sources=[
                    cast(FragmentColumn, _fragment_column_validate(source))
                    for source in cast(list[dict[str, object]], item["sources"])
                ],
                column_meta=ColumnMeta.model_validate(cast(dict[str, object], item["column_meta"])),
                time_grain=cast(str | None, item.get("time_grain")),
            )
            for item in cast(list[dict[str, object]], data.get("dimensions", []))
        ],
        measures=[
            MeasureOutput(
                output_name=str(item["output_name"]),
                merge_agg=cast(MergeAgg, item["merge_agg"]),
                column_meta=ColumnMeta.model_validate(cast(dict[str, object], item["column_meta"])),
                source=_fragment_column_validate(item.get("source")),
                sum_source=_fragment_column_validate(item.get("sum_source")),
                count_source=_fragment_column_validate(item.get("count_source")),
                numerator=_fragment_column_validate(item.get("numerator")),
                denominator=_fragment_column_validate(item.get("denominator")),
                numerator_agg=cast(MergeAgg | None, item.get("numerator_agg")),
                denominator_agg=cast(MergeAgg | None, item.get("denominator_agg")),
                mask_value=cast(str | None, item.get("mask_value")),
            )
            for item in cast(list[dict[str, object]], data.get("measures", []))
        ],
        having=[
            Filter.model_validate(item)
            for item in cast(list[dict[str, object]], data.get("having", []))
        ],
        order_by=[
            (str(item[0]), cast(Literal["asc", "desc"], item[1]))
            for item in cast(list[list[object]], data.get("order_by", []))
        ],
        limit=cast(int | None, data.get("limit")),
        offset=cast(int | None, data.get("offset")),
        mode=cast(Literal["distributive", "raw_rows"], data["mode"]),
        distinct=bool(data.get("distinct", False)),
        cross_partition_clauses=_cross_clauses_validate(data.get("cross_partition_clauses", [])),
        merge_key_requirements=tuple(
            MergeKeyRequirement(
                fragment_index=_wire_int(
                    item["fragment_index"],
                    field="MergeSpec.merge_key_requirements[].fragment_index",
                ),
                columns=tuple(cast(list[str], item["columns"])),
                nulls_equal=bool(item.get("nulls_equal", False)),
            )
            for item in cast(list[dict[str, object]], data.get("merge_key_requirements", []))
        ),
        observed_fact_sources=tuple(
            cast(FragmentColumn, _fragment_column_validate(item))
            for item in cast(list[dict[str, object]], data.get("observed_fact_sources", []))
        ),
        analysis=SemanticAnalysis.model_validate(cast(dict[str, object], data["analysis"]))
        if "analysis" in data
        else SemanticAnalysis.unavailable(),
    )


def _validate_federated_aliases(q: SemanticQuery, resolved: _ResolvedFields) -> None:
    selected = set(q.dimensions) | set(q.measures)
    if (
        q.time_dimension is not None
        and q.time_dimension.granularity is not None
        and not q.ungrouped
    ):
        selected.add(q.time_dimension.dimension)
    collisions = output_column_collisions(
        [dim.name for _, dim in resolved.dim_fields],
        [measure.name for _, measure in resolved.measure_fields],
    )
    base_names = {
        output_alias(cube.name, field.name, collisions)
        for cube, field in [*resolved.dim_fields, *resolved.measure_fields]
    }
    if (
        q.time_dimension is not None
        and q.time_dimension.granularity is not None
        and not q.ungrouped
        and resolved.time_dim is not None
    ):
        time_name = resolved.time_output_name or resolved.time_dim.name
        base_names.add(f"{time_name}_{q.time_dimension.granularity}")
    for alias, ref in q.aliases.items():
        if ref not in selected:
            raise FederationError(
                f"Alias {alias!r} targets a field that is not selected.",
                reason="alias_target_not_selected",
            )
        if alias in base_names:
            raise FederationError(
                f"Alias {alias!r} collides with a selected output name.",
                reason="alias_output_collision",
            )


def compile_federated_query(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    *,
    context: dict[str, str] | None = None,
    group_by_alias: bool = True,
    having_alias: bool = False,
    dialects: dict[Dialect, DialectStrategy] | None = None,
    views: dict[str, View] | None = None,
    viewer: AuthContext | None = None,
    policy: PolicyFn | None = None,
    scope_fns: dict[str, ScopeFn] | None = None,
    mode: FederationMode = "distributive",
    catalog_context: CatalogContext | None = None,
) -> FederatedPlan:
    if q.semi_joins:
        raise FederationError(
            "Query carries semi_joins; a semi-join is staged (run the inner query, "
            "ship its values across the backend boundary, then filter the outer) and "
            "is not a single federated plan. Use compile_semi_join_query.",
            reason="semi_join_needs_staged_compile",
        )
    if q.compare is not None:
        raise FederationError(
            "Federated compare-mode is not supported in v1.",
            reason="compare_in_federated",
        )
    # Keep recognition of discarded foreign qualifiers separate from every
    # authorized catalog used for resolution, routing, and fragment execution.
    discovery_catalog = catalog
    catalog = visible_query_catalog(q, catalog, viewer, policy, views)
    resolved = resolve_query_fields(q, catalog, views or {})
    touched = list(resolved.touched)
    if not touched:
        raise FederationError("Empty query.", reason="empty")
    # Public limits constrain the original request, not the decomposed scans.
    # Only compiler-owned fragments may bypass the row-listing cap.
    _validate_query_invariants(q, allow_unbounded_ungrouped=False)
    backends_seen = {c.dialect for c in touched}
    # Check declaration identity before either regular or symmetric lowering.
    # Staged semi-joins enforce the same premise even after autoplan removes
    # the foreign cube from the outer query.
    bridges = _find_bridges(touched, catalog) if len(backends_seen) > 1 else []
    for bridge in bridges:
        _require_unmasked_key(
            bridge.left_cube, _dim_by_name(bridge.left_cube, bridge.left_dim), viewer
        )
        _require_unmasked_key(
            bridge.right_cube, _dim_by_name(bridge.right_cube, bridge.right_dim), viewer
        )
    if (
        len(backends_seen) > 1
        and mode == "raw_rows"
        and q.time_dimension is not None
        and q.time_dimension.fill_nulls_with is not None
    ):
        raise FederationError(
            "Dense time filling is not supported across raw-row backend fragments. "
            "Use a single backend, a supported distributive query, or omit fill_nulls_with.",
            reason="dense_fill_in_raw_rows_federation",
        )
    if len(backends_seen) > 1 and q.rank is not None:
        raise FederationError(
            "Partitioned ranking is not supported for multi-backend queries.",
            reason="ranking_in_federation",
        )
    if len(backends_seen) > 1 and q.derived_measures:
        raise FederationError(
            "Inline-derived measures are not supported across multiple backends.",
            reason="inline_derived_multibackend",
        )
    if len(backends_seen) > 1 and q.left_joins:
        raise FederationError(
            "Explicit left_joins are not supported across multiple backends.",
            reason="left_joins_in_federation",
        )
    if len(backends_seen) > 1:
        _validate_federated_aliases(q, resolved)

    if len(backends_seen) > 1:
        # Input synonyms are not output aliases. Match native compilation's
        # canonical, collision-aware output names while retaining explicit
        # user aliases and original refs used by predicate routing.
        collisions = output_column_collisions(
            [dimension.name for _, dimension in resolved.dim_fields],
            [measure.name for _, measure in resolved.measure_fields],
        )
        aliases = dict(q.aliases)
        for ref, (cube, field) in chain(
            zip(q.dimensions, resolved.dim_fields, strict=True),
            zip(q.measures, resolved.measure_fields, strict=True),
        ):
            name = next(
                (alias for alias, target in q.aliases.items() if target == ref),
                output_alias(cube.name, field.name, collisions),
            )
            aliases[name] = ref
        q = q.model_copy(update={"aliases": aliases})

    def build_query_analysis(
        fragments: Sequence[CompiledQuery],
        merge_spec: MergeSpec | None = None,
        *,
        symmetric: _CrossBackendSymmetric | None = None,
    ) -> SemanticAnalysis:
        logical = to_logical_plan(q, catalog, views=views, resolved=resolved)
        if symmetric is not None:
            # The federated detector also accepts bridge-declared joins and
            # merge-stage HAVING. Preserve that proven shape, rather than
            # reconstructing it through the narrower native detector.
            logical = dc_replace(
                logical,
                symmetric=SymmetricAgg(
                    facts=tuple(
                        FactAgg(
                            cube=fact.cube,
                            key_sql=resolve_field(f"{fact.cube.name}.{fact.key_dim}", catalog)[
                                1
                            ].sql,
                        )
                        for fact in symmetric.facts
                    ),
                    bridge=symmetric.bridge,
                    bridge_key_sql=resolve_field(
                        f"{symmetric.bridge.name}.{symmetric.bridge_key_dim}", catalog
                    )[1].sql,
                ),
            )
        population_evidence = [
            population for fragment in fragments for population in fragment.analysis.populations
        ]
        policy_refs = tuple(
            dict.fromkeys(
                ref
                for population in population_evidence
                for ref in population.policy_refs
                if not (ref.startswith("catalog:") and ref.endswith(":filter"))
            )
        )
        required_scopes = {
            (cube.name, cube.scope)
            for cube in resolved.touched
            if viewer is not None
            and cube.scope is not None
            and scope_fns is not None
            and cube.scope in scope_fns
        }
        evaluated_scopes = tuple(
            dict.fromkeys(
                scope for population in population_evidence for scope in population.evaluated_scopes
            )
        )
        evidenced_scopes = {
            (source, scope)
            for population in population_evidence
            for source in population.source_refs
            for scope in population.evaluated_scopes
        }
        scope_coverage: Literal["complete", "not_established"] = (
            "complete" if required_scopes.issubset(evidenced_scopes) else "not_established"
        )
        analysis = build_analysis(
            q,
            logical,
            resolved,
            catalog_context,
            viewer_roles=frozenset(viewer.roles) if viewer is not None else frozenset(),
            effective_scope_refs=policy_refs,
            evaluated_scopes=evaluated_scopes,
            scope_coverage=scope_coverage,
            _resolved_output_order=tuple(merge_spec.order_by) if merge_spec is not None else None,
            _resolved_having_outputs=(
                {
                    predicate.dimension: physical.dimension
                    for predicate, physical in zip(q.having, merge_spec.having, strict=True)
                }
                if merge_spec is not None
                else None
            ),
            applied_rollup=fragments[0].applied_rollup
            if len(fragments) == 1 and merge_spec is None
            else None,
            physical_sources_hit=(
                fragments[0].physical_sources_hit
                if len(fragments) == 1 and merge_spec is None
                else ()
            ),
        )
        if merge_spec is not None and symmetric is None:
            fragment_indices = {
                name: index
                for index, fragment in enumerate(fragments)
                for name in fragment.touched_cube_names
            }
            merge_bridges = merge_spec.bridges

            def executed_join(join: SemanticJoin) -> SemanticJoin:
                left_index = fragment_indices.get(join.source_ref)
                right_index = fragment_indices.get(join.target_ref)
                if left_index is None or right_index is None or left_index == right_index:
                    return join
                for bridge in merge_bridges:
                    if {bridge.left.fragment_index, bridge.right.fragment_index} != {
                        left_index,
                        right_index,
                    }:
                        continue
                    # Keep relationship direction tied to source_ref/target_ref.
                    # RIGHT expresses a merge LEFT whose preserved host is the
                    # target in this logical descriptor's fixed orientation.
                    kind: str = bridge.join_kind
                    if bridge.left.fragment_index != left_index:
                        kind = {"left": "right", "right": "left"}.get(kind, kind)
                    return join.model_copy(update={"kind": kind})
                raise FederationError(
                    "Semantic join has no executed merge edge.",
                    reason="missing_merge_join_lineage",
                )

            analysis = analysis.model_copy(
                update={
                    "joins": tuple(executed_join(join) for join in analysis.joins),
                    "populations": tuple(
                        population.model_copy(
                            update={
                                "joins": tuple(executed_join(join) for join in population.joins)
                            }
                        )
                        for population in analysis.populations
                    ),
                }
            )
        output_nodes = {output.sql_alias: output.node_id for output in analysis.outputs}
        derivations: list[SemanticDerivation] = []
        assumptions: list[SemanticAssumption] = []
        if merge_spec is not None:

            def physical_ref(source: FragmentColumn | None) -> str | None:
                if source is None:
                    return None
                return f"fragment:{source.fragment_index}.{source.column_name}"

            for dimension in merge_spec.dimensions:
                node_id = output_nodes.get(dimension.output_name)
                if node_id is None:
                    continue
                sources = tuple(
                    coord
                    for source in dimension.sources
                    if (coord := physical_ref(source)) is not None
                )
                derivations.append(
                    SemanticDerivation(
                        operation="dimension",
                        recipe="federated_projection",
                        logical_node_ids=(node_id,),
                        physical_refs=sources,
                    )
                )
            for bridge in merge_spec.bridges:
                left = physical_ref(bridge.left)
                right = physical_ref(bridge.right)
                if left is None or right is None:
                    continue
                derivations.append(
                    SemanticDerivation(
                        operation="join",
                        recipe=bridge.join_kind,
                        physical_refs=(f"left={left}", f"right={right}"),
                    )
                )
            selected_measures = {_output_name(q, ref): ref for ref in q.measures}
            for output in merge_spec.measures:
                node_id = output_nodes.get(output.output_name)
                ref = selected_measures.get(output.output_name)
                if node_id is None or ref is None:
                    continue
                owner = _resolve_field_to_cube(ref, catalog)
                logical_measure = next(
                    (measure for measure in owner.measures if measure.name == field_of(ref)),
                    None,
                )
                operation = logical_measure.agg if logical_measure is not None else "measure"
                if output.merge_agg == "masked":
                    recipe = "masked_constant"
                    refs: tuple[str, ...] = ()
                elif output.merge_agg == "avg_recomposed":
                    operation = "avg"
                    recipe = _MEAN_STATE_RECIPE
                    refs = tuple(
                        f"{label}={coord}"
                        for label, source in (
                            ("sum", output.sum_source),
                            ("count", output.count_source),
                        )
                        if (coord := physical_ref(source)) is not None
                    )
                elif output.merge_agg == "ratio":
                    operation = "ratio"
                    recipe = "merged_numerator_denominator"
                    refs = tuple(
                        f"{label}={aggregate}:{coord}"
                        for label, aggregate, source in (
                            ("numerator", output.numerator_agg, output.numerator),
                            ("denominator", output.denominator_agg, output.denominator),
                        )
                        if (coord := physical_ref(source)) is not None
                    )
                else:
                    source = physical_ref(output.source)
                    refs = (source,) if source is not None else ()
                    if output.merge_agg == "count_recomposed" or (
                        output.merge_agg == "sum" and operation == "count"
                    ):
                        recipe = "sum_stored_partial_counts"
                    elif output.merge_agg == "sum":
                        recipe = "sum_partial_aggregates"
                    elif merge_spec.mode == "raw_rows":
                        recipe = f"raw_rows_{output.merge_agg}"
                    else:
                        recipe = f"fragment_{output.merge_agg}"
                source_columns = (
                    ()
                    if output.merge_agg == "masked"
                    else (
                        output.source,
                        output.sum_source,
                        output.count_source,
                        output.numerator,
                        output.denominator,
                    )
                )
                source_indices = {
                    source.fragment_index for source in source_columns if source is not None
                }
                source_derivation_refs: list[str] = []
                for index in source_indices:
                    fragment = fragments[index]
                    if fragment.applied_rollup is not None:
                        source_derivation_refs.append(f"rollup:{fragment.applied_rollup}")
                    source_derivation_refs.extend(
                        f"physical_source:{name}" for name in fragment.physical_sources_hit
                    )
                refs += tuple(source_derivation_refs)
                derivations.append(
                    SemanticDerivation(
                        operation=operation,
                        recipe=recipe,
                        logical_node_ids=(node_id,),
                        physical_refs=refs,
                    )
                )
            for requirement in merge_spec.merge_key_requirements:
                assumptions.append(
                    SemanticAssumption(
                        reference=(
                            f"fragment:{requirement.fragment_index}.{','.join(requirement.columns)}"
                        ),
                        kind="unique_merge_key",
                        declared_value="unique",
                        verification="catalog_trust",
                    )
                )
        return analysis.model_copy(
            update={
                "assumptions": (*analysis.assumptions, *assumptions),
                "derivations": (*analysis.derivations, *derivations),
            }
        )

    if len(backends_seen) == 1:
        c = compile_query(
            q,
            catalog,
            context=context,
            group_by_alias=group_by_alias,
            having_alias=having_alias,
            dialects=dialects,
            views=views,
            viewer=viewer,
            policy=policy,
            scope_fns=scope_fns,
            catalog_context=catalog_context,
            _discovery_catalog=discovery_catalog,
        )
        analysis = c.analysis
        return FederatedPlan(
            fragments=[c],
            merge_spec=MergeSpec(
                primary_index=0,
                bridges=[],
                dimensions=[
                    DimensionOutput(
                        output_name=cm.name,
                        sources=[FragmentColumn(0, cm.name)],
                        column_meta=cm,
                    )
                    for cm in c.column_meta
                    if cm.kind in ("dimension", "time")
                ],
                measures=[
                    MeasureOutput(
                        output_name=cm.name,
                        merge_agg="passthrough",
                        source=FragmentColumn(0, cm.name),
                        column_meta=cm,
                    )
                    for cm in c.column_meta
                    if cm.kind in ("measure", "computed")
                ],
                having=[],
                order_by=[],
                limit=None,
                offset=None,
                mode="distributive",
                cross_partition_clauses=(),
                analysis=analysis,
            ),
            columns=c.columns,
            column_meta=c.column_meta,
            analysis=analysis,
        )

    if q.measures:
        primary_partition = _resolve_field_to_cube(q.measures[0], catalog).dialect
        measures_span = any(
            _resolve_field_to_cube(ref, catalog).dialect is not primary_partition
            for ref in q.measures[1:]
        )
        if measures_span:
            # Cross-backend additive measures conforming to one shared bridge
            # are fan-safe — pre-aggregate per fact, then LEFT-join onto the
            # bridge. Anything else still refuses.
            sym = _detect_cross_backend_symmetric(q, catalog, touched)

            if sym is not None:
                plan = _compile_cross_backend_symmetric(
                    q,
                    sym,
                    catalog,
                    context=context,
                    group_by_alias=group_by_alias,
                    having_alias=having_alias,
                    dialects=dialects,
                    views=views,
                    viewer=viewer,
                    policy=policy,
                    scope_fns=scope_fns,
                    catalog_context=catalog_context,
                    discovery_catalog=discovery_catalog,
                )
                analysis = build_query_analysis(plan.fragments, plan.merge_spec, symmetric=sym)
                return dc_replace(
                    plan,
                    analysis=analysis,
                    merge_spec=dc_replace(plan.merge_spec, analysis=analysis),
                )
            raise FederationError("Measures span backends.", reason="measures_span_backends")
    else:
        primary_partition = touched[0].dialect

    if not bridges:
        raise FederationError("No cross-backend join.", reason="no_cross_backend_join")

    grouped: dict[Dialect, list[Cube]] = {}
    for cube in touched:
        grouped.setdefault(cube.dialect, []).append(cube)
    backend_order = [primary_partition] + [b for b in grouped if b is not primary_partition]

    if mode == "raw_rows":
        plan = _compile_raw_rows(
            q,
            catalog,
            grouped,
            backend_order,
            primary_partition,
            bridges,
            context=context,
            group_by_alias=group_by_alias,
            having_alias=having_alias,
            dialects=dialects,
            viewer=viewer,
            policy=policy,
            scope_fns=scope_fns,
            catalog_context=catalog_context,
            discovery_catalog=discovery_catalog,
        )
        analysis = build_query_analysis(plan.fragments, plan.merge_spec)
        return dc_replace(
            plan,
            analysis=analysis,
            merge_spec=dc_replace(plan.merge_spec, analysis=analysis),
        )

    partitions = [
        _build_partition_sub_query(q, catalog, list(grouped[b]), primary_partition, bridges)
        for b in backend_order
    ]
    # Both flat filters and Boolean trees obey the same placement rules.
    # Partition 0 is the preserved primary (backend_order above).
    cross_partition_clauses: _Cnf = []
    predicate = _query_predicate(q)
    if predicate is not None:
        partitions, cross_partition_clauses = _route_predicates(
            predicate, partitions, viewer, q.filters, dialects
        )
    fragments = [
        compile_federated_fragment(
            p.sub_query,
            _scoped_catalog(p.cubes),
            p.predicate_projections,
            context=context,
            group_by_alias=group_by_alias,
            having_alias=having_alias,
            dialects=dialects,
            viewer=viewer,
            policy=policy,
            scope_fns=scope_fns,
            catalog_context=catalog_context,
            source_catalog=catalog,
            source_time_window=q.time_dimension,
            discovery_catalog=discovery_catalog,
            _allow_unbounded_ungrouped=True,
        )
        for p in partitions
    ]
    partitions = _finalize_partition_columns(partitions, fragments)
    cube_to_idx = {c.name: i for i, p in enumerate(partitions) for c in p.cubes}
    time_output: tuple[str, ColumnMeta] | None = None
    if (
        q.time_dimension is not None
        and q.time_dimension.granularity is not None
        and not q.ungrouped
    ):
        ref = q.time_dimension.dimension
        # Distributive already buckets in the fragment, so the merge
        # passes the dimension column through under its bucketed name
        # (e.g. ``created_at_day``). The fragment's column meta is named
        # for the bare dimension, so rename it to the bucketed output
        # column — otherwise the SELECT-list alias and its meta disagree
        # and the assembler can't find the meta (granularity != None).
        td_meta = _merge_meta_for_dim(ref, partitions, fragments, cube_to_idx)
        td_alias = _output_name(q, ref)
        time_output = (
            td_alias,
            dc_replace(td_meta, name=td_alias, kind="time", storage_type="time"),
        )
    output_columns, output_column_meta = _merge_output_columns(
        q, catalog, partitions, fragments, time_output=time_output, viewer=viewer
    )
    merge_spec = _build_distributive_spec(
        q,
        catalog,
        primary_partition,
        partitions,
        bridges,
        output_column_meta,
        cross_partition_clauses=cross_partition_clauses,
    )
    analysis = build_query_analysis(fragments, merge_spec)
    merge_spec = dc_replace(merge_spec, analysis=analysis)
    return FederatedPlan(
        fragments=fragments,
        merge_spec=merge_spec,
        columns=output_columns,
        column_meta=output_column_meta,
        analysis=analysis,
    )


__all__ = [
    "FEDERATED_PLAN_VERSION",
    "FederatedPlan",
    "MergeKeyRequirement",
    "MergeSpec",
    "FederationError",
    "FederationMode",
    "compile_federated_query",
]
