# pyright: reportPrivateImportUsage=false
# sqlglot's AST types (Expression, Placeholder, ...) are imported via
# ``from sqlglot import exp``; they aren't in ``sqlglot.expressions.__all__``
# but are public by convention and by sqlglot's type stubs.
#
# DIALECT CONVENTION: emit one dialect-agnostic sqlglot AST,
# rendered per target via ``Expression.sql(dialect=...)``; every per-backend
# specific lives behind ``DialectStrategy`` in ``backend.py``. See the full
# convention block at the top of ``backend.py``.
"""Pure compiler from `SemanticQuery` to backend SQL.

The compiler has no I/O. It reads the catalog, resolves identifiers,
emits a parameterised SQL string + params dict + output column list,
and raises ``CompileError`` (or a more specific leaf) on unknown
references, unreachable joins, or unsupported shapes.

The body composes a sqlglot ``exp.Select`` AST and renders it via the
target backend's dialect. Per-cube fragments (dim SQL, measure SQL,
``base_predicate``, ``Join.on``) are parsed by sqlglot under the
catalog cube's declared backend; dialect-specific shapes
(``placeholder``, ``trunc``, ``contains``, ``emit_source``) come from
the ``DialectStrategy`` and slot into the AST as nodes.

Scope (Phase 1):
- Single-backend queries (cross-backend rejected).
- ``base_predicate`` lifted to the outer WHERE.
- Parameterised ``Filter.values`` (positional names ``p0``, ``p1``, …).
- Time-window pre-resolved as ISO strings, exclusive end.
- Granularity truncation for time dimensions.
- ``ungrouped=True`` row listings with a hard 1000-row cap.
- ``having`` on measure aliases (bare or qualified).
- ``context`` dict substitutes ``{key}`` placeholders in table/SQL strings.

Out of scope (deferred):
- ``compare`` CTE shell (current/prior FULL OUTER JOIN).
- Cross-backend merge.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from dataclasses import replace as _dc_replace
from datetime import UTC
from decimal import Decimal
from itertools import chain
from typing import Any, Literal, cast

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

# Module handle for tests that monkey-patch
# ``semql.logical.to_logical_plan`` (the local ``to_logical_plan``
# name is bound at import time and wouldn't see the patch — see
# the _CompileEnv.__init__ lowering call site). Using
# ``import semql.logical as _logical_mod`` rather than
# ``from semql.logical import to_logical_plan`` keeps compile.py
# at the same module-level granularity as the rest of the
# import graph (no top-level package import).
import semql.logical as _logical_mod
from semql._resolve import (
    CONTEXT_PLACEHOLDER_RE,
    field_reference_matches,
    find_field,
    resolve_field_declaration,
    resolve_query_fields,
    resolve_sql,
    unknown_field_error,
)
from semql._resolve import (
    resolve_field as _resolve_field_raw,
)
from semql.analysis import CatalogContext, SemanticAnalysis, build_analysis
from semql.backend import (
    ClickHouseDialect,
    DialectStrategy,
    bind_spine_endpoint,
    bind_time_window_endpoint,
    calendar_time_bucket,
    date_window_coordinates,
    dialect_for,
    emit_time_spine,
    grouping_coordinate,
)
from semql.bindings import BindingRequirement, final_binding_requirements
from semql.capabilities import require_query_capabilities

# Importing from semql.dialect also registers the ClickHouse placeholder
# override against the ``clickhouse`` dialect name (side effect on import).
from semql.dialect import dialect_for as sqlglot_dialect_for
from semql.errors import (
    CompileError,
    ContractError,
    CrossDialectError,
    Diagnostic,
    FederationError,
    FilterTypeError,
    JoinPathError,
    PhaseDeferredError,
    PlaceholderError,
    ResolveError,
    UnknownIdentifierError,
)
from semql.instant import InstantPrecisionError, parse_microsecond_instant
from semql.introspect import PolicyFn, ScopeFn, viewer_sees
from semql.logical import (
    FAN_OUT_SENSITIVE_AGGS,
    ColumnRef,
    LogicalPlan,
    apply_rollup_to_plan,
    find_join_path_detailed,
    output_alias,
    output_column_collisions,
)
from semql.model import (
    AggLiteral,
    AuthContext,
    Cube,
    DerivedTable,
    Dialect,
    Dimension,
    FormatLiteral,
    Measure,
    ScopePredicate,
    Segment,
    StorageType,
    TimeDimension,
    TimePartitionedSource,
    View,
)
from semql.partition import emit_physical_sources, select_physical_sources
from semql.rollup import apply_rollup, pick_rollup
from semql.spec import (
    BoolExpr,
    CompareWindow,
    DecimalLiteral,
    Filter,
    InlineDerived,
    SemanticQuery,
    TimeWindow,
)

MAX_UNGROUPED_ROWS = 1000


def _date_window_endpoint(value: str) -> str:
    """Compare DATE midnights and range instants on the same UTC clock."""
    try:
        instant = parse_microsecond_instant(value)
    except InstantPrecisionError:
        raise ContractError(
            "DATE TimeWindow requires exact microsecond endpoints.",
            reason="time_window_unrepresentable",
            stage="compile",
        ) from None
    except ValueError:
        # TimeWindow deliberately leaves malformed endpoints to the backend.
        # Preserve that bound-value contract, never interpolate its contents.
        return value
    try:
        instant = instant.astimezone(UTC)
    except OverflowError as exc:
        raise CompileError(
            "DATE TimeWindow endpoint is outside the supported UTC calendar range."
        ) from exc
    return instant.replace(tzinfo=None).isoformat(sep=" ")


ColumnKind = Literal["measure", "dimension", "time", "computed"]


def infer_measure_storage_type(agg: AggLiteral) -> StorageType:
    """Pick the tightest storage type implied by a measure's aggregate.

    ``count`` / ``count_distinct`` always produce non-negative integers.
    ``avg`` / ``ratio`` / quantiles always produce floats. ``sum`` /
    ``min`` / ``max`` pass the source column's type through — we'd need
    to parse the underlying SQL to tell int vs float, so we fall back
    to the generic ``number`` literal (which still satisfies
    ``Filter.validate_for_type``)."""
    if agg in ("count", "count_distinct"):
        return "integer"
    if agg in ("avg", "ratio", "median", "p75", "p90", "p95"):
        return "float"
    return "number"


@dataclass
class ColumnMeta:
    """Per-output-column type + presentation metadata.

    Sits on :class:`CompiledQuery` in the same order as ``columns`` so a
    consumer (dashboard, MCP server, presenter LLM) can render a result
    row without re-resolving against the catalog. ``kind`` tags the
    column's role; ``storage_type`` carries the tightest type the
    compiler can infer (passed through from ``Dimension.type`` for
    dimensions, derived from ``agg`` for measures, ``"time"`` for time
    columns); ``unit`` / ``display_unit`` / ``format`` mirror the
    fields on ``Measure`` / ``Dimension``; ``display_name`` carries the
    human-friendly label (catalog ``display_name`` or a humanised
    fallback) so visualisers don't need to call ``humanize`` themselves.

    ``computed`` covers compare-mode derivatives (``foo_delta``,
    ``foo_pct_change``) — values the catalog doesn't directly name
    but the compiler emits. Their ``format`` is set inline (e.g.
    ``"percent"`` for pct_change) so renderers don't need to guess.
    """

    name: str
    kind: ColumnKind
    display_name: str = ""
    unit: str | None = None
    display_unit: str | None = None
    format: FormatLiteral | None = None
    storage_type: StorageType | None = None
    # True when the column's SQL was substituted by a mask
    # constant (NULL or ``mask_value``) rather than the real field
    # expression. Downstream renderers (chart, table) use this to
    # suppress cell rendering or show a lock icon.
    masked: bool = False
    # Measures only: ``agg in {"sum", "count"} and not non_additive``.
    # ``None`` for non-measure columns (dimensions, time) — additivity
    # is a measure-only concept. The visualizer's ``_stackable`` check
    # reads this to decide whether several measures can share a stacked
    # area/bar; see ``docs/specs/viz-decision-2026-07.md`` §5.
    additive: bool | None = None
    # Propagated from ``Dimension.ordinal`` (weekday, month-name, rating
    # bucket — categorical but naturally ordered). Drives the
    # visualizer's sort hint: an ordinal axis sorts in its natural
    # order rather than by measure value.
    ordinal: bool = False

    def model_dump(self) -> dict[str, Any]:
        """JSON-safe dict view of this ColumnMeta (round-trip helper)."""
        return {
            "name": self.name,
            "kind": self.kind,
            "display_name": self.display_name,
            "unit": self.unit,
            "display_unit": self.display_unit,
            "format": self.format,
            "storage_type": self.storage_type,
            "masked": self.masked,
            "additive": self.additive,
            "ordinal": self.ordinal,
        }

    @classmethod
    def model_validate(cls, data: dict[str, Any]) -> ColumnMeta:
        """Reconstruct a ColumnMeta from a ``model_dump()`` payload."""
        return cls(
            name=data["name"],
            kind=data["kind"],
            display_name=data.get("display_name", ""),
            unit=data.get("unit"),
            display_unit=data.get("display_unit"),
            format=data.get("format"),
            storage_type=data.get("storage_type"),
            masked=data.get("masked", False),
            additive=data.get("additive"),
            ordinal=data.get("ordinal", False),
        )


# v2 records which parameters were encoded from Decimal. Their dictionary
# representation alone cannot distinguish them from host-owned STRUCT values.
COMPILED_QUERY_VERSION = 2


@dataclass
class CompiledQuery:
    dialect: Dialect
    sql: str
    params: dict[str, Any]
    columns: list[str]
    column_meta: list[ColumnMeta] = dc_field(default_factory=lambda: [])
    # Names of every cube the query touched, in first-mention order.
    # Lets downstream tools (visualiser, MCP envelope) avoid re-running
    # the resolver against the catalog for cube-level facts.
    touched_cube_names: list[str] = dc_field(default_factory=lambda: [])
    # Resolved SQL of every ``DerivedTable`` source the query touched,
    # in first-mention order matching ``touched_cube_names``. Surfaces
    # the *second* place raw SQL legitimately enters the catalog
    # (the first is the outer ``sql``) so callers running
    # :func:`semql.safe.is_read_only_statement` or dialect snapshots see every
    # raw fragment, not just the compiler-generated SELECT. Plain-table
    # cubes contribute nothing here.
    derived_sources: list[str] = dc_field(default_factory=lambda: [])
    # Name of the rollup the compiler routed the query against, when
    # rollup routing fired. ``None`` means the query went to the base
    # tables. See :mod:`semql.rollup` for the matching rules.
    applied_rollup: str | None = None
    # Names of the physical sources a partitioned cube (#48) actually
    # scanned, in declaration order. ``()`` for cubes without
    # ``physical_sources`` or when the query's time range fell outside
    # every source (a zero-row subquery was emitted instead). See
    # :mod:`semql.partition` for the routing rules.
    physical_sources_hit: tuple[str, ...] = ()
    # Soft, non-fatal compile-path advisories (W3/ktx-C4). Errors stay
    # exceptions; this channel carries observations the caller may surface
    # but need not act on — an ambiguous join path the compiler resolved by
    # tie-break, or a fan-out join a future SUM would over-count across.
    # Empty for the overwhelming majority of queries.
    warnings: tuple[str, ...] = ()
    version: int = COMPILED_QUERY_VERSION
    analysis: SemanticAnalysis = dc_field(default_factory=SemanticAnalysis.unavailable)
    binding_requirements: tuple[BindingRequirement, ...] | None = None
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        if self.binding_requirements is None:
            self.binding_requirements = final_binding_requirements(
                self.sql, self.dialect, self.params
            )

    def model_dump(self) -> dict[str, Any]:
        """JSON-safe dict view of this CompiledQuery (round-trip helper).

        Versioned alongside executable bindings. The shape matches
        Pydantic's ``BaseModel.model_dump`` so callers writing
        tool-call payloads / eval-loop fixtures can swap to a plain dict
        without changing the call site.
        """
        assert self.binding_requirements is not None
        params = dict(self.params)
        decimal_params: list[str] = []
        for name, value in self.params.items():
            if isinstance(value, Decimal):
                if self.version != COMPILED_QUERY_VERSION:
                    raise ValueError("Decimal encoding requires compiled query version 2.")
                params[name] = DecimalLiteral(value=str(value)).model_dump(mode="json")
                decimal_params.append(name)
        payload: dict[str, Any] = {
            "dialect": self.dialect.value,
            "sql": self.sql,
            "params": params,
            "columns": list(self.columns),
            "column_meta": [m.model_dump() for m in self.column_meta],
            "touched_cube_names": list(self.touched_cube_names),
            "derived_sources": list(self.derived_sources),
            "applied_rollup": self.applied_rollup,
            "physical_sources_hit": list(self.physical_sources_hit),
            "version": self.version,
            "analysis": self.analysis.model_dump(mode="json"),
            "binding_requirements": [r.model_dump() for r in self.binding_requirements],
            "diagnostics": [item.model_dump(mode="json") for item in self.diagnostics],
            "warnings": list(self.warnings),
        }
        if self.version == COMPILED_QUERY_VERSION:
            payload["decimal_params"] = decimal_params
        return payload

    @classmethod
    def model_validate(cls, data: dict[str, Any]) -> CompiledQuery:
        """Reconstruct a CompiledQuery from a ``model_dump()`` payload.

        Pairs with :meth:`model_dump` — the round-trip is
        byte-stable: ``CompiledQuery.model_validate(cq.model_dump())``
        equals ``cq`` field-for-field.
        """
        dialect = data["dialect"]
        version = data.get("version", 0)
        if not isinstance(version, int) or isinstance(version, bool):
            raise ValueError("CompiledQuery.version must be an integer.")
        if version not in (0, 1, COMPILED_QUERY_VERSION):
            raise ValueError(f"Unsupported compiled query version {version}.")
        if version == COMPILED_QUERY_VERSION:
            params = _bound_params_validate(data.get("params", {}), data.get("decimal_params"))
        else:
            if "decimal_params" in data:
                raise ValueError("Decimal parameter metadata requires compiled query version 2.")
            # Legacy parameters had no SemQL-owned value codec. In particular,
            # a host dictionary with kind='decimal' must remain a dictionary.
            params = dict(data.get("params", {}))
        if isinstance(dialect, str):
            dialect = Dialect(dialect)
        column_meta = [ColumnMeta.model_validate(m) for m in data.get("column_meta", [])]
        analysis_data = data.get("analysis")
        analysis = (
            SemanticAnalysis.model_validate(analysis_data)
            if isinstance(analysis_data, dict)
            else SemanticAnalysis.unavailable()
        )
        requirements = (
            tuple(BindingRequirement.model_validate(item) for item in data["binding_requirements"])
            if "binding_requirements" in data
            else None
        )
        return cls(
            dialect=dialect,
            sql=data["sql"],
            params=params,
            columns=list(data.get("columns", [])),
            column_meta=column_meta,
            touched_cube_names=list(data.get("touched_cube_names", [])),
            derived_sources=list(data.get("derived_sources", [])),
            applied_rollup=data.get("applied_rollup"),
            physical_sources_hit=tuple(data.get("physical_sources_hit", ())),
            warnings=tuple(data.get("warnings", ())),
            version=version,
            analysis=analysis,
            binding_requirements=requirements,
            diagnostics=tuple(
                Diagnostic.model_validate(item) for item in data.get("diagnostics", ())
            ),
        )


def _bound_params_validate(raw_params: object, raw_decimal_params: object) -> dict[str, Any]:
    if not isinstance(raw_params, dict) or not isinstance(raw_decimal_params, list):
        raise ValueError("Compiled query requires parameter objects and decimal parameter names.")
    params = dict(cast(dict[str, Any], raw_params))
    names: set[str] = set()
    for name in cast(list[object], raw_decimal_params):
        if not isinstance(name, str) or name in names or name not in params:
            raise ValueError("Invalid compiled query decimal parameter names.")
        names.add(name)
        # Decode only the parameters named by producer-owned metadata. Every
        # other value belongs to the host, regardless of dictionary shape.
        value: object = params[name]
        if not isinstance(value, dict):
            raise ValueError("Invalid bound decimal literal.")
        payload = cast(dict[str, object], value)
        if payload.get("kind") != "decimal":
            raise ValueError("Invalid bound decimal literal.")
        try:
            params[name] = Decimal(DecimalLiteral.model_validate(payload).value)
        except ValueError:
            raise ValueError("Invalid bound decimal literal.") from None
    return params


def _collect_derived_sources(
    touched: list[Cube],
    resolve_sql: Callable[[str], str],
) -> list[str]:
    """Materialize the resolved SQL of every ``DerivedTable`` source the
    query touched. Plain-table cubes contribute nothing.

    Order matches ``touched`` (first-mention). For each derived cube,
    any ``with_ctes`` are emitted first (declaration order) followed by
    the main ``sql`` — so a static checker like ``is_read_only_statement``
    walking ``derived_sources`` sees the same fragments that actually
    enter the compiled query."""
    out: list[str] = []
    for cube in touched:
        if cube.physical_sources:
            # Time-partitioned cubes (#48) have no single
            # ``DerivedTable`` to materialise — each physical
            # source is a plain table reference. The matched
            # sources' SQL is captured by the dialect's emit
            # path and is also surfaced via
            # ``physical_sources_hit``; nothing to add here.
            continue
        src = cube.resolved_source
        if isinstance(src, DerivedTable):
            for cte in src.with_ctes:
                out.append(resolve_sql(cte.sql))
            out.append(resolve_sql(src.sql))
    return out


def _empty_source_for(
    cube: Cube,
    resolve_sql: Callable[[str], str],
    *,
    resolve_dependency_sql: Callable[[str], str] | None = None,
) -> exp.Subquery:
    """Preserve the mapped source schema while selecting no rows.

    A columnless ``SELECT 1 WHERE FALSE`` cannot satisfy outer projections,
    joins or authorization predicates. Retain one declared source's typed
    projection below a constant-false filter, without selecting its data.
    """
    inner = (
        exp.Select()
        .select(exp.Star(), copy=False)
        .from_(
            emit_physical_sources(
                cube,
                [cube.physical_sources[0]],
                resolve_sql,
                resolve_dependency_sql=resolve_dependency_sql,
            ),
            copy=False,
        )
        .where(exp.Boolean(this=False), copy=False)
    )
    return exp.Subquery(
        this=inner,
        alias=exp.TableAlias(this=exp.to_identifier(cube.alias)),
    )


def _collect_hoisted_ctes(
    touched: list[Cube],
    resolve_sql: Callable[[str], str],
) -> list[tuple[str, str]]:
    """Collect every CTE every touched cube declares, deduped by name.

    Returns ``[(name, resolved_sql), ...]`` in first-mention order. The
    catalog already enforces cube-cross uniqueness at construction
    time, so the dedup here only matters when the same cube is touched
    twice (e.g. self-join) — its CTEs collapse to one ``WITH`` entry."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for cube in touched:
        if cube.physical_sources:
            # Time-partitioned cubes (#48) have no single
            # ``CubeSource`` to resolve — the source set is a
            # list of physical tables, each without CTEs.
            continue
        src = cube.resolved_source
        if not isinstance(src, DerivedTable):
            continue
        for cte in src.with_ctes:
            if cte.name in seen:
                continue
            seen.add(cte.name)
            out.append((cte.name, resolve_sql(cte.sql)))
    return out


def _apply_with_clause(
    select_node: exp.Select,
    ctes: list[tuple[str, str]],
    dialect: Dialect,
) -> exp.Select:
    """Attach a ``WITH`` clause hoisting every ``ctes`` entry to the front
    of ``select_node``.

    Uses sqlglot's ``Select.with_`` helper which returns a new node
    carrying the CTE. ``as_`` strings get re-parsed in the cube's
    dialect so backend-specific shapes (ClickHouse ARRAY JOIN, BigQuery
    UNNEST) survive the round-trip. No-op when ``ctes`` is empty."""
    if not ctes:
        return select_node
    sqlglot_dialect = sqlglot_dialect_for(dialect)
    out: exp.Select = select_node
    for name, body_sql in ctes:
        out = out.with_(name, as_=body_sql, dialect=sqlglot_dialect, copy=False)
    return out


def _resolve_field(
    qualified: str,
    catalog: dict[str, Cube],
) -> tuple[Cube, Measure | Dimension | TimeDimension | Segment]:
    try:
        return _resolve_field_raw(qualified, catalog)
    except CompileError:
        raise
    except ResolveError as exc:
        raise CompileError(str(exc)) from exc


def _humanize(name: str) -> str:
    return name.replace("_", " ").title()


def field_is_masked(field: Measure | Dimension | TimeDimension, viewer: AuthContext | None) -> bool:
    return (
        viewer is not None
        and isinstance(field, (Measure, Dimension))
        and any(role in viewer.roles for role in field.mask_roles)
    )


def _projection_identity(column: ColumnRef) -> tuple[str, str, str]:
    """Catalog declaration and role, independent of exposed labels or SQL."""
    role = column.field.kind if column.field is not None else column.kind
    return column.cube.name, column.field_name, role


def _apply_mask_metadata(
    column_meta: list[ColumnMeta],
    env: _CompileEnv,
) -> list[ColumnMeta]:
    """Flip ``ColumnMeta.masked`` for every field the viewer has
    a mask role on. Returns a new list; ``ColumnMeta`` is frozen, so
    we rebuild each masked entry.
    """
    if env.viewer is None:
        return column_meta
    masked_pairs: set[tuple[str, str]] = set()  # (col_name, kind)
    for (_cube, dim), col_name in zip(env.dim_fields, env.dim_col_names, strict=True):
        if env.field_is_masked(dim):
            masked_pairs.add((col_name, "dimension"))
    for (_cube, m), col_name in zip(env.measure_fields, env.measure_col_names, strict=True):
        if env.field_is_masked(m):
            masked_pairs.add((col_name, "measure"))
    if not masked_pairs:
        return column_meta
    out: list[ColumnMeta] = []
    for cm in column_meta:
        if (cm.name, cm.kind) in masked_pairs:
            out.append(_dc_replace(cm, masked=True))
        else:
            out.append(cm)
    return out


def _build_column_meta(
    columns: list[str],
    dim_fields: list[tuple[Cube, Dimension]],
    dim_col_names: list[str],
    measure_fields: list[tuple[Cube, Measure]],
    measure_col_names: list[str],
    time_dim: TimeDimension | None,
    time_col_name: str | None,
    is_compare: bool,
) -> list[ColumnMeta]:
    """Assemble :class:`ColumnMeta` for every entry in ``columns``.

    Lookup table keyed by column name (the alias the compiler emits) →
    ColumnMeta. Compare-mode columns (``foo_current``, ``foo_prior``,
    ``foo_delta``, ``foo_pct_change``) carry the underlying measure's
    unit/display_unit/format; ``pct_change`` overrides format to
    ``"percent"`` regardless of the measure's declared format. The
    computed derivatives' ``display_name`` is the parent measure's
    label suffixed with the derivative role (e.g. ``"Revenue (% change)"``).
    """
    by_name: dict[str, ColumnMeta] = {}

    for (_cube, dim), col_name in zip(dim_fields, dim_col_names, strict=True):
        by_name[col_name] = ColumnMeta(
            name=col_name,
            kind="dimension",
            display_name=dim.display_name or _humanize(col_name),
            unit=dim.unit,
            display_unit=dim.display_unit,
            format=dim.format,
            storage_type=dim.type,
            ordinal=dim.ordinal,
        )

    if time_dim is not None and time_col_name is not None:
        # Drop the granularity suffix (``_day`` / ``_week`` / ...) from
        # the display label — readers don't need "Created At Day", they
        # need "Created At" plotted on a time axis.
        by_name[time_col_name] = ColumnMeta(
            name=time_col_name,
            kind="time",
            display_name=time_dim.display_name or _humanize(time_dim.name),
            storage_type="time",
        )

    for (_cube, m), col_name in zip(measure_fields, measure_col_names, strict=True):
        m_label = m.display_name or _humanize(col_name)
        m_storage = infer_measure_storage_type(m.agg)
        m_additive = m.agg in ("sum", "count") and not m.non_additive
        by_name[col_name] = ColumnMeta(
            name=col_name,
            kind="measure",
            display_name=m_label,
            unit=m.unit,
            display_unit=m.display_unit,
            format=m.format,
            storage_type=m_storage,
            additive=m_additive,
        )
        if is_compare:
            # Compare mode emits four derivatives per measure. The first
            # three keep the measure's units; pct_change is dimensionless
            # so its format is always "percent".
            suffix_label = {
                "_current": " (current)",
                "_prior": " (prior)",
                "_delta": " (delta)",
            }
            for suffix, label_tail in suffix_label.items():
                derived_name = col_name + suffix
                by_name[derived_name] = ColumnMeta(
                    name=derived_name,
                    kind="computed",
                    display_name=m_label + label_tail,
                    unit=m.unit,
                    display_unit=m.display_unit,
                    format=m.format,
                    storage_type=m_storage,
                )
            pct_name = col_name + "_pct_change"
            by_name[pct_name] = ColumnMeta(
                name=pct_name,
                kind="computed",
                display_name=m_label + " (% change)",
                format="percent",
                storage_type="float",
            )

    out: list[ColumnMeta] = []
    for c in columns:
        out.append(by_name.get(c) or ColumnMeta(name=c, kind="computed", display_name=_humanize(c)))
    return out


# ---------------------------------------------------------------------------
# Aggregation — measure agg → sqlglot node
# ---------------------------------------------------------------------------


# Percentile aggregation literals → continuous quantile values for the
# dialect's ``emit_percentile`` hook. ``median`` is the q=0.5 case;
# the p75 / p90 / p95 covers the long-tail diagnostic shape.
_PERCENTILE_AGGS: dict[str, float] = {
    "median": 0.5,
    "p75": 0.75,
    "p90": 0.90,
    "p95": 0.95,
}


def _check_cross_cube_operand_reachable(
    ir: InlineDerived,
    anchor_cube: Cube,
    operand_cube: Cube,
    operand_ref: str,
    env: _CompileEnv,
) -> None:
    """Refuse a cross-cube operand reached over an ambiguous join path.

    The join graph is already built by the time this runs, so an
    *unreachable* operand cube has raised ``JoinPathError`` upstream
    (the cube couldn't be pulled into the FROM clause). What survives
    to here is reachable — but if it is reachable two equal-cost ways
    the planner silently tie-breaks, and the derivation's value would
    depend on that arbitrary choice. Refuse rather than resolve it
    quietly. Re-walk from the anchor with the same left-join transit
    prohibition the graph builder used."""
    try:
        jp = find_join_path_detailed(
            anchor_cube.name,
            operand_cube.name,
            env.catalog,
            forbid_transit=frozenset(env.left_join_cubes),
        )
    except JoinPathError as exc:  # pragma: no cover — build_join_graph raises first
        raise CompileError(
            f"InlineDerived({ir.name!r}): operand {operand_ref!r} is on "
            f"cube {operand_cube.name!r}, unreachable from {anchor_cube.name!r}. "
            f"Declare a join between them, or add a bridge cube via "
            f"``dependencies``."
        ) from exc
    if jp.is_ambiguous:
        raise CompileError(
            f"InlineDerived({ir.name!r}): operand {operand_ref!r} on cube "
            f"{operand_cube.name!r} has an ambiguous join path from "
            f"{anchor_cube.name!r} — it is reachable two or more equal-cost "
            f"ways, so the derivation's value would depend on which route is "
            f"chosen. The catalog is under-specified: make one path cheaper "
            f"(a direct join) or pre-declare the derivation in the catalog."
        )


def _build_inline_derived_expr(
    ir: InlineDerived,
    env: _CompileEnv,
    already_declared: list[str],
) -> exp.Expression:
    """Compose the SELECT expression for one :class:`InlineDerived`.

    Resolves each operand to its catalog measure, runs the measure
    through ``env.build_measure_expr`` so the measure's own
    aggregation (``SUM`` / ``COUNT`` / ``AVG`` / ``COUNT(DISTINCT)`` /
    etc.) wraps it, then combines the aggregates by ``op``:

    - ``ratio``: ``num_agg / NULLIF(den_agg, 0)``.
    - ``sum``: ``a_agg + b_agg + ...``.
    - ``diff``: ``a_agg - b_agg``.

    Operands may span cubes (C17). The first operand's cube is the
    anchor; every other operand cube must reach the anchor over an
    *unambiguous* join path (a route reachable two equal-cost ways is
    refused — the value would depend on which the planner picked).
    Reachability itself is enforced upstream when the join graph is
    built; fan-out safety by :func:`_check_fan_out`, which sees the
    operand measures. This function guards only the ambiguity a silent
    tie-break would otherwise hide.
    """
    if ir.name in already_declared:
        raise CompileError(
            f"InlineDerived name {ir.name!r} collides with an output "
            f"column already in the query. Pick a unique name."
        )

    resolved_operands: list[tuple[Cube, Measure]] = []
    anchor_cube: Cube | None = None
    for operand_ref in ir.operands:
        cube, fld = _resolve_field(operand_ref, env.catalog)
        if not isinstance(fld, Measure):
            raise CompileError(
                f"InlineDerived({ir.name!r}): operand {operand_ref!r} is "
                f"not a measure on cube {cube.name!r}."
            )
        if fld.agg == "ratio":
            raise CompileError(
                f"InlineDerived({ir.name!r}): operand {operand_ref!r} is "
                "itself a ratio measure. Use leaf (sum / count / avg / "
                "min / max / ...) measures as operands; nested-ratio "
                "composition is not supported."
            )
        if anchor_cube is None:
            anchor_cube = cube
        elif cube is not anchor_cube:
            _check_cross_cube_operand_reachable(ir, anchor_cube, cube, operand_ref, env)
        resolved_operands.append((cube, fld))

    nodes = [env.build_measure_expr(cube, m) for cube, m in resolved_operands]

    if ir.op == "ratio":
        num, den = nodes
        return exp.Div(
            this=num,
            expression=exp.Anonymous(
                this="NULLIF",
                expressions=[den, exp.Literal.number(0)],
            ),
        )
    if ir.op == "sum":
        acc = nodes[0]
        for n in nodes[1:]:
            acc = exp.Add(this=acc, expression=n)
        return acc
    if ir.op == "diff":
        left, right = nodes
        return exp.Sub(this=left, expression=right)
    raise CompileError(  # pragma: no cover — InlineDerivedOp is closed
        f"InlineDerived({ir.name!r}): unknown op {ir.op!r}."
    )


def _agg_node(m: Measure, expr_node: exp.Expression) -> exp.Expression:
    """Wrap an inner expression in the measure's aggregate function."""
    agg = m.agg
    if agg == "sum":
        return exp.Sum(this=expr_node)
    if agg == "count":
        return exp.Count(this=expr_node)
    if agg == "count_distinct":
        # sqlglot's exp.Count(..., distinct=True) is ignored on emit;
        # COUNT(DISTINCT x) requires wrapping the arg in exp.Distinct.
        return exp.Count(this=exp.Distinct(expressions=[expr_node]))
    if agg == "avg":
        return exp.Avg(this=expr_node)
    if agg == "min":
        return exp.Min(this=expr_node)
    if agg == "max":
        return exp.Max(this=expr_node)
    if agg == "ratio":
        # Ratio measures are composed in build_inner — _agg_node isn't
        # the right seam (it sees one expression, ratios need two).
        raise CompileError(  # pragma: no cover — caller routes around this.
            f"Measure {m.name!r}: ratio aggregation is computed in build_inner, not _agg_node."
        )
    raise CompileError(f"Unsupported aggregate: {agg!r}")  # pragma: no cover


def uses_builtin_clickhouse_placeholder(strategy: DialectStrategy) -> bool:
    """Do not rewrite a host strategy's parameter codec or driver kinds."""
    return getattr(strategy.placeholder, "__func__", None) is ClickHouseDialect.placeholder


_FILTER_BINOPS: dict[str, type[exp.Expression]] = {
    "eq": exp.EQ,
    "neq": exp.NEQ,
    "gt": exp.GT,
    "lt": exp.LT,
    "gte": exp.GTE,
    "lte": exp.LTE,
}


def _filter_node(
    f: Filter,
    field: exp.Expression,
    field_type: str,
    strategy: DialectStrategy,
    bind: Callable[[Any, str], exp.Placeholder],
) -> exp.Expression:
    """Build a predicate node for a Filter.

    Dialect-specific shapes (``contains``) go through the dialect. Type
    checks raise ``FilterTypeError`` with structured attrs."""
    # A catalog field may itself be a Boolean expression. SQLGlot's binary
    # constructors do not protect that operand's precedence: a AND b = false
    # is not (a AND b) = false. Protect it for every filter operator/caller.
    if isinstance(field, (exp.Connector, exp.Predicate, exp.Not)):
        field = exp.Paren(this=field)
    op = f.op
    if op == "is_null":
        return exp.Is(this=field, expression=exp.Null())
    if op == "not_null":
        return exp.not_(exp.Is(this=field, expression=exp.Null()), copy=False)

    try:
        f.validate_for_type(field_type)
    except ValueError as exc:
        raise FilterTypeError(
            str(exc),
            dimension=f.dimension,
            op=f.op,
            value=f.values[0] if f.values else None,
        ) from exc

    if op == "contains":
        return strategy.emit_contains(field, str(f.values[0]), bind)

    placeholders: list[exp.Placeholder] = [
        bind(Decimal(value.value) if isinstance(value, DecimalLiteral) else value, field_type)
        for value in f.values
    ]

    if op in _FILTER_BINOPS:
        return _FILTER_BINOPS[op](this=field, expression=placeholders[0])

    in_args: list[exp.Expression] = list(placeholders)
    if op == "in":
        return exp.In(this=field, expressions=in_args)
    if op == "not_in":
        return exp.not_(exp.In(this=field, expressions=in_args), copy=False)

    raise CompileError(f"Unsupported filter op: {op!r}")  # pragma: no cover


def _compile_where_tree(
    expr: BoolExpr | Filter,
    leaf_to_node: Callable[[Filter], exp.Expression],
) -> exp.Expression:
    """Build a sqlglot predicate node from a where tree.

    ``leaf_to_node`` resolves each Filter leaf to its compiled AST
    fragment (the caller owns the bind closure + type resolution)."""
    if isinstance(expr, Filter):
        return leaf_to_node(expr)
    children_nodes = [_compile_where_tree(c, leaf_to_node) for c in expr.children]
    if expr.op == "not":
        return exp.not_(children_nodes[0], copy=False)
    combiner = exp.and_ if expr.op == "and" else exp.or_
    # SQLGlot's Condition stub omits its runtime Expression inheritance.
    return cast(exp.Expression, combiner(*children_nodes, copy=False))


# SQL reserved words that must be quoted when used as bare identifiers.
# sqlglot's own per-dialect ``RESERVED_KEYWORDS`` are inconsistent — empty
# for Postgres/ClickHouse, only partial for DuckDB — so a fragment like
# ``{t}.order`` emits unquoted, invalid SQL under Postgres. We quote against
# this curated set ourselves. Source: ANSI SQL:2016
# reserved words plus the common dialect keywords that collide with real
# column names. Quoting a reserved word is safe in every supported dialect;
# ordinary identifiers (``region``, ``amount``) are left untouched.
_RESERVED_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "all",
        "and",
        "any",
        "are",
        "array",
        "as",
        "asc",
        "asensitive",
        "asymmetric",
        "at",
        "authorization",
        "begin",
        "between",
        "both",
        "by",
        "case",
        "cast",
        "check",
        "collate",
        "column",
        "commit",
        "condition",
        "connect",
        "constraint",
        "create",
        "cross",
        "cube",
        "current",
        "current_date",
        "current_time",
        "current_timestamp",
        "current_user",
        "cursor",
        "date",
        "day",
        "dec",
        "decimal",
        "declare",
        "default",
        "delete",
        "desc",
        "describe",
        "deterministic",
        "distinct",
        "do",
        "drop",
        "each",
        "element",
        "else",
        "elseif",
        "end",
        "escape",
        "except",
        "exec",
        "execute",
        "exists",
        "exit",
        "external",
        "false",
        "fetch",
        "filter",
        "for",
        "foreign",
        "from",
        "full",
        "function",
        "grant",
        "group",
        "grouping",
        "having",
        "hour",
        "if",
        "in",
        "index",
        "inner",
        "inout",
        "insensitive",
        "insert",
        "intersect",
        "interval",
        "into",
        "is",
        "join",
        "key",
        "language",
        "leading",
        "leave",
        "left",
        "level",
        "like",
        "limit",
        "loop",
        "match",
        "merge",
        "minute",
        "month",
        "natural",
        "not",
        "null",
        "of",
        "offset",
        "on",
        "only",
        "open",
        "or",
        "order",
        "outer",
        "over",
        "partition",
        "position",
        "primary",
        "procedure",
        "range",
        "rank",
        "references",
        "rename",
        "repeat",
        "replace",
        "reset",
        "return",
        "returns",
        "revoke",
        "right",
        "rollback",
        "rollup",
        "row",
        "rows",
        "schema",
        "scroll",
        "second",
        "select",
        "sensitive",
        "session_user",
        "set",
        "similar",
        "some",
        "specific",
        "sql",
        "start",
        "symmetric",
        "system",
        "system_user",
        "table",
        "then",
        "time",
        "timestamp",
        "to",
        "trailing",
        "trigger",
        "true",
        "union",
        "unique",
        "unnest",
        "until",
        "update",
        "user",
        "using",
        "value",
        "values",
        "when",
        "whenever",
        "where",
        "while",
        "window",
        "with",
        "within",
        "year",
    }
)


def _quote_reserved_identifiers(node: exp.Expression) -> exp.Expression:
    """Force-quote identifiers whose name is a SQL reserved word.

    Walks the parsed fragment and marks any unquoted ``exp.Identifier``
    matching :data:`_RESERVED_IDENTIFIERS` as quoted, so the generator
    emits it as a delimited identifier under any dialect. Identifiers the
    author already quoted, and string literals, are left as-is."""
    for ident in node.find_all(exp.Identifier):
        if not ident.args.get("quoted") and str(ident.this).lower() in _RESERVED_IDENTIFIERS:
            ident.set("quoted", True)
    return node


@functools.lru_cache(maxsize=256)
def _parse_fragment_cached(sql: str, dialect: str) -> exp.Expression:
    """Parse + reserved-word-quote a fragment once per ``(sql, dialect)``.

    The same ``expr`` strings recur many times across a compilation; this
    memoises the parse. ``lru_cache`` does not cache exceptions, so a bad
    fragment still raises ``CompileError`` on every call. Callers must not
    mutate the returned node — use :func:`_parse_fragment`, which copies."""
    try:
        # sqlglot's parse_one is stubbed to return the ``Expr`` TypeVar, not
        # bare ``Expression``; narrow it here (same quirk the prior code
        # suppressed with type: ignore[return-value]).
        parsed: exp.Expression = sqlglot.parse_one(sql, dialect=dialect)  # type: ignore[assignment]
    except ParseError as exc:
        raise CompileError(
            f"Could not parse catalog SQL fragment {sql!r} under dialect {dialect!r}: {exc}"
        ) from exc
    return _quote_reserved_identifiers(parsed)


def _parse_fragment(sql: str, dialect: str) -> exp.Expression:
    """Parse a catalog SQL fragment into a sqlglot AST node.

    Used for dim/measure/time-dimension expressions, ``Join.on``, and
    ``base_predicate``. Reserved-word identifiers are force-quoted so
    a column named after a keyword emits valid SQL.

    Returns an independent ``.copy()`` of the cached parse: callers
    reparent the node into a larger expression and the reserved-word pass
    mutates it, so each caller needs its own tree."""
    return _parse_fragment_cached(sql, dialect).copy()


# ---------------------------------------------------------------------------
# Compile stages — extracted from ``compile_query`` for testability and to
# make the orchestration legible. Each stage is a pure function over its
# inputs; ``compile_query`` glues them together. POSA "Pipes and Filters".
# ---------------------------------------------------------------------------


def _validate_query_invariants(
    q: SemanticQuery,
    *,
    allow_unbounded_ungrouped: bool,
) -> None:
    """Pre-flight checks that don't depend on the catalog.

    Raises ``CompileError`` for compare-mode shape mismatches, lonely
    ``offset`` without ``limit``, ungrouped queries above the row cap
    (unless explicitly allowed), and empty queries."""
    if q.compare is not None:
        if q.time_dimension is None:
            raise CompileError(
                "compare requires a time_dimension on the query — the "
                "current and prior windows are derived from it."
            )
        if not q.measures:
            raise CompileError(
                "compare requires at least one measure — without a "
                "measure there is nothing to delta between current and prior."
            )
        if q.ungrouped:
            raise CompileError(
                "compare is incompatible with ungrouped=True — compare aggregates by definition."
            )
        if q.compare.mode == "explicit" and q.compare.range is None:
            raise CompileError(
                "compare(mode='explicit') requires a range. Pass "
                "CompareWindow(mode='explicit', range=(start, end))."
            )

    if q.offset is not None and q.offset > 0 and q.limit is None:
        raise CompileError(
            "SemanticQuery has offset set without limit. "
            "OFFSET is only meaningful in combination with LIMIT."
        )

    if (
        q.ungrouped
        and not allow_unbounded_ungrouped
        and (q.limit is None or q.limit > MAX_UNGROUPED_ROWS)
    ):
        raise CompileError(
            f"Ungrouped query requires limit <= {MAX_UNGROUPED_ROWS}. Got limit={q.limit}."
        )

    if not q.measures and not q.dimensions and q.time_dimension is None:
        raise CompileError(
            "SemanticQuery is empty — at least one measure, dimension, "
            "or time_dimension is required."
        )


def _check_viewer_authorization(
    touched: list[Cube],
    viewer: AuthContext | None,
    policy: PolicyFn | None,
) -> None:
    """Refuse queries that touch a cube the viewer can't see."""
    if viewer is None:
        return
    forbidden = [c.name for c in touched if not viewer_sees(c, viewer, policy)]
    if forbidden:
        raise CompileError(
            f"Query touches cubes the viewer is not authorised to see: "
            f"{sorted(forbidden)}. Check Cube.required_roles or the "
            "Catalog's policy override."
        )


def _check_field_visibility(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    viewer: AuthContext | None,
    views_map: dict[str, View] | None = None,
) -> None:
    """Field hide gate. Refuse queries that touch a field the
    viewer's roles don't intersect with ``field.required_roles``.

    The error message is indistinguishable from "field doesn't exist"
    so callers can't infer the field exists from the error shape.
    Empty ``required_roles`` is open to all viewers who can see the
    cube; ``viewer=None`` (unauthed path) bypasses the gate so
    catalog-level tooling keeps working.

    ``views_map`` must be supplied when views are in use so that
    view-aliased refs resolve to their underlying field before the
    role check — without it a ``view.local_name`` ref would silently
    pass because the view name isn't a cube entry.
    """
    if viewer is None:
        return

    def _sees(field_required: Sequence[str]) -> bool:
        if not field_required:
            return True
        return any(r in viewer.roles for r in field_required)

    # Walk every ref, including unused alias targets: resolution validates
    # those declarations even when no output clause uses the alias.
    refs: list[str] = []
    refs.extend(q.measures)
    refs.extend(q.dimensions)
    refs.extend(q.aliases.values())
    if q.time_dimension is not None:
        refs.append(q.time_dimension.dimension)
    for f in q.filters:
        refs.append(f.dimension)
    if q.where is not None:
        refs.extend(_walk_where_dims(q.where))
    # Comparison clauses bind only completed Project outputs and their facets
    # through _resolve_compare_outer_ref. Their selected declarations and every
    # alias target are gated above; a qualified emitted coordinate is not a
    # catalog/View field. Ordinary clauses can also name unselected fields.
    if q.compare is None:
        for hf in q.having:
            refs.append(q.aliases.get(hf.dimension, hf.dimension))
        for ref, _direction in q.order:
            refs.append(q.aliases.get(ref, ref))
    if q.rank is not None:
        refs.extend(q.aliases.get(ref, ref) for ref in q.rank.partition_by)
        refs.extend(q.aliases.get(order.field, order.field) for order in q.rank.order_by)
    for ir in q.derived_measures:
        # InlineDerived operands are qualified ``cube.measure`` refs
        # (or unqualified names that resolve to the touched cubes).
        # Push them through the same field-visibility gate so a
        # viewer without the operand's required role can't probe
        # through a derived measure.
        for op in ir.operands:
            if "." in op:
                refs.append(op)

    for ref, is_segment in chain(
        ((ref, False) for ref in refs), ((ref, True) for ref in q.segments)
    ):
        cube_name, _, field_name = ref.partition(".")
        if not cube_name or not field_name:
            continue
        # Resolve authorization against declarations, but keep the submitted
        # view coordinates in diagnostics: canonical targets are not public.
        view = views_map.get(cube_name) if views_map else None
        owner_name, declaration_name = cube_name, field_name
        if view is not None:
            owner_name, _, declaration_name = view.fields.get(field_name, "").partition(".")
        cube = catalog.get(owner_name)
        if cube is None and view is None:
            continue  # ordinary resolver reports unknown cubes
        field = None
        if cube is not None:
            field = (
                next(
                    (segment for segment in cube.segments if segment.name == declaration_name),
                    None,
                )
                if is_segment
                else find_field(cube, declaration_name)
            )
        if field is not None and _sees(field.required_roles):
            continue

        # A diagnostic needs only names, not a replacement catalog declaration.
        # Removing fields from a Cube would invalidate dependent rollups,
        # required filters, drill paths, and physical-source mappings.
        visible_names: set[str] = set()
        if view is not None:
            for local_name, target in view.fields.items():
                target_cube, _, target_name = target.partition(".")
                owner = catalog.get(target_cube)
                target_field = find_field(owner, target_name) if owner is not None else None
                if target_field is not None and _sees(target_field.required_roles):
                    visible_names.add(local_name)
        elif cube is not None:
            visible_names.update(
                declaration.name
                for declaration in chain(cube.measures, cube.dimensions, cube.time_dimensions)
                if _sees(declaration.required_roles)
            )
        raise unknown_field_error(cube_name, field_name, visible_names)


def visible_query_catalog(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    viewer: AuthContext | None,
    policy: PolicyFn | None,
    views: dict[str, View] | None,
) -> dict[str, Cube]:
    """Gate visibility before a resolver can disclose field/value diagnostics."""
    visible = (
        {name: cube for name, cube in catalog.items() if viewer_sees(cube, viewer, policy)}
        if viewer is not None
        else catalog
    )
    _check_field_visibility(q, visible, viewer, views)
    return visible


def _walk_where_dims(node: BoolExpr | Filter) -> list[str]:
    """Walk a BoolExpr / Filter tree and collect every ``Filter.dimension`` ref."""
    out: list[str] = []
    if isinstance(node, Filter):
        out.append(node.dimension)
    elif isinstance(node, BoolExpr):  # pyright: ignore[reportUnnecessaryIsInstance] — defensive
        for c in node.children:
            out.extend(_walk_where_dims(c))
    return out


def _check_lifecycle(touched: list[Cube]) -> None:
    """Refuse queries that touch a ``deprecated`` cube. ``beta`` flows
    through unchanged — the planner sees a "beta" annotation in the
    prompt fragment (slice 3) and chooses whether to use it.

    The error names every deprecated cube touched in one shot (instead
    of stopping at the first), so a query against two deprecated cubes
    gets one error listing both. The replacement pointer is surfaced
    per cube — clients can route users to the successor."""
    offenders = [c for c in touched if c.stability == "deprecated"]
    if not offenders:
        return
    parts: list[str] = []
    for c in offenders:
        if c.replacement is not None:
            parts.append(f"{c.name!r} (use {c.replacement!r} instead)")
        else:
            parts.append(f"{c.name!r} (no replacement; remove the reference)")
    raise CompileError("Query touches deprecated cube(s): " + ", ".join(parts) + ".")


def _check_required_filters(touched: list[Cube], q: SemanticQuery) -> None:
    """Require flat filters enforced by this query's owning backend.

    A merge residual or a WHERE-tree reference is not a substitute for the
    cube author's flat-filter scope contract.
    """
    filter_dims = {f.dimension for f in q.filters}
    for cube in touched:
        for req in cube.required_filters:
            if f"{cube.name}.{req}" not in filter_dims:
                raise CompileError(
                    f"Cube {cube.name!r} requires a filter on {req!r}. "
                    f"Add Filter(dimension='{cube.name}.{req}', op=..., values=[...])."
                )


def _check_alias_uniqueness(touched: list[Cube]) -> None:
    """Refuse a query whose participating cubes share a SQL alias.

    The compiler emits ``FROM a AS <alias> JOIN b AS <alias> ON ...``
    verbatim; if two distinct cubes joined in one query carry the same
    ``alias``, every ``{alias}.col`` reference is ambiguous — silently
    wrong SQL. This fires per query rather than catalog-wide, so variant
    cubes that share an alias but are never co-queried stay legal."""
    owner: dict[str, str] = {}
    for c in touched:
        prior = owner.get(c.alias)
        if prior is not None and prior != c.name:
            raise CompileError(
                f"Query joins cubes {prior!r} and {c.name!r}, which share "
                f"SQL alias {c.alias!r} — every {{{c.alias}}} reference would "
                f"be ambiguous. Give one cube a distinct alias."
            )
        owner[c.alias] = c.name


def _check_fan_out(
    measure_fields: list[tuple[Cube, Measure]],
    join_edges: list[tuple[Cube, Cube, Any]],
    *,
    symmetric_handled: bool = False,
) -> tuple[Diagnostic, ...]:
    """Reject unsafe additive fanout and report safe distinct fanout."""
    duplicated: dict[str, tuple[str, str]] = {}
    parents: dict[str, set[str]] = {}
    references: dict[str, str] = {}
    for left, right, join in join_edges:
        target = getattr(join, "to", None)
        relationship = getattr(join, "relationship", None)
        names = {left.name, right.name}
        if target not in names or len(names) != 2:
            continue
        declarer = (names - {target}).pop()
        edge_ref = f"join:{left.name}->{right.name}"
        references[left.name] = edge_ref
        references[right.name] = edge_ref
        if relationship == "many_to_one":
            duplicated.setdefault(target, (declarer, relationship))
            parents.setdefault(declarer, set()).add(target)
        elif relationship == "one_to_many":
            duplicated.setdefault(declarer, (target, relationship))
            parents.setdefault(target, set()).add(declarer)

    additive = [
        (cube, measure) for cube, measure in measure_fields if measure.agg in FAN_OUT_SENSITIVE_AGGS
    ]
    if not symmetric_handled:
        for index, (cube_a, measure_a) in enumerate(additive):
            for cube_b, measure_b in additive[index + 1 :]:
                if cube_a.name == cube_b.name:
                    continue
                shared = parents.get(cube_a.name, set()) & parents.get(cube_b.name, set())
                if shared:
                    bridge = sorted(shared)[0]
                    refs = (
                        f"{cube_a.name}.{measure_a.name}",
                        f"{cube_b.name}.{measure_b.name}",
                        references.get(cube_a.name, f"join:{cube_a.name}->{bridge}"),
                        references.get(cube_b.name, f"join:{cube_b.name}->{bridge}"),
                    )
                    raise ContractError(
                        "Measures aggregate across a conformed join fanout.",
                        reason="unsafe_fanout",
                        references=refs,
                        operation="aggregate",
                        stage="lowering",
                    )
    if not duplicated:
        return ()

    advisories: list[Diagnostic] = []
    for cube, measure in measure_fields:
        if cube.name not in duplicated:
            continue
        other, relationship = duplicated[cube.name]
        edge = references.get(cube.name, f"join:{cube.name}->{other}")
        reference = f"{cube.name}.{measure.name}"
        if measure.agg in FAN_OUT_SENSITIVE_AGGS:
            raise ContractError(
                f"Measure {reference} ({measure.agg}) fans out over a join.",
                reason="unsafe_fanout",
                references=(reference, edge),
                operation="aggregate",
                stage="lowering",
            )
        if measure.agg == "count_distinct":
            advisories.append(
                Diagnostic(
                    code="fanout_distinct_advisory",
                    severity="advisory",
                    reason="distinct_aggregation_fanout",
                    references=(reference, edge),
                    operation="aggregate",
                    stage="lowering",
                )
            )
    return tuple(advisories)


def _pick_single_dialect(touched: list[Cube]) -> Dialect:
    """Single-backend gate. Cross-backend queries route to
    :func:`semql.compile_federated_query` — non-federated compile is
    one-backend-only."""
    backends = {c.dialect for c in touched}
    if len(backends) > 1:
        backend_names = sorted(b.value for b in backends)
        raise CrossDialectError(
            "Cross-backend queries are not yet supported (Phase 2). "
            f"Touched backends: {backend_names}.",
            backends=backend_names,
        )
    return next(iter(backends))


class _CompileEnv:
    """All state ``compile_query`` carries across its stages.

    Built once after the prelude has resolved fields and the join
    graph. Owns the parameter binder + memo, the placeholder /
    resolver / parser methods (formerly closures), and the inner-SELECT
    builders (``build_measure_expr``, ``build_inner``). Emission
    helpers take a single env arg instead of fourteen positional
    parameters; the closures-as-methods migration replaces the
    shared-mutable-locals style of the old monolith.
    """

    def __init__(
        self,
        q: SemanticQuery,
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
        allow_unbounded_ungrouped: bool,
        plan: LogicalPlan | None = None,
        catalog_context: CatalogContext | None = None,
        discovery_catalog: dict[str, Cube] | None = None,
    ) -> None:
        # ``plan`` — a prebuilt :class:`LogicalPlan` the env must *trust*
        # verbatim instead of re-lowering ``q`` itself.  ``compile_plan``
        # passes the caller's (possibly transformed) plan here: a scan
        # rewritten to another physical table, a join dropped by the
        # federation split-point, a predicate pushed down.  When given,
        # the rollup / partition *plan* transforms are the caller's job
        # — the env does not re-run ``to_logical_plan`` and does not
        # re-pick a rollup (which would re-derive a fresh, untransformed
        # plan and discard the caller's work — the original bug).
        # ``q`` must still be a faithful description of the plan (the
        # resolution caches + pre-flight checks read it); ``compile_plan``
        # reconstructs it from the plan to guarantee that.
        self._prebuilt_plan = plan
        self.catalog_context = catalog_context
        # Federation's private scalar projections retain predicate truth and
        # owning-backend time buckets, never protected raw field values.
        # These are compiler-owned synthetic dimensions, not user SQL inputs.
        self.predicate_projections: dict[
            str, tuple[Filter | TimeWindow, Dimension | Measure | TimeDimension | Segment]
        ] = {}
        # Physical scans use the declared source vocabulary, not synthetic
        # fields introduced by federation above the source/UNION boundary.
        self.physical_scan_catalog: dict[str, Cube] = {}
        # Retain the trusted namespace only to recognize inactive qualifiers in
        # discarded dependency SQL. Routing, resolution, and emission below use
        # the authorized catalog, never this discovery-only reference.
        self.discovery_catalog = catalog if discovery_catalog is None else discovery_catalog
        _validate_query_invariants(q, allow_unbounded_ungrouped=allow_unbounded_ungrouped)
        require_query_capabilities(q)

        # Gate the original declarations before routing or resolution can expose
        # protected names through a validation/type error or a view target.
        catalog = visible_query_catalog(q, catalog, viewer, policy, views)

        # Rollup routing — check before resolution. When a rollup
        # covers the query, the plan→plan transform rewrites the
        # matched Scan to point at the rollup's physical_table.  For
        # now the catalog is also rewritten to the synthetic Cube so
        # the existing emission path (which reads from ``self.catalog``)
        # continues to work transparently.  A future refactor can drop
        # the catalog rewrite once emission reads scans from
        # ``self.plan.scans``.  The picked name is surfaced on
        # ``CompiledQuery.applied_rollup``.
        self.applied_rollup: str | None = None
        logical_catalog = catalog
        picked = None if plan is not None else pick_rollup(q, catalog, dialects=dialects)
        if picked is not None:
            rollup_cube, rollup = picked
            catalog = apply_rollup(catalog, rollup_cube, rollup)
            self.applied_rollup = rollup.name

        # Time-partitioned source routing (#48). For each cube with
        # ``physical_sources``, intersect the query's TimeWindow.range
        # with each source's range and stash the matches here. The
        # _from_clause_stage reads this to dispatch the partitioned
        # emit path; ``CompiledQuery.physical_sources_hit`` exposes
        # the matched names for observability.
        self.physical_sources_matched: dict[str, tuple[str, ...]] = {}

        self.q = q
        self.catalog = catalog
        # Viewer-filtered view of the catalog: META reflection cubes must only
        # expose cubes the current viewer can see (SEMQL-META-REFLECTION-AUTH-BYPASS).
        # For an unauthed viewer (None) this equals the full catalog.
        self.visible_catalog: dict[str, Cube] = catalog
        self.group_by_alias = group_by_alias
        self.having_alias = having_alias
        self.dialects = dialects
        self.viewer = viewer
        self.policy = policy
        self.scope_fns = scope_fns
        self.evaluated_scopes: set[str] = set()
        self.effective_scope_refs: set[str] = set()

        # Compile context: caller-supplied substitutions + viewer
        # auto-flattening for ``{ctx.viewer_id}`` and the identity's
        # canonical ``tenant``. The tenant carried by the identity is the
        # default source for schema-mode ``{tenant_schema}`` substitution
        # and single-column discriminator binding — an explicit context
        # value still wins (``setdefault``).
        ctx = dict(context or {})
        if viewer is not None:
            ctx.setdefault("ctx.viewer_id", viewer.viewer_id)
            if viewer.tenant is not None:
                ctx.setdefault("tenant_schema", viewer.tenant)
                ctx.setdefault("tenant", viewer.tenant)
        self.ctx = ctx
        self.views_map: dict[str, View] = views or {}

        # Use visible_catalog (viewer-filtered) so error messages don't enumerate
        # cubes the viewer can't access (SEMQL-RESOLVER-DIAGNOSTIC-HIDDEN-CATALOG-ENUMERATION).
        resolved = resolve_query_fields(q, self.visible_catalog, self.views_map)
        self.resolved_fields = resolved
        # Rollup fields contain stored-column SQL, not logical input semantics
        # (notably COUNT(*)). Keep their original declarations for analysis.
        self.analysis_fields = (
            resolve_query_fields(q, logical_catalog, self.views_map)
            if picked is not None
            else resolved
        )
        self.measure_fields = resolved.measure_fields
        self.dim_fields = resolved.dim_fields
        self.time_cube = resolved.time_cube
        self.time_dim = resolved.time_dim
        self.filter_resolutions = resolved.filter_resolutions
        self.where_leaf_resolutions = resolved.where_leaf_resolutions
        self.segment_resolutions = resolved.segment_resolutions
        self.touched = resolved.touched
        # InlineDerived operand (cube, measure) pairs — not projected, but
        # they participate in the fan-out guard so a cross-cube operand
        # that the join would inflate is refused (C17).
        self.derived_operand_fields = resolved.derived_operand_fields
        if viewer is not None:
            missing_scope_fns = sorted(
                {
                    cube.scope
                    for cube in self.touched
                    if cube.scope is not None
                    and (self.scope_fns is None or cube.scope not in self.scope_fns)
                }
            )
            if missing_scope_fns:
                raise CompileError(
                    "Viewer-scoped compilation requires registered ScopeFn(s) for "
                    f"{missing_scope_fns!r}."
                )

        _check_lifecycle(self.touched)
        _check_viewer_authorization(self.touched, viewer, policy)
        _check_required_filters(self.touched, q)
        _check_alias_uniqueness(self.touched)

        self.dialect = _pick_single_dialect(self.touched)
        self.left_join_cubes: set[str] = set(q.left_joins)

        # Anti-join support: cubes named in ``q.left_joins`` get
        # bidirectional join-graph traversal so spine→facts queries
        # (FK on the fact side) can reach the fact cube. Validate
        # each name names a real cube up front; the join-graph BFS
        # raises later if a name was bogus or unreachable.
        for name in self.left_join_cubes:
            if name not in catalog:
                raise CompileError(
                    f"left_joins: cube {name!r} is not in the catalog. "
                    f"Known cubes: {sorted(catalog)}."
                )

        # Refuse a left-joined cube also appearing in dimensions —
        # GROUP BY NULL is a confusing silent gotcha for the
        # anti-join pattern.
        if self.left_join_cubes:
            dim_cubes = {c.name for c, _ in resolved.dim_fields}
            offending = self.left_join_cubes & dim_cubes
            if offending:
                raise CompileError(
                    f"left_joins: cube(s) {sorted(offending)} appear "
                    "in the query's ``dimensions`` — a LEFT-joined "
                    "cube's columns are NULL on absent rows, so GROUP "
                    "BY them gets a confusing NULL bucket. Drop those "
                    "dimensions and use ``Filter(op='is_null')`` on a "
                    "left-joined cube's column to express the anti-join."
                )

        # LogicalPlan — lower the SemanticQuery to the IR.  This is the
        # single source of truth for emission: every post-build read
        # (scans, joins, project, aggregate, time-window granularity,
        # order, limit, filters) goes through ``self.plan`` rather
        # than the spec tree.  The join graph, projection columns, and
        # aggregate / time / order / limit fields are all derived
        # from the plan below — the legacy ``cubes_in_from`` /
        # ``join_edges`` / ``dim_fields`` / ``measure_fields`` /
        # ``time_dim`` slots survive as derived caches so downstream
        # emission helpers can read them without re-walking the plan
        # repeatedly.
        if plan is not None:
            # Trust the caller's plan verbatim.  No re-lowering, no
            # rollup transform — any plan→plan rewrite (rollup /
            # partition routing, split-point join drops, predicate
            # pushdown) the caller applied is load-bearing and must
            # survive to emission.
            self.plan = plan
        else:
            # Reach through ``semql.logical`` (not the local
            # ``to_logical_plan`` name) so monkey-patching
            # ``semql.logical.to_logical_plan`` in tests still
            # takes effect. The local name is bound at import time
            # and wouldn't see the patch.
            self.plan = _logical_mod.to_logical_plan(
                q, catalog, views=self.views_map, resolved=resolved
            )

            # Apply the plan→plan rollup transform if a rollup was
            # picked.  The catalog is also rewritten (legacy path) so
            # backends that read field SQLs from the catalog still see
            # the rolled-up version; emission reads field SQLs from
            # ``self.plan`` (via ``ColumnRef.field.sql``) so the rewrite
            # is no longer load-bearing — it stays for now so the rest
            # of the pipeline (auth wrappers, ``_collect_derived_sources``)
            # keeps working transparently.
            if picked is not None:
                rollup_cube, rollup = picked
                rollup_plan = apply_rollup_to_plan(self.plan, rollup_cube, rollup)
                # The plan→plan transform produces a fresh logical cube;
                # we still rewrite the catalog so the auth / tenancy
                # code paths see the rolled-up shape.
                catalog = apply_rollup(catalog, rollup_cube, rollup)
                self.applied_rollup = rollup.name
                self.plan = rollup_plan

        # Route the canonical owning axis through every effective period.
        # CompareSplit supplies both ranges; each inner SELECT still applies
        # its own ordinary time bounds above the retained source union.
        # ``_from_clause_stage`` dispatches from these matched names.
        for s in self.plan.scans:
            c = s.cube
            if c.physical_sources:
                matched = _logical_mod.physical_sources_for_plan(self.plan, c)
                self.physical_sources_matched[c.name] = tuple(s.name for s in matched)

        # Derive the join-graph view from the plan. The plan's
        # ``scans`` is the list of cubes the FROM clause sees
        # (root first, joins appended in BFS order); ``joins`` is
        # the list of edges.  The legacy ``cubes_in_from`` /
        # ``join_edges`` fields are kept as derived caches — same
        # shape as before so the rest of the emission code reads
        # them transparently.
        self.cubes_in_from: list[Cube] = [s.cube for s in self.plan.scans]
        self.join_edges: list[tuple[Cube, Cube, Any]] = [
            (j.left, j.right, j.model) for j in self.plan.joins
        ]
        self.root: Cube = self.cubes_in_from[0]

        # Bridge-cube dialect guard. ``self.dialect`` was picked from the
        # *referenced* cubes (``self.touched``) above, but the join graph
        # may have pulled in bridge cubes to connect two referenced cubes
        # that share no direct edge. If a bridge cube lives on a different
        # backend, the FROM clause would emit that cube's table in its own
        # dialect inside this query's SQL (e.g. a Postgres table inside a
        # ClickHouse query) — invalid SQL that only fails at execution.
        # ``_pick_single_dialect`` can't catch this: it runs before the
        # plan exists and never sees the bridge. Re-run the single-backend
        # gate over the full plan now. Cross-backend queries route through
        # ``compile_federated_query`` (which splits per backend) instead.
        _pick_single_dialect(self.cubes_in_from)

        # Now that the query's join graph is resolved, refuse additive
        # measures that the joins would fan out (silently inflated SUM /
        # COUNT). Needs the edges, so it runs here rather than in the
        # touched-cube prelude above. A chasm trap the planner flagged for
        # symmetric aggregation is emitted fan-safely, so it is not refused.
        self.diagnostics = _check_fan_out(
            [*self.measure_fields, *self.derived_operand_fields],
            self.join_edges,
            symmetric_handled=self.plan.symmetric is not None,
        )

        self.cube_aliases: dict[str, str] = {c.name: c.alias for c in self.cubes_in_from}
        self.strategy = dialect_for(self.dialect, dialects)
        self.sqlglot_dialect = sqlglot_dialect_for(self.dialect)
        self._exact_clickhouse_integers = (
            self.dialect is Dialect.CLICKHOUSE
            and uses_builtin_clickhouse_placeholder(self.strategy)
        )

        # Param binder state. Memoise ``(value, dim_type, type) → placeholder``
        # so a filter value referenced in both compare-mode CTEs binds
        # once — the database round-trip stays cheap and the planner's
        # intent (one filter, one bound value) is preserved.
        self.params: dict[str, Any] = {}
        self._binds: dict[tuple[Any, str, type[Any]], str] = {}
        self._logical_binding_types: dict[str, str] = {}

        # Output-column allocation. Collision-prefix any name that
        # appears more than once across dims + measures so each output
        # column is unique. Shared with the plan's projection via
        # ``output_column_collisions`` / ``output_alias`` so the two can't
        # disagree; the convention used to exist twice.
        self._collisions: set[str] = output_column_collisions(
            [d.name for _, d in self.dim_fields],
            [m.name for _, m in self.measure_fields],
        )
        self.dim_col_names: list[str] = [
            self.base_column_name(c, d.name) for c, d in self.dim_fields
        ]
        self.measure_col_names: list[str] = [
            self.base_column_name(c, m.name) for c, m in self.measure_fields
        ]
        # Alias placeholder — populated after the time-block below,
        # once ``self.time_col_name`` is set.
        self.alias_map: dict[str, str] = {}
        self.resolved_output_order: tuple[tuple[str, str], ...] | None = None
        self.resolved_rank_outputs: dict[str, str] | None = None
        self.resolved_having_outputs: dict[str, str] | None = None

        # Time-block: read granularity from the plan, not the spec tree.
        # The plan's ``time_window`` is the lowered representation of
        # ``q.time_dimension`` — same value, single source of truth.
        plan_time_window = self.plan.time_window
        self.has_time_breakdown: bool = (
            self.plan.aggregate is not None and self.plan.aggregate.time is not None
        )
        self.time_col_name: str | None = None
        if self.has_time_breakdown:
            assert self.time_dim is not None and plan_time_window is not None
            granularity = plan_time_window.granularity
            assert granularity is not None
            self.time_col_name = next(
                col.alias for col in self.plan.project.columns if col.kind == "time"
            )

        # Declaration references and output coordinates are different axes:
        # a view may expose users.id as public.name without selecting users.name.
        self.selected_output_columns: dict[str, str] = {}
        self.selected_declaration_columns: dict[tuple[str, str, str], str] = {}
        selected_fields: Iterable[tuple[Cube, Dimension | Measure]] = chain(
            self.dim_fields, self.measure_fields
        )
        for ref, pair, col_name in zip(
            [*q.dimensions, *q.measures],
            selected_fields,
            [*self.dim_col_names, *self.measure_col_names],
            strict=True,
        ):
            declaration_cube, declaration = resolved.view_declarations.get(ref, pair)
            self.selected_declaration_columns[
                (declaration_cube.name, declaration.name, declaration.kind)
            ] = col_name
            self.selected_output_columns[f"{declaration_cube.name}.{declaration.name}"] = col_name
            self.selected_output_columns[ref] = col_name
            if isinstance(declaration, Dimension):
                for synonym in declaration.aliases:
                    if field_reference_matches(synonym, declaration_cube, declaration):
                        self.selected_output_columns[f"{declaration_cube.name}.{synonym}"] = (
                            col_name
                        )
        if self.time_col_name is not None and q.time_dimension is not None:
            assert self.time_cube is not None and self.time_dim is not None
            self.selected_output_columns[f"{self.time_cube.name}.{self.time_dim.name}"] = (
                self.time_col_name
            )
            self.selected_output_columns[q.time_dimension.dimension] = self.time_col_name
        self.explicit_alias_columns: dict[str, str] = {}
        self.explicit_alias_declarations: dict[str, tuple[str, str, str]] = {}
        self.projection_aliases: dict[tuple[str, str, str], str] = {}

        # Output column aliases. Validate every alias (resolves
        # to a declared field; key doesn't collide with an existing
        # output column). Build a ``col_name -> alias_key`` map so
        # projection / order / having can substitute the alias key
        # for the original column name. Lives after the time-block
        # so ``self.time_col_name`` is available.
        if q.aliases:
            existing_cols: set[str] = set(self.dim_col_names) | set(self.measure_col_names)
            if self.time_col_name is not None:
                existing_cols.add(self.time_col_name)
            for alias_key, alias_ref in q.aliases.items():
                # Resolve the alias target; reject unknown fields.
                try:
                    ref_cube, ref_field = resolve_field_declaration(
                        alias_ref, catalog, self.views_map
                    )
                except CompileError:
                    raise CompileError(
                        f"aliases[{alias_key!r}] = {alias_ref!r}: "
                        f"field does not exist on any touched cube."
                    ) from None
                except ResolveError as exc:
                    raise CompileError(f"aliases[{alias_key!r}] = {alias_ref!r}: {exc}") from None
                # Reject collisions with existing output column names.
                if alias_key in existing_cols:
                    raise CompileError(
                        f"aliases[{alias_key!r}]: alias key collides with "
                        f"an existing output column. Pick a distinct name."
                    )
                # Bind the declaration to its selected coordinate, not to a
                # same-spelled local view label or another cube's output.
                declaration_identity = (ref_cube.name, ref_field.name, ref_field.kind)
                original_col = (
                    self.selected_declaration_columns.get(declaration_identity)
                    if isinstance(ref_field, (Measure, Dimension))
                    else None
                )
                # If the alias target is a measure / dim that's
                # already in the query, replace its column name with
                # the alias key. If the target is a measure / dim
                # NOT in the query, we'd need to add it — out of
                # scope (keep the contract simple: aliases
                # only re-label already-selected fields).
                if original_col is None:
                    raise CompileError(
                        f"aliases[{alias_key!r}] = {alias_ref!r}: target "
                        "field is not selected in this query. Aliases "
                        "re-label existing outputs only."
                    )
                self.explicit_alias_columns[alias_key] = original_col
                self.explicit_alias_declarations[alias_key] = declaration_identity
                self.projection_aliases[declaration_identity] = alias_key
                self.alias_map[original_col] = alias_key
                existing_cols.add(alias_key)

            # Bind the native Project to the same last-alias-wins coordinates
            # used by emission. Canonical ColumnRef identities stay unchanged;
            # a prebuilt plan is copied, never mutated.
            if q.compare is not None:
                # Comparison coordinates bind declarations and roles, never
                # a shared public base label. Already-transformed host aliases
                # remain Project-authoritative.
                comparison_columns: list[ColumnRef] = []
                for col in self.plan.project.columns:
                    column_identity = _projection_identity(col)
                    project_alias = self.projection_aliases.get(column_identity)
                    if (
                        project_alias is not None
                        and project_alias != col.alias
                        and col.alias == self.selected_declaration_columns.get(column_identity)
                    ):
                        col = _dc_replace(col, alias=project_alias)
                    comparison_columns.append(col)
                self.plan = _dc_replace(
                    self.plan,
                    project=_dc_replace(self.plan.project, columns=comparison_columns),
                )
            elif any(col.alias in self.alias_map for col in self.plan.project.columns):
                self.plan = _dc_replace(
                    self.plan,
                    project=_dc_replace(
                        self.plan.project,
                        columns=[
                            _dc_replace(col, alias=self.alias_map[col.alias])
                            if col.alias in self.alias_map
                            else col
                            for col in self.plan.project.columns
                        ],
                    ),
                )

    # ------------------------------------------------------------------
    # Helpers — were inline closures inside ``compile_query`` before.
    # ------------------------------------------------------------------

    def base_column_name(self, cube: Cube, field_name: str) -> str:
        return output_alias(cube.name, field_name, self._collisions)

    def output_coordinate(self, ref: str) -> str:
        """Resolve selected declarations and explicit aliases to actual outputs."""
        original = (
            self.explicit_alias_columns[ref]
            if ref in self.q.aliases
            else self.selected_output_columns.get(ref, ref)
        )
        return self.alias_map.get(original, original)

    def field_is_masked(self, field: Measure | Dimension | TimeDimension) -> bool:
        """Mask gate — viewer has any role in ``field.mask_roles``.

        The field-hide gate (a different error path) already filters
        fields whose ``required_roles`` the viewer doesn't intersect.
        If we got here, the viewer has the required role; we just
        check whether they also have a mask role.
        """
        return field_is_masked(field, self.viewer)

    def masked_field_expr(
        self,
        field: Measure | Dimension | TimeDimension,
        default_expr: exp.Expression,
        col_name: str,
    ) -> exp.Expression:
        """Mask substitution — return the field's SQL or a constant.

        ``None`` mask value → ``CAST(NULL AS <inferred_type>)``.
        String mask value → literal SQL (caller is responsible for
        proper SQL syntax — e.g. ``"'REDACTED'"`` with quotes).
        """
        if not self.field_is_masked(field):
            return default_expr
        # ``TimeDimension`` doesn't carry ``mask_value`` — fall
        # through to the truncation expression (the time bucket
        # isn't itself sensitive; the dim it slices is).
        mask_value = getattr(field, "mask_value", None)
        if mask_value is not None:
            from sqlglot import exp

            return exp.Literal.string(mask_value.strip("'\""))
        # Default to a NULL cast whose type matches the column's
        # storage. For measures we infer from ``agg``; for dimensions
        # we read the declared ``type``; fall back to plain NULL.
        from sqlglot import exp

        if isinstance(field, Measure):
            storage = infer_measure_storage_type(field.agg)
        else:
            storage = field.type
        # Logical ``number`` is intentionally broad. A generated NULL has no
        # source precision to preserve, so give drivers a concrete physical
        # type rather than unconstrained numeric with no materializable schema.
        physical_type = "double" if storage == "number" else storage
        return exp.Cast(this=exp.Null(), to=exp.DataType.build(physical_type))

    def bind(self, value: Any, dim_type: str) -> exp.Placeholder:  # noqa: ANN401
        """Allocate (or reuse) a parameter, preserving exact CH integers."""
        if (
            self._exact_clickhouse_integers
            and dim_type == "number"
            and isinstance(value, Decimal)
            and value == value.to_integral_value()
        ):
            # Compare compact Decimal exponents before expanding an integer.
            # A finite value such as 1e1000000000 must refuse without allocating
            # an enormous Python int merely to discover that it is out of range.
            if not -(1 << 255) <= value < (1 << 256):
                raise CompileError(
                    "Numeric filter integer exceeds ClickHouse's exact Int256/UInt256 "
                    "parameter range."
                )
            value = int(value)
        # Python equates int/float values, but their driver types need not
        # have the same comparison semantics against an integer source.
        key = (value, dim_type, type(cast(object, value)))
        name = self._binds.get(key)
        if name is None:
            name = f"p{len(self.params)}"
            self.params[name] = value
            self._binds[key] = name
            self._logical_binding_types[name] = dim_type
        placeholder = self.strategy.placeholder(name, dim_type)
        bound = self.params[name]
        if (
            self._exact_clickhouse_integers
            and dim_type == "number"
            and isinstance(bound, int)
            and not isinstance(bound, bool)
        ):
            # Float64 cannot carry every integer beyond 2**53. The physical
            # field can be Int64/UInt64 (or wider), so choose an exact driver
            # type from the value, not the logical field's generic "number".
            # Reused binds retain one driver type at every SQL occurrence.
            if -(1 << 63) <= bound < (1 << 63):
                driver_type = "Int64"
            elif 0 <= bound < (1 << 64):
                driver_type = "UInt64"
            elif -(1 << 255) <= bound < (1 << 255):
                driver_type = "Int256"
            elif 0 <= bound < (1 << 256):
                driver_type = "UInt256"
            else:
                raise CompileError(
                    "Numeric filter integer exceeds ClickHouse's exact Int256/UInt256 "
                    "parameter range."
                )
            placeholder.set("kind", driver_type)
        return placeholder

    def resolve_in_ctx(self, sql: str) -> str:
        """Apply ``{alias}`` / ``{ctx.X}`` substitution to a raw SQL fragment."""
        return resolve_sql(sql, self.cube_aliases, self.ctx)

    def parse(self, sql: str) -> exp.Expression:
        """Resolve + parse a SQL fragment in the env's dialect."""
        return _parse_fragment(self.resolve_in_ctx(sql), self.sqlglot_dialect)

    def _resolve_security_sql(self, cube: Cube, raw: str) -> str:
        """Resolve aliases and bind security/scope context values."""
        resolved = self.resolve_in_ctx(raw)

        def _ctx_repl(m: re.Match[str]) -> str:
            key = "ctx." + m.group(1)
            if key not in self.ctx:
                raise CompileError(
                    f"Cube {cube.name!r} security_sql references "
                    f"{{{key}}} but no {key!r} value was provided in "
                    "compile context."
                )
            return self.bind(self.ctx[key], "string").sql(
                dialect=self.sqlglot_dialect, normalize_functions=False
            )

        return CONTEXT_PLACEHOLDER_RE.sub(_ctx_repl, resolved)

    def _resolve_tenant_value(self, cube: Cube, col: str) -> str:
        """Resolve the bind value for a discriminator tenancy column.

        Priority: an explicit ``context`` entry under the column name,
        then the same key in ``viewer.attrs`` (structured claims), then —
        for a single-column cube only — the canonical ``tenant`` key
        (which ``viewer.tenant`` populates). A column with no resolvable
        value raises ``CompileError`` rather than silently dropping the
        predicate and crossing tenants."""
        if col in self.ctx:
            return self.ctx[col]
        if self.viewer is not None and col in self.viewer.attrs:
            return str(self.viewer.attrs[col])
        if len(cube.tenancy_columns) == 1 and "tenant" in self.ctx:
            return self.ctx["tenant"]
        raise CompileError(
            f"Cube {cube.name!r} declares tenancy='discriminator' with "
            f"tenancy_columns={cube.tenancy_columns!r}, but no value for "
            f"column {col!r} was provided. Set viewer.tenant (single-column "
            f"cubes) or pass context={{{col!r}: <value>}} / viewer.attrs."
        )

    def wrap_for_tenancy(self, cube: Cube, source: exp.Expression) -> exp.Expression:
        """Wrap a cube's FROM source in an isolation subquery.

        Tenancy + ``security_sql`` + ScopeFn predicates AND-compose inside
        the alias: outer OR cannot add excluded rows to the returned bag.
        This ordinary subquery is not a portable security barrier against
        backend expression evaluation/reordering; catalog SQL is trusted."""
        predicates: list[exp.Expression] = []

        if cube.tenancy == "discriminator":
            # One bound predicate per tenancy column, AND-composed. Each
            # column's value is resolved by column name; a missing value
            # is a hard refusal — emitting the source without the tenant
            # predicate would expose every tenant's rows.
            for col in cube.tenancy_columns:
                predicates.append(
                    exp.EQ(
                        this=exp.column(col, table=cube.alias),
                        expression=self.bind(self._resolve_tenant_value(cube, col), "string"),
                    )
                )

        if cube.security_sql:
            # Validate the declared ctx keys against the resolution context
            # up front (mirrors the ScopePredicate.ctx_keys check below), so
            # a missing value fails with a clear message before emission
            # rather than mid-substitution.
            missing = [k for k in cube.security_ctx_keys if f"ctx.{k}" not in self.ctx]
            if missing:
                raise CompileError(
                    f"Cube {cube.name!r} security_sql declares security_ctx_keys="
                    f"{cube.security_ctx_keys!r} but the following are not in the "
                    f"resolution context: {missing}. Pass context={{'ctx.<key>': "
                    "<value>, ...}}."
                )
            resolved_sql = self._resolve_security_sql(cube, cube.security_sql)
            predicates.append(_parse_fragment(resolved_sql, self.sqlglot_dialect))

        # ScopeFn-injected row-level predicate. Only fires when both
        # ``viewer`` and ``cube.scope`` are set and a function is
        # registered under that scope name.
        if self.viewer is not None and cube.scope is not None and self.scope_fns is not None:
            fn = self.scope_fns.get(cube.scope)
            if fn is not None:
                self.evaluated_scopes.add(cube.scope)
                pred: ScopePredicate | None = fn(cube, self.viewer)
                if pred is not None:
                    missing = [k for k in pred.ctx_keys if k not in self.ctx]
                    if missing:
                        raise CompileError(
                            f"Cube {cube.name!r} scope {cube.scope!r} declares "
                            f"ctx_keys={pred.ctx_keys!r} but the following are not in "
                            f"the resolution context: {missing}."
                        )
                    self.effective_scope_refs.add(f"scope:{cube.scope}")
                    self.effective_scope_refs.update(
                        f"scope_context:{key}" for key in pred.ctx_keys
                    )
                    predicates.append(
                        _parse_fragment(
                            self._resolve_security_sql(cube, pred.sql),
                            self.sqlglot_dialect,
                        )
                    )

        if not predicates:
            return source

        where_expr = exp.and_(*predicates, copy=False)

        inner = (
            exp.Select()
            .select(exp.Star(), copy=False)
            .from_(source, copy=False)
            .where(where_expr, copy=False)
        )
        return exp.Subquery(
            this=inner,
            alias=exp.TableAlias(this=exp.to_identifier(cube.alias)),
        )

    def build_measure_expr(self, cube_owner: Cube, m: Measure) -> exp.Expression:
        """Compose the SELECT expression for one measure.

        Ratio measures recurse into a Div over their numerator /
        denominator (resolved by name on the same cube); everything
        else flows through ``_agg_node`` with an optional ``FILTER``
        wrapper for filtered measures."""
        if m.agg == "ratio":
            assert m.numerator is not None and m.denominator is not None
            num_m = next(
                (x for x in cube_owner.measures if x.name == m.numerator),
                None,
            )
            if num_m is None:
                raise CompileError(
                    f"Measure {cube_owner.name}.{m.name}: ratio numerator "
                    f"{m.numerator!r} is not a measure on cube {cube_owner.name!r}."
                )
            den_m = next(
                (x for x in cube_owner.measures if x.name == m.denominator),
                None,
            )
            if den_m is None:
                raise CompileError(
                    f"Measure {cube_owner.name}.{m.name}: ratio denominator "
                    f"{m.denominator!r} is not a measure on cube {cube_owner.name!r}."
                )
            if num_m.agg == "ratio" or den_m.agg == "ratio":
                raise CompileError(
                    f"Measure {cube_owner.name}.{m.name}: ratio measures "
                    "cannot reference another ratio measure. Use leaf "
                    "(sum / count / avg / ...) measures as numerator "
                    "and denominator."
                )
            num_node = self.build_measure_expr(cube_owner, num_m)
            den_node = self.build_measure_expr(cube_owner, den_m)
            return exp.Div(
                this=num_node,
                expression=exp.Anonymous(
                    this="NULLIF",
                    expressions=[den_node, exp.Literal.number(0)],
                ),
            )

        if m.sql == "*":
            inner: exp.Expression = exp.Star()
        else:
            inner = self.parse(m.sql)

        # Percentile family routes through the dialect because the
        # SQL shape varies per dialect (PERCENTILE_CONT WITHIN GROUP
        # on PG/DuckDB/Snowflake; APPROX_QUANTILES[OFFSET] on BigQuery;
        # quantile(q)(expr) on ClickHouse). Plain aggs use the
        # dialect-agnostic exp.Sum / Count / etc. nodes via _agg_node.
        if m.agg in _PERCENTILE_AGGS:
            q_val = _PERCENTILE_AGGS[m.agg]
            agg: exp.Expression = self.strategy.emit_percentile(q_val, inner)
        else:
            agg = (
                exp.Coalesce(
                    this=exp.Sum(this=inner),
                    expressions=[exp.Literal.number(0)],
                )
                if self.applied_rollup is not None and m.agg == "count"
                else _agg_node(m, inner)
            )
        # A rollup stores the already-filtered aggregate state. Its catalog
        # measure predicate must not be applied again to stored output columns.
        if m.filter and self.applied_rollup is None:
            agg = exp.Filter(
                this=agg,
                expression=exp.Where(this=self.parse(m.filter)),
            )
        return agg

    def projected_measure_expr(self, cube: Cube, measure: Measure, col_name: str) -> exp.Expression:
        """Keep the grouping operator even when its only output is masked.

        MAX over a typed NULL is an input-free aggregate carrier: it preserves
        global and grouped cardinality without reading the protected expression.
        Custom constants are applied after that carrier, including on empty
        input; aggregating the custom constant itself would lose that identity.
        """
        if not self.field_is_masked(measure):
            return self.build_measure_expr(cube, measure)
        mask = self.masked_field_expr(measure, exp.Null(), col_name)
        if self.plan.aggregate is None:
            return mask
        if measure.mask_value is None:
            return exp.Max(this=mask)
        null = exp.Cast(this=exp.Null(), to=exp.DataType.build("text"))
        return exp.Coalesce(this=exp.Max(this=null), expressions=[mask])

    def effective_time_range(self, time_range: tuple[str, str]) -> tuple[str, str]:
        """Normalize one effective DATE window for every emission consumer."""
        if self.time_dim is None or self.time_dim.type != "date":
            return time_range
        return (_date_window_endpoint(time_range[0]), _date_window_endpoint(time_range[1]))

    def build_inner(
        self,
        time_range: tuple[str, str],
        *,
        private_columns: tuple[str, ...] | None = None,
    ) -> exp.Select:
        """Build the inner aggregating Select.

        Filter values bind via ``self.bind`` so they dedupe across the
        current / prior compare-mode CTEs; only the per-CTE time-window
        binds differ. ``time_range`` is the effective range normalized once
        by the caller, shared with any outer time-spine emission.

        Comparison periods supply a private coordinate for every Project
        column. Their grouping keys remain unmasked until period matching;
        public aliases and masks are applied only by the outer projection.

        Orchestrates four named stages so each emission concern is a
        named method a reader can navigate to: FROM clause →
        projection → WHERE predicates → GROUP BY."""
        sel = exp.Select()
        sel = self._from_clause_stage(sel)
        sel = self._projection_stage(sel, private_columns=private_columns)
        sel = self._predicate_stage(sel, time_range)
        sel = self._group_by_stage(sel, use_aliases=self.group_by_alias and private_columns is None)
        return sel

    # ------------------------------------------------------------------
    # build_inner stages — each takes/returns the in-progress Select so
    # snapshot tests can pin per-stage IR if it ever earns its keep.
    # ------------------------------------------------------------------

    def _from_clause_stage(self, sel: exp.Select) -> exp.Select:
        """Attach the FROM root + LEFT JOINs across the catalog's join
        graph. Per-cube isolation subqueries (tenancy / security_sql /
        scope) wrap each source via ``wrap_for_tenancy``.

        The root + join targets are read from
        ``self.plan.scans`` / ``self.plan.joins`` (the plan
        is the single source of truth).  The legacy
        derived-cube / derived-edge slots on the env survive for
        any helpers that still reach past the plan; emission here
        never touches them.

        For cubes with ``physical_sources`` (#48), the per-source
        match list was computed at env-init; the dialect's regular
        ``emit_source`` is bypassed and the partitioned emit path
         (a single subquery over the matched sources, all aliased
         to ``cube.alias``) takes its place. ``wrap_for_tenancy``
         then wraps that single subquery, so the auth / tenancy /
         scope predicates apply to the union as a whole."""

        plan_scans = self.plan.scans
        plan_joins = self.plan.joins
        root = plan_scans[0].cube

        if root.physical_sources:
            source: exp.Expression = self._physical_source_for(root)
        else:
            source = self.strategy.emit_source(root, self.visible_catalog, self.resolve_in_ctx)
        sel = sel.from_(self.wrap_for_tenancy(root, source), copy=False)
        for plan_join in plan_joins:
            tgt = plan_join.right
            j = plan_join.model
            tgt_dialect = dialect_for(tgt.dialect, self.dialects)
            if tgt.physical_sources:
                target_source: exp.Expression = self._physical_source_for(tgt)
            else:
                target_source = tgt_dialect.emit_source(
                    tgt, self.visible_catalog, self.resolve_in_ctx
                )
            sel = sel.join(
                self.wrap_for_tenancy(tgt, target_source),
                on=self.parse(j.on),
                join_type=plan_join.kind,
                copy=False,
            )
        return sel

    def _physical_source_for(self, cube: Cube) -> exp.Subquery:
        """Resolve source dependencies without changing active join resolution."""
        physical_cube = self.physical_scan_catalog.get(cube.name, cube)
        matched = self._matched_physical_sources_for(cube)
        # Inactive cubes may share aliases with this source. Give their names
        # nonlocal discovery-only qualifiers instead of impersonating a local
        # column. Active aliases and identifier context keep normal precedence.
        # A fragment's execution catalog omits other backends. Native catalog
        # authorization also removes denied cubes. Only discarded dependency
        # discovery may recognize those names; no fields or scopes are resolved.
        discovery_catalog = self.discovery_catalog
        precedence = {*self.cube_aliases, *self.cube_aliases.values(), *self.ctx}
        reserved = {
            key.casefold()
            for key in chain(
                precedence, discovery_catalog, (known.alias for known in discovery_catalog.values())
            )
        }
        aliases: dict[str, str] = {}
        for index, (name, known) in enumerate(discovery_catalog.items()):
            if name in self.cube_aliases:
                continue
            qualifier = f"_semql_foreign_{index}"
            while qualifier.casefold() in reserved:
                qualifier += "_"
            reserved.add(qualifier.casefold())
            for key in (name, known.alias):
                if key not in precedence:
                    aliases[key] = qualifier
        aliases.update(self.cube_aliases)

        def resolve_dependency_sql(sql: str) -> str:
            return resolve_sql(sql, aliases, self.ctx, diagnostic_aliases=self.cube_aliases)

        def resolve_table_sql(sql: str) -> str:
            # Physical table templates contain identifier-context slots, not
            # semantic cube references. Even active aliases cannot supply or
            # override the tenant schema.
            return resolve_sql(sql, {}, self.ctx)

        if matched:
            return emit_physical_sources(
                physical_cube,
                matched,
                resolve_table_sql,
                resolve_dependency_sql=resolve_dependency_sql,
            )
        # Retain the mapped schema even when routing admits no source rows.
        return _empty_source_for(
            physical_cube,
            resolve_table_sql,
            resolve_dependency_sql=resolve_dependency_sql,
        )

    def _matched_physical_sources_for(self, cube: Cube) -> list[TimePartitionedSource]:
        """Return the list of ``TimePartitionedSource`` objects that
        matched for ``cube`` at env-init time. The list preserves
        declaration order so the emitted SQL is stable."""

        # Re-derive the list (cheap) — the env stores names, not
        # the objects themselves, because the same source set
        # shouldn't be re-validated on every emit call.
        matched_names = self.physical_sources_matched.get(cube.name, ())
        return [s for s in cube.physical_sources if s.name in matched_names]

    def all_matched_physical_source_names(self) -> tuple[str, ...]:
        """Flat tuple of every physical source that matched across
        all touched cubes, in cube-then-source declaration order.
        Empty for catalogs that don't use ``physical_sources``."""
        out: list[str] = []
        for cube in self.cubes_in_from:
            if cube.physical_sources:
                out.extend(self.physical_sources_matched.get(cube.name, ()))
        return tuple(out)

    def _time_bucket_expr(
        self, cube: Cube, field: TimeDimension, granularity: str
    ) -> exp.Expression:
        value = self.parse(field.sql)
        if field.type == "date":
            return calendar_time_bucket(self.strategy, granularity, value, cube.week_start)
        return self.strategy.trunc(
            granularity,
            value,
            cube.timezone,
            week_start=cube.week_start,
        )

    def dimension_expr(self, cube: Cube, field: Dimension) -> exp.Expression:
        projection = self.predicate_projections.get(f"{cube.name}.{field.name}")
        if projection is not None:
            predicate, source = projection
            if isinstance(predicate, TimeWindow):
                assert isinstance(source, TimeDimension)
                assert predicate.granularity is not None
                return self._time_bucket_expr(cube, source, predicate.granularity)
            return self.filter_term(predicate, source)
        return self.parse(field.sql)

    def _projection_stage(
        self,
        sel: exp.Select,
        *,
        private_columns: tuple[str, ...] | None = None,
    ) -> exp.Select:
        """Emit the SELECT list. Source: ``self.plan.project.columns`` —
        one ``ColumnRef`` per output column, carrying the resolved
        field object (``Measure`` / ``Dimension`` / ``TimeDimension``)
        and the alias.

        Comparison CTEs use their allocated private columns; ordinary
        projections use Project aliases. Project remains authoritative for
        both field expressions and their restored authorization policy.
        """
        measure_count = 0
        for index, col in enumerate(self.plan.project.columns):
            col_name = col.alias
            out_name = private_columns[index] if private_columns is not None else col_name
            if col.kind == "dimension":
                assert col.field is not None and isinstance(col.field, Dimension)
                expr = self.dimension_expr(col.cube, col.field)
                if private_columns is None:
                    expr = self.masked_field_expr(col.field, expr, col_name)
            elif col.kind == "time":
                assert col.field is not None and isinstance(col.field, TimeDimension)
                assert self.plan.aggregate is not None
                assert self.plan.aggregate.time is not None
                granularity = self.plan.aggregate.time.granularity
                assert granularity is not None
                expr = self.masked_field_expr(
                    col.field,
                    self._time_bucket_expr(self.plan.aggregate.time.cube, col.field, granularity),
                    col_name,
                )
            elif isinstance(col.field, Measure):
                measure_count += 1
                expr = self.projected_measure_expr(col.cube, col.field, col_name)
            else:  # Synthetic inline output, deferred to ``_emit_simple_query``.
                continue
            sel = sel.select(exp.alias_(expr, out_name, copy=False), copy=False)

        if self.plan.aggregate is not None and measure_count == 0:
            # Row-listing mode with no measures — DISTINCT collapses
            # the duplicate rows the join produced.  ``plan.aggregate
            # is None`` is the ungrouped case; ``measure_count == 0``
            # with an aggregate is the "SELECT DISTINCT dim" pattern.
            sel.set("distinct", exp.Distinct())
        return sel

    def _predicate_stage(self, sel: exp.Select, time_range: tuple[str, str]) -> exp.Select:
        """AND-compose every WHERE-clause source: per-cube
        ``base_predicate`` (excluding META cubes), the plan's
        ``Predicate`` nodes (carrying the spec tree from ``q.filters``
        and ``q.where``), named segments, and the time-window range
        bounds.

        Request predicates stay at post-join, pre-aggregation WHERE, even
        when CNF exposes independent conjuncts. A nullable right-side WHERE
        predicate must not be absorbed into LEFT JOIN ON or its source:
        either changes which unmatched rows survive. HAVING remains after
        aggregation; authorization stays inside each owning cube source.
        Read transformed predicates from the plan, not a second spec path.
        """
        where_terms: list[exp.Expression] = []

        for cube_w in self.cubes_in_from:
            if cube_w.base_predicate and cube_w.dialect is not Dialect.META:
                where_terms.append(self.parse(cube_w.base_predicate))

        for pred in self.plan.filters:
            where_terms.append(self._predicate_term(pred.expr))

        for _seg_cube, segment in self.segment_resolutions:
            where_terms.append(self.parse(segment.sql))

        if self.time_dim is not None:
            coordinate = self.parse(self.time_dim.sql)
            if self.time_dim.type == "date":
                coordinate, start_bound, end_bound = date_window_coordinates(
                    self.strategy, coordinate, time_range, self.bind
                )
            else:
                start_bound = bind_time_window_endpoint(self.strategy, time_range[0], self.bind)
                end_bound = bind_time_window_endpoint(self.strategy, time_range[1], self.bind)
            where_terms.append(exp.GTE(this=coordinate.copy(), expression=start_bound))
            where_terms.append(exp.LT(this=coordinate, expression=end_bound))

        if where_terms:
            sel = sel.where(*where_terms, copy=False)
        return sel

    def _predicate_term(self, expr: BoolExpr | Filter) -> exp.Expression:
        """Render one plan Predicate into a SQL predicate.

        Flat ``Filter`` leaves reuse ``filter_term`` (which knows how
        to bind values).  ``BoolExpr`` trees reuse ``_compile_where_tree``
        so the AND/OR/NOT combinators emit identically to the
        pre-plan path.
        """

        if isinstance(expr, Filter):
            # Look up the field for the leaf.  ``filter_resolutions``
            # keys by Filter object identity; fall back to
            # ``where_leaf_resolutions`` for leaves in the where tree.
            fld = self._lookup_filter_field(expr)
            return self.filter_term(expr, fld)

        def _leaf_to_node(leaf: Filter) -> exp.Expression:
            fld = self._lookup_filter_field(leaf)
            return self.filter_term(leaf, fld)

        return _compile_where_tree(expr, _leaf_to_node)

    def _lookup_filter_field(self, leaf: Filter) -> Dimension | Measure | TimeDimension | Segment:
        """Find the field for a filter leaf, considering both the
        flat ``filters`` list and the where-tree leaves.

        Keyed by the leaf's qualified ``dimension``, not object identity:
        the resolved field depends only on which ``cube.field`` the leaf
        names, so a leaf an IR transform *copied* (federation split-point,
        CNF routing) resolves the same as the original."""
        for f, _cube, fld in self.filter_resolutions:
            if f.dimension == leaf.dimension:
                return fld
        pair = self.where_leaf_resolutions.get(leaf.dimension)
        if pair is not None:
            return pair[1]
        raise CompileError(
            f"Filter leaf {leaf.dimension!r} could not be resolved to a "
            "catalog field.  The plan recorded a Predicate node whose "
            "field is not in the resolution results."
        )

    def filter_term(
        self,
        f: Filter,
        fld: Dimension | Measure | TimeDimension | Segment,
    ) -> exp.Expression:
        """Render one flat-filter / where-tree-leaf into a SQL predicate.

        Shared between ``filters`` and ``where`` so both paths use the
        same field-type lookup convention (Dimension.type wins; time
        dims bind as ``time``; measures fall back to ``string`` since
        the compiler doesn't model their value type)."""
        fld_node = self.parse(fld.sql)
        if isinstance(fld, Dimension):
            fld_type = fld.type
        elif isinstance(fld, TimeDimension):
            fld_type = "time"
        else:
            fld_type = "string"
        return _filter_node(f, fld_node, fld_type, self.strategy, self.bind)

    def _group_by_stage(self, sel: exp.Select, *, use_aliases: bool) -> exp.Select:
        """Emit GROUP BY from the plan's ``Aggregate`` node.

        ``plan.aggregate is None`` is the row-listing case (no
        GROUP BY).  Otherwise, group by every projected
        ``kind="dimension"`` ColumnRef, then by the time bucket
        when the plan carries a ``kind="time"`` ColumnRef.
        ``group_by_alias`` controls whether GROUP BY references
        the SELECT alias or repeats the resolved expression.

        Source: ``self.plan.aggregate`` — the plan is the single
        source of truth for the aggregation shape.
        """
        aggregate = self.plan.aggregate
        if aggregate is None:
            return sel

        # Group by the SELECT alias when configured.  The plan's
        # ``Project.columns`` is in the same order the SELECT list
        # was emitted, so a parallel walk over the dim columns
        # matches the SELECT list.
        dim_idx = 0
        for col in self.plan.project.columns:
            if col.kind == "dimension":
                assert isinstance(col.field, Dimension)
                if (
                    use_aliases
                    and col.input_ref is None
                    and col.alias == self.dim_col_names[dim_idx]
                    and not self.field_is_masked(col.field)
                ):
                    sel = sel.group_by(exp.column(self.dim_col_names[dim_idx]), copy=False)
                else:
                    # View labels can shadow source names. Repeat the raw
                    # expression, disambiguating only literal ordinal keys.
                    sel = sel.group_by(
                        grouping_coordinate(
                            self.strategy,
                            dim_idx + 1,
                            self.dimension_expr(col.cube, col.field),
                        ),
                        copy=False,
                    )
                dim_idx += 1

        if aggregate.time is not None and self.time_col_name is not None:
            assert self.plan.time_window is not None
            granularity = self.plan.time_window.granularity
            assert granularity is not None
            if use_aliases:
                sel = sel.group_by(exp.column(self.time_col_name), copy=False)
            else:
                # Find the time-dim field for the trunc source.
                td = next(
                    (
                        c.field
                        for c in self.plan.project.columns
                        if c.kind == "time" and c.field is not None
                    ),
                    None,
                )
                if td is not None:
                    assert isinstance(td, TimeDimension)
                    sel = sel.group_by(
                        self._time_bucket_expr(aggregate.time.cube, td, granularity),
                        copy=False,
                    )
        return sel

    def emit(self) -> CompiledQuery:
        """Dispatch to the symmetric, compare, or simple emission helper,
        then attach any soft compile-path warnings (W3/ktx-C4)."""
        if self.plan.symmetric is not None:
            compiled = _emit_symmetric_query(self)
        elif self.q.compare is not None:
            compiled = _emit_compare_query(self)
        else:
            compiled = _emit_simple_query(self)
        warnings = self._compile_warnings()
        result = _dc_replace(compiled, warnings=warnings) if warnings else compiled
        requirements = tuple(
            _dc_replace(
                requirement,
                logical_type=self._logical_binding_types.get(requirement.name),
            )
            for requirement in final_binding_requirements(result.sql, result.dialect, result.params)
        )
        params = {
            item.name: result.params[item.name]
            for item in requirements
            if item.name in result.params
        }
        return _dc_replace(
            result,
            version=COMPILED_QUERY_VERSION,
            analysis=build_analysis(
                self.q,
                self.plan,
                self.analysis_fields,
                self.catalog_context,
                viewer_roles=frozenset(self.viewer.roles) if self.viewer else frozenset(),
                effective_scope_refs=tuple(sorted(self.effective_scope_refs)),
                evaluated_scopes=tuple(sorted(self.evaluated_scopes)),
                applied_rollup=result.applied_rollup,
                physical_sources_hit=result.physical_sources_hit,
                _resolved_output_order=self.resolved_output_order,
                _resolved_rank_outputs=self.resolved_rank_outputs,
                _resolved_having_outputs=self.resolved_having_outputs,
                _resolved_project_aliases={
                    _projection_identity(col): col.alias for col in self.plan.project.columns
                },
                scope_coverage=(
                    "not_established"
                    if self.viewer is not None
                    and any(
                        cube.scope and cube.scope not in self.evaluated_scopes
                        for cube in self.touched
                    )
                    else "complete"
                ),
            ),
            params=params,
            binding_requirements=requirements,
            diagnostics=(*result.diagnostics, *self.diagnostics),
        )

    def _compile_warnings(self) -> tuple[str, ...]:
        """Human-readable advisories built from the plan's join diagnostics.

        Two callers today: an ambiguous join route (the catalog offers two
        equal-cost paths and the compiler tie-broke), and a fan-out join
        that survived :func:`_check_fan_out` (no additive measure is
        endangered *now*, but the join multiplies rows). Symmetric-aggregation
        plans emit fan-safe SQL by design, so their fan-out is suppressed."""
        warnings: list[str] = []
        symmetric = self.plan.symmetric is not None
        root = self.plan.root.name
        for diag in self.plan.join_diagnostics:
            if diag.is_ambiguous:
                warnings.append(
                    f"Ambiguous join path to {diag.target!r}: two or more equal-cost "
                    f"join routes connect it to {root!r}, and the compiler picked one "
                    f"by a deterministic tie-break. Declare an explicit join or drop "
                    f"the redundant edge so the route is a modelled decision."
                )
            if diag.has_one_to_many and not symmetric:
                warnings.append(
                    f"Join to {diag.target!r} fans out {root!r}'s rows (a one-to-many "
                    f"traversal). No additive measure is endangered in this query, but "
                    f"a SUM/COUNT added later would over-count across it — pre-aggregate "
                    f"{diag.target!r} to the join grain first."
                )
        return tuple(warnings)


# Synthetic compare-mode output refs: ``compare.<measure>.<facet>``
# where ``facet`` is one of ``current`` / ``prior`` / ``delta`` /
# ``pct_change``. Rewrites to the existing ``<col>_<facet>`` outer
# column. Lets ``order`` / ``having`` reference compare-mode
# derivatives without the caller having to know the column-aliasing
# convention. F3 in the gap analysis.
_COMPARE_FACETS: tuple[str, ...] = ("current", "prior", "delta", "pct_change")


def _resolve_compare_outer_ref(
    ref: str,
    outer_columns: list[str],
    measure_col_names: list[str],
    *,
    what: str,
    measure_aliases: dict[str, str] | None = None,
    dimension_refs: dict[str, set[str]] | None = None,
    dimension_aliases: dict[str, str] | None = None,
) -> str:
    """Resolve canonical or aliased compare output references."""
    if dimension_aliases is not None and ref in dimension_aliases:
        return dimension_aliases[ref]
    if ref in outer_columns:
        return ref
    candidates = dimension_refs.get(ref) if dimension_refs is not None else None
    if candidates:
        if len(candidates) == 1:
            return next(iter(candidates))
        raise CompileError(
            f"{what} {ref!r}: ambiguous comparison dimension reference. "
            f"Use a qualified field or an output alias from {sorted(candidates)}."
        )
    if ref.startswith("compare.") and ref.count(".") == 2:
        _, measure_name, facet = ref.split(".", 2)
        if facet not in _COMPARE_FACETS:
            raise CompileError(
                f"{what} {ref!r}: unknown compare facet {facet!r}. "
                f"Supported: {', '.join(_COMPARE_FACETS)}."
            )
        aliases = measure_aliases or {}
        if (
            measure_name not in measure_col_names
            and measure_name not in aliases
            and measure_name not in aliases.values()
        ):
            raise CompileError(
                f"{what} {ref!r}: measure {measure_name!r} is not in this "
                f"query's measures. Add it to ``measures`` or pick from "
                f"{measure_col_names}."
            )
        return f"{aliases.get(measure_name, measure_name)}_{facet}"
    raise CompileError(
        f"{what} {ref!r}: in compare mode, references must be an outer "
        f"output column (e.g. {measure_col_names[0]}_delta) or the "
        f"synthetic compare.<measure>.<facet> form. Got {ref!r}."
    )


def _emit_compare_query(env: _CompileEnv) -> CompiledQuery:
    """Match period populations privately, then expose Project-owned outputs."""
    q = env.q
    assert env.plan.compare is not None

    # Project is authoritative for declaration, role, physical expression and
    # public alias. Every period column also gets an independent private name.
    used_names = {
        *env.selected_declaration_columns.values(),
        *(projection.alias for projection in env.plan.project.columns),
    }
    private_columns = tuple(
        _unique_sql_alias(f"_semql_compare_column_{index}", used_names)
        for index, _projection in enumerate(env.plan.project.columns)
    )
    coordinates: dict[tuple[str, str, str], tuple[ColumnRef, str]] = {}
    dimension_coordinates: list[tuple[ColumnRef, str]] = []
    measure_coordinates: list[tuple[ColumnRef, str]] = []
    time_coordinate: tuple[ColumnRef, str] | None = None
    for projection, private_name in zip(env.plan.project.columns, private_columns, strict=True):
        identity = _projection_identity(projection)
        if identity in coordinates:
            raise CompileError(
                f"Duplicate semantic projection for {projection.cube.name}.{projection.field_name}."
            )
        binding = (projection, private_name)
        coordinates[identity] = binding
        if isinstance(projection.field, Dimension):
            dimension_coordinates.append(binding)
        elif isinstance(projection.field, Measure):
            # Catalog-computed measures still have the measure declaration role.
            # Synthetic inline expressions have no catalog field and stay out.
            measure_coordinates.append(binding)
        elif projection.kind == "time":
            time_coordinate = binding

    current_inner = env.build_inner(
        env.effective_time_range(env.plan.compare.current_range), private_columns=private_columns
    )
    prior_inner = env.build_inner(
        env.effective_time_range(env.plan.compare.prior_range), private_columns=private_columns
    )
    outer = exp.Select().with_("current", current_inner, copy=False)
    outer = outer.with_("prior", prior_inner, copy=False)

    # Input names are accepted spellings, not physical coordinates. Resolve
    # every spelling through its canonical declaration and role; Aggregate
    # ordering and colliding view labels cannot change its Project binding.
    dimension_refs: dict[str, set[str]] = {}
    measure_refs: dict[str, set[str]] = {}
    resolved_inputs: Iterable[tuple[str, tuple[Cube, Dimension | Measure]]] = chain(
        zip(q.dimensions, env.dim_fields, strict=True),
        zip(q.measures, env.measure_fields, strict=True),
    )
    for requested, pair in resolved_inputs:
        declaration_cube, declaration = env.resolved_fields.view_declarations.get(requested, pair)
        identity = (declaration_cube.name, declaration.name, declaration.kind)
        coordinate = coordinates.get(identity)
        if coordinate is None:
            raise CompileError(
                f"Selected declaration {declaration_cube.name}.{declaration.name} "
                "does not match Project. Recompile the original query."
            )
        projection = coordinate[0]
        refs = {
            requested,
            f"{declaration_cube.name}.{declaration.name}",
            declaration.name,
            pair[1].name,
            env.selected_declaration_columns[identity],
            projection.alias,
        }
        if isinstance(declaration, Dimension):
            for synonym in declaration.aliases:
                if field_reference_matches(synonym, declaration_cube, declaration):
                    refs.update((synonym, f"{declaration_cube.name}.{synonym}"))
            target_refs = dimension_refs
        else:
            target_refs = measure_refs
        for ref in refs:
            target_refs.setdefault(ref, set()).add(projection.alias)

    measure_aliases = {
        ref: next(iter(candidates))
        for ref, candidates in measure_refs.items()
        if len(candidates) == 1
    }
    dimension_aliases: dict[str, str] = {}
    for alias, identity in env.explicit_alias_declarations.items():
        projection = coordinates[identity][0]
        if isinstance(projection.field, Dimension):
            dimension_aliases[alias] = projection.alias
            measure_aliases.pop(alias, None)
        else:
            measure_aliases[alias] = projection.alias
            dimension_refs.pop(alias, None)
    measure_col_names = [projection.alias for projection, _key in measure_coordinates]

    outer_columns: list[str] = []
    cm: list[ColumnMeta] = []
    join_keys: list[tuple[str, str]] = []
    for projection, private_name in dimension_coordinates:
        dimension = projection.field
        assert isinstance(dimension, Dimension)
        coordinate_expr = exp.Anonymous(
            this="COALESCE",
            expressions=[
                exp.column(private_name, table="current"),
                exp.column(private_name, table="prior"),
            ],
        )
        outer = outer.select(
            exp.alias_(
                env.masked_field_expr(dimension, coordinate_expr, projection.alias),
                projection.alias,
                copy=False,
            ),
            copy=False,
        )
        outer_columns.append(projection.alias)
        join_keys.append((private_name, dimension.type))
        # Keep the existing default presentation label, but bind its policy and
        # final coordinate to this exact Project declaration, not a name lookup.
        label = env.selected_declaration_columns[_projection_identity(projection)]
        meta = _build_column_meta(
            [label],
            [(projection.cube, dimension)],
            [label],
            [],
            [],
            None,
            None,
            is_compare=False,
        )[0]
        meta.name = projection.alias
        meta.masked = env.field_is_masked(dimension)
        cm.append(meta)

    if time_coordinate is not None:
        time_projection, time_key = time_coordinate
        time_field = time_projection.field
        assert isinstance(time_field, TimeDimension)
        outer = outer.select(
            exp.alias_(
                exp.Anonymous(
                    this="COALESCE",
                    expressions=[
                        exp.column(time_key, table="current"),
                        exp.column(time_key, table="prior"),
                    ],
                ),
                time_projection.alias,
                copy=False,
            ),
            copy=False,
        )
        outer_columns.append(time_projection.alias)
        join_keys.append((time_key, time_field.type))
        cm.extend(
            _build_column_meta(
                [time_projection.alias],
                [],
                [],
                [],
                [],
                time_field,
                time_projection.alias,
                is_compare=False,
            )
        )

    for projection, private_name in measure_coordinates:
        measure = projection.field
        assert isinstance(measure, Measure)
        cur_ref = exp.column(private_name, table="current")
        pri_ref = exp.column(private_name, table="prior")
        output_name = projection.alias
        cur_col = f"{output_name}_current"
        pri_col = f"{output_name}_prior"
        delta_col = f"{output_name}_delta"
        pct_col = f"{output_name}_pct_change"
        outer = outer.select(
            exp.alias_(
                env.masked_field_expr(measure, cur_ref.copy(), cur_col), cur_col, copy=False
            ),
            copy=False,
        )
        outer = outer.select(
            exp.alias_(
                env.masked_field_expr(measure, pri_ref.copy(), pri_col), pri_col, copy=False
            ),
            copy=False,
        )

        coalesced_cur = exp.Anonymous(
            this="COALESCE", expressions=[cur_ref.copy(), exp.Literal.number(0)]
        )
        coalesced_pri = exp.Anonymous(
            this="COALESCE", expressions=[pri_ref.copy(), exp.Literal.number(0)]
        )
        outer = outer.select(
            exp.alias_(
                env.masked_field_expr(
                    measure, exp.Sub(this=coalesced_cur, expression=coalesced_pri), delta_col
                ),
                delta_col,
                copy=False,
            ),
            copy=False,
        )
        # Missing operands remain NULL for percentage change. Explicit
        # parentheses preserve subtraction precedence before scaling.
        pct_expr = exp.Case(
            ifs=[
                exp.If(
                    this=exp.GT(this=pri_ref.copy(), expression=exp.Literal.number(0)),
                    true=exp.Div(
                        this=exp.Mul(
                            this=exp.Paren(
                                this=exp.Sub(
                                    this=cur_ref.copy(),
                                    expression=pri_ref.copy(),
                                )
                            ),
                            expression=exp.Literal.number(100.0),
                        ),
                        expression=pri_ref.copy(),
                    ),
                )
            ],
            default=exp.Null(),
        )
        outer = outer.select(
            exp.alias_(env.masked_field_expr(measure, pct_expr, pct_col), pct_col, copy=False),
            copy=False,
        )
        facet_columns = [cur_col, pri_col, delta_col, pct_col]
        outer_columns.extend(facet_columns)

        label = env.selected_declaration_columns[_projection_identity(projection)]
        facet_meta = _build_column_meta(
            [f"{label}_{facet}" for facet in _COMPARE_FACETS],
            [],
            [],
            [(projection.cube, measure)],
            [label],
            None,
            None,
            is_compare=True,
        )
        for meta, output_column in zip(facet_meta, facet_columns, strict=True):
            meta.name = output_column
            meta.masked = env.field_is_masked(measure)
        cm.extend(facet_meta)

    seen_columns: set[str] = set()
    for name in outer_columns:
        if name in seen_columns:
            raise CompileError(
                f"Comparison output column {name!r} is duplicated. "
                "Choose distinct dimension aliases and measure aliases, including "
                "their generated _current, _prior, _delta and _pct_change columns."
            )
        seen_columns.add(name)

    outer = outer.from_(exp.to_table("current"), copy=False)
    if join_keys:
        on_expr: exp.Expression | None = None
        for key, value_type in join_keys:
            eq = env.strategy.emit_null_safe_eq(
                exp.column(key, table="current"),
                exp.column(key, table="prior"),
                value_type,
            )
            on_expr = (
                eq if on_expr is None else cast(exp.Expression, exp.and_(on_expr, eq, copy=False))
            )
        outer = outer.join(exp.to_table("prior"), on=on_expr, join_type="full outer", copy=False)
    else:
        outer = outer.join(
            exp.to_table("prior"),
            on=exp.Boolean(this=True),
            join_type="full outer",
            copy=False,
        )

    # Only completed public outputs cross this boundary; private keys cannot
    # become a metric or escape through SELECT * in the clause wrapper.
    outer = (
        exp.Select()
        .select("*", copy=False)
        .from_(
            exp.Subquery(
                this=outer,
                alias=exp.TableAlias(this=exp.to_identifier("compared")),
            ),
            copy=False,
        )
    )
    env.resolved_having_outputs = {}
    for hf in q.having:
        output_column = _resolve_compare_outer_ref(
            hf.dimension,
            outer_columns,
            measure_col_names,
            what="HAVING",
            measure_aliases=measure_aliases,
        )
        env.resolved_having_outputs[hf.dimension] = output_column
        outer = outer.where(
            _filter_node(
                hf,
                exp.column(output_column, table="compared"),
                "number",
                env.strategy,
                env.bind,
            ),
            copy=False,
        )

    resolved_order: list[tuple[str, str]] = []
    for ref, direction in env.plan.order.keys:
        output_column = _resolve_compare_outer_ref(
            ref,
            outer_columns,
            measure_col_names,
            what="ORDER BY",
            measure_aliases=measure_aliases,
            dimension_refs=dimension_refs,
            dimension_aliases=dimension_aliases,
        )
        resolved_order.append((output_column, direction))
        outer = outer.order_by(
            exp.Ordered(
                this=exp.column(output_column, table="compared"),
                desc=(direction == "desc"),
            ),
            copy=False,
        )
    env.resolved_output_order = tuple(resolved_order)
    if env.plan.limit.limit is not None:
        outer = outer.limit(int(env.plan.limit.limit), copy=False)
    if env.plan.limit.offset is not None and env.plan.limit.offset > 0:
        outer = outer.offset(int(env.plan.limit.offset), copy=False)
    outer = _apply_with_clause(
        outer, _collect_hoisted_ctes(env.touched, env.resolve_in_ctx), env.dialect
    )
    sql = outer.sql(dialect=env.sqlglot_dialect, pretty=False, normalize_functions=False)
    return CompiledQuery(
        dialect=env.dialect,
        sql=sql,
        params=env.params,
        columns=outer_columns,
        column_meta=cm,
        touched_cube_names=[cube.name for cube in env.touched],
        derived_sources=_collect_derived_sources(env.touched, env.resolve_in_ctx),
        applied_rollup=env.applied_rollup,
        physical_sources_hit=env.all_matched_physical_source_names(),
    )


def _coalesce_keys(aliases: list[str], key_col: str) -> exp.Expression:
    """``COALESCE(a.key, b.key, ...)`` over fact-subquery aliases, or the
    bare column for a single alias (no COALESCE needed)."""
    cols = [exp.column(key_col, table=a) for a in aliases]
    if len(cols) == 1:
        return cols[0]
    return exp.Anonymous(this="COALESCE", expressions=cols)


# Uniform conformed-key column name inside every fact subquery, so the
# FULL OUTER JOINs reference one stable name regardless of each fact's
# physical key column.
_SYM_KEY = "__semql_conformed_key"


def _unique_sql_alias(base: str, used: set[str]) -> str:
    alias = base
    suffix = 1
    while alias in used:
        alias = f"{base}_{suffix}"
        suffix += 1
    used.add(alias)
    return alias


def _apply_partition_rank(
    aggregate: exp.Select,
    *,
    columns: Sequence[str],
    window_columns: Sequence[str],
    partition_by: Sequence[str],
    order_by: Sequence[exp.Ordered],
    rank_alias: str,
    count: exp.Expression,
    include_ties: bool,
) -> exp.Select:
    """Rank completed grouped output, retaining hidden order keys only in its source."""
    aggregate_source = exp.Subquery(
        this=aggregate,
        alias=exp.TableAlias(this=exp.to_identifier("_semql_rank_input")),
    )
    window = exp.Window(
        this=exp.Rank() if include_ties else exp.RowNumber(),
        partition_by=[exp.column(name, table="_semql_rank_input") for name in partition_by],
        order=exp.Order(expressions=order_by),
    )
    ranked = exp.Select().from_(aggregate_source, copy=False)
    for name in window_columns:
        ranked = ranked.select(exp.column(name, table="_semql_rank_input"), copy=False)
    ranked = ranked.select(exp.alias_(window, rank_alias, copy=False), copy=False)
    source = exp.Subquery(
        this=ranked,
        alias=exp.TableAlias(this=exp.to_identifier("_semql_ranked")),
    )
    result = exp.Select().from_(source, copy=False)
    for name in columns:
        result = result.select(exp.column(name, table="_semql_ranked"), copy=False)
    return result.where(
        exp.LTE(
            this=exp.column(rank_alias, table="_semql_ranked"),
            expression=count,
        ),
        copy=False,
    )


def _emit_symmetric_query(env: _CompileEnv) -> CompiledQuery:
    """Emit fan-safe multi-fact symmetric aggregation.

    Each fact cube is pre-aggregated to the conformed-dimension grain in
    its own subquery (``GROUP BY`` the conformed key). The subqueries are
    FULL OUTER JOINed on that key and the bridge cube is joined on
    ``bridge_key = COALESCE(fact keys)`` — so two facts sharing an
    identity are counted independently instead of cross-multiplied (the
    chasm trap). Fact-cube filters land inside the owning subquery (they
    must constrain rows *before* aggregation); bridge-cube filters land
    on the outer query. The joined partials are SUMmed at the requested
    bridge grain (a single global group when no dimensions are selected),
    then output masks and tail operations are applied. Missing fact
    partials stay NULL, including COUNT. ``sum`` / ``count`` only — the
    detector refuses every other shape."""
    sym = env.plan.symmetric
    assert sym is not None

    # Route filters by owning cube: bridge → outer WHERE, fact → its
    # subquery. (The detector guarantees every filter cube is the bridge
    # or a fact, and that there is no where-tree.)
    fact_filters: dict[str, list[tuple[Filter, Dimension | Measure | TimeDimension | Segment]]] = {}
    bridge_filters: list[tuple[Filter, Dimension | Measure | TimeDimension | Segment]] = []
    for f, cube, fld in env.filter_resolutions:
        if cube.name == sym.bridge.name:
            bridge_filters.append((f, fld))
        else:
            fact_filters.setdefault(cube.name, []).append((f, fld))

    # Output measures grouped by fact cube, preserving env's column order
    # and collision-prefixed names (``orders_count`` / ``reviews_count``).
    measures_by_fact: dict[str, list[tuple[Measure, str]]] = {}
    for (cube, m), col in zip(env.measure_fields, env.measure_col_names, strict=True):
        measures_by_fact.setdefault(cube.name, []).append((m, col))

    # One pre-aggregating subquery per fact.
    fact_aliases: dict[str, str] = {}
    fact_selects: list[tuple[str, exp.Select]] = []
    for idx, fa in enumerate(sym.facts):
        cube = fa.cube
        alias = f"_f{idx}"
        fact_aliases[cube.name] = alias
        sub = exp.Select()
        src = env.wrap_for_tenancy(
            cube, env.strategy.emit_source(cube, env.visible_catalog, env.resolve_in_ctx)
        )
        sub = sub.from_(src, copy=False)
        sub = sub.select(exp.alias_(env.parse(fa.key_sql), _SYM_KEY, copy=False), copy=False)
        for m, col in measures_by_fact.get(cube.name, []):
            # A masked output needs population keys, not protected measure
            # inputs. Its constant is projected only after final grouping.
            if not env.field_is_masked(m):
                sub = sub.select(
                    exp.alias_(env.build_measure_expr(cube, m), col, copy=False), copy=False
                )
        where_terms: list[exp.Expression] = []
        if cube.base_predicate and cube.dialect is not Dialect.META:
            where_terms.append(env.parse(cube.base_predicate))
        for f, fld in fact_filters.get(cube.name, []):
            where_terms.append(env.filter_term(f, fld))
        if where_terms:
            sub = sub.where(*where_terms, copy=False)
        sub = sub.group_by(grouping_coordinate(env.strategy, 1, env.parse(fa.key_sql)), copy=False)
        fact_selects.append((alias, sub))

    # Outer: FROM f0 FULL OUTER JOIN f1 ON f1.key = COALESCE(prior keys) ...
    outer = exp.Select()
    first_alias, first_sel = fact_selects[0]
    outer = outer.from_(
        exp.Subquery(this=first_sel, alias=exp.TableAlias(this=exp.to_identifier(first_alias))),
        copy=False,
    )
    prior_aliases = [first_alias]
    for alias, sel in fact_selects[1:]:
        outer = outer.join(
            exp.Subquery(this=sel, alias=exp.TableAlias(this=exp.to_identifier(alias))),
            on=exp.EQ(
                this=exp.column(_SYM_KEY, table=alias),
                expression=_coalesce_keys(prior_aliases, _SYM_KEY),
            ),
            join_type="full outer",
            copy=False,
        )
        prior_aliases.append(alias)

    # Join the bridge on bridge_key = COALESCE(all fact keys).
    bridge_src = env.wrap_for_tenancy(
        sym.bridge, env.strategy.emit_source(sym.bridge, env.visible_catalog, env.resolve_in_ctx)
    )
    outer = outer.join(
        bridge_src,
        on=exp.EQ(
            this=env.parse(sym.bridge_key_sql),
            expression=_coalesce_keys([a for a, _ in fact_selects], _SYM_KEY),
        ),
        join_type="inner",
        copy=False,
    )

    # Project the admitted identity rows before grouping. Qualified coordinates
    # in this relation cannot collide with source names or turn a literal
    # bridge dimension (e.g. 0) into a GROUP BY select-list ordinal.
    canonical_columns = [*env.dim_col_names, *env.measure_col_names]
    columns = [env.alias_map.get(col, col) for col in canonical_columns]
    if not columns:
        raise CompileError("Compiled query has no SELECT projections.")
    for (_cube, d), col in zip(env.dim_fields, env.dim_col_names, strict=True):
        outer = outer.select(exp.alias_(env.parse(d.sql), col, copy=False), copy=False)
    visible_measures = 0
    for (cube, m), col in zip(env.measure_fields, env.measure_col_names, strict=True):
        if env.field_is_masked(m):
            continue
        visible_measures += 1
        outer = outer.select(
            exp.alias_(exp.column(col, table=fact_aliases[cube.name]), col, copy=False),
            copy=False,
        )
    if not env.dim_fields and not visible_measures:
        # A population witness needs no protected metric input.
        outer = outer.select(exp.alias_(exp.Literal.number(1), "_semql_population"), copy=False)

    # Bridge-cube predicates → outer WHERE.
    outer_where: list[exp.Expression] = []
    if sym.bridge.base_predicate and sym.bridge.dialect is not Dialect.META:
        outer_where.append(env.parse(sym.bridge.base_predicate))
    for f, fld in bridge_filters:
        outer_where.append(env.filter_term(f, fld))
    if outer_where:
        outer = outer.where(*outer_where, copy=False)

    input_alias = "_semql_symmetric_input"
    admitted = outer
    outer = exp.Select().from_(
        exp.Subquery(this=admitted, alias=exp.TableAlias(this=exp.to_identifier(input_alias))),
        copy=False,
    )
    # Identity is an intermediate grain, not necessarily the requested grain.
    # SUM preserves absent/all-NULL partials, including missing fact COUNTs.
    for position, col in enumerate(env.dim_col_names, start=1):
        coordinate = exp.column(col, table=input_alias)
        outer = outer.select(exp.alias_(coordinate, col, copy=False), copy=False)
        outer = outer.group_by(
            grouping_coordinate(env.strategy, position, coordinate.copy()), copy=False
        )
    for (_cube, m), col in zip(env.measure_fields, env.measure_col_names, strict=True):
        if not env.field_is_masked(m):
            outer = outer.select(
                exp.alias_(exp.Sum(this=exp.column(col, table=input_alias)), col, copy=False),
                copy=False,
            )
    if not env.dim_fields and not visible_measures:
        # All-masked global queries still aggregate to one row on empty input.
        outer = outer.select(
            exp.alias_(exp.Count(this=exp.Star()), "_semql_population", copy=False), copy=False
        )

    grouped_alias = "_semql_symmetric_grouped"
    grouped = outer
    outer = exp.Select().from_(
        exp.Subquery(this=grouped, alias=exp.TableAlias(this=exp.to_identifier(grouped_alias))),
        copy=False,
    )
    output_fields: Iterable[tuple[Cube, Dimension | Measure]] = chain(
        env.dim_fields, env.measure_fields
    )
    for (_cube, field), col in zip(output_fields, canonical_columns, strict=True):
        output = env.alias_map.get(col, col)
        value = env.masked_field_expr(field, exp.column(col, table=grouped_alias), col)
        outer = outer.select(exp.alias_(value, output, copy=False), copy=False)

    if env.q.rank is not None:
        rank = env.q.rank

        def resolve_rank_name(ref: str) -> str:
            name = env.output_coordinate(ref)
            if name not in columns:
                raise CompileError(
                    f"Ranking reference {ref!r} must name a selected grouped output."
                )
            return name

        partition_names = [resolve_rank_name(ref) for ref in rank.partition_by]
        grouping_names = {env.alias_map.get(col, col) for col in env.dim_col_names}
        for ref, name in zip(rank.partition_by, partition_names, strict=True):
            if name not in grouping_names:
                raise CompileError(f"Ranking partition {ref!r} must be a grouping key.")
        ranked_names = {
            resolve_rank_name(ref)
            for ref in [*rank.partition_by, *(order.field for order in rank.order_by)]
        }
        ranked_fields: Iterable[tuple[Cube, Measure | Dimension]] = chain(
            env.dim_fields, env.measure_fields
        )
        for (cube, field), col in zip(ranked_fields, canonical_columns, strict=True):
            if env.alias_map.get(col, col) in ranked_names and env.field_is_masked(field):
                raise CompileError(
                    f"Ranking on masked field {cube.name}.{field.name!r} is not allowed."
                )
        order_specs = [
            (resolve_rank_name(item.field), item.direction, item.nulls) for item in rank.order_by
        ]
        explicit_names = [name for name, _direction, _nulls in order_specs]
        if len(set(explicit_names)) != len(explicit_names):
            raise CompileError("Ranking order must not repeat the same selected output.")
        if rank.ties == "exact":
            partition_set = set(partition_names)
            tie_refs: list[tuple[str, str, Dimension]] = []
            for ref, pair, col in zip(
                env.q.dimensions, env.dim_fields, env.dim_col_names, strict=True
            ):
                output = env.alias_map.get(col, col)
                if output in partition_set:
                    continue
                declaration_cube, declaration = env.resolved_fields.view_declarations.get(ref, pair)
                tie_refs.append((f"{declaration_cube.name}.{declaration.name}", output, pair[1]))
            tie_refs.sort(key=lambda item: item[0])
            for ref, _col, field in tie_refs:
                if env.field_is_masked(field):
                    raise CompileError(
                        f"Ranking on masked tie-breaker field {ref!r} is not allowed."
                    )
            order_specs.extend((col, "asc", "last") for _, col, _field in tie_refs)
        ranked_order = [
            exp.Ordered(
                this=exp.column(name, table="_semql_rank_input"),
                desc=direction == "desc",
                nulls_first=nulls == "first",
            )
            for name, direction, nulls in order_specs
        ]
        env.resolved_rank_outputs = {
            ref: resolve_rank_name(ref)
            for ref in [*rank.partition_by, *(item.field for item in rank.order_by)]
        }
        rank_alias = _unique_sql_alias("_semql_partition_rank", set(columns))
        outer = _apply_partition_rank(
            outer,
            columns=columns,
            window_columns=columns,
            partition_by=partition_names,
            order_by=ranked_order,
            rank_alias=rank_alias,
            count=env.bind(rank.count, "number"),
            include_ties=rank.ties == "include",
        )
    # ORDER BY references an output column (the detector forbids the
    # shapes that would need an unprojected expression).
    resolved_order: list[tuple[str, str]] = []
    for ref, direction in env.plan.order.keys:
        target = env.output_coordinate(ref)
        if target not in columns:
            raise CompileError(
                f"ORDER BY {ref!r}: in a multi-fact symmetric-aggregation "
                f"query, order keys must reference an output column "
                f"({columns})."
            )
        resolved_order.append((target, direction))
        outer = outer.order_by(
            exp.Ordered(this=exp.column(target), desc=(direction == "desc")), copy=False
        )
    env.resolved_output_order = tuple(resolved_order)

    if env.plan.limit.limit is not None:
        outer = outer.limit(int(env.plan.limit.limit), copy=False)
    if env.plan.limit.offset is not None and env.plan.limit.offset > 0:
        outer = outer.offset(int(env.plan.limit.offset), copy=False)

    outer = _apply_with_clause(
        outer, _collect_hoisted_ctes(env.touched, env.resolve_in_ctx), env.dialect
    )
    sql = outer.sql(dialect=env.sqlglot_dialect, pretty=False, normalize_functions=False)
    cm = _build_column_meta(
        canonical_columns,
        env.dim_fields,
        env.dim_col_names,
        env.measure_fields,
        env.measure_col_names,
        None,
        None,
        is_compare=False,
    )
    cm = _apply_mask_metadata(cm, env)
    for meta, output_name in zip(cm, columns, strict=True):
        meta.name = output_name
    return CompiledQuery(
        dialect=env.dialect,
        sql=sql,
        params=env.params,
        columns=columns,
        column_meta=cm,
        touched_cube_names=[c.name for c in env.touched],
        derived_sources=_collect_derived_sources(env.touched, env.resolve_in_ctx),
        applied_rollup=env.applied_rollup,
        physical_sources_hit=env.all_matched_physical_source_names(),
    )


def _emit_simple_query(env: _CompileEnv) -> CompiledQuery:
    """Compose the single-SELECT (non-compare) output.

    Builds the inner aggregating SELECT via ``env.build_inner``,
    applies ``HAVING`` against a measure alias map, optionally wraps
    in a time-spine LEFT JOIN for ``fill_nulls_with``, then layers
    ``ORDER BY`` / ``LIMIT`` / ``OFFSET`` / hoisted CTEs.
    """
    q = env.q
    dim_col_names = env.dim_col_names
    measure_col_names = env.measure_col_names
    time_col_name = env.time_col_name

    assert env.plan.time_window is None or env.time_dim is not None
    time_range_for_query: tuple[str, str] | None = (
        env.effective_time_range(env.plan.time_window.range)
        if env.plan.time_window is not None
        else None
    )
    select_node = env.build_inner(time_range_for_query or ("", ""))

    columns: list[str] = list(dim_col_names)
    if env.has_time_breakdown and time_col_name is not None:
        columns.append(time_col_name)
    columns.extend(measure_col_names)
    # Substitute alias keys for original column names in the
    # output column list. order_by / having also use the alias key
    # because the user wrote it that way — the SQL was already
    # rendered with the alias key in projection.
    if env.alias_map:
        columns = [env.alias_map.get(c, c) for c in columns]

    if not columns:
        raise CompileError("Compiled query has no SELECT projections.")

    # Map every measure ref (bare and qualified) to its agg expression so
    # HAVING / ORDER BY can address them without re-resolving.
    measure_alias_map: dict[str, tuple[exp.Expression, str]] = {}
    measures_by_column: dict[str, tuple[exp.Expression, str]] = {}
    for (cube_owner, m), col_name in zip(env.measure_fields, measure_col_names, strict=True):
        binding = (
            env.projected_measure_expr(cube_owner, m, col_name),
            env.alias_map.get(col_name, col_name),
        )
        measures_by_column[col_name] = binding
        for ref in (m.name, col_name, binding[1]):
            measure_alias_map[ref] = binding
    for ref, col_name in env.selected_output_columns.items():
        selected_binding = measures_by_column.get(col_name)
        if selected_binding is not None:
            measure_alias_map[ref] = selected_binding
    for ref, col_name in env.explicit_alias_columns.items():
        selected_binding = measures_by_column.get(col_name)
        if selected_binding is not None:
            measure_alias_map[ref] = selected_binding
        else:
            # An explicit dimension alias can shadow a measure reference.
            # HAVING must not silently reinterpret it as that measure.
            measure_alias_map.pop(ref, None)

    # Inline derived measures — ad-hoc ratios / sums / diffs composed
    # at query time over existing catalog measures. Each gets a fresh
    # SELECT projection + an alias-map entry so order / having can
    # address them by the derived measure's ``name``.
    for ir in q.derived_measures:
        node = _build_inline_derived_expr(ir, env, columns)
        select_node = select_node.select(exp.alias_(node, ir.name, copy=False), copy=False)
        columns.append(ir.name)
        measure_alias_map[ir.name] = (node, ir.name)

    env.resolved_having_outputs = {}
    for hf in q.having:
        if hf.dimension.startswith("compare."):
            raise CompileError(
                f"HAVING {hf.dimension!r}: ``compare.<measure>.<facet>`` "
                "references are only valid when the query sets "
                "``compare=CompareWindow(...)``."
            )
        lookup_name = hf.dimension
        having_binding = measure_alias_map.get(lookup_name)
        if having_binding is None:
            raise CompileError(
                f"HAVING references {hf.dimension!r}, which is not a measure in this query."
            )
        target_expression, target_column = having_binding
        env.resolved_having_outputs[hf.dimension] = target_column
        target_node = exp.column(target_column) if env.having_alias else target_expression.copy()
        select_node = select_node.having(
            _filter_node(hf, target_node, "number", env.strategy, env.bind), copy=False
        )

    rank_order_hidden: dict[str, str] = {}
    ranked_output_refs: dict[str, str] = {}
    if q.rank is not None:
        selected = {
            ref: env.alias_map.get(col, col) for ref, col in env.selected_output_columns.items()
        }
        selected.update({item.name: item.name for item in q.derived_measures})
        ranked_output_refs.update(selected)
        window_columns = list(columns)
        used_rank_names = set(window_columns)
        for ref, _direction in env.plan.order.keys:
            if ref in q.aliases or selected.get(ref, ref) in columns:
                continue
            try:
                owner_cube, ordered_field = _resolve_field(ref, env.catalog)
            except CompileError:
                continue
            if isinstance(ordered_field, Measure):
                hidden_name = _unique_sql_alias("_semql_rank_order", used_rank_names)
                select_node = select_node.select(
                    exp.alias_(
                        env.build_measure_expr(owner_cube, ordered_field),
                        hidden_name,
                        copy=False,
                    ),
                    copy=False,
                )
                window_columns.append(hidden_name)
                rank_order_hidden[ref] = hidden_name

        def rank_output(ref: str) -> str:
            name = env.output_coordinate(ref)
            if name not in columns:
                raise CompileError(
                    f"Ranking reference {ref!r} must name a selected grouped output."
                )
            return name

        ranked_output_refs.update(
            {
                ref: env.output_coordinate(ref) if ref in q.aliases else selected.get(ref, ref)
                for ref in (*q.dimensions, *q.measures)
            }
        )

        partition_names = [rank_output(ref) for ref in q.rank.partition_by]
        dim_by_ref: dict[str, Dimension] = {}
        for ref, pair in zip(q.dimensions, env.dim_fields, strict=True):
            declaration_cube, declaration = env.resolved_fields.view_declarations.get(ref, pair)
            dim_by_ref[f"{declaration_cube.name}.{declaration.name}"] = pair[1]
        grouping_refs = set(dim_by_ref)
        if env.has_time_breakdown and env.time_cube is not None and env.time_dim is not None:
            grouping_refs.add(f"{env.time_cube.name}.{env.time_dim.name}")
        grouping_names = {selected[ref] for ref in grouping_refs if ref in selected}
        for ref, output_name in zip(q.rank.partition_by, partition_names, strict=True):
            if output_name not in grouping_names:
                raise CompileError(f"Ranking partition {ref!r} must be a selected grouping key.")
        score_names = [rank_output(order.field) for order in q.rank.order_by]
        if len(set(score_names)) != len(score_names):
            raise CompileError("Ranking order must not repeat the same selected output.")
        ranked_names = set(partition_names) | set(score_names)
        for (cube, field), name in zip(env.dim_fields, env.dim_col_names, strict=True):
            if env.alias_map.get(name, name) in ranked_names and env.field_is_masked(field):
                raise CompileError(
                    f"Ranking on masked field {cube.name}.{field.name!r} is not allowed."
                )
        for (cube, measure), name in zip(env.measure_fields, measure_col_names, strict=True):
            if env.alias_map.get(name, name) in ranked_names and env.field_is_masked(measure):
                raise CompileError(
                    f"Ranking on masked field {cube.name}.{measure.name!r} is not allowed."
                )
        if (
            env.time_cube is not None
            and env.time_dim is not None
            and time_col_name is not None
            and env.alias_map.get(time_col_name, time_col_name) in ranked_names
            and env.field_is_masked(env.time_dim)
        ):
            raise CompileError(
                f"Ranking on masked field {env.time_cube.name}.{env.time_dim.name!r} "
                "is not allowed."
            )
        for derived in q.derived_measures:
            if derived.name not in ranked_names:
                continue
            for operand in derived.operands:
                try:
                    owner, operand_field = _resolve_field(operand, env.catalog)
                    candidates = [(owner, operand_field)]
                except CompileError:
                    if "." in operand:
                        raise
                    candidates = [
                        (cube, field)
                        for cube in env.touched
                        for field in cube.measures
                        if field.name == operand
                    ]
                    if not candidates:
                        continue
                for owner, operand_field in candidates:
                    if (
                        env.viewer is not None
                        and operand_field.required_roles
                        and not any(
                            role in env.viewer.roles for role in operand_field.required_roles
                        )
                    ):
                        raise UnknownIdentifierError(
                            f"Unknown field {operand_field.name!r} on cube {owner.name!r}.",
                            kind="field",
                            name=operand_field.name,
                            cube=owner.name,
                            hint=None,
                        )
                    if isinstance(operand_field, Measure) and env.field_is_masked(operand_field):
                        raise CompileError(
                            f"Ranking on masked derived measure {derived.name!r} is not allowed."
                        )
        if q.rank.ties == "exact":
            group_refs_for_ties = sorted(grouping_refs)
            tie_names: list[str] = []
            for ref in sorted(group_refs_for_ties):
                name = selected[ref]
                if name in partition_names:
                    continue
                tie_field: Dimension | TimeDimension | None = dim_by_ref.get(ref)
                if (
                    tie_field is None
                    and env.time_cube is not None
                    and env.time_dim is not None
                    and ref == f"{env.time_cube.name}.{env.time_dim.name}"
                ):
                    tie_field = env.time_dim
                if tie_field is not None and env.field_is_masked(tie_field):
                    raise CompileError(
                        f"Ranking on masked tie-breaker field {ref!r} is not allowed."
                    )
                tie_names.append(name)
            score_names.extend(name for name in tie_names if name not in score_names)

        explicit = {rank_output(order.field): order for order in q.rank.order_by}
        rank_order = [
            exp.Ordered(
                this=exp.column(name, table="_semql_rank_input"),
                desc=(explicit[name].direction == "desc") if name in explicit else False,
                nulls_first=(explicit[name].nulls == "first") if name in explicit else False,
            )
            for name in score_names
        ]
        env.resolved_rank_outputs = {
            ref: rank_output(ref)
            for ref in [*q.rank.partition_by, *(item.field for item in q.rank.order_by)]
        }
        rank_alias = _unique_sql_alias("_semql_partition_rank", set(window_columns))
        select_node = _apply_partition_rank(
            select_node,
            columns=columns,
            window_columns=window_columns,
            partition_by=partition_names,
            order_by=rank_order,
            rank_alias=rank_alias,
            count=env.bind(q.rank.count, "number"),
            include_ties=q.rank.ties == "include",
        )
    # Time spine — wrap the aggregation in a CTE and LEFT JOIN a
    # spine CTE so every bucket in [start, end) gets a row.
    fill_value: int | None = (
        env.plan.time_window.fill_nulls_with if env.plan.time_window is not None else None
    )
    if fill_value is not None:
        if not env.has_time_breakdown:
            raise CompileError(
                "TimeWindow.fill_nulls_with requires a granularity on the "
                "time_dimension — the spine has nothing to step over otherwise."
            )
        if not env.measure_fields:
            raise CompileError(
                "TimeWindow.fill_nulls_with has no effect without measures — "
                "the COALESCE wraps a measure value, and a query with no "
                "measures has nothing to fill."
            )
        if env.dim_fields:
            raise CompileError(
                "TimeWindow.fill_nulls_with does not yet support non-time "
                "dimensions (Phase B: spine × dimension cartesian fill). "
                "Drop the non-time dimensions or run the query without fill."
            )
        if q.ungrouped:
            raise CompileError(
                "TimeWindow.fill_nulls_with is incompatible with ungrouped=True — "
                "spine fill aggregates by definition."
            )
        assert time_range_for_query is not None
        assert time_col_name is not None
        granularity_val = (
            env.plan.time_window.granularity if env.plan.time_window is not None else None
        )
        assert granularity_val is not None
        assert env.time_cube is not None and env.time_dim is not None
        calendar = env.time_dim.type == "date"
        start_ph = bind_spine_endpoint(
            env.strategy, time_range_for_query[0], env.bind, calendar=calendar
        )
        end_ph = bind_spine_endpoint(
            env.strategy, time_range_for_query[1], env.bind, calendar=calendar
        )
        spine_inner = emit_time_spine(
            env.strategy,
            granularity_val,
            start_ph,
            end_ph,
            time_col_name,
            timezone=None if calendar else env.time_cube.timezone,
            week_start=env.time_cube.week_start,
            calendar=calendar,
        )

        outer = exp.Select()
        outer = outer.with_("agg", select_node, copy=False)
        outer = outer.with_("spine", spine_inner, copy=False)
        outer = outer.select(exp.column(time_col_name, table="spine"), copy=False)
        for (_cube, measure), col_name in zip(env.measure_fields, measure_col_names, strict=True):
            output_name = env.alias_map.get(col_name, col_name)
            filled = exp.Anonymous(
                this="COALESCE",
                expressions=[
                    exp.column(output_name, table="agg"),
                    exp.Literal.number(fill_value),
                ],
            )
            outer = outer.select(
                exp.alias_(
                    env.masked_field_expr(measure, filled, output_name),
                    output_name,
                    copy=False,
                ),
                copy=False,
            )
        for derived in q.derived_measures:
            derived_value: exp.Expression = exp.column(derived.name, table="agg")
            if derived.op != "ratio":
                derived_value = exp.Anonymous(
                    this="COALESCE",
                    expressions=[derived_value, exp.Literal.number(fill_value)],
                )
            outer = outer.select(
                exp.alias_(derived_value, derived.name, copy=False),
                copy=False,
            )
        outer = outer.from_(exp.to_table("spine"), copy=False)
        outer = outer.join(
            exp.to_table("agg"),
            on=exp.EQ(
                this=exp.column(time_col_name, table="spine"),
                expression=exp.column(time_col_name, table="agg"),
            ),
            join_type="left",
            copy=False,
        )
        select_node = outer

    # Qualified ``cube.field`` refs for *selected* fields resolve to their
    # output-column alias — the form the README documents
    # (``measures=["orders.revenue"]``). Without this, a qualified measure
    # ref falls through to the field resolver below and emits the raw inner
    # column (``ORDER BY o.amount``), which a GROUP BY query rejects with a
    # NOT_AN_AGGREGATE-class error on every backend. Only projected fields
    # go in the map; ordering by an *unprojected* ``cube.field`` keeps its
    # resolve-and-emit fallthrough.
    qualified_to_output = {
        ref: env.alias_map.get(col, col) for ref, col in env.selected_output_columns.items()
    }

    for ref, direction in env.plan.order.keys:
        if ref.startswith("compare.") and ref not in q.aliases:
            raise CompileError(
                f"ORDER BY {ref!r}: ``compare.<measure>.<facet>`` "
                "references are only valid when the query sets "
                "``compare=CompareWindow(...)``."
            )
        hidden_order_name = rank_order_hidden.get(ref) if q.rank is not None else None
        order_target: exp.Expression
        if ref in q.aliases:
            # Dereference once to the validated logical target, then bind its
            # actual projected coordinate. Several accepted aliases may target
            # one field; only the last alias is physically emitted.
            order_target = exp.column(
                env.output_coordinate(ref),
                table="_semql_ranked" if q.rank is not None else None,
            )
        elif hidden_order_name is not None:
            order_target = exp.column(hidden_order_name, table="_semql_ranked")
        elif q.rank is not None:
            ranked_name = ranked_output_refs.get(ref)
            if ranked_name is None:
                ranked_name = qualified_to_output.get(ref)
            if ranked_name is None:
                try:
                    ranked_cube, ranked_field = _resolve_field(ref, env.catalog)
                except CompileError:
                    ranked_name = None
                else:
                    ranked_name = ranked_output_refs.get(f"{ranked_cube.name}.{ranked_field.name}")
            if ranked_name is not None:
                order_target = exp.column(ranked_name, table="_semql_ranked")
            elif ref in measure_alias_map or ref in columns:
                order_target = exp.column(ref, table="_semql_ranked")
            else:
                raise CompileError(
                    f"ORDER BY {ref!r}: must reference a selected ranked output "
                    "or an unprojected measure."
                )
        elif ref in qualified_to_output:
            order_target = exp.column(qualified_to_output[ref])
        elif ref in measure_alias_map or ref in columns:
            order_target = exp.column(ref)
        else:
            try:
                owner_cube, fld = _resolve_field(ref, env.catalog)
            except CompileError as exc:
                raise CompileError(
                    f"ORDER BY {ref!r}: must reference an output column or "
                    f"a known cube.field. ({exc})"
                ) from exc
            if isinstance(fld, Measure):
                order_target = env.build_measure_expr(owner_cube, fld)
            else:
                order_target = env.parse(fld.sql)
        select_node = select_node.order_by(
            exp.Ordered(this=order_target, desc=(direction == "desc")), copy=False
        )

    if env.plan.limit.limit is not None:
        select_node = select_node.limit(int(env.plan.limit.limit), copy=False)
    if env.plan.limit.offset is not None and env.plan.limit.offset > 0:
        select_node = select_node.offset(int(env.plan.limit.offset), copy=False)

    select_node = _apply_with_clause(
        select_node,
        _collect_hoisted_ctes(env.touched, env.resolve_in_ctx),
        env.dialect,
    )
    sql = select_node.sql(dialect=env.sqlglot_dialect, pretty=False, normalize_functions=False)
    canonical_columns = [
        next((source for source, alias in env.alias_map.items() if alias == name), name)
        for name in columns
    ]
    cm = _build_column_meta(
        canonical_columns,
        env.dim_fields,
        dim_col_names,
        env.measure_fields,
        measure_col_names,
        env.time_dim,
        time_col_name,
        is_compare=False,
    )
    cm = _apply_mask_metadata(cm, env)
    for meta, output_name in zip(cm, columns, strict=True):
        meta.name = output_name
    return CompiledQuery(
        dialect=env.dialect,
        sql=sql,
        params=env.params,
        columns=columns,
        column_meta=cm,
        touched_cube_names=[c.name for c in env.touched],
        derived_sources=_collect_derived_sources(env.touched, env.resolve_in_ctx),
        applied_rollup=env.applied_rollup,
        physical_sources_hit=env.all_matched_physical_source_names(),
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def explain_plan(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    *,
    context: dict[str, str] | None = None,
    viewer: AuthContext | None = None,
) -> LogicalPlan:
    """Return the :class:`LogicalPlan` the compiler will emit for ``q``.

    Public companion to :func:`compile_query` for callers that want
    the plan-shape surface (debugging, MCP ``explain`` tool, plan
    visualisation) without the cost of building the sqlglot AST.

    Same diagnostic surface as ``compile_query``: lifecycle checks,
    authorisation, required-filters, cross-backend validation all
    run; the same resolution + join-graph + rollup routing happens.
    The plan is the IR a future emission-from-plan refactor will
    consume directly; today it's a printable inspection surface.
    """
    env = _CompileEnv(
        q,
        catalog,
        context=context,
        group_by_alias=True,
        having_alias=False,
        dialects=None,
        views=None,
        viewer=viewer,
        policy=None,
        scope_fns=None,
        allow_unbounded_ungrouped=False,
    )
    return env.plan


def compile_plan(
    plan: LogicalPlan,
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
    _allow_unbounded_ungrouped: bool = False,
    catalog_context: CatalogContext | None = None,
) -> CompiledQuery:
    """Compile a privileged host/optimizer LogicalPlan to executable SQL.

    Plan-driven entry point — the plan is the single source of truth for
    emission.  Used by:

    - Privileged host plan transformations, including original-tree versus
      normalized-predicate execution without a second lowering pass.
    - Callers that want the MCP ``explain``-then-emit flow
      (build a plan, inspect it, then compile to SQL).
    - Round-trip tests that precompute a plan and assert the
      emitted SQL matches the spec-tree path
      (see ``test_logb_ii_plan_driven_compile``).

    Physical plan choices are trusted: ``_CompileEnv`` emits from this
    plan and does not re-lower it. Catalog authorization and field masks
    are restored before emission. A matching ``SemanticQuery`` is
    re-derived from the plan's fields only to run the pre-flight
    checks (``_validate_query_invariants``, ``_check_lifecycle``,
    auth / visibility) and to populate the resolution caches — it is
    *not* re-planned, so any plan→plan transform the caller applied
    (a scan rewritten to another physical table, a join dropped by
    the federation split-point, a predicate pushed down) survives to
    emission.  For an untransformed plan the end-to-end SQL is
    byte-identical to :func:`compile_query` on the equivalent query —
    the plan is a strict intermediate representation; the spec-tree
    path and the plan path agree exactly.

    This is a privileged host/optimizer boundary, not an untrusted request
    format. External adapters MUST accept ``SemanticQuery`` rather than
    caller-supplied plans. Host provenance is trusted; existing authorization
    and consistency checks are retained, not relaxed.
    """
    # A stored view spelling may resolve differently under a changed catalog.
    # Check declaration identity before using it to reconstruct authorization,
    # masks, grouping, or ordering. Physical SQL/source rewrites remain trusted.
    for col in plan.project.columns:
        if col.input_ref is None:
            continue
        try:
            declaration_cube, declaration = resolve_field_declaration(
                col.input_ref, catalog, views or {}
            )
        except ResolveError:
            raise CompileError(
                f"Stored projection reference {col.input_ref!r} no longer resolves. "
                "Recompile the original query against the current catalog and views."
            ) from None
        expected_kind = "measure" if col.kind == "computed" else col.kind
        if (
            declaration_cube.name != col.cube.name
            or declaration.name != col.field_name
            or declaration.kind != expected_kind
        ):
            raise CompileError(
                f"Stored projection reference {col.input_ref!r} no longer identifies "
                f"{col.cube.name}.{col.field_name}. "
                "Recompile the original query against the current catalog and views."
            )

    # Re-derive the SemanticQuery from the plan.  The plan is
    # frozen and the schema is small; a structural rebuild keeps
    # the round-trip lossless and avoids a side channel for
    # "the spec was X but the plan lowered to Y" mismatches.
    # Every field that flows query -> plan must be reconstructed here for
    # resolution and pre-flight checks. The supplied plan itself is emitted:
    # its predicates are NOT normalized again, permitting an original-tree
    # versus CNF execution comparison through this boundary. Measures /
    # dimensions come from the ``Aggregate``
    # node verbatim (``group_by`` / ``measures`` are ``list(q.*)``);
    # an ungrouped row-listing has no aggregate, so its dimensions are
    # read off the projection instead.
    ungrouped = plan.aggregate is None
    if plan.aggregate is not None:
        dim_refs: list[str] = list(plan.aggregate.group_by)
        measure_refs: list[str] = list(plan.aggregate.measures)
        derived_measures: list[InlineDerived] = [
            d for d in plan.aggregate.derived if isinstance(d, InlineDerived)
        ]
    else:
        dim_refs = [
            col.input_ref or f"{col.cube.name}.{col.field_name}"
            for col in plan.project.columns
            if col.kind == "dimension" and col.field is not None
        ]
        measure_refs = []
        derived_measures = []

    # Recover request predicates for resolution/pre-flight only. Preserve the
    # actual plan.filters tree for emission, including non-CNF host input;
    # rebuilding a query here must not silently run the transform under test.
    flat_filters: list[Filter] = []
    where_terms: list[BoolExpr | Filter] = []
    for pred in plan.filters:
        if isinstance(pred.expr, Filter):
            flat_filters.append(pred.expr)
        else:
            where_terms.append(pred.expr)
    if not where_terms:
        where_expr: BoolExpr | None = None
    elif len(where_terms) == 1 and isinstance(where_terms[0], BoolExpr):
        where_expr = where_terms[0]
    else:
        where_expr = BoolExpr(op="and", children=list(where_terms))

    # LEFT-joined cubes are the right-hand side of any join the plan
    # marked ``kind="left"`` (the spec field is consumed as a set, so
    # order is irrelevant).
    left_joins = [j.right.name for j in plan.joins if j.kind == "left"]

    # Rebuild the compare-mode CompareWindow from the plan. The
    # plan stores the pre-computed current / prior ranges;
    # we surface them as a fresh ``CompareWindow`` so the
    # emit path's compare-mode shape checks match.
    compare_window: CompareWindow | None = None
    time_window = plan.time_window
    if plan.compare is not None:
        compare_window = CompareWindow(
            mode=plan.compare.mode,
            range=plan.compare.prior_range,
        )
        if time_window is not None:
            time_window = time_window.model_copy(update={"range": plan.compare.current_range})
        # Mode is analysis provenance only here. The supplied CompareSplit
        # remains authoritative for both emitted periods; do not re-lower it.

    q = SemanticQuery(
        measures=measure_refs,
        dimensions=dim_refs,
        filters=flat_filters,
        where=where_expr,
        having=list(plan.having),
        segments=list(plan.segments),
        derived_measures=derived_measures,
        left_joins=left_joins,
        aliases=dict(plan.aliases),
        ungrouped=ungrouped,
        time_dimension=time_window,
        compare=compare_window,
        order=list(plan.order.keys),
        limit=plan.limit.limit,
        offset=plan.limit.offset,
        rank=plan.rank,
    )
    # Restore security-critical fields on plan scan/join cubes from the
    # trusted catalog (SEMQL-COMPILEPLAN-SCOPE-BYPASS). An LLM-generated or
    # externally-constructed plan could tamper with Cube fields like
    # tenancy=None to bypass scope predicates. We preserve physical table
    # changes (legitimate rollup/partition rewrites change .table) but
    # overwrite the fields that gate authorization and row-level security.
    _SECURITY_FIELDS = (
        "tenancy",
        "tenancy_columns",
        "security_sql",
        "security_ctx_keys",
        "scope",
        "required_roles",
        "base_predicate",
    )

    def _restore_security(cube: Cube) -> Cube:
        trusted = catalog.get(cube.name)
        if trusted is None:
            return cube
        update = {f: getattr(trusted, f) for f in _SECURITY_FIELDS}
        return cube.model_copy(update=update)

    if plan.scans or plan.joins:
        canonical_scans = [
            _dc_replace(scan, cube=_restore_security(scan.cube)) for scan in plan.scans
        ]
        canonical_joins = [
            _dc_replace(j, left=_restore_security(j.left), right=_restore_security(j.right))
            for j in plan.joins
        ]
        plan = _dc_replace(plan, scans=canonical_scans, joins=canonical_joins)

    # Projection fields also reach emission directly, independently of the
    # scan/join cubes and the catalog-resolved metadata. Restore only their
    # security policy: replacing the whole field would discard legitimate
    # optimizer SQL rewrites. Canonicalize every occurrence, including fields
    # used by compare-mode inner SELECTs, before the projection visibility gate.
    canonical_columns: list[ColumnRef] = []
    for col in plan.project.columns:
        trusted_cube = catalog.get(col.cube.name)
        # Inline-derived outputs have no catalog field and are emitted from
        # the reconstructed query's validated operands, not ColumnRef.field.
        if (
            trusted_cube is not None
            and col.kind == "computed"
            and col.field is None
            and any(derived.name == col.field_name for derived in derived_measures)
        ):
            canonical_columns.append(col)
            continue
        trusted_field = (
            next(
                (
                    field
                    for field in chain(
                        trusted_cube.measures,
                        trusted_cube.dimensions,
                        trusted_cube.time_dimensions,
                    )
                    if field.name == col.field_name
                ),
                None,
            )
            if trusted_cube is not None
            else None
        )
        expected_kind = "measure" if col.kind == "computed" else col.kind
        if (
            trusted_field is None
            or col.field is None
            or col.field.name != trusted_field.name
            or col.field.kind != expected_kind
            or trusted_field.kind != expected_kind
        ):
            raise UnknownIdentifierError(
                f"Unknown field {col.field_name!r} on cube {col.cube.name!r}.",
                kind="field",
                name=col.field_name,
                cube=col.cube.name,
                hint=None,
            )
        field_security: dict[str, Any] = {"required_roles": trusted_field.required_roles}
        if isinstance(trusted_field, (Measure, Dimension)):
            field_security.update(
                mask_roles=trusted_field.mask_roles,
                mask_value=trusted_field.mask_value,
            )
        canonical_columns.append(
            _dc_replace(
                col,
                cube=_restore_security(col.cube),
                field=col.field.model_copy(update=field_security),
            )
        )
    plan = _dc_replace(plan, project=_dc_replace(plan.project, columns=canonical_columns))

    # Re-authorize every projected field against the viewer
    # (SEMQL-COMPILEPLAN-PROJECTION-AUTH). The field-hide gate
    # (``_check_field_visibility``) runs on the reconstructed ``SemanticQuery``,
    # whose dimensions/measures come from the ``Aggregate`` node — but emission
    # projects ``plan.project.columns`` verbatim. A forged or inconsistent plan
    # whose projection diverges from its aggregate (e.g. ``group_by`` lists an
    # authorized dimension while ``project.columns`` carries a role-gated one)
    # could otherwise emit a field the gate never saw. Mirror ``_sees``: with no
    # viewer the gate is open; otherwise the viewer must hold a required role,
    # and the refusal is indistinguishable from "field doesn't exist".
    if viewer is not None:
        for col in plan.project.columns:
            field = col.field
            if field is None or not field.required_roles:
                continue
            if not any(r in viewer.roles for r in field.required_roles):
                raise UnknownIdentifierError(
                    f"Unknown field {col.field_name!r} on cube {col.cube.name!r}.",
                    kind="field",
                    name=col.field_name,
                    cube=col.cube.name,
                    hint=None,
                )

    env = _CompileEnv(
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
        allow_unbounded_ungrouped=_allow_unbounded_ungrouped,
        plan=plan,
        catalog_context=catalog_context,
    )
    # The reconstructed grouping must identify the same declarations that
    # Project emits. Compare identities, not SQL: physical host rewrites of a
    # declaration remain supported, while metadata and grouping cannot retarget.
    if env.plan.aggregate is not None:
        resolved_groups: list[tuple[str, str]] = []
        for ref, pair in zip(q.dimensions, env.dim_fields, strict=True):
            declaration_cube, declaration = env.resolved_fields.view_declarations.get(ref, pair)
            resolved_groups.append((declaration_cube.name, declaration.name))
        projected_groups = [
            (col.cube.name, col.field_name)
            for col in env.plan.project.columns
            if col.kind == "dimension"
        ]
        if resolved_groups != projected_groups:
            raise CompileError(
                "Stored Aggregate grouping declarations do not match Project. "
                "Recompile the original query against the current catalog and views."
            )

    if env.plan.compare is not None:
        resolved_measures: list[tuple[str, str, str]] = []
        for ref, measure_pair in zip(q.measures, env.measure_fields, strict=True):
            declaration_cube, declaration = env.resolved_fields.view_declarations.get(
                ref, measure_pair
            )
            resolved_measures.append((declaration_cube.name, declaration.name, declaration.kind))
        projected_measures = [
            _projection_identity(col)
            for col in env.plan.project.columns
            if isinstance(col.field, Measure)
        ]
        if len(resolved_measures) != len(projected_measures) or set(resolved_measures) != set(
            projected_measures
        ):
            raise CompileError(
                "Stored Aggregate measure declarations do not match Project. "
                "Recompile the original query against the current catalog and views."
            )

    # A projection reference binds the selected declaration, not the clause
    # namespace where an explicit qualified-looking alias takes precedence.
    for col in env.plan.project.columns:
        original = env.selected_output_columns.get(col.input_ref) if col.input_ref else None
        if env.plan.compare is not None:
            identity = _projection_identity(col)
            expected_alias = env.projection_aliases.get(
                identity, env.selected_declaration_columns.get(identity)
            )
        else:
            expected_alias = env.alias_map.get(original, original) if original is not None else None
        if col.input_ref is not None and (original is None or expected_alias != col.alias):
            raise CompileError(
                f"Stored projection reference {col.input_ref!r} has an inconsistent "
                f"output coordinate {col.alias!r}. "
                "Recompile the original query against the current catalog and views."
            )
    return env.emit()


def compile_federated_fragment(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    predicate_projections: dict[
        str, tuple[Filter | TimeWindow, Dimension | Measure | TimeDimension | Segment]
    ],
    *,
    context: dict[str, str] | None,
    group_by_alias: bool,
    having_alias: bool,
    dialects: dict[Dialect, DialectStrategy] | None,
    viewer: AuthContext | None,
    policy: PolicyFn | None,
    scope_fns: dict[str, ScopeFn] | None,
    catalog_context: CatalogContext | None,
    source_catalog: dict[str, Cube],
    source_time_window: TimeWindow | None,
    discovery_catalog: dict[str, Cube],
    _allow_unbounded_ungrouped: bool = False,
) -> CompiledQuery:
    """Compile private scalar projections with ordinary typed value binds.

    Predicate truth and owning-backend time buckets share the ordinary scalar
    lowering in projection and GROUP BY. No raw masked value crosses the
    backend boundary, and no value is interpolated into catalog SQL.
    Authorization still runs on the owning source.

    The source catalog predates synthetic truth/time/raw-row dimensions.
    Keep those computations above each physical-source union; the declared
    fields below it retain their original column mappings and dependencies.
    """
    env = _CompileEnv(
        q,
        catalog,
        context=context,
        group_by_alias=group_by_alias,
        having_alias=having_alias,
        dialects=dialects,
        views=None,
        viewer=viewer,
        policy=policy,
        scope_fns=scope_fns,
        allow_unbounded_ungrouped=_allow_unbounded_ungrouped,
        catalog_context=catalog_context,
        discovery_catalog=discovery_catalog,
    )
    env.predicate_projections = predicate_projections
    env.physical_scan_catalog = source_catalog
    for scan in env.plan.scans:
        source_cube = source_catalog.get(scan.cube.name, scan.cube)
        if source_cube.physical_sources:
            # Fragment windows are filter-only; routing still uses the original
            # window's owning declaration and physical-source axis.
            env.physical_sources_matched[source_cube.name] = tuple(
                source.name for source in select_physical_sources(source_cube, source_time_window)
            )
    return env.emit()


def compile_query(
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
    _allow_unbounded_ungrouped: bool = False,
    catalog_context: CatalogContext | None = None,
    _discovery_catalog: dict[str, Cube] | None = None,
) -> CompiledQuery:
    """Compile a SemanticQuery to a CompiledQuery bundle.

    ``catalog`` — dict of cube name → Cube (build from ``Catalog.as_dict()``).
    ``context`` — optional string substitutions applied to ``{key}``
        placeholders in table names and SQL expressions
        (e.g. ``{"schema": "mydb"}``).
    ``group_by_alias`` — when True (default), GROUP BY references the
        SELECT output alias. Set False to repeat the resolved expression.
    ``having_alias`` — when False (default), HAVING repeats the aggregate
        expression. Set True only when you control the backend.
    ``dialects`` — optional per-backend dialect overrides. Pass a
        ``RecordingDialect`` for tests; pass a custom Snowflake / BigQuery
        adapter for out-of-tree backends without touching the global registry.
    ``viewer`` — optional ``AuthContext``. When set, queries touching a
        cube the viewer can't see (``Cube.required_roles`` ANY-match +
        optional ``policy``) raise ``CompileError`` before SQL emission.
        ``viewer.viewer_id`` auto-binds to ``ctx.viewer_id`` so
        ``security_sql`` referencing it gets a parameter.
    ``policy`` — optional custom-visibility predicate (cube, viewer) → bool.
        AND-composes with ``Cube.required_roles``.
    ``scope_fns`` — registry of named ``ScopeFn`` callables. When a
        ``Cube.scope`` names a key in this dict, the compiler calls the
        function with ``(cube, viewer)`` and AND-injects the returned
        ``ScopePredicate`` inside the cube's isolation subquery.
    """
    if q.semi_joins:
        raise FederationError(
            "Query carries semi_joins; a semi-join is staged execution (run the "
            "inner query, ship its values, then filter the outer) and cannot be "
            "compiled to a single CompiledQuery. Use compile_semi_join_query.",
            reason="semi_join_needs_staged_compile",
        )
    env = _CompileEnv(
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
        allow_unbounded_ungrouped=_allow_unbounded_ungrouped,
        catalog_context=catalog_context,
        discovery_catalog=_discovery_catalog,
    )
    return env.emit()


__all__ = [
    "CompiledQuery",
    "CompileError",
    "CrossDialectError",
    "FilterTypeError",
    "JoinPathError",
    "MAX_UNGROUPED_ROWS",
    "PhaseDeferredError",
    "PlaceholderError",
    "UnknownIdentifierError",
    "compile_plan",
    "compile_query",
    "COMPILED_QUERY_VERSION",
    "explain_plan",
]
