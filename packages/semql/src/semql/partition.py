# pyright: reportPrivateImportUsage=false, reportPrivateUsage=false
"""Time-partitioned source routing (#48).

A cube with ``physical_sources`` declares N physical tables, each tied
to a half-open time range on a routing time dimension. The compiler
intersects the query's ``TimeWindow.range`` with each source's range
and ``UNION ALL``s the matches.

Two functions:

- :func:`select_physical_sources` decides which physical sources (if
  any) cover the query's time range. Half-open intervals: a source
  with ``range_end="2024-01-01"`` covers rows strictly before
  ``2024-01-01``. A query without a time window matches every source.

- :func:`emit_physical_sources` builds the FROM-clause expression for
  a partitioned cube. For each matched source it emits a per-source
  subquery that projects the cube's logical fields from the source's
  physical columns (``SELECT <physical> AS <logical>, ... FROM
  <table>``), then unions them and aliases the result to
  ``cube.alias``. The auth / tenancy / scope wrappers apply to the
  union as a whole, the same way they apply to a single physical
  source.

Rewrite premises: declared time ranges describe the physical rows, and
column mappings preserve their logical types/meaning. These are programmer
premises, not compiler I/O checks. Pruning must retain every intersecting
half-open range; the final row-level time predicate still applies.
``UNION ALL`` preserves source multiplicity, including overlap duplicates;
it never establishes unique entity identity or deduplicates overlapping
sources. Authorization applies to the combined source, not just one arm.

The integration point in ``compile_query`` calls
:func:`select_physical_sources` and stashes the matches on the
``_CompileEnv``; ``_from_clause_stage`` then selects the partitioned emit
path with the compiler's canonical SQL resolver when the cube has
``physical_sources``. The matched names are surfaced on
``CompiledQuery.physical_sources_hit`` for observability.
"""

from __future__ import annotations

from functools import partial

import sqlglot
import sqlglot.expressions as exp
from sqlglot.optimizer.scope import traverse_scope

from semql._resolve import CONTEXT_PLACEHOLDER_RE, split
from semql._resolve import resolve_sql as resolve_catalog_sql
from semql.backend import SqlResolver, _ident
from semql.dialect import dialect_for
from semql.errors import ContractError
from semql.instant import InstantPrecisionError, parse_microsecond_instant
from semql.model import Cube, TimePartitionedSource, View
from semql.spec import TimeWindow


def select_physical_sources(
    cube: Cube,
    time_window: TimeWindow | None,
    *,
    views: dict[str, View] | None = None,
) -> list[TimePartitionedSource]:
    """Return the sources whose half-open range intersects the
    query's ``TimeWindow.range``.

    No window on this cube's routing dimension → every source matches.
    View-local names resolve to their underlying canonical time reference;
    output aliases do not change routing identity. A source with a range
    that doesn't intersect the applicable query range is skipped. Two
    sources MAY overlap; the caller is responsible for
    deduplicating rows if the overlap is non-empty. Returns the
    sources in declaration order so the emitted SQL is stable."""
    if not cube.physical_sources:
        return []

    if time_window is None or cube.time_partition is None:
        return list(cube.physical_sources)

    reference = time_window.dimension
    if views:
        owner, field = split(reference)
        view = views.get(owner)
        if view is not None:
            reference = view.fields.get(field, reference)
    # Source ranges describe one declared axis, not every timestamp on this
    # cube or its joined neighbors. Retain all sources for other predicates;
    # the ordinary row-level window still applies above the source union.
    if reference != f"{cube.name}.{cube.time_partition.time_dimension}":
        return list(cube.physical_sources)

    q_start, q_end = time_window.range
    matched: list[TimePartitionedSource] = []
    for src in cube.physical_sources:
        if _ranges_intersect(
            (q_start, q_end),
            (src.range_start, src.range_end),
        ):
            matched.append(src)
    return matched


def _ranges_intersect(
    query: tuple[str | None, str | None],
    src: tuple[str | None, str | None],
) -> bool:
    """Half-open interval intersection. ``None`` is open-ended.

    Endpoints are compared by exact microsecond instant, not as
    lexical strings: ``"2024-01-01"`` and ``"2024-01-01T00:00:00+00:00"``
    are the same boundary, and an offset-bearing endpoint sorts by the
    moment it denotes, not its leading digits (the routing bug).

    Touching exact ranges (``a_end == b_start``) do NOT intersect. A boundary
    whose precision cannot be represented losslessly cannot prove exclusion:
    retain that source and let the original backend predicate decide."""
    q_lo, q_hi = query
    s_lo, s_hi = src
    if q_lo is not None and s_hi is not None and _proves_at_or_after(q_lo, s_hi):
        return False
    return not (q_hi is not None and s_lo is not None and _proves_at_or_after(s_lo, q_hi))


def _proves_at_or_after(left: str, right: str) -> bool:
    try:
        return parse_microsecond_instant(left) >= parse_microsecond_instant(right)
    except InstantPrecisionError:
        return False


def _raw_dependencies(
    cube: Cube,
    resolve_sql: SqlResolver,
) -> tuple[dict[str, exp.Identifier], dict[str, set[str]]]:
    """Resolve catalog SQL once, retaining only this cube's raw inputs.

    Context values are irrelevant to raw dependencies: discard their tokens
    without looking up values or registering bindings. Computed fields,
    aggregates, FILTER and segments still run above the UNION.
    """
    source_dialect = dialect_for(cube.dialect)
    parser = sqlglot.Dialect.get_or_raise(source_dialect)
    alias = parser.normalize_identifier(exp.to_identifier(cube.alias)).name
    columns: dict[str, exp.Identifier] = {}
    field_inputs: dict[str, set[str]] = {}

    def dependencies(fragment: str) -> set[str]:
        inputs: set[str] = set()
        if not fragment.strip():
            return inputs
        sql = resolve_sql(CONTEXT_PLACEHOLDER_RE.sub("NULL", fragment))
        expression = sqlglot.parse_one(sql, read=source_dialect)
        # Normalize a separate scope tree: some backends fold even quoted
        # identifiers, but projections must retain the author's exact spelling.
        normalized = expression.copy()
        for identifier in normalized.find_all(exp.Identifier):
            parser.normalize_identifier(identifier)
        root = exp.Select(expressions=[normalized])
        scopes = {id(scope.expression): scope for scope in traverse_scope(root)}
        for original, column in zip(
            expression.find_all(exp.Column), normalized.find_all(exp.Column), strict=True
        ):
            if column.table and column.table != alias:
                continue
            scope = scopes.get(id(column.find_ancestor(exp.Select, exp.SetOperation)))
            while scope is not None and scope.expression is not root:
                # An inner source owns unqualified references and can shadow
                # the cube alias. Qualified correlations survive other sources.
                if (
                    column.table in scope.selected_sources
                    if column.table
                    else bool(scope.selected_sources)
                ):
                    break
                scope = scope.parent
            else:
                identifier = original.this
                if not isinstance(identifier, exp.Identifier):
                    continue
                key = column.name
                columns.setdefault(key, identifier.copy())
                inputs.add(key)
        return inputs

    for field in (*cube.dimensions, *cube.time_dimensions, *cube.measures, *cube.segments):
        field_inputs[field.name] = dependencies(field.sql)
    for measure in cube.measures:
        if measure.filter:
            dependencies(measure.filter)
    for fragment in (cube.base_predicate, cube.security_sql):
        if fragment:
            dependencies(fragment)
    for name in cube.tenancy_columns:
        identifier = exp.to_identifier(name)
        key = parser.normalize_identifier(identifier.copy()).name
        columns.setdefault(key, identifier)
    return columns, field_inputs


def _projected_field_list(
    cube: Cube,
    src: TimePartitionedSource,
    columns: dict[str, exp.Identifier],
    field_inputs: dict[str, set[str]],
) -> list[exp.Expression]:
    """Apply explicit field mappings to raw inputs, then supply defaults.

    A field mapping identifies its sole local input, even inside a computed
    expression. Shared inputs have one mapping for the entire source; an
    implicit default can never override an explicit mapping.
    """
    source_dialect = dialect_for(cube.dialect)
    parser = sqlglot.Dialect.get_or_raise(source_dialect)
    explicit: dict[str, tuple[exp.Expr, exp.Expr, str]] = {}
    for field_name, physical in src.column_renames.items():
        inputs = field_inputs[field_name]
        if len(inputs) != 1:
            raise ContractError(
                f"Physical source {src.name!r} column_renames field {field_name!r} "
                f"has {len(inputs)} local raw inputs; a physical column mapping "
                "requires exactly one. Declare each raw input as a cube field "
                "and map those logical field names instead; remove this mapping.",
                reason="physical_source_rename_ambiguous",
                names=(cube.name, src.name, field_name),
                references=(f"{cube.name}.{field_name}",),
                operation="physical_source_projection",
                stage="lowering",
            )
        key = next(iter(inputs))
        parsed = sqlglot.parse_one(physical, read=source_dialect)
        normalized = parsed.copy()
        for identifier in normalized.find_all(exp.Identifier):
            parser.normalize_identifier(identifier)
            # Quoting affects normalization, not identity after normalization:
            # PG amt == "amt", while amt != "Amt"; Snowflake folds to AMT.
            identifier.set("quoted", False)
        previous = explicit.get(key)
        if previous is not None and previous[1] != normalized:
            raise ContractError(
                f"Physical source {src.name!r} column_renames fields "
                f"{previous[2]!r} and {field_name!r} explicitly map the same "
                f"raw input {columns[key].name!r} to different physical columns. "
                "Use the same physical column for both fields, or keep only "
                "one explicit mapping; it applies to every consumer of that input.",
                reason="physical_source_rename_conflict",
                names=(cube.name, src.name, previous[2], field_name),
                references=(f"{cube.name}.{previous[2]}", f"{cube.name}.{field_name}"),
                operation="physical_source_projection",
                stage="lowering",
            )
        explicit[key] = (parsed, normalized, field_name)
    return [
        exp.Alias(
            this=explicit[key][0] if key in explicit else exp.Column(this=identifier.copy()),
            alias=identifier.copy(),
        )
        for key, identifier in columns.items()
    ] or [exp.Alias(this=exp.Literal.number(1), alias=exp.to_identifier("_semql_row"))]


def _table_node(table: str, source_dialect: str) -> exp.Table:
    parts = table.split(".", 1)
    if len(parts) == 2:
        return exp.Table(this=_ident(parts[1], source_dialect), db=_ident(parts[0], source_dialect))
    return exp.Table(this=_ident(parts[0], source_dialect))


def emit_physical_sources(
    cube: Cube,
    matched: list[TimePartitionedSource],
    resolve_sql: SqlResolver | None = None,
    *,
    resolve_dependency_sql: SqlResolver | None = None,
) -> exp.Subquery:
    """Build the FROM-clause expression for a partitioned cube.

    Emits ``(<union>) AS <cube.alias>`` — a single aliased subquery
    the outer query treats as the cube's row source. The
    auth / tenancy / scope wrappers in ``wrap_for_tenancy`` apply
    to this subquery as a whole, preserving returned-row containment
    against outer OR (not backend evaluation-order isolation).

    A single matched source is emitted as a single subquery, not
    a one-armed ``UNION ALL`` — the outer query sees a
    single-table row source, which sqlglot's renderer emits
    without a redundant ``SELECT * FROM <sub>`` wrapper.

    ``resolve_sql`` supplies emitted table identifier context. Without it,
    unresolved table placeholders are refused; only dependency discovery
    recognizes this cube's name and alias by default. Optional
    ``resolve_dependency_sql`` can recognize inactive foreign qualifiers only
    during discovery, without changing emitted table resolution. Discovery
    never validates or binds security-context values; the enclosing compiler
    applies authorization to the resulting row source.
    """
    if not matched:
        # Should be impossible — the compile path is gated on
        # ``select_physical_sources`` returning non-empty. Raise
        # loudly rather than silently emit a broken query.
        raise ValueError(
            f"emit_physical_sources called with no matched sources for "
            f"cube {cube.name!r}; this is a bug in the compile path."
        )

    table_resolver = (
        partial(resolve_catalog_sql, cube_aliases={}, context={})
        if resolve_sql is None
        else resolve_sql
    )
    dependency_resolver = resolve_dependency_sql
    if dependency_resolver is None:
        dependency_resolver = (
            partial(resolve_catalog_sql, cube_aliases={cube.name: cube.alias}, context={})
            if resolve_sql is None
            else resolve_sql
        )
    columns, field_inputs = _raw_dependencies(cube, dependency_resolver)
    source_dialect = dialect_for(cube.dialect)

    def source_query(src: TimePartitionedSource) -> exp.Select:
        return exp.Select(
            expressions=_projected_field_list(cube, src, columns, field_inputs)
        ).from_(_table_node(table_resolver(src.table), source_dialect), copy=False)

    sources = iter(matched)
    sel: exp.Query = source_query(next(sources))
    for source in sources:
        sel = exp.Union(this=sel, expression=source_query(source), distinct=False)

    return exp.Subquery(
        this=sel,
        alias=exp.TableAlias(this=exp.to_identifier(cube.alias)),
    )
