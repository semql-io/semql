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
``_CompileEnv``; ``_from_clause_stage`` then dispatches the dialect's
``emit_source`` to the partitioned emit path when the cube has
``physical_sources``. The matched names are surfaced on
``CompiledQuery.physical_sources_hit`` for observability.
"""

from __future__ import annotations

import re

import sqlglot
import sqlglot.expressions as exp

from semql.backend import _ident
from semql.dialect import dialect_for
from semql.errors import CompileError
from semql.instant import parse_instant
from semql.model import Cube, TimePartitionedSource
from semql.spec import TimeWindow


def select_physical_sources(
    cube: Cube,
    time_window: TimeWindow | None,
) -> list[TimePartitionedSource]:
    """Return the sources whose half-open range intersects the
    query's ``TimeWindow.range``.

    No time window → every source matches. A source with a range
    that doesn't intersect the query's range is skipped. Two
    sources MAY overlap; the caller is responsible for
    deduplicating rows if the overlap is non-empty. Returns the
    sources in declaration order so the emitted SQL is stable."""
    if not cube.physical_sources:
        return []

    if time_window is None:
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

    Endpoints are compared by *instant* (:func:`parse_instant`), not as
    lexical strings: ``"2024-01-01"`` and ``"2024-01-01T00:00:00+00:00"``
    are the same boundary, and an offset-bearing endpoint sorts by the
    moment it denotes, not its leading digits (the routing bug).

    Touching ranges (``a_end == b_start``) do NOT intersect — the
    boundary belongs to the source with the matching inclusive
    lower bound, not both."""
    q_lo, q_hi = query
    s_lo, s_hi = src
    if q_lo is not None and s_hi is not None and not parse_instant(q_lo) < parse_instant(s_hi):
        return False
    return not (
        q_hi is not None and s_lo is not None and not parse_instant(s_lo) < parse_instant(q_hi)
    )


def _projected_field_list(
    cube: Cube,
    src: TimePartitionedSource,
) -> list[exp.Expression]:
    """Project raw dependencies under the vocabulary used by outer field SQL.

    Aggregates and computed expressions belong above the UNION. In particular,
    COUNT(*) needs rows, not a ``* AS measure`` column, and several measures may
    consume the same underlying column without renaming it to their aliases.
    """
    source_dialect = dialect_for(cube.dialect)
    parser = sqlglot.Dialect.get_or_raise(source_dialect)
    columns: dict[str, tuple[str, exp.Identifier]] = {}

    def dependencies(fragment: str, field_name: str | None = None) -> None:
        if not fragment.strip():
            return
        sql = fragment.replace(f"{{{cube.alias}}}", cube.alias)
        sql = re.sub(r"\{ctx\.[a-z_][a-z0-9_]*\}", "NULL", sql)
        expression = sqlglot.parse_one(sql, read=source_dialect)
        for column in expression.find_all(exp.Column):
            if column.table and column.table != cube.alias:
                continue
            identifier = column.this
            if not isinstance(identifier, exp.Identifier):
                continue
            name = column.name
            key = parser.normalize_identifier(identifier.copy()).name
            physical = src.column_renames.get(name, identifier.sql(dialect=source_dialect))
            if (
                isinstance(expression, exp.Column)
                and field_name is not None
                and field_name in src.column_renames
            ):
                physical = src.column_renames[field_name]
            elif name not in src.column_renames:
                previous_column = columns.get(key)
                if previous_column is not None:
                    physical = previous_column[0]
            previous_column = columns.get(key)
            previous = previous_column[0] if previous_column is not None else None
            if previous is not None and previous != physical:
                raise CompileError(
                    f"Physical source {src.name!r} maps input column {name!r} inconsistently."
                )
            columns[key] = (physical, identifier.copy())

    for field in (*cube.dimensions, *cube.time_dimensions, *cube.measures):
        dependencies(field.sql, field.name)
    for measure in cube.measures:
        if measure.filter:
            dependencies(measure.filter)
    for fragment in (cube.base_predicate, cube.security_sql):
        if fragment:
            dependencies(fragment)
    for name in cube.tenancy_columns:
        identifier = exp.to_identifier(name)
        key = parser.normalize_identifier(identifier.copy()).name
        columns.setdefault(key, (src.column_renames.get(name, name), identifier))
    return [
        _project(physical, identifier, source_dialect) for physical, identifier in columns.values()
    ] or [exp.Alias(this=exp.Literal.number(1), alias=exp.to_identifier("_semql_row"))]


def _project(physical: str, logical: exp.Identifier, source_dialect: str) -> exp.Expression:
    """Keep raw input spelling and quoting consistent with outer field SQL."""
    parsed = sqlglot.parse_one(physical, read=source_dialect)
    return exp.Alias(this=parsed, alias=logical.copy())


def _table_node(table: str) -> exp.Table:
    parts = table.split(".", 1)
    if len(parts) == 2:
        return exp.Table(this=_ident(parts[1]), db=_ident(parts[0]))
    return exp.Table(this=_ident(parts[0]))


def _per_source_subquery(
    cube: Cube,
    src: TimePartitionedSource,
) -> exp.Select:
    """Build a ``SELECT ... FROM <src.table>`` AST node for one
    source. The source's column renames are baked into the
    projection list; the rest is straightforward."""
    sel = exp.Select().from_(_table_node(src.table))
    for proj in _projected_field_list(cube, src):
        sel = sel.select(proj)
    return sel


def emit_physical_sources(
    cube: Cube,
    matched: list[TimePartitionedSource],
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
    without a redundant ``SELECT * FROM <sub>`` wrapper."""
    if not matched:
        # Should be impossible — the compile path is gated on
        # ``select_physical_sources`` returning non-empty. Raise
        # loudly rather than silently emit a broken query.
        raise ValueError(
            f"emit_physical_sources called with no matched sources for "
            f"cube {cube.name!r}; this is a bug in the compile path."
        )

    sources = iter(matched)
    sel: exp.Query = _per_source_subquery(cube, next(sources))
    for source in sources:
        sel = exp.Union(this=sel, expression=_per_source_subquery(cube, source), distinct=False)

    return exp.Subquery(
        this=sel,
        alias=exp.TableAlias(this=exp.to_identifier(cube.alias)),
    )
