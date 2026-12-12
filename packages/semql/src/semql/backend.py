# pyright: reportPrivateImportUsage=false
# sqlglot's ``Expression`` and friends live in ``sqlglot.expressions``
# but aren't re-exported via ``__all__``. They're public by convention
# and by sqlglot's own type stubs.
#
# ─── DIALECT CONVENTION ─────────────────────────────────────────────────
# SemQL compiles to ONE dialect-agnostic sqlglot AST and renders it per
# target with ``Expression.sql(dialect=...)``. The SemQL ``Dialect`` enum
# maps to sqlglot dialect names in ``dialect.py`` (``dialect_for``). Every
# per-backend specific — bound-param placeholder syntax, type names,
# identifier quoting — lives behind ``DialectStrategy`` here in
# ``backend.py``. Never hand-write dialect-specific SQL strings elsewhere;
# add a ``DialectStrategy`` method (or a sqlglot dialect override in
# ``dialect.py``) instead, so one AST keeps emitting valid SQL everywhere.
# ────────────────────────────────────────────────────────────────────────
"""Per-backend dialect objects — the dialect-specific seam.

The compiler stays dialect-agnostic for the parts it can: identifier
resolution, join graph BFS, GROUP BY composition, parameter-name
allocation, ordering. The dialect owns the rest, and emits sqlglot
AST nodes (not strings):

- ``placeholder(name, dim_type)`` — bound-param node
  (``exp.Placeholder`` typed for the dialect).
- ``trunc(granularity, expr)`` — date truncation node
  (``date_trunc`` for PG, ``toStartOf<Hour|Day|Week|Month>`` for CH).
- ``emit_contains(field, value, bind)`` — substring search,
  including the *value transform* tied to that shape (Postgres bakes
  ``%v%`` into the bound value; ClickHouse passes the raw substring).
- ``emit_source(cube, catalog, resolve_sql)`` — how a cube becomes a
  ``FROM`` source. Vanilla cubes return a ``Table`` node with alias;
  META cubes return a ``Subquery`` over a ``VALUES`` literal.

The Protocol is structural (``typing.Protocol``) so downstream
Snowflake / BigQuery adapters can satisfy it without importing from
this module.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, cast, runtime_checkable

import sqlglot
from sqlglot import TokenType as _TT
from sqlglot import exp

from semql.dialect import dialect_for as sqlglot_dialect_for
from semql.dialect import placeholder_for
from semql.errors import ContractError
from semql.instant import parse_microsecond_instant, utc_naive_endpoint
from semql.introspect import build_meta_values
from semql.model import Cube, DerivedTable, Dialect, PhysicalTable, WeekStartLiteral

ParamBinder = Callable[[Any, str], exp.Placeholder]
"""Bind ``(value, dim_type)`` and return an ``exp.Placeholder`` node for it."""

SqlResolver = Callable[[str], str]
"""Resolve ``{alias}`` / ``{schema}`` placeholders in a SQL fragment."""

_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@runtime_checkable
class DialectStrategy(Protocol):
    """Structural contract every backend dialect honours.

    Strategies are stateless and pure: each method returns a sqlglot
    AST node (and, in ``emit_contains``, may invoke ``bind`` to
    register a bound parameter). The Protocol form lets third-party
    adapters satisfy it without inheriting from us — useful for
    out-of-tree Snowflake / BigQuery strategies.
    """

    dialect: Dialect

    def placeholder(self, name: str, dim_type: str) -> exp.Placeholder: ...
    def trunc(
        self,
        granularity: str,
        expr: exp.Expression,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
    ) -> exp.Expression: ...
    def emit_percentile(self, q: float, expr: exp.Expression) -> exp.Expression:
        """Continuous percentile of ``expr`` at quantile ``q`` (0..1).

        Dialect-specific because the ANSI ``PERCENTILE_CONT(q) WITHIN
        GROUP (ORDER BY expr)`` shape isn't universal — ClickHouse uses
        ``quantile(q)(expr)`` and BigQuery uses
        ``APPROX_QUANTILES(expr, 100)[OFFSET(p)]``."""
        ...

    def emit_contains(
        self, field: exp.Expression, value: str, bind: ParamBinder
    ) -> exp.Expression: ...
    def emit_source(
        self,
        cube: Cube,
        catalog: dict[str, Cube],
        resolve_sql: SqlResolver,
    ) -> exp.Expression: ...
    def emit_time_spine(
        self,
        granularity: str,
        start: exp.Expression,
        end: exp.Expression,
        bucket_alias: str,
    ) -> exp.Expression: ...
    def emit_null_safe_eq(
        self, left: exp.Expression, right: exp.Expression, value_type: str
    ) -> exp.Expression: ...


# ---------------------------------------------------------------------------
# Concrete strategies
# ---------------------------------------------------------------------------


_CH_TRUNC: dict[str, str] = {
    "second": "toStartOfSecond",
    "minute": "toStartOfMinute",
    "hour": "toStartOfHour",
    "day": "toStartOfDay",
    "week": "toStartOfWeek",
    "month": "toStartOfMonth",
    "quarter": "toStartOfQuarter",
    "year": "toStartOfYear",
}


def _sunday_from_monday_week(
    monday_trunc: Callable[[exp.Expression], exp.Expression], expr: exp.Expression
) -> exp.Expression:
    """Shift a Monday-native week truncation to a Sunday-start week.

    ``date_trunc('week', …)`` (and ``exp.TimestampTrunc`` over ``WEEK``)
    is Monday-native on every SQL backend we target. To start the week on
    Sunday, shift the input forward one day, truncate, then shift the
    result back one day: a Sunday lands on the following Monday's week
    (→ itself once shifted back), and a Saturday on the same Monday-week
    (→ the prior Sunday). ``monday_trunc`` builds the dialect's native
    Monday week-trunc node for a given expression."""
    one_day = exp.Interval(this=exp.Literal.number(1), unit=exp.Var(this="DAY"))
    shifted = exp.Paren(this=exp.Add(this=expr, expression=one_day.copy()))
    return exp.Sub(this=monday_trunc(shifted), expression=one_day.copy())


@functools.lru_cache(maxsize=512)
def _ident_needs_quote(name: str, dialect: str) -> bool:
    """Whether ``name`` must be quoted to survive as a bare identifier
    under ``dialect`` — true when the dialect tokenizer reads it as a
    keyword rather than a plain VAR/IDENTIFIER (e.g. ``USING``, ``SELECT``).

    The tokenize + dialect resolution this performs is the expensive part
    of :func:`_ident` and is a pure function of ``(name, dialect)`` over a
    tiny key space (table / schema / alias names), so it is memoised.
    The boolean is cached — never the ``Identifier`` node, which callers
    reparent into distinct trees and must therefore receive fresh."""
    toks = sqlglot.tokenize(name, dialect=dialect)
    return not toks or toks[0].token_type not in (_TT.VAR, _TT.IDENTIFIER)


def _ident(name: str, dialect: str = "postgres") -> exp.Identifier:
    """Return an Identifier for ``name``, quoted if the dialect tokenizer
    would treat it as a keyword (e.g. USING, SELECT, TABLE).

    ``dialect`` must be the *emitting* dialect: keyword sets are
    dialect-specific (``sample`` is a ClickHouse keyword but an ordinary
    word in Postgres), so a table name has to be tested against the same
    dialect it will be emitted under or it slips through unquoted."""
    return exp.to_identifier(name, quoted=_ident_needs_quote(name, dialect))


def _aliased_source(cube: Cube, resolve_sql: SqlResolver) -> exp.Expression:
    """Build the aliased FROM source for ``cube``.

    Dispatches on ``cube.resolved_source``: plain-table cubes return a
    ``Table`` node (``schema.tbl AS alias``); derived-table cubes return a
    ``Subquery`` wrapping the resolved SQL (``(<sql>) AS alias``). Both
    flow through the same ``resolve_sql`` placeholder substitution.

    Cubes with ``physical_sources`` are handled by the compiler's
    physical-source path, which passes its canonical SQL resolver to
    :func:`semql.partition.emit_physical_sources`. They have no single
    ``CubeSource`` to resolve here."""
    src = cube.resolved_source
    if isinstance(src, DerivedTable):
        return _aliased_derived(cube, src, resolve_sql)
    return _aliased_table(cube, src, resolve_sql)


def _aliased_table(cube: Cube, src: PhysicalTable, resolve_sql: SqlResolver) -> exp.Table:
    """Build a ``Table`` AST node for ``cube`` with its alias attached."""
    resolved = resolve_sql(src.table)
    # Build the Table node manually rather than via exp.to_table() so that
    # reserved-word table names (e.g. ``using``, ClickHouse ``sample``) are
    # properly quoted instead of being emitted as bare keywords. Test the
    # name against the cube's *own* dialect — keyword sets differ per
    # dialect, so a Postgres-only check would miss ClickHouse/BigQuery words.
    dialect = sqlglot_dialect_for(cube.dialect)
    parts = resolved.split(".", 1)
    if len(parts) == 2:
        tbl = exp.Table(this=_ident(parts[1], dialect), db=_ident(parts[0], dialect))
    else:
        tbl = exp.Table(this=_ident(parts[0], dialect))
    tbl.set("alias", exp.TableAlias(this=exp.to_identifier(cube.alias)))
    return tbl


def _aliased_derived(cube: Cube, src: DerivedTable, resolve_sql: SqlResolver) -> exp.Subquery:
    """Build a ``Subquery`` AST node over ``src.sql`` aliased to ``cube.alias``.

    The derived SQL goes through the same placeholder substitution as
    plain-table sources (``{tenant_schema}`` / ``{key}``). Parsing uses
    the cube's own dialect so backend-specific shapes (ClickHouse ARRAY
    JOIN, BigQuery UNNEST, etc.) survive the round-trip."""
    resolved = resolve_sql(src.sql)
    parsed = sqlglot.parse_one(resolved, dialect=sqlglot_dialect_for(cube.dialect))
    if not isinstance(parsed, exp.Subquery):
        parsed = exp.Subquery(this=parsed)
    parsed.set("alias", exp.TableAlias(this=exp.to_identifier(cube.alias)))
    return parsed


def _meta_subquery(cube: Cube, catalog: dict[str, Cube]) -> exp.Subquery:
    """Build a ``Subquery`` AST node over the catalog snapshot for ``cube``."""
    body = build_meta_values(cube.name, catalog)
    sub = sqlglot.parse_one(body, dialect="postgres")
    if not isinstance(sub, exp.Subquery):
        sub = exp.Subquery(this=sub)
    sub.set("alias", exp.TableAlias(this=exp.to_identifier(cube.alias)))
    return sub


def _grouping_literal(expression: exp.Expression) -> bool:
    """Literal grouping stays a single group even when its output is masked."""
    return isinstance(expression, (exp.Literal, exp.Null, exp.Boolean)) or (
        isinstance(expression, (exp.Paren, exp.Neg)) and _grouping_literal(expression.this)
    )


def grouping_coordinate(
    strategy: DialectStrategy,
    position: int,
    expression: exp.Expression,
) -> exp.Expression:
    """Disambiguate literals without changing ordinary expression grouping.

    The optional position flag is outside the structural strategy contract.
    Wrappers need no forwarding method: a CASE expression prevents their
    literal keys from being interpreted as SELECT ordinals. Explicit opt-outs
    retain the existing SQL Server / Oracle expression shapes.
    """
    if not _grouping_literal(expression):
        return expression
    positional = getattr(strategy, "group_by_position", None)
    if positional is True:
        return exp.Literal.number(position)
    if positional is None:
        return exp.Case(
            ifs=[exp.If(this=exp.Boolean(this=True), true=expression)],
            default=expression.copy(),
        )
    return expression


class _StdSqlDialect:
    """Shared base for backends whose dialect is handled correctly by
    sqlglot's stock renderer — Postgres, DuckDB, BigQuery, Snowflake.

    ``date_trunc`` goes through ``exp.Anonymous`` to keep the lowercase
    name verbatim. ``ILIKE`` AST gets transpiled per dialect on emit
    (BigQuery rewrites to ``LOWER(...) LIKE LOWER(...)``; PG / SF / DuckDB
    keep ``ILIKE`` natively). ``%v%`` always bakes into the bound value —
    the ``LIKE`` semantics survive the BigQuery transpile."""

    dialect: Dialect  # set by subclass
    group_by_position = True

    def placeholder(self, name: str, dim_type: str) -> exp.Placeholder:
        return placeholder_for(name, dim_type, self.dialect)

    def emit_null_safe_eq(
        self,
        left: exp.Expression,
        right: exp.Expression,
        value_type: str,  # noqa: ARG002
    ) -> exp.Expression:
        return exp.NullSafeEQ(this=left, expression=right)

    def trunc(
        self,
        granularity: str,
        expr: exp.Expression,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
    ) -> exp.Expression:
        # ``AT TIME ZONE`` is the sqlglot-canonical shift; the renderer
        # transpiles it per dialect — ``AT TIME ZONE`` on Postgres/DuckDB,
        # ``TIMESTAMP(DATETIME(...))`` on BigQuery, ``CONVERT_TIMEZONE`` on
        # Snowflake — so this one branch covers every ``_StdSqlDialect``.
        target = (
            expr
            if timezone is None
            else exp.AtTimeZone(this=expr, zone=exp.Literal.string(timezone))
        )

        def _dt(e: exp.Expression) -> exp.Expression:
            return exp.Anonymous(this="date_trunc", expressions=[exp.Literal.string("week"), e])

        if granularity == "week" and week_start == "sunday":
            return _sunday_from_monday_week(_dt, target)
        return exp.Anonymous(
            this="date_trunc",
            expressions=[exp.Literal.string(granularity), target],
        )

    def emit_percentile(self, q: float, expr: exp.Expression) -> exp.Expression:
        """``PERCENTILE_CONT(q) WITHIN GROUP (ORDER BY expr)`` — ANSI
        form, works as-is on Postgres / DuckDB / Snowflake. BigQuery
        and ClickHouse override this with their own quantile shapes."""
        return exp.WithinGroup(
            this=exp.PercentileCont(this=exp.Literal.number(q)),
            expression=exp.Order(expressions=[exp.Ordered(this=expr)]),
        )

    def emit_contains(self, field: exp.Expression, value: str, bind: ParamBinder) -> exp.Expression:
        ph = bind(f"%{value}%", "string")
        return exp.ILike(this=field, expression=ph)

    def emit_source(
        self,
        cube: Cube,
        catalog: dict[str, Cube],  # noqa: ARG002
        resolve_sql: SqlResolver,
    ) -> exp.Expression:
        return _aliased_source(cube, resolve_sql)

    def emit_time_spine(
        self,
        granularity: str,
        start: exp.Expression,
        end: exp.Expression,
        bucket_alias: str,
    ) -> exp.Expression:
        return self._emit_time_spine_with_policy(granularity, start, end, bucket_alias)

    def _emit_time_spine_with_policy(
        self,
        granularity: str,
        start: exp.Expression,
        end: exp.Expression,
        bucket_alias: str,
        *,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
        calendar: bool = False,  # noqa: ARG002
    ) -> exp.Expression:
        # Explicit endpoint types disambiguate generate_series. With an owning
        # zone, bounds are instants and buckets are that zone's local coordinates,
        # exactly as in trunc() for source timestamps.
        endpoint_type = "TIMESTAMPTZ" if timezone is not None else "TIMESTAMP"
        start = exp.Cast(this=start.copy(), to=exp.DataType.build(endpoint_type))
        end = exp.Cast(this=end.copy(), to=exp.DataType.build(endpoint_type))
        if timezone is not None and granularity in {"second", "minute", "hour"}:
            return self._instant_time_spine(
                granularity, start, end, bucket_alias, timezone, week_start
            )
        local_end: exp.Expression = end.copy()
        if timezone is not None:
            local_end = exp.AtTimeZone(this=local_end, zone=exp.Literal.string(timezone))
        step = exp.Interval(
            this=exp.Literal.number(1),
            unit=exp.Var(this=granularity.upper()),
        )
        trunc_start = self.trunc(granularity, start.copy(), timezone, week_start)
        # Generate through the end bucket, then retain only buckets whose
        # starts precede the exclusive end. Subtracting one whole interval
        # loses the end bucket whenever the bound is inside that bucket.
        trunc_end = self.trunc(granularity, end.copy(), timezone, week_start)
        series = exp.Anonymous(this="generate_series", expressions=[trunc_start, trunc_end, step])
        if self.dialect == Dialect.DUCKDB:
            # DuckDB resolves generate_series(start, end, step) in a
            # SELECT expression as a TIMESTAMP[] value. Put it in FROM
            # as a table function so the spine contains one row per bucket.
            series_table = exp.Table(
                this=series,
                alias=exp.TableAlias(
                    this=exp.to_identifier("generated"),
                    columns=[exp.to_identifier(bucket_alias)],
                ),
            )
            bucket = exp.column(bucket_alias, table="generated")
            return (
                exp.Select()
                .select(bucket, copy=False)
                .from_(series_table, copy=False)
                .where(
                    exp.LT(this=start.copy(), expression=end.copy()),
                    exp.LT(this=bucket.copy(), expression=local_end.copy()),
                    copy=False,
                )
            )
        inner = exp.Select().select(exp.alias_(series, bucket_alias, copy=False), copy=False)
        return (
            exp.Select()
            .select(exp.column(bucket_alias), copy=False)
            .from_(
                exp.Subquery(
                    this=inner,
                    alias=exp.TableAlias(this=exp.to_identifier("generated")),
                ),
                copy=False,
            )
            .where(
                exp.LT(this=start.copy(), expression=end.copy()),
                exp.LT(this=exp.column(bucket_alias), expression=local_end.copy()),
                copy=False,
            )
        )

    def _instant_time_spine(
        self,
        granularity: str,
        start: exp.Expression,
        end: exp.Expression,
        bucket_alias: str,
        timezone: str,
        week_start: WeekStartLiteral,
    ) -> exp.Expression:
        step = exp.Interval(this=exp.Literal.number(1), unit=exp.Var(this=granularity.upper()))
        series = exp.Anonymous(
            this="generate_series", expressions=[start.copy(), end.copy(), step.copy()]
        )
        instant = exp.column("instant", table="generated")
        source: exp.Expression = exp.Table(
            this=series,
            alias=exp.TableAlias(
                this=exp.to_identifier("generated"),
                columns=[exp.to_identifier("instant")],
            ),
        )
        samples = exp.Select().select(exp.alias_(instant.copy(), "instant", copy=False), copy=False)
        if granularity != "second" and timezone != "UTC":
            # A fixed UTC phase can skip a shortened civil hour anywhere in
            # the range. Refine only coarse intervals whose native offset
            # changes, including a transition exactly at hi; all other
            # intervals retain the requested grain.
            intervals = _instant_spine_intervals(source, instant, end)
            lo = exp.column("lo", table="intervals")
            hi = exp.column("hi", table="intervals")

            def offset(value: exp.Expression) -> exp.Expression:
                return exp.Sub(
                    this=exp.Paren(
                        this=exp.AtTimeZone(
                            this=exp.Paren(this=value.copy()),
                            zone=exp.Literal.string(timezone),
                        )
                    ),
                    expression=exp.Paren(
                        this=exp.AtTimeZone(
                            this=exp.Paren(this=value), zone=exp.Literal.string("UTC")
                        )
                    ),
                )

            refined_step = exp.Case(
                ifs=[
                    exp.If(
                        this=exp.NEQ(this=offset(lo.copy()), expression=offset(hi.copy())),
                        true=exp.Interval(this=exp.Literal.number(1), unit=exp.Var(this="SECOND")),
                    )
                ],
                default=step,
            )
            samples = (
                samples.from_(intervals, copy=False)
                .join(
                    exp.Lateral(
                        this=exp.Anonymous(
                            this="generate_series",
                            expressions=[lo.copy(), hi.copy(), refined_step],
                        ),
                        alias=exp.TableAlias(
                            this=exp.to_identifier("generated"),
                            columns=[exp.to_identifier("instant")],
                        ),
                    ),
                    join_type="CROSS",
                    copy=False,
                )
                .where(
                    exp.LT(this=lo, expression=hi.copy()),
                    exp.LT(this=instant.copy(), expression=hi),
                    copy=False,
                )
            )
        else:
            samples = samples.from_(source, copy=False)
        samples = samples.where(
            exp.LT(this=start.copy(), expression=end.copy()),
            exp.GTE(this=instant.copy(), expression=start.copy()),
            exp.LT(this=instant, expression=end.copy()),
            copy=False,
        )
        # Offset changes can shift the sampling grid within the final bucket.
        # Include the last representable instant explicitly, never an exclusive
        # end bucket. PG and DuckDB TIMESTAMPTZ coordinates have microsecond
        # resolution. DISTINCT below matches native grouping of repeated clocks.
        tail = exp.Sub(
            this=end.copy(),
            expression=exp.Interval(this=exp.Literal.number(1), unit=exp.Var(this="MICROSECOND")),
        )
        final_sample = (
            exp.Select()
            .select(exp.alias_(tail, "instant", copy=False), copy=False)
            .where(exp.LT(this=start.copy(), expression=end.copy()), copy=False)
        )
        instants = exp.Union(this=samples, expression=final_sample, distinct=False)
        return (
            exp.Select(distinct=exp.Distinct())
            .select(
                exp.alias_(
                    self.trunc(
                        granularity, exp.column("instant", table="instants"), timezone, week_start
                    ),
                    bucket_alias,
                    copy=False,
                ),
                copy=False,
            )
            .from_(
                exp.Subquery(
                    this=instants,
                    alias=exp.TableAlias(this=exp.to_identifier("instants")),
                ),
                copy=False,
            )
        )


class PostgresDialect(_StdSqlDialect):
    """Postgres convention. Placeholders render as ``%(name)s``."""

    dialect = Dialect.POSTGRES

    def emit_null_safe_eq(
        self, left: exp.Expression, right: exp.Expression, value_type: str
    ) -> exp.Expression:
        """Build hash-joinable null-safe equality for PostgreSQL FULL JOIN.

        PostgreSQL cannot hash-join ``IS NOT DISTINCT FROM`` in a FULL
        JOIN. Pair a null-status equality with ordinary equality over
        COALESCEd values. The marker prevents a real sentinel value from
        matching a NULL key.
        """
        sentinels: dict[str, exp.Expression] = {
            "string": exp.Cast(
                this=exp.Literal.string(""),
                to=exp.DataType.build("TEXT"),
            ),
            "number": exp.Cast(
                this=exp.Literal.number(0),
                to=exp.DataType.build("NUMERIC"),
            ),
            "bool": exp.Boolean(this=False),
            "date": exp.Cast(
                this=exp.Literal.string("0001-01-01"),
                to=exp.DataType.build("DATE"),
            ),
            "time": exp.Cast(
                this=exp.Literal.string("0001-01-01 00:00:00"),
                to=exp.DataType.build("TIMESTAMP"),
            ),
            "uuid": exp.Cast(
                this=exp.Literal.string("00000000-0000-0000-0000-000000000000"),
                to=exp.DataType.build("UUID"),
            ),
        }
        sentinel = sentinels[value_type]
        nulls_equal = exp.EQ(
            this=exp.Paren(this=exp.Is(this=left.copy(), expression=exp.Null())),
            expression=exp.Paren(this=exp.Is(this=right.copy(), expression=exp.Null())),
        )
        values_equal = exp.EQ(
            this=exp.Anonymous(this="COALESCE", expressions=[left.copy(), sentinel.copy()]),
            expression=exp.Anonymous(this="COALESCE", expressions=[right.copy(), sentinel.copy()]),
        )
        # SQLGlot's Condition stub omits its runtime Expression inheritance.
        return cast(exp.Expression, exp.and_(nulls_equal, values_equal, copy=False))


class DuckDBDialect(_StdSqlDialect):
    """DuckDB convention. Placeholders render as ``$name`` (the canonical
    DuckDB named-parameter syntax). Otherwise identical to Postgres —
    DuckDB shares ``ILIKE``, ``date_trunc``, and the aliased-table FROM
    shape."""

    dialect = Dialect.DUCKDB


class BigQueryDialect(_StdSqlDialect):
    """BigQuery convention. Placeholders render as ``@name``. sqlglot
    transpiles the ``ILIKE`` AST to ``LOWER(...) LIKE LOWER(...)`` on
    emit, so case-insensitive contains still works against a column."""

    dialect = Dialect.BIGQUERY

    def bucket(
        self,
        granularity: str,
        value: exp.Expression,
        kind: Literal["DATE", "DATETIME", "TIMESTAMP"],
        week_start: WeekStartLiteral,
        timezone: str | None = None,
    ) -> exp.Expression:
        part: exp.Expression = (
            exp.Anonymous(this="WEEK", expressions=[exp.Var(this=week_start.upper())])
            if granularity == "week"
            else exp.Var(this=granularity.upper())
        )
        arguments = [value, part]
        if timezone is not None:
            arguments.append(exp.Literal.string(timezone))
        return exp.Anonymous(this=f"{kind}_TRUNC", expressions=arguments)

    def trunc(
        self,
        granularity: str,
        expr: exp.Expression,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
    ) -> exp.Expression:
        return self.bucket(granularity, expr, "TIMESTAMP", week_start, timezone)

    def emit_percentile(self, q: float, expr: exp.Expression) -> exp.Expression:
        # BigQuery has no ``PERCENTILE_CONT``. ``APPROX_QUANTILES(expr, 100)``
        # returns an ordered array of 101 quantile boundaries; ``[OFFSET(p)]``
        # picks the q-th. Approximate but cheap; documented as such in
        # ``AggLiteral``'s docstring so callers know the BigQuery branch is
        # an approximation.
        offset = int(round(q * 100))
        quantiles = exp.Anonymous(
            this="APPROX_QUANTILES",
            expressions=[expr, exp.Literal.number(100)],
        )
        return exp.Bracket(
            this=quantiles,
            expressions=[exp.Anonymous(this="OFFSET", expressions=[exp.Literal.number(offset)])],
        )

    def _emit_time_spine_with_policy(
        self,
        granularity: str,
        start: exp.Expression,
        end: exp.Expression,
        bucket_alias: str,
        *,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
        calendar: bool = False,
    ) -> exp.Expression:
        # SQLGlot's TIMESTAMPTZ is BigQuery TIMESTAMP; its TIMESTAMP is
        # BigQuery DATETIME. Calendar DATE buckets use the latter, zone-free
        # coordinate while timestamp axes retain actual instants.
        endpoint_type = "TIMESTAMP" if calendar else "TIMESTAMPTZ"
        start = exp.Cast(this=start.copy(), to=exp.DataType.build(endpoint_type))
        end = exp.Cast(this=end.copy(), to=exp.DataType.build(endpoint_type))
        calendar_grain = granularity in {"day", "week", "month", "quarter", "year"}
        element = exp.column("d")
        step = exp.Interval(this=exp.Literal.number(1), unit=exp.Var(this=granularity.upper()))
        if calendar_grain:

            def date_boundary(value: exp.Expression) -> exp.Expression:
                if not calendar:
                    value = exp.Anonymous(
                        this="DATETIME",
                        expressions=[value, exp.Literal.string(timezone or "UTC")],
                    )
                return self.bucket(
                    granularity,
                    exp.Cast(this=value, to=exp.DataType.build("DATE")),
                    "DATE",
                    week_start,
                )

            series = exp.Anonymous(
                this="GENERATE_DATE_ARRAY",
                expressions=[date_boundary(start.copy()), date_boundary(end.copy()), step],
            )
            bucket: exp.Expression = (
                exp.Cast(this=element, to=exp.DataType.build("TIMESTAMP"))
                if calendar
                else exp.Anonymous(
                    this="TIMESTAMP",
                    expressions=[element, exp.Literal.string(timezone or "UTC")],
                )
            )
        else:
            # TIMESTAMP_TRUNC is not idempotent around non-hour civil offset
            # changes. Sample real in-window instants and bucket them once,
            # rather than sampling already-truncated output coordinates.
            series = exp.Anonymous(
                this="GENERATE_TIMESTAMP_ARRAY",
                expressions=[start.copy(), end.copy(), step],
            )
            source = exp.Unnest(
                expressions=[series],
                alias=exp.TableAlias(columns=[exp.to_identifier("d")]),
            )
            samples = exp.Select().select(
                exp.alias_(element.copy(), "instant", copy=False), copy=False
            )
            if granularity != "second" and timezone not in {None, "UTC"}:
                intervals = _instant_spine_intervals(source, element, end)
                lo = exp.column("lo", table="intervals")
                hi = exp.column("hi", table="intervals")

                def offset(value: exp.Expression) -> exp.Expression:
                    return exp.Anonymous(
                        this="DATETIME_DIFF",
                        expressions=[
                            exp.Anonymous(
                                this="DATETIME",
                                expressions=[value.copy(), exp.Literal.string(timezone or "UTC")],
                            ),
                            exp.Anonymous(
                                this="DATETIME",
                                expressions=[value, exp.Literal.string("UTC")],
                            ),
                            exp.Var(this="SECOND"),
                        ],
                    )

                seconds_per_grain = {"minute": 60, "hour": 3600}[granularity]
                refined_step = exp.Interval(
                    this=exp.Case(
                        ifs=[
                            exp.If(
                                this=exp.NEQ(this=offset(lo.copy()), expression=offset(hi.copy())),
                                true=exp.Literal.number(1),
                            )
                        ],
                        default=exp.Literal.number(seconds_per_grain),
                    ),
                    unit=exp.Var(this="SECOND"),
                )
                samples = (
                    samples.from_(intervals, copy=False)
                    .join(
                        exp.Unnest(
                            expressions=[
                                exp.Anonymous(
                                    this="GENERATE_TIMESTAMP_ARRAY",
                                    expressions=[lo.copy(), hi.copy(), refined_step],
                                )
                            ],
                            alias=exp.TableAlias(columns=[exp.to_identifier("d")]),
                        ),
                        join_type="CROSS",
                        copy=False,
                    )
                    .where(
                        exp.LT(this=lo, expression=hi.copy()),
                        exp.LT(this=element.copy(), expression=hi),
                        copy=False,
                    )
                )
            else:
                samples = samples.from_(source, copy=False)
            samples = samples.where(
                exp.LT(this=start.copy(), expression=end.copy()),
                exp.GTE(this=element.copy(), expression=start.copy()),
                exp.LT(this=element, expression=end.copy()),
                copy=False,
            )
            final_sample = (
                exp.Select()
                .select(
                    exp.alias_(
                        exp.Anonymous(
                            this="TIMESTAMP_SUB",
                            expressions=[
                                end.copy(),
                                exp.Interval(
                                    this=exp.Literal.number(1), unit=exp.Var(this="MICROSECOND")
                                ),
                            ],
                        ),
                        "instant",
                        copy=False,
                    ),
                    copy=False,
                )
                .where(exp.LT(this=start.copy(), expression=end.copy()), copy=False)
            )
            return (
                exp.Select(distinct=exp.Distinct())
                .select(
                    exp.alias_(
                        self.trunc(
                            granularity,
                            exp.column("instant", table="instants"),
                            timezone,
                            week_start,
                        ),
                        bucket_alias,
                        copy=False,
                    ),
                    copy=False,
                )
                .from_(
                    exp.Subquery(
                        this=exp.Union(this=samples, expression=final_sample, distinct=False),
                        alias=exp.TableAlias(this=exp.to_identifier("instants")),
                    ),
                    copy=False,
                )
            )
        return (
            exp.Select(distinct=exp.Distinct())
            .select(exp.alias_(bucket, bucket_alias, copy=False), copy=False)
            .from_(
                exp.Unnest(
                    expressions=[series],
                    alias=exp.TableAlias(columns=[exp.to_identifier("d")]),
                ),
                copy=False,
            )
            .where(
                exp.LT(this=start.copy(), expression=end.copy()),
                exp.LT(this=bucket.copy(), expression=end.copy()),
                copy=False,
            )
        )


class SnowflakeDialect(_StdSqlDialect):
    """Snowflake convention. Placeholders render as ``:name``. ``ILIKE``
    and ``date_trunc`` are native to Snowflake — no transpilation needed."""

    dialect = Dialect.SNOWFLAKE

    def _emit_time_spine_with_policy(
        self,
        granularity: str,
        start: exp.Expression,
        end: exp.Expression,
        bucket_alias: str,
        *,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
        calendar: bool = False,  # noqa: ARG002
    ) -> exp.Expression:
        start = exp.Cast(this=start.copy(), to=exp.DataType.build("TIMESTAMP"))
        end = exp.Cast(this=end.copy(), to=exp.DataType.build("TIMESTAMP"))
        first = self.trunc(granularity, start.copy(), timezone, week_start)
        last = self.trunc(granularity, end.copy(), timezone, week_start)
        local_end: exp.Expression = end.copy()
        if timezone is not None:
            local_end = exp.AtTimeZone(this=local_end, zone=exp.Literal.string(timezone))
        bucket = exp.Anonymous(
            this="DATEADD",
            expressions=[
                exp.Var(this=granularity.upper()),
                exp.Anonymous(this="SEQ4", expressions=[]),
                first.copy(),
            ],
        )
        bucket_count = exp.Add(
            this=exp.Anonymous(
                this="DATEDIFF",
                expressions=[exp.Var(this=granularity.upper()), first, last],
            ),
            expression=exp.Literal.number(1),
        )
        generator = exp.Anonymous(
            this="GENERATOR",
            expressions=[
                exp.Kwarg(
                    this=exp.Column(this=exp.to_identifier("ROWCOUNT")),
                    expression=bucket_count,
                ),
            ],
        )
        table_func = exp.Anonymous(this="TABLE", expressions=[generator])
        inner = exp.Select(distinct=exp.Distinct()).select(
            exp.alias_(bucket, bucket_alias, copy=False), copy=False
        )
        inner = inner.from_(table_func, copy=False)
        return (
            exp.Select()
            .select(exp.column(bucket_alias), copy=False)
            .from_(
                exp.Subquery(
                    this=inner,
                    alias=exp.TableAlias(this=exp.to_identifier("generated")),
                ),
                copy=False,
            )
            .where(
                exp.LT(this=start.copy(), expression=end.copy()),
                exp.LT(this=exp.column(bucket_alias), expression=local_end.copy()),
                copy=False,
            )
        )


class _TranspilingSqlDialect(_StdSqlDialect):
    """Base for the R1 backends — engines sqlglot can transpile to from
    its canonical nodes (Redshift, Trino, Databricks, SQL Server, MySQL,
    Oracle).

    Where ``_StdSqlDialect`` pins ``date_trunc`` / ``PERCENTILE_CONT`` to
    ``exp.Anonymous`` (verbatim, no transpilation — correct for the five
    backends that share Postgres' spelling), this base emits the
    *canonical* sqlglot nodes (``exp.TimestampTrunc``, ``exp.PercentileCont``)
    so sqlglot's per-dialect renderer rewrites them to each engine's
    native idiom: ``DATE_TRUNC`` on Redshift/Trino/Databricks,
    ``DATETRUNC`` on SQL Server, the ``DATE_ADD`` trick on MySQL,
    ``TIMESTAMP_TRUNC`` on Oracle; percentile becomes ``APPROX_PERCENTILE``
    (Trino), ``PERCENTILE_APPROX`` (Databricks), or native
    ``PERCENTILE_CONT ... WITHIN GROUP`` (Redshift/Oracle/SQL Server/MySQL).

    ``placeholder`` / ``emit_contains`` / ``emit_source`` are inherited:
    ``placeholder_for`` already yields the right paramstyle per dialect
    (``%(name)s`` on Redshift, ``:name`` elsewhere), and sqlglot transpiles
    the ``ILIKE`` AST to ``LOWER(...) LIKE LOWER(...)`` where a backend
    lacks ``ILIKE``.

    ``emit_time_spine`` is deferred: the gap-fill row generator differs
    sharply per backend (sequence/UNNEST vs recursive CTE vs CONNECT BY)
    and is a separable follow-up — it raises ``NotImplementedError``."""

    def trunc(
        self,
        granularity: str,
        expr: exp.Expression,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
    ) -> exp.Expression:
        target = (
            expr
            if timezone is None
            else exp.AtTimeZone(this=expr, zone=exp.Literal.string(timezone))
        )

        def _tt(e: exp.Expression) -> exp.Expression:
            # exp.TimestampTrunc is sqlglot's canonical truncation node; the
            # renderer rewrites it to each dialect's native spelling on emit.
            return exp.TimestampTrunc(this=e, unit=exp.Var(this=granularity.upper()))

        if granularity == "week" and week_start == "sunday":
            return _sunday_from_monday_week(
                lambda e: exp.TimestampTrunc(this=e, unit=exp.Var(this="WEEK")), target
            )
        return _tt(target)

    def emit_percentile(self, q: float, expr: exp.Expression) -> exp.Expression:
        # The quantile is the *only* argument to PercentileCont; the column
        # lives in the WITHIN GROUP ordering. This is the shape sqlglot
        # transpiles correctly (Trino → APPROX_PERCENTILE(expr, q),
        # Databricks → PERCENTILE_APPROX, ANSI engines keep WITHIN GROUP).
        return exp.WithinGroup(
            this=exp.PercentileCont(this=exp.Literal.number(q)),
            expression=exp.Order(expressions=[exp.Ordered(this=expr)]),
        )

    def emit_time_spine(
        self,
        granularity: str,  # noqa: ARG002
        start: exp.Expression,  # noqa: ARG002
        end: exp.Expression,  # noqa: ARG002
        bucket_alias: str,  # noqa: ARG002
    ) -> exp.Expression:
        raise NotImplementedError(
            f"Time-spine (fill_nulls) emission is not yet implemented for "
            f"{self.dialect.value!r}. Each backend's row-generation idiom "
            "(sequence/UNNEST, recursive CTE, CONNECT BY) is a separate "
            "follow-up; gap-filling time series is unsupported on this "
            "dialect for now."
        )


class RedshiftDialect(_TranspilingSqlDialect):
    """Redshift convention. Placeholders render as ``%(name)s`` (psycopg2
    paramstyle); ``DATE_TRUNC`` and native ``PERCENTILE_CONT ... WITHIN
    GROUP`` are first-class."""

    dialect = Dialect.REDSHIFT


class TrinoDialect(_TranspilingSqlDialect):
    """Trino convention. Placeholders render as ``:name`` (the SQLAlchemy
    Trino paramstyle). Percentile transpiles to ``APPROX_PERCENTILE`` —
    an approximation, documented as such on ``AggLiteral``."""

    dialect = Dialect.TRINO


class DatabricksDialect(_TranspilingSqlDialect):
    """Databricks (Spark SQL) convention. Placeholders render as ``:name``.
    Percentile transpiles to ``PERCENTILE_APPROX`` — an approximation."""

    dialect = Dialect.DATABRICKS


class SqlServerDialect(_TranspilingSqlDialect):
    """SQL Server (T-SQL) — **experimental** (opt-in via
    ``experimental_dialects()``). ``date_trunc`` transpiles to
    ``DATETRUNC`` (SQL Server 2022+); percentile transpiles to
    ``PERCENTILE_CONT ... WITHIN GROUP``, which on real SQL Server is a
    *window* function (requires ``OVER()``) — verify on a live instance
    before relying on it."""

    dialect = Dialect.SQLSERVER
    group_by_position = False


class MySqlDialect(_TranspilingSqlDialect):
    """MySQL — **experimental** (opt-in via ``experimental_dialects()``).
    MySQL has no ``DATE_TRUNC``; sqlglot expands it to a
    ``DATE_ADD``/``TIMESTAMPDIFF`` trick. ``PERCENTILE_CONT`` is not native
    to MySQL — verify on a live instance before relying on it."""

    dialect = Dialect.MYSQL


class OracleDialect(_TranspilingSqlDialect):
    """Oracle — **experimental** (opt-in via ``experimental_dialects()``).
    sqlglot emits ``TIMESTAMP_TRUNC`` (Oracle's native truncation is
    ``TRUNC(date, fmt)``) and native ``PERCENTILE_CONT ... WITHIN GROUP``
    — verify the truncation spelling on a live instance before relying
    on it."""

    dialect = Dialect.ORACLE
    group_by_position = False


class ClickHouseDialect:
    """ClickHouse convention. Placeholders are typed (``{name:Type}``);
    truncation uses the ``toStartOf<Hour|Day|Week|Month>`` family;
    ``contains`` passes the raw substring and emits
    ``positionCaseInsensitive``."""

    dialect = Dialect.CLICKHOUSE
    group_by_position = True

    def placeholder(self, name: str, dim_type: str) -> exp.Placeholder:
        return placeholder_for(name, dim_type, Dialect.CLICKHOUSE)

    def trunc(
        self,
        granularity: str,
        expr: exp.Expression,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
    ) -> exp.Expression:
        # ``exp.Anonymous`` keeps sqlglot from transpiling
        # ``toStartOfHour(...)`` into the canonical ``dateTrunc('HOUR', ...)``
        # form. The emitted SQL preserves the ClickHouse-idiomatic name.
        # ClickHouse's ``toStartOf*`` family takes an optional timezone as
        # its second argument.
        args: list[exp.Expression] = [expr]
        if granularity == "week":
            # ``toStartOfWeek(t, mode[, tz])`` — mode 1 = Monday-first,
            # 0 = Sunday-first. Pass it explicitly so the boundary matches
            # the other dialects (a bare ``toStartOfWeek`` defaults to
            # Sunday, out of step with the Monday-native ``date_trunc``).
            args.append(exp.Literal.number(1 if week_start == "monday" else 0))
        if timezone is not None:
            args.append(exp.Literal.string(timezone))
        return exp.Anonymous(this=_CH_TRUNC[granularity], expressions=args)

    def emit_percentile(self, q: float, expr: exp.Expression) -> exp.Expression:
        # ClickHouse's ``quantile(q)(expr)`` is the curried form — the
        # quantile parameter applies to the function itself, and the
        # column expression is the only positional argument. sqlglot has
        # no native node for parametric functions; emit via Anonymous
        # so the ClickHouse-idiomatic shape survives unmolested.
        return exp.Anonymous(
            this=f"quantile({q})",
            expressions=[expr],
        )

    def emit_contains(self, field: exp.Expression, value: str, bind: ParamBinder) -> exp.Expression:
        ph = bind(value, "string")
        pos = exp.Anonymous(this="positionCaseInsensitive", expressions=[field, ph])
        return exp.GT(this=pos, expression=exp.Literal.number(0))

    def emit_source(
        self,
        cube: Cube,
        catalog: dict[str, Cube],  # noqa: ARG002
        resolve_sql: SqlResolver,
    ) -> exp.Expression:
        return _aliased_source(cube, resolve_sql)

    def emit_time_spine(
        self,
        granularity: str,
        start: exp.Expression,
        end: exp.Expression,
        bucket_alias: str,
    ) -> exp.Expression:
        return self._emit_time_spine_with_policy(granularity, start, end, bucket_alias)

    def _emit_time_spine_with_policy(
        self,
        granularity: str,
        start: exp.Expression,
        end: exp.Expression,
        bucket_alias: str,
        *,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
        calendar: bool = False,
    ) -> exp.Expression:
        timestamp_type = exp.DataType.build(
            "DateTime64(6)" if timezone is None else f"DateTime64(6, '{timezone}')",
            dialect="clickhouse",
        )
        start = exp.Cast(this=start.copy(), to=timestamp_type.copy())
        end = exp.Cast(this=end.copy(), to=timestamp_type.copy())

        def boundary(value: exp.Expression) -> exp.Expression:
            if calendar and granularity in {"day", "week", "month", "quarter", "year"}:
                return _clickhouse_calendar_bucket(
                    granularity,
                    exp.Cast(
                        this=value,
                        to=exp.DataType.build("Date32", dialect="clickhouse"),
                    ),
                    week_start,
                )
            return exp.Cast(
                this=self.trunc(granularity, value, timezone, week_start),
                to=timestamp_type.copy(),
            )

        first = boundary(start.copy())
        last = boundary(end.copy())
        count = exp.Anonymous(
            this="greatest",
            expressions=[
                exp.Literal.number(0),
                exp.Add(
                    this=exp.Anonymous(
                        this="dateDiff",
                        expressions=[exp.Literal.string(granularity), first.copy(), last],
                    ),
                    expression=exp.Literal.number(1),
                ),
            ],
        )
        bucket = exp.Anonymous(
            this={
                "second": "addSeconds",
                "minute": "addMinutes",
                "hour": "addHours",
                "day": "addDays",
                "week": "addWeeks",
                "month": "addMonths",
                "quarter": "addQuarters",
                "year": "addYears",
            }[granularity],
            expressions=[first, exp.column("number")],
        )
        # The SQL AST may annotate temporal casts as Nullable even though
        # both bound endpoints are non-NULL. numbers() requires a concrete
        # unsigned row count, not that incidental nullable expression type.
        count_type = exp.DataType.build("UInt64", dialect="clickhouse")
        count_type.set("nullable", False)
        row_count = exp.Cast(this=count, to=count_type)
        return (
            exp.Select()
            .select(exp.alias_(bucket, bucket_alias, copy=False), copy=False)
            .from_(exp.Anonymous(this="numbers", expressions=[row_count]), copy=False)
            .where(
                exp.LT(this=start.copy(), expression=end.copy()),
                exp.LT(this=bucket.copy(), expression=end.copy()),
                copy=False,
            )
        )

    def emit_null_safe_eq(
        self,
        left: exp.Expression,
        right: exp.Expression,
        value_type: str,  # noqa: ARG002
    ) -> exp.Expression:
        return exp.NullSafeEQ(this=left, expression=right)


class MetaDialect:
    """Reflection cubes — materialised as a ``VALUES`` subquery at compile
    time. Inherits Postgres parameter and truncation conventions for the
    (rare) cases the compiler emits one against a META cube."""

    dialect = Dialect.META
    group_by_position = True

    def placeholder(self, name: str, dim_type: str) -> exp.Placeholder:
        return placeholder_for(name, dim_type, Dialect.META)

    def trunc(
        self,
        granularity: str,
        expr: exp.Expression,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
    ) -> exp.Expression:
        # META cubes are caller-constructed VALUES tables; a timezone is
        # rarely meaningful here, but honour it via the same ``AT TIME
        # ZONE`` shift the Postgres convention uses so the Protocol stays
        # uniform.
        target = (
            expr
            if timezone is None
            else exp.AtTimeZone(this=expr, zone=exp.Literal.string(timezone))
        )
        if granularity == "week" and week_start == "sunday":
            return _sunday_from_monday_week(
                lambda e: exp.Anonymous(
                    this="date_trunc", expressions=[exp.Literal.string("week"), e]
                ),
                target,
            )
        return exp.Anonymous(
            this="date_trunc",
            expressions=[exp.Literal.string(granularity), target],
        )

    def emit_percentile(self, q: float, expr: exp.Expression) -> exp.Expression:
        # META cubes are caller-constructed VALUES tables and don't
        # carry numeric measures in practice — but satisfy the protocol
        # with the ANSI shape so a percentile measure on a META cube
        # doesn't crash the dialect lookup.
        return exp.WithinGroup(
            this=exp.Anonymous(this="PERCENTILE_CONT", expressions=[exp.Literal.number(q)]),
            expression=exp.Order(expressions=[exp.Ordered(this=expr)]),
        )

    def emit_contains(self, field: exp.Expression, value: str, bind: ParamBinder) -> exp.Expression:
        ph = bind(f"%{value}%", "string")
        return exp.ILike(this=field, expression=ph)

    def emit_source(
        self,
        cube: Cube,
        catalog: dict[str, Cube],
        resolve_sql: SqlResolver,  # noqa: ARG002
    ) -> exp.Expression:
        return _meta_subquery(cube, catalog)

    def emit_time_spine(
        self,
        granularity: str,  # noqa: ARG002
        start: exp.Expression,  # noqa: ARG002
        end: exp.Expression,  # noqa: ARG002
        bucket_alias: str,  # noqa: ARG002
    ) -> exp.Expression:
        raise NotImplementedError("Time spine emission is not applicable to META reflection cubes.")

    def emit_null_safe_eq(
        self,
        left: exp.Expression,
        right: exp.Expression,
        value_type: str,  # noqa: ARG002
    ) -> exp.Expression:
        return exp.NullSafeEQ(this=left, expression=right)


def _builtin_clickhouse_time_codec(strategy: DialectStrategy) -> bool:
    placeholder_method = strategy.placeholder
    return (
        isinstance(getattr(placeholder_method, "__self__", None), ClickHouseDialect)
        and getattr(placeholder_method, "__func__", None) is ClickHouseDialect.placeholder
    )


def _instant_spine_intervals(
    source: exp.Expression, instant: exp.Expression, end: exp.Expression
) -> exp.Subquery:
    """Bound coarse instant intervals without overflowing a final endpoint."""
    successor = exp.Window(
        this=exp.Lead(this=instant.copy()),
        order=exp.Order(expressions=[exp.Ordered(this=instant.copy())]),
    )
    return exp.Subquery(
        this=(
            exp.Select()
            .select(
                exp.alias_(instant.copy(), "lo", copy=False),
                exp.alias_(
                    exp.Anonymous(this="COALESCE", expressions=[successor, end.copy()]),
                    "hi",
                    copy=False,
                ),
                copy=False,
            )
            .from_(source, copy=False)
            .where(exp.LT(this=instant.copy(), expression=end.copy()), copy=False)
        ),
        alias=exp.TableAlias(this=exp.to_identifier("intervals")),
    )


def _clickhouse_calendar_bucket(
    granularity: str, value: exp.Expression, week_start: WeekStartLiteral
) -> exp.Expression:
    # DateTime64 must be the INPUT to dateTrunc: toStartOfMonth/Week/etc.
    # can return narrow Date even for a Date32 input under default settings.
    timestamp_type = exp.DataType.build("DateTime64(6)", dialect="clickhouse")
    value = exp.Cast(this=value, to=timestamp_type.copy())
    if granularity != "day":
        if granularity == "week" and week_start == "sunday":
            return exp.Cast(
                this=_sunday_from_monday_week(
                    lambda target: exp.Anonymous(
                        this="dateTrunc",
                        expressions=[exp.Literal.string("week"), target],
                    ),
                    value,
                ),
                to=timestamp_type,
            )
        value = exp.Anonymous(
            this="dateTrunc", expressions=[exp.Literal.string(granularity), value]
        )
    return exp.Cast(this=value, to=timestamp_type)


def calendar_time_bucket(
    strategy: DialectStrategy,
    granularity: str,
    value: exp.Expression,
    week_start: WeekStartLiteral,
) -> exp.Expression:
    """DATE buckets are calendar coordinates, not session-zoned instants."""
    trunc_method = strategy.trunc
    owner = getattr(trunc_method, "__self__", None)
    if (
        isinstance(owner, ClickHouseDialect)
        and getattr(trunc_method, "__func__", None) is ClickHouseDialect.trunc
    ):
        return _clickhouse_calendar_bucket(granularity, value, week_start)
    if (
        isinstance(owner, BigQueryDialect)
        and getattr(trunc_method, "__func__", None) is BigQueryDialect.trunc
    ):
        return owner.bucket(
            granularity,
            exp.Cast(this=value, to=exp.DataType.build("TIMESTAMP")),
            "DATETIME",
            week_start,
        )
    return strategy.trunc(
        granularity,
        exp.Cast(this=value, to=exp.DataType.build("TIMESTAMP")),
        week_start=week_start,
    )


def date_window_coordinates(
    strategy: DialectStrategy,
    value: exp.Expression,
    bounds: tuple[str, str],
    bind: ParamBinder,
) -> tuple[exp.Expression, exp.Expression, exp.Expression]:
    """Lower only DATE TimeWindows, leaving flat filters and custom codecs alone."""
    if _builtin_clickhouse_time_codec(strategy):
        endpoints: list[exp.Expression] = []
        for endpoint in bounds:
            try:
                instant = parse_microsecond_instant(endpoint).astimezone(UTC)
                delta = instant - _UTC_EPOCH
            except (ValueError, OverflowError):
                raise ContractError(
                    "DATE TimeWindow requires representable UTC endpoints.",
                    reason="time_window_unrepresentable",
                    stage="compile",
                ) from None
            # Integer arithmetic preserves every microsecond and the complete
            # Date/Date32 range. Neither DateTime's 32-bit seconds nor a floating
            # epoch conversion can represent that contract.
            micros = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
            placeholder = bind(micros, "time")
            placeholder.set("kind", "Int64")
            endpoints.append(placeholder)
        coordinate = exp.Mul(
            this=exp.Anonymous(this="toInt64", expressions=[value]),
            expression=exp.Literal.number(86_400_000_000),
        )
        return coordinate, endpoints[0], endpoints[1]
    return (
        value,
        exp.Cast(this=bind(bounds[0], "time"), to=exp.DataType.build("TIMESTAMP")),
        exp.Cast(this=bind(bounds[1], "time"), to=exp.DataType.build("TIMESTAMP")),
    )


def bind_time_window_endpoint(
    strategy: DialectStrategy, value: str, bind: ParamBinder
) -> exp.Expression:
    """Bind an instant without DateTime's clock, precision or parser limits.

    Ordinary filters and programmer-owned codecs keep their existing contract.
    The builtin PostgreSQL and DuckDB codecs make naive bounds explicitly UTC
    without changing their fractional precision or column-inferred type.
    The builtin ClickHouse codec lowers exact UTC microseconds into an explicitly
    UTC DateTime64 expression, shared by predicates and spines.
    """
    placeholder_method = strategy.placeholder
    owner = getattr(placeholder_method, "__self__", None)
    if (
        isinstance(owner, (PostgresDialect, DuckDBDialect))
        and getattr(placeholder_method, "__func__", None) is _StdSqlDialect.placeholder
    ):
        # Bound builtin delegates retain the same codec ownership even through
        # a structural wrapper. A custom placeholder implementation stays raw.
        return bind(utc_naive_endpoint(value), "time")
    if not _builtin_clickhouse_time_codec(strategy):
        return bind(value, "time")
    try:
        instant = parse_microsecond_instant(value).astimezone(UTC)
        if not 1900 <= instant.year <= 2299:
            raise ValueError
        delta = instant - _UTC_EPOCH
    except (ValueError, OverflowError):
        raise ContractError(
            "TimeWindow exceeds ClickHouse's representable UTC timestamp range.",
            reason="time_window_unrepresentable",
            stage="compile",
        ) from None
    micros = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    placeholder = bind(micros, "time")
    placeholder.set("kind", "Int64")
    return exp.Anonymous(
        this="fromUnixTimestamp64Micro",
        expressions=[placeholder, exp.Literal.string("UTC")],
    )


def bind_spine_endpoint(
    strategy: DialectStrategy, value: str, bind: ParamBinder, *, calendar: bool
) -> exp.Expression:
    if calendar and _builtin_clickhouse_time_codec(strategy):
        try:
            instant = parse_microsecond_instant(value).astimezone(UTC)
            supported = 1900 <= instant.year <= 2299
        except (ValueError, OverflowError):
            supported = False
        if not supported:
            raise ContractError(
                "Dense DATE filling exceeds ClickHouse's calendar timestamp range. "
                "Use supported bounds or omit fill_nulls_with.",
                reason="time_spine_backend_range",
                stage="compile",
            ) from None
        # Bind exact text before the DateTime64 cast; a DateTime placeholder
        # would reject fractional seconds or wrap a supported high DATE first.
        return bind(value, "string")
    if calendar:
        return bind(value, "time")
    return bind_time_window_endpoint(strategy, value, bind)


def emit_time_spine(
    strategy: DialectStrategy,
    granularity: str,
    start: exp.Expression,
    end: exp.Expression,
    bucket_alias: str,
    *,
    timezone: str | None,
    week_start: WeekStartLiteral,
    calendar: bool,
) -> exp.Expression:
    """Pass policy to built-ins without extending the structural dialect protocol.

    A custom/structural four-argument emitter remains authoritative. Inherited
    built-in emitters use the instance's trunc override as before.
    """
    method = strategy.emit_time_spine
    if getattr(method, "__func__", None) in (
        _StdSqlDialect.emit_time_spine,
        ClickHouseDialect.emit_time_spine,
    ):
        # A structural wrapper can expose a builtin bound delegate without
        # exposing its private extension. The method's owner, not the wrapper,
        # owns that implementation; custom four-argument overrides still take
        # the authoritative public path below.
        owner = getattr(method, "__self__", None)
        if (
            not calendar
            and timezone is None
            and getattr(owner, "dialect", None)
            in (Dialect.POSTGRES, Dialect.DUCKDB, Dialect.CLICKHOUSE, Dialect.SNOWFLAKE)
        ):
            # A timestamp's physical/session clock is not declared by the
            # logical type. UTC bounds alone cannot establish the bucket clock;
            # even a session-zoned match can lose an ambiguous DST hour.
            # BigQuery's builtin timestamp clock is UTC. Custom public spine
            # emitters retain their own policy through the separate path below.
            raise ContractError(
                "Dense timestamp filling requires an explicit cube timezone.",
                reason="time_spine_clock_unproven",
                stage="compile",
            )
        emit = cast(
            Callable[..., exp.Expression],
            getattr(owner, "_emit_time_spine_with_policy"),  # noqa: B009
        )
        return emit(
            granularity,
            start,
            end,
            bucket_alias,
            timezone=timezone,
            week_start=week_start,
            calendar=calendar,
        )
    spine = method(granularity, start, end, bucket_alias)
    # Even legacy custom generators must not add a bucket to an empty interval.
    return (
        exp.Select()
        .select(exp.Star())
        .from_(
            exp.Subquery(
                this=spine,
                alias=exp.TableAlias(this=exp.to_identifier("generated")),
            ),
            copy=False,
        )
        .where(
            exp.LT(
                this=exp.Cast(this=start.copy(), to=exp.DataType.build("TIMESTAMP")),
                expression=exp.Cast(this=end.copy(), to=exp.DataType.build("TIMESTAMP")),
            ),
            copy=False,
        )
    )


# ---------------------------------------------------------------------------
# Registry + DI hybrid
# ---------------------------------------------------------------------------


_DEFAULTS: dict[Dialect, DialectStrategy] = {
    Dialect.POSTGRES: PostgresDialect(),
    Dialect.CLICKHOUSE: ClickHouseDialect(),
    Dialect.META: MetaDialect(),
    Dialect.DUCKDB: DuckDBDialect(),
    Dialect.BIGQUERY: BigQueryDialect(),
    Dialect.SNOWFLAKE: SnowflakeDialect(),
    # R1 first-class analytics engines.
    Dialect.REDSHIFT: RedshiftDialect(),
    Dialect.TRINO: TrinoDialect(),
    Dialect.DATABRICKS: DatabricksDialect(),
}


# R1 experimental OLTP engines. Deliberately NOT in ``_DEFAULTS`` — sqlglot
# transpiles their date_trunc / percentile to best-effort forms we can't
# exercise in CI (no live instances). Callers opt in via
# ``experimental_dialects()`` passed through the ``dialects=`` override.
_EXPERIMENTAL: dict[Dialect, DialectStrategy] = {
    Dialect.SQLSERVER: SqlServerDialect(),
    Dialect.MYSQL: MySqlDialect(),
    Dialect.ORACLE: OracleDialect(),
}


def experimental_dialects() -> dict[Dialect, DialectStrategy]:
    """Opt-in strategies for the SQL Server / MySQL / Oracle backends.

    These OLTP engines lack the native ``date_trunc`` / percentile idioms
    of the analytics backends, so sqlglot transpiles them to best-effort
    forms that aren't exercised in CI (no live instances to run against).
    They are kept out of the default registry; enable them explicitly by
    passing the returned dict through the compiler's ``dialects=``
    override::

        from semql.backend import experimental_dialects

        out = compile_query(q, catalog, dialects=experimental_dialects())

    Verify the emitted SQL against a live instance before relying on it.
    Returns a fresh dict each call, so callers can mutate / merge freely.
    """
    return dict(_EXPERIMENTAL)


def dialect_for(
    dialect: Dialect,
    overrides: dict[Dialect, DialectStrategy] | None = None,
) -> DialectStrategy:
    """Look up the dialect for ``backend``, honouring ``overrides``.

    Callers (tests, downstream packages) can pass ``overrides`` to
    swap in a different dialect without touching the global registry —
    e.g. a ``RecordingDialect`` for delegation tests, or a custom
    ``SnowflakeDialect`` shipped from outside this repo.
    """
    if overrides is not None and dialect in overrides:
        return overrides[dialect]
    if dialect in _DEFAULTS:
        return _DEFAULTS[dialect]
    if dialect in _EXPERIMENTAL:
        raise KeyError(
            f"{dialect!r} is an experimental dialect and is not registered "
            "by default. Enable it by passing `experimental_dialects()` "
            "through the compiler's `dialects=` override."
        )
    raise KeyError(
        f"No registered DialectStrategy for {dialect!r}. "
        "Pass one via the `dialects` kwarg on compile_query."
    )


def render(node: exp.Expression, dialect: Dialect) -> str:
    """Render a sqlglot node as the dialect-canonical SQL for ``backend``.

    ``normalize_functions=False`` keeps function names verbatim (so an
    ``exp.Anonymous(this="date_trunc")`` emits ``date_trunc(...)`` rather
    than ``DATE_TRUNC(...)``) — the existing assertions and the
    production code that consumes our SQL both expect the lowercase
    form."""
    return node.sql(
        dialect=sqlglot_dialect_for(dialect),
        pretty=False,
        normalize_functions=False,
    )


__all__ = [
    "DialectStrategy",
    "BigQueryDialect",
    "ClickHouseDialect",
    "DatabricksDialect",
    "DuckDBDialect",
    "MetaDialect",
    "MySqlDialect",
    "OracleDialect",
    "ParamBinder",
    "PostgresDialect",
    "RedshiftDialect",
    "SnowflakeDialect",
    "SqlResolver",
    "SqlServerDialect",
    "TrinoDialect",
    "render",
    "dialect_for",
    "experimental_dialects",
]
