# pyright: reportPrivateImportUsage=false
"""Dialect DI tests: prove that compile.py actually delegates, and
that callers can swap in a custom dialect.

Without these the dialect extraction can regress silently —
compile.py could grow an inline dialect branch and the existing
test_compile assertions wouldn't catch it.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, cast

import pytest
from semql import Cube, DecimalLiteral, Dimension, Filter, Measure, SemanticQuery, TimeWindow, View
from semql.backend import (
    ClickHouseDialect,
    DialectStrategy,
    ParamBinder,
    PostgresDialect,
    SqlResolver,
)
from semql.compile import compile_query
from semql.model import Dialect, DimTypeLiteral, WeekStartLiteral
from sqlglot import exp


def _as_dialect_map(
    s: object, dialect: Dialect = Dialect.POSTGRES
) -> dict[Dialect, DialectStrategy]:
    """Helper: cast a structurally-conformant dialect into the
    Protocol-typed dict the compiler accepts. mypy can't infer Protocol
    conformance inside a dict literal, so we name it here once."""
    return {dialect: cast(DialectStrategy, s)}


@dataclass
class RecordingDialect:
    """Wraps a real dialect and records every method call. The wrapped
    dialect still does the actual work, so the compiler output is
    unchanged."""

    inner: DialectStrategy
    placeholder_calls: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    trunc_calls: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    contains_calls: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    source_calls: list[str] = field(default_factory=list[str])

    @property
    def dialect(self) -> Dialect:
        return self.inner.dialect

    def placeholder(self, name: str, dim_type: str) -> exp.Placeholder:
        self.placeholder_calls.append((name, dim_type))
        return self.inner.placeholder(name, dim_type)

    def trunc(
        self,
        granularity: str,
        e: exp.Expression,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
    ) -> exp.Expression:
        # Stringify the expression for the recorded call so assertions stay
        # readable. The inner dialect still drives the actual node shape.
        self.trunc_calls.append((granularity, e.sql(dialect="postgres")))
        return self.inner.trunc(granularity, e, timezone, week_start)

    def emit_null_safe_eq(
        self, left: exp.Expression, right: exp.Expression, value_type: str
    ) -> exp.Expression:
        return self.inner.emit_null_safe_eq(left, right, value_type)

    def emit_contains(
        self,
        f: exp.Expression,
        value: str,
        bind: ParamBinder,
    ) -> exp.Expression:
        self.contains_calls.append((f.sql(dialect="postgres"), value))
        return self.inner.emit_contains(f, value, bind)

    def emit_source(
        self,
        cube: Cube,
        catalog: dict[str, Cube],
        resolve_sql: SqlResolver,
    ) -> exp.Expression:
        self.source_calls.append(cube.name)
        return self.inner.emit_source(cube, catalog, resolve_sql)


def _orders_catalog() -> dict[str, Cube]:
    orders = Cube(
        name="orders",
        dialect=Dialect.POSTGRES,
        table="public.orders",
        alias="o",
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum", unit="currency"),
            Measure(name="count", sql="*", agg="count", unit="count"),
        ],
        dimensions=[Dimension(name="region", sql="{o}.region", type="string")],
    )
    return {"orders": orders}


def test_compiler_delegates_placeholder_for_filter_value() -> None:
    rec = RecordingDialect(PostgresDialect())
    q = SemanticQuery(
        measures=["orders.count"],
        filters=[Filter(dimension="orders.region", op="eq", values=["us"])],
    )
    compile_query(q, _orders_catalog(), dialects=_as_dialect_map(rec))
    assert rec.placeholder_calls == [("p0", "string")]


def test_compiler_delegates_trunc_only_when_granularity_set() -> None:
    rec = RecordingDialect(PostgresDialect())
    catalog = _orders_catalog()
    orders = catalog["orders"]
    # Add a time dimension to exercise trunc().
    catalog["orders"] = orders.model_copy(
        update={
            "time_dimensions": [
                __import__("semql").TimeDimension(name="created_at", sql="{o}.created_at"),
            ],
        }
    )

    # Without granularity → no trunc call.
    compile_query(
        SemanticQuery(
            measures=["orders.count"],
            time_dimension=TimeWindow(
                dimension="orders.created_at", range=("2026-01-01", "2026-02-01")
            ),
        ),
        catalog,
        dialects=_as_dialect_map(rec),
    )
    assert rec.trunc_calls == []

    # With granularity → exactly one trunc call (SELECT projection;
    # GROUP BY reuses the alias by default).
    rec2 = RecordingDialect(PostgresDialect())
    compile_query(
        SemanticQuery(
            measures=["orders.count"],
            time_dimension=TimeWindow(
                dimension="orders.created_at",
                granularity="day",
                range=("2026-01-01", "2026-02-01"),
            ),
        ),
        catalog,
        dialects=_as_dialect_map(rec2),
    )
    assert len(rec2.trunc_calls) == 1
    assert rec2.trunc_calls[0][0] == "day"


def test_compiler_delegates_emit_contains_only_when_op_is_contains() -> None:
    rec = RecordingDialect(PostgresDialect())
    q = SemanticQuery(
        measures=["orders.count"],
        filters=[Filter(dimension="orders.region", op="eq", values=["us"])],
    )
    compile_query(q, _orders_catalog(), dialects=_as_dialect_map(rec))
    assert rec.contains_calls == []

    rec2 = RecordingDialect(PostgresDialect())
    q2 = SemanticQuery(
        measures=["orders.count"],
        filters=[Filter(dimension="orders.region", op="contains", values=["us"])],
    )
    compile_query(q2, _orders_catalog(), dialects=_as_dialect_map(rec2))
    assert len(rec2.contains_calls) == 1
    # field is the resolved AST stringified; alias substitution already happened.
    assert rec2.contains_calls[0] == ("o.region", "us")


def test_compiler_delegates_emit_source_for_every_from_cube() -> None:
    rec = RecordingDialect(PostgresDialect())
    q = SemanticQuery(measures=["orders.count"])
    compile_query(q, _orders_catalog(), dialects=_as_dialect_map(rec))
    assert rec.source_calls == ["orders"]


# ---------------------------------------------------------------------------
# Dialect-override test — third-party backend pattern. Documents the
# DI surface for a downstream Snowflake / BigQuery adapter.
# ---------------------------------------------------------------------------


class _FakeSnowflakeDialect:
    dialect = Dialect.SNOWFLAKE

    def placeholder(self, name: str, dim_type: str) -> exp.Placeholder:  # noqa: ARG002
        # Snowflake convention is ``:name`` — stash that as the raw form
        # by leaving the placeholder un-kinded (sqlglot's Snowflake
        # generator already emits ``:name`` for un-kinded Placeholders).
        return exp.Placeholder(this=name)

    def trunc(
        self,
        granularity: str,
        expr: exp.Expression,
        timezone: str | None = None,
        week_start: WeekStartLiteral = "monday",
    ) -> exp.Expression:
        return exp.Anonymous(
            this="DATE_TRUNC",
            expressions=[exp.Literal.string(granularity.upper()), expr],
        )

    def emit_contains(
        self,
        field: exp.Expression,
        value: str,
        bind: ParamBinder,
    ) -> exp.Expression:
        ph = bind(value, "string")
        return exp.Anonymous(this="CONTAINS", expressions=[field, ph])

    def emit_source(
        self,
        cube: Cube,
        catalog: dict[str, Cube],  # noqa: ARG002
        resolve_sql: SqlResolver,
    ) -> exp.Expression:
        resolved = resolve_sql(cube.table)
        tbl = exp.to_table(resolved)
        tbl.set("alias", exp.TableAlias(this=exp.to_identifier(cube.alias)))
        return tbl


def test_third_party_strategy_through_override_kwarg() -> None:
    """A downstream Snowflake adapter only needs to define a dialect
    and pass it via ``dialects={...}`` — no fork of semql required."""
    orders = Cube(
        name="orders",
        dialect=Dialect.SNOWFLAKE,
        table="orders",
        alias="o",
        measures=[Measure(name="count", sql="*", agg="count", unit="count")],
        dimensions=[Dimension(name="region", sql="{o}.region", type="string")],
    )
    catalog = {"orders": orders}
    out = compile_query(
        SemanticQuery(
            measures=["orders.count"],
            filters=[Filter(dimension="orders.region", op="eq", values=["us"])],
        ),
        catalog,
        dialects=_as_dialect_map(_FakeSnowflakeDialect(), dialect=Dialect.SNOWFLAKE),
    )
    # The Snowflake placeholder convention (`:name`) shows up in the SQL.
    assert ":p0" in out.sql
    assert out.params == {"p0": "us"}


class _ExactDecimalClickHouse(ClickHouseDialect):
    def placeholder(self, name: str, dim_type: str) -> exp.Placeholder:
        if dim_type == "number":
            return exp.Placeholder(this=name, kind="Decimal(38, 0)")
        return super().placeholder(name, dim_type)


@pytest.mark.parametrize("value", [9007199254740993, DecimalLiteral(value="9007199254740993")])
def test_custom_clickhouse_numeric_codec_remains_in_executable_binding_contract(
    value: int | DecimalLiteral,
) -> None:
    cube = Cube(
        name="lookup",
        table="lookup",
        alias="l",
        dialect=Dialect.CLICKHOUSE,
        dimensions=[Dimension(name="tenant", sql="{l}.tenant", type="number")],
        required_filters=["tenant"],
    )
    compiled = compile_query(
        SemanticQuery(
            dimensions=["lookup.tenant"],
            filters=[Filter(dimension="lookup.tenant", op="eq", values=[value])],
        ),
        {"lookup": cube},
        dialects={Dialect.CLICKHOUSE: _ExactDecimalClickHouse()},
    )
    assert compiled.binding_requirements is not None
    (requirement,) = compiled.binding_requirements
    assert requirement.logical_type == "number"
    assert requirement.driver_type is not None
    assert exp.DataType.build(requirement.driver_type, dialect="clickhouse") == exp.DataType.build(
        "Decimal(38, 0)", dialect="clickhouse"
    )
    bound = compiled.params[requirement.name]
    if isinstance(value, DecimalLiteral):
        assert isinstance(bound, Decimal)
        assert bound == Decimal(value.value)
    else:
        assert isinstance(bound, int)
        assert bound == value


def test_clickhouse_extreme_decimal_exponents_have_bounded_compile_refusals() -> None:
    # Run the public compiler in a resource/deadline-bounded child so a
    # regression cannot allocate an exponent-sized integer in the test runner.
    source = textwrap.dedent(
        """
        import sys
        import pytest
        from semql import (
            CompileError, Cube, DecimalLiteral, Dialect, Dimension, Filter,
            Join, Measure, SemanticQuery, compile_federated_query, compile_query,
        )

        if sys.platform != "win32":
            import resource
            # Darwin may reject RLIMIT_DATA despite reporting an unlimited hard limit.
            if sys.platform == "linux":
                resource.setrlimit(resource.RLIMIT_DATA, (256 * 1024**2, 256 * 1024**2))
            resource.setrlimit(resource.RLIMIT_CPU, (3, 3))

        lookup = Cube(
            name="lookup", table="lookup", alias="l", dialect=Dialect.CLICKHOUSE,
            dimensions=[
                Dimension(name="id", sql="{l}.id", type="number"),
                Dimension(name="tenant", sql="{l}.tenant", type="number"),
            ],
            required_filters=["tenant"],
        )
        facts = Cube(
            name="facts", table="facts", alias="f", dialect=Dialect.DUCKDB,
            dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
            measures=[Measure(name="n", sql="*", agg="count")],
            joins=[Join(to="lookup", on="{f}.id = {l}.id", relationship="many_to_one")],
        )
        for value in (
            DecimalLiteral(value="1e1000000000"),
            DecimalLiteral(value="-1e1000000000"),
            -(1 << 255) - 1,
            1 << 256,
        ):
            query = SemanticQuery(
                dimensions=["lookup.id"],
                filters=[Filter(dimension="lookup.tenant", op="eq", values=[value])],
            )
            with pytest.raises(CompileError, match="exact Int256/UInt256 parameter range"):
                compile_query(query, {"lookup": lookup})
            for mode in ("distributive", "raw_rows"):
                foreign = query.model_copy(update={
                    "dimensions": ["facts.id"], "measures": ["facts.n"],
                })
                with pytest.raises(CompileError, match="exact Int256/UInt256 parameter range"):
                    compile_federated_query(foreign, {"facts": facts, "lookup": lookup}, mode=mode)
        for literal in ("1e-1000000000", "-1e-1000000000"):
            query = SemanticQuery(
                dimensions=["facts.id"], measures=["facts.n"],
                filters=[Filter(
                    dimension="lookup.tenant", op="eq", values=[DecimalLiteral(value=literal)],
                )],
            )
            for mode in ("distributive", "raw_rows"):
                with pytest.raises(CompileError, match="requires a filter on 'tenant'"):
                    compile_federated_query(query, {"facts": facts, "lookup": lookup}, mode=mode)
        """
    )
    subprocess.run(
        [sys.executable, "-c", source],
        check=True,
        timeout=8,
    )


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize(
    ("sql", "dim_type", "value"),
    [
        ("0", "number", 0),
        ("-7", "number", -7),
        ("(3)", "number", 3),
        ("'bucket'", "string", "bucket"),
        ("TRUE", "bool", True),
        ("FALSE", "bool", False),
        ("NULL", "number", None),
    ],
)
def test_structural_wrapper_keeps_literal_grouping_nonordinal(
    empty: bool, sql: str, dim_type: DimTypeLiteral, value: object
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _orders_catalog()
    catalog["orders"] = catalog["orders"].model_copy(
        update={
            "table": "orders",
            "dimensions": [Dimension(name="bucket", sql=sql, type=dim_type)],
            "base_predicate": "1 = 0" if empty else None,
        }
    )
    rec = RecordingDialect(PostgresDialect())
    compiled = compile_query(
        SemanticQuery(dimensions=["public.bucket"], measures=["orders.count"]),
        catalog,
        views={"public": View(name="public", fields={"bucket": "orders.bucket"})},
        dialects=_as_dialect_map(rec),
    )
    # This is an in-process SQL oracle; native PostgreSQL coverage lives in
    # test_semantic_backend_conformance, not a DuckDB stand-in claim.
    with duckdb.connect() as con:
        con.execute("CREATE TABLE orders(id INTEGER)")
        con.execute("INSERT INTO orders VALUES (1),(2),(3)")
        assert con.execute(compiled.sql, compiled.params).fetchall() == (
            [] if empty else [(value, 3)]
        )


def test_unknown_value_aliased_for_lint() -> None:
    """Anchor for the unused Any import — kept so the noqa survives reformat."""
    x: Any = None  # noqa: ANN401
    assert x is None
