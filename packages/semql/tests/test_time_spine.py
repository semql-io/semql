# SQLGlot re-exports the AST annotation types without explicit export markers.
# pyright: reportPrivateImportUsage=false
"""Time spine + ``fill_nulls_with`` — daily/weekly/monthly questions return
rows for every bucket in range, even when the underlying data has gaps.

Phase A scope:
- Per-query switch via ``TimeWindow.fill_nulls_with``.
- Only when a query has a time_dimension with granularity and no
  non-time dimensions (cartesian fill with dims is Phase B).
- Dialect coverage: Postgres + DuckDB (the std-sql ``generate_series``
  shape). ClickHouse / BigQuery / Snowflake raise a clear "not yet
  supported" error.

The compiler wraps the inner aggregation in a CTE, builds a parallel
spine CTE via ``DialectStrategy.emit_time_spine``, and the outer
SELECT does ``spine LEFT JOIN agg`` with ``COALESCE(measure, fill)``
per measure.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from datetime import datetime
from typing import Literal, cast

import duckdb
import pytest
from semql.backend import ClickHouseDialect, DialectStrategy, DuckDBDialect, PostgresDialect
from semql.compile import compile_plan, compile_query
from semql.errors import CompileError, ContractError
from semql.federate import FederatedPlan, compile_federated_query
from semql.logical import to_logical_plan
from semql.model import (
    Cube,
    Dialect,
    Dimension,
    GranularityLiteral,
    Join,
    Measure,
    TimeDimension,
    WeekStartLiteral,
)
from semql.spec import CompareWindow, Filter, InlineDerived, SemanticQuery, TimeWindow
from sqlglot import exp, parse_one

CONTEXT = {"schema": "test"}


def _pg_orders() -> Cube:
    return Cube(
        name="orders",
        dialect=Dialect.POSTGRES,
        timezone="UTC",
        table="{schema}.orders",
        alias="o",
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum"),
            Measure(name="count", sql="*", agg="count"),
        ],
        time_dimensions=[
            TimeDimension(
                name="created_at",
                sql="{o}.created_at",
                granularities=("day", "week", "month"),
            ),
        ],
    )


def _duckdb_orders() -> Cube:
    cube = _pg_orders()
    # The fixture stores UTC wall clocks in a naive TIMESTAMP column. Expose
    # actual instants before the owning-clock truncation, whose AT TIME ZONE
    # overload is intentionally different for TIMESTAMP and TIMESTAMPTZ.
    return cube.model_copy(
        update={
            "dialect": Dialect.DUCKDB,
            "time_dimensions": [
                cube.time_dimensions[0].model_copy(
                    update={"sql": "({o}.created_at AT TIME ZONE 'UTC')"}
                )
            ],
        }
    )


def _ch_events() -> Cube:
    return Cube(
        name="events",
        dialect=Dialect.CLICKHOUSE,
        timezone="UTC",
        table="{schema}.events",
        alias="e",
        measures=[Measure(name="count", sql="*", agg="count")],
        time_dimensions=[
            TimeDimension(
                name="ts",
                sql="{e}.ts",
                granularities=("day", "week", "month"),
            ),
        ],
    )


def _q(
    cube_field_prefix: str,
    time_dim: str,
    *,
    fill_nulls_with: int | None = 0,
    granularity: str | None = "day",
    measures: list[str] | None = None,
    dimensions: list[str] | None = None,
) -> SemanticQuery:
    return SemanticQuery(
        measures=measures or [f"{cube_field_prefix}.revenue"],
        dimensions=dimensions or [],
        time_dimension=TimeWindow(
            dimension=f"{cube_field_prefix}.{time_dim}",
            granularity=granularity,  # type: ignore[arg-type]
            range=("2024-01-01", "2024-02-01"),
            fill_nulls_with=fill_nulls_with,
        ),
    )


@pytest.mark.parametrize(
    "dialect", [Dialect.POSTGRES, Dialect.DUCKDB, Dialect.CLICKHOUSE, Dialect.SNOWFLAKE]
)
@pytest.mark.parametrize("entrypoint", ["query", "plan", "federated"])
@pytest.mark.parametrize("empty", [False, True])
def test_builtin_dense_timestamp_refuses_an_unproven_implicit_clock(
    dialect: Dialect, entrypoint: str, empty: bool
) -> None:
    cube = _pg_orders().model_copy(update={"dialect": dialect, "timezone": None})
    catalog = {"orders": cube}
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="day",
            range=("2024-01-01", "2024-01-01" if empty else "2024-01-02"),
            fill_nulls_with=0,
        ),
    )
    with pytest.raises(ContractError) as failure:
        if entrypoint == "plan":
            compile_plan(to_logical_plan(query, catalog), catalog, context=CONTEXT)
        elif entrypoint == "federated":
            compile_federated_query(query, catalog, context=CONTEXT)
        else:
            compile_query(query, catalog, context=CONTEXT)
    assert failure.value.reason == "time_spine_clock_unproven"
    assert "2024" not in str(failure.value.to_payload())


# ---------------------------------------------------------------------------
# Happy paths — PG + DuckDB spine emission
# ---------------------------------------------------------------------------


def test_fill_nulls_emits_spine_cte_postgres() -> None:
    cat = {"orders": _pg_orders()}
    compiled = compile_query(_q("orders", "created_at"), cat, context=CONTEXT)
    sql = compiled.sql
    # CTEs for the inner aggregation and the spine itself.
    assert "WITH" in sql.upper()
    assert "spine" in sql.lower()
    assert "generate_series" in sql.lower()
    # Outer SELECT joins the spine LEFT to the aggregation and
    # COALESCEs the measure to the fill value.
    assert "LEFT JOIN" in sql.upper()
    assert "COALESCE" in sql.upper()
    assert ", 0" in sql or ",0" in sql  # the fill value


def test_fill_nulls_emits_spine_cte_duckdb() -> None:
    cat = {"orders": _duckdb_orders()}
    compiled = compile_query(_q("orders", "created_at"), cat, context=CONTEXT)
    sql = compiled.sql
    assert "spine" in sql.lower()
    assert "generate_series" in sql.lower()
    assert "COALESCE" in sql.upper()


def test_duckdb_spine_casts_bound_window_values_to_temporal_types() -> None:
    compiled = compile_query(
        _q("orders", "created_at"), {"orders": _duckdb_orders()}, context=CONTEXT
    )
    assert compiled.sql.count("CAST(") >= 2
    assert "AS TIMESTAMP" in compiled.sql


def test_duckdb_dense_fill_executes_and_returns_missing_daily_buckets() -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE SCHEMA test")
        con.execute("CREATE TABLE test.orders (created_at TIMESTAMP, amount DOUBLE)")
        con.execute(
            "INSERT INTO test.orders VALUES "
            "('2024-01-01 12:00:00', 5.0), ('2024-01-03 08:00:00', 7.0)"
        )
        query = _q("orders", "created_at").model_copy(
            update={"order": [("orders.created_at", "asc")]}
        )
        compiled = compile_query(query, {"orders": _duckdb_orders()}, context=CONTEXT)
        rows = con.execute(compiled.sql, compiled.params).fetchall()
        assert len(rows) == 31
        assert rows[0][0].date().isoformat() == "2024-01-01"
        assert rows[0][1] == 5.0
        assert rows[1][0].date().isoformat() == "2024-01-02"
        assert rows[1][1] == 0
        assert rows[2][0].date().isoformat() == "2024-01-03"
        assert rows[2][1] == 7.0
        assert rows[-1][0].date().isoformat() == "2024-01-31"
        assert rows[-1][1] == 0
    finally:
        con.close()


@pytest.mark.parametrize("entrypoint", ["query", "plan", "federated"])
@pytest.mark.parametrize("fill", [None, 0])
@pytest.mark.parametrize(
    "window",
    [
        ("2024-01-01", "2024-01-04"),
        ("2024-01-01T00:00:00", "2024-01-04T00:00:00"),
        ("2024-01-01T05:30:00+05:30", "2024-01-03T19:00:00-05:00"),
        ("2024-01-01", "2024-01-01"),
    ],
    ids=["date-only", "naive-utc", "offset-equivalent", "empty"],
)
def test_duckdb_owned_utc_window_preserves_daily_bags_in_a_non_utc_session(
    entrypoint: str, fill: int | None, window: tuple[str, str]
) -> None:
    with duckdb.connect(":memory:") as connection:
        connection.execute("SET TimeZone = 'America/New_York'")
        connection.execute("CREATE SCHEMA test")
        connection.execute("CREATE TABLE test.orders (created_at TIMESTAMP, amount INTEGER)")
        connection.execute(
            "INSERT INTO test.orders VALUES ('2024-01-01 12:00:00',5),('2024-01-02 01:00:00',17)"
        )
        query = SemanticQuery(
            measures=["orders.revenue"],
            time_dimension=TimeWindow(
                dimension="orders.created_at",
                granularity="day",
                range=window,
                fill_nulls_with=fill,
            ),
        )
        catalog = {"orders": _duckdb_orders()}
        if entrypoint == "plan":
            compiled = compile_plan(to_logical_plan(query, catalog), catalog, context=CONTEXT)
        elif entrypoint == "federated":
            plan = compile_federated_query(query, catalog, context=CONTEXT)
            restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
            compiled = restored.fragments[0]
        else:
            compiled = compile_query(query, catalog, context=CONTEXT)
        expected = (
            []
            if window[0] == window[1]
            else [(datetime(2024, 1, 1), 5), (datetime(2024, 1, 2), 17)]
        )
        if fill is not None and expected:
            expected.append((datetime(2024, 1, 3), 0))
        assert Counter(connection.execute(compiled.sql, compiled.params).fetchall()) == Counter(
            expected
        )
        assert compiled.columns == ["created_at_day", "revenue"]
        assert compiled.analysis.result is not None
        assert compiled.analysis.result.time_policy is not None
        assert compiled.analysis.result.time_policy.timezone == "UTC"
        assert compiled.analysis.result.time_policy.fill_value == fill
        for value in compiled.params.values():
            assert isinstance(value, str)
            assert datetime.fromisoformat(value).tzinfo is not None


@pytest.mark.parametrize(
    ("granularity", "window", "facts", "expected"),
    [
        pytest.param(
            "day",
            ("2024-01-01", "2024-01-03"),
            [("2024-01-01 08:00:00", 5.0), ("2024-01-02 10:00:00", 7.0)],
            [("2024-01-01", 5.0), ("2024-01-02", 7.0)],
            id="aligned-exclusive-end",
        ),
        pytest.param(
            "day",
            ("2024-01-01 12:00:00", "2024-01-02 12:00:00"),
            [("2024-01-02 10:00:00", 7.0)],
            [("2024-01-01", 0.0), ("2024-01-02", 7.0)],
            id="unaligned-final-intersection",
        ),
        pytest.param(
            "day",
            ("2024-01-01 12:00:00", "2024-01-01 13:00:00"),
            [("2024-01-01 12:30:00", 9.0)],
            [("2024-01-01", 9.0)],
            id="substep-window",
        ),
        pytest.param(
            "month",
            ("2024-01-31 12:00:00", "2024-03-01 00:00:00"),
            [("2024-01-31 18:00:00", 11.0), ("2024-02-29 20:00:00", 13.0)],
            [("2024-01-01", 11.0), ("2024-02-01", 13.0)],
            id="calendar-month",
        ),
    ],
)
def test_duckdb_dense_spine_preserves_every_intersecting_bucket(
    granularity: str,
    window: tuple[str, str],
    facts: list[tuple[str, float]],
    expected: list[tuple[str, float]],
) -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE SCHEMA test")
        con.execute("CREATE TABLE test.orders (created_at TIMESTAMP, amount DOUBLE)")
        con.executemany("INSERT INTO test.orders VALUES (?, ?)", facts)
        query = SemanticQuery(
            measures=["orders.revenue"],
            time_dimension=TimeWindow(
                dimension="orders.created_at",
                granularity=granularity,  # type: ignore[arg-type]
                range=window,
                fill_nulls_with=0,
            ),
            order=[("orders.created_at", "asc")],
        )
        compiled = compile_query(query, {"orders": _duckdb_orders()}, context=CONTEXT)
        rows = con.execute(compiled.sql, compiled.params).fetchall()
        observed = [(bucket.date().isoformat(), amount) for bucket, amount in rows]
        assert observed == expected
    finally:
        con.close()


@pytest.mark.parametrize(
    ("operation", "expected_values"),
    [
        pytest.param("ratio", [7.5, None, 60.0], id="ratio"),
        pytest.param("sum", [17.0, 0.0, 61.0], id="sum"),
        pytest.param("diff", [13.0, 0.0, 59.0], id="diff"),
    ],
)
def test_duckdb_dense_fill_preserves_complete_derived_projection_contract(
    operation: str, expected_values: list[float | None]
) -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE SCHEMA test")
        con.execute("CREATE TABLE test.orders (created_at TIMESTAMP, amount DOUBLE)")
        con.execute(
            "INSERT INTO test.orders VALUES "
            "('2024-01-01 08:00:00', 10.0), "
            "('2024-01-01 09:00:00', 5.0), "
            "('2024-01-03 10:00:00', 60.0)"
        )
        query = SemanticQuery(
            measures=["orders.revenue"],
            aliases={"gross": "orders.revenue"},
            derived_measures=[
                InlineDerived(
                    name="derived_value",
                    op=operation,  # type: ignore[arg-type]
                    operands=["orders.revenue", "orders.count"],
                )
            ],
            time_dimension=TimeWindow(
                dimension="orders.created_at",
                granularity="day",
                range=("2024-01-01", "2024-01-04"),
                fill_nulls_with=0,
            ),
            order=[("orders.created_at", "asc")],
        )
        compiled = compile_query(query, {"orders": _duckdb_orders()}, context=CONTEXT)
        cursor = con.execute(compiled.sql, compiled.params)
        result_columns = [item[0] for item in cursor.description]
        rows = cursor.fetchall()

        expected_columns = ["created_at_day", "gross", "derived_value"]
        assert compiled.columns == expected_columns
        assert result_columns == expected_columns
        assert [meta.name for meta in compiled.column_meta] == expected_columns
        assert [output.sql_alias for output in compiled.analysis.outputs] == expected_columns
        assert all(len(row) == len(expected_columns) for row in rows)
        assert [(row[0].date().isoformat(), row[1], row[2]) for row in rows] == [
            ("2024-01-01", 15.0, expected_values[0]),
            ("2024-01-02", 0.0, expected_values[1]),
            ("2024-01-03", 60.0, expected_values[2]),
        ]
        assert "count" not in result_columns
    finally:
        con.close()


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("structural", [False, True])
def test_legacy_four_argument_spine_override_remains_authoritative(
    empty: bool, structural: bool
) -> None:
    class LegacySpine(DuckDBDialect):
        def emit_time_spine(
            self,
            granularity: str,
            start: exp.Expression,
            end: exp.Expression,
            bucket_alias: str,
        ) -> exp.Expression:
            return super().emit_time_spine(granularity, start, end, bucket_alias)

    inner = LegacySpine()

    class StructuralSpine:
        def __getattr__(self, name: str) -> object:
            return getattr(inner, name)

        def emit_time_spine(
            self,
            granularity: str,
            start: exp.Expression,
            end: exp.Expression,
            bucket_alias: str,
        ) -> exp.Expression:
            return inner.emit_time_spine(granularity, start, end, bucket_alias)

    strategy = cast(DialectStrategy, StructuralSpine()) if structural else inner
    query = _q("orders", "created_at").model_copy(
        update={
            "time_dimension": TimeWindow(
                dimension="orders.created_at",
                granularity="month",
                range=("2024-01-12", "2024-01-12" if empty else "2024-02-01"),
                fill_nulls_with=0,
            )
        }
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE SCHEMA test")
        connection.execute("CREATE TABLE test.orders (created_at TIMESTAMP, amount INTEGER)")
        compiled = compile_query(
            query,
            {"orders": _duckdb_orders().model_copy(update={"timezone": None})},
            context=CONTEXT,
            dialects={Dialect.DUCKDB: strategy},
        )
        rows = connection.execute(compiled.sql, compiled.params).fetchall()
        assert [(row[0].isoformat(), row[1]) for row in rows] == (
            [] if empty else [("2024-01-01T00:00:00", 0)]
        )


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_bound_public_spine_delegates_resolve_their_actual_owner(empty: bool, custom: bool) -> None:
    class CustomSpine(DuckDBDialect):
        def emit_time_spine(
            self,
            granularity: str,
            start: exp.Expression,
            end: exp.Expression,
            bucket_alias: str,
        ) -> exp.Expression:
            # A legacy custom policy chooses a fixed first-of-month bucket.
            # It must remain authoritative instead of being bypassed by the
            # builtin private policy implementation.
            return exp.Select().select(
                exp.alias_(
                    exp.Cast(
                        this=exp.Literal.string("2024-01-01"),
                        to=exp.DataType.build("TIMESTAMP"),
                    ),
                    bucket_alias,
                    copy=False,
                )
            )

    inner = CustomSpine() if custom else DuckDBDialect()

    class PublicDelegates:
        dialect = inner.dialect
        placeholder = inner.placeholder
        trunc = inner.trunc
        emit_percentile = inner.emit_percentile
        emit_contains = inner.emit_contains
        emit_source = inner.emit_source
        emit_time_spine = inner.emit_time_spine
        emit_null_safe_eq = inner.emit_null_safe_eq

    cube = _duckdb_orders().model_copy(
        update={"week_start": "sunday", "timezone": None if custom else "UTC"}
    )
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="week",
            range=("2024-01-12", "2024-01-12" if empty else "2024-01-13"),
            fill_nulls_with=0,
        ),
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE SCHEMA test")
        connection.execute("CREATE TABLE test.orders (created_at TIMESTAMP, amount INTEGER)")
        compiled = compile_query(
            query,
            {"orders": cube},
            context=CONTEXT,
            dialects={Dialect.DUCKDB: cast(DialectStrategy, PublicDelegates())},
        )
        observed = connection.execute(compiled.sql, compiled.params).fetchall()
        expected_bucket = "2024-01-01T00:00:00" if custom else "2024-01-07T00:00:00"
        assert [(row[0].isoformat(), row[1]) for row in observed] == (
            [] if empty else [(expected_bucket, 0)]
        )


@pytest.mark.parametrize("calendar", [False, True])
@pytest.mark.parametrize("grain", ["hour", "day", "week", "month"])
@pytest.mark.parametrize("week_start", ["monday", "sunday"])
def test_bigquery_native_raw_and_dense_share_native_bucket_policy_and_bound_unnest(
    calendar: bool, grain: str, week_start: str
) -> None:
    if calendar and grain == "hour":
        pytest.skip("DATE axes have no subday grain")
    owner = Cube(
        name="events",
        table="dataset.events",
        alias="e",
        dialect=Dialect.BIGQUERY,
        timezone="America/Los_Angeles",
        week_start=cast(WeekStartLiteral, week_start),
        measures=[Measure(name="amount", sql="{e}.amount", agg="sum")],
        dimensions=[Dimension(name="id", sql="{e}.id", type="number")],
        time_dimensions=[
            TimeDimension(name="at", sql="{e}.occurred_at", type="date" if calendar else "time")
        ],
        joins=[Join(to="lookup", on="{e}.id = {l}.id", relationship="many_to_one")],
    )
    lookup = Cube(
        name="lookup",
        table="lookup",
        alias="l",
        dialect=Dialect.POSTGRES,
        dimensions=[
            Dimension(name="id", sql="{l}.id", type="number"),
            Dimension(name="region", sql="{l}.region", type="string"),
        ],
    )
    query = SemanticQuery(
        measures=["events.amount"],
        time_dimension=TimeWindow(
            dimension="events.at",
            granularity=cast(GranularityLiteral, grain),
            range=("2026-01-01", "2026-01-03"),
        ),
    )
    native = compile_query(query, {"events": owner})
    assert query.time_dimension is not None
    dense = compile_query(
        query.model_copy(
            update={
                "time_dimension": query.time_dimension.model_copy(update={"fill_nulls_with": 0})
            }
        ),
        {"events": owner},
    )
    raw = compile_federated_query(
        query.model_copy(
            update={
                "dimensions": ["lookup.region"],
                "aliases": {"bucket": "events.at"},
            }
        ),
        {"events": owner, "lookup": lookup},
        mode="raw_rows",
    )
    fragment = next(item for item in raw.fragments if item.dialect == Dialect.BIGQUERY)
    expected_function = "DATETIME_TRUNC" if calendar else "TIMESTAMP_TRUNC"
    for compiled in (native, dense, fragment):
        # Native and raw projections pass the value before an unquoted native
        # date part. No PostgreSQL-style literal-first date_trunc survives.
        assert expected_function + "(" in compiled.sql
        assert "date_trunc('" not in compiled.sql.lower()
        if grain == "week":
            assert f"WEEK({week_start.upper()})" in compiled.sql
        if calendar:
            assert "America/Los_Angeles" not in compiled.sql
        else:
            assert "'America/Los_Angeles'" in compiled.sql
    tree = parse_one(dense.sql, dialect="bigquery")
    unnest = tree.find(exp.Unnest)
    assert unnest is not None
    alias = unnest.args["alias"]
    assert isinstance(alias, exp.TableAlias)
    assert alias.args["columns"] == [exp.to_identifier("d")]
    assert " AS d" in unnest.sql(dialect="bigquery")
    assert ("GENERATE_DATE_ARRAY" if grain != "hour" else "GENERATE_TIMESTAMP_ARRAY") in dense.sql
    raw_select = parse_one(fragment.sql, dialect="bigquery")
    assert isinstance(raw_select, exp.Select)
    assert raw_select.args.get("group") is None
    assert raw_select.args.get("distinct") is None
    assert native.columns == dense.columns == ["at_" + grain, "amount"]
    assert native.column_meta[0].kind == dense.column_meta[0].kind == "time"
    assert "bucket" in raw.columns
    bucket_meta = raw.column_meta[raw.columns.index("bucket")]
    assert bucket_meta.name == "bucket"
    assert bucket_meta.kind == "time"
    assert bucket_meta.storage_type == "time"


@pytest.mark.parametrize("grain", ["second", "minute", "hour"])
@pytest.mark.parametrize(
    ("timezone", "window"),
    [
        (
            "Australia/Lord_Howe",
            ("2026-10-03T15:45:00+00:00", "2026-10-03T16:15:00+00:00"),
        ),
        (
            "Australia/Lord_Howe",
            ("2026-10-03T15:10:00+00:00", "2026-10-03T16:20:00+00:00"),
        ),
        (
            "Asia/Pyongyang",
            ("2018-05-04T14:00:00+00:00", "2018-05-04T16:00:00+00:00"),
        ),
    ],
)
def test_bigquery_subday_spine_buckets_in_window_instants_only_once(
    grain: str, timezone: str, window: tuple[str, str]
) -> None:
    cube = Cube(
        name="events",
        table="dataset.events",
        alias="e",
        dialect=Dialect.BIGQUERY,
        timezone=timezone,
        measures=[Measure(name="amount", sql="{e}.amount", agg="sum")],
        time_dimensions=[TimeDimension(name="at", sql="{e}.occurred_at")],
    )
    query = SemanticQuery(
        measures=["events.amount"],
        time_dimension=TimeWindow(
            dimension="events.at",
            granularity=cast(GranularityLiteral, grain),
            range=window,
            fill_nulls_with=0,
        ),
    )
    compiled = compile_query(query, {"events": cube})
    tree = parse_one(compiled.sql, dialect="bigquery")
    spine = next(cte for cte in tree.find_all(exp.CTE) if cte.alias_or_name == "spine")
    assert isinstance(spine.this, exp.Select)
    selected = spine.this.expressions[0]
    assert isinstance(selected, exp.Alias)
    # The selected bucket consumes the actual instant column, never another
    # native bucket. Lord Howe's 15:45Z key is 15:00Z, whereas re-truncating
    # that coordinate would yield 14:30Z and lose the aggregate's join key.
    bucket = selected.this
    assert isinstance(bucket, exp.TimestampTrunc)
    assert isinstance(bucket.this, exp.Column)
    assert bucket.this.name == "instant"
    coarse = next(node for node in spine.find_all(exp.Unnest) if node.find(exp.Case) is None)
    array_sql = coarse.sql(dialect="bigquery")
    assert "GENERATE_TIMESTAMP_ARRAY(CAST(@p0 AS TIMESTAMP)" in array_sql
    assert "TRUNC" not in array_sql
    spine_sql = spine.sql(dialect="bigquery")
    assert spine_sql.count("TIMESTAMP_TRUNC(") == 1
    assert "d >= CAST(@p0 AS TIMESTAMP)" in spine_sql
    assert "d < CAST(@p1 AS TIMESTAMP)" in spine_sql
    assert "CAST(@p0 AS TIMESTAMP) < CAST(@p1 AS TIMESTAMP)" in spine_sql
    tail = next(
        node for node in spine.find_all(exp.TimestampSub) if isinstance(node.this, exp.Cast)
    )
    assert isinstance(tail.this, exp.Cast)
    assert tail.this.this == exp.Parameter(this=exp.Var(this="p1"))
    assert tail.args["unit"].name == "MICROSECOND"
    amount = tail.expression
    assert isinstance(amount, exp.Literal)
    assert int(amount.this) == 1
    if grain != "second":
        # Refine only transition-bearing coarse intervals, never the whole
        # requested range. Native civil-offset differences drive that choice.
        refinement = next(
            node for node in spine.find_all(exp.Unnest) if node.find(exp.Case) is not None
        )
        choice = refinement.find(exp.Case)
        assert choice is not None
        condition = choice.args["ifs"][0].this
        assert isinstance(condition, exp.NEQ)
        assert condition.sql(dialect="bigquery").count("DATETIME_DIFF(") == 2
        assert f"'{timezone}'" in condition.sql(dialect="bigquery")
        # Include the actual upper offset: a transition exactly at hi can
        # shorten the final local bucket inside this coarse interval.
        assert {column.name for column in condition.find_all(exp.Column)} == {"lo", "hi"}
        assert condition.find(exp.TimestampSub) is None
        assert choice.args["ifs"][0].args["true"] == exp.Literal.number(1)
        assert choice.args["default"] == exp.Literal.number({"minute": 60, "hour": 3600}[grain])
        assert spine.find(exp.Lead) is not None
        assert "d < intervals.hi" in spine_sql
    assert "UNION ALL" in spine_sql
    assert compiled.columns == ["at_" + grain, "amount"]
    assert compiled.analysis.result is not None
    assert compiled.analysis.result.time_policy is not None
    assert compiled.analysis.result.time_policy.timezone == timezone


@pytest.mark.parametrize("axis_type", ["date", "time"])
@pytest.mark.parametrize("fill", [None, 0])
@pytest.mark.parametrize("structural", [False, True])
def test_time_window_does_not_override_a_custom_clickhouse_time_codec(
    axis_type: Literal["date", "time"], fill: int | None, structural: bool
) -> None:
    class CustomTimeCodec(ClickHouseDialect):
        def placeholder(self, name: str, dim_type: str) -> exp.Placeholder:
            placeholder = super().placeholder(name, dim_type)
            if dim_type == "time":
                placeholder.set("kind", "DateTime64(6)")
            return placeholder

    codec = CustomTimeCodec()

    class Delegate:
        def __getattr__(self, name: str) -> object:
            return getattr(codec, name)

    strategy = cast(DialectStrategy, Delegate()) if structural else codec
    cube = _ch_events().model_copy(
        update={"time_dimensions": [TimeDimension(name="ts", sql="{e}.ts", type=axis_type)]}
    )
    query = SemanticQuery(
        measures=["events.count"],
        time_dimension=TimeWindow(
            dimension="events.ts",
            granularity="day" if fill is not None else None,
            range=("2026-01-01T00:00:00.000001", "2026-01-02T00:00:00.000001"),
            fill_nulls_with=fill,
        ),
    )
    compiled = compile_query(
        query,
        {"events": cube},
        context=CONTEXT,
        dialects={Dialect.CLICKHOUSE: strategy},
    )
    separator = " " if axis_type == "date" else "T"
    assert set(compiled.params.values()) == {
        f"2026-01-01{separator}00:00:00.000001",
        f"2026-01-02{separator}00:00:00.000001",
    }
    assert compiled.binding_requirements is not None
    for binding in compiled.binding_requirements:
        assert binding.logical_type == "time"
        assert binding.driver_type is not None
        assert exp.DataType.build(binding.driver_type, dialect="clickhouse") == exp.DataType.build(
            "DateTime64(6)", dialect="clickhouse"
        )


@pytest.mark.parametrize("custom", [False, True])
def test_postgres_owned_window_utc_binding_preserves_backend_fractional_digits(
    custom: bool,
) -> None:
    class CustomCodec(PostgresDialect):
        def placeholder(self, name: str, dim_type: str) -> exp.Placeholder:
            return super().placeholder(name, dim_type)

    window = ("2026-01-01T00:00:00.0000009", "2026-01-02T00:00:00.0000009")
    compiled = compile_query(
        SemanticQuery(
            measures=["orders.count"],
            time_dimension=TimeWindow(dimension="orders.created_at", range=window),
            filters=[Filter(dimension="orders.created_at", op="gte", values=[window[0]])],
        ),
        {"orders": _pg_orders()},
        context=CONTEXT,
        dialects={Dialect.POSTGRES: CustomCodec()} if custom else None,
    )
    # Flat filters and custom codecs stay host-owned. Only the builtin window
    # adds UTC, keeping the original digits for PostgreSQL's native rounding.
    assert set(compiled.params.values()) == (
        set(window) if custom else {window[0], *(value + "+00:00" for value in window)}
    )


@pytest.mark.parametrize("codec", ["builtin", "delegate", "custom"])
def test_duckdb_owned_endpoint_binding_preserves_precision_and_custom_codecs(codec: str) -> None:
    inner = DuckDBDialect()

    class Delegate:
        def __getattr__(self, name: str) -> object:
            return getattr(inner, name)

    class CustomCodec(Delegate):
        def placeholder(self, name: str, dim_type: str) -> exp.Placeholder:
            return inner.placeholder(name, dim_type)

    strategy = (
        inner
        if codec == "builtin"
        else cast(DialectStrategy, CustomCodec() if codec == "custom" else Delegate())
    )
    window = ("2026-01-01T00:00:00.0000009", "2026-01-02T00:00:00.0000009")
    compiled = compile_query(
        SemanticQuery(
            measures=["orders.count"],
            time_dimension=TimeWindow(dimension="orders.created_at", range=window),
            filters=[Filter(dimension="orders.created_at", op="gte", values=[window[0]])],
        ),
        {"orders": _duckdb_orders()},
        context=CONTEXT,
        dialects={Dialect.DUCKDB: strategy},
    )
    assert set(compiled.params.values()) == (
        set(window) if codec == "custom" else {window[0], *(value + "+00:00" for value in window)}
    )


@pytest.mark.parametrize("entrypoint", ["query", "plan", "federated"])
@pytest.mark.parametrize(
    ("axis_type", "dialect"),
    [("date", Dialect.POSTGRES), ("date", Dialect.CLICKHOUSE), ("time", Dialect.CLICKHOUSE)],
)
@pytest.mark.parametrize(
    "window",
    [
        ("2024-01-02T00:00:00.0000001Z", "2024-01-02T00:00:01Z"),
        ("2024-01-02T00:00:00.0000011Z", "2024-01-02T00:00:01Z"),
        ("2024-01-02", "2024-01-02T00:00:01.0000001Z"),
        ("2024-01-02T00:00:00+01:00:00.0000001", "2024-01-03"),
        ("2024-01-02T00:00:00-00:00:00.000001", "2024-01-03"),
        ("2024-01-02T00:00:00+00:00:00.000001", "2024-01-03"),
    ],
)
def test_time_window_refuses_precision_loss_before_binding_or_date_normalization(
    entrypoint: str,
    axis_type: Literal["date", "time"],
    dialect: Dialect,
    window: tuple[str, str],
) -> None:
    cube = _ch_events().model_copy(
        update={
            "dialect": dialect,
            "time_dimensions": [TimeDimension(name="ts", sql="{e}.ts", type=axis_type)],
        }
    )
    catalog = {"events": cube}
    query = SemanticQuery(
        measures=["events.count"],
        time_dimension=TimeWindow(dimension="events.ts", range=window),
    )
    with pytest.raises(ContractError) as failure:
        if entrypoint == "plan":
            compile_plan(to_logical_plan(query, catalog), catalog, context=CONTEXT)
        elif entrypoint == "federated":
            compile_federated_query(query, catalog, context=CONTEXT)
        else:
            compile_query(query, catalog, context=CONTEXT)
    assert failure.value.reason == "time_window_unrepresentable"
    assert all(endpoint not in str(failure.value.to_payload()) for endpoint in window)
    assert failure.value.__cause__ is None


@pytest.mark.parametrize("mode", ["previous_period", "explicit"])
@pytest.mark.parametrize(
    ("axis_type", "dialect"),
    [("date", Dialect.POSTGRES), ("date", Dialect.CLICKHOUSE), ("time", Dialect.CLICKHOUSE)],
)
@pytest.mark.parametrize("period", ["current", "prior"])
def test_stored_comparison_plan_refuses_precision_loss_in_effective_periods(
    mode: Literal["previous_period", "explicit"],
    axis_type: Literal["date", "time"],
    dialect: Dialect,
    period: str,
) -> None:
    cube = _ch_events().model_copy(
        update={
            "dialect": dialect,
            "time_dimensions": [TimeDimension(name="ts", sql="{e}.ts", type=axis_type)],
        }
    )
    catalog = {"events": cube}
    query = SemanticQuery(
        measures=["events.count"],
        time_dimension=TimeWindow(dimension="events.ts", range=("2024-01-02", "2024-01-03")),
        compare=CompareWindow(
            mode=mode, range=("2024-01-01", "2024-01-02") if mode == "explicit" else None
        ),
    )
    plan = to_logical_plan(query, catalog)
    assert plan.compare is not None
    bad = ("2024-01-02T00:00:00.0000001Z", "2024-01-02T00:00:01Z")
    changed = replace(
        plan.compare,
        current_range=bad if period == "current" else plan.compare.current_range,
        prior_range=bad if period == "prior" else plan.compare.prior_range,
    )
    with pytest.raises(ContractError) as failure:
        compile_plan(replace(plan, compare=changed), catalog, context=CONTEXT)
    assert failure.value.reason == "time_window_unrepresentable"
    assert all(endpoint not in str(failure.value.to_payload()) for endpoint in bad)


@pytest.mark.parametrize("fill", [None, 0])
@pytest.mark.parametrize(
    "window",
    [
        ("1899-12-31T23:59:59.999999+00:00", "1900-01-02"),
        ("2299-12-31", "2300-01-01"),
        ("1900-01-01T00:00:00+01:00", "1900-01-02"),
    ],
)
def test_clickhouse_instant_window_refuses_unrepresentable_utc_bounds(
    fill: int | None, window: tuple[str, str]
) -> None:
    query = SemanticQuery(
        measures=["events.count"],
        time_dimension=TimeWindow(
            dimension="events.ts",
            granularity="day" if fill is not None else None,
            range=window,
            fill_nulls_with=fill,
        ),
    )
    with pytest.raises(ContractError) as failure:
        compile_query(query, {"events": _ch_events()}, context=CONTEXT)
    assert failure.value.reason == "time_window_unrepresentable"
    assert not any(endpoint in str(failure.value.to_payload()) for endpoint in window)


def test_clickhouse_ordinary_time_filters_keep_their_native_codec() -> None:
    endpoint = "2026-01-01 00:00:00"
    compiled = compile_query(
        SemanticQuery(
            measures=["events.count"],
            filters=[Filter(dimension="events.ts", op="gte", values=[endpoint])],
        ),
        {"events": _ch_events()},
        context=CONTEXT,
    )
    assert compiled.params == {"p0": endpoint}
    assert compiled.binding_requirements is not None
    assert [(item.logical_type, item.driver_type) for item in compiled.binding_requirements] == [
        ("time", "DateTime")
    ]


def test_clickhouse_dense_calendar_backend_range_refuses_without_endpoint_disclosure() -> None:
    cube = _ch_events().model_copy(
        update={"time_dimensions": [TimeDimension(name="ts", sql="{e}.ts", type="date")]}
    )
    query = SemanticQuery(
        measures=["events.count"],
        time_dimension=TimeWindow(
            dimension="events.ts",
            granularity="day",
            range=("3000-01-01", "3000-01-02"),
            fill_nulls_with=0,
        ),
    )
    with pytest.raises(ContractError) as failure:
        compile_query(query, {"events": cube}, context=CONTEXT)
    assert failure.value.reason == "time_spine_backend_range"
    assert "3000" not in str(failure.value.to_payload())


def test_fill_nulls_columns_match_unfilled_query() -> None:
    """Adding fill_nulls_with must not change the output schema —
    consumers can flip the switch without column-rename churn."""
    cat = {"orders": _pg_orders()}
    q_filled = _q("orders", "created_at", fill_nulls_with=0)
    q_bare = _q("orders", "created_at", fill_nulls_with=None)
    assert (
        compile_query(q_filled, cat, context=CONTEXT).columns
        == compile_query(q_bare, cat, context=CONTEXT).columns
    )


def test_fill_nulls_with_count_measure_also_coalesced() -> None:
    cat = {"orders": _pg_orders()}
    q = _q(
        "orders",
        "created_at",
        fill_nulls_with=0,
        measures=["orders.revenue", "orders.count"],
    )
    sql = compile_query(q, cat, context=CONTEXT).sql
    # Both measures get a COALESCE — the fill value applies uniformly.
    assert sql.upper().count("COALESCE") >= 2


# ---------------------------------------------------------------------------
# Phase A restrictions — clear errors for unsupported shapes
# ---------------------------------------------------------------------------


def test_fill_nulls_requires_granularity() -> None:
    cat = {"orders": _pg_orders()}
    q = _q("orders", "created_at", granularity=None)
    with pytest.raises(CompileError, match="granularity"):
        compile_query(q, cat, context=CONTEXT)


def test_fill_nulls_rejects_non_time_dimensions() -> None:
    """Phase B will support spine × dim cartesian fill; for now a
    clear error keeps callers from getting silently wrong results."""
    from semql.model import Dimension

    cube = _pg_orders()
    cube_with_dim = cube.model_copy(
        update={"dimensions": [Dimension(name="region", sql="{o}.region", type="string")]}
    )
    cat = {"orders": cube_with_dim}
    q = _q("orders", "created_at", dimensions=["orders.region"])
    with pytest.raises(CompileError):
        compile_query(q, cat, context=CONTEXT)


def test_fill_nulls_emits_spine_clickhouse() -> None:
    cat = {"events": _ch_events()}
    q = _q("events", "ts", measures=["events.count"])
    sql = compile_query(q, cat, context=CONTEXT).sql
    # CH spine uses ``numbers()`` + ``toStartOf<Gran>(addDays(...))``
    # because it has no ``generate_series``.
    assert "spine" in sql.lower()
    assert "numbers(" in sql.lower()
    assert "toStartOfDay" in sql or "toStartOfWeek" in sql or "toStartOfMonth" in sql
    assert "COALESCE" in sql.upper()


def test_fill_nulls_emits_spine_bigquery() -> None:
    cube = Cube(
        name="orders",
        dialect=Dialect.BIGQUERY,
        table="{schema}.orders",
        alias="o",
        measures=[Measure(name="count", sql="*", agg="count")],
        time_dimensions=[
            TimeDimension(
                name="created_at", sql="{o}.created_at", granularities=("day", "week", "month")
            ),
        ],
    )
    cat = {"orders": cube}
    q = _q("orders", "created_at", measures=["orders.count"])
    sql = compile_query(q, cat, context=CONTEXT).sql
    # BQ spine: UNNEST(GENERATE_DATE_ARRAY(...))
    assert "spine" in sql.lower()
    assert "GENERATE_DATE_ARRAY" in sql.upper()
    assert "UNNEST" in sql.upper()
    assert "COALESCE" in sql.upper()


def test_fill_nulls_emits_spine_snowflake() -> None:
    cube = Cube(
        name="orders",
        dialect=Dialect.SNOWFLAKE,
        timezone="UTC",
        table="{schema}.orders",
        alias="o",
        measures=[Measure(name="count", sql="*", agg="count")],
        time_dimensions=[
            TimeDimension(
                name="created_at", sql="{o}.created_at", granularities=("day", "week", "month")
            ),
        ],
    )
    cat = {"orders": cube}
    q = _q("orders", "created_at", measures=["orders.count"])
    sql = compile_query(q, cat, context=CONTEXT).sql
    # SF spine: TABLE(GENERATOR(ROWCOUNT => ...)) + SEQ4()
    assert "spine" in sql.lower()
    assert "GENERATOR" in sql.upper()
    assert "SEQ4" in sql.upper()
    assert "COALESCE" in sql.upper()


# ---------------------------------------------------------------------------
# Off path — fill_nulls_with=None behaves exactly as before
# ---------------------------------------------------------------------------


def test_fill_nulls_none_emits_no_spine() -> None:
    cat = {"orders": _pg_orders()}
    sql = compile_query(_q("orders", "created_at", fill_nulls_with=None), cat, context=CONTEXT).sql
    assert "spine" not in sql.lower()
    assert "generate_series" not in sql.lower()
    assert "COALESCE" not in sql.upper()
