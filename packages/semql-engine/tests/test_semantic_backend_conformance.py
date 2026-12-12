"""Real driver/backend cells for the first-release semantic contract.
DuckDB always runs. PostgreSQL uses SEMQL_CONFORMANCE_POSTGRES when set;
ClickHouse uses SEMQL_CONFORMANCE_CLICKHOUSE when set. Otherwise, setting
SEMQL_CONFORMANCE_TESTCONTAINERS=1 opts into pinned local Testcontainers for
external backends. Each external fixture creates and removes its own uniquely
named database/schema. No SQL rewriting or placeholder translation is used.
"""

from __future__ import annotations

import asyncio
import collections.abc
import dataclasses
import datetime as dt
import json
import math
import os
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace
from typing import Any, Literal, LiteralString, cast
from zoneinfo import ZoneInfo

import duckdb
import psycopg
import pytest
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st
from semql import (
    AuthContext,
    BoolExpr,
    Catalog,
    CatalogContext,
    CompareWindow,
    Cube,
    Dialect,
    Dimension,
    Filter,
    InlineDerived,
    Join,
    Measure,
    Rollup,
    ScopePredicate,
    Segment,
    SemanticQuery,
    TimeDimension,
    TimeWindow,
    View,
    compare_analysis,
    compile_federated_query,
    compile_query,
)
from semql.backend import ClickHouseDialect, DialectStrategy
from semql.backend import dialect_for as backend_dialect_for
from semql.cohort import (
    Cohort,
    CohortComparison,
    CohortMeasurement,
    CohortMetric,
    CohortQuery,
    compile_cohort_query,
)
from semql.compile import CompiledQuery, CompileError, compile_plan
from semql.dialect import dialect_for
from semql.errors import ContractError
from semql.logical import Predicate, apply_partition_to_plan, to_logical_plan
from semql.model import DimTypeLiteral, GranularityLiteral
from semql.parse import parse_sql_statement
from semql.spec import DecimalLiteral, FilterOp, PartitionRank, RankOrder
from semql.unparse import query_to_sql
from semql_engine import (
    AdapterResult,
    AsyncEngine,
    DBAPIAdapter,
    DuckDBAdapter,
    DuckDBMergeEngine,
    Engine,
    to_async_adapter,
)
from semql_engine.adapter import Adapter
from semql_engine.cohort import run_cohort
from sqlglot import exp, parse_one
from sqlglot.expressions.core import Expression, Is, Not, Null, Paren, Star
from sqlglot.expressions.query import Select, Union, Where
from testcontainers.core.container import DockerContainer
from testcontainers.core.wait_strategies import ExecWaitStrategy, HttpWaitStrategy

_POSTGRES_IMAGE = "postgres:16.14-alpine"
_CLICKHOUSE_IMAGE = "clickhouse/clickhouse-server:26.8.2.7"
_CONTAINER_STARTUP_TIMEOUT_SECONDS = 90


class _HTTPClickHouse:
    def __init__(
        self, url: str, database: str, *, username: str | None = None, password: str | None = None
    ) -> None:
        self.url = url
        self.database = database
        self.username = username
        self.password = password

    def request(self, sql: str, params: collections.abc.Mapping[str, Any]) -> str:
        options = {"database": self.database, "join_use_nulls": "1"}
        if self.username is not None:
            options["user"] = self.username
        if self.password is not None:
            options["password"] = self.password
        # HTTP query parameters need numeric UInt8 text for Python bools;
        # SDK-facing CompiledQuery.params retains its logical bool values.
        options.update(
            {
                f"param_{key}": str(int(value)) if isinstance(value, bool) else str(value)
                for key, value in params.items()
            }
        )
        request = urllib.request.Request(
            self.url + "/?" + urllib.parse.urlencode(options),
            data=sql.encode(),
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            body: bytes = response.read()
            return body.decode()

    def execute(self, sql: str, params: collections.abc.Mapping[str, Any]) -> AdapterResult:
        payload = json.loads(self.request(sql + " FORMAT JSON", params))
        columns = [str(item["name"]) for item in payload["meta"]]
        return AdapterResult(
            columns=columns,
            rows=[tuple(row[column] for column in columns) for row in payload["data"]],
            column_types=[str(item["type"]) for item in payload["meta"]],
        )


@dataclasses.dataclass
class _Backend:
    dialect: Dialect
    adapter: Adapter
    prefix: str
    setup: collections.abc.Callable[[str], object]

    def compile(
        self, query: SemanticQuery, *, rollup: bool = False, table: str = "events"
    ) -> CompiledQuery:
        cube = Cube(
            name="events",
            table=f"{self.prefix}{table}",
            alias="e",
            dialect=self.dialect,
            timezone="UTC",
            measures=[
                Measure(name="amount", sql="{e}.amount", agg="sum", unit="currency"),
                Measure(name="n", sql="*", agg="count"),
                Measure(name="mean", sql="{e}.amount", agg="avg"),
                Measure(name="minimum", sql="{e}.amount", agg="min"),
                Measure(name="maximum", sql="{e}.amount", agg="max"),
                Measure(name="distinct_ids", sql="{e}.id", agg="count_distinct"),
                Measure(name="median", sql="{e}.amount", agg="median"),
                Measure(name="p75", sql="{e}.amount", agg="p75"),
                Measure(name="p90", sql="{e}.amount", agg="p90"),
                Measure(name="p95", sql="{e}.amount", agg="p95"),
                Measure(name="views", sql="{e}.views", agg="sum"),
                Measure(name="share", sql="", agg="ratio", numerator="amount", denominator="views"),
            ],
            dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
            time_dimensions=[
                TimeDimension(
                    name="at",
                    sql="{e}.occurred_at"
                    if self.dialect == Dialect.CLICKHOUSE
                    else "({e}.occurred_at AT TIME ZONE 'UTC')",
                )
            ],
            rollups=[
                Rollup(
                    name="by_region",
                    physical_table=f"{self.prefix}event_totals",
                    dimensions=["region"],
                    measures=["amount", "n"],
                )
            ]
            if rollup
            else [],
        )
        return Catalog([cube]).compile(query)

    def rows(self, compiled: CompiledQuery) -> list[dict[str, Any]]:
        result = self.adapter.execute(compiled.sql, compiled.params)
        assert result.columns == compiled.columns
        assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns
        return [dict(zip(result.columns, row, strict=True)) for row in result.rows]


@pytest.fixture(scope="module", params=list((Dialect.DUCKDB, Dialect.POSTGRES, Dialect.CLICKHOUSE)))
def backend(request: pytest.FixtureRequest) -> collections.abc.Iterator[_Backend]:
    dialect = request.param
    namespace = "semql_contract_" + uuid.uuid4().hex
    container: DockerContainer | None = None
    cleanup: collections.abc.Callable[[], None] | None = None
    database_created = False

    try:
        if dialect == Dialect.DUCKDB:
            connection = duckdb.connect(":memory:")
            adapter: Adapter = DuckDBAdapter(connection)
            execute: collections.abc.Callable[[str], object] = connection.execute
            prefix = ""
            cleanup = connection.close
        elif dialect == Dialect.POSTGRES:
            dsn = os.environ.get("SEMQL_CONFORMANCE_POSTGRES")
            if not dsn and os.environ.get("SEMQL_CONFORMANCE_TESTCONTAINERS") == "1":
                container = DockerContainer(_POSTGRES_IMAGE)
                container.with_env("POSTGRES_USER", "semql_test")
                container.with_env("POSTGRES_PASSWORD", "semql_test_password")
                container.with_env("POSTGRES_DB", "semql_test")
                container.with_exposed_ports(5432)
                container.start()
                ExecWaitStrategy(
                    ["pg_isready", "-h", "127.0.0.1", "-U", "semql_test", "-d", "semql_test"]
                ).with_startup_timeout(_CONTAINER_STARTUP_TIMEOUT_SECONDS).wait_until_ready(
                    container
                )
                host = container.get_container_host_ip()
                port = container.get_exposed_port(5432)
                dsn = (
                    f"host={host!r} port={port} dbname=semql_test "
                    "user=semql_test password=semql_test_password"
                )
            if not dsn:
                pytest.skip("set SEMQL_CONFORMANCE_POSTGRES or SEMQL_CONFORMANCE_TESTCONTAINERS=1")
            pg = psycopg.connect(dsn, autocommit=True, connect_timeout=10)

            def execute_postgres(sql: str) -> object:
                # Fixture SQL interpolates only its generated namespace, never caller input.
                # Pyright needs LiteralString; mypy treats it as str and flags this cast.
                return pg.execute(cast(LiteralString, sql))  # type: ignore[redundant-cast]

            def cleanup_postgres() -> None:
                try:
                    if database_created:
                        execute_postgres(f"DROP SCHEMA {namespace} CASCADE")
                finally:
                    pg.close()

            cleanup = cleanup_postgres
            execute_postgres(f"CREATE SCHEMA {namespace}")
            database_created = True
            adapter = DBAPIAdapter(pg)
            execute = execute_postgres
            prefix = namespace + "."
        else:
            url = os.environ.get("SEMQL_CONFORMANCE_CLICKHOUSE")
            if not url and os.environ.get("SEMQL_CONFORMANCE_TESTCONTAINERS") == "1":
                container = DockerContainer(_CLICKHOUSE_IMAGE)
                container.with_env("CLICKHOUSE_USER", "semql_test")
                container.with_env("CLICKHOUSE_PASSWORD", "semql_test_password")
                container.with_env("CLICKHOUSE_DEFAULT_ACCESS_MANAGEMENT", "1")
                container.with_exposed_ports(8123)
                container.start()
                (
                    HttpWaitStrategy(8123, path="/ping")
                    .for_status_code(200)
                    .with_startup_timeout(_CONTAINER_STARTUP_TIMEOUT_SECONDS)
                    .wait_until_ready(container)
                )
                host = container.get_container_host_ip()
                port = container.get_exposed_port(8123)
                url = f"http://{_url_host(host)}:{port}"
            if not url:
                pytest.skip(
                    "set SEMQL_CONFORMANCE_CLICKHOUSE or SEMQL_CONFORMANCE_TESTCONTAINERS=1"
                )
            root = _HTTPClickHouse(
                url,
                "default",
                username="semql_test" if container else None,
                password="semql_test_password" if container else None,
            )

            def cleanup_clickhouse() -> None:
                if database_created:
                    root.request(f"DROP DATABASE {namespace}", {})

            cleanup = cleanup_clickhouse
            root.request(f"CREATE DATABASE {namespace}", {})
            database_created = True
            ch = _HTTPClickHouse(
                url,
                namespace,
                username="semql_test" if container else None,
                password="semql_test_password" if container else None,
            )
            adapter = ch

            def execute_clickhouse(sql: str) -> object:
                return ch.request(sql, {})

            execute = execute_clickhouse
            prefix = namespace + "."

        if dialect == Dialect.CLICKHOUSE:
            execute(
                f"CREATE TABLE {prefix}events (id Int32, region String, amount Nullable(Float64), "
                "views Float64, occurred_at DateTime('UTC')) ENGINE=Memory"
            )
            execute(
                f"CREATE TABLE {prefix}event_totals (region String, amount Nullable(Float64), "
                "n Int64) ENGINE=Memory"
            )
        elif dialect == Dialect.DUCKDB:
            execute(
                f"CREATE TABLE {prefix}events (id INTEGER, region VARCHAR, "
                "amount DOUBLE PRECISION, views DOUBLE PRECISION, occurred_at TIMESTAMP)"
            )
            execute(
                f"CREATE TABLE {prefix}event_totals "
                "(region VARCHAR, amount DOUBLE PRECISION, n BIGINT)"
            )
        else:
            execute(
                f"CREATE TABLE {prefix}events (id INTEGER, region VARCHAR, "
                "amount DOUBLE PRECISION, views DOUBLE PRECISION, occurred_at TIMESTAMP)"
            )
            execute(
                f"CREATE TABLE {prefix}event_totals "
                "(region VARCHAR, amount DOUBLE PRECISION, n BIGINT)"
            )
        execute(
            f"INSERT INTO {prefix}events VALUES "
            "(1,'A',10,100,'2024-01-01 00:00:00'),"
            "(2,'A',20,100,'2024-01-01 00:00:00'),"
            "(3,'A',30,100,'2024-01-03 00:00:00'),"
            "(4,'B',90,100,'2024-01-03 00:00:00'),"
            "(5,'Z',NULL,100,'2024-01-04 00:00:00')"
        )
        if dialect == Dialect.CLICKHOUSE:
            execute(f"CREATE TABLE {prefix}comparisons AS {prefix}events ENGINE=Memory")
        else:
            execute(f"CREATE TABLE {prefix}comparisons AS SELECT * FROM {prefix}events WHERE FALSE")
        execute(
            f"INSERT INTO {prefix}comparisons VALUES "
            "(1,'negative',-20,100,'2023-12-01 00:00:00'),"
            "(2,'negative',10,100,'2024-01-01 00:00:00'),"
            "(3,'zero',0,0,'2023-12-01 00:00:00'),"
            "(4,'zero',5,0,'2024-01-01 00:00:00'),"
            "(5,'positive',20,100,'2023-12-01 00:00:00'),"
            "(6,'positive',30,100,'2024-01-01 00:00:00')"
        )
        execute(f"INSERT INTO {prefix}event_totals VALUES ('A',60,3),('B',90,1),('Z',NULL,1)")
        if dialect == Dialect.CLICKHOUSE:
            execute(f"CREATE TABLE {prefix}regions (id String, label String) ENGINE=Memory")
            execute(f"CREATE TABLE {prefix}worklog (region String, hours Float64) ENGINE=Memory")
        else:
            execute(f"CREATE TABLE {prefix}regions (id VARCHAR, label VARCHAR)")
            execute(f"CREATE TABLE {prefix}worklog (region VARCHAR, hours DOUBLE PRECISION)")
        execute(
            f"INSERT INTO {prefix}regions VALUES "
            "('A','Shared'),('B','Shared'),('Z','Null'),"
            "('C','Other'),('Absent','Absent'),('Hidden','Hidden')"
        )
        execute(f"INSERT INTO {prefix}worklog VALUES ('A',8),('C',5),('Hidden',99)")
        yield _Backend(dialect=dialect, adapter=adapter, prefix=prefix, setup=execute)
    finally:
        try:
            if cleanup is not None:
                cleanup()
        finally:
            if container is not None:
                container.stop()


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("alias", ["facts.total", "facts.other"])
@pytest.mark.parametrize("clause", ["order", "alias_having", "real_having"])
@pytest.mark.parametrize("nonemitted_alias", [False, True])
def test_native_qualified_looking_merge_alias_uses_selected_count(
    backend: _Backend, mode: str, alias: str, clause: str, nonemitted_alias: bool
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("native fact plus DuckDB lookup requires distinct backends")
    facts = Cube(
        name="facts",
        table=f"{backend.prefix}events",
        alias="f",
        dialect=backend.dialect,
        base_predicate="{f}.region <> 'Z'",
        dimensions=[Dimension(name="region", sql="{f}.region", type="string")],
        measures=[
            Measure(name="n", sql="*", agg="count"),
            Measure(name="total", sql="{f}.amount", agg="sum"),
        ],
        joins=[Join(to="cities", relationship="many_to_one", on="{f}.region = {c}.id")],
    )
    cities = Cube(
        name="cities",
        table="alias_cities",
        alias="c",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{c}.id", type="string"),
            Dimension(name="city", sql="{c}.city", type="string"),
        ],
    )
    emitted_alias = "first" if nonemitted_alias else alias
    real_having = clause == "real_having"
    query = SemanticQuery(
        dimensions=["cities.city"],
        measures=["facts.n", "facts.total"],
        aliases=(
            {"first": "facts.n", alias: "facts.n"} if nonemitted_alias else {alias: "facts.n"}
        ),
        having=(
            [Filter(dimension="total", op="gte", values=[75])]
            if real_having
            else [Filter(dimension=alias, op="gte", values=[2])]
            if clause == "alias_having"
            else []
        ),
        order=[("total" if real_having else alias, "desc")],
        limit=1,
    )
    plan = compile_federated_query(
        query,
        {cube.name: cube for cube in (facts, cities)},
        mode=cast(FederationMode, mode),
        viewer=AuthContext(viewer_id="alias-reader"),
    )
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    with duckdb.connect() as local:
        local.execute("CREATE TABLE alias_cities(id VARCHAR, city VARCHAR)")
        local.execute("INSERT INTO alias_cities VALUES ('A','Delhi'),('B','Rome')")
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(local))
        result = engine.run(restored)
    assert result.columns == ["city", emitted_alias, "total"]
    assert result.rows == ([("Rome", 1, 90)] if real_having else [("Delhi", 3, 60)])
    assert [
        (meta.name, meta.kind, meta.storage_type, meta.masked) for meta in result.column_meta
    ] == [
        ("city", "dimension", "string", False),
        (emitted_alias, "measure", "integer", False),
        ("total", "measure", "number", False),
    ]
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns
    assert result.analysis.result is not None
    nodes = {node.node_id: node for node in result.analysis.nodes}
    ((ordered_id, direction),) = result.analysis.result.order
    assert nodes[ordered_id].catalog_ref == ("facts.total" if real_having else "facts.n")
    assert direction == "desc"
    if clause != "order":
        (predicate_id,) = result.analysis.result.predicate_ids
        assert nodes[nodes[predicate_id].operand_ids[0]].catalog_ref == (
            "facts.total" if real_having else "facts.n"
        )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("alias", [None, "t"])
@pytest.mark.parametrize("ordered", [False, True])
def test_native_time_output_base_spelling_alias_preserves_rows_and_coordinates(
    backend: _Backend, mode: str, alias: str | None, ordered: bool
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("native fact plus DuckDB lookup requires distinct backends")
    facts = Cube(
        name="facts",
        table=f"{backend.prefix}events",
        alias="f",
        dialect=backend.dialect,
        base_predicate="{f}.region <> 'Z'",
        dimensions=[Dimension(name="region", sql="{f}.region", type="string")],
        time_dimensions=[TimeDimension(name="t", sql="{f}.occurred_at")],
        measures=[Measure(name="n", sql="*", agg="count")],
        joins=[Join(to="cities", relationship="many_to_one", on="{f}.region = {c}.id")],
    )
    cities = Cube(
        name="cities",
        table="time_alias_cities",
        alias="c",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{c}.id", type="string"),
            Dimension(name="city", sql="{c}.city", type="string"),
        ],
    )
    coordinate = alias if alias is not None else "t_day"
    query = SemanticQuery(
        dimensions=["cities.city"],
        measures=["facts.n"],
        time_dimension=TimeWindow(
            dimension="facts.t", granularity="day", range=("2024-01-01", "2024-01-04")
        ),
        aliases={alias: "facts.t"} if alias is not None else {},
        order=[(coordinate, "asc"), ("cities.city", "asc")] if ordered else [],
    )
    plan = compile_federated_query(
        query,
        {cube.name: cube for cube in (facts, cities)},
        mode=cast(FederationMode, mode),
    )
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    expected = [
        ("Delhi", dt.date(2024, 1, 1), 2),
        ("Delhi", dt.date(2024, 1, 3), 1),
        ("Rome", dt.date(2024, 1, 3), 1),
    ]
    with duckdb.connect() as local:
        local.execute("CREATE TABLE time_alias_cities(id VARCHAR, city VARCHAR)")
        local.execute("INSERT INTO time_alias_cities VALUES ('A','Delhi'),('B','Rome')")
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(local))
        for artifact in (plan, restored):
            result = engine.run(artifact)
            assert result.columns == ["city", coordinate, "n"]
            assert [(meta.name, meta.kind, meta.masked) for meta in result.column_meta] == [
                ("city", "dimension", False),
                (coordinate, "time", False),
                ("n", "measure", False),
            ]
            rows: list[tuple[object, dt.date, object]] = []
            for city, bucket, count in result.rows:
                assert isinstance(bucket, dt.datetime)
                if backend.dialect == Dialect.CLICKHOUSE:
                    assert bucket.utcoffset() is not None
                    bucket = bucket.astimezone(dt.UTC)
                else:
                    assert bucket.tzinfo is None
                assert bucket.time() == dt.time()
                rows.append((city, bucket.date(), count))
            if ordered:
                assert rows == expected
            else:
                assert Counter(rows) == Counter(expected)
            assert [output.sql_alias for output in result.analysis.outputs] == result.columns
            nodes = {node.node_id: node for node in result.analysis.nodes}
            assert [nodes[output.node_id].catalog_ref for output in result.analysis.outputs] == [
                "cities.city",
                "facts.t",
                "facts.n",
            ]
            assert result.analysis.result is not None
            if ordered:
                ((time_id, time_direction), (city_id, city_direction)) = (
                    result.analysis.result.order
                )
                assert nodes[time_id].catalog_ref == "facts.t"
                assert nodes[city_id].catalog_ref == "cities.city"
                assert (time_direction, city_direction) == ("asc", "asc")
            else:
                assert result.analysis.result.order == ()


@pytest.mark.parametrize("entrypoint", ["native", "federated"])
@pytest.mark.parametrize("aliased", [False, True])
def test_native_ungrouped_time_window_preserves_rows_and_only_selected_grain(
    backend: _Backend, entrypoint: str, aliased: bool
) -> None:
    cube = Cube(
        name="facts",
        table=f"{backend.prefix}events",
        alias="f",
        dialect=backend.dialect,
        dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
        time_dimensions=[TimeDimension(name="t", sql="{f}.occurred_at")],
    )
    query = SemanticQuery(
        dimensions=["facts.id"],
        ungrouped=True,
        aliases={"first": "facts.id", "second": "facts.id"} if aliased else {},
        time_dimension=TimeWindow(
            dimension="facts.t", granularity="day", range=("2024-01-01", "2024-01-02")
        ),
        order=[("second" if aliased else "facts.id", "asc")],
        limit=10,
    )
    output_name = "second" if aliased else "id"
    if entrypoint == "native":
        compiled = compile_query(query, {cube.name: cube})
        assert backend.rows(compiled) == [{output_name: 1}, {output_name: 2}]
        analysis = compiled.analysis
    else:
        plan = compile_federated_query(query, {cube.name: cube})
        result = Engine(adapters={backend.dialect: backend.adapter}).run(plan)
        assert result.columns == [output_name]
        assert result.rows == [(1,), (2,)]
        assert [output.sql_alias for output in result.analysis.outputs] == [output_name]
        assert result.analysis == plan.fragments[0].analysis
        analysis = result.analysis
    assert analysis.result is not None
    nodes = {node.node_id: node for node in analysis.nodes}
    assert analysis.result.grain_kind == "rows"
    assert [nodes[node_id].catalog_ref for node_id in analysis.result.grain_node_ids] == [
        "facts.id"
    ]
    (time_binding,) = [
        binding for binding in analysis.binding_dependencies if binding.kind == "time_range"
    ]
    assert time_binding.reference == "facts.t"
    assert time_binding.operator == "half_open"
    population = next(
        population
        for population in analysis.populations
        if population.population_id == analysis.result.population_ref
    )
    (predicate_id,) = population.predicate_ids
    assert analysis.result.predicate_ids == ()
    assert nodes[predicate_id].catalog_ref == "facts.t"
    assert nodes[predicate_id].binding_refs == (time_binding.slot,)
    assert analysis.result.time_policy is not None
    assert analysis.result.time_policy.current_binding_ref == time_binding.slot
    assert analysis.result.time_policy.granularity is None
    assert analysis.result.time_policy.week_start is None
    assert analysis.result.time_policy.fill_value is None


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("through_view", [False, True])
@pytest.mark.parametrize("alias", ["facts.renamed", "facts.missing"])
def test_native_authenticated_output_alias_authorizes_and_binds_selected_count(
    backend: _Backend, entrypoint: str, through_view: bool, alias: str
) -> None:
    cube = Cube(
        name="facts",
        table=f"{backend.prefix}events",
        alias="f",
        dialect=backend.dialect,
        dimensions=[Dimension(name="region", sql="{f}.region", type="string")],
        measures=[
            Measure(name="n", sql="*", agg="count"),
            Measure(name="renamed", sql="{f}.amount", agg="sum", required_roles=["admin"]),
        ],
    )
    view = View(name="public", fields={"count": "facts.n"})
    views = {view.name: view}
    selected = "public.count" if through_view else "facts.n"
    query = SemanticQuery(
        dimensions=["facts.region"],
        measures=[selected],
        aliases={"first": selected, alias: selected},
        having=[Filter(dimension=alias, op="gte", values=[2])],
        order=[(alias, "desc")],
    )
    viewer = AuthContext(viewer_id="count-reader")
    compiled = (
        compile_query(query, {cube.name: cube}, views=views, viewer=viewer)
        if entrypoint == "query"
        else compile_plan(
            to_logical_plan(query, {cube.name: cube}, views=views),
            {cube.name: cube},
            views=views,
            viewer=viewer,
        )
    )
    assert backend.rows(compiled) == [{"region": "A", alias: 3}]
    assert compiled.columns == ["region", alias]
    assert [meta.name for meta in compiled.column_meta] == compiled.columns
    assert compiled.analysis.result is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    ((ordered_id, direction),) = compiled.analysis.result.order
    assert nodes[ordered_id].catalog_ref == "facts.n"
    assert direction == "desc"
    (predicate_id,) = compiled.analysis.result.predicate_ids
    assert nodes[nodes[predicate_id].operand_ids[0]].catalog_ref == "facts.n"


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


@pytest.mark.parametrize("entrypoint", ["semantic-query", "semantic-sql"])
@pytest.mark.parametrize(
    ("predicate", "expected_ids"),
    [
        (
            BoolExpr(
                op="or",
                children=[
                    BoolExpr(
                        op="and",
                        children=[
                            Filter(dimension="events.region", op="eq", values=["A"]),
                            Filter(dimension="events.amount", op="gt", values=[15]),
                        ],
                    ),
                    BoolExpr(
                        op="and",
                        children=[
                            Filter(dimension="events.region", op="eq", values=["B"]),
                            Filter(dimension="events.amount", op="lt", values=[50]),
                        ],
                    ),
                ],
            ),
            [2, 3],
        ),
        (
            BoolExpr(
                op="and",
                children=[
                    BoolExpr(
                        op="or",
                        children=[
                            Filter(dimension="events.amount", op="gt", values=[15]),
                            Filter(dimension="events.region", op="eq", values=["Z"]),
                        ],
                    ),
                    Filter(dimension="events.region", op="eq", values=["A"]),
                ],
            ),
            [2, 3],
        ),
        (
            BoolExpr(
                op="not",
                children=[
                    BoolExpr(
                        op="and",
                        children=[
                            BoolExpr(
                                op="or",
                                children=[
                                    Filter(dimension="events.amount", op="gt", values=[15]),
                                    Filter(dimension="events.region", op="eq", values=["Z"]),
                                ],
                            ),
                            Filter(dimension="events.region", op="eq", values=["A"]),
                        ],
                    )
                ],
            ),
            [1, 4, 5],
        ),
        (
            BoolExpr(
                op="not",
                children=[Filter(dimension="events.amount", op="gt", values=[15])],
            ),
            [1],
        ),
        (
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="events.amount", op="is_null"),
                    BoolExpr(
                        op="and",
                        children=[
                            Filter(dimension="events.region", op="eq", values=["A"]),
                            Filter(dimension="events.amount", op="lte", values=[10]),
                        ],
                    ),
                ],
            ),
            [1, 5],
        ),
    ],
    ids=["or-of-and", "and-of-or", "nested-not", "not-with-null", "null-or-conjunction"],
)
def test_boolean_predicates_preserve_row_membership(
    backend: _Backend, predicate: BoolExpr, expected_ids: list[int], entrypoint: str
) -> None:
    cube = Cube(
        name="events",
        table=f"{backend.prefix}events",
        alias="e",
        dialect=backend.dialect,
        dimensions=[
            Dimension(name="id", sql="{e}.id", type="number"),
            Dimension(name="region", sql="{e}.region", type="string"),
            Dimension(name="amount", sql="{e}.amount", type="number"),
        ],
    )
    catalog = Catalog([cube])
    query = SemanticQuery(
        dimensions=["events.id"],
        where=predicate,
        limit=100,
        order=[("events.id", "asc")],
    )
    if entrypoint == "semantic-sql":
        query = parse_sql_statement(query_to_sql(query), catalog.as_dict()).query
    compiled = catalog.compile(query)
    assert [int(row["id"]) for row in backend.rows(compiled)] == expected_ids


def test_aggregate_numeric_membership_and_hidden_operands(backend: _Backend) -> None:
    query = SemanticQuery(
        dimensions=["events.region"],
        measures=["events.amount", "events.n", "events.mean", "events.minimum", "events.maximum"],
        derived_measures=[
            InlineDerived(name="rate", op="ratio", operands=["events.amount", "events.views"])
        ],
    )
    compiled = backend.compile(query)
    rows = {row["region"]: row for row in backend.rows(compiled)}
    assert set(rows) == {"A", "B", "Z"}
    assert float(rows["A"]["amount"]) == 60
    assert int(rows["A"]["n"]) == 3
    assert float(rows["A"]["mean"]) == 20
    assert float(rows["A"]["minimum"]) == 10
    assert float(rows["A"]["maximum"]) == 30
    assert float(rows["A"]["rate"]) == pytest.approx(0.2)
    assert rows["Z"]["amount"] is None
    assert rows["Z"]["mean"] is None
    assert rows["Z"]["minimum"] is None
    assert rows["Z"]["maximum"] is None
    assert rows["Z"]["rate"] is None
    assert int(rows["Z"]["n"]) == 1
    assert any(node.catalog_ref == "events.views" for node in compiled.analysis.nodes)


def test_aliases_catalog_ratio_and_output_order(backend: _Backend) -> None:
    query = SemanticQuery(
        dimensions=["events.region"],
        measures=["events.share", "events.mean", "events.amount"],
        aliases={"area": "events.region", "rate": "events.share", "net": "events.amount"},
    )
    compiled = backend.compile(query)
    assert compiled.columns == ["area", "rate", "mean", "net"]
    rows = {row["area"]: row for row in backend.rows(compiled)}
    assert float(rows["A"]["rate"]) == pytest.approx(0.2)
    assert float(rows["B"]["rate"]) == pytest.approx(0.9)
    assert float(rows["A"]["net"]) == 60


def test_distinct_and_median(backend: _Backend) -> None:
    compiled = backend.compile(
        SemanticQuery(
            dimensions=["events.region"],
            measures=[
                "events.distinct_ids",
                "events.median",
                "events.p75",
                "events.p90",
                "events.p95",
            ],
        )
    )
    rows = {row["region"]: row for row in backend.rows(compiled)}
    assert int(rows["A"]["distinct_ids"]) == 3
    assert float(rows["A"]["median"]) == 20
    assert int(rows["B"]["distinct_ids"]) == 1
    assert float(rows["B"]["median"]) == 90
    assert float(rows["A"]["p75"]) == pytest.approx(25)
    assert float(rows["A"]["p90"]) == pytest.approx(28)
    assert float(rows["A"]["p95"]) == pytest.approx(29)


def test_stored_count_rollup_matches_base(backend: _Backend) -> None:
    query = SemanticQuery(dimensions=["events.region"], measures=["events.amount", "events.n"])
    base = backend.compile(query)
    rolled = backend.compile(query, rollup=True)
    assert rolled.applied_rollup == "by_region"
    for artifact in (base, rolled):
        rows = {row["region"]: row for row in backend.rows(artifact)}
        assert {key: int(row["n"]) for key, row in rows.items()} == {"A": 3, "B": 1, "Z": 1}
        assert float(rows["A"]["amount"]) == 60


def test_dense_time_fill_executes_with_untouched_bindings(backend: _Backend) -> None:
    compiled = backend.compile(
        SemanticQuery(
            measures=["events.amount", "events.n"],
            time_dimension=TimeWindow(
                dimension="events.at",
                granularity="day",
                range=("2024-01-01", "2024-01-05"),
                fill_nulls_with=0,
            ),
        )
    )
    rows = backend.rows(compiled)
    time_alias = compiled.columns[0]
    by_day = {str(row[time_alias])[:10]: (float(row["amount"]), int(row["n"])) for row in rows}
    assert by_day == {
        "2024-01-01": (30, 2),
        "2024-01-02": (0, 0),
        "2024-01-03": (120, 2),
        "2024-01-04": (0, 1),
    }


@pytest.mark.parametrize("entrypoint", ["query", "plan", "federated"])
@pytest.mark.parametrize("measure_name", ["amount", "n"])
@pytest.mark.parametrize("mask", [None, "'REDACTED'", ""])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_native_masked_aggregate_preserves_population_cardinality(
    backend: _Backend,
    coordinate_catalog: dict[str, Cube],
    entrypoint: str,
    measure_name: str,
    mask: str | None,
    grouped: bool,
    empty: bool,
) -> None:
    orders = coordinate_catalog["orders"]
    catalog = {
        "orders": orders.model_copy(
            update={
                "measures": [
                    measure.model_copy(
                        update={
                            "sql": "{o}.protected_column_does_not_exist",
                            "required_roles": ["reader"],
                            "mask_roles": ["reader"],
                            "mask_value": mask,
                        }
                    )
                    for measure in orders.measures
                ]
            }
        )
    }
    query = SemanticQuery(
        dimensions=["orders.id"] if grouped else [],
        measures=[f"orders.{measure_name}"],
        filters=[
            Filter(dimension="orders.id", op="lt", values=[0])
            if empty
            else Filter(dimension="orders.id", op="in", values=[1, 2])
        ],
        order=[("orders.id", "asc")] if grouped else [],
    )
    viewer = AuthContext(viewer_id="masked-reader", roles=["reader"])
    rows: collections.abc.Iterable[collections.abc.Sequence[Any]]
    if entrypoint == "federated":
        plan = compile_federated_query(query, catalog, viewer=viewer)
        # The native fragment and the single-fragment executor expose only
        # the selected outputs, never the protected aggregate input.
        assert len(plan.fragments) == 1
        fragment = plan.fragments[0]
        direct = backend.adapter.execute(fragment.sql, fragment.params)
        result = Engine(adapters={backend.dialect: backend.adapter}).run(plan)
        assert direct.rows == result.rows
        rows, columns, metadata, analysis = (
            result.rows,
            result.columns,
            result.column_meta,
            result.analysis,
        )
    else:
        compiled = (
            compile_plan(to_logical_plan(query, catalog), catalog, viewer=viewer)
            if entrypoint == "plan"
            else compile_query(query, catalog, viewer=viewer)
        )
        executed = backend.adapter.execute(compiled.sql, compiled.params)
        rows, columns, metadata, analysis = (
            executed.rows,
            compiled.columns,
            compiled.column_meta,
            compiled.analysis,
        )
    constant = None if mask is None else mask.strip("'")
    expected = ([] if empty else [(1, constant), (2, constant)]) if grouped else [(constant,)]
    assert rows == expected
    assert columns == (["id"] if grouped else []) + [measure_name]
    assert [(meta.name, meta.masked) for meta in metadata] == [
        (name, name == measure_name) for name in columns
    ]
    assert metadata[-1].additive
    assert analysis is not None
    nodes = {node.node_id: node for node in analysis.nodes}
    assert [(output.sql_alias, nodes[output.node_id].masked) for output in analysis.outputs] == [
        (name, name == measure_name) for name in columns
    ]


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("population", ["both", "current-only", "prior-only", "empty"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("mask", [None, "'REDACTED'", ""])
def test_native_masked_comparison_masks_every_facet_after_period_matching(
    backend: _Backend,
    coordinate_catalog: dict[str, Cube],
    entrypoint: str,
    population: str,
    grouped: bool,
    mask: str | None,
) -> None:
    orders = coordinate_catalog["orders"]
    catalog = {
        "orders": orders.model_copy(
            update={
                "measures": [
                    measure.model_copy(
                        update={
                            "sql": "{o}.protected_column_does_not_exist",
                            "required_roles": ["reader"],
                            "mask_roles": ["reader"],
                            "mask_value": mask,
                        }
                    )
                    for measure in orders.measures
                ]
            }
        )
    }
    current = (
        ("2024-02-01", "2024-03-01")
        if population in ("both", "current-only")
        else ("2024-03-01", "2024-04-01")
    )
    prior = (
        ("2024-01-01", "2024-02-01")
        if population in ("both", "prior-only")
        else ("2023-12-01", "2024-01-01")
    )
    query = SemanticQuery(
        dimensions=["orders.id"] if grouped else [],
        measures=["orders.amount", "orders.n"],
        time_dimension=TimeWindow(dimension="orders.at", range=current),
        compare=CompareWindow(mode="explicit", range=prior),
        order=[("orders.id", "asc")] if grouped else [],
    )
    viewer = AuthContext(viewer_id="masked-reader", roles=["reader"])
    rows: collections.abc.Iterable[collections.abc.Sequence[Any]]
    compiled = (
        compile_plan(to_logical_plan(query, catalog), catalog, viewer=viewer)
        if entrypoint == "plan"
        else compile_query(query, catalog, viewer=viewer)
    )
    executed = backend.adapter.execute(compiled.sql, compiled.params)
    rows, columns, metadata, analysis = (
        executed.rows,
        compiled.columns,
        compiled.column_meta,
        compiled.analysis,
    )
    constant = None if mask is None else mask.strip("'")
    facets = (constant,) * 8
    ids = ([1, 2] if population in ("both", "current-only") else []) + (
        [3, 4] if population in ("both", "prior-only") else []
    )
    expected = [(key, *facets) for key in ids] if grouped else [facets]
    assert rows == expected
    metric_columns = [
        f"{measure}_{facet}"
        for measure in ("amount", "n")
        for facet in ("current", "prior", "delta", "pct_change")
    ]
    assert columns == (["id"] if grouped else []) + metric_columns
    assert [(meta.name, meta.kind, meta.masked) for meta in metadata] == [
        (name, "dimension" if name == "id" else "computed", name != "id") for name in columns
    ]
    assert analysis is not None
    nodes = {node.node_id: node for node in analysis.nodes}
    assert [(output.sql_alias, nodes[output.node_id].masked) for output in analysis.outputs] == [
        (name, name != "id") for name in columns
    ]


@pytest.mark.parametrize("mask", [None, "'REDACTED'", ""])
def test_native_dense_fill_does_not_replace_a_selected_measure_mask(
    backend: _Backend, coordinate_catalog: dict[str, Cube], mask: str | None
) -> None:
    orders = coordinate_catalog["orders"]
    catalog = {
        "orders": orders.model_copy(
            update={
                "measures": [
                    orders.measures[0].model_copy(
                        update={
                            "sql": "{o}.protected_column_does_not_exist",
                            "required_roles": ["reader"],
                            "mask_roles": ["reader"],
                            "mask_value": mask,
                        }
                    )
                ]
            }
        )
    }
    compiled = compile_query(
        SemanticQuery(
            measures=["orders.amount"],
            time_dimension=TimeWindow(
                dimension="orders.at",
                range=("2024-02-01", "2024-02-03"),
                granularity="day",
                fill_nulls_with=0,
            ),
            order=[("orders.at", "asc")],
        ),
        catalog,
        viewer=AuthContext(viewer_id="masked-reader", roles=["reader"]),
    )
    result = backend.adapter.execute(compiled.sql, compiled.params)
    constant = None if mask is None else mask.strip("'")
    assert [(str(row[0])[:10], row[1]) for row in result.rows] == [
        ("2024-02-01", constant),
        ("2024-02-02", constant),
    ]
    assert compiled.column_meta[-1].masked


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("mask", [None, "'REDACTED'", ""])
def test_native_unmasked_catalog_ratio_keeps_independently_masked_operands(
    backend: _Backend,
    coordinate_catalog: dict[str, Cube],
    empty: bool,
    mask: str | None,
) -> None:
    orders = coordinate_catalog["orders"]
    catalog = {
        "orders": orders.model_copy(
            update={
                "measures": [
                    *[
                        measure.model_copy(
                            update={
                                "required_roles": ["reader"],
                                "mask_roles": ["reader"],
                                "mask_value": mask,
                            }
                        )
                        for measure in orders.measures
                    ],
                    Measure(
                        name="public_rate",
                        sql="",
                        agg="ratio",
                        numerator="amount",
                        denominator="n",
                    ),
                ]
            }
        )
    }
    compiled = compile_query(
        SemanticQuery(
            measures=["orders.amount", "orders.n", "orders.public_rate"],
            filters=[
                Filter(dimension="orders.id", op="lt", values=[0])
                if empty
                else Filter(dimension="orders.id", op="in", values=[1, 2])
            ],
        ),
        catalog,
        viewer=AuthContext(viewer_id="masked-reader", roles=["reader"]),
    )
    constant = None if mask is None else mask.strip("'")
    assert backend.adapter.execute(compiled.sql, compiled.params).rows == [
        (constant, constant, None if empty else 15)
    ]
    assert [meta.masked for meta in compiled.column_meta] == [True, True, False]


@pytest.fixture(scope="module", params=["seconds", "micros"])
def instant_window_sources(
    backend: _Backend, request: pytest.FixtureRequest
) -> tuple[dict[str, Cube], list[tuple[dt.datetime, str, int]]]:
    from semql.model import TimePartition, TimePartitionedSource

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("native timestamp binding witness")
    pivot = dt.datetime(2024, 1, 2, tzinfo=dt.UTC)
    facts = [
        (pivot - dt.timedelta(days=1), "shared", 2),
        (pivot - dt.timedelta(seconds=2), "prior_only", 3),
        (pivot - dt.timedelta(seconds=1), "shared", 5),
        (pivot, "shared", 7),
        (pivot + dt.timedelta(seconds=1), "shared", 17),
        (pivot + dt.timedelta(seconds=2), "current_only", 19),
        (pivot + dt.timedelta(hours=2), "current_only", 29),
        (pivot + dt.timedelta(hours=12), "current_only", 23),
        (pivot + dt.timedelta(days=1), "outside", 1000),
    ]
    if request.param == "micros":
        facts.extend(
            [
                (pivot + dt.timedelta(microseconds=1), "shared", 11),
                (pivot + dt.timedelta(microseconds=2), "current_only", 13),
            ]
        )
    token = uuid.uuid4().hex
    sources: list[TimePartitionedSource] = []
    for name, start, end in (
        ("prior", None, pivot),
        ("current", pivot, pivot + dt.timedelta(days=1)),
        ("outside", pivot + dt.timedelta(days=1), None),
    ):
        table = backend.prefix + "instant_window_" + token + "_" + name
        selected = [
            (stamp, region, amount)
            for stamp, region, amount in facts
            if (start is None or start <= stamp) and (end is None or stamp < end)
        ]
        if backend.dialect == Dialect.CLICKHOUSE:
            timestamp = (
                "DateTime64(6, 'Asia/Kolkata')"
                if request.param == "micros"
                else "DateTime('Asia/Kolkata')"
            )
            backend.setup(
                f"CREATE TABLE {table} (at {timestamp}, region String, amount Int32) ENGINE=Memory"
            )
            # Source literals are owning-column wall clocks, while every query
            # endpoint below denotes a UTC instant independently of this clock.
            values = ",".join(
                f"('{stamp.astimezone(ZoneInfo('Asia/Kolkata')).replace(tzinfo=None)}',"
                f"'{region}',{amount})"
                for stamp, region, amount in selected
            )
        else:
            backend.setup(f"CREATE TABLE {table} (at TIMESTAMPTZ, region VARCHAR, amount INTEGER)")
            values = ",".join(
                f"('{stamp.isoformat()}','{region}',{amount})" for stamp, region, amount in selected
            )
        backend.setup(f"INSERT INTO {table} VALUES {values}")
        sources.append(
            TimePartitionedSource(
                name=name,
                table=table,
                range_start=None if start is None else start.isoformat(),
                range_end=None if end is None else end.isoformat(),
            )
        )
    cube = Cube(
        name="instant_events",
        alias="i",
        dialect=backend.dialect,
        timezone="Asia/Kolkata",
        physical_sources=sources,
        time_partition=TimePartition(time_dimension="at"),
        dimensions=[Dimension(name="region", sql="{i}.region", type="string")],
        time_dimensions=[TimeDimension(name="at", sql="{i}.at")],
        measures=[Measure(name="amount", sql="{i}.amount", agg="sum", unit="currency")],
    )
    return {cube.name: cube}, facts


def _native_instant_window_artifacts(
    backend: _Backend,
    query: SemanticQuery,
    catalog: dict[str, Cube],
    *,
    dialects: dict[Dialect, DialectStrategy] | None = None,
) -> collections.abc.Iterator[
    tuple[collections.abc.Iterable[collections.abc.Sequence[Any]], CompiledQuery]
]:
    from semql.federate import FederatedPlan

    logical = to_logical_plan(query, catalog)
    source = catalog["instant_events"]
    if source.physical_sources:
        logical = apply_partition_to_plan(logical, source)
    for compiled in (
        compile_query(query, catalog, dialects=dialects),
        compile_plan(logical, catalog, dialects=dialects),
    ):
        executed = backend.adapter.execute(compiled.sql, compiled.params)
        assert executed.columns == compiled.columns
        yield executed.rows, compiled
    if query.compare is not None:
        return
    plan = compile_federated_query(query, catalog, dialects=dialects)
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    result = Engine(adapters={backend.dialect: backend.adapter}).run(restored)
    assert result.columns == restored.columns
    assert result.column_meta == restored.column_meta
    assert result.analysis == restored.analysis
    yield result.rows, restored.fragments[0]


def _instant_comparison_bag(
    facts: list[tuple[dt.datetime, str, int]],
    current: tuple[dt.datetime, dt.datetime],
    prior: tuple[dt.datetime, dt.datetime],
) -> Counter[tuple[object, ...]]:
    populations: list[dict[str, int]] = []
    for start, end in (current, prior):
        totals: dict[str, int] = {}
        for stamp, region, amount in facts:
            if start <= stamp < end:
                totals[region] = totals.get(region, 0) + amount
        populations.append(totals)
    now, before = populations
    return Counter(
        (
            region,
            now.get(region),
            before.get(region),
            now.get(region, 0) - before.get(region, 0),
            (
                Fraction((now[region] - before[region]) * 100, before[region])
                if region in now and before.get(region, 0) > 0
                else None
            ),
        )
        for region in now.keys() | before.keys()
    )


def _assert_instant_comparison_rows(
    rows: collections.abc.Iterable[collections.abc.Sequence[Any]],
    expected: Counter[tuple[object, ...]],
) -> None:
    observed: Counter[tuple[object, ...]] = Counter()
    ratios = {row[:4]: row[4] for row in expected}
    for row in rows:
        # CH JSON quotes Int64 SUMs; PG returns exact integer totals and NUMERIC
        # percentages. Preserve exact totals, NULLs and duplicate row counts.
        key = (row[0], *(None if value is None else Decimal(str(value)) for value in row[1:4]))
        observed[key] += 1
        assert key in ratios
        ratio = ratios[key]
        percentage = row[4]
        if ratio is None:
            assert percentage is None
            continue
        assert isinstance(ratio, Fraction)
        if isinstance(percentage, Decimal):
            assert percentage.is_finite()
            exponent = percentage.as_tuple().exponent
            assert isinstance(exponent, int)
            actual = Fraction(percentage)
            tolerance = Fraction(10) ** exponent / 2
        elif isinstance(percentage, float):
            assert math.isfinite(percentage)
            actual = Fraction.from_float(percentage)
            tolerance = Fraction.from_float(math.ulp(percentage)) * 2
        else:
            assert isinstance(percentage, int)
            actual = Fraction(percentage)
            tolerance = Fraction(0)
        assert abs(actual - ratio) <= tolerance
    assert observed == Counter({row[:4]: count for row, count in expected.items()})


@pytest.mark.parametrize(("axis_type", "year"), [("date", 2024), ("date", 2200), ("time", 2024)])
@pytest.mark.parametrize("mode", ["plain", "dense", "previous_period", "explicit"])
def test_clickhouse_bound_builtin_codec_delegate_preserves_exact_window_bags(
    backend: _Backend, axis_type: Literal["date", "time"], year: int, mode: str
) -> None:
    if backend.dialect != Dialect.CLICKHOUSE:
        pytest.skip("native ClickHouse bound-codec ownership witness")
    table = backend.prefix + "bound_time_codec_" + uuid.uuid4().hex
    clock = ZoneInfo("Asia/Kolkata")
    physical_type = "Date32" if axis_type == "date" else "DateTime64(6, 'Asia/Kolkata')"
    backend.setup(
        f"CREATE TABLE {table} "
        f"(occurred_at {physical_type}, region String, amount Int32) ENGINE=Memory"
    )
    facts = [
        (dt.datetime(year, 1, day, tzinfo=dt.UTC), "all", amount)
        for day, amount in ((1, 5), (2, 17), (3, 29))
    ]
    for stamp, region, amount in facts:
        literal = (
            stamp.date().isoformat()
            if axis_type == "date"
            else str(stamp.astimezone(clock).replace(tzinfo=None))
        )
        backend.setup(f"INSERT INTO {table} VALUES ('{literal}','{region}',{amount})")
    cube = Cube(
        name="instant_events",
        table=table,
        alias="i",
        dialect=Dialect.CLICKHOUSE,
        timezone="Asia/Kolkata",
        dimensions=[Dimension(name="region", sql="{i}.region", type="string")],
        measures=[Measure(name="amount", sql="{i}.amount", agg="sum")],
        time_dimensions=[TimeDimension(name="at", sql="{i}.occurred_at", type=axis_type)],
    )
    inner = ClickHouseDialect()

    class Delegate:
        def __getattr__(self, name: str) -> object:
            return getattr(inner, name)

    strategy = cast(DialectStrategy, Delegate())
    start = dt.datetime(year, 1, 2, microsecond=1, tzinfo=dt.UTC)
    end = start + dt.timedelta(days=1)
    prior = (start - dt.timedelta(days=1), start)
    compare: CompareWindow | None = None
    if mode == "previous_period":
        compare = CompareWindow(mode="previous_period")
    elif mode == "explicit":
        compare = CompareWindow(mode="explicit", range=(prior[0].isoformat(), prior[1].isoformat()))
    query = SemanticQuery(
        dimensions=[] if mode == "dense" else ["instant_events.region"],
        measures=["instant_events.amount"],
        time_dimension=TimeWindow(
            dimension="instant_events.at",
            range=(start.isoformat(), end.isoformat()),
            granularity="day" if mode == "dense" else None,
            fill_nulls_with=0 if mode == "dense" else None,
        ),
        compare=compare,
    )
    for rows, compiled in _native_instant_window_artifacts(
        backend, query, {cube.name: cube}, dialects={Dialect.CLICKHOUSE: strategy}
    ):
        if compare is not None:
            _assert_instant_comparison_rows(
                rows, _instant_comparison_bag(facts, (start, end), prior)
            )
        elif mode == "plain":
            assert Counter((region, Decimal(str(amount))) for region, amount in rows) == Counter(
                [("all", 29)]
            )
        else:
            observed: Counter[tuple[dt.datetime, Decimal]] = Counter()
            for bucket, amount in rows:
                if isinstance(bucket, str):
                    bucket = dt.datetime.fromisoformat(bucket)
                    if axis_type == "time":
                        bucket = bucket.replace(tzinfo=clock)
                assert isinstance(bucket, dt.datetime)
                if axis_type == "time":
                    assert bucket.tzinfo is not None
                    bucket = bucket.astimezone(dt.UTC)
                else:
                    assert bucket.tzinfo is None
                observed[(bucket, Decimal(str(amount)))] += 1
            expected_buckets = (
                [(dt.datetime(year, 1, 2), 0), (dt.datetime(year, 1, 3), 29)]
                if axis_type == "date"
                else [
                    (dt.datetime(year, 1, 1, 18, 30, tzinfo=dt.UTC), 0),
                    (dt.datetime(year, 1, 2, 18, 30, tzinfo=dt.UTC), 29),
                ]
            )
            assert observed == Counter(expected_buckets)
        assert compiled.analysis.result is not None
        assert compiled.analysis.result.time_policy is not None
        assert compiled.analysis.result.time_policy.timezone == (
            None if axis_type == "date" else "Asia/Kolkata"
        )
        assert compiled.analysis.result.time_policy.alignment == (
            mode if compare is not None else "half_open"
        )


@pytest.mark.parametrize("mode", ["previous_period", "explicit"])
@pytest.mark.parametrize(
    "window",
    [
        ("2024-01-02", "2024-01-03"),
        ("2024-01-02T05:30:00+05:30", "2024-01-02T19:00:00-05:00"),
        ("2024-01-02T05:30:00.000001+05:30", "2024-01-01T19:00:00.000002-05:00"),
        ("2024-01-02T05:30:00.000001+05:30", "2024-01-01T19:00:00.000003-05:00"),
        ("2024-01-02T05:30:00.000001000+05:30", "2024-01-01T19:00:00.000003000-05:00"),
        ("2024-01-02T00:00:00.000001+00:00", "2024-01-02T05:30:00.000001+05:30"),
    ],
    ids=[
        "date-only",
        "offset-equivalent",
        "one-microsecond",
        "two-microseconds",
        "lossless-trailing-zeroes",
        "empty",
    ],
)
def test_native_instant_comparison_preserves_offsets_precision_and_provenance(
    backend: _Backend,
    instant_window_sources: tuple[dict[str, Cube], list[tuple[dt.datetime, str, int]]],
    mode: str,
    window: tuple[str, str],
) -> None:
    catalog, facts = instant_window_sources
    endpoints = [dt.datetime.fromisoformat(value) for value in window]
    start, end = (
        value.replace(tzinfo=dt.UTC) if value.tzinfo is None else value.astimezone(dt.UTC)
        for value in endpoints
    )
    prior = (start - (end - start), start)
    explicit_prior: tuple[str, str] | None = None
    if mode == "explicit":
        prior_offset = dt.timezone(dt.timedelta(hours=-4))
        explicit_prior = (
            prior[0].astimezone(prior_offset).isoformat(),
            prior[1].astimezone(prior_offset).isoformat(),
        )
    query = SemanticQuery(
        dimensions=["instant_events.region"],
        measures=["instant_events.amount"],
        time_dimension=TimeWindow(dimension="instant_events.at", range=window),
        compare=CompareWindow(
            mode=cast(Literal["explicit", "previous_period"], mode),
            range=explicit_prior,
        ),
    )
    expected = _instant_comparison_bag(facts, (start, end), prior)
    for rows, compiled in _native_instant_window_artifacts(backend, query, catalog):
        _assert_instant_comparison_rows(rows, expected)
        assert compiled.columns == [
            "region",
            "amount_current",
            "amount_prior",
            "amount_delta",
            "amount_pct_change",
        ]
        assert [(meta.name, meta.kind, meta.masked) for meta in compiled.column_meta] == [
            (name, "dimension" if name == "region" else "computed", False)
            for name in compiled.columns
        ]
        analysis = compiled.analysis
        assert [output.sql_alias for output in analysis.outputs] == compiled.columns
        assert analysis.result is not None and analysis.result.time_policy is not None
        policy = analysis.result.time_policy
        assert policy.alignment == mode
        assert policy.timezone == "Asia/Kolkata"
        assert policy.current_binding_ref is not None and policy.prior_binding_ref is not None
        assert [
            binding.operator
            for binding in analysis.binding_dependencies
            if binding.stage == "compare"
        ] == [mode]
        assert policy.null_policy == "delta_coalesce_zero_pct_prior_gt_zero"
        assert set(compiled.physical_sources_hit) <= {"prior", "current"}
        if backend.dialect == Dialect.CLICKHOUSE:
            assert compiled.binding_requirements is not None
            assert all(
                item.logical_type == "time" and item.driver_type == "Int64"
                for item in compiled.binding_requirements
            )


def test_native_comparison_plan_keeps_authoritative_instant_bounds(
    backend: _Backend,
    instant_window_sources: tuple[dict[str, Cube], list[tuple[dt.datetime, str, int]]],
) -> None:
    catalog, facts = instant_window_sources
    plan = to_logical_plan(
        SemanticQuery(
            dimensions=["instant_events.region"],
            measures=["instant_events.amount"],
            time_dimension=TimeWindow(
                dimension="instant_events.at", range=("2024-01-02", "2024-01-03")
            ),
            compare=CompareWindow(mode="previous_period"),
        ),
        catalog,
    )
    start = dt.datetime(2024, 1, 2, microsecond=1, tzinfo=dt.UTC)
    end = start + dt.timedelta(microseconds=2)
    prior = (start - (end - start), start)
    assert plan.compare is not None
    plan = dataclasses.replace(
        plan,
        compare=dataclasses.replace(
            plan.compare,
            current_range=(start.isoformat(), end.isoformat()),
            prior_range=(prior[0].isoformat(), prior[1].isoformat()),
        ),
    )
    compiled = compile_plan(apply_partition_to_plan(plan, catalog["instant_events"]), catalog)
    result = backend.adapter.execute(compiled.sql, compiled.params)
    _assert_instant_comparison_rows(
        result.rows, _instant_comparison_bag(facts, (start, end), prior)
    )
    assert compiled.physical_sources_hit == ("prior", "current")
    assert compiled.analysis.result is not None
    assert compiled.analysis.result.time_policy is not None
    assert compiled.analysis.result.time_policy.alignment == "previous_period"


@pytest.mark.parametrize("fill", [None, 0])
@pytest.mark.parametrize(
    "window",
    [
        ("2024-01-02T00:00:00.000001+00:00", "2024-01-02T02:00:00.000001+00:00"),
        ("2024-01-02T05:30:00.000001+05:30", "2024-01-01T21:00:00.000001-05:00"),
        ("2024-01-02T00:00:00.000001000+00:00", "2024-01-02T02:00:00.000001000+00:00"),
        ("2024-01-02T00:00:00.000001", "2024-01-02T02:00:00.000001"),
        ("2024-01-02T00:00:00.000001+00:00", "2024-01-02T05:30:00.000001+05:30"),
    ],
    ids=["utc", "offset-equivalent", "lossless-trailing-zeroes", "naive-utc", "empty"],
)
def test_native_instant_window_and_spine_share_exact_bounds_and_owning_clock(
    backend: _Backend,
    instant_window_sources: tuple[dict[str, Cube], list[tuple[dt.datetime, str, int]]],
    fill: int | None,
    window: tuple[str, str],
) -> None:
    catalog, facts = instant_window_sources
    endpoints = [dt.datetime.fromisoformat(value) for value in window]
    start, end = (
        value.replace(tzinfo=dt.UTC) if value.tzinfo is None else value.astimezone(dt.UTC)
        for value in endpoints
    )
    clock = ZoneInfo("Asia/Kolkata")
    totals: dict[dt.datetime, int] = {}
    for stamp, _region, amount in facts:
        if start <= stamp < end:
            bucket = stamp.astimezone(clock).replace(minute=0, second=0, microsecond=0, tzinfo=None)
            totals[bucket] = totals.get(bucket, 0) + amount
    if fill is not None:
        bucket = start.astimezone(clock).replace(minute=0, second=0, microsecond=0)
        while start < end and bucket.astimezone(dt.UTC) < end:
            totals.setdefault(bucket.replace(tzinfo=None), 0)
            bucket += dt.timedelta(hours=1)
    query = SemanticQuery(
        measures=["instant_events.amount"],
        time_dimension=TimeWindow(
            dimension="instant_events.at",
            range=window,
            granularity="hour",
            fill_nulls_with=fill,
        ),
    )
    for rows, compiled in _native_instant_window_artifacts(backend, query, catalog):
        observed: Counter[tuple[object, ...]] = Counter()
        for bucket, amount in rows:
            if isinstance(bucket, str):
                bucket = dt.datetime.fromisoformat(bucket)
            assert isinstance(bucket, dt.datetime)
            if bucket.tzinfo is not None:
                bucket = bucket.astimezone(clock).replace(tzinfo=None)
            observed[(bucket, Decimal(str(amount)))] += 1
        assert observed == Counter(totals.items())
        assert [(meta.name, meta.kind) for meta in compiled.column_meta] == [
            ("at_hour", "time"),
            ("amount", "measure"),
        ]
        assert compiled.column_meta[0].storage_type == "time"
        assert compiled.analysis.result is not None
        assert compiled.analysis.result.time_policy is not None
        policy = compiled.analysis.result.time_policy
        assert policy.timezone == "Asia/Kolkata"
        assert policy.fill_value == fill
        assert policy.alignment == "half_open"
        assert policy.prior_binding_ref is None
        assert compiled.physical_sources_hit == ("current",)


@pytest.mark.parametrize("empty", [False, True])
def test_native_dense_clock_refusal_preserves_raw_and_explicit_clock_bags(
    backend: _Backend, empty: bool
) -> None:
    # DuckDB gets a private session; PostgreSQL's task-owned connection is
    # restored below. ClickHouse uses an explicitly different physical clock
    # without changing server or query settings.
    connection = duckdb.connect(":memory:") if backend.dialect == Dialect.DUCKDB else None
    active = (
        _Backend(Dialect.DUCKDB, DuckDBAdapter(connection), "", connection.execute)
        if connection is not None
        else backend
    )
    previous = None
    table = active.prefix + "dense_clock_" + uuid.uuid4().hex
    clock = "America/Los_Angeles" if active.dialect == Dialect.CLICKHOUSE else "America/New_York"
    grain: Literal["day", "hour"] = "day" if active.dialect == Dialect.CLICKHOUSE else "hour"
    window = (
        ("2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z")
        if active.dialect == Dialect.CLICKHOUSE
        else ("2024-11-03T05:00:00Z", "2024-11-03T07:00:00Z")
    )
    try:
        if active.dialect == Dialect.CLICKHOUSE:
            active.setup(
                f"CREATE TABLE {table} "
                "(occurred_at DateTime('America/Los_Angeles'), amount Int32) ENGINE=Memory"
            )
            if not empty:
                active.setup(f"INSERT INTO {table} VALUES ('2023-12-31 17:00:00',17)")
        else:
            if active.dialect == Dialect.POSTGRES:
                previous = next(iter(active.adapter.execute("SHOW TIME ZONE", {}).rows))[0]
            active.setup("SET TIME ZONE 'America/New_York'")
            active.setup(f"CREATE TABLE {table} (occurred_at TIMESTAMPTZ, amount INTEGER)")
            if not empty:
                active.setup(
                    f"INSERT INTO {table} VALUES "
                    "('2024-11-03T05:15:00Z',17),('2024-11-03T06:15:00Z',23)"
                )
        cube = Cube(
            name="instant_events",
            table=table,
            alias="i",
            dialect=active.dialect,
            measures=[Measure(name="amount", sql="{i}.amount", agg="sum")],
            time_dimensions=[TimeDimension(name="at", sql="{i}.occurred_at")],
        )
        raw = SemanticQuery(
            measures=["instant_events.amount"],
            time_dimension=TimeWindow(
                dimension="instant_events.at", granularity=grain, range=window
            ),
        )
        assert raw.time_dimension is not None
        dense = raw.model_copy(
            update={"time_dimension": raw.time_dimension.model_copy(update={"fill_nulls_with": 0})}
        )

        def bag(
            rows: collections.abc.Iterable[collections.abc.Sequence[Any]], *, explicit: bool
        ) -> Counter[tuple[dt.datetime, Decimal]]:
            result: Counter[tuple[dt.datetime, Decimal]] = Counter()
            for stamp, amount in rows:
                if isinstance(stamp, str):
                    stamp = dt.datetime.fromisoformat(stamp)
                    assert active.dialect == Dialect.CLICKHOUSE
                    stamp = stamp.replace(tzinfo=ZoneInfo(clock))
                assert isinstance(stamp, dt.datetime)
                if active.dialect == Dialect.CLICKHOUSE or not explicit:
                    assert stamp.tzinfo is not None
                    stamp = stamp.astimezone(dt.UTC)
                else:
                    assert stamp.tzinfo is None
                result[(stamp, Decimal(str(amount)))] += 1
            return result

        expected_raw: list[tuple[dt.datetime, int]] = []
        if not empty:
            if active.dialect == Dialect.CLICKHOUSE:
                expected_raw = [(dt.datetime(2023, 12, 31, 8, tzinfo=dt.UTC), 17)]
            elif active.dialect == Dialect.POSTGRES:
                expected_raw = [
                    (dt.datetime(2024, 11, 3, 5, tzinfo=dt.UTC), 17),
                    (dt.datetime(2024, 11, 3, 6, tzinfo=dt.UTC), 23),
                ]
            else:
                # DuckDB's implicit session-hour truncation combines the fold.
                expected_raw = [(dt.datetime(2024, 11, 3, 6, tzinfo=dt.UTC), 40)]
        for rows, compiled in _native_instant_window_artifacts(
            active, raw, {"instant_events": cube}
        ):
            assert bag(rows, explicit=False) == Counter(expected_raw)
            assert compiled.analysis.result is not None
            assert compiled.analysis.result.time_policy is not None
            assert compiled.analysis.result.time_policy.timezone is None
        for entrypoint in ("query", "plan", "federated"):
            with pytest.raises(ContractError) as failure:
                if entrypoint == "plan":
                    compile_plan(to_logical_plan(dense, {cube.name: cube}), {cube.name: cube})
                elif entrypoint == "federated":
                    compile_federated_query(dense, {cube.name: cube})
                else:
                    compile_query(dense, {cube.name: cube})
            assert failure.value.reason == "time_spine_clock_unproven"
            assert not any(endpoint in str(failure.value.to_payload()) for endpoint in window)

        declared = cube.model_copy(update={"timezone": clock})
        if active.dialect == Dialect.CLICKHOUSE:
            expected_filled = [
                (dt.datetime(2023, 12, 31, 8, tzinfo=dt.UTC), 0 if empty else 17),
                (dt.datetime(2024, 1, 1, 8, tzinfo=dt.UTC), 0),
            ]
            expected_explicit_raw = [] if empty else [expected_filled[0]]
        else:
            expected_filled = [(dt.datetime(2024, 11, 3, 1), 0 if empty else 40)]
            expected_explicit_raw = [] if empty else expected_filled
        for query, expected in ((raw, expected_explicit_raw), (dense, expected_filled)):
            for rows, compiled in _native_instant_window_artifacts(
                active, query, {declared.name: declared}
            ):
                assert bag(rows, explicit=True) == Counter(expected)
                assert compiled.analysis.result is not None
                assert compiled.analysis.result.time_policy is not None
                assert compiled.analysis.result.time_policy.timezone == clock
                assert compiled.analysis.result.time_policy.fill_value == (
                    0 if query is dense else None
                )
    finally:
        if previous is not None:
            active.adapter.execute(
                "SELECT set_config('TimeZone', %(zone)s, false)", {"zone": previous}
            )
        if connection is not None:
            connection.close()


@pytest.mark.parametrize("timestamp_type", ["TIMESTAMP", "TIMESTAMPTZ"])
def test_postgres_naive_window_is_utc_independently_of_session_and_column_clock(
    backend: _Backend,
    instant_window_sources: tuple[dict[str, Cube], list[tuple[dt.datetime, str, int]]],
    timestamp_type: str,
) -> None:
    if backend.dialect != Dialect.POSTGRES:
        pytest.skip("PostgreSQL session-clock witness")
    original, facts = instant_window_sources
    table = backend.prefix + "session_window_" + uuid.uuid4().hex
    backend.setup(f"CREATE TABLE {table} (at {timestamp_type}, region VARCHAR, amount INTEGER)")
    aware = timestamp_type == "TIMESTAMPTZ"
    values = ",".join(
        f"('{(stamp if aware else stamp.replace(tzinfo=None)).isoformat()}','{region}',{amount})"
        for stamp, region, amount in facts
    )
    backend.setup(f"INSERT INTO {table} VALUES {values}")
    cube = original["instant_events"].model_copy(
        update={"table": table, "physical_sources": [], "time_partition": None}
    )
    catalog = {"instant_events": cube}
    query = SemanticQuery(
        dimensions=["instant_events.region"],
        measures=["instant_events.amount"],
        time_dimension=TimeWindow(
            dimension="instant_events.at", range=("2024-01-02", "2024-01-03")
        ),
    )
    start, end = dt.datetime(2024, 1, 2, tzinfo=dt.UTC), dt.datetime(2024, 1, 3, tzinfo=dt.UTC)
    totals: dict[str, int] = {}
    for stamp, region, amount in facts:
        if start <= stamp < end:
            totals[region] = totals.get(region, 0) + amount
    previous = next(iter(backend.adapter.execute("SHOW TIME ZONE", {}).rows))[0]
    try:
        for zone in ("Asia/Kolkata", "America/Los_Angeles"):
            backend.adapter.execute(
                "SELECT set_config('TimeZone', %(zone)s, false)", {"zone": zone}
            )
            for rows, compiled in _native_instant_window_artifacts(backend, query, catalog):
                assert Counter(
                    (region, Decimal(str(amount))) for region, amount in rows
                ) == Counter(totals.items())
                assert compiled.analysis.result is not None
                assert compiled.analysis.result.time_policy is not None
                assert compiled.analysis.result.time_policy.timezone == "Asia/Kolkata"
    finally:
        backend.adapter.execute(
            "SELECT set_config('TimeZone', %(zone)s, false)", {"zone": previous}
        )


@pytest.mark.parametrize("comparison", [False, True])
def test_postgres_backend_precision_keeps_prior_boundary_partition_and_original_bound(
    backend: _Backend,
    instant_window_sources: tuple[dict[str, Cube], list[tuple[dt.datetime, str, int]]],
    comparison: bool,
) -> None:
    if backend.dialect != Dialect.POSTGRES:
        pytest.skip("PostgreSQL native fractional rounding witness")
    catalog, facts = instant_window_sources
    raw_prior = ("2024-01-01T23:59:59Z", "2024-01-02T00:00:00.0000009Z")
    current = ("2024-01-03T00:00:00Z", "2024-01-04T00:00:00Z")
    query = SemanticQuery(
        dimensions=["instant_events.region"],
        measures=["instant_events.amount"],
        time_dimension=TimeWindow(
            dimension="instant_events.at", range=current if comparison else raw_prior
        ),
        compare=CompareWindow(mode="explicit", range=raw_prior) if comparison else None,
    )
    pivot = dt.datetime(2024, 1, 2, tzinfo=dt.UTC)
    # PostgreSQL's native microsecond codec rounds .0000009 to .000001.
    # Midnight belongs; a fact exactly one microsecond later does not.
    prior = (pivot - dt.timedelta(seconds=1), pivot + dt.timedelta(microseconds=1))
    expected = _instant_comparison_bag(
        facts, (pivot + dt.timedelta(days=1), pivot + dt.timedelta(days=2)), prior
    )
    prior_totals: dict[str, int] = {}
    for stamp, region, amount in facts:
        if prior[0] <= stamp < prior[1]:
            prior_totals[region] = prior_totals.get(region, 0) + amount
    for rows, compiled in _native_instant_window_artifacts(backend, query, catalog):
        assert raw_prior[1] in compiled.params.values()
        assert {"prior", "current"} <= set(compiled.physical_sources_hit)
        if comparison:
            _assert_instant_comparison_rows(rows, expected)
        else:
            assert Counter((region, Decimal(str(amount))) for region, amount in rows) == Counter(
                prior_totals.items()
            )
        assert compiled.analysis.result is not None
        assert compiled.analysis.result.time_policy is not None
        assert compiled.analysis.result.time_policy.alignment == (
            "explicit" if comparison else "half_open"
        )


def test_compare_missing_prior_null_and_delta_policy(backend: _Backend) -> None:
    compiled = backend.compile(
        SemanticQuery(
            measures=["events.amount"],
            time_dimension=TimeWindow(dimension="events.at", range=("2024-01-01", "2024-01-05")),
            compare=CompareWindow(mode="previous_period"),
        )
    )
    rows = backend.rows(compiled)
    assert len(rows) == 1
    assert float(rows[0]["amount_current"]) == 150
    assert rows[0]["amount_prior"] is None
    assert float(rows[0]["amount_delta"]) == 150
    assert rows[0]["amount_pct_change"] is None


@pytest.fixture
def measure_mask_sources(
    backend: _Backend,
) -> collections.abc.Iterator[tuple[dict[str, Cube], Adapter]]:
    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("masked federation uses a native PostgreSQL/ClickHouse primary")
    events = Cube(
        name="events",
        table=f"{backend.prefix}events",
        alias="e",
        dialect=backend.dialect,
        measures=[
            Measure(name="amount", sql="{e}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
            Measure(name="present", sql="{e}.amount", agg="count"),
            Measure(name="mean", sql="{e}.amount", agg="avg"),
            Measure(name="filtered_n", sql="*", agg="count", filter="{e}.amount >= 20"),
            Measure(name="share", sql="", agg="ratio", numerator="amount", denominator="n"),
            Measure(name="public_share", sql="", agg="ratio", numerator="amount", denominator="n"),
        ],
        dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
        joins=[Join(to="regions", on="{e}.region = {r}.id", relationship="many_to_one")],
    )
    regions = Cube(
        name="regions",
        table="mask_regions",
        alias="r",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{r}.id", type="string"),
            Dimension(name="label", sql="{r}.label", type="string", aliases=["territory"]),
        ],
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE mask_regions (id VARCHAR, label VARCHAR)")
        connection.execute(
            "INSERT INTO mask_regions VALUES ('A','Shared'),('B','Shared'),('Z','Null')"
        )
        yield {"events": events, "regions": regions}, DuckDBAdapter(connection)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("mask_value", [None, "'REDACTED'", "'0'"])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("execution", ["sync-merge", "async-inline"])
def test_masked_federated_measures_apply_final_constants_without_protected_inputs(
    backend: _Backend,
    measure_mask_sources: tuple[dict[str, Cube], Adapter],
    mode: str,
    mask_value: str | None,
    empty: bool,
    grouped: bool,
    execution: str,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    original, lookup = measure_mask_sources
    catalog = dict(original)
    events = catalog["events"]
    catalog["events"] = events.model_copy(
        update={
            "measures": [
                measure.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": mask_value,
                    }
                )
                for measure in events.measures
            ]
        }
    )
    measures = ["events.amount", "events.n", "events.present", "events.mean", "events.filtered_n"]
    if mode == "raw_rows":
        measures.append("events.share")
    query = SemanticQuery(
        measures=measures,
        dimensions=["regions.label"] if grouped else [],
        aliases={"hidden_total": "events.amount"},
        filters=[
            Filter(dimension="regions.id", op="not_null"),
            *([Filter(dimension="events.region", op="eq", values=["missing"])] if empty else []),
        ],
    )
    plan = compile_federated_query(
        query,
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        mode=cast(FederationMode, mode),
    )
    source = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    source_result = backend.adapter.execute(source.sql, source.params)
    # All numeric measures are protected; the only permissible source values
    # here are bridge labels and mask constants, not amounts or input NULLness.
    assert all(
        value is None or isinstance(value, str) for row in source_result.rows for value in row
    )
    plan = FederatedPlan.model_validate(plan.model_dump())
    if execution == "sync-merge":
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, lookup)
        result = engine.run(plan)
    else:
        async_engine = AsyncEngine()
        async_engine.register(backend.dialect, to_async_adapter(backend.adapter))
        async_engine.register(Dialect.DUCKDB, to_async_adapter(lookup))
        result = asyncio.run(async_engine.run(plan))
    constant = mask_value.strip("'\"") if mask_value is not None else None
    masks = (constant,) * len(measures)
    expected = ([] if empty else [("Shared", *masks), ("Null", *masks)]) if grouped else [masks]
    assert Counter(tuple(row) for row in result.rows) == Counter(expected)
    assert [meta.name for meta in result.column_meta] == result.columns
    assert all(meta.masked for meta in result.column_meta if meta.kind == "measure")


@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
@pytest.mark.parametrize("empty", [False, True])
def test_unmasked_catalog_ratio_keeps_authorized_operands_separate_from_masked_outputs(
    backend: _Backend,
    measure_mask_sources: tuple[dict[str, Cube], Adapter],
    mask_value: str | None,
    empty: bool,
) -> None:
    from semql.federate import FederatedPlan

    original, lookup = measure_mask_sources
    catalog = dict(original)
    events = catalog["events"]
    catalog["events"] = events.model_copy(
        update={
            "measures": [
                measure.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": mask_value,
                    }
                )
                if measure.name in ("amount", "n")
                else measure
                for measure in events.measures
            ]
        }
    )
    query = SemanticQuery(
        measures=["events.amount", "events.n", "events.public_share"],
        filters=[
            Filter(dimension="regions.id", op="not_null"),
            *([Filter(dimension="events.region", op="eq", values=["missing"])] if empty else []),
        ],
    )
    plan = compile_federated_query(
        query,
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        mode="raw_rows",
    )
    engine = Engine(merge_engine=DuckDBMergeEngine())
    engine.register(backend.dialect, backend.adapter)
    engine.register(Dialect.DUCKDB, lookup)
    result = engine.run(FederatedPlan.model_validate(plan.model_dump()))
    # The explicit public ratio authorizes its internal aggregate computation,
    # not returning either operand's protected standalone output.
    mask = mask_value.strip("'\"") if mask_value is not None else None
    assert result.rows == [(mask, mask, None if empty else 30.0)]
    assert [meta.masked for meta in result.column_meta] == [True, True, False]


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
@pytest.mark.parametrize("mask_measure", [False, True])
@pytest.mark.parametrize("canonical_dimension", [False, True])
def test_measure_mask_identity_survives_dimension_synonyms_and_output_collisions(
    backend: _Backend,
    measure_mask_sources: tuple[dict[str, Cube], Adapter],
    mode: str,
    mask_value: str | None,
    mask_measure: bool,
    canonical_dimension: bool,
) -> None:
    from semql.federate import FederationMode

    original, lookup = measure_mask_sources
    catalog = dict(original)
    events = catalog["events"]
    catalog["events"] = events.model_copy(
        update={
            "measures": [
                measure.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"] if mask_measure else [],
                        "mask_value": mask_value,
                    }
                )
                if measure.name == "amount"
                else measure
                for measure in events.measures
            ]
        }
    )
    regions = catalog["regions"]
    catalog["regions"] = regions.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(
                    update={
                        "name": "amount" if canonical_dimension else "label",
                        "aliases": [] if canonical_dimension else ["amount"],
                        "required_roles": ["reader"],
                        "mask_roles": [] if mask_measure else ["reader"],
                        "mask_value": mask_value,
                    }
                )
                if dimension.name == "label"
                else dimension
                for dimension in regions.dimensions
            ]
        }
    )
    query = SemanticQuery(
        dimensions=["regions.amount"],
        measures=["events.amount"],
        order=[("events.amount", "desc")],
        having=(
            [Filter(dimension="events.amount", op="gte", values=[100])] if not mask_measure else []
        ),
    )
    plan = compile_federated_query(
        query,
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        mode=cast(FederationMode, mode),
    )
    engine = Engine(merge_engine=DuckDBMergeEngine())
    engine.register(backend.dialect, backend.adapter)
    engine.register(Dialect.DUCKDB, lookup)
    result = engine.run(plan)
    mask = mask_value.strip("'\"") if mask_value is not None else None
    expected = [("Shared", mask), ("Null", mask)] if mask_measure else [(mask, 150)]
    assert Counter(tuple(row) for row in result.rows) == Counter(expected)
    assert result.columns == (
        ["regions_amount", "events_amount"] if canonical_dimension else ["label", "amount"]
    )
    assert [meta.kind for meta in result.column_meta] == ["dimension", "measure"]
    assert [meta.masked for meta in result.column_meta] == [not mask_measure, mask_measure]
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize(
    ("collision", "custom_aliases", "selected", "order_ref", "ordered_measure"),
    [
        (False, False, "territory", "territory", False),
        (False, False, "label", "regions.territory", False),
        (False, False, "territory", "regions.label", False),
        (False, True, "territory", "territory", False),
        (False, True, "territory", "area", False),
        (False, True, "territory", "n", True),
        (False, True, "territory", "net", True),
        (True, False, "territory", "events.n", True),
        (True, False, "territory", "territory", False),
        (True, False, "territory", "regions_n", False),
        (True, True, "territory", "net", True),
    ],
)
def test_federated_having_and_order_keep_logical_identity_and_resolve_physical_aliases(
    backend: _Backend,
    measure_mask_sources: tuple[dict[str, Cube], Adapter],
    mode: str,
    collision: bool,
    custom_aliases: bool,
    selected: str,
    order_ref: str,
    ordered_measure: bool,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    original, lookup = measure_mask_sources
    catalog = dict(original)
    regions = catalog["regions"]
    if collision:
        catalog["regions"] = regions.model_copy(
            update={
                "dimensions": [
                    dimension.model_copy(update={"name": "n"})
                    if dimension.name == "label"
                    else dimension
                    for dimension in regions.dimensions
                ]
            }
        )
    selected_ref = f"regions.{selected}"
    query = SemanticQuery(
        dimensions=[selected_ref],
        measures=["events.amount", "events.n"],
        aliases={"area": selected_ref, "net": "events.n"} if custom_aliases else {},
        having=[Filter(dimension="events.n", op="gte", values=[1])],
        order=[(order_ref, "desc" if ordered_measure else "asc")],
    )
    plan = compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    engine = Engine(merge_engine=DuckDBMergeEngine())
    engine.register(backend.dialect, backend.adapter)
    engine.register(Dialect.DUCKDB, lookup)
    result = engine.run(restored)
    expected = [("Shared", 150, 4), ("Null", None, 1)]
    if not ordered_measure:
        expected.reverse()
    assert result.rows == expected
    dimension_output = "area" if custom_aliases else "regions_n" if collision else "label"
    measure_output = "net" if custom_aliases else "events_n" if collision else "n"
    assert result.columns == [dimension_output, "amount", measure_output]
    assert restored.merge_spec.having[0].dimension == measure_output
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns
    assert result.analysis.result is not None
    nodes = {node.node_id: node for node in result.analysis.nodes}
    (predicate_id,) = result.analysis.result.predicate_ids
    assert nodes[predicate_id].catalog_ref == "events.n"
    assert nodes[nodes[predicate_id].operand_ids[0]].catalog_ref == "events.n"
    ((ordered_id, direction),) = result.analysis.result.order
    assert nodes[ordered_id].catalog_ref == (
        "events.n" if ordered_measure else "regions.n" if collision else "regions.label"
    )
    assert direction == ("desc" if ordered_measure else "asc")


@pytest.mark.parametrize("agg", ["sum", "count"])
@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
@pytest.mark.parametrize("boundary", ["population", "required_filter", "scope"])
def test_masked_raw_measure_retains_owning_relation_and_security_on_intermediate_bridges(
    backend: _Backend, agg: str, mask_value: str | None, boundary: str
) -> None:
    from semql.model import AggLiteral

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("intermediate native joins use PostgreSQL/ClickHouse plus DuckDB lookup")
    events = Cube(
        name="events",
        table=f"{backend.prefix}events",
        alias="e",
        dialect=backend.dialect,
        base_predicate="{e}.amount < 80",
        required_filters=["region"] if boundary == "required_filter" else [],
        scope="allowed_events" if boundary == "scope" else None,
        measures=[
            Measure(
                name="protected",
                sql="{e}.amount" if agg == "sum" else "*",
                agg=cast(AggLiteral, agg),
                required_roles=["reader"],
                mask_roles=["reader"],
                mask_value=mask_value,
            )
        ],
        dimensions=[
            Dimension(name="region", sql="{e}.region", type="string", aliases=["__row_presence"])
        ],
        joins=[Join(to="regions", on="{e}.region = {r}.id", relationship="many_to_one")],
    )
    regions = Cube(
        name="regions",
        table=f"{backend.prefix}regions",
        alias="r",
        dialect=backend.dialect,
        dimensions=[Dimension(name="id", sql="{r}.id", type="string")],
        joins=[Join(to="companies", on="{r}.id = {b}.id", relationship="many_to_one")],
    )
    companies = Cube(
        name="companies",
        table="mask_companies",
        alias="b",
        dialect=Dialect.DUCKDB,
        dimensions=[
            Dimension(name="id", sql="{b}.id", type="string"),
            Dimension(name="label", sql="{b}.label", type="string"),
        ],
    )
    query = SemanticQuery(
        dimensions=["regions.id", "companies.label"],
        measures=["events.protected"],
        filters=(
            [Filter(dimension="events.__row_presence", op="eq", values=["A"])]
            if boundary == "population"
            else []
        ),
    )
    catalog = {cube.name: cube for cube in (events, regions, companies)}
    viewer = AuthContext(viewer_id="reader", roles=["reader"])
    if boundary != "population":
        with pytest.raises(CompileError):
            compile_federated_query(query, catalog, viewer=viewer, mode="raw_rows")
        return
    plan = compile_federated_query(query, catalog, viewer=viewer, mode="raw_rows")
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE mask_companies (id VARCHAR, label VARCHAR)")
        connection.execute(
            "INSERT INTO mask_companies VALUES "
            "('A','Group'),('B','Group'),('Z','Group'),('C','Group'),"
            "('Absent','Group'),('Hidden','Group')"
        )
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(connection))
        result = engine.run(plan)
    mask = mask_value.strip("'\"") if mask_value is not None else None
    assert result.rows == [("A", "Group", mask)]
    source = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    source_rows = backend.adapter.execute(source.sql, source.params).rows
    assert all(value not in (10, 20, 30, 90) for row in source_rows for value in row)


@pytest.mark.parametrize("dependency", ["measure", "time"])
def test_raw_internal_coordinates_do_not_shadow_dimension_input_synonyms(
    backend: _Backend,
    measure_mask_sources: tuple[dict[str, Cube], Adapter],
    dependency: str,
) -> None:
    original, lookup = measure_mask_sources
    catalog = dict(original)
    events = catalog["events"]
    synonym = "__rm_amount" if dependency == "measure" else "__rt_at"
    catalog["events"] = events.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(update={"aliases": [synonym]})
                for dimension in events.dimensions
            ],
            "time_dimensions": [TimeDimension(name="at", sql="{e}.occurred_at")],
        }
    )
    query = SemanticQuery(
        dimensions=["regions.label"],
        measures=["events.amount"],
        filters=[Filter(dimension=f"events.{synonym}", op="eq", values=["A"])],
        time_dimension=(
            TimeWindow(dimension="events.at", granularity="day", range=("2024-01-01", "2024-01-05"))
            if dependency == "time"
            else None
        ),
    )
    plan = compile_federated_query(query, catalog, mode="raw_rows")
    engine = Engine(merge_engine=DuckDBMergeEngine())
    engine.register(backend.dialect, backend.adapter)
    engine.register(Dialect.DUCKDB, lookup)
    result = engine.run(plan)
    if dependency == "measure":
        assert result.rows == [("Shared", 60)]
    else:
        assert Counter((row[0], str(row[1])[:10], row[2]) for row in result.rows) == Counter(
            [("Shared", "2024-01-01", 30), ("Shared", "2024-01-03", 30)]
        )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_real_source_federation_aliases_and_average(backend: _Backend, mode: str) -> None:
    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("cross-backend cells use PostgreSQL/ClickHouse sources with DuckDB merge")
    from typing import cast

    from semql.federate import FederationMode

    local = duckdb.connect(":memory:")
    try:
        local.execute("CREATE TABLE regions (id VARCHAR, label VARCHAR)")
        local.execute("INSERT INTO regions VALUES ('A','Shared'),('B','Shared'),('Z','Null')")
        events = Cube(
            name="events",
            table=f"{backend.prefix}events",
            alias="e",
            dialect=backend.dialect,
            measures=[
                Measure(name="amount", sql="{e}.amount", agg="sum"),
                Measure(name="mean", sql="{e}.amount", agg="avg"),
                Measure(name="views", sql="{e}.views", agg="sum"),
                Measure(name="share", sql="", agg="ratio", numerator="amount", denominator="views"),
            ],
            dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
            joins=[Join(to="regions", on="{e}.region = {r}.id", relationship="many_to_one")],
        )
        regions = Cube(
            name="regions",
            table="regions",
            alias="r",
            dialect=Dialect.DUCKDB,
            primary_key="id",
            dimensions=[
                Dimension(name="id", sql="{r}.id", type="string"),
                Dimension(name="label", sql="{r}.label", type="string"),
            ],
        )
        measures = ["events.mean", "events.amount"]
        if mode == "raw_rows":
            measures.insert(0, "events.share")
        query = SemanticQuery(
            dimensions=["regions.label"],
            measures=measures,
            aliases={
                "area": "regions.label",
                "net": "events.amount",
                **({"rate": "events.share"} if mode == "raw_rows" else {}),
            },
        )
        catalog_context = CatalogContext(namespace="conformance", semantic_revision="1")
        native_regions = regions.model_copy(
            update={"dialect": backend.dialect, "table": f"{backend.prefix}regions"}
        )
        native = compile_query(
            query,
            {"events": events, "regions": native_regions},
            catalog_context=catalog_context,
        )
        native_rows = {row["area"]: row for row in backend.rows(native)}
        plan = compile_federated_query(
            query,
            {"events": events, "regions": regions},
            mode=cast(FederationMode, mode),
            catalog_context=catalog_context,
        )
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(local))
        result = engine.run(plan)
        assert result.columns == (
            ["area", "rate", "mean", "net"] if mode == "raw_rows" else ["area", "mean", "net"]
        )
        rows = {row[0]: dict(zip(result.columns, row, strict=True)) for row in result.rows}
        assert set(rows) == {"Shared", "Null"}
        assert float(rows["Shared"]["mean"]) == 37.5
        assert float(rows["Shared"]["net"]) == 150
        if mode == "raw_rows":
            assert float(rows["Shared"]["rate"]) == pytest.approx(0.375)
        assert result.analysis == plan.analysis
        assert rows == native_rows
        # This complete fixture agrees numerically, but catalog uniqueness
        # alone does not make native INNER and federated lookup LEFT equal.
        assert (
            compare_analysis(
                native.analysis, result.analysis, scope="result", bound_context_equal=True
            ).outcome
            == "different"
        )
    finally:
        local.close()


@pytest.mark.parametrize(
    ("custom_aliases", "order_ref", "ordered_measure"),
    [
        (False, "territory", False),
        (False, "regions.territory", False),
        (False, "worklog.total", True),
        (False, "worklog_total", True),
        (True, "territory", False),
        (True, "area", False),
        (True, "effort", True),
        (True, "worklog.total", True),
    ],
)
def test_symmetric_having_and_order_resolve_collisions_without_rewriting_analysis(
    backend: _Backend, custom_aliases: bool, order_ref: str, ordered_measure: bool
) -> None:
    from semql.federate import FederatedPlan

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("symmetric alias cells need a native fact and a DuckDB fact/bridge")
    events = Cube(
        name="events",
        table=f"{backend.prefix}events",
        alias="e",
        dialect=backend.dialect,
        measures=[Measure(name="total", sql="{e}.amount", agg="sum")],
        dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
        joins=[Join(to="regions", on="{e}.region = {r}.id", relationship="many_to_one")],
    )
    worklog = Cube(
        name="worklog",
        table="alias_worklog",
        alias="w",
        dialect=Dialect.DUCKDB,
        measures=[Measure(name="total", sql="{w}.hours", agg="sum")],
        dimensions=[Dimension(name="region", sql="{w}.region", type="string")],
        joins=[Join(to="regions", on="{w}.region = {r}.id", relationship="many_to_one")],
    )
    regions = Cube(
        name="regions",
        table="alias_regions",
        alias="r",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        base_predicate="{r}.id <> 'Hidden'",
        dimensions=[Dimension(name="id", sql="{r}.id", type="string", aliases=["territory"])],
    )
    query = SemanticQuery(
        dimensions=["regions.id"],
        measures=["events.total", "worklog.total"],
        aliases=(
            {"area": "regions.id", "sales": "events.total", "effort": "worklog.total"}
            if custom_aliases
            else {}
        ),
        having=[Filter(dimension="worklog.total", op="gte", values=[5])],
        order=[(order_ref, "desc")],
    )
    plan = compile_federated_query(query, {cube.name: cube for cube in (events, worklog, regions)})
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    with duckdb.connect(":memory:") as local:
        local.execute("CREATE TABLE alias_regions (id VARCHAR)")
        local.execute(
            "INSERT INTO alias_regions VALUES ('A'),('B'),('C'),('Z'),('Absent'),('Hidden')"
        )
        local.execute("CREATE TABLE alias_worklog (region VARCHAR, hours DOUBLE)")
        local.execute("INSERT INTO alias_worklog VALUES ('A',8),('C',5),('Hidden',99)")
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(local))
        result = engine.run(restored)
    expected = [("A", 60, 8), ("C", None, 5)]
    if not ordered_measure:
        expected.reverse()
    assert result.rows == expected
    assert result.columns == (
        ["area", "sales", "effort"] if custom_aliases else ["id", "events_total", "worklog_total"]
    )
    assert restored.merge_spec.having[0].dimension == (
        "effort" if custom_aliases else "worklog_total"
    )
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns
    assert result.analysis.result is not None
    nodes = {node.node_id: node for node in result.analysis.nodes}
    (predicate_id,) = result.analysis.result.predicate_ids
    assert nodes[predicate_id].catalog_ref == "worklog.total"
    ((ordered_id, direction),) = result.analysis.result.order
    assert nodes[ordered_id].catalog_ref == ("worklog.total" if ordered_measure else "regions.id")
    assert direction == "desc"


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("selected_key", [False, True])
@pytest.mark.parametrize("alias_style", ["default", "plain", "qualified"])
@pytest.mark.parametrize("masked", [False, True])
def test_native_symmetric_bridge_synonyms_keep_coordinates_and_authorized_bags(
    backend: _Backend, mode: str, selected_key: bool, alias_style: str, masked: bool
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("native fact plus DuckDB bridge requires distinct backends")
    table = backend.prefix + "symmetric_coordinates_" + uuid.uuid4().hex
    backend.setup(
        f"CREATE TABLE {table} (region String, hours Nullable(Float64)) ENGINE=Memory"
        if backend.dialect == Dialect.CLICKHOUSE
        else f"CREATE TABLE {table} (region VARCHAR, hours DOUBLE PRECISION)"
    )
    try:
        backend.setup(f"INSERT INTO {table} VALUES ('A',2),('A',6),('C',NULL),('Hidden',99)")
        with duckdb.connect(":memory:") as local:
            local.execute("CREATE TABLE bridge_coordinates (id VARCHAR, label VARCHAR)")
            local.execute(
                "INSERT INTO bridge_coordinates VALUES "
                "('A','Shared'),('B','Shared'),('Z','Null'),"
                "('C','Other'),('Absent','Absent'),('Hidden','Hidden')"
            )
            local.execute("CREATE TABLE work_coordinates (region VARCHAR, hours DOUBLE)")
            local.execute(
                "INSERT INTO work_coordinates VALUES ('A',2),('A',6),('C',NULL),('Hidden',99)"
            )
            regions = Cube(
                name="regions",
                table="bridge_coordinates",
                alias="r",
                dialect=Dialect.DUCKDB,
                primary_key="id",
                security_sql="{r}.id <> {ctx.hidden_region}",
                security_ctx_keys=["hidden_region"],
                dimensions=[
                    Dimension(name="id", sql="{r}.id", type="string", aliases=["badge"]),
                    Dimension(
                        name="label",
                        sql="{r}.label",
                        type="string",
                        aliases=["territory"],
                        display_name="Territory",
                        required_roles=["reader"],
                        mask_roles=["reader"] if masked else [],
                        mask_value="'MASK'",
                    ),
                ],
            )
            events = Cube(
                name="events",
                table=f"{backend.prefix}events",
                alias="e",
                dialect=backend.dialect,
                scope="visible_events",
                dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
                measures=[
                    Measure(name="amount", sql="{e}.amount", agg="sum", unit="currency"),
                    Measure(name="n", sql="*", agg="count", unit="count"),
                ],
                joins=[Join(to="regions", on="{e}.region = {r}.id", relationship="many_to_one")],
            )
            worklog = Cube(
                name="worklog",
                table="work_coordinates",
                alias="w",
                dialect=Dialect.DUCKDB,
                security_sql="{w}.region <> {ctx.hidden_region}",
                security_ctx_keys=["hidden_region"],
                dimensions=[Dimension(name="region", sql="{w}.region", type="string")],
                measures=[
                    Measure(name="hours", sql="{w}.hours", agg="sum", unit="hours"),
                    Measure(name="n", sql="*", agg="count", unit="count"),
                ],
                joins=[Join(to="regions", on="{w}.region = {r}.id", relationship="many_to_one")],
            )
            dimensions = ["regions.territory"] + (["regions.badge"] if selected_key else [])
            canonical_dimensions = ["regions.label"] + (["regions.id"] if selected_key else [])
            dimension_names = (
                ["label", "id"]
                if alias_style == "default"
                else ["area", "employee"]
                if alias_style == "plain"
                else ["worklog.hours", "regions.label"]
            )[: len(dimensions)]
            aliases = (
                dict(zip(dimension_names, dimensions, strict=True))
                if alias_style != "default"
                else {}
            )
            query = SemanticQuery(
                dimensions=dimensions,
                measures=["events.amount", "worklog.n", "events.n", "worklog.hours"],
                aliases=aliases,
            )
            viewer = AuthContext(viewer_id="coordinate-reader", roles=["reader"])
            context = {"ctx.hidden_region": "Hidden"}

            def visible_events(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
                return ScopePredicate(sql="{e}.id <> 1")

            catalog = {cube.name: cube for cube in (regions, events, worklog)}
            plan = compile_federated_query(
                query,
                catalog,
                context=context,
                viewer=viewer,
                scope_fns={"visible_events": visible_events},
                mode=cast(FederationMode, mode),
            )
            restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
            engine = Engine(merge_engine=DuckDBMergeEngine())
            engine.register(backend.dialect, backend.adapter)
            engine.register(Dialect.DUCKDB, DuckDBAdapter(local))
            result = engine.run(restored)
            # Independent raw-population oracle: scope removes event id=1,
            # policy removes Hidden, and each fact bag groups independently.
            bridge_rows = [("A", "Shared"), ("B", "Shared"), ("Z", "Null"), ("C", "Other")]
            event_rows = [("A", 20), ("A", 30), ("B", 90), ("Z", None)]
            work_rows = [("A", 2), ("A", 6), ("C", None)]
            bags: dict[tuple[str, ...], list[list[int | None]]] = {}
            native_bags: dict[tuple[str, ...], list[list[int | None]]] = {}
            for key, label in bridge_rows:
                raw_coordinate = (label,) + ((key,) if selected_key else ())
                coordinate = (("MASK" if masked else label),) + ((key,) if selected_key else ())
                event_values = [value for owner, value in event_rows if owner == key]
                work_values = [value for owner, value in work_rows if owner == key]
                if not event_values and not work_values:
                    continue
                grouped = bags.setdefault(coordinate, [[], []])
                grouped[0].extend(event_values)
                grouped[1].extend(work_values)
                native_grouped = native_bags.setdefault(raw_coordinate, [[], []])
                native_grouped[0].extend(event_values)
                native_grouped[1].extend(work_values)
            expected: list[tuple[object, ...]] = []
            for coordinate, (event_values, work_values) in bags.items():
                event_nonnull = [value for value in event_values if value is not None]
                work_nonnull = [value for value in work_values if value is not None]
                expected.append(
                    (
                        *coordinate,
                        sum(event_nonnull) if event_nonnull else None,
                        len(work_values) if work_values else None,
                        len(event_values) if event_values else None,
                        sum(work_nonnull) if work_nonnull else None,
                    )
                )
            assert Counter(result.rows) == Counter(expected)
            # Native symmetric aggregation groups raw bridge coordinates and
            # masks completed groups. Federation groups the public bridge
            # projection instead; identical masked labels can therefore fold
            # there while remaining separate rows in the native result bag.
            native_expected: list[tuple[object, ...]] = []
            for coordinate, (event_values, work_values) in native_bags.items():
                public_coordinate = ("MASK", *coordinate[1:]) if masked else coordinate
                event_nonnull = [value for value in event_values if value is not None]
                work_nonnull = [value for value in work_values if value is not None]
                native_expected.append(
                    (
                        *public_coordinate,
                        sum(event_nonnull) if event_nonnull else None,
                        len(work_values) if work_values else None,
                        len(event_values) if event_values else None,
                        sum(work_nonnull) if work_nonnull else None,
                    )
                )
            canonical_query = query.model_copy(
                update={
                    "dimensions": canonical_dimensions,
                    "aliases": dict(zip(dimension_names, canonical_dimensions, strict=True))
                    if aliases
                    else {},
                }
            )
            control = compile_federated_query(
                canonical_query,
                catalog,
                context=context,
                viewer=viewer,
                scope_fns={"visible_events": visible_events},
                mode=cast(FederationMode, mode),
            )
            assert Counter(engine.run(control).rows) == Counter(expected)
            native_catalog = {
                "events": events,
                "regions": regions.model_copy(
                    update={
                        "table": f"{backend.prefix}regions",
                        "dialect": backend.dialect,
                    }
                ),
                "worklog": worklog.model_copy(
                    update={
                        "table": table,
                        "dialect": backend.dialect,
                    }
                ),
            }
            native = compile_query(
                canonical_query,
                native_catalog,
                context=context,
                viewer=viewer,
                scope_fns={"visible_events": visible_events},
            )
            assert Counter(tuple(row.values()) for row in backend.rows(native)) == Counter(
                native_expected
            )
            names = dimension_names + ["amount", "worklog_n", "events_n", "hours"]
            assert result.columns == native.columns == names
            assert [meta.name for meta in native.column_meta] == names
            assert [output.sql_alias for output in native.analysis.outputs] == names
            assert [meta.name for meta in result.column_meta] == names
            assert [meta.masked for meta in result.column_meta] == [masked] + [False] * (
                len(names) - 1
            )
            assert result.column_meta[0].display_name == "Territory"
            assert [meta.unit for meta in result.column_meta[len(dimensions) :]] == [
                "currency",
                "count",
                "count",
                "hours",
            ]
            assert restored.fragments[0].columns == ["label", "id"]
            assert [output.sql_alias for output in result.analysis.outputs] == names
            nodes = {node.node_id: node for node in result.analysis.nodes}
            assert [nodes[output.node_id].catalog_ref for output in result.analysis.outputs] == (
                ["regions.label"]
                + (["regions.id"] if selected_key else [])
                + ["events.amount", "worklog.n", "events.n", "worklog.hours"]
            )
            assert result.analysis.coverage.status == "complete"
            assert all(bridge.join_kind == "left" for bridge in restored.merge_spec.bridges)
            # Exercise clauses after proving the untruncated full bags. A
            # qualified-looking dimension alias must not address worklog.hours.
            order: list[tuple[str, Literal["asc", "desc"]]] = [
                (dimension_names[0] if aliases else "regions.territory", "desc")
            ]
            if selected_key:
                order.append((dimension_names[1] if aliases else "regions.badge", "asc"))
            ordered_query = query.model_copy(
                update={
                    "having": [Filter(dimension="events.n", op="gte", values=[1])],
                    "order": order,
                    "limit": 2,
                }
            )
            ordered = compile_federated_query(
                ordered_query,
                catalog,
                context=context,
                viewer=viewer,
                scope_fns={"visible_events": visible_events},
                mode=cast(FederationMode, mode),
            )
            ordered_result = engine.run(ordered)
            eligible = [row for row in expected if row[len(dimensions) + 2] is not None]
            # A selected key supplies a deterministic tie-break for repeated
            # labels, including a masked label shared by every entity.
            expected_order = (
                sorted(eligible, key=lambda row: str(row[1])) if selected_key else eligible
            )
            assert (
                ordered_result.rows
                == sorted(expected_order, key=lambda row: str(row[0]), reverse=True)[:2]
            )
            assert ordered.merge_spec.order_by == [(dimension_names[0], "desc")] + (
                [(dimension_names[1], "asc")] if selected_key else []
            )
            assert ordered.merge_spec.having[0].dimension == "events_n"
            assert ordered.analysis.result is not None
            order_nodes = {node.node_id: node for node in ordered.analysis.nodes}
            assert [
                (order_nodes[node_id].catalog_ref, direction)
                for node_id, direction in ordered.analysis.result.order
            ] == [("regions.label", "desc")] + ([("regions.id", "asc")] if selected_key else [])
            (predicate_id,) = ordered.analysis.result.predicate_ids
            assert order_nodes[predicate_id].catalog_ref == "events.n"
    finally:
        backend.setup(f"DROP TABLE {table}")


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("custom_aliases", [False, True])
@pytest.mark.parametrize("clause", ["having", "order", "both"])
def test_interleaved_symmetric_measures_preserve_identity_rows_metadata_and_clauses(
    backend: _Backend, mode: str, custom_aliases: bool, clause: str
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("interleaved facts use a native fact and a DuckDB fact/bridge")
    events = Cube(
        name="events",
        table=f"{backend.prefix}events",
        alias="e",
        dialect=backend.dialect,
        measures=[
            Measure(
                name="amount",
                sql="{e}.amount",
                agg="sum",
                display_name="Revenue",
                unit="currency",
            ),
            Measure(name="n", sql="*", agg="count", display_name="Orders", unit="count"),
        ],
        dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
        joins=[Join(to="regions", on="{e}.region = {r}.id", relationship="many_to_one")],
    )
    worklog = Cube(
        name="worklog",
        table="interleaved_worklog",
        alias="w",
        dialect=Dialect.DUCKDB,
        measures=[
            Measure(
                name="hours",
                sql="{w}.hours",
                agg="sum",
                display_name="Effort",
                unit="hours",
            )
        ],
        dimensions=[Dimension(name="region", sql="{w}.region", type="string")],
        joins=[Join(to="regions", on="{w}.region = {r}.id", relationship="many_to_one")],
    )
    regions = Cube(
        name="regions",
        table="interleaved_regions",
        alias="r",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        dimensions=[Dimension(name="id", sql="{r}.id", type="string", display_name="Region")],
    )
    query = SemanticQuery(
        dimensions=["regions.id"],
        measures=["events.amount", "worklog.hours", "events.n"],
        aliases=(
            {
                "area": "regions.id",
                "sales": "events.amount",
                "effort": "worklog.hours",
                "observations": "events.n",
            }
            if custom_aliases
            else {}
        ),
        filters=[Filter(dimension="regions.id", op="in", values=["A", "C"])],
        having=(
            [
                Filter(
                    dimension="worklog.hours",
                    op="gte",
                    values=[5 if clause == "having" else 2],
                )
            ]
            if clause != "order"
            else []
        ),
        order=[("worklog.hours", "desc")] if clause != "having" else [],
    )
    plan = compile_federated_query(
        query,
        {cube.name: cube for cube in (events, worklog, regions)},
        mode=cast(FederationMode, mode),
    )
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    with duckdb.connect(":memory:") as local:
        local.execute("CREATE TABLE interleaved_regions (id VARCHAR)")
        local.execute("INSERT INTO interleaved_regions VALUES ('A'),('B'),('C'),('Z'),('Absent')")
        local.execute("CREATE TABLE interleaved_worklog (region VARCHAR, hours DOUBLE)")
        # Hours rank in the opposite direction to the events count, and the
        # worklog-only entity must survive HAVING on its own measure.
        local.execute("INSERT INTO interleaved_worklog VALUES ('A',2),('C',9)")
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(local))
        result = engine.run(restored)
    expected: list[tuple[str, int | None, int, int | None]] = [("C", None, 9, None)]
    if clause != "having":
        expected.append(("A", 60, 2, 3))
    assert result.rows == expected
    names = (
        ["area", "sales", "effort", "observations"]
        if custom_aliases
        else ["id", "amount", "hours", "n"]
    )
    assert result.columns == names
    assert [
        (meta.name, meta.kind, meta.display_name, meta.unit, meta.storage_type, meta.masked)
        for meta in result.column_meta
    ] == [
        (names[0], "dimension", "Region", None, "string", False),
        (names[1], "measure", "Revenue", "currency", "number", False),
        (names[2], "measure", "Effort", "hours", "number", False),
        (names[3], "measure", "Orders", "count", "integer", False),
    ]
    assert [output.sql_alias for output in result.analysis.outputs] == names
    nodes = {node.node_id: node for node in result.analysis.nodes}
    assert [nodes[output.node_id].catalog_ref for output in result.analysis.outputs] == [
        "regions.id",
        "events.amount",
        "worklog.hours",
        "events.n",
    ]
    assert result.analysis.result is not None
    if clause != "order":
        (predicate_id,) = result.analysis.result.predicate_ids
        assert nodes[predicate_id].catalog_ref == "worklog.hours"
        assert nodes[nodes[predicate_id].operand_ids[0]].catalog_ref == "worklog.hours"
        assert restored.merge_spec.having[0].dimension == ("effort" if custom_aliases else "hours")
    else:
        assert result.analysis.result.predicate_ids == ()
    if clause != "having":
        ((ordered_id, direction),) = result.analysis.result.order
        assert nodes[ordered_id].catalog_ref == "worklog.hours"
        assert direction == "desc"
        assert restored.merge_spec.order_by == [("effort" if custom_aliases else "hours", "desc")]
    else:
        assert result.analysis.result.order == ()


def _native_symmetric_grain_catalog(backend: _Backend) -> dict[str, Cube]:
    regions = Cube(
        name="regions",
        table=f"{backend.prefix}regions",
        alias="r",
        dialect=backend.dialect,
        primary_key="id",
        security_sql="{r}.id <> {ctx.hidden_region}",
        security_ctx_keys=["hidden_region"],
        dimensions=[
            Dimension(
                name="label",
                sql="{r}.label",
                type="string",
                aliases=["territory"],
                display_name="Region",
            )
        ],
    )
    events = Cube(
        name="events",
        table=f"{backend.prefix}events",
        alias="e",
        dialect=backend.dialect,
        security_sql="{e}.region <> {ctx.excluded_event_region}",
        security_ctx_keys=["excluded_event_region"],
        dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
        measures=[
            Measure(name="amount", sql="{e}.amount", agg="sum", display_name="Revenue"),
            Measure(name="n", sql="*", agg="count", display_name="Orders", unit="count"),
        ],
        joins=[Join(to="regions", on="{e}.region = {r}.id", relationship="many_to_one")],
    )
    worklog = Cube(
        name="worklog",
        table=f"{backend.prefix}worklog",
        alias="w",
        dialect=backend.dialect,
        security_sql="{w}.region <> {ctx.excluded_work_region}",
        security_ctx_keys=["excluded_work_region"],
        dimensions=[
            Dimension(name="region", sql="{w}.region", type="string"),
            Dimension(name="hours_input", sql="{w}.hours", type="number"),
        ],
        measures=[
            Measure(name="hours", sql="{w}.hours", agg="sum", display_name="Effort", unit="hours"),
            Measure(name="n", sql="*", agg="count", display_name="Entries", unit="count"),
        ],
        joins=[Join(to="regions", on="{w}.region = {r}.id", relationship="many_to_one")],
    )
    return {cube.name: cube for cube in (regions, events, worklog)}


@pytest.fixture(scope="module")
def coordinate_catalog(backend: _Backend) -> dict[str, Cube]:
    table = backend.prefix + "coordinate_closure"
    backend.setup(
        f"CREATE TABLE {table} "
        "(id Int32, name String, amount Float64, occurred_at DateTime('UTC')) ENGINE=Memory"
        if backend.dialect == Dialect.CLICKHOUSE
        else f"CREATE TABLE {table} "
        "(id INTEGER, name VARCHAR, amount DOUBLE PRECISION, occurred_at TIMESTAMP)"
    )
    backend.setup(
        f"INSERT INTO {table} VALUES "
        "(1,'Z',10,'2024-02-01'),(2,'A',20,'2024-02-01'),"
        "(3,'Z',1,'2024-01-01'),(4,'A',2,'2024-01-01')"
    )
    return {
        "orders": Cube(
            name="orders",
            table=table,
            alias="o",
            dialect=backend.dialect,
            timezone="UTC",
            dimensions=[
                Dimension(name="id", sql="{o}.id", type="number"),
                Dimension(
                    name="name",
                    sql="{o}.name",
                    type="string",
                    required_roles=["reader"],
                    mask_roles=["reader"],
                ),
            ],
            measures=[
                Measure(name="amount", sql="{o}.amount", agg="sum"),
                Measure(name="n", sql="*", agg="count"),
            ],
            time_dimensions=[
                TimeDimension(
                    name="at",
                    sql="{o}.occurred_at"
                    if backend.dialect == Dialect.CLICKHOUSE
                    else "({o}.occurred_at AT TIME ZONE 'UTC')",
                )
            ],
        )
    }


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("spelling", ["canonical", "view", "alias"])
@pytest.mark.parametrize("population", ["both", "current-only", "prior-only", "empty"])
@pytest.mark.parametrize("mask", [None, "'REDACTED'"])
def test_native_masked_comparison_joins_private_groups_before_public_masks(
    backend: _Backend,
    coordinate_catalog: dict[str, Cube],
    entrypoint: str,
    spelling: str,
    population: str,
    mask: str | None,
) -> None:
    orders = coordinate_catalog["orders"]
    catalog = {
        "orders": orders.model_copy(
            update={
                "dimensions": [
                    orders.dimensions[0],
                    orders.dimensions[1].model_copy(update={"mask_value": mask}),
                ]
            }
        )
    }
    views = {"public": View(name="public", fields={"safe_name": "orders.name"})}
    dimension = "orders.name" if spelling == "canonical" else "public.safe_name"
    current_range = (
        ("2024-02-01", "2024-03-01")
        if population in ("both", "current-only")
        else ("2024-03-01", "2024-04-01")
    )
    prior_range = (
        ("2024-01-01", "2024-02-01")
        if population in ("both", "prior-only")
        else ("2023-12-01", "2024-01-01")
    )
    query = SemanticQuery(
        dimensions=[dimension],
        measures=["orders.amount"],
        aliases={"area": dimension} if spelling == "alias" else {},
        time_dimension=TimeWindow(dimension="orders.at", range=current_range),
        compare=CompareWindow(mode="explicit", range=prior_range),
    )
    viewer = AuthContext(viewer_id="comparison-reader", roles=["reader"])
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog, views=views),
            catalog,
            views=views,
            viewer=viewer,
        )
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, viewer=viewer)
    )
    # Independent complete-bag oracle, keyed by underlying entity values and
    # masked only after matching the two period populations.
    source = [
        ("Z", 10, "2024-02-01"),
        ("A", 20, "2024-02-01"),
        ("Z", 1, "2024-01-01"),
        ("A", 2, "2024-01-01"),
    ]
    current: dict[str, int] = {}
    prior: dict[str, int] = {}
    for name, amount, day in source:
        if current_range[0] <= day < current_range[1]:
            current[name] = current.get(name, 0) + amount
        if prior_range[0] <= day < prior_range[1]:
            prior[name] = prior.get(name, 0) + amount
    public_value = None if mask is None else "REDACTED"
    expected = Counter(
        (
            public_value,
            current.get(name),
            prior.get(name),
            current.get(name, 0) - prior.get(name, 0),
            (current.get(name, 0) - prior[name]) * 100.0 / prior[name]
            if name in current and prior.get(name, 0) > 0
            else None,
        )
        for name in current.keys() | prior.keys()
    )
    actual = backend.adapter.execute(compiled.sql, compiled.params)
    assert Counter(actual.rows) == expected
    dimension_column = (
        "area" if spelling == "alias" else "name" if spelling == "canonical" else "safe_name"
    )
    assert (
        actual.columns
        == compiled.columns
        == [
            dimension_column,
            "amount_current",
            "amount_prior",
            "amount_delta",
            "amount_pct_change",
        ]
    )
    assert [(meta.name, meta.masked) for meta in compiled.column_meta] == [
        (name, index == 0) for index, name in enumerate(compiled.columns)
    ]
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert nodes[compiled.analysis.outputs[0].node_id].catalog_ref == "orders.name"


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
def test_native_symmetric_expression_grouping_keeps_fact_source_coordinates(
    backend: _Backend, entrypoint: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    query = SemanticQuery(
        dimensions=["regions.label"],
        measures=["events.amount", "events.n", "worklog.hours", "worklog.n"],
        filters=[Filter(dimension="regions.label", op="eq", values=["Shared"])],
    )
    context = {
        "ctx.hidden_region": "Hidden",
        "ctx.excluded_event_region": "Unused",
        "ctx.excluded_work_region": "Unused",
    }
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog), catalog, group_by_alias=False, context=context
        )
        if entrypoint == "plan"
        else compile_query(query, catalog, group_by_alias=False, context=context)
    )
    assert backend.adapter.execute(compiled.sql, compiled.params).rows == [("Shared", 150, 4, 8, 1)]


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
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
def test_native_structural_dialect_wrapper_preserves_literal_group_populations(
    backend: _Backend,
    coordinate_catalog: dict[str, Cube],
    entrypoint: str,
    empty: bool,
    sql: str,
    dim_type: DimTypeLiteral,
    value: object,
) -> None:
    catalog = {
        "orders": coordinate_catalog["orders"].model_copy(
            update={
                "dimensions": [Dimension(name="bucket", sql=sql, type=dim_type)],
                "base_predicate": "1 = 0" if empty else None,
            }
        )
    }
    views = {"public": View(name="public", fields={"bucket": "orders.bucket"})}
    query = SemanticQuery(dimensions=["public.bucket"], measures=["orders.n"])
    inner = backend_dialect_for(backend.dialect)
    # The existing structural contract, deliberately without the optional
    # group_by_position flag, as in RecordingDialect(PostgresDialect()).
    wrapper = cast(
        DialectStrategy,
        SimpleNamespace(
            dialect=inner.dialect,
            placeholder=inner.placeholder,
            trunc=inner.trunc,
            emit_null_safe_eq=inner.emit_null_safe_eq,
            emit_contains=inner.emit_contains,
            emit_source=inner.emit_source,
        ),
    )
    overrides = {backend.dialect: wrapper}
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog, views=views),
            catalog,
            views=views,
            dialects=overrides,
        )
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, dialects=overrides)
    )
    assert backend.adapter.execute(compiled.sql, compiled.params).rows == (
        [] if empty else [(value, 4)]
    )


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize(
    "reference",
    [
        "orders.amount",
        "public.turnover",
        "turnover",
        "sales",
        "chain-sum",
        "chain-count",
        "compare.turnover.delta",
        "compare.sales.delta",
        "sales_delta",
    ],
)
def test_native_having_analysis_uses_the_emitted_output_binding(
    backend: _Backend,
    coordinate_catalog: dict[str, Cube],
    entrypoint: str,
    reference: str,
) -> None:
    views = {"public": View(name="public", fields={"turnover": "orders.amount"})}
    chained = reference.startswith("chain-")
    comparison = reference.startswith("compare.") or reference == "sales_delta"
    target = "orders.amount" if reference == "chain-count" else "sales" if chained else reference
    query = SemanticQuery(
        measures=["public.turnover", "orders.n"],
        aliases=(
            {"orders.amount": "orders.n", "sales": "public.turnover"}
            if chained
            else {"sales": "public.turnover"}
        ),
        having=[
            Filter(dimension=target, op="gt", values=[2 if reference == "chain-count" else 10])
        ],
        time_dimension=(
            TimeWindow(dimension="orders.at", range=("2024-02-01", "2024-03-01"))
            if comparison
            else None
        ),
        compare=(
            CompareWindow(mode="explicit", range=("2024-01-01", "2024-02-01"))
            if comparison
            else None
        ),
    )
    compiled = (
        compile_plan(
            to_logical_plan(query, coordinate_catalog, views=views),
            coordinate_catalog,
            views=views,
        )
        if entrypoint == "plan"
        else compile_query(query, coordinate_catalog, views=views)
    )
    rows = backend.adapter.execute(compiled.sql, compiled.params).rows
    assert rows == ([(30, 3, 27, 900, 2, 2, 0, 0)] if comparison else [(33, 4)])
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns
    assert compiled.analysis.result is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    (predicate_id,) = compiled.analysis.result.predicate_ids
    target_node = nodes[nodes[predicate_id].operand_ids[0]]
    if comparison:
        assert target_node.kind == "comparison" and target_node.period_role == "delta"
        current = nodes[target_node.operand_ids[0]]
        assert nodes[current.operand_ids[0]].catalog_ref == "orders.amount"
    else:
        assert target_node.catalog_ref == (
            "orders.n" if reference == "chain-count" else "orders.amount"
        )


def test_native_stored_view_coordinate_change_refuses_before_raw_ordering(
    backend: _Backend, coordinate_catalog: dict[str, Cube]
) -> None:
    views = {
        "public": View(name="public", fields={"safe_name": "orders.name", "name": "orders.name"})
    }
    query = SemanticQuery(
        dimensions=["orders.id", "public.safe_name"],
        ungrouped=True,
        order=[("orders.name", "asc"), ("orders.id", "asc")],
        limit=1,
    )
    viewer = AuthContext(viewer_id="coordinate-reader", roles=["reader"])
    plan = to_logical_plan(query, coordinate_catalog, views=views)
    control = compile_plan(plan, coordinate_catalog, views=views, viewer=viewer)
    assert backend.adapter.execute(control.sql, control.params).rows == [(1, None)]
    assert control.columns == ["id", "safe_name"]
    assert [(meta.name, meta.masked) for meta in control.column_meta] == [
        ("id", False),
        ("safe_name", True),
    ]
    assert [output.sql_alias for output in control.analysis.outputs] == control.columns
    altered = dataclasses.replace(
        plan,
        project=dataclasses.replace(
            plan.project,
            columns=[
                dataclasses.replace(col, input_ref="public.name") if col.input_ref else col
                for col in plan.project.columns
            ],
        ),
    )
    with pytest.raises(CompileError, match="output coordinate.*Recompile"):
        compile_plan(altered, coordinate_catalog, views=views, viewer=viewer)


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize(
    "coordinate_case", ["metric-name", "private-label", "private-output-alias", "prefixed-label"]
)
@pytest.mark.parametrize("mask", [None, "'REDACTED'"])
def test_native_comparison_private_keys_cannot_become_public_metrics(
    backend: _Backend,
    coordinate_catalog: dict[str, Cube],
    entrypoint: str,
    coordinate_case: str,
    mask: str | None,
) -> None:
    orders = coordinate_catalog["orders"]
    catalog = {
        "orders": orders.model_copy(
            update={
                "dimensions": [
                    orders.dimensions[0].model_copy(
                        update={
                            "required_roles": ["reader"],
                            "mask_roles": ["reader"],
                            "mask_value": mask,
                        }
                    ),
                    orders.dimensions[1],
                ]
            }
        )
    }
    label = (
        "_semql_compare_column_0"
        if coordinate_case == "private-label"
        else "orders_amount"
        if coordinate_case == "prefixed-label"
        else "amount"
    )
    views = {"public": View(name="public", fields={label: "orders.id"})}
    query = SemanticQuery(
        dimensions=[f"public.{label}"],
        measures=["orders.amount"],
        aliases=(
            {"_semql_compare_column_0": "orders.amount"}
            if coordinate_case == "private-output-alias"
            else {}
        ),
        time_dimension=TimeWindow(dimension="orders.at", range=("2024-02-01", "2024-03-01")),
        compare=CompareWindow(mode="explicit", range=("2024-01-01", "2024-02-01")),
    )
    viewer = AuthContext(viewer_id="private-coordinate-reader", roles=["reader"])
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog, views=views),
            catalog,
            views=views,
            viewer=viewer,
        )
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, viewer=viewer)
    )
    source = [
        (1, 10, "2024-02-01"),
        (2, 20, "2024-02-01"),
        (3, 1, "2024-01-01"),
        (4, 2, "2024-01-01"),
    ]
    current: dict[int, int] = {}
    prior: dict[int, int] = {}
    for identity, amount, day in source:
        if "2024-02-01" <= day < "2024-03-01":
            current[identity] = current.get(identity, 0) + amount
        if "2024-01-01" <= day < "2024-02-01":
            prior[identity] = prior.get(identity, 0) + amount
    public_mask = None if mask is None else "REDACTED"
    expected = Counter(
        (
            public_mask,
            current.get(identity),
            prior.get(identity),
            current.get(identity, 0) - prior.get(identity, 0),
            (current[identity] - prior[identity]) * 100.0 / prior[identity]
            if identity in current and prior.get(identity, 0) > 0
            else None,
        )
        for identity in current.keys() | prior.keys()
    )
    actual = backend.adapter.execute(compiled.sql, compiled.params)
    assert Counter(actual.rows) == expected
    dimension_name = "orders_amount" if label == "amount" else label
    measure_name = "orders_amount" if label == "amount" else "amount"
    if coordinate_case == "private-output-alias":
        measure_name = "_semql_compare_column_0"
    expected_columns = [dimension_name] + [
        f"{measure_name}_{facet}" for facet in ("current", "prior", "delta", "pct_change")
    ]
    assert actual.columns == compiled.columns == expected_columns
    assert [(meta.name, meta.kind, meta.masked) for meta in compiled.column_meta] == [
        (name, "dimension" if index == 0 else "computed", index == 0)
        for index, name in enumerate(expected_columns)
    ]
    assert compiled.column_meta[0].storage_type == "number"
    assert [output.sql_alias for output in compiled.analysis.outputs] == expected_columns
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert nodes[compiled.analysis.outputs[0].node_id].catalog_ref == "orders.id"
    for output in compiled.analysis.outputs[1:3]:
        period = nodes[output.node_id]
        assert nodes[period.operand_ids[0]].catalog_ref == "orders.amount"


def test_native_comparison_rejects_grouping_retarget_before_private_projection(
    backend: _Backend, coordinate_catalog: dict[str, Cube]
) -> None:
    views = {"public": View(name="public", fields={"name": "orders.id"})}
    query = SemanticQuery(
        dimensions=["orders.name"],
        measures=["orders.amount"],
        time_dimension=TimeWindow(dimension="orders.at", range=("2024-02-01", "2024-03-01")),
        compare=CompareWindow(mode="explicit", range=("2024-01-01", "2024-02-01")),
    )
    viewer = AuthContext(viewer_id="retarget-reader", roles=["reader"])
    plan = to_logical_plan(query, coordinate_catalog, views=views)
    plan = dataclasses.replace(
        plan,
        project=dataclasses.replace(
            plan.project,
            columns=[
                dataclasses.replace(
                    col, field=col.field.model_copy(update={"sql": "LOWER({o}.name)"})
                )
                if col.kind == "dimension" and col.field is not None
                else col
                for col in plan.project.columns
            ],
        ),
    )
    control = compile_plan(plan, coordinate_catalog, views=views, viewer=viewer)
    assert Counter(backend.adapter.execute(control.sql, control.params).rows) == Counter(
        [(None, 10, 1, 9, 900), (None, 20, 2, 18, 900)]
    )
    assert control.column_meta[0].masked
    assert control.analysis.result is not None
    nodes = {node.node_id: node for node in control.analysis.nodes}
    assert [nodes[node_id].catalog_ref for node_id in control.analysis.result.grain_node_ids] == [
        "orders.name"
    ]
    assert plan.aggregate is not None
    altered = dataclasses.replace(
        plan, aggregate=dataclasses.replace(plan.aggregate, group_by=["public.name"])
    )
    with pytest.raises(CompileError, match="Aggregate grouping declarations.*Project"):
        compile_plan(altered, coordinate_catalog, views=views, viewer=viewer)


def test_native_view_projection_and_qualified_clause_alias_have_distinct_bindings(
    backend: _Backend, coordinate_catalog: dict[str, Cube]
) -> None:
    views = {"public": View(name="public", fields={"safe_name": "orders.name"})}
    query = SemanticQuery(
        dimensions=["public.safe_name"],
        measures=["orders.amount"],
        aliases={"public.safe_name": "orders.amount"},
        order=[("public.safe_name", "desc")],
    )
    viewer = AuthContext(viewer_id="shadow-reader", roles=["reader"])
    direct = compile_query(query, coordinate_catalog, views=views, viewer=viewer)
    restored = compile_plan(
        to_logical_plan(query, coordinate_catalog, views=views),
        coordinate_catalog,
        views=views,
        viewer=viewer,
    )
    for compiled in (direct, restored):
        assert backend.adapter.execute(compiled.sql, compiled.params).rows == [
            (None, 22),
            (None, 11),
        ]
    assert restored.columns == direct.columns == ["safe_name", "public.safe_name"]
    assert restored.column_meta == direct.column_meta
    assert restored.analysis == direct.analysis
    assert direct.column_meta[0].masked and not direct.column_meta[1].masked
    assert [output.sql_alias for output in direct.analysis.outputs] == direct.columns
    assert direct.analysis.result is not None
    nodes = {node.node_id: node for node in direct.analysis.nodes}
    ((ordered_id, direction),) = direct.analysis.result.order
    assert nodes[ordered_id].catalog_ref == "orders.amount" and direction == "desc"


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize(
    "alias_case", ["separate", "measure-only", "dimension-only", "last-wins", "qualified"]
)
def test_native_comparison_role_bound_aliases_keep_masks_metrics_and_clauses_coherent(
    backend: _Backend,
    coordinate_catalog: dict[str, Cube],
    entrypoint: str,
    alias_case: str,
) -> None:
    orders = coordinate_catalog["orders"]
    catalog = {
        "orders": orders.model_copy(
            update={
                "dimensions": [
                    orders.dimensions[0].model_copy(
                        update={"required_roles": ["reader"], "mask_roles": ["reader"]}
                    ),
                    orders.dimensions[1],
                ]
            }
        )
    }
    views = {"public": View(name="public", fields={"amount": "orders.id"})}
    if alias_case == "measure-only":
        aliases = {"sales": "orders.amount"}
        dimension_name, measure_name = "orders_amount", "sales"
        dimension_ref, metric_ref = "public.amount", "compare.amount.current"
    elif alias_case == "dimension-only":
        aliases = {"area": "public.amount"}
        dimension_name, measure_name = "area", "orders_amount"
        dimension_ref, metric_ref = "area", "compare.orders_amount.current"
    elif alias_case == "last-wins":
        aliases = {
            "early_area": "public.amount",
            "area": "orders.id",
            "early_sales": "orders.amount",
            "sales": "orders.amount",
        }
        dimension_name, measure_name = "area", "sales"
        dimension_ref, metric_ref = "early_area", "compare.early_sales.current"
    elif alias_case == "qualified":
        aliases = {"orders.amount": "public.amount", "public.amount": "orders.amount"}
        dimension_name, measure_name = "orders.amount", "public.amount"
        dimension_ref, metric_ref = "orders.amount", "public.amount_current"
    else:
        aliases = {"area": "public.amount", "sales": "orders.amount"}
        dimension_name, measure_name = "area", "sales"
        dimension_ref, metric_ref = "area", "compare.sales.current"
    query = SemanticQuery(
        dimensions=["public.amount"],
        measures=["orders.amount"],
        aliases=aliases,
        time_dimension=TimeWindow(dimension="orders.at", range=("2024-02-01", "2024-03-01")),
        compare=CompareWindow(mode="explicit", range=("2024-01-01", "2024-02-01")),
        having=[Filter(dimension=metric_ref, op="gt", values=[5])],
        order=[(dimension_ref, "asc"), (metric_ref, "asc")],
    )
    viewer = AuthContext(viewer_id="role-coordinate-reader", roles=["reader"])
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog, views=views),
            catalog,
            views=views,
            viewer=viewer,
        )
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, viewer=viewer)
    )
    # The two selected IDs have SUM inputs 10 and 20, not protected ID values
    # 1 and 2. HAVING removes prior-only IDs; the mask is applied after matching.
    assert backend.adapter.execute(compiled.sql, compiled.params).rows == [
        (None, 10, None, 10, None),
        (None, 20, None, 20, None),
    ]
    expected_columns = [dimension_name] + [
        f"{measure_name}_{facet}" for facet in ("current", "prior", "delta", "pct_change")
    ]
    assert compiled.columns == expected_columns
    assert [(meta.name, meta.kind, meta.masked) for meta in compiled.column_meta] == [
        (name, "dimension" if index == 0 else "computed", index == 0)
        for index, name in enumerate(expected_columns)
    ]
    assert [output.sql_alias for output in compiled.analysis.outputs] == expected_columns
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert compiled.analysis.result is not None
    ((dimension_id, _direction), (metric_id, _metric_direction)) = compiled.analysis.result.order
    assert nodes[dimension_id].catalog_ref == "orders.id"
    assert nodes[nodes[metric_id].operand_ids[0]].catalog_ref == "orders.amount"
    (predicate_id,) = compiled.analysis.result.predicate_ids
    current = nodes[nodes[predicate_id].operand_ids[0]]
    assert current.period_role == "current"
    assert nodes[current.operand_ids[0]].catalog_ref == "orders.amount"


@pytest.mark.parametrize("through_view", [False, True])
@pytest.mark.parametrize("custom_aliases", [False, True])
@pytest.mark.parametrize("physical_rewrite", [False, True])
def test_native_comparison_reordered_aggregate_measures_retain_project_bindings(
    backend: _Backend,
    coordinate_catalog: dict[str, Cube],
    through_view: bool,
    custom_aliases: bool,
    physical_rewrite: bool,
) -> None:
    views = {"public": View(name="public", fields={"turnover": "orders.amount"})}
    amount_ref = "public.turnover" if through_view else "orders.amount"
    amount_name = "sales" if custom_aliases else "turnover" if through_view else "amount"
    count_name = "observations" if custom_aliases else "n"
    query = SemanticQuery(
        measures=[amount_ref, "orders.n"],
        aliases={"sales": "orders.amount", "observations": "orders.n"} if custom_aliases else {},
        time_dimension=TimeWindow(dimension="orders.at", range=("2024-02-01", "2024-03-01")),
        compare=CompareWindow(mode="explicit", range=("2024-01-01", "2024-02-01")),
        having=[Filter(dimension="compare.n.current", op="eq", values=[2])],
        order=[(f"compare.{amount_name}.current", "asc")],
    )
    plan = to_logical_plan(query, coordinate_catalog, views=views)
    assert plan.aggregate is not None
    if physical_rewrite:
        plan = dataclasses.replace(
            plan,
            project=dataclasses.replace(
                plan.project,
                columns=[
                    dataclasses.replace(
                        projection,
                        field=projection.field.model_copy(update={"sql": "2 * {o}.amount"}),
                    )
                    if projection.field_name == "amount" and projection.field is not None
                    else projection
                    for projection in plan.project.columns
                ],
            ),
        )
    assert plan.aggregate is not None
    plan = dataclasses.replace(
        plan,
        aggregate=dataclasses.replace(
            plan.aggregate, measures=list(reversed(plan.aggregate.measures))
        ),
    )
    compiled = compile_plan(plan, coordinate_catalog, views=views)
    factor = 2 if physical_rewrite else 1
    assert backend.adapter.execute(compiled.sql, compiled.params).rows == [
        (30 * factor, 3 * factor, 27 * factor, 900, 2, 2, 0, 0)
    ]
    expected_columns = [
        f"{measure}_{facet}"
        for measure in (amount_name, count_name)
        for facet in ("current", "prior", "delta", "pct_change")
    ]
    assert compiled.columns == expected_columns
    assert [meta.name for meta in compiled.column_meta] == expected_columns
    assert [meta.storage_type for meta in compiled.column_meta] == [
        "number",
        "number",
        "number",
        "float",
        "integer",
        "integer",
        "integer",
        "float",
    ]
    assert [output.sql_alias for output in compiled.analysis.outputs] == expected_columns
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    for index, reference in ((0, "orders.amount"), (4, "orders.n")):
        period = nodes[compiled.analysis.outputs[index].node_id]
        assert nodes[period.operand_ids[0]].catalog_ref == reference
    assert compiled.analysis.result is not None
    ((ordered_id, _direction),) = compiled.analysis.result.order
    assert nodes[nodes[ordered_id].operand_ids[0]].catalog_ref == "orders.amount"
    (predicate_id,) = compiled.analysis.result.predicate_ids
    current = nodes[nodes[predicate_id].operand_ids[0]]
    assert nodes[current.operand_ids[0]].catalog_ref == "orders.n"


def test_native_comparison_measure_retarget_is_a_typed_plan_refusal(
    backend: _Backend, coordinate_catalog: dict[str, Cube]
) -> None:
    orders = coordinate_catalog["orders"]
    catalog = {
        "orders": orders.model_copy(
            update={
                "measures": [
                    *orders.measures,
                    Measure(name="other", sql="{o}.amount", agg="sum"),
                ]
            }
        )
    }
    query = SemanticQuery(
        measures=["orders.amount", "orders.n"],
        time_dimension=TimeWindow(dimension="orders.at", range=("2024-02-01", "2024-03-01")),
        compare=CompareWindow(mode="explicit", range=("2024-01-01", "2024-02-01")),
    )
    plan = to_logical_plan(query, catalog)
    assert plan.aggregate is not None
    altered = dataclasses.replace(
        plan,
        aggregate=dataclasses.replace(plan.aggregate, measures=["orders.amount", "orders.other"]),
    )
    with pytest.raises(CompileError, match="Aggregate measure declarations.*Project"):
        compile_plan(altered, catalog)


@pytest.mark.parametrize("entrypoint", ["query", "plan", "catalog-computed-plan"])
def test_native_catalog_ratio_comparison_retains_measure_declaration_coordinates(
    backend: _Backend, coordinate_catalog: dict[str, Cube], entrypoint: str
) -> None:
    orders = coordinate_catalog["orders"]
    catalog = {
        "orders": orders.model_copy(
            update={
                "measures": [
                    *orders.measures,
                    Measure(name="share", sql="", agg="ratio", numerator="amount", denominator="n"),
                ]
            }
        )
    }
    views = {"public": View(name="public", fields={"rate": "orders.share"})}
    query = SemanticQuery(
        measures=["public.rate"],
        aliases={"result_rate": "public.rate"},
        time_dimension=TimeWindow(dimension="orders.at", range=("2024-02-01", "2024-03-01")),
        compare=CompareWindow(mode="explicit", range=("2024-01-01", "2024-02-01")),
        having=[Filter(dimension="compare.result_rate.current", op="gt", values=[10])],
    )
    if entrypoint == "query":
        compiled = compile_query(query, catalog, views=views)
    else:
        plan = to_logical_plan(query, catalog, views=views)
        if entrypoint == "catalog-computed-plan":
            plan = dataclasses.replace(
                plan,
                project=dataclasses.replace(
                    plan.project,
                    columns=[
                        dataclasses.replace(projection, kind="computed")
                        if isinstance(projection.field, Measure)
                        else projection
                        for projection in plan.project.columns
                    ],
                ),
            )
        compiled = compile_plan(plan, catalog, views=views)
    assert backend.adapter.execute(compiled.sql, compiled.params).rows == [(15, 1.5, 13.5, 900)]
    assert compiled.columns == [
        f"result_rate_{facet}" for facet in ("current", "prior", "delta", "pct_change")
    ]
    assert [meta.name for meta in compiled.column_meta] == compiled.columns
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    current = nodes[compiled.analysis.outputs[0].node_id]
    assert nodes[current.operand_ids[0]].catalog_ref == "orders.share"
    assert nodes[current.operand_ids[0]].aggregate == "ratio"


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("population", ["observed", "filtered-scoped", "one-sided", "empty"])
def test_native_symmetric_requested_grain_and_independent_populations(
    backend: _Backend, grouped: bool, population: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    filters: list[Filter] = []
    context = {
        "ctx.hidden_region": "Hidden",
        "ctx.excluded_event_region": "Unused",
        "ctx.excluded_work_region": "Unused",
    }
    if population == "filtered-scoped":
        context["ctx.excluded_event_region"] = "B"
        context["ctx.excluded_work_region"] = "C"
        filters = [
            Filter(dimension="events.region", op="neq", values=["Z"]),
            Filter(dimension="worklog.hours_input", op="gte", values=[6]),
            Filter(dimension="regions.label", op="eq", values=["Shared"]),
        ]
        # The base predicate removes id=1; fact authorization excludes region B.
        catalog["events"] = catalog["events"].model_copy(update={"base_predicate": "{e}.id <> 1"})
    elif population == "one-sided":
        filters = [Filter(dimension="events.region", op="eq", values=["Absent"])]
    elif population == "empty":
        filters = [Filter(dimension="regions.label", op="eq", values=["Absent"])]
    query = SemanticQuery(
        dimensions=["regions.label"] if grouped else [],
        measures=["events.amount", "worklog.n", "events.n", "worklog.hours"],
        filters=filters,
    )
    compiled = compile_query(
        query,
        catalog,
        context=context,
        viewer=AuthContext(viewer_id="grain-viewer"),
    )
    actual = Counter(tuple(row.values()) for row in backend.rows(compiled))
    expected: list[tuple[object, ...]]
    if population == "empty":
        expected = [] if grouped else [(None, None, None, None)]
    elif population == "filtered-scoped":
        expected = [("Shared", 50, 1, 2, 8)] if grouped else [(50, 1, 2, 8)]
    elif population == "one-sided":
        expected = (
            [("Shared", None, 1, None, 8), ("Other", None, 1, None, 5)]
            if grouped
            else [(None, 2, None, 13)]
        )
    else:
        expected = (
            [
                ("Shared", 150, 1, 4, 8),
                ("Null", None, None, 1, None),
                ("Other", None, 1, None, 5),
            ]
            if grouped
            else [(150, 2, 5, 13)]
        )
    assert actual == Counter(expected)
    names = (["label"] if grouped else []) + ["amount", "worklog_n", "events_n", "hours"]
    assert compiled.columns == names
    assert [
        (meta.name, meta.kind, meta.display_name, meta.unit, meta.storage_type, meta.masked)
        for meta in compiled.column_meta
    ] == (
        ([("label", "dimension", "Region", None, "string", False)] if grouped else [])
        + [
            ("amount", "measure", "Revenue", None, "number", False),
            ("worklog_n", "measure", "Entries", "count", "integer", False),
            ("events_n", "measure", "Orders", "count", "integer", False),
            ("hours", "measure", "Effort", "hours", "number", False),
        ]
    )
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert [nodes[output.node_id].catalog_ref for output in compiled.analysis.outputs] == (
        (["regions.label"] if grouped else [])
        + ["events.amount", "worklog.n", "events.n", "worklog.hours"]
    )


@pytest.mark.parametrize("ranked", [False, True])
@pytest.mark.parametrize("alias_case", ["canonical", "synonym", "duplicate", "collision"])
def test_native_symmetric_final_alias_coordinates_order_limit_and_rank(
    backend: _Backend, ranked: bool, alias_case: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    aliases = {
        "area": "regions.label",
        "sales": "events.amount",
        "samples": "worklog.n",
        "observations": "events.n",
        "effort": "worklog.hours",
    }
    dimension = "regions.label"
    order_ref = "sales"
    if alias_case == "synonym":
        aliases["area"] = "regions.territory"
        dimension = "regions.territory"
    elif alias_case == "duplicate":
        aliases["area"] = "regions.territory"
        aliases = {"early_area": "regions.label", "early_sales": "events.amount", **aliases}
        order_ref = "early_sales"
    elif alias_case == "collision":
        del aliases["effort"]
        aliases["events.amount"] = "worklog.hours"
        order_ref = "events.amount"
        worklog = catalog["worklog"]
        catalog["worklog"] = worklog.model_copy(
            update={
                "measures": [
                    worklog.measures[0].model_copy(update={"sql": "-{w}.hours"}),
                    worklog.measures[1],
                ]
            }
        )
    query = SemanticQuery(
        dimensions=[dimension],
        measures=["events.amount", "worklog.n", "events.n", "worklog.hours"],
        aliases=aliases,
        rank=(
            PartitionRank(order_by=[RankOrder(field=order_ref, direction="desc")], count=1)
            if ranked
            else None
        ),
        order=[(order_ref, "desc")],
        limit=1,
    )
    compiled = compile_query(
        query,
        catalog,
        context={
            "ctx.hidden_region": "Hidden",
            "ctx.excluded_event_region": "Unused",
            "ctx.excluded_work_region": "Unused",
        },
        viewer=AuthContext(viewer_id="grain-viewer"),
    )
    effort_name = "events.amount" if alias_case == "collision" else "effort"
    assert backend.rows(compiled) == [
        dict(
            zip(
                ["area", "sales", "samples", "observations", effort_name],
                (
                    ("Other", None, 1, None, -5)
                    if alias_case == "collision"
                    else ("Shared", 150, 1, 4, 8)
                ),
                strict=True,
            )
        )
    ]
    assert [
        (meta.name, meta.kind, meta.display_name, meta.unit, meta.masked)
        for meta in compiled.column_meta
    ] == [
        ("area", "dimension", "Region", None, False),
        ("sales", "measure", "Revenue", None, False),
        ("samples", "measure", "Entries", "count", False),
        ("observations", "measure", "Orders", "count", False),
        (effort_name, "measure", "Effort", "hours", False),
    ]
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert compiled.analysis.result is not None
    ((ordered_id, direction),) = compiled.analysis.result.order
    expected_score = "worklog.hours" if alias_case == "collision" else "events.amount"
    assert nodes[ordered_id].catalog_ref == expected_score
    assert direction == "desc"
    if ranked:
        ranking = compiled.analysis.result.ranking
        assert ranking is not None
        ((ranked_id, rank_direction, _nulls),) = ranking.order
        assert nodes[ranked_id].catalog_ref == expected_score
        assert rank_direction == "desc"
        assert [nodes[node_id].catalog_ref for node_id in ranking.tie_breaker_node_ids] == [
            "regions.label"
        ]


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("mask_case", ["null", "constant", "all"])
def test_native_symmetric_final_masks_and_empty_global_aggregation(
    backend: _Backend, grouped: bool, empty: bool, mask_case: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    masked_refs = {"events.amount"}
    if mask_case == "all":
        masked_refs.update(("events.n", "worklog.hours", "worklog.n"))
    for name in ("events", "worklog"):
        cube = catalog[name]
        catalog[name] = cube.model_copy(
            update={
                "measures": [
                    measure.model_copy(
                        update={
                            "sql": f"{{{cube.alias}}}.protected_missing_column",
                            "required_roles": ["reader"],
                            "mask_roles": ["reader"],
                            "mask_value": "'REDACTED'" if mask_case != "null" else None,
                        }
                    )
                    if f"{name}.{measure.name}" in masked_refs
                    else measure
                    for measure in cube.measures
                ]
            }
        )
    query = SemanticQuery(
        dimensions=["regions.label"] if grouped else [],
        measures=["events.amount", "worklog.n", "events.n", "worklog.hours"],
        aliases={"redacted": "events.amount"},
        filters=[Filter(dimension="regions.label", op="eq", values=["Absent"])] if empty else [],
    )
    compiled = compile_query(
        query,
        catalog,
        context={
            "ctx.hidden_region": "Hidden",
            "ctx.excluded_event_region": "Unused",
            "ctx.excluded_work_region": "Unused",
        },
        viewer=AuthContext(viewer_id="grain-reader", roles=["reader"]),
    )
    value = None if mask_case == "null" else "REDACTED"
    expected: list[tuple[object, ...]]
    if grouped:
        expected = (
            []
            if empty
            else [
                ("Shared", value, 1, 4, 8),
                ("Null", value, None, 1, None),
                ("Other", value, 1, None, 5),
            ]
        )
    else:
        expected = [(value, None, None, None)] if empty else [(value, 2, 5, 13)]
    if mask_case == "all":
        expected = [
            (*row[:1], value, value, value, value) if grouped else (value, value, value, value)
            for row in expected
        ]
    assert Counter(tuple(row.values()) for row in backend.rows(compiled)) == Counter(expected)
    names = (["label"] if grouped else []) + ["redacted", "worklog_n", "events_n", "hours"]
    assert compiled.columns == names
    assert [meta.name for meta in compiled.column_meta] == names
    assert [meta.masked for meta in compiled.column_meta] == (
        ([False] if grouped else [])
        + [True, mask_case == "all", mask_case == "all", mask_case == "all"]
    )


@pytest.mark.parametrize("ranked", [False, True])
def test_native_symmetric_canonical_dimension_precedence(backend: _Backend, ranked: bool) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    bridge = catalog["regions"]
    catalog["regions"] = bridge.model_copy(
        update={
            "dimensions": [
                Dimension(name="id", sql="{r}.id", type="string"),
                bridge.dimensions[0].model_copy(update={"aliases": ["id"]}),
            ]
        }
    )
    query = SemanticQuery(
        dimensions=["regions.id", "regions.label"],
        measures=["events.amount", "worklog.hours"],
        aliases={"identity": "regions.id", "area": "regions.label"},
        rank=(
            PartitionRank(order_by=[RankOrder(field="regions.id", direction="desc")], count=1)
            if ranked
            else None
        ),
        order=[("regions.id", "desc")],
        limit=1,
    )
    compiled = compile_query(
        query,
        catalog,
        context={
            "ctx.hidden_region": "Hidden",
            "ctx.excluded_event_region": "Unused",
            "ctx.excluded_work_region": "Unused",
        },
        viewer=AuthContext(viewer_id="canonical-reader"),
    )
    assert backend.rows(compiled) == [
        {"identity": "Z", "area": "Null", "amount": None, "hours": None}
    ]
    assert [meta.name for meta in compiled.column_meta] == compiled.columns
    assert compiled.analysis.result is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    ((ordered_id, _direction),) = compiled.analysis.result.order
    assert nodes[ordered_id].catalog_ref == "regions.id"
    if ranked:
        ranking = compiled.analysis.result.ranking
        assert ranking is not None
        ((ranked_id, _direction, _nulls),) = ranking.order
        assert nodes[ranked_id].catalog_ref == "regions.id"


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("rank_clause", ["order", "partition"])
def test_native_ranking_synonyms_bind_the_same_output_in_sql_and_analysis(
    backend: _Backend, symmetric: bool, rank_clause: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    query = SemanticQuery(
        dimensions=["regions.label"],
        measures=["events.amount", "worklog.hours"] if symmetric else ["events.amount"],
        rank=PartitionRank(
            partition_by=["regions.territory"] if rank_clause == "partition" else [],
            order_by=[
                RankOrder(
                    field="events.amount" if rank_clause == "partition" else "regions.territory",
                    direction="desc",
                )
            ],
            count=1,
        ),
    )
    compiled = compile_query(
        query,
        catalog,
        context={
            "ctx.hidden_region": "Hidden",
            "ctx.excluded_event_region": "Unused",
            "ctx.excluded_work_region": "Unused",
        },
        viewer=AuthContext(viewer_id="synonym-reader"),
    )
    expected: list[tuple[object, ...]] = [("Shared", 150, 8) if symmetric else ("Shared", 150)]
    if rank_clause == "partition":
        expected.append(("Null", None, None) if symmetric else ("Null", None))
        if symmetric:
            expected.append(("Other", None, 5))
    assert Counter(tuple(row.values()) for row in backend.rows(compiled)) == Counter(expected)
    assert [meta.name for meta in compiled.column_meta] == compiled.columns
    assert compiled.analysis.result is not None
    ranking = compiled.analysis.result.ranking
    assert ranking is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    if rank_clause == "partition":
        assert [nodes[node_id].catalog_ref for node_id in ranking.partition_node_ids] == [
            "regions.label"
        ]
    else:
        ((ranked_id, _direction, _nulls),) = ranking.order
        assert nodes[ranked_id].catalog_ref == "regions.label"


@pytest.mark.parametrize("symmetric", [False, True])
def test_native_alias_target_must_be_selected_by_canonical_identity(
    backend: _Backend, symmetric: bool
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    target = "worklog" if symmetric else "regions"
    cube = catalog[target]
    catalog[target] = cube.model_copy(
        update={
            "measures": [
                *cube.measures,
                Measure(name="amount", sql="0", agg="sum"),
            ]
        }
    )
    query = SemanticQuery(
        dimensions=["regions.label"],
        measures=["events.amount", "worklog.n"] if symmetric else ["events.amount"],
        aliases={"sales": f"{target}.amount"},
        order=[("sales", "desc")],
    )
    with pytest.raises(CompileError, match="not selected"):
        compile_query(
            query,
            catalog,
            context={
                "ctx.hidden_region": "Hidden",
                "ctx.excluded_event_region": "Unused",
                "ctx.excluded_work_region": "Unused",
            },
            viewer=AuthContext(viewer_id="alias-reader"),
        )


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_native_symmetric_literal_grouping_preserves_empty_group_population(
    backend: _Backend, empty: bool, masked: bool
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    bridge = catalog["regions"]
    catalog["regions"] = bridge.model_copy(
        update={
            "dimensions": [
                *bridge.dimensions,
                Dimension(name="zero", sql="0", type="number"),
            ]
        }
    )
    if masked:
        for name in ("events", "worklog"):
            cube = catalog[name]
            catalog[name] = cube.model_copy(
                update={
                    "measures": [
                        measure.model_copy(
                            update={
                                "sql": f"{{{cube.alias}}}.protected_missing_column",
                                "required_roles": ["reader"],
                                "mask_roles": ["reader"],
                                "mask_value": "'MASK'",
                            }
                        )
                        for measure in cube.measures
                    ]
                }
            )
    query = SemanticQuery(
        dimensions=["regions.zero"],
        measures=["events.amount", "events.n", "worklog.hours", "worklog.n"],
        aliases={"bucket": "regions.zero"},
        filters=[Filter(dimension="regions.label", op="eq", values=["Absent"])] if empty else [],
    )
    compiled = compile_query(
        query,
        catalog,
        context={
            "ctx.hidden_region": "Hidden",
            "ctx.excluded_event_region": "Unused",
            "ctx.excluded_work_region": "Unused",
        },
        viewer=AuthContext(viewer_id="literal-reader", roles=["reader"]),
    )
    expected: list[tuple[object, ...]] = []
    if not empty:
        expected = [(0, "MASK", "MASK", "MASK", "MASK")] if masked else [(0, 150, 5, 13, 2)]
    assert Counter(tuple(row.values()) for row in backend.rows(compiled)) == Counter(expected)
    assert compiled.columns == ["bucket", "amount", "events_n", "hours", "worklog_n"]
    assert [meta.name for meta in compiled.column_meta] == compiled.columns
    assert [meta.masked for meta in compiled.column_meta] == [False, masked, masked, masked, masked]


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("mode", ["rows", "ordinary", "symmetric"])
def test_native_masked_view_synonym_order_never_reads_protected_ordering(
    backend: _Backend, entrypoint: str, mode: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    bridge = catalog["regions"]
    catalog["regions"] = bridge.model_copy(
        update={
            "dimensions": [
                Dimension(name="id", sql="{r}.id", type="string"),
                bridge.dimensions[0].model_copy(
                    update={"required_roles": ["reader"], "mask_roles": ["reader"]}
                ),
            ]
        }
    )
    views = {"public": View(name="public", fields={"safe_label": "regions.label"})}
    query = SemanticQuery(
        dimensions=["regions.id", "public.safe_label"],
        measures=(
            []
            if mode == "rows"
            else ["events.n", "worklog.n"]
            if mode == "symmetric"
            else ["events.n"]
        ),
        ungrouped=mode == "rows",
        aliases={"presentation": "public.safe_label"},
        order=[("regions.territory", "asc"), ("regions.id", "asc")],
        limit=1,
    )
    viewer = AuthContext(viewer_id="native-view-reader", roles=["reader"])
    context = {
        "ctx.hidden_region": "Hidden",
        "ctx.excluded_event_region": "Unused",
        "ctx.excluded_work_region": "Unused",
    }
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog, views=views),
            catalog,
            views=views,
            viewer=viewer,
            context=context,
            group_by_alias=False,
        )
        if entrypoint == "plan"
        else compile_query(
            query,
            catalog,
            views=views,
            viewer=viewer,
            context=context,
            group_by_alias=False,
        )
    )
    expected: dict[str, object] = {"id": "A", "presentation": None}
    if mode == "ordinary":
        expected["n"] = 3
    elif mode == "symmetric":
        expected.update(events_n=3, worklog_n=1)
    assert backend.rows(compiled) == [expected]
    assert [(meta.name, meta.masked) for meta in compiled.column_meta[:2]] == [
        ("id", False),
        ("presentation", True),
    ]
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert [nodes[output.node_id].catalog_ref for output in compiled.analysis.outputs[:2]] == [
        "regions.id",
        "regions.label",
    ]


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("score", ["regions.territory", "public.safe_label"])
def test_native_view_rank_preserves_the_owning_declaration_and_mask(
    backend: _Backend, entrypoint: str, masked: bool, score: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    bridge = catalog["regions"]
    catalog["regions"] = bridge.model_copy(
        update={
            "dimensions": [
                bridge.dimensions[0].model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"] if masked else [],
                    }
                )
            ]
        }
    )
    views = {"public": View(name="public", fields={"safe_label": "regions.label"})}
    query = SemanticQuery(
        dimensions=["public.safe_label"],
        measures=["events.amount", "worklog.hours"],
        rank=PartitionRank(order_by=[RankOrder(field=score, direction="desc")], count=1),
    )
    context = {
        "ctx.hidden_region": "Hidden",
        "ctx.excluded_event_region": "Unused",
        "ctx.excluded_work_region": "Unused",
    }
    viewer = AuthContext(viewer_id="native-rank-reader", roles=["reader"])
    plan = to_logical_plan(query, catalog, views=views)
    if masked:
        with pytest.raises(CompileError, match="masked"):
            if entrypoint == "plan":
                compile_plan(plan, catalog, views=views, viewer=viewer, context=context)
            else:
                compile_query(query, catalog, views=views, viewer=viewer, context=context)
        return
    compiled = (
        compile_plan(plan, catalog, views=views, viewer=viewer, context=context)
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, viewer=viewer, context=context)
    )
    assert backend.rows(compiled) == [{"safe_label": "Shared", "amount": 150, "hours": 8}]
    assert compiled.analysis.result is not None
    ranking = compiled.analysis.result.ranking
    assert ranking is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    ((ranked_id, _direction, _nulls),) = ranking.order
    assert nodes[ranked_id].catalog_ref == "regions.label"


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("target", ["regions.label", "regions.id", "public.label"])
def test_native_view_alias_validation_separates_source_identity_from_output_label(
    backend: _Backend, entrypoint: str, target: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    bridge = catalog["regions"]
    catalog["regions"] = bridge.model_copy(
        update={
            "dimensions": [Dimension(name="id", sql="{r}.id", type="string"), *bridge.dimensions]
        }
    )
    views = {"public": View(name="public", fields={"label": "regions.id"})}
    query = SemanticQuery(
        dimensions=["public.label"],
        measures=["events.n", "worklog.n"],
        aliases={"early_sort": target, "sort_key": target},
        order=[("early_sort", "asc")],
    )
    context = {
        "ctx.hidden_region": "Hidden",
        "ctx.excluded_event_region": "Unused",
        "ctx.excluded_work_region": "Unused",
    }
    viewer = AuthContext(viewer_id="native-alias-reader")
    plan = to_logical_plan(query, catalog, views=views)
    if target == "regions.label":
        with pytest.raises(CompileError, match="not selected"):
            if entrypoint == "plan":
                compile_plan(plan, catalog, views=views, viewer=viewer, context=context)
            else:
                compile_query(query, catalog, views=views, viewer=viewer, context=context)
        return
    compiled = (
        compile_plan(plan, catalog, views=views, viewer=viewer, context=context)
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, viewer=viewer, context=context)
    )
    assert backend.rows(compiled) == [
        {"sort_key": "A", "events_n": 3, "worklog_n": 1},
        {"sort_key": "B", "events_n": 1, "worklog_n": None},
        {"sort_key": "C", "events_n": None, "worklog_n": 1},
        {"sort_key": "Z", "events_n": 1, "worklog_n": None},
    ]
    assert [meta.name for meta in compiled.column_meta] == compiled.columns
    assert compiled.analysis.result is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert nodes[compiled.analysis.outputs[0].node_id].catalog_ref == "regions.id"
    ((ordered_id, _direction),) = compiled.analysis.result.order
    assert nodes[ordered_id].catalog_ref == "regions.id"


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
def test_native_having_view_alias_uses_selected_sum_instead_of_target_spelling(
    backend: _Backend, entrypoint: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    views = {"public": View(name="public", fields={"n": "events.amount"})}
    query = SemanticQuery(
        dimensions=["regions.label"],
        measures=["events.amount", "events.n"],
        aliases={"early_sales": "events.amount", "sales": "public.n"},
        having=[Filter(dimension="sales", op="gt", values=[10])],
    )
    context = {
        "ctx.hidden_region": "Hidden",
        "ctx.excluded_event_region": "Unused",
        "ctx.excluded_work_region": "Unused",
    }
    viewer = AuthContext(viewer_id="having-reader")
    # PostgreSQL does not support HAVING SELECT aliases. Exercise the alias
    # emission branch on ClickHouse and aggregate-expression mode elsewhere.
    having_alias = backend.dialect == Dialect.CLICKHOUSE
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog, views=views),
            catalog,
            views=views,
            context=context,
            viewer=viewer,
            having_alias=having_alias,
        )
        if entrypoint == "plan"
        else compile_query(
            query,
            catalog,
            views=views,
            context=context,
            viewer=viewer,
            having_alias=having_alias,
        )
    )
    assert backend.rows(compiled) == [{"label": "Shared", "sales": 150, "n": 4}]
    assert compiled.analysis.result is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    (predicate_id,) = compiled.analysis.result.predicate_ids
    assert nodes[predicate_id].catalog_ref == "events.amount"


def test_native_stored_view_reference_cannot_retarget_a_masked_projection(
    backend: _Backend,
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    bridge = catalog["regions"]
    catalog["regions"] = bridge.model_copy(
        update={
            "dimensions": [
                Dimension(name="id", sql="{r}.id", type="string"),
                bridge.dimensions[0].model_copy(
                    update={"required_roles": ["reader"], "mask_roles": ["reader"]}
                ),
            ]
        }
    )
    original_views = {"public": View(name="public", fields={"safe_name": "regions.label"})}
    changed_views = {"public": View(name="public", fields={"safe_name": "regions.id"})}
    query = SemanticQuery(
        dimensions=["regions.id", "public.safe_name"],
        ungrouped=True,
        order=[("regions.label", "asc"), ("regions.id", "asc")],
        limit=1,
    )
    plan = to_logical_plan(query, catalog, views=original_views)
    with pytest.raises(CompileError, match="Recompile"):
        compile_plan(
            plan,
            catalog,
            views=changed_views,
            viewer=AuthContext(viewer_id="stale-reader", roles=["reader"]),
            context={
                "ctx.hidden_region": "Hidden",
                "ctx.excluded_event_region": "Unused",
                "ctx.excluded_work_region": "Unused",
            },
        )


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("score", ["amount", "events.amount", "sales"])
def test_native_symmetric_bare_rank_uses_the_emitted_alias_in_analysis(
    backend: _Backend, entrypoint: str, score: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    query = SemanticQuery(
        dimensions=["regions.label"],
        measures=["events.amount", "worklog.hours"],
        aliases={"area": "regions.label", "sales": "events.amount"},
        rank=PartitionRank(order_by=[RankOrder(field=score, direction="desc")], count=1),
    )
    context = {
        "ctx.hidden_region": "Hidden",
        "ctx.excluded_event_region": "Unused",
        "ctx.excluded_work_region": "Unused",
    }
    viewer = AuthContext(viewer_id="rank-reader")
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog),
            catalog,
            context=context,
            viewer=viewer,
        )
        if entrypoint == "plan"
        else compile_query(query, catalog, context=context, viewer=viewer)
    )
    assert backend.rows(compiled) == [{"area": "Shared", "sales": 150, "hours": 8}]
    assert compiled.analysis.result is not None and compiled.analysis.result.ranking is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    ((ranked_id, _direction, _nulls),) = compiled.analysis.result.ranking.order
    assert nodes[ranked_id].catalog_ref == "events.amount"


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("mode", ["rows", "ordinary", "symmetric"])
def test_native_alias_only_view_targets_preserve_actual_last_alias_coordinates(
    backend: _Backend, entrypoint: str, mode: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    bridge = catalog["regions"]
    catalog["regions"] = bridge.model_copy(
        update={
            "dimensions": [Dimension(name="id", sql="{r}.id", type="string"), *bridge.dimensions]
        }
    )
    views = {"public": View(name="public", fields={"name": "regions.id"})}
    query = SemanticQuery(
        dimensions=["regions.id"],
        measures=(
            []
            if mode == "rows"
            else ["events.n", "worklog.n"]
            if mode == "symmetric"
            else ["events.n"]
        ),
        ungrouped=mode == "rows",
        aliases={"early": "regions.id", "final": "public.name"},
        order=[("final", "asc")],
        limit=10,
    )
    context = {
        "ctx.hidden_region": "Hidden",
        "ctx.excluded_event_region": "Unused",
        "ctx.excluded_work_region": "Unused",
    }
    viewer = AuthContext(viewer_id="alias-reader")
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog, views=views),
            catalog,
            views=views,
            viewer=viewer,
            context=context,
        )
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, viewer=viewer, context=context)
    )
    expected: list[dict[str, Any]]
    if mode == "rows":
        expected = [{"final": key} for key in ["A", "Absent", "B", "C", "Z"]]
    elif mode == "ordinary":
        expected = [{"final": "A", "n": 3}, {"final": "B", "n": 1}, {"final": "Z", "n": 1}]
    else:
        expected = [
            {"final": "A", "events_n": 3, "worklog_n": 1},
            {"final": "B", "events_n": 1, "worklog_n": None},
            {"final": "C", "events_n": None, "worklog_n": 1},
            {"final": "Z", "events_n": 1, "worklog_n": None},
        ]
    assert backend.rows(compiled) == expected
    assert [meta.name for meta in compiled.column_meta] == compiled.columns
    assert compiled.analysis.result is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    ((ordered_id, _direction),) = compiled.analysis.result.order
    assert nodes[ordered_id].catalog_ref == "regions.id"


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize(
    ("sql", "dim_type", "value"),
    [
        ("0", "number", 0),
        ("-7", "number", -7),
        ("(3)", "number", 3),
        ("'bucket'", "string", "bucket"),
        ("TRUE", "bool", True),
        ("NULL", "number", None),
        ("0 + 1", "number", 1),
    ],
)
def test_native_ordinary_view_constants_group_by_a_real_output_coordinate(
    backend: _Backend,
    entrypoint: str,
    masked: bool,
    empty: bool,
    sql: str,
    dim_type: DimTypeLiteral,
    value: object,
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    bridge = catalog["regions"]
    catalog["regions"] = bridge.model_copy(
        update={
            "dimensions": [
                *bridge.dimensions,
                Dimension(
                    name="bucket",
                    sql=sql,
                    type=dim_type,
                    required_roles=["reader"],
                    mask_roles=["reader"] if masked else [],
                ),
            ]
        }
    )
    views = {"public": View(name="public", fields={"bucket": "regions.bucket"})}
    query = SemanticQuery(
        dimensions=["public.bucket"],
        measures=["events.amount", "events.n"],
        filters=[Filter(dimension="regions.label", op="eq", values=["Absent"])] if empty else [],
    )
    context = {
        "ctx.hidden_region": "Hidden",
        "ctx.excluded_event_region": "Unused",
        "ctx.excluded_work_region": "Unused",
    }
    viewer = AuthContext(viewer_id="constant-reader", roles=["reader"])
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog, views=views),
            catalog,
            views=views,
            context=context,
            viewer=viewer,
        )
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, context=context, viewer=viewer)
    )
    assert backend.rows(compiled) == (
        [] if empty else [{"bucket": None if masked else value, "amount": 150, "n": 5}]
    )
    assert compiled.column_meta[0].masked is masked


def test_native_masked_view_nonliteral_keeps_its_distinct_logical_groups(
    backend: _Backend,
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    bridge = catalog["regions"]
    catalog["regions"] = bridge.model_copy(
        update={
            "dimensions": [
                *bridge.dimensions,
                Dimension(
                    name="safe",
                    sql="UPPER({r}.label)",
                    type="string",
                    required_roles=["reader"],
                    mask_roles=["reader"],
                ),
            ]
        }
    )
    views = {"public": View(name="public", fields={"safe": "regions.safe"})}
    query = SemanticQuery(dimensions=["public.safe"], measures=["events.amount", "events.n"])
    compiled = compile_query(
        query,
        catalog,
        views=views,
        viewer=AuthContext(viewer_id="group-reader", roles=["reader"]),
        context={
            "ctx.hidden_region": "Hidden",
            "ctx.excluded_event_region": "Unused",
            "ctx.excluded_work_region": "Unused",
        },
    )
    assert Counter(tuple(row.values()) for row in backend.rows(compiled)) == Counter(
        [(None, 150, 4), (None, None, 1)]
    )


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
def test_native_malformed_alias_target_raises_typed_compile_error(
    backend: _Backend, entrypoint: str
) -> None:
    catalog = _native_symmetric_grain_catalog(backend)
    query = SemanticQuery(measures=["events.amount"], aliases={"sales": "amount"})
    with pytest.raises(CompileError, match="aliases.*sales"):
        if entrypoint == "plan":
            compile_plan(to_logical_plan(query, catalog), catalog)
        else:
            compile_query(query, catalog)


@pytest.mark.parametrize("exclude_b", [False, True])
def test_real_symmetric_observed_population(backend: _Backend, exclude_b: bool) -> None:
    local = duckdb.connect(":memory:")
    try:
        local.execute("CREATE TABLE regions (id VARCHAR)")
        local.execute("INSERT INTO regions VALUES ('A'),('B'),('C'),('Z'),('Absent'),('Hidden')")
        local.execute("CREATE TABLE worklog (region VARCHAR, hours DOUBLE)")
        local.execute("INSERT INTO worklog VALUES ('A',8),('C',5),('Hidden',99)")
        regions = Cube(
            name="regions",
            table="regions",
            alias="r",
            dialect=Dialect.DUCKDB,
            primary_key="id",
            security_sql="{r}.id <> {ctx.excluded_region}",
            security_ctx_keys=["excluded_region"],
            dimensions=[Dimension(name="id", sql="{r}.id", type="string")],
        )
        events = Cube(
            name="events",
            table=f"{backend.prefix}events",
            alias="e",
            dialect=backend.dialect,
            measures=[Measure(name="amount", sql="{e}.amount", agg="sum")],
            dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
            joins=[Join(to="regions", on="{e}.region = {r}.id", relationship="many_to_one")],
        )
        worklog = Cube(
            name="worklog",
            table="worklog",
            alias="w",
            dialect=Dialect.DUCKDB,
            measures=[Measure(name="hours", sql="{w}.hours", agg="sum")],
            dimensions=[Dimension(name="region", sql="{w}.region", type="string")],
            joins=[Join(to="regions", on="{w}.region = {r}.id", relationship="many_to_one")],
        )
        query = SemanticQuery(
            dimensions=["regions.id"],
            measures=["events.amount", "worklog.hours"],
            filters=[Filter(dimension="events.region", op="neq", values=["B"])]
            if exclude_b
            else [],
        )
        catalog_context = CatalogContext(namespace="conformance", semantic_revision="1")
        context = {"ctx.excluded_region": "Hidden"}
        viewer = AuthContext(viewer_id="fixture-viewer")
        native_catalog = {
            cube.name: cube.model_copy(
                update={"dialect": backend.dialect, "table": f"{backend.prefix}{cube.name}"}
            )
            for cube in (events, regions, worklog)
        }
        native = compile_query(
            query, native_catalog, context=context, viewer=viewer, catalog_context=catalog_context
        )
        expected: dict[str, tuple[float | None, float | None]] = {
            "A": (60, 8),
            "C": (None, 5),
            "Z": (None, None),
        }
        if not exclude_b:
            expected["B"] = (90, None)
        assert {
            row["id"]: (row["amount"], row["hours"]) for row in backend.rows(native)
        } == expected
        ranked = compile_query(
            query.model_copy(
                update={
                    "rank": PartitionRank(
                        order_by=[RankOrder(field="amount", direction="desc")], count=1
                    )
                }
            ),
            native_catalog,
            context=context,
            viewer=viewer,
            catalog_context=catalog_context,
        )
        winner = "A" if exclude_b else "B"
        assert {row["id"]: (row["amount"], row["hours"]) for row in backend.rows(ranked)} == {
            winner: expected[winner]
        }
        if backend.dialect == Dialect.DUCKDB:
            return
        plan = compile_federated_query(
            query,
            {cube.name: cube for cube in (events, regions, worklog)},
            context=context,
            viewer=viewer,
            catalog_context=catalog_context,
        )
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(local))
        result = engine.run(plan)
        assert {row[0]: tuple(row[1:]) for row in result.rows} == expected
        assert (
            compare_analysis(
                native.analysis, result.analysis, scope="result", bound_context_equal=True
            ).outcome
            == "equivalent"
        )
    finally:
        local.close()


def test_real_compare_negative_zero_and_percent_scale(backend: _Backend) -> None:
    compiled = backend.compile(
        SemanticQuery(
            dimensions=["events.region"],
            measures=["events.amount"],
            time_dimension=TimeWindow(dimension="events.at", range=("2024-01-01", "2024-02-01")),
            compare=CompareWindow(mode="explicit", range=("2023-12-01", "2024-01-01")),
        ),
        table="comparisons",
    )
    rows = {row["region"]: row for row in backend.rows(compiled)}
    assert float(rows["negative"]["amount_current"]) == 10
    assert float(rows["negative"]["amount_prior"]) == -20
    assert float(rows["negative"]["amount_delta"]) == 30
    assert rows["negative"]["amount_pct_change"] is None
    assert rows["zero"]["amount_pct_change"] is None
    assert float(rows["positive"]["amount_pct_change"]) == 50


def test_real_ratio_zero_denominator_is_null(backend: _Backend) -> None:
    compiled = backend.compile(
        SemanticQuery(dimensions=["events.region"], measures=["events.share"]),
        table="comparisons",
    )
    rows = {row["region"]: row for row in backend.rows(compiled)}
    assert rows["zero"]["share"] is None
    assert float(rows["negative"]["share"]) == pytest.approx(-0.05)
    assert float(rows["positive"]["share"]) == pytest.approx(0.25)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("tail", ["none", "having-pass", "having-reject", "limit-zero", "offset"])
def test_native_empty_semi_join_preserves_outer_aggregate_identity(
    backend: _Backend, grouped: bool, tail: str
) -> None:
    from semql import SemiJoin, compile_semi_join_query
    from semql_engine import run_semi_join

    cube = Cube(
        name="events",
        table=backend.prefix + "events",
        alias="e",
        dialect=backend.dialect,
        dimensions=[Dimension(name="id", sql="{e}.id", type="number")],
        measures=[
            Measure(name="n", sql="*", agg="count"),
            Measure(name="amount", sql="{e}.amount", agg="sum"),
        ],
        scope="owned",
        required_filters=["id"],
    )

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{e}.id >= 1")

    query = SemanticQuery(
        dimensions=["events.id"] if grouped else [],
        measures=["events.n", "events.amount"],
        filters=[Filter(dimension="events.id", op="gte", values=[1])],
        semi_joins=[
            SemiJoin(
                dimension="events.id",
                select="events.id",
                source=SemanticQuery(
                    dimensions=["events.id"],
                    filters=[Filter(dimension="events.id", op="lt", values=[0])],
                ),
            )
        ],
        having=[Filter(dimension="events.n", op="eq", values=[0 if tail == "having-pass" else 1])]
        if tail in ("having-pass", "having-reject")
        else [],
        limit=0 if tail == "limit-zero" else 1 if tail == "offset" else None,
        offset=1 if tail == "offset" else None,
    )
    plan = compile_semi_join_query(
        query,
        {"events": cube},
        viewer=AuthContext(viewer_id="native-reader", roles=["reader"]),
        scope_fns={"owned": owned},
    )
    result = run_semi_join(plan, Engine(adapters={backend.dialect: backend.adapter}))
    expected = [] if grouped or tail in ("having-reject", "limit-zero", "offset") else [(0, None)]
    assert result.rows == expected
    assert result.columns == (["id"] if grouped else []) + ["n", "amount"]
    assert [(meta.name, meta.masked) for meta in result.column_meta] == [
        (name, False) for name in result.columns
    ]
    assert result.analysis is not None
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns
    assert "scope:owned" in result.analysis.populations[0].policy_refs


@pytest.mark.parametrize("comparison", [False, True])
@pytest.mark.parametrize("mask", [None, "'REDACTED'", ""])
def test_native_masked_having_uses_the_final_output(
    backend: _Backend,
    coordinate_catalog: dict[str, Cube],
    comparison: bool,
    mask: str | None,
) -> None:
    orders = coordinate_catalog["orders"]
    catalog = {
        "orders": orders.model_copy(
            update={
                "measures": [
                    orders.measures[0].model_copy(
                        update={
                            "sql": "{o}.protected_column_does_not_exist",
                            "required_roles": ["reader"],
                            "mask_roles": ["reader"],
                            "mask_value": mask,
                        }
                    )
                ]
            }
        )
    }
    target = "compare.amount.delta" if comparison else "orders.amount"
    query = SemanticQuery(
        measures=["orders.amount"],
        time_dimension=TimeWindow(dimension="orders.at", range=("2024-02-01", "2024-03-01"))
        if comparison
        else None,
        compare=CompareWindow(mode="explicit", range=("2024-01-01", "2024-02-01"))
        if comparison
        else None,
        order=[(target, "asc")],
    )
    viewer = AuthContext(viewer_id="masked-reader", roles=["reader"])
    for keep in (True, False):
        op: FilterOp = "is_null" if (mask is None) == keep else "not_null"
        compiled = compile_query(
            query.model_copy(update={"having": [Filter(dimension=target, op=op)]}),
            catalog,
            viewer=viewer,
        )
        constant = None if mask is None else mask.strip("'")
        assert backend.adapter.execute(compiled.sql, compiled.params).rows == (
            [(constant,) * (4 if comparison else 1)] if keep else []
        )


def test_real_empty_filtered_aggregate_returns_no_groups(backend: _Backend) -> None:
    compiled = backend.compile(
        SemanticQuery(
            dimensions=["events.region"],
            measures=["events.amount", "events.n"],
            filters=[Filter(dimension="events.region", op="eq", values=["not-present"])],
        )
    )

    assert backend.rows(compiled) == []


def test_real_decimal_sum_preserves_numeric_value(backend: _Backend) -> None:
    table = f"{backend.prefix}decimal_events"
    if backend.dialect == Dialect.CLICKHOUSE:
        backend.setup(f"CREATE TABLE {table} (amount Decimal(12, 4)) ENGINE=Memory")
    else:
        backend.setup(f"CREATE TABLE {table} (amount DECIMAL(12, 4))")
    backend.setup(f"INSERT INTO {table} VALUES (0.1001), (0.2002)")
    cube = Cube(
        name="decimal_events",
        table=table,
        alias="d",
        dialect=backend.dialect,
        measures=[Measure(name="amount", sql="{d}.amount", agg="sum")],
    )
    compiled = Catalog([cube]).compile(SemanticQuery(measures=["decimal_events.amount"]))

    rows = backend.rows(compiled)

    assert len(rows) == 1
    assert Decimal(str(rows[0]["amount"])) == Decimal("0.3003")


def test_real_time_range_excludes_its_half_open_end(backend: _Backend) -> None:
    compiled = backend.compile(
        SemanticQuery(
            measures=["events.amount"],
            time_dimension=TimeWindow(
                dimension="events.at",
                granularity="day",
                range=("2023-12-01", "2024-01-01"),
            ),
        ),
        table="comparisons",
    )

    rows = backend.rows(compiled)

    assert len(rows) == 1
    time_column = compiled.columns[0]
    assert str(rows[0][time_column])[:10] == "2023-12-01"
    assert float(rows[0]["amount"]) == 0


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2024-01-02T12:00:00", "2024-01-03T12:00:00", {"2024-01-02": 0, "2024-01-03": 120}),
        ("2024-01-02T12:00:00", "2024-01-03T00:00:00", {"2024-01-02": 0}),
        ("2024-01-03T00:00:00", "2024-01-03T12:00:00", {"2024-01-03": 120}),
    ],
)
def test_dense_spine_preserves_intersecting_buckets(
    backend: _Backend, start: str, end: str, expected: dict[str, int]
) -> None:
    compiled = backend.compile(
        SemanticQuery(
            measures=["events.amount"],
            time_dimension=TimeWindow(
                dimension="events.at", granularity="day", range=(start, end), fill_nulls_with=0
            ),
        )
    )
    rows = backend.rows(compiled)
    bucket = compiled.columns[0]
    assert {str(row[bucket])[:10]: float(row["amount"]) for row in rows} == expected


def test_dense_derived_schema_and_numeric_meaning(backend: _Backend) -> None:
    compiled = backend.compile(
        SemanticQuery(
            measures=["events.amount"],
            derived_measures=[
                InlineDerived(name="per_event", op="ratio", operands=["events.amount", "events.n"])
            ],
            time_dimension=TimeWindow(
                dimension="events.at",
                granularity="day",
                range=("2024-01-01", "2024-01-04"),
                fill_nulls_with=0,
            ),
        )
    )
    result = backend.adapter.execute(compiled.sql, compiled.params)
    names = compiled.columns
    assert result.columns == names
    assert [output.sql_alias for output in compiled.analysis.outputs] == names
    rows = [tuple(row) for row in result.rows]
    assert all(len(row) == len(names) for row in rows)
    by_day = {str(row[0])[:10]: row[1:] for row in rows}
    assert float(by_day["2024-01-01"][0]) == 30
    assert float(by_day["2024-01-01"][1]) == 15
    assert by_day["2024-01-02"] == (0, None)
    assert float(by_day["2024-01-03"][0]) == 120
    assert float(by_day["2024-01-03"][1]) == 60


@pytest.mark.parametrize(
    ("facet", "threshold", "expected"),
    [
        ("current", 7, {"negative", "positive"}),
        ("prior", 0, {"positive"}),
        ("delta", 20, {"negative"}),
        ("pct_change", 0, {"positive"}),
    ],
)
def test_comparison_output_filters_execute(
    backend: _Backend, facet: str, threshold: int, expected: set[str]
) -> None:
    compiled = backend.compile(
        SemanticQuery(
            dimensions=["events.region"],
            measures=["events.amount"],
            time_dimension=TimeWindow(dimension="events.at", range=("2024-01-01", "2024-02-01")),
            compare=CompareWindow(mode="explicit", range=("2023-12-01", "2024-01-01")),
            having=[Filter(dimension=f"compare.amount.{facet}", op="gt", values=[threshold])],
        ),
        table="comparisons",
    )
    assert {row["region"] for row in backend.rows(compiled)} == expected


def test_comparison_null_group_identity(backend: _Backend) -> None:
    table = f"{backend.prefix}nullable_groups"
    if backend.dialect == Dialect.CLICKHOUSE:
        backend.setup(
            f"CREATE TABLE {table} (region Nullable(String), amount Nullable(Float64), "
            "occurred_at DateTime('UTC')) ENGINE=Memory"
        )
    else:
        backend.setup(
            f"CREATE TABLE {table} (region VARCHAR, amount DOUBLE PRECISION, occurred_at TIMESTAMP)"
        )
    backend.setup(
        f"INSERT INTO {table} VALUES "
        "(NULL,5,'2024-01-01 00:00:00'), (NULL,2,'2023-12-01 00:00:00'), "
        "('EU',7,'2024-01-01 00:00:00'), ('EU',4,'2023-12-01 00:00:00'), "
        "('old',3,'2023-12-01 00:00:00'), ('new',11,'2024-01-01 00:00:00')"
    )
    compiled = backend.compile(
        SemanticQuery(
            dimensions=["events.region"],
            measures=["events.amount"],
            time_dimension=TimeWindow(dimension="events.at", range=("2024-01-01", "2024-02-01")),
            compare=CompareWindow(mode="explicit", range=("2023-12-01", "2024-01-01")),
        ),
        table="nullable_groups",
    )
    rows = backend.rows(compiled)
    by_region = {row["region"]: row for row in rows}
    assert len(rows) == len(by_region) == 4
    null_group = by_region[None]
    assert float(null_group["amount_current"]) == 5
    assert float(null_group["amount_prior"]) == 2
    assert float(null_group["amount_delta"]) == 3
    assert float(null_group["amount_pct_change"]) == 150
    assert float(by_region["EU"]["amount_delta"]) == 3
    assert by_region["old"]["amount_current"] is None
    assert by_region["new"]["amount_prior"] is None


@pytest.mark.parametrize(
    ("kind", "sql_type", "clickhouse_type", "sentinel", "other"),
    [
        ("string", "VARCHAR", "String", "''", "'other'"),
        ("number", "INTEGER", "Int32", "0", "1"),
        ("bool", "BOOLEAN", "Bool", "FALSE", "TRUE"),
        ("date", "DATE", "Date", "'1970-01-01'", "'2020-01-01'"),
        ("time", "TIMESTAMP", "DateTime('UTC')", "'1970-01-01 00:00:00'", "'2020-01-01 00:00:00'"),
        (
            "uuid",
            "UUID",
            "UUID",
            "'00000000-0000-0000-0000-000000000000'",
            "'11111111-1111-1111-1111-111111111111'",
        ),
    ],
)
def test_nullable_comparison_keys_do_not_collide_with_typed_sentinels(
    backend: _Backend,
    kind: DimTypeLiteral,
    sql_type: str,
    clickhouse_type: str,
    sentinel: str,
    other: str,
) -> None:
    table = f"{backend.prefix}comparison_keys_{kind}"
    if backend.dialect == Dialect.CLICKHOUSE:
        backend.setup(
            f"CREATE TABLE {table} (group_key Nullable({clickhouse_type}), "
            "amount Nullable(Float64), occurred_at DateTime('UTC')) ENGINE=Memory"
        )
    else:
        backend.setup(
            f"CREATE TABLE {table} (group_key {sql_type}, "
            "amount DOUBLE PRECISION, occurred_at TIMESTAMP)"
        )
    backend.setup(
        f"INSERT INTO {table} VALUES "
        "(NULL,5,'2024-01-01 00:00:00'), (NULL,2,'2023-12-01 00:00:00'), "
        f"({sentinel},7,'2024-01-01 00:00:00'), ({sentinel},4,'2023-12-01 00:00:00'), "
        f"({other},11,'2024-01-01 00:00:00'), ({other},1,'2023-12-01 00:00:00')"
    )
    cube = Cube(
        name="keys",
        table=table,
        alias="e",
        dialect=backend.dialect,
        dimensions=[Dimension(name="key", sql="{e}.group_key", type=kind)],
        measures=[Measure(name="amount", sql="{e}.amount", agg="sum")],
        time_dimensions=[TimeDimension(name="at", sql="{e}.occurred_at")],
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(
            dimensions=["keys.key"],
            measures=["keys.amount"],
            time_dimension=TimeWindow(dimension="keys.at", range=("2024-01-01", "2024-02-01")),
            compare=CompareWindow(mode="explicit", range=("2023-12-01", "2024-01-01")),
        )
    )
    rows = backend.rows(compiled)
    assert len(rows) == 3
    assert sum(row["key"] is None for row in rows) == 1
    assert {
        tuple(
            float(row[f"amount_{facet}"]) for facet in ("current", "prior", "delta", "pct_change")
        )
        for row in rows
    } == {(5, 2, 3, 150), (7, 4, 3, 75), (11, 1, 10, 1000)}


@pytest.fixture(scope="module")
def ranking_catalog(backend: _Backend) -> Catalog:
    table = f"{backend.prefix}ranked_sales"
    if backend.dialect == Dialect.CLICKHOUSE:
        backend.setup(
            f"CREATE TABLE {table} (category Nullable(String), product String, "
            "amount Float64, views Float64, tenant String) ENGINE=Memory"
        )
    else:
        backend.setup(
            f"CREATE TABLE {table} (category VARCHAR, product VARCHAR, "
            "amount DOUBLE PRECISION, views DOUBLE PRECISION, tenant VARCHAR)"
        )
    backend.setup(
        f"INSERT INTO {table} VALUES "
        "('A','a',60,100,'visible'),('A','a',40,100,'visible'),"
        "('A','b',100,100,'visible'),('A','c',90,30,'visible'),"
        "('A','d',5,0,'visible'),"
        "('B','e',80,100,'visible'),('B','f',70,100,'visible'),"
        "('B','g',70,100,'visible'),('B','z',1,0,'visible'),"
        "(NULL,'h',50,100,'visible'),(NULL,'i',40,100,'visible'),"
        "('A','private',1000,1,'hidden')"
    )
    return Catalog(
        [
            Cube(
                name="ranked",
                table=table,
                alias="r",
                dialect=backend.dialect,
                security_sql="{r}.tenant = {ctx.tenant}",
                security_ctx_keys=["tenant"],
                dimensions=[
                    Dimension(name="category", sql="{r}.category", type="string"),
                    Dimension(name="product", sql="{r}.product", type="string"),
                ],
                measures=[
                    Measure(name="amount", sql="{r}.amount", agg="sum"),
                    Measure(name="views", sql="{r}.views", agg="sum"),
                ],
            )
        ]
    )


@pytest.mark.parametrize(
    ("ties", "count", "expected"),
    [
        ("exact", 1, {"a": 100.0, "e": 80.0, "h": 50.0}),
        ("include", 1, {"a": 100.0, "b": 100.0, "e": 80.0, "h": 50.0}),
        ("exact", 2, {"a": 100.0, "b": 100.0, "e": 80.0, "f": 70.0, "h": 50.0, "i": 40.0}),
        (
            "include",
            2,
            {"a": 100.0, "b": 100.0, "e": 80.0, "f": 70.0, "g": 70.0, "h": 50.0, "i": 40.0},
        ),
        (
            "exact",
            20,
            {
                "a": 100.0,
                "b": 100.0,
                "c": 90.0,
                "d": 5.0,
                "e": 80.0,
                "f": 70.0,
                "g": 70.0,
                "z": 1.0,
                "h": 50.0,
                "i": 40.0,
            },
        ),
    ],
)
def test_partitioned_ranking_aggregates_before_scoped_selection(
    backend: _Backend,
    ranking_catalog: Catalog,
    ties: str,
    count: int,
    expected: dict[str, float],
) -> None:
    rank = PartitionRank.model_validate(
        {
            "partition_by": ["ranked.category"],
            "order_by": [{"field": "ranked.amount", "direction": "desc"}],
            "count": count,
            "ties": ties,
        }
    )
    compiled = ranking_catalog.compile(
        SemanticQuery(
            dimensions=["ranked.category", "ranked.product"],
            measures=["ranked.amount"],
            rank=rank,
        ),
        viewer=AuthContext(viewer_id="ranking-reader"),
        context={"ctx.tenant": "visible"},
    )
    rows = backend.rows(compiled)
    assert {str(row["product"]): float(row["amount"]) for row in rows} == expected
    assert {row["product"] for row in rows if row["category"] is None} == (
        {"h"} if count == 1 else {"h", "i"}
    )


@pytest.mark.parametrize(
    ("nulls", "expected"),
    [
        ("last", {"c": 3.0, "e": 0.8, "h": 0.5}),
        ("first", {"d": None, "z": None, "h": 0.5}),
    ],
)
def test_partitioned_ranking_uses_derived_outputs_and_explicit_null_order(
    backend: _Backend,
    ranking_catalog: Catalog,
    nulls: str,
    expected: dict[str, float | None],
) -> None:
    order = RankOrder.model_validate({"field": "conversion", "direction": "desc", "nulls": nulls})
    compiled = ranking_catalog.compile(
        SemanticQuery(
            dimensions=["ranked.category", "ranked.product"],
            measures=["ranked.amount"],
            derived_measures=[
                InlineDerived(
                    name="conversion", op="ratio", operands=["ranked.amount", "ranked.views"]
                )
            ],
            rank=PartitionRank(
                partition_by=["ranked.category"], order_by=[order], count=1, ties="exact"
            ),
        ),
        viewer=AuthContext(viewer_id="ranking-reader"),
        context={"ctx.tenant": "visible"},
    )
    assert {
        str(row["product"]): (None if row["conversion"] is None else float(row["conversion"]))
        for row in backend.rows(compiled)
    } == expected


def test_partitioned_ranking_having_aliases_and_final_global_limit(
    backend: _Backend, ranking_catalog: Catalog
) -> None:
    compiled = ranking_catalog.compile(
        SemanticQuery(
            dimensions=["ranked.category", "ranked.product"],
            measures=["ranked.amount"],
            aliases={"total": "ranked.amount"},
            having=[Filter(dimension="ranked.amount", op="lt", values=[100])],
            rank=PartitionRank(
                partition_by=["ranked.category"],
                order_by=[RankOrder(field="total", direction="desc")],
                count=2,
                ties="exact",
            ),
            order=[("total", "desc"), ("ranked.product", "asc")],
            limit=3,
        ),
        viewer=AuthContext(viewer_id="ranking-reader"),
        context={"ctx.tenant": "visible"},
    )
    assert [(row["product"], float(row["total"])) for row in backend.rows(compiled)] == [
        ("c", 90.0),
        ("e", 80.0),
        ("f", 70.0),
    ]


def test_partitioned_ranking_runs_after_rollup_reaggregation(backend: _Backend) -> None:
    query = SemanticQuery(
        dimensions=["events.region"],
        measures=["events.amount", "events.n"],
        rank=PartitionRank(order_by=[RankOrder(field="events.n", direction="desc")], count=1),
    )
    for use_rollup in (False, True):
        compiled = backend.compile(query, rollup=use_rollup)
        if use_rollup:
            assert compiled.applied_rollup == "by_region"
        rows = backend.rows(compiled)
        assert [(row["region"], float(row["amount"]), int(row["n"])) for row in rows] == [
            ("A", 60.0, 3)
        ]


@pytest.fixture(scope="module")
def cohort_catalog(backend: _Backend) -> Catalog:
    table = f"{backend.prefix}cohort_facts"
    if backend.dialect == Dialect.CLICKHOUSE:
        backend.setup(
            f"CREATE TABLE {table} (store String, region String, period String, owner String, "
            "conversions Nullable(Float64), visits Nullable(Float64)) ENGINE=Memory"
        )
    else:
        backend.setup(
            f"CREATE TABLE {table} (store VARCHAR, region VARCHAR, period VARCHAR, owner VARCHAR, "
            "conversions DOUBLE PRECISION, visits DOUBLE PRECISION)"
        )
    backend.setup(
        f"INSERT INTO {table} VALUES "
        "('A','West','prior','reader',90,100),"
        "('B','West','prior','reader',80,100),"
        "('C','East','prior','reader',1,1),"
        "('D','East','prior','reader',50,100),"
        "('E','North','prior','reader',7,10),"
        "('F','North','prior','reader',6,10),"
        "('J','South','prior','reader',1,2),"
        "('K','Nulls','prior','reader',1,2),"
        "('A','East','current','reader',20,100),"
        "('B','West','current','reader',95,100),"
        "('C','East','current','reader',8,10),"
        "('D','East','current','reader',99,100),"
        "('F','North','current','reader',9,10),"
        "('J','South','current','reader',0,0),"
        "('K','Nulls','current','reader',NULL,NULL),"
        "('A','West','prior','other',1000,1000),"
        "('A','East','current','other',1000,1000)"
    )
    return Catalog(
        [
            Cube(
                name="cohort_facts",
                table=table,
                alias="c",
                dialect=backend.dialect,
                security_sql="{c}.owner = {ctx.viewer_id}",
                dimensions=[
                    Dimension(name="store", sql="{c}.store", type="string"),
                    Dimension(name="region", sql="{c}.region", type="string"),
                    Dimension(name="period", sql="{c}.period", type="string"),
                ],
                measures=[
                    Measure(name="conversions", sql="{c}.conversions", agg="sum"),
                    Measure(name="visits", sql="{c}.visits", agg="sum"),
                    Measure(name="observations", sql="*", agg="count"),
                ],
            )
        ]
    )


def _cohort_request(source_cube: str, measurement_cube: str) -> CohortQuery:
    def stage(cube: str, period: str, *, select: bool = False) -> SemanticQuery:
        return SemanticQuery(
            dimensions=[f"{cube}.region", f"{cube}.store"] if select else [f"{cube}.store"],
            measures=[f"{cube}.conversions", f"{cube}.visits", f"{cube}.observations"],
            derived_measures=[
                InlineDerived(
                    name="rate",
                    op="ratio",
                    operands=[f"{cube}.conversions", f"{cube}.visits"],
                )
            ],
            filters=[Filter(dimension=f"{cube}.period", op="eq", values=[period])],
            rank=(
                PartitionRank(
                    partition_by=[f"{cube}.region"],
                    order_by=[RankOrder(field="rate", direction="desc")],
                    count=1,
                )
                if select
                else None
            ),
        )

    return CohortQuery(
        cohort=Cohort(
            source=stage(source_cube, "prior", select=True),
            member_keys=[f"{source_cube}.store"],
            attributes=[f"{source_cube}.region"],
            max_members=20,
        ),
        measurements=[
            CohortMeasurement(
                name=period,
                query=stage(measurement_cube, period),
                key_mapping={f"{source_cube}.store": f"{measurement_cube}.store"},
            )
            for period in ("prior", "current")
        ],
        comparisons=[
            CohortComparison(
                name="delta",
                left=CohortMetric(measurement="current", column="rate"),
                right=CohortMetric(measurement="prior", column="rate"),
                op="difference",
            )
        ],
    )


def test_cohort_preserves_frozen_members_attribution_and_missingness(
    backend: _Backend, cohort_catalog: Catalog
) -> None:
    plan = compile_cohort_query(
        _cohort_request("cohort_facts", "cohort_facts"),
        cohort_catalog.as_dict(),
        viewer=AuthContext(viewer_id="reader"),
    )
    engine = Engine()
    engine.register(backend.dialect, backend.adapter)
    result = run_cohort(plan, engine)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    by_store = {str(row["selection.store"]): row for row in rows}
    assert set(by_store) == {"A", "C", "E", "J", "K"}
    assert by_store["A"]["selection.region"] == "West"
    assert float(by_store["A"]["current.rate"]) == pytest.approx(0.2)
    assert float(by_store["C"]["current.rate"]) == pytest.approx(0.8)
    assert float(by_store["A"]["comparison.delta"]) == pytest.approx(-0.7)
    assert by_store["E"]["current.observations"] is None
    assert by_store["E"]["comparison.delta"] is None
    assert int(by_store["J"]["current.observations"]) == 1
    assert float(by_store["J"]["current.visits"]) == 0
    assert by_store["J"]["current.rate"] is None
    assert int(by_store["K"]["current.observations"]) == 1
    assert by_store["K"]["current.rate"] is None
    total_conversions = sum(float(by_store[store]["current.conversions"]) for store in ("A", "C"))
    total_visits = sum(float(by_store[store]["current.visits"]) for store in ("A", "C"))
    assert total_conversions / total_visits == pytest.approx(28 / 110)
    assert total_conversions / total_visits != pytest.approx(0.5)


def test_cohort_cross_backend_selection_and_measurement(
    backend: _Backend, cohort_catalog: Catalog
) -> None:
    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("cross-backend cell requires a real external selection backend")
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE current_facts(store VARCHAR, region VARCHAR, period VARCHAR, "
            "owner VARCHAR, conversions DOUBLE, visits DOUBLE)"
        )
        connection.execute(
            "INSERT INTO current_facts VALUES "
            "('A','West','prior','reader',90,100),"
            "('C','East','prior','reader',1,1),"
            "('E','North','prior','reader',7,10),"
            "('J','South','prior','reader',1,2),"
            "('K','Nulls','prior','reader',1,2),"
            "('A','East','current','reader',20,100),"
            "('C','East','current','reader',8,10),"
            "('J','South','current','reader',0,0),"
            "('K','Nulls','current','reader',NULL,NULL),"
            "('A','East','current','other',1000,1000)"
        )
        source_cube = cohort_catalog.as_dict()["cohort_facts"]
        measurement_cube = source_cube.model_copy(
            update={
                "name": "current_facts",
                "table": "current_facts",
                "dialect": Dialect.DUCKDB,
            }
        )
        catalog = Catalog([source_cube, measurement_cube])
        plan = compile_cohort_query(
            _cohort_request("cohort_facts", "current_facts"),
            catalog.as_dict(),
            viewer=AuthContext(viewer_id="reader"),
        )
        engine = Engine()
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(connection))
        result = run_cohort(plan, engine)
        rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
        by_store = {str(row["selection.store"]): row for row in rows}
        assert set(by_store) == {"A", "C", "E", "J", "K"}
        assert by_store["A"]["selection.region"] == "West"
        assert float(by_store["A"]["current.rate"]) == pytest.approx(0.2)
        assert float(by_store["C"]["comparison.delta"]) == pytest.approx(-0.2)
        assert by_store["E"]["current.observations"] is None


@pytest.fixture(scope="module")
def predicate_catalog(backend: _Backend) -> dict[str, Cube]:
    """Adversarial bags, provisioned through the existing real-backend fixture."""
    rows_table = f"{backend.prefix}rewrite_rows"
    lookup_table = f"{backend.prefix}rewrite_lookup"
    if backend.dialect == Dialect.CLICKHOUSE:
        backend.setup(
            f"CREATE TABLE {rows_table} (id Int32, x Nullable(Int32), y Nullable(Int32)) "
            "ENGINE=Memory"
        )
        backend.setup(f"CREATE TABLE {lookup_table} (id Int32, flag Nullable(Int32)) ENGINE=Memory")
    else:
        backend.setup(f"CREATE TABLE {rows_table} (id INTEGER, x INTEGER, y INTEGER)")
        backend.setup(f"CREATE TABLE {lookup_table} (id INTEGER, flag INTEGER)")
    backend.setup(
        f"INSERT INTO {rows_table} VALUES "
        "(1,1,NULL),(1,1,NULL),(2,2,1),(3,NULL,1),(4,NULL,NULL),(5,0,2),(6,3,0)"
    )
    backend.setup(f"INSERT INTO {lookup_table} VALUES (1,1),(2,0),(3,NULL),(5,1)")
    rows = Cube(
        name="rewrite_rows",
        table=rows_table,
        alias="l",
        dialect=backend.dialect,
        dimensions=[
            Dimension(name="id", sql="{l}.id", type="number"),
            Dimension(name="x", sql="{l}.x", type="number"),
            Dimension(name="y", sql="{l}.y", type="number"),
        ],
        joins=[Join(to="rewrite_lookup", on="{l}.id = {r}.id", relationship="many_to_one")],
    )
    lookup = Cube(
        name="rewrite_lookup",
        table=lookup_table,
        alias="r",
        dialect=backend.dialect,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{r}.id", type="number"),
            Dimension(name="flag", sql="{r}.flag", type="number"),
        ],
    )
    return {rows.name: rows, lookup.name: lookup}


@pytest.mark.parametrize(
    ("predicate", "expected"),
    [
        (
            BoolExpr(
                op="or",
                children=[
                    BoolExpr(
                        op="and",
                        children=[
                            Filter(dimension="rewrite_rows.x", op="eq", values=[1]),
                            Filter(dimension="rewrite_rows.y", op="is_null"),
                        ],
                    ),
                    BoolExpr(
                        op="and",
                        children=[
                            Filter(dimension="rewrite_rows.x", op="gt", values=[1]),
                            BoolExpr(
                                op="not",
                                children=[
                                    BoolExpr(
                                        op="or",
                                        children=[
                                            Filter(dimension="rewrite_rows.y", op="eq", values=[0]),
                                            Filter(dimension="rewrite_rows.x", op="is_null"),
                                        ],
                                    )
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            [1, 1, 2],
        ),
        (
            BoolExpr(
                op="not",
                children=[
                    BoolExpr(
                        op="and",
                        children=[
                            BoolExpr(
                                op="or",
                                children=[
                                    Filter(dimension="rewrite_rows.x", op="gt", values=[1]),
                                    Filter(dimension="rewrite_rows.y", op="eq", values=[1]),
                                ],
                            ),
                            BoolExpr(
                                op="not",
                                children=[Filter(dimension="rewrite_rows.y", op="is_null")],
                            ),
                        ],
                    )
                ],
            ),
            [1, 1, 4, 5],
        ),
        (
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="rewrite_rows.x", op="eq", values=[1]),
                    BoolExpr(
                        op="not",
                        children=[Filter(dimension="rewrite_rows.x", op="eq", values=[1])],
                    ),
                ],
            ),
            [1, 1, 2, 5, 6],
        ),
        (
            BoolExpr(
                op="or",
                children=[
                    BoolExpr(
                        op="not",
                        children=[
                            BoolExpr(
                                op="and",
                                children=[
                                    Filter(dimension="rewrite_rows.x", op="gt", values=[1]),
                                    Filter(dimension="rewrite_rows.y", op="eq", values=[1]),
                                ],
                            )
                        ],
                    ),
                    Filter(dimension="rewrite_rows.x", op="is_null"),
                ],
            ),
            [1, 1, 3, 4, 5, 6],
        ),
    ],
    ids=["distribution-null-bag", "nested-not-null", "excluded-middle-unknown", "de-morgan"],
)
def test_cnf_original_and_normalized_execute_same_expected_bag(
    backend: _Backend,
    predicate_catalog: dict[str, Cube],
    predicate: BoolExpr,
    expected: list[int],
) -> None:
    query = SemanticQuery(
        dimensions=["rewrite_rows.id"], where=predicate, ungrouped=True, limit=100
    )
    normalized = to_logical_plan(query, predicate_catalog)
    # compile_plan emits the supplied tree verbatim: do not use compile_query
    # for the original, since that would run CNF on both sides of the test.
    original = dataclasses.replace(normalized, filters=[Predicate(expr=predicate)])
    original_rows = backend.rows(compile_plan(original, predicate_catalog))
    normalized_rows = backend.rows(compile_plan(normalized, predicate_catalog))
    expected_bag = Counter(expected)
    assert Counter(int(row["id"]) for row in original_rows) == expected_bag
    assert Counter(int(row["id"]) for row in normalized_rows) == expected_bag


@pytest.mark.parametrize(
    ("on_flag", "predicate", "expected", "oracle_where"),
    [
        (
            False,
            Filter(dimension="rewrite_lookup.flag", op="eq", values=[1]),
            [1, 1, 5],
            "r.flag = 1",
        ),
        (
            True,
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="rewrite_lookup.id", op="is_null"),
                    Filter(dimension="rewrite_lookup.id", op="not_null"),
                ],
            ),
            [1, 1, 2, 3, 4, 5, 6],
            "r.id IS NULL OR r.id IS NOT NULL",
        ),
        (False, Filter(dimension="rewrite_lookup.flag", op="is_null"), [3, 4, 6], "r.flag IS NULL"),
        (
            True,
            Filter(dimension="rewrite_lookup.flag", op="is_null"),
            [2, 3, 4, 6],
            "r.flag IS NULL",
        ),
        (
            False,
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="rewrite_lookup.flag", op="is_null"),
                    BoolExpr(
                        op="and",
                        children=[
                            Filter(dimension="rewrite_rows.x", op="eq", values=[1]),
                            Filter(dimension="rewrite_lookup.flag", op="eq", values=[1]),
                        ],
                    ),
                ],
            ),
            [1, 1, 3, 4, 6],
            "r.flag IS NULL OR (l.x = 1 AND r.flag = 1)",
        ),
    ],
    ids=["where-restricts", "on-preserves", "where-null", "on-null", "outer-or"],
)
def test_cnf_preserves_left_join_on_versus_where(
    backend: _Backend,
    predicate_catalog: dict[str, Cube],
    on_flag: bool,
    predicate: BoolExpr | Filter,
    expected: list[int],
    oracle_where: str,
) -> None:
    catalog = dict(predicate_catalog)
    if on_flag:
        rows = catalog["rewrite_rows"]
        catalog[rows.name] = rows.model_copy(
            update={
                "joins": [
                    Join(
                        to="rewrite_lookup",
                        on="{l}.id = {r}.id AND {r}.flag = 1",
                        relationship="many_to_one",
                    )
                ]
            }
        )
    query = SemanticQuery(
        dimensions=["rewrite_rows.id"],
        filters=[predicate] if isinstance(predicate, Filter) else [],
        where=predicate if isinstance(predicate, BoolExpr) else None,
        left_joins=["rewrite_lookup"],
        ungrouped=True,
        limit=100,
    )
    normalized = to_logical_plan(query, catalog)
    original = dataclasses.replace(normalized, filters=[Predicate(expr=predicate)])
    expected_bag = Counter(expected)
    for plan in (original, normalized):
        assert (
            Counter(int(row["id"]) for row in backend.rows(compile_plan(plan, catalog)))
            == expected_bag
        )
    # Independent SQL bypasses logical lowering and CNF altogether.
    oracle = backend.adapter.execute(
        f"SELECT l.id FROM {backend.prefix}rewrite_rows l "
        f"LEFT JOIN {backend.prefix}rewrite_lookup r ON l.id = r.id"
        + (" AND r.flag = 1" if on_flag else "")
        + f" WHERE {oracle_where}",
        {},
    )
    assert Counter(int(row[0]) for row in oracle.rows) == expected_bag


def test_left_join_projection_refuses_unsupported_shape(
    backend: _Backend, predicate_catalog: dict[str, Cube]
) -> None:
    with pytest.raises(CompileError, match="appear.*dimensions"):
        compile_query(
            SemanticQuery(
                dimensions=["rewrite_rows.id", "rewrite_lookup.flag"],
                left_joins=["rewrite_lookup"],
                limit=100,
            ),
            predicate_catalog,
        )


def test_scope_composition_and_plan_restoration_execute_under_outer_or(backend: _Backend) -> None:
    table = f"{backend.prefix}rewrite_scoped"
    if backend.dialect == Dialect.CLICKHOUSE:
        backend.setup(
            f"CREATE TABLE {table} (id Int32, tenant String, owner String, "
            "region String, visible Int32, active Int32) ENGINE=Memory"
        )
    else:
        backend.setup(
            f"CREATE TABLE {table} (id INTEGER, tenant VARCHAR, owner VARCHAR, "
            "region VARCHAR, visible INTEGER, active INTEGER)"
        )
    backend.setup(
        f"INSERT INTO {table} VALUES "
        "(1,'acme','alice','east',1,1),(1,'acme','alice','east',1,1),"
        "(2,'acme','bob','west',1,1),(3,'other','alice','west',1,1),"
        "(4,'acme','alice','east',0,1),(5,'acme','alice','west',1,0),"
        "(6,'acme','bob','east',0,1),(7,'acme','carol','west',1,1)"
    )
    cube = Cube(
        name="scoped_rows",
        table=table,
        alias="s",
        dialect=backend.dialect,
        tenancy="discriminator",
        tenancy_columns=["tenant"],
        security_sql="{s}.visible = 1 OR {s}.owner = {ctx.delegate}",
        security_ctx_keys=["delegate"],
        scope="owned",
        base_predicate="{s}.active = 1",
        dimensions=[
            Dimension(name="id", sql="{s}.id", type="number"),
            Dimension(name="region", sql="{s}.region", type="string"),
        ],
    )

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(
            sql="{s}.owner = {ctx.viewer_id} OR {s}.owner = {ctx.delegate}",
            ctx_keys=["ctx.viewer_id", "ctx.delegate"],
        )

    catalog = {cube.name: cube}
    viewer = AuthContext(viewer_id="alice", tenant="acme")
    context = {"ctx.delegate": "bob"}
    predicate = BoolExpr(
        op="or",
        children=[
            Filter(dimension="scoped_rows.id", op="gt", values=[0]),
            BoolExpr(
                op="and",
                children=[
                    Filter(dimension="scoped_rows.region", op="eq", values=["west"]),
                    Filter(dimension="scoped_rows.id", op="lt", values=[0]),
                ],
            ),
        ],
    )
    query = SemanticQuery(dimensions=["scoped_rows.id"], where=predicate, ungrouped=True, limit=100)
    normalized = to_logical_plan(query, catalog)
    original = dataclasses.replace(normalized, filters=[Predicate(expr=predicate)])
    stripped = cube.model_copy(
        update={
            "tenancy": "none",
            "tenancy_columns": [],
            "security_sql": None,
            "security_ctx_keys": [],
            "scope": None,
            "base_predicate": None,
        }
    )
    transformed = dataclasses.replace(
        original, scans=[dataclasses.replace(scan, cube=stripped) for scan in original.scans]
    )
    expected = Counter([1, 1, 2, 6])
    for plan in (original, normalized, transformed):
        compiled = compile_plan(
            plan, catalog, viewer=viewer, context=context, scope_fns={"owned": owned}
        )
        assert Counter(int(row["id"]) for row in backend.rows(compiled)) == expected
    direct = compile_query(
        query, catalog, viewer=viewer, context=context, scope_fns={"owned": owned}
    )
    assert Counter(int(row["id"]) for row in backend.rows(direct)) == expected
    with pytest.raises(CompileError, match="registered ScopeFn"):
        compile_plan(transformed, catalog, viewer=viewer, context=context)
    with pytest.raises(CompileError, match="security_sql declares security_ctx_keys"):
        compile_plan(transformed, catalog, viewer=viewer, scope_fns={"owned": owned})


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize(
    ("predicate", "flat", "expected_ids", "expected_mean", "oracle_where"),
    [
        (
            Filter(dimension="rewrite_lookup.flag", op="eq", values=[1]),
            False,
            [1, 1, 5],
            2 / 3,
            "r.flag = 1",
        ),
        (
            Filter(dimension="rewrite_lookup.flag", op="eq", values=[DecimalLiteral(value="1")]),
            True,
            [1, 1, 5],
            2 / 3,
            "r.flag = 1",
        ),
        (
            Filter(dimension="rewrite_lookup.flag", op="eq", values=[1]),
            True,
            [1, 1, 5],
            2 / 3,
            "r.flag = 1",
        ),
        (
            Filter(dimension="rewrite_lookup.flag", op="is_null"),
            False,
            [3, 4, 6],
            3.0,
            "r.flag IS NULL",
        ),
        (
            Filter(dimension="rewrite_lookup.flag", op="is_null"),
            True,
            [3, 4, 6],
            3.0,
            "r.flag IS NULL",
        ),
        (
            Filter(dimension="rewrite_lookup.id", op="is_null"),
            True,
            [4, 6],
            3.0,
            "r.id IS NULL",
        ),
        (
            Filter(dimension="rewrite_lookup.flag", op="neq", values=[1]),
            False,
            [2],
            2.0,
            "r.flag <> 1",
        ),
        (
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="rewrite_rows.x", op="eq", values=[2]),
                    Filter(dimension="rewrite_lookup.flag", op="eq", values=[1]),
                ],
            ),
            False,
            [1, 1, 2, 5],
            1.0,
            "l.x = 2 OR r.flag = 1",
        ),
        (
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="rewrite_lookup.flag", op="is_null"),
                    BoolExpr(
                        op="and",
                        children=[
                            Filter(dimension="rewrite_rows.x", op="eq", values=[1]),
                            Filter(dimension="rewrite_lookup.flag", op="eq", values=[1]),
                        ],
                    ),
                ],
            ),
            False,
            [1, 1, 3, 4, 6],
            5 / 3,
            "r.flag IS NULL OR (l.x = 1 AND r.flag = 1)",
        ),
        (
            BoolExpr(
                op="not",
                children=[
                    BoolExpr(
                        op="or",
                        children=[
                            Filter(dimension="rewrite_lookup.flag", op="eq", values=[1]),
                            Filter(dimension="rewrite_rows.x", op="eq", values=[0]),
                        ],
                    )
                ],
            ),
            False,
            [2],
            2.0,
            "NOT (r.flag = 1 OR l.x = 0)",
        ),
        (
            BoolExpr(
                op="and",
                children=[
                    Filter(dimension="rewrite_lookup.flag", op="is_null"),
                    Filter(dimension="rewrite_lookup.id", op="not_null"),
                ],
            ),
            False,
            [3],
            None,
            "r.flag IS NULL AND r.id IS NOT NULL",
        ),
        (
            Filter(dimension="rewrite_lookup.flag", op="eq", values=[42]),
            True,
            [],
            None,
            "r.flag = 42",
        ),
    ],
    ids=[
        "where-foreign-equality",
        "flat-exact-decimal",
        "flat-foreign-equality",
        "where-foreign-null",
        "flat-foreign-null",
        "unmatched-key",
        "foreign-inequality",
        "mixed-or",
        "mixed-null-or",
        "mixed-not",
        "all-null-aggregate-input",
        "empty-population",
    ],
)
def test_federation_predicates_preserve_post_join_bag_before_aggregation(
    backend: _Backend,
    predicate_catalog: dict[str, Cube],
    mode: str,
    predicate: BoolExpr | Filter,
    flat: bool,
    expected_ids: list[int],
    expected_mean: float | None,
    oracle_where: str,
) -> None:
    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("federation needs a real external source and DuckDB lookup/merge")
    from semql.federate import FederationMode

    fact = predicate_catalog["rewrite_rows"].model_copy(
        update={
            "measures": [
                Measure(name="amount", sql="{l}.id", agg="sum"),
                Measure(name="n", sql="*", agg="count"),
                Measure(name="mean", sql="{l}.x", agg="avg"),
            ],
            "dimensions": [
                *predicate_catalog["rewrite_rows"].dimensions,
                Dimension(name="bucket", sql="'all'", type="string"),
            ],
        }
    )
    lookup = predicate_catalog["rewrite_lookup"].model_copy(
        update={"dialect": Dialect.DUCKDB, "table": "rewrite_lookup"}
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE rewrite_lookup (id INTEGER, flag INTEGER)")
        connection.execute("INSERT INTO rewrite_lookup VALUES (1,1),(2,0),(3,NULL),(5,1)")
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(connection))
        for group in ("id", "bucket"):
            query = SemanticQuery(
                dimensions=[f"rewrite_rows.{group}"],
                measures=["rewrite_rows.amount", "rewrite_rows.n", "rewrite_rows.mean"],
                filters=[predicate] if flat and isinstance(predicate, Filter) else [],
                where=BoolExpr(op="and", children=[predicate, predicate]) if not flat else None,
            )
            plan = compile_federated_query(
                query, {fact.name: fact, lookup.name: lookup}, mode=cast(FederationMode, mode)
            )
            result = engine.run(plan)
            rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
            assert sum(int(row["n"]) for row in rows) == len(expected_ids)
            assert sum(int(row["amount"]) for row in rows) == sum(expected_ids)
            if group == "id":
                assert Counter({int(row["id"]): int(row["n"]) for row in rows}) == Counter(
                    expected_ids
                )
            elif not expected_ids:
                assert rows == []
            else:
                assert len(rows) == 1
                if expected_mean is None:
                    assert rows[0]["mean"] is None
                else:
                    assert float(rows[0]["mean"]) == pytest.approx(expected_mean)
    # Independent original-tree SQL on the real source backend, not another
    # compile_query call that would normalize the reference as well.
    oracle = backend.adapter.execute(
        f"SELECT l.id FROM {backend.prefix}rewrite_rows l "
        f"LEFT JOIN {backend.prefix}rewrite_lookup r ON l.id = r.id WHERE {oracle_where}",
        {},
    )
    assert Counter(int(row[0]) for row in oracle.rows) == Counter(expected_ids)


def test_federation_refuses_explicit_left_join_shape(
    backend: _Backend, predicate_catalog: dict[str, Cube]
) -> None:
    from semql.errors import FederationError

    foreign = predicate_catalog["rewrite_lookup"].model_copy(
        update={
            "dialect": Dialect.POSTGRES if backend.dialect == Dialect.DUCKDB else Dialect.DUCKDB
        }
    )
    with pytest.raises(FederationError) as error:
        compile_federated_query(
            SemanticQuery(
                dimensions=["rewrite_rows.id"],
                filters=[Filter(dimension="rewrite_lookup.id", op="is_null")],
                left_joins=["rewrite_lookup"],
            ),
            {"rewrite_rows": predicate_catalog["rewrite_rows"], "rewrite_lookup": foreign},
        )
    assert error.value.reason == "left_joins_in_federation"


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("values", [[], ["not-a-number"]])
def test_federation_residual_retains_typed_filter_refusals(
    backend: _Backend,
    predicate_catalog: dict[str, Cube],
    flat: bool,
    values: list[str],
) -> None:
    from semql.errors import FilterTypeError

    foreign = predicate_catalog["rewrite_lookup"].model_copy(
        update={
            "dialect": Dialect.POSTGRES if backend.dialect == Dialect.DUCKDB else Dialect.DUCKDB
        }
    )
    predicate = Filter(dimension="rewrite_lookup.flag", op="eq", values=values)
    with pytest.raises(FilterTypeError) as error:
        compile_federated_query(
            SemanticQuery(
                dimensions=["rewrite_rows.id"],
                filters=[predicate] if flat else [],
                where=(
                    BoolExpr(
                        op="or",
                        children=[
                            predicate,
                            Filter(dimension="rewrite_rows.id", op="eq", values=[1]),
                        ],
                    )
                    if not flat
                    else None
                ),
            ),
            {"rewrite_rows": predicate_catalog["rewrite_rows"], "rewrite_lookup": foreign},
        )
    assert error.value.dimension == "rewrite_lookup.flag"
    assert error.value.op == "eq"
    # Existing resolver payloads include flat-filter values; WHERE source
    # diagnostics deliberately retain the established value=None contract.
    assert error.value.value == (values[0] if flat and values else None)


@pytest.mark.parametrize("through_view", [False, True])
@pytest.mark.parametrize("denial", ["field", "cube", "policy"])
def test_federation_hidden_residual_field_refuses_before_value_type_disclosure(
    backend: _Backend,
    predicate_catalog: dict[str, Cube],
    through_view: bool,
    denial: str,
) -> None:
    from semql.errors import UnknownIdentifierError
    from semql.model import View

    lookup = predicate_catalog["rewrite_lookup"]
    hidden = lookup.model_copy(
        update={
            "dialect": Dialect.POSTGRES if backend.dialect == Dialect.DUCKDB else Dialect.DUCKDB,
            "required_roles": ["admin"] if denial == "cube" else [],
            "dimensions": [
                dimension.model_copy(update={"required_roles": ["admin"]})
                if dimension.name == "flag" and denial == "field"
                else dimension
                for dimension in lookup.dimensions
            ],
        }
    )
    views = {"public": View(name="public", fields={"flag": "rewrite_lookup.flag"})}
    ref = "public.flag" if through_view else "rewrite_lookup.flag"

    def policy(cube: Cube, _viewer: AuthContext) -> bool:
        return denial != "policy" or cube.name != "rewrite_lookup"

    with pytest.raises(UnknownIdentifierError):
        compile_federated_query(
            SemanticQuery(
                dimensions=["rewrite_rows.id"],
                filters=[Filter(dimension=ref, op="eq", values=["not-a-number"])],
            ),
            {"rewrite_rows": predicate_catalog["rewrite_rows"], "rewrite_lookup": hidden},
            viewer=AuthContext(viewer_id="reader"),
            views=views if through_view else None,
            policy=policy,
        )


@pytest.fixture(scope="module")
def residual_sources(
    backend: _Backend,
) -> collections.abc.Iterator[tuple[dict[str, Cube], Engine]]:
    """Native foreign fragments plus a DuckDB primary/merge; no dialect stand-ins."""
    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("these cells need a native PostgreSQL/ClickHouse foreign fragment")
    prefix = backend.prefix
    if backend.dialect == Dialect.CLICKHOUSE:
        backend.setup(
            f"CREATE TABLE {prefix}residual_facts "
            "(id Int32, customer_id Int32, amount Float64) ENGINE=Memory"
        )
        backend.setup(
            f"CREATE TABLE {prefix}residual_customers "
            "(id Int32, company_id Int32, region String, tier Nullable(String), "
            "created_at Nullable(DateTime)) ENGINE=Memory"
        )
        backend.setup(
            f"CREATE TABLE {prefix}residual_companies (id Int32, region String) ENGINE=Memory"
        )
    else:
        backend.setup(
            f"CREATE TABLE {prefix}residual_facts "
            "(id INTEGER, customer_id INTEGER, amount DOUBLE PRECISION)"
        )
        backend.setup(
            f"CREATE TABLE {prefix}residual_customers "
            "(id INTEGER, company_id INTEGER, region VARCHAR, tier VARCHAR, created_at TIMESTAMP)"
        )
        backend.setup(f"CREATE TABLE {prefix}residual_companies (id INTEGER, region VARCHAR)")
    fact_values = "(1,10,5),(1,10,5),(2,11,20),(3,12,30),(4,13,40),(5,99,50)"
    backend.setup(f"INSERT INTO {prefix}residual_facts VALUES {fact_values}")
    backend.setup(
        f"INSERT INTO {prefix}residual_customers VALUES "
        "(10,100,'Shared','gold','2026-01-01 12:00:00'),"
        "(11,101,'Shared','silver','2025-12-31 23:59:59'),"
        "(12,100,'Shared',NULL,NULL),"
        "(13,101,'Other','gold','2026-02-01 00:00:00')"
    )
    backend.setup(f"INSERT INTO {prefix}residual_companies VALUES (100,'A'),(101,'B')")
    facts = Cube(
        name="residual_facts",
        table="residual_facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        dimensions=[
            Dimension(name="id", sql="{f}.id", type="number"),
            Dimension(name="customer_id", sql="{f}.customer_id", type="number"),
        ],
        measures=[
            Measure(name="amount", sql="{f}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
        joins=[Join(to="customers", on="{f}.customer_id = {c}.id", relationship="many_to_one")],
    )
    customers = Cube(
        name="customers",
        table=f"{prefix}residual_customers",
        alias="c",
        dialect=backend.dialect,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{c}.id", type="number"),
            Dimension(name="company_id", sql="{c}.company_id", type="number"),
            Dimension(name="region", sql="{c}.region", type="string"),
            Dimension(
                name="tier",
                sql="{c}.tier",
                type="string",
                required_roles=["reader"],
                mask_roles=["reader"],
            ),
        ],
        time_dimensions=[TimeDimension(name="created_at", sql="{c}.created_at")],
        joins=[Join(to="companies", on="{c}.company_id = {b}.id", relationship="many_to_one")],
    )
    companies = Cube(
        name="companies",
        table=f"{prefix}residual_companies",
        alias="b",
        dialect=backend.dialect,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{b}.id", type="number"),
            Dimension(name="region", sql="{b}.region", type="string"),
        ],
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE residual_facts (id INTEGER, customer_id INTEGER, amount DOUBLE)"
        )
        connection.execute(f"INSERT INTO residual_facts VALUES {fact_values}")
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(Dialect.DUCKDB, DuckDBAdapter(connection))
        engine.register(backend.dialect, backend.adapter)
        yield {cube.name: cube for cube in (facts, customers, companies)}, engine


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("selected_alias", [False, True])
@pytest.mark.parametrize("flat", [False, True])
def test_native_foreign_dimension_synonyms_reuse_residual_coordinate(
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    selected_alias: bool,
    flat: bool,
) -> None:
    from semql.federate import FederationMode

    original, engine = residual_sources
    catalog = dict(original)
    customers = catalog["customers"]
    catalog["customers"] = customers.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(update={"aliases": ["territory"]})
                if dimension.name == "region"
                else dimension
                for dimension in customers.dimensions
            ]
        }
    )
    selected = "customers.territory" if selected_alias else "customers.region"
    filtered = "customers.region" if selected_alias else "customers.territory"
    predicate = Filter(dimension=filtered, op="eq", values=["Shared"])
    query = SemanticQuery(
        dimensions=[selected],
        aliases={"area": selected},
        measures=["residual_facts.amount", "residual_facts.n"],
        filters=[predicate] if flat else [],
        where=BoolExpr(op="and", children=[predicate, predicate]) if not flat else None,
    )
    plan = compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
    result = engine.run(plan)
    assert result.columns == ["area", "amount", "n"]
    assert result.rows == [("Shared", 60, 4)]


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("flat", [False, True])
def test_foreign_canonical_dimension_identity_cannot_redirect_through_an_earlier_alias(
    residual_sources: tuple[dict[str, Cube], Engine], mode: str, flat: bool
) -> None:
    from semql.federate import FederationMode

    original, engine = residual_sources
    catalog = dict(original)
    customers = catalog["customers"]
    catalog["customers"] = customers.model_copy(
        update={
            "dimensions": [
                Dimension(
                    name="decoy",
                    sql="{c}.tier",
                    type="string",
                    aliases=["region"],
                    required_roles=["admin"],
                ),
                *[
                    dimension.model_copy(update={"aliases": ["territory"]})
                    if dimension.name == "region"
                    else dimension
                    for dimension in customers.dimensions
                ],
            ]
        }
    )
    predicate = Filter(dimension="customers.territory", op="eq", values=["Shared"])
    query = SemanticQuery(
        dimensions=["customers.id"],
        measures=["residual_facts.amount", "residual_facts.n"],
        filters=[predicate] if flat else [],
        where=BoolExpr(op="and", children=[predicate, predicate]) if not flat else None,
    )
    result = engine.run(
        compile_federated_query(
            query,
            catalog,
            viewer=AuthContext(viewer_id="reader", roles=["reader"]),
            mode=cast(FederationMode, mode),
        )
    )
    assert Counter(tuple(row) for row in result.rows) == Counter(
        [(10, 10, 2), (11, 20, 1), (12, 30, 1)]
    )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
@pytest.mark.parametrize("flat", [False, True])
def test_masked_foreign_dimension_alias_keeps_truth_but_never_exports_its_value(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    mask_value: str | None,
    flat: bool,
) -> None:
    from semql.federate import FederationMode

    original, engine = residual_sources
    catalog = dict(original)
    customers = catalog["customers"]
    catalog["customers"] = customers.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(
                    update={"aliases": ["classification"], "mask_value": mask_value}
                )
                if dimension.name == "tier"
                else dimension
                for dimension in customers.dimensions
            ]
        }
    )
    predicate = Filter(dimension="customers.classification", op="eq", values=["gold"])
    query = SemanticQuery(
        dimensions=["customers.classification"],
        aliases={"hidden_tier": "customers.classification"},
        measures=["residual_facts.amount", "residual_facts.n"],
        filters=[predicate] if flat else [],
        where=(
            BoolExpr(
                op="or",
                children=[
                    predicate,
                    Filter(dimension="residual_facts.id", op="eq", values=[3]),
                ],
            )
            if not flat
            else None
        ),
    )
    plan = compile_federated_query(
        query,
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    source = backend.adapter.execute(foreign.sql, foreign.params)
    assert all(value not in ("gold", "silver") for row in source.rows for value in row)
    result = engine.run(plan)
    mask = mask_value.strip("'\"") if mask_value is not None else None
    assert result.columns == ["hidden_tier", "amount", "n"]
    assert result.rows == [(mask, 50 if flat else 80, 3 if flat else 4)]
    assert result.column_meta[0].masked


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_selected_bridge_key_alias_reuses_internal_join_coordinate(
    residual_sources: tuple[dict[str, Cube], Engine], mode: str
) -> None:
    from semql.federate import FederationMode

    original, engine = residual_sources
    catalog = dict(original)
    customers = catalog["customers"]
    catalog["customers"] = customers.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(update={"aliases": ["customer_key"]})
                if dimension.name == "id"
                else dimension
                for dimension in customers.dimensions
            ]
        }
    )
    query = SemanticQuery(
        dimensions=["customers.customer_key"],
        aliases={"buyer": "customers.customer_key"},
        measures=["residual_facts.amount", "residual_facts.n"],
        filters=[Filter(dimension="customers.id", op="eq", values=[10])],
    )
    result = engine.run(compile_federated_query(query, catalog, mode=cast(FederationMode, mode)))
    assert result.columns == ["buyer", "amount", "n"]
    assert result.rows == [(10, 10, 2)]


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("group_by_alias", [False, True])
@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
@pytest.mark.parametrize(
    ("predicate", "expected_ids", "expected_groups", "oracle_where"),
    [
        (
            Filter(dimension="customers.tier", op="eq", values=["gold"]),
            [1, 1, 4],
            [("Shared", 10, 2), ("Other", 40, 1)],
            "c.tier = 'gold'",
        ),
        (
            Filter(dimension="customers.tier", op="is_null"),
            [3, 5],
            [("Shared", 30, 1), (None, 50, 1)],
            "c.tier IS NULL",
        ),
        (
            Filter(dimension="customers.tier", op="not_null"),
            [1, 1, 2, 4],
            [("Shared", 30, 3), ("Other", 40, 1)],
            "c.tier IS NOT NULL",
        ),
        (
            BoolExpr(
                op="not",
                children=[Filter(dimension="customers.tier", op="eq", values=["gold"])],
            ),
            [2],
            [("Shared", 20, 1)],
            "NOT (c.tier = 'gold')",
        ),
        (
            BoolExpr(
                op="not",
                children=[Filter(dimension="customers.tier", op="not_null")],
            ),
            [3, 5],
            [("Shared", 30, 1), (None, 50, 1)],
            "NOT (c.tier IS NOT NULL)",
        ),
        (
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="customers.tier", op="eq", values=["gold"]),
                    Filter(dimension="residual_facts.id", op="eq", values=[3]),
                ],
            ),
            [1, 1, 3, 4],
            [("Shared", 40, 3), ("Other", 40, 1)],
            "c.tier = 'gold' OR f.id = 3",
        ),
        (
            Filter(dimension="customers.tier", op="eq", values=["gold' OR 1=1 --"]),
            [],
            [],
            "c.tier = 'gold'' OR 1=1 --'",
        ),
    ],
    ids=["equality", "null", "not-null", "not-equality", "not-not-null", "mixed-or", "bound-value"],
)
def test_masked_foreign_predicates_keep_underlying_truth_without_raw_value_exports(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    group_by_alias: bool,
    mask_value: str | None,
    predicate: BoolExpr | Filter,
    expected_ids: list[int],
    expected_groups: list[tuple[str | None, int, int]],
    oracle_where: str,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    original, engine = residual_sources
    catalog = dict(original)
    customers = catalog["customers"]
    catalog["customers"] = customers.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(update={"mask_value": mask_value})
                if dimension.name == "tier"
                else dimension
                for dimension in customers.dimensions
            ],
            "required_filters": (
                ["tier"] if isinstance(predicate, Filter) and predicate.op != "is_null" else []
            ),
        }
    )
    query = SemanticQuery(
        dimensions=["customers.region", "customers.tier"],
        measures=["residual_facts.amount", "residual_facts.n"],
        filters=[predicate] if isinstance(predicate, Filter) else [],
        where=predicate if isinstance(predicate, BoolExpr) else None,
    )
    plan = compile_federated_query(
        query,
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        mode=cast(FederationMode, mode),
        group_by_alias=group_by_alias,
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    assert "gold" not in foreign.sql and "silver" not in foreign.sql
    artifact = backend.adapter.execute(foreign.sql, foreign.params)
    assert all(value not in ("gold", "silver") for row in artifact.rows for value in row)
    tier_index = artifact.columns.index("tier")
    assert all(row[tier_index] == ("REDACTED" if mask_value else None) for row in artifact.rows)
    result = engine.run(FederatedPlan.model_validate(plan.model_dump()))
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    assert Counter((row["region"], int(row["amount"]), int(row["n"])) for row in rows) == Counter(
        expected_groups
    )
    assert all(
        row["tier"] == ("REDACTED" if mask_value and row["region"] is not None else None)
        for row in rows
    )
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}residual_facts f "
        f"LEFT JOIN {backend.prefix}residual_customers c ON f.customer_id = c.id "
        f"WHERE {oracle_where}",
        {},
    )
    assert Counter(int(row[0]) for row in oracle.rows) == Counter(expected_ids)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize(
    ("predicate", "expected_ids", "expected_total", "oracle_where"),
    [
        (
            Filter(dimension="customers.created_at", op="gte", values=["2026-01-01T12:00:00"]),
            [1, 1, 4],
            50,
            "c.created_at >= '2026-01-01 12:00:00'",
        ),
        (
            BoolExpr(
                op="and",
                children=[
                    Filter(
                        dimension="customers.created_at",
                        op="gte",
                        values=["2026-01-01T12:00:00"],
                    ),
                    Filter(
                        dimension="customers.created_at", op="lt", values=["2026-02-01T00:00:00"]
                    ),
                ],
            ),
            [1, 1],
            10,
            "c.created_at >= '2026-01-01 12:00:00' AND c.created_at < '2026-02-01 00:00:00'",
        ),
        (
            Filter(dimension="customers.created_at", op="is_null"),
            [3, 5],
            80,
            "c.created_at IS NULL",
        ),
        (
            BoolExpr(
                op="or",
                children=[
                    Filter(
                        dimension="customers.created_at",
                        op="gte",
                        values=["2026-01-01T12:00:00"],
                    ),
                    Filter(dimension="residual_facts.id", op="eq", values=[3]),
                ],
            ),
            [1, 1, 3, 4],
            80,
            "c.created_at >= '2026-01-01 12:00:00' OR f.id = 3",
        ),
    ],
    ids=["unbucketed-cutpoint", "two-bounds-one-time-field", "null-and-absent", "mixed-or"],
)
def test_foreign_time_predicates_project_typed_unbucketed_dependencies(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    predicate: BoolExpr | Filter,
    expected_ids: list[int],
    expected_total: int,
    oracle_where: str,
) -> None:
    from semql.federate import FederationMode

    original, engine = residual_sources
    catalog = dict(original)
    if isinstance(predicate, Filter) and predicate.op != "is_null":
        catalog["customers"] = catalog["customers"].model_copy(
            update={"required_filters": ["created_at"]}
        )
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["residual_facts.id"],
            measures=["residual_facts.amount", "residual_facts.n"],
            filters=[predicate] if isinstance(predicate, Filter) else [],
            where=predicate if isinstance(predicate, BoolExpr) else None,
        ),
        catalog,
        mode=cast(FederationMode, mode),
    )
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    assert Counter({int(row["id"]): int(row["n"]) for row in rows}) == Counter(expected_ids)
    assert sum(int(row["amount"]) for row in rows) == expected_total
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}residual_facts f "
        f"LEFT JOIN {backend.prefix}residual_customers c ON f.customer_id = c.id "
        f"WHERE {oracle_where}",
        {},
    )
    assert Counter(int(row[0]) for row in oracle.rows) == Counter(expected_ids)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize(
    ("predicate", "expected"),
    [
        (
            Filter(dimension="companies.id", op="eq", values=[100]),
            [("Shared", "A", 40, 3)],
        ),
        (
            Filter(dimension="companies.id", op="eq", values=[101]),
            [("Shared", "B", 20, 1), ("Other", "B", 40, 1)],
        ),
        (
            Filter(dimension="companies.id", op="is_null"),
            [(None, None, 50, 1)],
        ),
    ],
    ids=["first-company", "second-company", "unmatched-company"],
)
def test_residual_bridge_and_output_coordinates_follow_final_collision_aliases(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    predicate: Filter,
    expected: list[tuple[str | None, str | None, int, int]],
) -> None:
    from semql.federate import FederationMode

    original, engine = residual_sources
    catalog = dict(original)
    catalog["companies"] = catalog["companies"].model_copy(
        update={"required_filters": ["id"] if predicate.op != "is_null" else []}
    )
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["customers.region", "companies.region"],
            measures=["residual_facts.amount", "residual_facts.n"],
            filters=[predicate],
            aliases={"area": "customers.region", "company_area": "companies.region"},
        ),
        catalog,
        mode=cast(FederationMode, mode),
    )
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    assert Counter(
        (row["area"], row["company_area"], int(row["amount"]), int(row["n"])) for row in rows
    ) == Counter(expected)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize(
    ("predicate", "flat", "scanned_ids", "expected_ids", "oracle_where"),
    [
        (
            Filter(dimension="customers.tier", op="eq", values=["gold"]),
            True,
            [10, 13],
            [1, 1, 4],
            "c.tier = 'gold'",
        ),
        (
            Filter(dimension="customers.tier", op="eq", values=["gold"]),
            False,
            [10, 13],
            [1, 1, 4],
            "c.tier = 'gold'",
        ),
        (
            Filter(dimension="customers.tier", op="neq", values=["gold"]),
            True,
            [11],
            [2],
            "c.tier <> 'gold'",
        ),
        (
            Filter(dimension="customers.tier", op="in", values=["gold", "silver"]),
            True,
            [10, 11, 13],
            [1, 1, 2, 4],
            "c.tier IN ('gold', 'silver')",
        ),
        (
            Filter(dimension="customers.tier", op="not_in", values=["gold"]),
            False,
            [11],
            [2],
            "c.tier NOT IN ('gold')",
        ),
        (
            BoolExpr(
                op="not",
                children=[Filter(dimension="customers.tier", op="in", values=["gold"])],
            ),
            False,
            [11],
            [2],
            "NOT (c.tier IN ('gold'))",
        ),
        (
            Filter(dimension="customers.tier", op="is_null"),
            True,
            [10, 11, 12, 13],
            [3, 5],
            "c.tier IS NULL",
        ),
        (
            Filter(dimension="customers.tier", op="is_null"),
            False,
            [10, 11, 12, 13],
            [3, 5],
            "c.tier IS NULL",
        ),
        (
            BoolExpr(op="not", children=[Filter(dimension="customers.tier", op="not_null")]),
            False,
            [10, 11, 12, 13],
            [3, 5],
            "NOT (c.tier IS NOT NULL)",
        ),
        (
            BoolExpr(op="not", children=[Filter(dimension="customers.tier", op="is_null")]),
            False,
            [10, 11, 13],
            [1, 1, 2, 4],
            "NOT (c.tier IS NULL)",
        ),
        (
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="customers.tier", op="eq", values=["gold"]),
                    Filter(dimension="customers.tier", op="eq", values=["silver"]),
                ],
            ),
            False,
            [10, 11, 13],
            [1, 1, 2, 4],
            "c.tier = 'gold' OR c.tier = 'silver'",
        ),
        (
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="customers.tier", op="is_null"),
                    Filter(dimension="customers.tier", op="eq", values=["gold"]),
                ],
            ),
            False,
            [10, 11, 12, 13],
            [1, 1, 3, 4, 5],
            "c.tier IS NULL OR c.tier = 'gold'",
        ),
        (
            BoolExpr(
                op="and",
                children=[
                    Filter(dimension="customers.tier", op="is_null"),
                    Filter(dimension="customers.id", op="not_null"),
                ],
            ),
            False,
            [12],
            [3],
            "c.tier IS NULL AND c.id IS NOT NULL",
        ),
        (
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="customers.tier", op="eq", values=["gold"]),
                    Filter(dimension="residual_facts.id", op="eq", values=[3]),
                ],
            ),
            False,
            [10, 11, 12, 13],
            [1, 1, 3, 4],
            "c.tier = 'gold' OR f.id = 3",
        ),
        (
            BoolExpr(
                op="not",
                children=[
                    BoolExpr(
                        op="or",
                        children=[
                            Filter(dimension="customers.tier", op="eq", values=["gold"]),
                            Filter(dimension="residual_facts.id", op="eq", values=[3]),
                        ],
                    )
                ],
            ),
            False,
            [11],
            [2],
            "NOT (c.tier = 'gold' OR f.id = 3)",
        ),
    ],
    ids=[
        "flat-equality",
        "where-equality",
        "flat-inequality",
        "flat-membership",
        "where-not-in",
        "negated-membership",
        "flat-null",
        "where-null",
        "negated-not-null",
        "negated-null",
        "rejecting-or",
        "accepting-or",
        "rejecting-group-with-null",
        "mixed-or",
        "negated-mixed-or",
    ],
)
def test_foreign_pushdown_reduces_native_scan_without_changing_left_join_membership(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    predicate: BoolExpr | Filter,
    flat: bool,
    scanned_ids: list[int],
    expected_ids: list[int],
    oracle_where: str,
) -> None:
    from semql.federate import FederationMode

    catalog, engine = residual_sources
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["residual_facts.id"],
            measures=["residual_facts.n"],
            filters=[predicate] if flat and isinstance(predicate, Filter) else [],
            where=BoolExpr(op="and", children=[predicate, predicate]) if not flat else None,
            aliases={"member": "residual_facts.id"},
        ),
        catalog,
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    key = scanned.columns.index("id")
    assert Counter(int(row[key]) for row in scanned.rows) == Counter(scanned_ids)
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    members = Counter({int(row["member"]): int(row["n"]) for row in rows})
    # Nonmatching present rows, unmatched hosts, NULL values and duplicates
    # all distinguish retained post-join truth from ON-only filtering.
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}residual_facts f "
        f"LEFT JOIN {backend.prefix}residual_customers c ON f.customer_id = c.id "
        f"WHERE {oracle_where}",
        {},
    )
    assert members == Counter(int(row[0]) for row in oracle.rows) == Counter(expected_ids)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize(
    ("filters", "where", "required", "scanned_ids", "expected_ids", "oracle_where"),
    [
        (
            [Filter(dimension="customers.tenant", op="eq", values=[100])],
            None,
            "tenant",
            [10, 12],
            [1, 1, 3],
            "c.company_id = 100",
        ),
        (
            [
                Filter(dimension="customers.tenant", op="eq", values=[100]),
                Filter(dimension="customers.tier", op="not_null"),
            ],
            None,
            "tenant",
            [10],
            [1, 1],
            "c.company_id = 100 AND c.tier IS NOT NULL",
        ),
        (
            [Filter(dimension="customers.tenant", op="eq", values=[100])],
            BoolExpr(
                op="and",
                children=[
                    Filter(
                        dimension="customers.created_at",
                        op="gte",
                        values=["2026-01-01T12:00:00"],
                    ),
                    BoolExpr(
                        op="or",
                        children=[
                            Filter(dimension="customers.tier", op="is_null"),
                            Filter(dimension="customers.tier", op="eq", values=["gold"]),
                        ],
                    ),
                ],
            ),
            "tenant",
            [10],
            [1, 1],
            "c.company_id = 100 AND c.created_at >= '2026-01-01 12:00:00' "
            "AND (c.tier IS NULL OR c.tier = 'gold')",
        ),
        (
            [Filter(dimension="customers.tier", op="is_null")],
            Filter(dimension="customers.id", op="not_null"),
            "tier",
            [12],
            [3],
            "c.tier IS NULL AND c.id IS NOT NULL",
        ),
        (
            [Filter(dimension="customers.tenant", op="eq", values=[100])],
            Filter(dimension="customers.tier_label", op="eq", values=["gold"]),
            "tenant",
            [10, 12],
            [1, 1],
            "c.company_id = 100 "
            "AND CASE WHEN c.tier = 'gold' THEN 'gold' ELSE 'other' END = 'gold'",
        ),
    ],
    ids=[
        "tenant",
        "several-flat-filters",
        "tenant-plus-boolean-time",
        "safe-null-group",
        "safe-tenant-with-merge-only-segment",
    ],
)
def test_federation_required_flat_scope_is_enforced_by_native_owning_fragment(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    filters: list[Filter],
    where: BoolExpr | Filter | None,
    required: str,
    scanned_ids: list[int],
    expected_ids: list[int],
    oracle_where: str,
) -> None:
    from semql.federate import FederationMode

    original, engine = residual_sources
    catalog = dict(original)
    customers = catalog["customers"]
    # The fixture's company key is the tenant boundary in this catalog.
    catalog["customers"] = customers.model_copy(
        update={
            "dimensions": [
                *customers.dimensions,
                Dimension(name="tenant", sql="{c}.company_id", type="number"),
            ],
            "required_filters": [required],
            "segments": [
                *customers.segments,
                Segment(
                    name="tier_label",
                    sql="CASE WHEN {c}.tier = 'gold' THEN 'gold' ELSE 'other' END",
                ),
            ],
        }
    )
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["residual_facts.id", "customers.tenant"],
            measures=["residual_facts.n"],
            filters=filters,
            where=BoolExpr(op="and", children=[where, where]) if where is not None else None,
        ),
        catalog,
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    key = scanned.columns.index("id")
    tenant = scanned.columns.index("tenant")
    assert Counter(int(row[key]) for row in scanned.rows) == Counter(scanned_ids)
    assert {int(row[tenant]) for row in scanned.rows} == {100}
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    members = Counter({int(row["id"]): int(row["n"]) for row in rows})
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}residual_facts f "
        f"LEFT JOIN {backend.prefix}residual_customers c ON f.customer_id = c.id "
        f"WHERE {oracle_where}",
        {},
    )
    assert members == Counter(int(row[0]) for row in oracle.rows) == Counter(expected_ids)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize(
    ("filters", "where"),
    [
        ([], None),
        ([], Filter(dimension="customers.tier", op="eq", values=["gold"])),
        (
            [],
            BoolExpr(
                op="and",
                children=[
                    Filter(dimension="customers.tier", op="eq", values=["gold"]),
                    Filter(dimension="customers.id", op="not_null"),
                ],
            ),
        ),
        ([Filter(dimension="customers.tier", op="is_null")], None),
        (
            [],
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="customers.tier", op="eq", values=["gold"]),
                    Filter(dimension="residual_facts.id", op="eq", values=[3]),
                ],
            ),
        ),
        (
            [Filter(dimension="customers.tier", op="is_null")],
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="customers.id", op="not_null"),
                    Filter(dimension="residual_facts.id", op="eq", values=[3]),
                ],
            ),
        ),
        (
            [Filter(dimension="customers.tier", op="is_null")],
            BoolExpr(
                op="or",
                children=[
                    Filter(dimension="customers.tier", op="is_null"),
                    Filter(dimension="customers.tier", op="eq", values=["gold"]),
                ],
            ),
        ),
    ],
    ids=[
        "missing",
        "where-only",
        "conjunctive-where-only",
        "unsafe-flat-null",
        "mixed-or",
        "mixed-or-cannot-bless-flat-null",
        "null-accepting-or-cannot-bless-flat-null",
    ],
)
def test_federation_missing_or_unsafe_required_scope_declines_before_execution(
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    filters: list[Filter],
    where: BoolExpr | Filter | None,
) -> None:
    from semql.federate import FederationMode

    original, engine = residual_sources
    catalog = dict(original)
    catalog["customers"] = catalog["customers"].model_copy(update={"required_filters": ["tier"]})
    query = SemanticQuery(
        dimensions=["residual_facts.id", "customers.region"],
        measures=["residual_facts.n"],
        filters=filters,
        where=BoolExpr(op="and", children=[where, where]) if where is not None else None,
    )
    with pytest.raises(CompileError, match="requires a filter on 'tier'"):
        # Compilation is pure: the required-scope refusal must precede the
        # real engine's first adapter call, not a merge-time guard.
        engine.run(compile_federated_query(query, catalog, mode=cast(FederationMode, mode)))


@pytest.fixture(scope="module")
def operand_sources(
    backend: _Backend,
) -> collections.abc.Iterator[tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection]]:
    prefix = backend.prefix
    columns = (
        "id Int32, a Nullable(Bool), b Nullable(Bool), label Nullable(String)"
        if backend.dialect == Dialect.CLICKHOUSE
        else "id INTEGER, a BOOLEAN, b BOOLEAN, label VARCHAR"
    )
    suffix = " ENGINE=Memory" if backend.dialect == Dialect.CLICKHOUSE else ""
    values = (
        "(1,FALSE,TRUE,'gold'),(2,TRUE,FALSE,'g_ld'),(3,TRUE,TRUE,'Äpfel'),"
        "(4,NULL,TRUE,NULL),(5,FALSE,NULL,'_'),(6,TRUE,NULL,'äther'),"
        "(7,FALSE,FALSE,'plain')"
    )
    fact_values = "(1),(1),(2),(3),(4),(5),(6),(7),(99)"
    backend.setup(f"CREATE TABLE {prefix}operand_lookup ({columns}){suffix}")
    backend.setup(f"INSERT INTO {prefix}operand_lookup VALUES {values}")
    fact_type = "Int32" if backend.dialect == Dialect.CLICKHOUSE else "INTEGER"
    backend.setup(f"CREATE TABLE {prefix}operand_facts (id {fact_type}){suffix}")
    backend.setup(f"INSERT INTO {prefix}operand_facts VALUES {fact_values}")
    lookup = Cube(
        name="operand_lookup",
        table=f"{prefix}operand_lookup",
        alias="p",
        dialect=backend.dialect,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{p}.id", type="number"),
            Dimension(name="label", sql="{p}.label", type="string"),
            Dimension(name="eligible", sql="{p}.a AND {p}.b", type="bool"),
            Dimension(name="either", sql="{p}.a OR {p}.b", type="bool"),
            Dimension(name="same", sql="{p}.a = {p}.b", type="bool"),
            Dimension(name="inverted", sql="NOT {p}.a", type="bool"),
        ],
    )
    facts = Cube(
        name="operand_facts",
        table="operand_facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
        measures=[Measure(name="n", sql="*", agg="count")],
        joins=[Join(to=lookup.name, on="{f}.id = {p}.id", relationship="many_to_one")],
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE operand_facts (id INTEGER)")
        connection.execute(f"INSERT INTO operand_facts VALUES {fact_values}")
        # Independent original LEFT-join oracle, not a substitute source
        # adapter: foreign fragments still execute on the native backend.
        connection.execute(
            "CREATE TABLE operand_lookup (id INTEGER, a BOOLEAN, b BOOLEAN, label VARCHAR)"
        )
        connection.execute(f"INSERT INTO operand_lookup VALUES {values}")
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(Dialect.DUCKDB, DuckDBAdapter(connection))
        if backend.dialect != Dialect.DUCKDB:
            engine.register(backend.dialect, backend.adapter)
        yield {lookup.name: lookup, facts.name: facts}, engine, connection


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize(
    ("field", "op", "values", "negated", "expected_ids", "oracle_where"),
    [
        ("eligible", "eq", [False], False, [1, 2, 5, 7], "(p.a AND p.b) = FALSE"),
        ("eligible", "in", [False], False, [1, 2, 5, 7], "(p.a AND p.b) IN (FALSE)"),
        ("eligible", "is_null", [], False, [4, 6], "(p.a AND p.b) IS NULL"),
        ("eligible", "not_null", [], False, [1, 2, 3, 5, 7], "(p.a AND p.b) IS NOT NULL"),
        ("eligible", "eq", [True], True, [1, 2, 5, 7], "NOT ((p.a AND p.b) = TRUE)"),
        ("either", "eq", [False], False, [7], "(p.a OR p.b) = FALSE"),
        ("same", "eq", [False], False, [1, 2], "(p.a = p.b) = FALSE"),
        ("inverted", "eq", [False], False, [2, 3, 6], "(NOT p.a) = FALSE"),
    ],
    ids=["and-false", "and-membership", "and-null", "and-not-null", "not-and", "or", "eq", "not"],
)
def test_compound_boolean_filter_operands_preserve_native_and_federated_membership(
    backend: _Backend,
    operand_sources: tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection],
    mode: str,
    field: str,
    op: FilterOp,
    values: list[bool],
    negated: bool,
    expected_ids: list[int],
    oracle_where: str,
) -> None:
    from semql.federate import FederationMode

    catalog, engine, _connection = operand_sources
    predicate = Filter(dimension=f"operand_lookup.{field}", op=op, values=values)
    where = BoolExpr(op="not", children=[predicate]) if negated else None
    native = compile_query(
        SemanticQuery(
            dimensions=["operand_lookup.id"],
            filters=[] if negated else [predicate],
            where=where,
        ),
        {"operand_lookup": catalog["operand_lookup"]},
    )
    assert Counter(int(row["id"]) for row in backend.rows(native)) == Counter(expected_ids)
    if backend.dialect == Dialect.DUCKDB:
        return
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["operand_facts.id"],
            measures=["operand_facts.n"],
            filters=[] if negated else [predicate],
            where=where,
        ),
        catalog,
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    # IS NULL must remain merge-only; the other cases can safely reduce
    # the native source, while still excluding manufactured unmatched rows.
    scanned_ids = list(range(1, 8)) if op == "is_null" else expected_ids
    key = scanned.columns.index("id")
    assert Counter(int(row[key]) for row in scanned.rows) == Counter(scanned_ids)
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    members = Counter({int(row["id"]): int(row["n"]) for row in rows})
    expected_members = Counter(expected_ids)
    if 1 in expected_members:
        expected_members[1] += 1
    if op == "is_null":
        expected_members[99] += 1
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}operand_facts f "
        f"LEFT JOIN {backend.prefix}operand_lookup p ON f.id = p.id WHERE {oracle_where}",
        {},
    )
    assert members == Counter(int(row[0]) for row in oracle.rows) == expected_members


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize(
    ("value", "expected_ids"),
    [
        ("_", [1, 1, 2, 3, 5, 6, 7]),
        ("%", [1, 1, 2, 3, 5, 6, 7]),
        ("ä", [3, 6]),
    ],
    ids=["underscore-wildcard", "percent-wildcard", "unicode-case"],
)
def test_clickhouse_incompatible_contains_remains_merge_only_or_declines_required_scope(
    backend: _Backend,
    operand_sources: tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection],
    mode: str,
    required: bool,
    value: str,
    expected_ids: list[int],
) -> None:
    from semql.autoplan import autoplan
    from semql.federate import FederationMode

    if backend.dialect != Dialect.CLICKHOUSE:
        pytest.skip("literal source contains differs from ILIKE on ClickHouse")
    original, engine, connection = operand_sources
    catalog = dict(original)
    catalog["operand_lookup"] = catalog["operand_lookup"].model_copy(
        update={"required_filters": ["label"] if required else []}
    )
    query = SemanticQuery(
        dimensions=["operand_facts.id"],
        measures=["operand_facts.n"],
        filters=[Filter(dimension="operand_lookup.label", op="contains", values=[value])],
    )
    assert autoplan(query, catalog).query is query
    if required:
        with pytest.raises(CompileError, match="requires a filter on 'label'"):
            engine.run(compile_federated_query(query, catalog, mode=cast(FederationMode, mode)))
        return
    plan = compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    key = scanned.columns.index("id")
    assert Counter(int(row[key]) for row in scanned.rows) == Counter(range(1, 8))
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    oracle = connection.execute(
        "SELECT f.id FROM operand_facts f LEFT JOIN operand_lookup p ON f.id = p.id "
        "WHERE p.label ILIKE $pattern",
        {"pattern": "%" + value + "%"},
    ).fetchall()
    assert (
        Counter({int(row["id"]): int(row["n"]) for row in rows})
        == Counter(int(row[0]) for row in oracle)
        == Counter(expected_ids)
    )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("shape", ["not", "or", "null-conjunction", "independent-safe-scope"])
def test_clickhouse_incompatible_clause_cannot_license_null_accepting_pushdown(
    backend: _Backend,
    operand_sources: tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection],
    mode: str,
    shape: str,
) -> None:
    from semql.federate import FederationMode

    if backend.dialect != Dialect.CLICKHOUSE:
        pytest.skip("literal source contains differs from ILIKE on ClickHouse")
    catalog, engine, connection = operand_sources
    contains = Filter(dimension="operand_lookup.label", op="contains", values=["_"])
    if shape == "not":
        predicate = BoolExpr(op="not", children=[contains])
        oracle_where = "NOT (p.label ILIKE '%_%')"
        expected_ids: list[int] = []
    elif shape == "or":
        predicate = BoolExpr(
            op="or",
            children=[contains, Filter(dimension="operand_lookup.id", op="is_null")],
        )
        oracle_where = "p.label ILIKE '%_%' OR p.id IS NULL"
        expected_ids = [1, 1, 2, 3, 5, 6, 7, 99]
    elif shape == "null-conjunction":
        predicate = BoolExpr(
            op="and",
            children=[contains, Filter(dimension="operand_lookup.label", op="is_null")],
        )
        oracle_where = "p.label ILIKE '%_%' AND p.label IS NULL"
        expected_ids = []
    else:
        predicate = BoolExpr(
            op="and",
            children=[contains, Filter(dimension="operand_lookup.id", op="eq", values=[1])],
        )
        oracle_where = "p.label ILIKE '%_%' AND p.id = 1"
        expected_ids = [1, 1]
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["operand_facts.id"],
            measures=["operand_facts.n"],
            where=predicate,
        ),
        catalog,
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    key = scanned.columns.index("id")
    scanned_ids = [1] if shape == "independent-safe-scope" else list(range(1, 8))
    assert Counter(int(row[key]) for row in scanned.rows) == Counter(scanned_ids)
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    oracle = connection.execute(
        "SELECT f.id FROM operand_facts f LEFT JOIN operand_lookup p ON f.id = p.id "
        f"WHERE {oracle_where}"
    ).fetchall()
    assert (
        Counter({int(row["id"]): int(row["n"]) for row in rows})
        == Counter(int(row[0]) for row in oracle)
        == Counter(expected_ids)
    )


@pytest.fixture(scope="module")
def exact_integer_sources(
    backend: _Backend,
) -> collections.abc.Iterator[tuple[dict[str, Cube], Engine]]:
    if backend.dialect != Dialect.CLICKHOUSE:
        pytest.skip("native ClickHouse Int64/UInt64 parameter precision")
    prefix = backend.prefix
    backend.setup(
        f"CREATE TABLE {prefix}integer_lookup "
        "(id Int32, signed_id Int64, unsigned_id UInt64) ENGINE=Memory"
    )
    backend.setup(
        f"INSERT INTO {prefix}integer_lookup VALUES "
        "(1,9007199254740992,9007199254740992),"
        "(2,9007199254740993,9007199254740993),"
        "(3,-9007199254740993,18446744073709551614),"
        "(4,-9007199254740992,18446744073709551615),"
        "(5,9223372036854775807,9223372036854775808)"
    )
    fact_values = "(1),(1),(2),(3),(4),(5),(99)"
    backend.setup(f"CREATE TABLE {prefix}integer_facts (id Int32) ENGINE=Memory")
    backend.setup(f"INSERT INTO {prefix}integer_facts VALUES {fact_values}")
    lookup = Cube(
        name="integer_lookup",
        table=f"{prefix}integer_lookup",
        alias="p",
        dialect=backend.dialect,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{p}.id", type="number"),
            Dimension(name="signed_id", sql="{p}.signed_id", type="number"),
            Dimension(name="unsigned_id", sql="{p}.unsigned_id", type="number"),
        ],
    )
    facts = Cube(
        name="integer_facts",
        table="integer_facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
        measures=[Measure(name="n", sql="*", agg="count")],
        joins=[Join(to=lookup.name, on="{f}.id = {p}.id", relationship="many_to_one")],
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE integer_facts (id INTEGER)")
        connection.execute(f"INSERT INTO integer_facts VALUES {fact_values}")
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(Dialect.DUCKDB, DuckDBAdapter(connection))
        engine.register(backend.dialect, backend.adapter)
        yield {lookup.name: lookup, facts.name: facts}, engine


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize(
    ("field", "op", "values", "expected_ids", "oracle_where"),
    [
        (
            "signed_id",
            "neq",
            [9007199254740993],
            [1, 3, 4, 5],
            "p.signed_id <> 9007199254740993",
        ),
        (
            "signed_id",
            "eq",
            [9007199254740993],
            [2],
            "p.signed_id = 9007199254740993",
        ),
        (
            "signed_id",
            "eq",
            [DecimalLiteral(value="9007199254740993")],
            [2],
            "p.signed_id = 9007199254740993",
        ),
        (
            "signed_id",
            "neq",
            [-9007199254740993],
            [1, 2, 4, 5],
            "p.signed_id <> -9007199254740993",
        ),
        (
            "unsigned_id",
            "eq",
            [18446744073709551615],
            [4],
            "p.unsigned_id = 18446744073709551615",
        ),
        (
            "unsigned_id",
            "not_in",
            [18446744073709551614, 18446744073709551615],
            [1, 2, 5],
            "p.unsigned_id NOT IN (18446744073709551614,18446744073709551615)",
        ),
        (
            "unsigned_id",
            "eq",
            [9223372036854775808],
            [5],
            "p.unsigned_id = 9223372036854775808",
        ),
    ],
    ids=[
        "signed-inequality",
        "signed-tenant-equality",
        "integral-decimal-tenant",
        "negative-inequality",
        "unsigned-tenant-equality",
        "unsigned-membership",
        "unsigned-high-bit-tenant",
    ],
)
def test_clickhouse_exact_integer_filter_bindings_preserve_scope_and_final_bag(
    backend: _Backend,
    exact_integer_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    required: bool,
    field: str,
    op: FilterOp,
    values: list[int | DecimalLiteral],
    expected_ids: list[int],
    oracle_where: str,
) -> None:
    from semql.federate import FederationMode

    original, engine = exact_integer_sources
    catalog = dict(original)
    catalog["integer_lookup"] = catalog["integer_lookup"].model_copy(
        update={"required_filters": [field] if required else []}
    )
    predicate = Filter(dimension=f"integer_lookup.{field}", op=op, values=values)
    native = compile_query(
        SemanticQuery(dimensions=["integer_lookup.id"], filters=[predicate]),
        {"integer_lookup": catalog["integer_lookup"]},
    )
    assert Counter(int(row["id"]) for row in backend.rows(native)) == Counter(expected_ids)
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["integer_facts.id"],
            measures=["integer_facts.n"],
            filters=[predicate],
        ),
        catalog,
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    key = scanned.columns.index("id")
    assert Counter(int(row[key]) for row in scanned.rows) == Counter(expected_ids)
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    expected_members = Counter(expected_ids)
    if 1 in expected_members:
        expected_members[1] += 1
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}integer_facts f "
        f"LEFT JOIN {backend.prefix}integer_lookup p ON f.id = p.id WHERE {oracle_where}",
        {},
    )
    assert (
        Counter({int(row["id"]): int(row["n"]) for row in rows})
        == Counter(int(row[0]) for row in oracle.rows)
        == expected_members
    )


class _CustomNumericClickHouse(ClickHouseDialect):
    def __init__(self, kind: str) -> None:
        self.kind = kind

    def placeholder(self, name: str, dim_type: str) -> exp.Placeholder:
        if dim_type == "number":
            return exp.Placeholder(this=name, kind=self.kind)
        return super().placeholder(name, dim_type)


def test_clickhouse_custom_exact_decimal_codec_preserves_native_binding_and_rows(
    backend: _Backend, exact_integer_sources: tuple[dict[str, Cube], Engine]
) -> None:
    original, _engine = exact_integer_sources
    native = compile_query(
        SemanticQuery(
            dimensions=["integer_lookup.id"],
            filters=[
                Filter(dimension="integer_lookup.signed_id", op="eq", values=[9007199254740993])
            ],
        ),
        {"integer_lookup": original["integer_lookup"]},
        dialects={Dialect.CLICKHOUSE: _CustomNumericClickHouse("Decimal(38, 0)")},
    )
    assert native.binding_requirements is not None
    (binding,) = native.binding_requirements
    assert binding.driver_type is not None
    assert exp.DataType.build(binding.driver_type, dialect="clickhouse") == exp.DataType.build(
        "Decimal(38, 0)", dialect="clickhouse"
    )
    assert Counter(int(row["id"]) for row in backend.rows(native)) == Counter([2])


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("kind", ["Decimal(38, 0)", "Float32"])
def test_clickhouse_custom_numeric_codec_stays_host_owned_and_unknown_pushdown_refuses_scope(
    backend: _Backend,
    exact_integer_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    required: bool,
    kind: str,
) -> None:
    from semql.autoplan import autoplan
    from semql.federate import FederationMode

    original, engine = exact_integer_sources
    catalog = dict(original)
    catalog["integer_lookup"] = catalog["integer_lookup"].model_copy(
        update={"required_filters": ["signed_id"] if required else []}
    )
    dialects: dict[Dialect, DialectStrategy] = {Dialect.CLICKHOUSE: _CustomNumericClickHouse(kind)}
    predicate = Filter(dimension="integer_lookup.signed_id", op="eq", values=[9007199254740993])
    query = SemanticQuery(
        dimensions=["integer_facts.id"],
        measures=["integer_facts.n"],
        filters=[predicate],
    )
    assert autoplan(query, catalog, dialects=dialects).query is query
    if required:
        with pytest.raises(CompileError, match="requires a filter on 'signed_id'"):
            engine.run(
                compile_federated_query(
                    query, catalog, dialects=dialects, mode=cast(FederationMode, mode)
                )
            )
        return
    plan = compile_federated_query(
        query, catalog, dialects=dialects, mode=cast(FederationMode, mode)
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    key = scanned.columns.index("id")
    assert Counter(int(row[key]) for row in scanned.rows) == Counter(range(1, 6))
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}integer_facts f "
        f"LEFT JOIN {backend.prefix}integer_lookup p ON f.id = p.id "
        "WHERE p.signed_id = 9007199254740993",
        {},
    )
    assert (
        Counter({int(row["id"]): int(row["n"]) for row in rows})
        == Counter(int(row[0]) for row in oracle.rows)
        == Counter([2])
    )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("required", [False, True])
def test_clickhouse_fractional_exact_decimal_remains_merge_only_or_declines_required_scope(
    backend: _Backend,
    exact_integer_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    required: bool,
) -> None:
    from semql.autoplan import autoplan
    from semql.federate import FederationMode

    original, engine = exact_integer_sources
    catalog = dict(original)
    catalog["integer_lookup"] = catalog["integer_lookup"].model_copy(
        update={"required_filters": ["signed_id"] if required else []}
    )
    query = SemanticQuery(
        dimensions=["integer_facts.id"],
        measures=["integer_facts.n"],
        filters=[
            Filter(
                dimension="integer_lookup.signed_id",
                op="neq",
                values=[DecimalLiteral(value="9007199254740992.1")],
            )
        ],
    )
    assert autoplan(query, catalog).query is query
    if required:
        with pytest.raises(CompileError, match="requires a filter on 'signed_id'"):
            engine.run(compile_federated_query(query, catalog, mode=cast(FederationMode, mode)))
        return
    plan = compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    key = scanned.columns.index("id")
    assert Counter(int(row[key]) for row in scanned.rows) == Counter(range(1, 6))
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}integer_facts f "
        f"LEFT JOIN {backend.prefix}integer_lookup p ON f.id = p.id "
        "WHERE toDecimal128(p.signed_id, 1) <> toDecimal128('9007199254740992.1', 1)",
        {},
    )
    assert (
        Counter({int(row["id"]): int(row["n"]) for row in rows})
        == Counter(int(row[0]) for row in oracle.rows)
        == Counter([1, 1, 2, 3, 4, 5])
    )


@pytest.mark.parametrize("value", [-(1 << 255) - 1, 1 << 256])
def test_clickhouse_out_of_range_integer_filter_declines_before_execution(
    exact_integer_sources: tuple[dict[str, Cube], Engine], value: int
) -> None:
    catalog, engine = exact_integer_sources
    query = SemanticQuery(
        dimensions=["integer_facts.id"],
        measures=["integer_facts.n"],
        filters=[Filter(dimension="integer_lookup.signed_id", op="eq", values=[value])],
    )
    with pytest.raises(CompileError, match="exact Int256/UInt256 parameter range"):
        engine.run(compile_federated_query(query, catalog))


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_residual_projection_does_not_waive_a_missing_required_filter(
    residual_sources: tuple[dict[str, Cube], Engine], mode: str
) -> None:
    from semql.federate import FederationMode

    original, _engine = residual_sources
    catalog = dict(original)
    catalog["customers"] = catalog["customers"].model_copy(update={"required_filters": ["tier"]})
    with pytest.raises(CompileError, match="requires a filter on 'tier'"):
        compile_federated_query(
            SemanticQuery(
                dimensions=["customers.region"],
                measures=["residual_facts.amount"],
            ),
            catalog,
            viewer=AuthContext(viewer_id="reader", roles=["reader"]),
            mode=cast(FederationMode, mode),
        )


@pytest.fixture(scope="module")
def physical_residual_sources(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
) -> tuple[dict[str, Cube], Engine]:
    from semql.model import TimePartition, TimePartitionedSource

    original, engine = residual_sources
    sources: list[TimePartitionedSource] = []
    for name, column_prefix, values in (
        (
            "archive",
            "a",
            "(11,101,'Shared','silver','2025-12-31 23:59:59','acme','reader',1),"
            "(16,100,'Hidden','gold','2025-12-30 12:00:00','other','reader',1)",
        ),
        (
            "current",
            "b",
            "(10,100,'Shared','gold','2026-01-01 12:00:00','acme','reader',1),"
            "(12,100,'Shared',NULL,'2026-01-10 12:00:00','acme','blocked',1),"
            "(13,101,'Other','gold','2026-01-20 12:00:00','acme','reader',0),"
            "(15,100,'Hidden','gold','2026-01-15 12:00:00','other','reader',1)",
        ),
    ):
        table = f"{backend.prefix}residual_{name}"
        logical_names = (
            "id",
            "company_id",
            "region",
            "tier",
            "created_at",
            "tenant",
            "owner",
            "active",
        )
        renames = {logical: f"{column_prefix}_{logical}" for logical in logical_names}
        if backend.dialect == Dialect.CLICKHOUSE:
            types = (
                "Int32",
                "Int32",
                "String",
                "Nullable(String)",
                "DateTime",
                "String",
                "String",
                "Int32",
            )
            suffix = " ENGINE=Memory"
        else:
            types = (
                "INTEGER",
                "INTEGER",
                "VARCHAR",
                "VARCHAR",
                "TIMESTAMP",
                "VARCHAR",
                "VARCHAR",
                "INTEGER",
            )
            suffix = ""
        columns = ", ".join(
            f"{renames[logical]} {kind}" for logical, kind in zip(logical_names, types, strict=True)
        )
        backend.setup(f"CREATE TABLE {table} ({columns}){suffix}")
        backend.setup(f"INSERT INTO {table} VALUES {values}")
        sources.append(
            TimePartitionedSource(
                name=name,
                table=table,
                range_start=None if name == "archive" else "2026-01-01",
                range_end="2026-01-01" if name == "archive" else None,
                column_renames=renames,
            )
        )
    catalog = dict(original)
    customers = catalog["customers"]
    catalog["customers"] = customers.model_copy(
        update={
            "table": "",
            "source": None,
            "physical_sources": sources,
            "time_partition": TimePartition(time_dimension="created_at"),
            "tenancy": "discriminator",
            "tenancy_columns": ["tenant"],
            "scope": "owned",
            "security_sql": "{c}.active = 1",
            "dimensions": [
                *customers.dimensions,
                Dimension(name="tenant", sql="{c}.tenant", type="string"),
                Dimension(name="owner", sql="{c}.owner", type="string"),
                Dimension(name="active", sql="{c}.active", type="number"),
            ],
        }
    )
    return catalog, engine


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize(
    ("predicate", "unbounded_ids", "bounded_ids", "oracle_where"),
    [
        (
            Filter(dimension="customers.tier", op="eq", values=["gold"]),
            [1, 1],
            [1, 1],
            "c.tier = 'gold'",
        ),
        (
            Filter(dimension="customers.tier", op="is_null"),
            [3, 4, 5],
            [2, 3, 4, 5],
            "c.tier IS NULL",
        ),
        (
            Filter(
                dimension="customers.created_at",
                op="gte",
                values=["2026-01-01T12:00:00"],
            ),
            [1, 1],
            [1, 1],
            "c.created_at >= '2026-01-01 12:00:00'",
        ),
        (
            Filter(dimension="customers.created_at", op="is_null"),
            [3, 4, 5],
            [2, 3, 4, 5],
            "c.created_at IS NULL",
        ),
    ],
    ids=["masked-equality", "masked-null", "temporal-cutpoint", "temporal-null"],
)
def test_physical_sources_keep_residual_computations_above_mapped_authorized_scans(
    backend: _Backend,
    physical_residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    bounded: bool,
    predicate: Filter,
    unbounded_ids: list[int],
    bounded_ids: list[int],
    oracle_where: str,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    catalog, engine = physical_residual_sources

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{c}.owner = {ctx.viewer_id}", ctx_keys=["ctx.viewer_id"])

    query = SemanticQuery(
        dimensions=["residual_facts.id", "customers.tier"],
        measures=["residual_facts.amount", "residual_facts.n"],
        filters=[predicate],
        time_dimension=(
            TimeWindow(
                dimension="customers.created_at",
                granularity="day",
                range=("2026-01-01", "2026-02-01"),
            )
            if bounded
            else None
        ),
    )
    plan = compile_federated_query(
        query,
        catalog,
        viewer=AuthContext(viewer_id="reader", tenant="acme", roles=["reader"]),
        scope_fns={"owned": owned},
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    assert set(foreign.physical_sources_hit) == ({"current"} if bounded else {"archive", "current"})
    artifact = backend.adapter.execute(foreign.sql, foreign.params)
    id_index = artifact.columns.index("id")
    # NULL-rejecting predicates narrow the scan; NULL-accepting predicates
    # retain existing matches so filtering cannot manufacture qualifying rows.
    source_ids = {10, 11} if not bounded and predicate.op == "is_null" else {10}
    assert {int(row[id_index]) for row in artifact.rows} == source_ids
    assert all(value not in ("gold", "silver") for row in artifact.rows for value in row)
    assert all(row[artifact.columns.index("tier")] is None for row in artifact.rows)
    assert "gold" not in foreign.sql
    result = engine.run(FederatedPlan.model_validate(plan.model_dump()))
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    expected_ids = bounded_ids if bounded else unbounded_ids
    assert Counter({int(row["id"]): int(row["n"]) for row in rows}) == Counter(expected_ids)
    amounts = {1: 5, 2: 20, 3: 30, 4: 40, 5: 50}
    assert sum(int(row["amount"]) for row in rows) == sum(
        amounts[member] for member in expected_ids
    )
    assert all(row["tier"] is None for row in rows)
    # Independent SQL uses only original physical names. The owning time
    # window and authorization constrain the right source before LEFT JOIN;
    # the request residual remains WHERE after null extension.
    arms: list[str] = []
    for name, column_prefix in (("archive", "a"), ("current", "b")):
        time = f"{column_prefix}_created_at"
        arms.append(
            f"SELECT {column_prefix}_id AS id, {column_prefix}_tier AS tier, "
            f"{time} AS created_at FROM {backend.prefix}residual_{name} "
            f"WHERE {column_prefix}_tenant = 'acme' "
            f"AND {column_prefix}_owner = 'reader' AND {column_prefix}_active = 1"
            + (
                f" AND {time} >= '2026-01-01 00:00:00' AND {time} < '2026-02-01 00:00:00'"
                if bounded
                else ""
            )
        )
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}residual_facts f LEFT JOIN ("
        + " UNION ALL ".join(arms)
        + f") c ON f.customer_id = c.id WHERE {oracle_where}",
        {},
    )
    assert Counter(int(row[0]) for row in oracle.rows) == Counter(expected_ids)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("field", ["tier", "created_at"])
def test_fully_pruned_foreign_sources_preserve_schema_and_unmatched_rows(
    backend: _Backend,
    physical_residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    field: str,
) -> None:
    from semql.federate import FederationMode

    original, engine = physical_residual_sources
    catalog = dict(original)
    customers = catalog["customers"]
    catalog["customers"] = customers.model_copy(
        update={
            "physical_sources": [
                source.model_copy(
                    update={
                        "range_start": "2025-01-01" if source.name == "archive" else "2026-01-01",
                        "range_end": "2026-01-01" if source.name == "archive" else "2027-01-01",
                    }
                )
                for source in customers.physical_sources
            ],
        }
    )

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{c}.owner = {ctx.viewer_id}", ctx_keys=["ctx.viewer_id"])

    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["residual_facts.id", "customers.tier"],
            measures=["residual_facts.amount", "residual_facts.n"],
            filters=[Filter(dimension=f"customers.{field}", op="is_null")],
            time_dimension=TimeWindow(
                dimension="customers.created_at",
                granularity="day",
                range=("2028-01-01", "2028-02-01"),
            ),
        ),
        catalog,
        viewer=AuthContext(viewer_id="reader", tenant="acme", roles=["reader"]),
        scope_fns={"owned": owned},
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    assert foreign.physical_sources_hit == ()
    assert backend.adapter.execute(foreign.sql, foreign.params).rows == []
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    assert Counter({int(row["id"]): int(row["n"]) for row in rows}) == Counter([1, 1, 2, 3, 4, 5])
    assert sum(int(row["amount"]) for row in rows) == 150
    assert all(row["tier"] is None for row in rows)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("outside_sources", [False, True])
@pytest.mark.parametrize("foreign_alias", ["r", "c"])
@pytest.mark.parametrize("declaration", ["segment", "filter", "computed", "hidden-segment"])
def test_physical_discovery_recognizes_inactive_foreign_catalog_only_for_parsing(
    backend: _Backend,
    physical_residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    outside_sources: bool,
    foreign_alias: str,
    declaration: str,
) -> None:
    from semql.federate import FederationMode

    original, engine = physical_residual_sources
    catalog = dict(original)
    customers = catalog["customers"]
    unused_sql = "{c}.active >= {rates}.required_priority + COALESCE({ctx.unused}, 0)"
    changes: dict[str, Any]
    if declaration in ("segment", "hidden-segment"):
        changes = {"segments": [Segment(name="unused", sql=unused_sql)]}
    elif declaration == "filter":
        changes = {
            "measures": [
                *customers.measures,
                Measure(name="unused", sql="{c}.id", agg="sum", filter=unused_sql),
            ]
        }
    else:
        changes = {
            "dimensions": [
                *customers.dimensions,
                Dimension(name="unused", sql=unused_sql, type="bool"),
            ]
        }
    catalog["customers"] = customers.model_copy(update=changes)
    # Deliberately no backing table/foreign input column exists. Visibility
    # permits discovery only, never a new emitted dependency or authorization.
    catalog["rates"] = Cube(
        name="rates",
        alias=foreign_alias,
        dialect=Dialect.DUCKDB,
        table="rates_must_not_be_scanned",
        required_roles=["admin"] if declaration == "hidden-segment" else [],
        dimensions=[
            Dimension(name="required_priority", sql="{rates}.required_priority", type="number")
        ],
    )

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{c}.owner = {ctx.viewer_id}", ctx_keys=["ctx.viewer_id"])

    query = SemanticQuery(
        dimensions=["residual_facts.id", "customers.region"],
        measures=["residual_facts.amount", "residual_facts.n"],
        time_dimension=(
            TimeWindow(
                dimension="customers.created_at",
                granularity="day",
                range=("2028-01-01", "2028-02-01"),
            )
            if outside_sources
            else None
        ),
    )
    if outside_sources:
        catalog["customers"] = catalog["customers"].model_copy(
            update={
                "physical_sources": [
                    source.model_copy(update={"range_end": "2027-01-01"})
                    if source.name == "current"
                    else source
                    for source in customers.physical_sources
                ]
            }
        )
    viewer = AuthContext(viewer_id="reader", tenant="acme", roles=["reader"])
    native = compile_query(
        SemanticQuery(
            dimensions=["customers.id", "customers.region"],
            time_dimension=query.time_dimension,
        ),
        catalog,
        viewer=viewer,
        scope_fns={"owned": owned},
    )
    assert Counter(tuple(row.values()) for row in backend.rows(native)) == Counter(
        [] if outside_sources else [(10, "Shared"), (11, "Shared")]
    )
    plan = compile_federated_query(
        query,
        catalog,
        viewer=viewer,
        scope_fns={"owned": owned},
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    assert foreign.physical_sources_hit == (() if outside_sources else ("archive", "current"))
    for artifact in (native, *plan.fragments):
        assert "rates" not in artifact.touched_cube_names
        assert "required_priority" not in artifact.sql
        assert "rates_must_not_be_scanned" not in artifact.sql
        assert "ctx.unused" not in artifact.sql
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    key = scanned.columns.index("id")
    assert Counter(int(row[key]) for row in scanned.rows) == Counter(
        [] if outside_sources else [10, 11]
    )
    result = engine.run(plan)
    rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    columns = ["id", "region", *(["created_at_day"] if outside_sources else []), "amount", "n"]
    assert result.columns == columns
    expected = (
        [
            (1, None, None, 10, 2),
            (2, None, None, 20, 1),
            (3, None, None, 30, 1),
            (4, None, None, 40, 1),
            (5, None, None, 50, 1),
        ]
        if outside_sources
        else [
            (1, "Shared", 10, 2),
            (2, "Shared", 20, 1),
            (3, None, 30, 1),
            (4, None, 40, 1),
            (5, None, 50, 1),
        ]
    )
    assert Counter(tuple(row[column] for column in columns) for row in rows) == Counter(expected)
    assert sum(row["amount"] for row in rows) == 150
    # Oracle reads the original mapped columns and explicitly owns its
    # authorization/window placement; it does not reuse compiler fragments.
    arms = [
        f"SELECT {prefix}_id AS id, {prefix}_region AS region "
        f"FROM {backend.prefix}residual_{name} "
        f"WHERE {prefix}_tenant = 'acme' AND {prefix}_owner = 'reader' "
        f"AND {prefix}_active = 1"
        + (
            f" AND {prefix}_created_at >= '2028-01-01' AND {prefix}_created_at < '2028-02-01'"
            if outside_sources
            else ""
        )
        for name, prefix in (("archive", "a"), ("current", "b"))
    ]
    oracle = backend.adapter.execute(
        "SELECT f.id, c.region, SUM(f.amount), COUNT(*) "
        f"FROM {backend.prefix}residual_facts f LEFT JOIN ("
        + " UNION ALL ".join(arms)
        + ") c ON f.customer_id = c.id GROUP BY f.id, c.region",
        {},
    )
    assert Counter((row[0], row[1], row[-2], row[-1]) for row in expected) == Counter(oracle.rows)


@pytest.mark.parametrize("mode", ["native", "distributive", "raw_rows"])
@pytest.mark.parametrize("axis", ["other-cube", "other-axis", "routing"])
def test_physical_windows_prune_only_their_own_routing_axis(
    backend: _Backend,
    physical_residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    axis: str,
) -> None:
    from semql.federate import FederationMode

    original, engine = physical_residual_sources
    catalog = dict(original)
    facts = catalog["residual_facts"]
    catalog["residual_facts"] = facts.model_copy(
        update={
            "time_dimensions": [
                TimeDimension(
                    name="placed_at",
                    sql="CASE WHEN {f}.id IN (1, 2) THEN CAST('2026-01-15' AS TIMESTAMP) "
                    "ELSE CAST('2026-02-01' AS TIMESTAMP) END",
                )
            ]
        }
    )
    customers = catalog["customers"]
    catalog["customers"] = customers.model_copy(
        update={
            "time_dimensions": [
                *customers.time_dimensions,
                TimeDimension(name="renewed_at", sql="{c}.created_at + INTERVAL '1 year'"),
            ]
        }
    )

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{c}.owner = {ctx.viewer_id}", ctx_keys=["ctx.viewer_id"])

    time_ref, window = {
        "other-cube": ("residual_facts.placed_at", ("2026-01-01", "2026-02-01")),
        "other-axis": ("customers.renewed_at", ("2026-12-01", "2027-01-01")),
        "routing": ("customers.created_at", ("2026-01-01", "2026-02-01")),
    }[axis]
    query = SemanticQuery(
        dimensions=["residual_facts.id", "customers.region"],
        measures=["residual_facts.amount", "residual_facts.n"],
        filters=[Filter(dimension="customers.region", op="eq", values=["Shared"])],
        time_dimension=TimeWindow(dimension=time_ref, granularity="day", range=window),
    )
    viewer = AuthContext(viewer_id="reader", tenant="acme", roles=["reader"])
    view_rows: list[dict[str, Any]] | None = None
    if mode == "native":
        catalog["residual_facts"] = catalog["residual_facts"].model_copy(
            update={"table": f"{backend.prefix}residual_facts", "dialect": backend.dialect}
        )
        compiled = compile_query(
            query, catalog, group_by_alias=False, viewer=viewer, scope_fns={"owned": owned}
        )
        hits = compiled.physical_sources_hit
        rows = backend.rows(compiled)
        columns = compiled.columns
        assert query.time_dimension is not None
        view_query = query.model_copy(
            update={
                "time_dimension": query.time_dimension.model_copy(
                    update={"dimension": "calendar.selected"}
                )
            }
        )
        views = {"calendar": View(name="calendar", fields={"selected": time_ref})}
        through_view = compile_query(
            view_query,
            catalog,
            views=views,
            group_by_alias=False,
            viewer=viewer,
            scope_fns={"owned": owned},
        )
        assert through_view.physical_sources_hit == hits
        assert through_view.columns == ["id", "region", "selected_day", "amount", "n"]
        view_rows = backend.rows(through_view)
        view_plan = to_logical_plan(view_query, catalog, views=views)
        roundtrip = compile_plan(
            view_plan, catalog, group_by_alias=False, viewer=viewer, scope_fns={"owned": owned}
        )
        assert roundtrip.columns == through_view.columns
        assert roundtrip.physical_sources_hit == through_view.physical_sources_hit
        assert Counter(tuple(row.values()) for row in backend.rows(roundtrip)) == Counter(
            tuple(row.values()) for row in view_rows
        )
        for artifact in (through_view, roundtrip):
            assert {
                node.catalog_ref for node in artifact.analysis.nodes if node.kind == "time"
            } == {time_ref}
            assert {
                binding.reference
                for binding in artifact.analysis.binding_dependencies
                if binding.kind == "time_range"
            } == {time_ref}
    else:
        plan = compile_federated_query(
            query,
            catalog,
            mode=cast(FederationMode, mode),
            viewer=viewer,
            scope_fns={"owned": owned},
        )
        foreign = next(
            fragment for fragment in plan.fragments if fragment.dialect == backend.dialect
        )
        hits = foreign.physical_sources_hit
        result = engine.run(plan)
        rows = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
        columns = result.columns
    assert hits == (("current",) if axis == "routing" else ("archive", "current"))
    bucket = time_ref.split(".")[1] + "_day"
    assert columns == ["id", "region", bucket, "amount", "n"]
    expected = {
        "other-cube": [(1, "Shared", "2026-01-15", 10, 2), (2, "Shared", "2026-01-15", 20, 1)],
        "other-axis": [(2, "Shared", "2026-12-31", 20, 1)],
        "routing": [(1, "Shared", "2026-01-01", 10, 2)],
    }[axis]
    assert Counter(
        (int(row["id"]), row["region"], str(row[bucket])[:10], int(row["amount"]), int(row["n"]))
        for row in rows
    ) == Counter(expected)
    assert sum(int(row["amount"]) for row in rows) == sum(row[-2] for row in expected)
    if view_rows is not None:
        assert Counter(
            (
                int(row["id"]),
                row["region"],
                str(row["selected_day"])[:10],
                int(row["amount"]),
                int(row["n"]),
            )
            for row in view_rows
        ) == Counter(expected)
    # Independent complete bag from physical columns, with original scopes.
    time_predicate = {
        "other-cube": "f.id IN (1, 2)",
        "other-axis": "c.created_at >= '2025-12-01' AND c.created_at < '2026-01-01'",
        "routing": "c.created_at >= '2026-01-01' AND c.created_at < '2026-02-01'",
    }[axis]
    arms = [
        f"SELECT {prefix}_id AS id, {prefix}_region AS region, "
        f"{prefix}_created_at AS created_at FROM {backend.prefix}residual_{name} "
        f"WHERE {prefix}_tenant = 'acme' AND {prefix}_owner = 'reader' AND {prefix}_active = 1"
        for name, prefix in (("archive", "a"), ("current", "b"))
    ]
    oracle = backend.adapter.execute(
        "SELECT f.id, c.region, SUM(f.amount), COUNT(*) "
        f"FROM {backend.prefix}residual_facts f LEFT JOIN ("
        + " UNION ALL ".join(arms)
        + f") c ON f.customer_id = c.id WHERE c.region = 'Shared' AND ({time_predicate}) "
        "GROUP BY f.id, c.region",
        {},
    )
    assert Counter((row[0], row[1], row[-2], row[-1]) for row in expected) == Counter(oracle.rows)


@pytest.mark.parametrize("through_view", [False, True])
@pytest.mark.parametrize(
    ("case", "expected_sources", "current_total", "prior_total"),
    [
        ("explicit", ("archive", "current"), 10, 11),
        ("previous_period", ("archive", "current"), 10, 11),
        ("current-empty", ("archive",), None, 11),
        ("prior-empty", ("current",), 10, None),
        ("both-empty", (), None, None),
    ],
)
def test_native_partition_comparison_preserves_each_period_and_canonical_view_identity(
    backend: _Backend,
    physical_residual_sources: tuple[dict[str, Cube], Engine],
    through_view: bool,
    case: str,
    expected_sources: tuple[str, ...],
    current_total: int | None,
    prior_total: int | None,
) -> None:
    original, _engine = physical_residual_sources
    customers = original["customers"]
    customers = customers.model_copy(
        update={
            "measures": [
                Measure(name="total", sql="{c}.id", agg="sum"),
                Measure(name="n", sql="*", agg="count"),
            ],
            "physical_sources": [
                source.model_copy(
                    update={
                        "range_start": "2025-01-01" if source.name == "archive" else "2026-01-01",
                        "range_end": "2026-01-01" if source.name == "archive" else "2027-01-01",
                    }
                )
                for source in customers.physical_sources
            ],
        }
    )
    catalog = {"customers": customers}
    views = {"calendar": View(name="calendar", fields={"selected": "customers.created_at"})}
    current = (
        ("2028-01-01", "2028-02-01")
        if case in ("current-empty", "both-empty")
        else ("2026-01-01", "2026-02-01")
    )
    prior = (
        ("2029-01-01", "2029-02-01")
        if case in ("prior-empty", "both-empty")
        else ("2025-12-01", "2026-01-01")
    )
    query = SemanticQuery(
        dimensions=["customers.region"],
        measures=["customers.total", "customers.n"],
        time_dimension=TimeWindow(
            dimension="calendar.selected" if through_view else "customers.created_at",
            range=current,
        ),
        compare=(
            CompareWindow(mode="previous_period")
            if case == "previous_period"
            else CompareWindow(mode="explicit", range=prior)
        ),
    )
    viewer = AuthContext(viewer_id="reader", tenant="acme", roles=["reader"])

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{c}.owner = {ctx.viewer_id}", ctx_keys=["ctx.viewer_id"])

    logical = to_logical_plan(query, catalog, views=views)
    routed = apply_partition_to_plan(logical, customers)
    scan = routed.scans[0].cube.partitioned_scan
    assert scan is not None
    assert tuple(source.name for source in scan.sources) == expected_sources
    assert scan.is_empty == (not expected_sources)
    artifacts = [
        compile_query(
            query,
            catalog,
            views=views,
            viewer=viewer,
            scope_fns={"owned": owned},
            group_by_alias=False,
        ),
        compile_plan(
            logical, catalog, viewer=viewer, scope_fns={"owned": owned}, group_by_alias=False
        ),
        compile_plan(
            routed, catalog, viewer=viewer, scope_fns={"owned": owned}, group_by_alias=False
        ),
    ]
    arms = [
        f"SELECT {prefix}_id AS id, {prefix}_created_at AS created_at "
        f"FROM {backend.prefix}residual_{name} "
        f"WHERE {prefix}_tenant = 'acme' AND {prefix}_owner = 'reader' "
        f"AND {prefix}_active = 1"
        for name, prefix in (("archive", "a"), ("current", "b"))
    ]
    source_sql = "(" + " UNION ALL ".join(arms) + ") c"
    for bounds, expected in ((current, current_total), (prior, prior_total)):
        oracle = backend.adapter.execute(
            f"SELECT id FROM {source_sql} "
            f"WHERE created_at >= '{bounds[0]}' AND created_at < '{bounds[1]}'",
            {},
        )
        assert Counter(int(row[0]) for row in oracle.rows) == Counter(
            [] if expected is None else [expected]
        )
        assert sum(int(row[0]) for row in oracle.rows) == (expected or 0)
    expected_rows: list[tuple[object, ...]] = []
    if current_total is not None or prior_total is not None:
        expected_rows = [
            (
                "Shared",
                current_total,
                prior_total,
                (current_total or 0) - (prior_total or 0),
                round(((current_total or 0) - prior_total) * 100 / prior_total, 6)
                if current_total is not None and prior_total
                else None,
                1 if current_total is not None else None,
                1 if prior_total is not None else None,
                (1 if current_total is not None else 0) - (1 if prior_total is not None else 0),
                0.0 if current_total is not None and prior_total is not None else None,
            )
        ]
    for artifact in artifacts:
        assert artifact.physical_sources_hit == expected_sources
        assert artifact.columns == [
            "region",
            "total_current",
            "total_prior",
            "total_delta",
            "total_pct_change",
            "n_current",
            "n_prior",
            "n_delta",
            "n_pct_change",
        ]
        assert {node.catalog_ref for node in artifact.analysis.nodes if node.kind == "time"} == {
            "customers.created_at"
        }
        assert {
            binding.reference
            for binding in artifact.analysis.binding_dependencies
            if binding.kind in ("time_range", "time_window")
        } == {"customers.created_at"}
        actual = backend.rows(artifact)
        normalized = [
            tuple(
                round(float(row[column]), 6)
                if column.endswith("_pct_change") and row[column] is not None
                else row[column]
                for column in artifact.columns
            )
            for row in actual
        ]
        assert Counter(normalized) == Counter(expected_rows)


@pytest.mark.parametrize("selection", ["order-time", "rank-time-score", "rank-time-partition"])
@pytest.mark.parametrize("measure_alias", ["income", "customers.created_at"])
def test_native_view_time_order_and_rank_survive_partition_plan_roundtrip(
    backend: _Backend,
    physical_residual_sources: tuple[dict[str, Cube], Engine],
    selection: str,
    measure_alias: str,
) -> None:
    original, _engine = physical_residual_sources
    customers = original["customers"].model_copy(
        update={
            "measures": [
                Measure(name="revenue", sql="{c}.id", agg="sum"),
                Measure(name="n", sql="*", agg="count"),
            ]
        }
    )
    catalog = {"customers": customers}
    views = {"calendar": View(name="calendar", fields={"selected": "customers.created_at"})}
    rank = None
    if selection == "rank-time-score":
        rank = PartitionRank(
            order_by=[RankOrder(field="calendar.selected", direction="desc")], count=1
        )
    elif selection == "rank-time-partition":
        rank = PartitionRank(
            partition_by=["calendar.selected"],
            order_by=[RankOrder(field=measure_alias, direction="desc")],
            count=1,
        )
    query = SemanticQuery(
        dimensions=["customers.region"],
        measures=["customers.revenue", "customers.n"],
        aliases={measure_alias: "customers.revenue"},
        time_dimension=TimeWindow(
            dimension="calendar.selected",
            granularity="day",
            range=("2025-12-01", "2026-02-01"),
        ),
        order=[("calendar.selected", "desc"), ("customers.revenue", "asc")],
        rank=rank,
    )
    viewer = AuthContext(viewer_id="reader", tenant="acme", roles=["reader"])
    context = CatalogContext(namespace="native-view-time-order", semantic_revision="r1")

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{c}.owner = {ctx.viewer_id}", ctx_keys=["ctx.viewer_id"])

    logical = to_logical_plan(query, catalog, views=views)
    routed = apply_partition_to_plan(logical, customers)
    artifacts = [
        compile_query(
            query,
            catalog,
            views=views,
            viewer=viewer,
            scope_fns={"owned": owned},
            catalog_context=context,
            group_by_alias=False,
        ),
        compile_plan(
            logical,
            catalog,
            viewer=viewer,
            scope_fns={"owned": owned},
            catalog_context=context,
            group_by_alias=False,
        ),
        compile_plan(
            routed,
            catalog,
            viewer=viewer,
            scope_fns={"owned": owned},
            catalog_context=context,
            group_by_alias=False,
        ),
    ]
    arms = [
        f"SELECT {prefix}_id AS id, {prefix}_created_at AS created_at "
        f"FROM {backend.prefix}residual_{name} WHERE {prefix}_tenant = 'acme' "
        f"AND {prefix}_owner = 'reader' AND {prefix}_active = 1"
        for name, prefix in (("archive", "a"), ("current", "b"))
    ]
    oracle = backend.adapter.execute(
        "SELECT id FROM ("
        + " UNION ALL ".join(arms)
        + ") c WHERE created_at >= '2025-12-01' AND created_at < '2026-02-01'",
        {},
    )
    assert Counter(int(row[0]) for row in oracle.rows) == Counter([10, 11])
    assert sum(int(row[0]) for row in oracle.rows) == 21
    expected = [("Shared", "2026-01-01", 10, 1)]
    if selection != "rank-time-score":
        expected.append(("Shared", "2025-12-31", 11, 1))
    for artifact in artifacts:
        assert artifact.physical_sources_hit == ("archive", "current")
        assert artifact.columns == ["region", "selected_day", measure_alias, "n"]
        actual = backend.rows(artifact)
        normalized = [
            (row["region"], str(row["selected_day"])[:10], int(row[measure_alias]), int(row["n"]))
            for row in actual
        ]
        assert normalized == expected
        assert sum(row[2] for row in normalized) == sum(row[2] for row in expected)
        assert sum(row[3] for row in normalized) == sum(row[3] for row in expected)
        assert (
            compare_analysis(
                artifacts[0].analysis,
                artifact.analysis,
                scope="result",
                bound_context_equal=True,
            ).outcome.value
            == "equivalent"
        )


@pytest.mark.parametrize("alias_key", ["gross", "customers.created_at", "calendar.selected"])
@pytest.mark.parametrize("ranked", [False, True])
@pytest.mark.parametrize("duplicate_target", [False, True])
def test_native_explicit_measure_alias_orders_before_time_names_and_limit(
    backend: _Backend,
    physical_residual_sources: tuple[dict[str, Cube], Engine],
    alias_key: str,
    ranked: bool,
    duplicate_target: bool,
) -> None:
    original, _engine = physical_residual_sources
    customers = original["customers"].model_copy(
        update={
            "measures": [
                Measure(name="revenue", sql="{c}.id", agg="sum"),
                Measure(name="n", sql="*", agg="count"),
            ]
        }
    )
    catalog = {"customers": customers}
    views = {"calendar": View(name="calendar", fields={"selected": "customers.created_at"})}
    viewer = AuthContext(viewer_id="reader", tenant="acme", roles=["reader"])
    context = CatalogContext(namespace="native-explicit-alias-order", semantic_revision="r1")
    aliases = {alias_key: "customers.revenue"}
    if duplicate_target:
        aliases["total"] = "customers.revenue"
    output_alias = "total" if duplicate_target else alias_key

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{c}.owner = {ctx.viewer_id}", ctx_keys=["ctx.viewer_id"])

    query = SemanticQuery(
        dimensions=["customers.region"],
        measures=["customers.revenue", "customers.n"],
        aliases=aliases,
        time_dimension=TimeWindow(
            dimension="calendar.selected",
            granularity="day",
            range=("2025-12-01", "2026-02-01"),
        ),
        order=[(alias_key, "desc")],
        rank=(
            PartitionRank(
                partition_by=["selected_day"],
                order_by=[RankOrder(field=alias_key, direction="desc")],
                count=1,
            )
            if ranked
            else None
        ),
    )

    def artifacts_for(request: SemanticQuery) -> list[CompiledQuery]:
        logical = to_logical_plan(request, catalog, views=views)
        routed = apply_partition_to_plan(logical, customers)
        return [
            compile_query(
                request,
                catalog,
                views=views,
                viewer=viewer,
                scope_fns={"owned": owned},
                catalog_context=context,
                group_by_alias=False,
            ),
            compile_plan(
                logical,
                catalog,
                viewer=viewer,
                scope_fns={"owned": owned},
                catalog_context=context,
                group_by_alias=False,
            ),
            compile_plan(
                routed,
                catalog,
                viewer=viewer,
                scope_fns={"owned": owned},
                catalog_context=context,
                group_by_alias=False,
            ),
        ]

    arms = [
        f"SELECT {prefix}_id AS id FROM {backend.prefix}residual_{name} "
        f"WHERE {prefix}_tenant = 'acme' AND {prefix}_owner = 'reader' "
        f"AND {prefix}_active = 1 AND {prefix}_created_at >= '2025-12-01' "
        f"AND {prefix}_created_at < '2026-02-01'"
        for name, prefix in (("archive", "a"), ("current", "b"))
    ]
    oracle = backend.adapter.execute(
        "SELECT id FROM (" + " UNION ALL ".join(arms) + ") c ORDER BY id DESC", {}
    )
    assert [int(row[0]) for row in oracle.rows] == [11, 10]
    assert sum(int(row[0]) for row in oracle.rows) == 21
    expected = [("Shared", "2025-12-31", 11, 1), ("Shared", "2026-01-01", 10, 1)]
    for limit in (None, 1):
        artifacts = artifacts_for(query.model_copy(update={"limit": limit}))
        wanted = expected if limit is None else expected[:1]
        for artifact in artifacts:
            assert artifact.physical_sources_hit == ("archive", "current")
            assert artifact.columns == ["region", "selected_day", output_alias, "n"]
            assert [output.sql_alias for output in artifact.analysis.outputs] == artifact.columns
            assert {
                binding.reference
                for binding in artifact.analysis.binding_dependencies
                if binding.kind == "time_range"
            } == {"customers.created_at"}
            actual = backend.rows(artifact)
            normalized = [
                (
                    row["region"],
                    str(row["selected_day"])[:10],
                    int(row[output_alias]),
                    int(row["n"]),
                )
                for row in actual
            ]
            assert normalized == wanted
            assert sum(row[2] for row in normalized) == sum(row[2] for row in wanted)
            assert sum(row[3] for row in normalized) == sum(row[3] for row in wanted)
            assert (
                compare_analysis(
                    artifacts[0].analysis,
                    artifact.analysis,
                    scope="result",
                    bound_context_equal=True,
                ).outcome.value
                == "equivalent"
            )
    if ranked:
        invalid = query.model_copy(
            update={
                "rank": PartitionRank(
                    partition_by=[alias_key],
                    order_by=[RankOrder(field="customers.revenue", direction="desc")],
                    count=1,
                )
            }
        )
        logical = to_logical_plan(invalid, catalog, views=views)
        routed = apply_partition_to_plan(logical, customers)
        with pytest.raises(CompileError, match="must be a selected grouping key"):
            compile_query(invalid, catalog, views=views, viewer=viewer, scope_fns={"owned": owned})
        for plan in (logical, routed):
            with pytest.raises(CompileError, match="must be a selected grouping key"):
                compile_plan(plan, catalog, viewer=viewer, scope_fns={"owned": owned})


@pytest.mark.parametrize("dimension_target", ["customers.region", "customers.key"])
@pytest.mark.parametrize("through_view", [False, True])
@pytest.mark.parametrize(
    "order_ref",
    [
        "area",
        "region",
        "customers.region",
        "key",
        "customers.key",
        "total_current",
        "compare.gross.current",
    ],
)
def test_native_compare_dimension_aliases_share_actual_measure_output_coordinates(
    backend: _Backend,
    physical_residual_sources: tuple[dict[str, Cube], Engine],
    dimension_target: str,
    through_view: bool,
    order_ref: str,
) -> None:
    original, _engine = physical_residual_sources
    customers = original["customers"].model_copy(
        update={
            "dimensions": [
                dimension.model_copy(update={"aliases": ["key"]})
                if dimension.name == "region"
                else dimension
                for dimension in original["customers"].dimensions
            ],
            "measures": [
                Measure(name="revenue", sql="{c}.id", agg="sum"),
                Measure(name="n", sql="*", agg="count"),
            ],
        }
    )
    catalog = {"customers": customers}
    views = {"calendar": View(name="calendar", fields={"selected": "customers.created_at"})}
    query = SemanticQuery(
        dimensions=["customers.region"],
        measures=["customers.revenue", "customers.n"],
        aliases={
            "gross": "customers.revenue",
            "total": "customers.revenue",
            "total_current": dimension_target,
            "area": dimension_target,
        },
        time_dimension=TimeWindow(
            dimension="calendar.selected" if through_view else "customers.created_at",
            range=("2026-01-01", "2026-02-01"),
        ),
        compare=CompareWindow(mode="explicit", range=("2025-12-01", "2026-01-01")),
        order=[(order_ref, "asc")],
    )
    viewer = AuthContext(viewer_id="reader", tenant="acme", roles=["reader"])
    context = CatalogContext(namespace="native-compare-coordinates", semantic_revision="r1")

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{c}.owner = {ctx.viewer_id}", ctx_keys=["ctx.viewer_id"])

    logical = to_logical_plan(query, catalog, views=views)
    routed = apply_partition_to_plan(logical, customers)
    artifacts = [
        compile_query(
            query,
            catalog,
            views=views,
            viewer=viewer,
            scope_fns={"owned": owned},
            catalog_context=context,
            group_by_alias=False,
        ),
        compile_plan(
            logical,
            catalog,
            viewer=viewer,
            scope_fns={"owned": owned},
            catalog_context=context,
            group_by_alias=False,
        ),
        compile_plan(
            routed,
            catalog,
            viewer=viewer,
            scope_fns={"owned": owned},
            catalog_context=context,
            group_by_alias=False,
        ),
    ]
    arms = [
        f"SELECT {prefix}_id AS id, {prefix}_region AS region, "
        f"{prefix}_created_at AS created_at FROM {backend.prefix}residual_{name} "
        f"WHERE {prefix}_tenant = 'acme' AND {prefix}_owner = 'reader' AND {prefix}_active = 1"
        for name, prefix in (("archive", "a"), ("current", "b"))
    ]
    for bounds, expected_id in (
        (("2026-01-01", "2026-02-01"), 10),
        (("2025-12-01", "2026-01-01"), 11),
    ):
        oracle = backend.adapter.execute(
            "SELECT id, region FROM ("
            + " UNION ALL ".join(arms)
            + f") c WHERE created_at >= '{bounds[0]}' AND created_at < '{bounds[1]}'",
            {},
        )
        assert Counter((int(row[0]), row[1]) for row in oracle.rows) == Counter(
            [(expected_id, "Shared")]
        )
    expected = [("Shared", 10, 11, -1, round(-100 / 11, 6), 1, 1, 0, 0)]
    for artifact in artifacts:
        assert artifact.physical_sources_hit == ("archive", "current")
        assert artifact.columns == [
            "area",
            "total_current",
            "total_prior",
            "total_delta",
            "total_pct_change",
            "n_current",
            "n_prior",
            "n_delta",
            "n_pct_change",
        ]
        assert [out.sql_alias for out in artifact.analysis.outputs] == artifact.columns
        assert [meta.name for meta in artifact.column_meta] == artifact.columns
        assert artifact.column_meta[0].kind == "dimension"
        dimension_node = next(
            node
            for node in artifact.analysis.nodes
            if node.node_id == artifact.analysis.outputs[0].node_id
        )
        assert dimension_node.catalog_ref == "customers.region"
        actual = backend.rows(artifact)
        normalized = [
            tuple(
                round(float(row[column]), 6)
                if column.endswith("_pct_change") and row[column] is not None
                else row[column]
                for column in artifact.columns
            )
            for row in actual
        ]
        assert normalized == expected
        assert sum(int(row["total_current"]) for row in actual) == 10
        assert sum(int(row["total_prior"]) for row in actual) == 11
        assert sum(int(row["n_current"]) for row in actual) == 1
        assert sum(int(row["n_prior"]) for row in actual) == 1
        assert Counter(normalized) == Counter(expected)
        analysis_result = artifact.analysis.result
        original_result = artifacts[0].analysis.result
        assert analysis_result is not None and original_result is not None
        assert analysis_result.order == original_result.order
        order_node_id, direction = analysis_result.order[0]
        order_node = next(node for node in artifact.analysis.nodes if node.node_id == order_node_id)
        assert direction == "asc"
        if order_ref.startswith("compare."):
            assert order_node.kind == "comparison"
            assert order_node.period_role == "current"
        else:
            assert order_node.catalog_ref == "customers.region"
        assert (
            compare_analysis(
                artifacts[0].analysis,
                artifact.analysis,
                scope="result",
                bound_context_equal=True,
            ).outcome.value
            == "equivalent"
        )

    # Collision validation must use completed facets, not the unexpanded
    # Project. Aliasing two names to revenue remains valid and emits total.
    for facet in ("current", "prior", "delta", "pct_change"):
        collision = query.model_copy(
            update={
                "aliases": {
                    "gross": "customers.revenue",
                    "total": "customers.revenue",
                    f"total_{facet}": dimension_target,
                }
            }
        )
        logical = to_logical_plan(collision, catalog, views=views)
        routed = apply_partition_to_plan(logical, customers)
        message = rf"Comparison output column 'total_{facet}' is duplicated.*Choose distinct"
        with pytest.raises(CompileError, match=message):
            compile_query(
                collision, catalog, views=views, viewer=viewer, scope_fns={"owned": owned}
            )
        for plan in (logical, routed):
            with pytest.raises(CompileError, match=message):
                compile_plan(plan, catalog, viewer=viewer, scope_fns={"owned": owned})


@pytest.mark.parametrize(
    ("dimension_synonym", "measure_alias"),
    [(False, None), (True, None), (False, "orders.revenue"), (False, "orders.n")],
)
def test_native_compare_order_analysis_binds_the_emitted_coordinate(
    backend: _Backend, dimension_synonym: bool, measure_alias: str | None
) -> None:
    from semql.model import TimePartition, TimePartitionedSource

    sources: list[TimePartitionedSource] = []
    tables: list[str] = []
    token = uuid.uuid4().hex
    for name, values in (
        ("archive", "('A',10,'2023-01-15 12:00:00'),('B',5,'2023-01-20 12:00:00')"),
        (
            "live",
            "('A',70,'2025-01-15 12:00:00'),"
            "('B',20,'2025-01-15 12:00:00'),('B',20,'2025-01-15 12:00:00'),"
            "('A',1000,'2025-02-01 12:00:00')",
        ),
    ):
        table = f"{backend.prefix}compare_order_{token}_{name}"
        if backend.dialect == Dialect.CLICKHOUSE:
            declaration = "(region String, amt Int32, ts DateTime('UTC')) ENGINE=Memory"
        else:
            declaration = "(region VARCHAR, amt INTEGER, ts TIMESTAMP)"
        backend.setup(f"CREATE TABLE {table} {declaration}")
        backend.setup(f"INSERT INTO {table} VALUES {values}")
        tables.append(table)
        sources.append(
            TimePartitionedSource(
                name=name,
                table=table,
                range_start=None if name == "archive" else "2024-01-01",
                range_end="2024-01-01" if name == "archive" else None,
                column_renames={"revenue": "amt", "placed_at": "ts"},
            )
        )
    cube = Cube(
        name="orders",
        alias="o",
        dialect=backend.dialect,
        time_partition=TimePartition(time_dimension="placed_at"),
        physical_sources=sources,
        dimensions=[
            Dimension(
                name="region",
                sql="{o}.region",
                type="string",
                aliases=["revenue_current"],
            )
        ],
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
        time_dimensions=[TimeDimension(name="placed_at", sql="{o}.placed_at")],
    )
    catalog = {"orders": cube}
    aliases = (
        {"total": "orders.revenue", "counted": "orders.n"}
        if dimension_synonym
        else {
            "total_current": "orders.n",
            "counted": "orders.n",
            "total": "orders.revenue",
        }
    )
    order_ref = "revenue_current" if dimension_synonym else "total_current"
    coordinate = "region" if dimension_synonym else "total_current"
    if measure_alias is not None:
        aliases = {measure_alias: "orders.revenue", "counted": "orders.n"}
        order_ref = "compare.revenue.current"
        coordinate = f"{measure_alias}_current"
    revenue_output = measure_alias or "total"
    query = SemanticQuery(
        dimensions=["orders.region"],
        measures=["orders.revenue", "orders.n"],
        aliases=aliases,
        time_dimension=TimeWindow(dimension="orders.placed_at", range=("2025-01-01", "2025-02-01")),
        compare=CompareWindow(mode="explicit", range=("2023-01-01", "2023-02-01")),
    )
    oracle = backend.adapter.execute(
        "SELECT region, "
        "SUM(CASE WHEN ts >= '2025-01-01' AND ts < '2025-02-01' THEN amt ELSE 0 END),"
        "SUM(CASE WHEN ts >= '2023-01-01' AND ts < '2023-02-01' THEN amt ELSE 0 END),"
        "SUM(CASE WHEN ts >= '2025-01-01' AND ts < '2025-02-01' THEN 1 ELSE 0 END),"
        "SUM(CASE WHEN ts >= '2023-01-01' AND ts < '2023-02-01' THEN 1 ELSE 0 END) FROM "
        f"(SELECT * FROM {tables[0]} UNION ALL SELECT * FROM {tables[1]}) o GROUP BY region",
        {},
    )
    assert Counter(tuple(row) for row in oracle.rows) == Counter(
        [("A", 70, 10, 1, 1), ("B", 40, 5, 2, 1)]
    )
    columns = [
        "region",
        f"{revenue_output}_current",
        f"{revenue_output}_prior",
        f"{revenue_output}_delta",
        f"{revenue_output}_pct_change",
        "counted_current",
        "counted_prior",
        "counted_delta",
        "counted_pct_change",
    ]
    for direction in ("asc", "desc"):
        expected = [
            ("A", 70, 10, 60, 600, 1, 1, 0, 0),
            ("B", 40, 5, 35, 700, 2, 1, 1, 100),
        ]
        expected.sort(
            key=lambda row: row[0] if dimension_synonym else row[1],
            reverse=direction == "desc",
        )
        if measure_alias is None:
            wrong = sorted(
                expected,
                key=lambda row: row[1] if dimension_synonym else row[5],
                reverse=direction == "desc",
            )
            assert wrong[0][0] != expected[0][0]
        for limit in (None, 1):
            request = query.model_copy(update={"order": [(order_ref, direction)], "limit": limit})
            logical = to_logical_plan(request, catalog)
            routed = apply_partition_to_plan(logical, cube)
            artifacts = [
                compile_query(request, catalog, group_by_alias=False),
                compile_plan(logical, catalog, group_by_alias=False),
                compile_plan(routed, catalog, group_by_alias=False),
            ]
            wanted = expected if limit is None else expected[:1]
            for artifact in artifacts:
                assert artifact.physical_sources_hit == ("archive", "live")
                assert artifact.columns == columns
                assert [meta.name for meta in artifact.column_meta] == columns
                assert [out.sql_alias for out in artifact.analysis.outputs] == columns
                result = artifact.analysis.result
                assert result is not None
                output = next(
                    out for out in artifact.analysis.outputs if out.sql_alias == coordinate
                )
                assert result.order == ((output.node_id, direction),)
                node = next(
                    item for item in artifact.analysis.nodes if item.node_id == output.node_id
                )
                if dimension_synonym:
                    assert node.kind == "dimension"
                    assert node.catalog_ref == "orders.region"
                else:
                    assert node.kind == "comparison"
                    assert node.period_role == "current"
                    operand = next(
                        item
                        for item in artifact.analysis.nodes
                        if item.node_id == node.operand_ids[0]
                    )
                    assert operand.catalog_ref == "orders.revenue"
                actual = backend.rows(artifact)
                normalized = [
                    tuple(
                        round(float(row[column]), 6)
                        if column.endswith("_pct_change") and row[column] is not None
                        else row[column]
                        for column in columns
                    )
                    for row in actual
                ]
                assert normalized == wanted
                assert Counter(normalized) == Counter(wanted)
                for index in (1, 2, 5, 6):
                    assert sum(int(row[columns[index]]) for row in actual) == sum(
                        int(row[index]) for row in wanted
                    )


@pytest.mark.parametrize("backend", [Dialect.POSTGRES], indirect=True)
@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_postgres_bigint_bridge_survives_native_metadata_materialization(
    backend: _Backend,
    mode: str,
) -> None:
    from semql.federate import FederationMode

    table = f"{backend.prefix}wide_bridge_{mode}"
    backend.setup(f"CREATE TABLE {table} (lookup_id BIGINT, amount INTEGER)")
    backend.setup(f"INSERT INTO {table} VALUES (1000,7)")
    lookup = Cube(
        name="wide_lookup",
        table="wide_lookup",
        alias="wl",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{wl}.id", type="number"),
            Dimension(name="category", sql="{wl}.category", type="string"),
        ],
    )
    facts = Cube(
        name="wide_facts",
        table=table,
        alias="wf",
        dialect=Dialect.POSTGRES,
        dimensions=[Dimension(name="lookup_id", sql="{wf}.lookup_id", type="number")],
        measures=[
            Measure(name="amount", sql="{wf}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
        joins=[Join(to="wide_lookup", on="{wf}.lookup_id = {wl}.id", relationship="many_to_one")],
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE wide_lookup (id BIGINT, category VARCHAR)")
        connection.execute("INSERT INTO wide_lookup VALUES (1000,'wide')")
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(Dialect.POSTGRES, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(connection))
        plan = compile_federated_query(
            SemanticQuery(
                dimensions=["wide_lookup.category"],
                measures=["wide_facts.amount", "wide_facts.n"],
            ),
            {facts.name: facts, lookup.name: lookup},
            mode=cast(FederationMode, mode),
        )
        result = engine.run(plan)
        assert list(result.rows) == [("wide", 7, 1)]


@pytest.fixture(scope="module")
def aggregation_inputs_catalog(backend: _Backend) -> dict[str, Cube]:
    """Equal values, unequal join repetition, absent entities and NULL inputs."""
    from semql.model import TimePartition, TimePartitionedSource

    models_table = f"{backend.prefix}input_models"
    observations_table = f"{backend.prefix}input_observations"
    if backend.dialect == Dialect.CLICKHOUSE:
        model_columns = "id Int32, capacity Nullable(Float64), active Int32, category String"
        observation_columns = (
            "id Int32, model_id Int32, bucket String, keep Int32, "
            "value Nullable(Float64), occurred_at DateTime('UTC')"
        )
        suffix = " ENGINE=Memory"
    else:
        model_columns = "id INTEGER, capacity DOUBLE PRECISION, active INTEGER, category VARCHAR"
        observation_columns = (
            "id INTEGER, model_id INTEGER, bucket VARCHAR, keep INTEGER, "
            "value DOUBLE PRECISION, occurred_at TIMESTAMP"
        )
        suffix = ""
    backend.setup(f"CREATE TABLE {models_table} ({model_columns}){suffix}")
    backend.setup(
        f"INSERT INTO {models_table} VALUES "
        "(1,100,1,'Shared'),(2,100,1,'Shared'),(3,300,1,'Shared'),"
        "(4,900,1,'Unused'),(5,NULL,1,'Null'),(6,10000,0,'Hidden')"
    )
    early = (
        "(1,1,'represented',0,10,'2026-01-01 00:00:00'),"
        "(2,1,'represented',0,NULL,'2026-01-01 00:00:00'),"
        "(3,1,'represented',1,30,'2026-01-01 00:00:00')"
    )
    late = (
        "(4,2,'represented',1,900,'2026-01-02 00:00:00'),"
        "(5,3,'represented',1,NULL,'2026-01-02 00:00:00'),"
        "(6,5,'nulls',1,NULL,'2026-01-02 00:00:00'),"
        "(7,6,'hidden',1,10000,'2026-01-02 00:00:00'),"
        "(8,999,'orphan',1,1000,'2026-01-02 00:00:00')"
    )
    for name, values in (
        ("input_observations", early + "," + late),
        ("input_early", early),
        ("input_late", late),
    ):
        table = f"{backend.prefix}{name}"
        backend.setup(f"CREATE TABLE {table} ({observation_columns}){suffix}")
        backend.setup(f"INSERT INTO {table} VALUES {values}")
    models = Cube(
        name="models",
        table=models_table,
        alias="m",
        dialect=backend.dialect,
        primary_key="id",
        base_predicate="{m}.active = 1",
        dimensions=[
            Dimension(name="id", sql="{m}.id", type="number"),
            Dimension(name="category", sql="{m}.category", type="string"),
        ],
        measures=[
            Measure(name="mean", sql="{m}.capacity", agg="avg"),
            Measure(name="large_mean", sql="{m}.capacity", agg="avg", filter="{m}.capacity >= 300"),
            Measure(name="minimum", sql="{m}.capacity", agg="min"),
            Measure(name="distinct_capacity", sql="{m}.capacity", agg="count_distinct"),
            Measure(name="total", sql="{m}.capacity", agg="sum"),
            Measure(
                name="rate", sql="", agg="ratio", numerator="large_mean", denominator="minimum"
            ),
        ],
        joins=[Join(to="observations", on="{m}.id = {o}.model_id", relationship="one_to_many")],
    )
    observations = Cube(
        name="observations",
        table=observations_table,
        alias="o",
        dialect=backend.dialect,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{o}.id", type="number"),
            Dimension(name="model_id", sql="{o}.model_id", type="number"),
            Dimension(name="bucket", sql="{o}.bucket", type="string"),
            Dimension(name="keep", sql="{o}.keep", type="number"),
        ],
        measures=[
            Measure(name="mean", sql="{o}.value", agg="avg"),
            Measure(name="selected_mean", sql="{o}.value", agg="avg", filter="{o}.keep = 1"),
            Measure(name="total", sql="{o}.value", agg="sum"),
            Measure(name="nonnull", sql="{o}.value", agg="count"),
            Measure(name="rows", sql="*", agg="count"),
        ],
        time_dimensions=[TimeDimension(name="at", sql="{o}.occurred_at")],
        joins=[Join(to="models", on="{o}.model_id = {m}.id", relationship="many_to_one")],
    )
    partitioned = observations.model_copy(
        update={
            "table": "",
            "physical_sources": [
                TimePartitionedSource(
                    name="early", table=f"{backend.prefix}input_early", range_end="2026-01-02"
                ),
                TimePartitionedSource(
                    name="late", table=f"{backend.prefix}input_late", range_start="2026-01-02"
                ),
            ],
            "time_partition": TimePartition(time_dimension="at"),
        }
    )
    return {"models": models, "observations": observations, "partitioned": partitioned}


def test_joined_average_is_occurrence_weighted_not_entity_or_value_distinct(
    backend: _Backend, aggregation_inputs_catalog: dict[str, Cube]
) -> None:
    from semql.errors import ContractError

    catalog = {name: aggregation_inputs_catalog[name] for name in ("models", "observations")}
    context = CatalogContext(namespace="aggregation-inputs", semantic_revision="1")
    query = SemanticQuery(
        dimensions=["observations.bucket"],
        measures=["models.mean", "models.distinct_capacity", "models.rate"],
    )
    joined = compile_query(query, catalog, catalog_context=context)
    restored = CompiledQuery.model_validate(json.loads(json.dumps(joined.model_dump())))
    rows = {row["bucket"]: row for row in backend.rows(restored)}
    assert set(rows) == {"represented", "nulls"}
    # IDs 1 and 2 have equal capacity but are different represented models.
    # Occurrences: [100,100,100,100,300]; entities: [100,100,300].
    assert float(rows["represented"]["mean"]) == 140
    assert int(rows["represented"]["distinct_capacity"]) == 2
    assert float(rows["represented"]["rate"]) == 3
    assert rows["nulls"]["mean"] is None
    assert rows["nulls"]["rate"] is None
    assert int(rows["nulls"]["distinct_capacity"]) == 0
    whole = compile_query(SemanticQuery(measures=["models.mean"]), catalog, catalog_context=context)
    represented = compile_query(
        SemanticQuery(
            measures=["models.mean"],
            filters=[Filter(dimension="models.id", op="in", values=[1, 2, 3])],
        ),
        catalog,
        catalog_context=context,
    )
    assert float(backend.rows(whole)[0]["mean"]) == 350
    assert float(backend.rows(represented)[0]["mean"]) == pytest.approx(500 / 3)
    value_distinct = backend.adapter.execute(
        f"SELECT AVG(DISTINCT capacity) FROM {backend.prefix}input_models "
        "WHERE active = 1 AND id IN (1,2,3)",
        {},
    )
    (distinct_row,) = value_distinct.rows
    assert float(distinct_row[0]) == 200
    assert float(rows["represented"]["mean"]) != float(distinct_row[0])
    nodes = {node.catalog_ref: node for node in restored.analysis.nodes if node.kind == "aggregate"}
    assert nodes["models.mean"].source_ref == "models"
    assert nodes["models.mean"].weighting == "row_occurrences"
    assert nodes["models.mean"].grain_refs == ("observations.bucket",)
    assert nodes["models.distinct_capacity"].weighting == "distinct_values"
    assert nodes["models.rate"].weighting == "operand_defined"
    populations = {p.population_id: p for p in restored.analysis.populations}
    large = populations[nodes["models.large_mean"].population_ref or ""]
    common = populations[nodes["models.minimum"].population_ref or ""]
    assert large.policy_refs == (*common.policy_refs, "catalog:models.large_mean:filter")
    assert "catalog:models:base_predicate" in large.policy_refs
    assert compare_analysis(joined.analysis, restored.analysis).outcome == "equivalent"
    assert all(item.verification == "catalog_trust" for item in joined.analysis.assumptions)
    with pytest.raises(ContractError) as error:
        compile_query(query.model_copy(update={"measures": ["models.total"]}), catalog)
    assert error.value.reason == "unsafe_fanout"


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ([Filter(dimension="observations.keep", op="eq", values=[1])], 500 / 3),
        ([Filter(dimension="models.id", op="neq", values=[3])], 100),
        ([Filter(dimension="observations.keep", op="eq", values=[-1])], None),
    ],
)
def test_joined_aggregate_population_respects_fact_bridge_and_empty_inputs(
    backend: _Backend,
    aggregation_inputs_catalog: dict[str, Cube],
    filters: list[Filter],
    expected: float | None,
) -> None:
    catalog = {name: aggregation_inputs_catalog[name] for name in ("models", "observations")}
    compiled = compile_query(
        SemanticQuery(
            dimensions=["observations.bucket"], measures=["models.mean"], filters=filters
        ),
        catalog,
    )
    rows = {row["bucket"]: row for row in backend.rows(compiled)}
    if expected is None:
        assert rows == {}
    else:
        assert float(rows["represented"]["mean"]) == pytest.approx(expected)
        assert rows["nulls"]["mean"] is None


@pytest.mark.parametrize("partitioned", [False, True])
def test_skewed_mean_uses_nonnull_counts_with_stable_partition_meaning(
    backend: _Backend, aggregation_inputs_catalog: dict[str, Cube], partitioned: bool
) -> None:
    catalog = {name: aggregation_inputs_catalog[name] for name in ("models", "observations")}
    context = CatalogContext(namespace="aggregation-inputs", semantic_revision="1")
    query = SemanticQuery(
        dimensions=["models.category"],
        measures=[
            "observations.mean",
            "observations.total",
            "observations.nonnull",
            "observations.rows",
            "observations.selected_mean",
        ],
    )
    base = compile_query(query, catalog, catalog_context=context)
    if partitioned:
        catalog["observations"] = aggregation_inputs_catalog["partitioned"]
    compiled = compile_query(query, catalog, catalog_context=context)
    rows = {row["category"]: row for row in backend.rows(compiled)}
    assert set(rows) == {"Shared", "Null"}
    assert float(rows["Shared"]["total"]) == 940
    assert int(rows["Shared"]["nonnull"]) == 3
    assert int(rows["Shared"]["rows"]) == 5
    assert float(rows["Shared"]["mean"]) == pytest.approx(940 / 3)
    assert float(rows["Shared"]["selected_mean"]) == 465
    assert rows["Null"]["mean"] is None
    assert rows["Null"]["selected_mean"] is None
    assert int(rows["Null"]["nonnull"]) == 0
    assert int(rows["Null"]["rows"]) == 1
    assert (
        compare_analysis(
            base.analysis, compiled.analysis, scope="result", bound_context_equal=True
        ).outcome
        == "equivalent"
    )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("partitioned", [False, True])
def test_native_federated_skewed_mean_state_preserves_logical_input_contract(
    backend: _Backend,
    aggregation_inputs_catalog: dict[str, Cube],
    mode: str,
    partitioned: bool,
) -> None:
    from semql.analysis import ComparisonScope
    from semql.federate import FederatedPlan, FederationMode

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("requires native foreign fragments and a DuckDB merge")
    catalog = {name: aggregation_inputs_catalog[name] for name in ("models", "observations")}
    context = CatalogContext(namespace="aggregation-inputs", semantic_revision="1")
    query = SemanticQuery(
        dimensions=["models.category"],
        measures=[
            "observations.mean",
            "observations.total",
            "observations.nonnull",
            "observations.rows",
            "observations.selected_mean",
        ],
    )
    native = compile_query(query, catalog, catalog_context=context)
    native_rows = {row["category"]: row for row in backend.rows(native)}
    assert set(native_rows) == {"Shared", "Null"}
    assert float(native_rows["Shared"]["mean"]) == pytest.approx(940 / 3)
    assert native_rows["Null"]["mean"] is None
    left_reference = backend.adapter.execute(
        "SELECT m.category AS category, AVG(o.value) AS mean, SUM(o.value) AS total, "
        "COUNT(o.value) AS nonnull, COUNT(*) AS rows, "
        "AVG(CASE WHEN o.keep = 1 THEN o.value END) AS selected_mean "
        f"FROM {backend.prefix}input_observations AS o "
        f"LEFT JOIN (SELECT * FROM {backend.prefix}input_models WHERE active = 1) AS m "
        "ON o.model_id = m.id GROUP BY m.category",
        {},
    )
    left_rows = {
        row[0]: dict(zip(left_reference.columns, row, strict=True)) for row in left_reference.rows
    }
    assert set(left_rows) == {"Shared", "Null", None}
    assert left_rows[None] == {
        "category": None,
        "mean": 5500,
        "total": 11000,
        "nonnull": 2,
        "rows": 2,
        "selected_mean": 5500,
    }
    # An explicit native LEFT SQL reference, not a new query syntax. Its
    # descriptor differs from the compiled INNER only in the executed joins.
    left_analysis = native.analysis.model_copy(
        update={
            "joins": tuple(
                join.model_copy(update={"kind": "left"}) for join in native.analysis.joins
            ),
            "populations": tuple(
                population.model_copy(
                    update={
                        "joins": tuple(
                            join.model_copy(update={"kind": "left"}) for join in population.joins
                        )
                    }
                )
                for population in native.analysis.populations
            ),
        }
    )
    if partitioned:
        catalog["observations"] = aggregation_inputs_catalog["partitioned"]
    with duckdb.connect(":memory:") as local:
        local.execute(
            "CREATE TABLE input_models "
            "(id INTEGER, capacity DOUBLE, active INTEGER, category VARCHAR)"
        )
        local.execute(
            "INSERT INTO input_models VALUES "
            "(1,100,1,'Shared'),(2,100,1,'Shared'),(3,300,1,'Shared'),"
            "(4,900,1,'Unused'),(5,NULL,1,'Null'),(6,10000,0,'Hidden')"
        )
        catalog["models"] = catalog["models"].model_copy(
            update={"dialect": Dialect.DUCKDB, "table": "input_models"}
        )
        plan = compile_federated_query(
            query, catalog, mode=cast(FederationMode, mode), catalog_context=context
        )
        restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(local))
        result = engine.run(restored)
        rows = {row[0]: dict(zip(result.columns, row, strict=True)) for row in result.rows}
        assert set(rows) == {"Shared", "Null", None}
        assert float(rows["Shared"]["mean"]) == pytest.approx(940 / 3)
        assert float(rows["Shared"]["selected_mean"]) == 465
        assert float(rows["Shared"]["total"]) == 940
        assert int(rows["Shared"]["nonnull"]) == 3
        assert int(rows["Shared"]["rows"]) == 5
        assert rows["Null"]["mean"] is None
        assert rows["Null"]["selected_mean"] is None
        assert int(rows["Null"]["nonnull"]) == 0
        assert rows == left_rows
        assert result.analysis == restored.analysis == plan.analysis
        assert (
            compare_analysis(
                left_analysis, result.analysis, scope="result", bound_context_equal=True
            ).outcome
            == "equivalent"
        )
        assert rows[None] == left_rows[None]
        assert {join.kind for join in result.analysis.joins} == {"left"}
        assert all(
            {join.kind for join in population.joins} == {"left"}
            for population in result.analysis.populations
        )
        for scope in (ComparisonScope.EXPRESSION, ComparisonScope.RESULT):
            assert (
                compare_analysis(
                    native.analysis, result.analysis, scope=scope, bound_context_equal=True
                ).outcome
                == "different"
            )


def test_rollup_retains_logical_aggregate_inputs_not_stored_row_weighting(
    backend: _Backend,
) -> None:
    query = SemanticQuery(dimensions=["events.region"], measures=["events.amount", "events.n"])
    base, rolled = backend.compile(query), backend.compile(query, rollup=True)
    assert rolled.applied_rollup == "by_region"
    assert (
        compare_analysis(
            base.analysis, rolled.analysis, scope="result", shared_catalog_snapshot=True
        ).outcome
        == "equivalent"
    )
    assert {
        (node.catalog_ref, node.source_ref, node.weighting)
        for node in rolled.analysis.nodes
        if node.kind == "aggregate"
    } == {
        ("events.amount", "events", "row_occurrences"),
        ("events.n", "events", "row_occurrences"),
    }


def test_symmetric_filtered_fact_populations_are_independent_and_union_membership(
    backend: _Backend,
) -> None:
    from semql.federate import FederatedPlan

    events = Cube(
        name="events",
        table=f"{backend.prefix}events",
        alias="e",
        dialect=backend.dialect,
        base_predicate="{e}.id <> 2",
        dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
        measures=[Measure(name="amount", sql="{e}.amount", agg="sum", filter="{e}.amount > 15")],
        joins=[Join(to="regions", on="{e}.region = {r}.id", relationship="many_to_one")],
    )
    worklog = Cube(
        name="worklog",
        table=f"{backend.prefix}worklog",
        alias="w",
        dialect=backend.dialect,
        dimensions=[Dimension(name="region", sql="{w}.region", type="string")],
        measures=[Measure(name="hours", sql="{w}.hours", agg="sum")],
        joins=[Join(to="regions", on="{w}.region = {r}.id", relationship="many_to_one")],
    )
    regions = Cube(
        name="regions",
        table=f"{backend.prefix}regions",
        alias="r",
        dialect=backend.dialect,
        primary_key="id",
        security_sql="{r}.id <> {ctx.excluded_region}",
        security_ctx_keys=["excluded_region"],
        dimensions=[Dimension(name="id", sql="{r}.id", type="string")],
    )
    query = SemanticQuery(
        dimensions=["regions.id"],
        measures=["events.amount", "worklog.hours"],
        filters=[
            Filter(dimension="events.region", op="neq", values=["B"]),
            Filter(dimension="worklog.region", op="neq", values=["A"]),
            Filter(dimension="regions.id", op="neq", values=["Z"]),
        ],
    )
    catalog = {cube.name: cube for cube in (events, worklog, regions)}
    context = {"ctx.excluded_region": "Hidden"}
    catalog_context = CatalogContext(namespace="aggregation-inputs", semantic_revision="1")
    viewer = AuthContext(viewer_id="fixture-viewer")
    native = compile_query(
        query, catalog, context=context, viewer=viewer, catalog_context=catalog_context
    )
    expected = {"A": (30, None), "C": (None, 5)}
    assert {row["id"]: (row["amount"], row["hours"]) for row in backend.rows(native)} == expected
    analysis = native.analysis
    populations = {p.population_id: p for p in analysis.populations}
    nodes = {node.node_id: node for node in analysis.nodes}
    by_ref = {node.catalog_ref: node for node in analysis.nodes if node.kind == "aggregate"}
    event_population = populations[by_ref["events.amount"].population_ref or ""]
    work_population = populations[by_ref["worklog.hours"].population_ref or ""]
    assert event_population.population_id != work_population.population_id
    assert {
        nodes[ref].source_ref
        for ref in event_population.predicate_ids
        if nodes[ref].aggregate == "neq"
    } == {"events", "regions"}
    assert {
        nodes[ref].source_ref
        for ref in work_population.predicate_ids
        if nodes[ref].aggregate == "neq"
    } == {"worklog", "regions"}
    assert "catalog:events.amount:filter" in event_population.policy_refs
    assert "catalog:events:base_predicate" in event_population.policy_refs
    assert "catalog:events.amount:filter" not in work_population.policy_refs
    assert "catalog:events:base_predicate" not in work_population.policy_refs
    assert "catalog:regions:security_sql" in event_population.policy_refs
    assert "catalog:regions:security_sql" in work_population.policy_refs
    assert analysis.result is not None
    result_population = populations[analysis.result.population_ref or ""]
    assert result_population.inclusion == "observed_facts"
    assert len(result_population.input_population_refs) == 2
    assert all(
        set(populations[ref].source_refs) in ({"events", "regions"}, {"worklog", "regions"})
        for ref in result_population.input_population_refs
    )
    assert all(
        nodes[ref].source_ref not in {"events", "worklog"}
        for ref in result_population.predicate_ids
    )
    if backend.dialect == Dialect.DUCKDB:
        return
    with duckdb.connect(":memory:") as local:
        local.execute("CREATE TABLE worklog (region VARCHAR, hours DOUBLE)")
        local.execute("INSERT INTO worklog VALUES ('A',8),('C',5),('Hidden',99)")
        catalog["worklog"] = worklog.model_copy(
            update={"dialect": Dialect.DUCKDB, "table": "worklog"}
        )
        plan = compile_federated_query(
            query, catalog, context=context, viewer=viewer, catalog_context=catalog_context
        )
        restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(local))
        result = engine.run(restored)
        assert {row[0]: tuple(row[1:]) for row in result.rows} == expected
        assert (
            compare_analysis(
                native.analysis, restored.analysis, scope="result", bound_context_equal=True
            ).outcome
            == "equivalent"
        )
        filtered_plan = compile_federated_query(
            query.model_copy(
                update={"having": [Filter(dimension="worklog.hours", op="gt", values=[0])]}
            ),
            catalog,
            context=context,
            viewer=viewer,
            catalog_context=catalog_context,
        )
        filtered_result = engine.run(filtered_plan)
        assert {row[0]: tuple(row[1:]) for row in filtered_result.rows} == {"C": (None, 5)}
        assert filtered_plan.analysis.result is not None
        assert filtered_plan.analysis.result.predicate_ids
        filtered_populations = {p.population_id: p for p in filtered_plan.analysis.populations}
        assert (
            len(
                filtered_populations[
                    filtered_plan.analysis.result.population_ref or ""
                ].input_population_refs
            )
            == 2
        )


@pytest.mark.parametrize(("ids", "row_count"), [([6], 1), ([-1], 0)])
def test_scalar_empty_and_allnull_inputs_preserve_sum_count_and_mean(
    backend: _Backend,
    aggregation_inputs_catalog: dict[str, Cube],
    ids: list[int],
    row_count: int,
) -> None:
    observations = aggregation_inputs_catalog["observations"]
    compiled = compile_query(
        SemanticQuery(
            measures=[
                "observations.mean",
                "observations.total",
                "observations.nonnull",
                "observations.rows",
            ],
            filters=[Filter(dimension="observations.id", op="in", values=ids)],
        ),
        {"observations": observations},
    )
    rows = backend.rows(compiled)
    assert len(rows) == 1
    assert rows[0]["mean"] is None
    assert rows[0]["total"] is None
    assert int(rows[0]["nonnull"]) == 0
    assert int(rows[0]["rows"]) == row_count


@pytest.mark.parametrize("having", [False, True])
def test_bridge_declared_symmetric_joins_execute_independent_fact_population_union(
    backend: _Backend, having: bool
) -> None:
    from semql.federate import FederatedPlan

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("requires native foreign fact fragments and a DuckDB bridge")
    events = Cube(
        name="events",
        table=f"{backend.prefix}events",
        alias="e",
        dialect=backend.dialect,
        base_predicate="{e}.id <> 2",
        dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
        measures=[Measure(name="amount", sql="{e}.amount", agg="sum", filter="{e}.amount > 15")],
    )
    worklog = Cube(
        name="worklog",
        table="worklog",
        alias="w",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="region", sql="{w}.region", type="string")],
        measures=[Measure(name="hours", sql="{w}.hours", agg="sum")],
    )
    regions = Cube(
        name="regions",
        table="regions",
        alias="r",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        security_sql="{r}.id <> {ctx.excluded_region}",
        security_ctx_keys=["excluded_region"],
        dimensions=[Dimension(name="id", sql="{r}.id", type="string")],
        joins=[
            Join(to="events", on="{r}.id = {e}.region", relationship="one_to_many"),
            Join(to="worklog", on="{r}.id = {w}.region", relationship="one_to_many"),
        ],
    )
    query = SemanticQuery(
        dimensions=["regions.id"],
        measures=["events.amount", "worklog.hours"],
        filters=[
            Filter(dimension="events.region", op="neq", values=["B"]),
            Filter(dimension="worklog.region", op="neq", values=["A"]),
            Filter(dimension="regions.id", op="neq", values=["Z"]),
        ],
        having=[Filter(dimension="worklog.hours", op="gt", values=[0])] if having else [],
    )
    with duckdb.connect(":memory:") as local:
        local.execute("CREATE TABLE regions (id VARCHAR)")
        local.execute("INSERT INTO regions VALUES ('A'),('B'),('C'),('Z'),('Hidden'),('Absent')")
        local.execute("CREATE TABLE worklog (region VARCHAR, hours DOUBLE)")
        local.execute("INSERT INTO worklog VALUES ('A',8),('C',5),('Hidden',99)")
        plan = compile_federated_query(
            query,
            {cube.name: cube for cube in (events, worklog, regions)},
            context={"ctx.excluded_region": "Hidden"},
            viewer=AuthContext(viewer_id="fixture-viewer"),
            catalog_context=CatalogContext(namespace="aggregation-inputs", semantic_revision="1"),
        )
        restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(backend.dialect, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(local))
        result = engine.run(restored)
        expected = {"C": (None, 5)} if having else {"A": (30, None), "C": (None, 5)}
        assert {row[0]: tuple(row[1:]) for row in result.rows} == expected
        analysis = restored.analysis
        assert "aggregation_inputs" in analysis.required_semantics
        assert (
            compare_analysis(analysis, analysis, scope="result", bound_context_equal=True).outcome
            == "equivalent"
        )
        populations = {p.population_id: p for p in analysis.populations}
        nodes = {node.node_id: node for node in analysis.nodes}
        assert analysis.result is not None
        union = populations[analysis.result.population_ref or ""]
        assert union.inclusion == "observed_facts"
        assert len(union.input_population_refs) == 2
        for node in analysis.nodes:
            if node.kind != "aggregate":
                continue
            population = populations[node.population_ref or ""]
            assert set(population.source_refs) == {node.source_ref, "regions"}
            assert {
                nodes[ref].source_ref
                for ref in population.predicate_ids
                if nodes[ref].aggregate == "neq"
            } == {node.source_ref, "regions"}
            assert "catalog:regions:security_sql" in population.policy_refs
            assert len(population.joins) == 1
            join = population.joins[0]
            if join.source_ref == "regions":
                assert join.target_ref == node.source_ref
                assert join.relationship == "one_to_many"
            else:
                assert join.source_ref == node.source_ref
                assert join.target_ref == "regions"
                assert join.relationship == "many_to_one"


@pytest.mark.parametrize("empty", [False, True])
def test_filtered_rollup_states_preserve_original_inputs_and_empty_count_identity(
    backend: _Backend, empty: bool
) -> None:
    table = f"{backend.prefix}filtered_rollup_{int(empty)}"
    if backend.dialect == Dialect.CLICKHOUSE:
        backend.setup(
            f"CREATE TABLE {table} (region String, paid_amount Nullable(Float64), "
            "paid_n Int64) ENGINE=Memory"
        )
    else:
        backend.setup(
            f"CREATE TABLE {table} (region VARCHAR, paid_amount DOUBLE PRECISION, paid_n BIGINT)"
        )
    backend.setup(f"INSERT INTO {table} VALUES ('A',50,2),('B',90,1),('Z',NULL,0)")
    cube = Cube(
        name="events",
        table=f"{backend.prefix}events",
        alias="e",
        dialect=backend.dialect,
        dimensions=[Dimension(name="region", sql="{e}.region", type="string")],
        measures=[
            Measure(name="paid_amount", sql="{e}.amount", agg="sum", filter="{e}.amount > 15"),
            Measure(name="paid_n", sql="*", agg="count", filter="{e}.amount > 15"),
        ],
        rollups=[
            Rollup(
                name="paid_by_region",
                physical_table=table,
                dimensions=["region"],
                measures=["paid_amount", "paid_n"],
            )
        ],
    )
    query = SemanticQuery(
        dimensions=[] if empty else ["events.region"],
        measures=["events.paid_amount", "events.paid_n"],
        filters=[Filter(dimension="events.region", op="eq", values=["Missing"])] if empty else [],
    )
    base = compile_query(query, {"events": cube.model_copy(update={"rollups": []})})
    rolled = compile_query(query, {"events": cube})
    assert rolled.applied_rollup == "paid_by_region"
    for compiled in (base, rolled):
        rows = backend.rows(compiled)
        if empty:
            assert rows == [{"paid_amount": None, "paid_n": 0}]
        else:
            assert {row["region"]: (row["paid_amount"], row["paid_n"]) for row in rows} == {
                "A": (50, 2),
                "B": (90, 1),
                "Z": (None, 0),
            }
    assert (
        compare_analysis(
            base.analysis,
            rolled.analysis,
            scope="result",
            shared_catalog_snapshot=True,
            bound_context_equal=True,
        ).outcome
        == "equivalent"
    )


@pytest.mark.parametrize("backend", [Dialect.POSTGRES], indirect=True)
@pytest.mark.parametrize("include_variants", [False, True])
def test_partition_raw_dependencies_preserve_identifier_case(
    backend: _Backend, include_variants: bool
) -> None:
    from semql import TimePartition, TimePartitionedSource

    table = f"{backend.prefix}case_inputs_{int(include_variants)}"
    backend.setup(f'CREATE TABLE {table} (amount INTEGER, "Amount" INTEGER, occurred_at TIMESTAMP)')
    backend.setup(f"INSERT INTO {table} VALUES (7, 70, '2026-01-01')")
    measures = [Measure(name="mixed", sql="{o}.Amount", agg="sum")]
    expected = {"mixed": 7}
    if include_variants:
        measures.extend(
            [
                Measure(name="lower", sql="{o}.amount", agg="sum"),
                Measure(name="quoted", sql='{o}."Amount"', agg="sum"),
            ]
        )
        expected.update(lower=7, quoted=70)
    cube = Cube(
        name="case_inputs",
        dialect=backend.dialect,
        alias="o",
        measures=measures,
        time_dimensions=[TimeDimension(name="at", sql="{o}.occurred_at")],
        time_partition=TimePartition(time_dimension="at"),
        physical_sources=[TimePartitionedSource(name="only", table=table)],
    )
    compiled = compile_query(
        SemanticQuery(measures=[f"{cube.name}.{measure.name}" for measure in measures]),
        {cube.name: cube},
    )
    assert backend.rows(compiled) == [expected]


# Bounded native-backend metamorphic evidence, independent of the nightly profile.
# Three Boolean layers, binary branching: <=15 nodes, <=8 leaves, <=24 rows.
# No ordering/limit rewrite, unsafe expressions, casts or volatile catalog SQL.
@dataclasses.dataclass(frozen=True)
class _MetamorphicRow:
    tenant: str
    x: int | None
    y: int | None
    value: int | None

    def projection(self) -> tuple[int | None, int | None, int | None]:
        return self.x, self.y, self.value


_AUTHORIZED_WITNESSES = (
    _MetamorphicRow("visible", 1, None, 2),
    _MetamorphicRow("visible", 1, None, 2),
    _MetamorphicRow("visible", None, 1, None),
    _MetamorphicRow("visible", -1, 0, 8),
    _MetamorphicRow("visible", None, None, 5),
    _MetamorphicRow("visible", 0, 1, 3),
)
_UNAUTHORIZED_WITNESSES = (
    _MetamorphicRow("hidden", 1, None, 19),
    _MetamorphicRow("hidden", None, 1, -19),
)
_METAMORPHIC_VIEWER = AuthContext(viewer_id="metamorphic", tenant="visible")
_METAMORPHIC_OPS: tuple[FilterOp, ...] = (
    "eq",
    "neq",
    "gt",
    "lt",
    "gte",
    "lte",
    "in",
    "not_in",
    "is_null",
    "not_null",
)
_METAMORPHIC_BOOLEAN_OPS: tuple[Literal["and", "or", "not"], ...] = ("and", "or", "not")


@st.composite
def _metamorphic_leaves(draw: st.DrawFn) -> Filter:
    dimension = draw(st.sampled_from(("metamorphic.x", "metamorphic.y", "metamorphic.value")))
    op = draw(st.sampled_from(_METAMORPHIC_OPS))
    if op in ("is_null", "not_null"):
        values: list[int] = []
    elif op in ("in", "not_in"):
        values = draw(st.lists(st.integers(-3, 3), min_size=1, max_size=3, unique=True))
    else:
        values = [draw(st.integers(-3, 3))]
    return Filter(dimension=dimension, op=op, values=values)


def _metamorphic_nodes(depth: int) -> st.SearchStrategy[BoolExpr | Filter]:
    if depth == 0:
        return _metamorphic_leaves()
    return st.one_of(_metamorphic_leaves(), _metamorphic_predicates(depth))


@st.composite
def _metamorphic_predicates(draw: st.DrawFn, depth: int = 3) -> BoolExpr:
    op = draw(st.sampled_from(_METAMORPHIC_BOOLEAN_OPS))
    arity = 1 if op == "not" else 2
    children = draw(st.lists(_metamorphic_nodes(depth - 1), min_size=arity, max_size=arity))
    return BoolExpr(op=op, children=children)


def _metamorphic_extra_rows() -> st.SearchStrategy[tuple[_MetamorphicRow, ...]]:
    nullable = st.one_of(st.none(), st.integers(-3, 3))
    return st.lists(
        st.builds(
            _MetamorphicRow,
            tenant=st.sampled_from(("visible", "hidden")),
            x=nullable,
            y=nullable,
            value=st.one_of(st.none(), st.integers(-9, 9)),
        ),
        max_size=16,
    ).map(tuple)


def _evaluate_membership(predicate: BoolExpr | Filter, row: _MetamorphicRow) -> bool | None:
    """Independent SQL 3VL over fixture values; never consult CNF or emitted SQL."""
    if isinstance(predicate, BoolExpr):
        children = [_evaluate_membership(child, row) for child in predicate.children]
        if predicate.op == "not":
            return None if children[0] is None else not children[0]
        if predicate.op == "and":
            if False in children:
                return False
            return None if None in children else True
        if True in children:
            return True
        return None if None in children else False

    match predicate.dimension:
        case "metamorphic.x":
            value = row.x
        case "metamorphic.y":
            value = row.y
        case "metamorphic.value":
            value = row.value
        case _:
            raise AssertionError(f"Unexpected fixture dimension: {predicate.dimension}")
    if predicate.op == "is_null":
        return value is None
    if predicate.op == "not_null":
        return value is not None
    if value is None:
        return None
    values = predicate.values
    assert all(isinstance(item, int) and not isinstance(item, bool) for item in values)
    if predicate.op == "in":
        return value in values
    if predicate.op == "not_in":
        return value not in values
    scalar = values[0]
    assert isinstance(scalar, int)
    match predicate.op:
        case "eq":
            return value == scalar
        case "neq":
            return value != scalar
        case "gt":
            return value > scalar
        case "lt":
            return value < scalar
        case "gte":
            return value >= scalar
        case "lte":
            return value <= scalar
        case _:
            raise AssertionError(f"Unexpected fixture operator: {predicate.op}")


@pytest.fixture(scope="module")
def metamorphic_catalog(backend: _Backend) -> dict[str, Cube]:
    table = f"{backend.prefix}metamorphic_rows"
    if backend.dialect == Dialect.CLICKHOUSE:
        backend.setup(
            f"CREATE TABLE {table} (tenant String, x Nullable(Int32), "
            "y Nullable(Int32), v Nullable(Int32)) ENGINE=Memory"
        )
    else:
        backend.setup(f"CREATE TABLE {table} (tenant VARCHAR, x INTEGER, y INTEGER, v INTEGER)")
    cube = Cube(
        name="metamorphic",
        table=table,
        alias="m",
        dialect=backend.dialect,
        tenancy="discriminator",
        tenancy_columns=["tenant"],
        dimensions=[
            Dimension(name="x", sql="{m}.x", type="number"),
            Dimension(name="y", sql="{m}.y", type="number"),
            Dimension(name="value", sql="{m}.v", type="number"),
        ],
        measures=[
            Measure(name="total", sql="{m}.v", agg="sum"),
            Measure(name="nonnull", sql="{m}.v", agg="count"),
            Measure(name="mean", sql="{m}.v", agg="avg"),
        ],
    )
    return {cube.name: cube}


def _load_metamorphic_rows(backend: _Backend, rows: tuple[_MetamorphicRow, ...]) -> None:
    # Reset only this fixture's disposable table. Values are generated integers,
    # NULLs and the two fixed tenant labels, not caller/catalog SQL.
    table = f"{backend.prefix}metamorphic_rows"
    backend.setup(f"TRUNCATE TABLE {table}")
    literals = [
        "('"
        + row.tenant
        + "',"
        + ",".join("NULL" if value is None else str(value) for value in row.projection())
        + ")"
        for row in rows
    ]
    if literals:
        backend.setup(f"INSERT INTO {table} VALUES " + ",".join(literals))


def _compile_metamorphic_pair(
    query: SemanticQuery, catalog: dict[str, Cube]
) -> tuple[CompiledQuery, CompiledQuery]:
    assert query.where is not None
    normalized = to_logical_plan(query, catalog)
    # Lowering already normalizes. Restore the supplied tree for an actual
    # before/after execution comparison, rather than normalize both sides.
    original = dataclasses.replace(normalized, filters=[Predicate(expr=query.where)])
    return (
        compile_plan(original, catalog, viewer=_METAMORPHIC_VIEWER),
        compile_plan(normalized, catalog, viewer=_METAMORPHIC_VIEWER),
    )


def _metamorphic_partitions(compiled: CompiledQuery) -> tuple[Select, Select, Select]:
    """Keep source authorization and bindings; vary only the outer predicate."""
    original = parse_one(compiled.sql, read=dialect_for(compiled.dialect))
    assert isinstance(original, Select)
    where = original.args.get("where")
    assert isinstance(where, Where)
    predicate = where.this
    assert isinstance(predicate, Expression)
    false = original.copy()
    false.set("where", Where(this=Not(this=Paren(this=predicate.copy()))))
    unknown = original.copy()
    # Parenthesize the WHOLE compound predicate. NOT(p OR NOT p) stays
    # UNKNOWN, and therefore cannot select this partition.
    unknown.set("where", Where(this=Is(this=Paren(this=predicate.copy()), expression=Null())))
    return original, false, unknown


def _metamorphic_bag(
    backend: _Backend, sql: str, params: dict[str, Any]
) -> Counter[tuple[object, ...]]:
    return Counter(tuple(row) for row in backend.adapter.execute(sql, params).rows)


_COMPOUND_NULL_PREDICATE = BoolExpr(
    op="or",
    children=[
        Filter(dimension="metamorphic.x", op="eq", values=[1]),
        Filter(dimension="metamorphic.y", op="neq", values=[1]),
    ],
)
_DISTRIBUTED_PREDICATE = BoolExpr(
    op="or",
    children=[
        BoolExpr(
            op="and",
            children=[
                Filter(dimension="metamorphic.x", op="gte", values=[-1]),
                Filter(dimension="metamorphic.y", op="not_null"),
            ],
        ),
        BoolExpr(
            op="and",
            children=[
                Filter(dimension="metamorphic.x", op="lte", values=[0]),
                Filter(dimension="metamorphic.y", op="not_in", values=[0, 1]),
            ],
        ),
    ],
)
_NEGATED_MEMBERSHIP_PREDICATE = BoolExpr(
    op="not",
    children=[
        BoolExpr(
            op="or",
            children=[
                Filter(dimension="metamorphic.x", op="in", values=[-1, 1]),
                BoolExpr(
                    op="not",
                    children=[Filter(dimension="metamorphic.y", op="is_null")],
                ),
            ],
        ),
    ],
)


@settings(
    max_examples=32,
    derandomize=True,
    database=None,
    deadline=None,
    phases=(Phase.explicit, Phase.generate),
    report_multiple_bugs=False,
)
@given(predicate=_metamorphic_predicates(), extra_rows=_metamorphic_extra_rows())
@example(predicate=_COMPOUND_NULL_PREDICATE, extra_rows=())
@example(predicate=_DISTRIBUTED_PREDICATE, extra_rows=())
@example(predicate=_NEGATED_MEMBERSHIP_PREDICATE, extra_rows=())
def test_bounded_metamorphic_cnf_and_ternary_bag_reconstruction(
    backend: _Backend,
    metamorphic_catalog: dict[str, Cube],
    predicate: BoolExpr,
    extra_rows: tuple[_MetamorphicRow, ...],
) -> None:
    rows = _AUTHORIZED_WITNESSES + extra_rows + _UNAUTHORIZED_WITNESSES
    _load_metamorphic_rows(backend, rows)
    query = SemanticQuery(
        dimensions=["metamorphic.x", "metamorphic.y", "metamorphic.value"],
        where=predicate,
        ungrouped=True,
        limit=100,  # Nonbinding: at most 24 fixture rows. Not a LIMIT rewrite.
    )
    original, normalized = _compile_metamorphic_pair(query, metamorphic_catalog)
    authorized = [row for row in rows if row.tenant == "visible"]
    expected = {
        truth: Counter(
            row.projection() for row in authorized if _evaluate_membership(predicate, row) is truth
        )
        for truth in (True, False, None)
    }
    true_bag = _metamorphic_bag(backend, original.sql, original.params)
    assert true_bag == expected[True]
    assert _metamorphic_bag(backend, normalized.sql, normalized.params) == expected[True]

    # Compile separately: reusing the predicate's bindings would send unused
    # parameters to the baseline (which DuckDB correctly rejects).
    baseline = compile_plan(
        to_logical_plan(query.model_copy(update={"where": None}), metamorphic_catalog),
        metamorphic_catalog,
        viewer=_METAMORPHIC_VIEWER,
    )
    baseline_bag = _metamorphic_bag(backend, baseline.sql, baseline.params)
    assert baseline_bag == Counter(row.projection() for row in authorized)
    partitions = _metamorphic_partitions(original)
    dialect = dialect_for(backend.dialect)
    for truth, branch in zip((False, None), partitions[1:], strict=True):
        assert (
            _metamorphic_bag(backend, branch.sql(dialect=dialect), original.params)
            == expected[truth]
        )
    # Execute UNION ALL itself, with subqueries retaining each nonbinding LIMIT;
    # Python concatenation, sets or count equality would miss bag regressions.
    wrapped = [
        Select(expressions=[Star()]).from_(branch.subquery(alias=f"tlp_{index}"))
        for index, branch in enumerate(partitions)
    ]
    reconstructed = Union(
        this=Union(this=wrapped[0], expression=wrapped[1], distinct=False),
        expression=wrapped[2],
        distinct=False,
    )
    assert (
        _metamorphic_bag(backend, reconstructed.sql(dialect=dialect), original.params)
        == baseline_bag
    )


def _assert_metamorphic_mean_state(
    result: list[dict[str, Any]], rows: collections.abc.Sequence[_MetamorphicRow]
) -> tuple[Decimal, int]:
    values = [row.value for row in rows if row.value is not None]
    expected_total = sum(values)
    assert len(result) == 1
    state = result[0]
    count = Decimal(str(state["nonnull"]))
    assert count == len(values)
    if not values:
        # Backends differ on SUM(all-NULL/empty). Zero non-NULL count
        # makes its additive state neutral without treating AVG as zero.
        assert state["mean"] is None
        return Decimal(0), 0
    total = Decimal(str(state["total"]))
    assert total == expected_total
    assert float(state["mean"]) == pytest.approx(float(Fraction(expected_total, len(values))))
    return total, len(values)


_UNEVEN_MEAN_PREDICATE = BoolExpr(
    op="or",
    children=[
        Filter(dimension="metamorphic.x", op="gt", values=[0]),
        Filter(dimension="metamorphic.y", op="lt", values=[0]),
    ],
)
_UNEVEN_MEAN_ROWS = (
    _MetamorphicRow("visible", 1, 0, 2),
    _MetamorphicRow("visible", 1, 0, 2),
    _MetamorphicRow("visible", 1, 0, 8),
    _MetamorphicRow("visible", -1, 0, 20),
    _MetamorphicRow("visible", None, 0, 10),
    _MetamorphicRow("visible", None, 0, None),
)


@settings(
    max_examples=16,
    derandomize=True,
    database=None,
    deadline=None,
    phases=(Phase.explicit, Phase.generate),
    report_multiple_bugs=False,
)
@given(
    predicate=_metamorphic_predicates(),
    rows=_metamorphic_extra_rows().map(lambda rows: _AUTHORIZED_WITNESSES + rows),
)
@example(predicate=_UNEVEN_MEAN_PREDICATE, rows=())
@example(
    predicate=_UNEVEN_MEAN_PREDICATE,
    rows=(
        _MetamorphicRow("visible", 1, 0, None),
        _MetamorphicRow("visible", 1, 0, None),
        _MetamorphicRow("visible", None, 0, None),
    ),
)
@example(predicate=_UNEVEN_MEAN_PREDICATE, rows=_UNEVEN_MEAN_ROWS)
def test_bounded_metamorphic_mean_recombines_sum_and_nonnull_count(
    backend: _Backend,
    metamorphic_catalog: dict[str, Cube],
    predicate: BoolExpr,
    rows: tuple[_MetamorphicRow, ...],
) -> None:
    _load_metamorphic_rows(backend, rows + _UNAUTHORIZED_WITNESSES)
    authorized = [row for row in rows if row.tenant == "visible"]
    query = SemanticQuery(
        measures=["metamorphic.total", "metamorphic.nonnull", "metamorphic.mean"],
        where=predicate,
    )
    original, normalized = _compile_metamorphic_pair(query, metamorphic_catalog)
    true_rows = [row for row in authorized if _evaluate_membership(predicate, row) is True]
    _assert_metamorphic_mean_state(backend.rows(normalized), true_rows)
    baseline = compile_plan(
        to_logical_plan(query.model_copy(update={"where": None}), metamorphic_catalog),
        metamorphic_catalog,
        viewer=_METAMORPHIC_VIEWER,
    )
    baseline_rows = backend.rows(baseline)
    overall_total, overall_count = _assert_metamorphic_mean_state(baseline_rows, authorized)
    total, count = _assert_metamorphic_mean_state(backend.rows(original), true_rows)
    dialect = dialect_for(backend.dialect)
    for truth, branch in zip((False, None), _metamorphic_partitions(original)[1:], strict=True):
        compiled_branch = dataclasses.replace(
            original, sql=branch.sql(dialect=dialect), binding_requirements=None
        )
        members = [row for row in authorized if _evaluate_membership(predicate, row) is truth]
        partial_total, partial_count = _assert_metamorphic_mean_state(
            backend.rows(compiled_branch), members
        )
        total += partial_total
        count += partial_count
    assert total == overall_total
    assert count == overall_count
    recombined = Fraction(total) / count if count else None
    values = [row.value for row in authorized if row.value is not None]
    independent_mean = Fraction(sum(values), len(values)) if values else None
    assert recombined == independent_mean
    if recombined is None:
        assert baseline_rows[0]["mean"] is None
    else:
        assert float(baseline_rows[0]["mean"]) == pytest.approx(float(recombined))


@pytest.mark.parametrize("backend", [Dialect.POSTGRES], indirect=True)
@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("empty", [False, True])
def test_postgres_name_and_oid_survive_native_metadata_materialization(
    backend: _Backend, mode: str, empty: bool
) -> None:
    from semql.federate import FederationMode

    table = f"{backend.prefix}catalog_scalars_{mode}_{int(empty)}"
    backend.setup(f"CREATE TABLE {table} (label name, object_id oid)")
    if not empty:
        backend.setup(f"INSERT INTO {table} VALUES ('native-name', '4000000000'::oid)")
    lookup = Cube(
        name="scalar_lookup",
        table="scalar_lookup",
        alias="sl",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{sl}.id", type="number"),
            Dimension(name="category", sql="{sl}.category", type="string"),
        ],
    )
    facts = Cube(
        name="native_scalars",
        table=table,
        alias="ns",
        dialect=Dialect.POSTGRES,
        dimensions=[
            Dimension(name="label", sql="{ns}.label", type="string"),
            Dimension(name="object_id", sql="{ns}.object_id", type="number"),
        ],
        measures=[Measure(name="n", sql="*", agg="count")],
        joins=[Join(to="scalar_lookup", on="{ns}.object_id = {sl}.id", relationship="many_to_one")],
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE scalar_lookup (id BIGINT, category VARCHAR)")
        connection.execute("INSERT INTO scalar_lookup VALUES (4000000000, 'matched')")
        engine = Engine(merge_engine=DuckDBMergeEngine())
        engine.register(Dialect.POSTGRES, backend.adapter)
        engine.register(Dialect.DUCKDB, DuckDBAdapter(connection))
        plan = compile_federated_query(
            SemanticQuery(
                dimensions=[
                    "native_scalars.label",
                    "native_scalars.object_id",
                    "scalar_lookup.category",
                ],
                measures=["native_scalars.n"],
            ),
            {facts.name: facts, lookup.name: lookup},
            mode=cast(FederationMode, mode),
        )
        assert list(engine.run(plan).rows) == (
            [] if empty else [("native-name", 4000000000, "matched", 1)]
        )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("size_hint", [None, 1, 10_001])
@pytest.mark.parametrize(
    ("filters", "expected", "strategy"),
    [
        (
            [Filter(dimension="customers.tier", op="is_null")],
            [(3, 30, 1), (5, 50, 1), (6, 60, 1)],
            "bridge_merge",
        ),
        (
            [Filter(dimension="customers.tier", op="not_null")],
            [(1, 10, 2), (2, 20, 1), (4, 40, 1)],
            None,
        ),
        (
            [Filter(dimension="customers.tier", op="eq", values=["gold"])],
            [(1, 10, 2), (4, 40, 1)],
            "semi_join",
        ),
        (
            [
                Filter(dimension="customers.tier", op="is_null"),
                Filter(dimension="customers.company_id", op="eq", values=[100]),
            ],
            [(3, 30, 1)],
            None,
        ),
    ],
    ids=["null-extension", "not-null", "equality", "null-with-rejecting-scope"],
)
def test_autoplan_hints_preserve_native_left_lookup_bag_and_null_fact_keys(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    size_hint: int | None,
    filters: list[Filter],
    expected: list[tuple[int, int, int]],
    strategy: str | None,
) -> None:
    from semql.autoplan import autoplan
    from semql.federate import FederationMode
    from semql.semijoin import compile_semi_join_query
    from semql_engine import run_semi_join

    original, _engine = residual_sources
    catalog = dict(original)
    catalog["customers"] = catalog["customers"].model_copy(update={"size_hint": size_hint})
    catalog["residual_facts"] = catalog["residual_facts"].model_copy(
        update={"table": "autoplan_facts"}
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE autoplan_facts (id INTEGER, customer_id INTEGER, amount DOUBLE)"
        )
        connection.execute(
            "INSERT INTO autoplan_facts VALUES "
            "(1,10,5),(1,10,5),(2,11,20),(3,12,30),(4,13,40),(5,99,50),(6,NULL,60)"
        )
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        query = SemanticQuery(
            dimensions=["residual_facts.id"],
            measures=["residual_facts.amount", "residual_facts.n"],
            filters=filters,
        )
        ordinary = engine.run(
            compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
        )
        planned = autoplan(query, catalog)
        expected_strategy = strategy or ("bridge_merge" if size_hint == 10_001 else "semi_join")
        assert [decision.strategy for decision in planned.decisions] == [expected_strategy]
        if planned.query.semi_joins:
            result = run_semi_join(
                compile_semi_join_query(planned.query, catalog, mode=cast(FederationMode, mode)),
                engine,
            )
        else:
            result = engine.run(
                compile_federated_query(planned.query, catalog, mode=cast(FederationMode, mode))
            )
        # Fixed independent membership, multiplicity AND numeric oracles, not
        # just agreement between two implementations of the same rewrite.
        assert Counter(tuple(row) for row in result.rows) == Counter(expected)
        assert Counter(tuple(row) for row in ordinary.rows) == Counter(expected)
        assert sum(row[1] for row in result.rows) == sum(row[1] for row in expected)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("tail", ["none", "having-pass", "having-reject", "limit-zero", "offset"])
def test_native_absent_lookup_scalar_identity_agrees_across_autoplan_hints(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    grouped: bool,
    tail: str,
) -> None:
    from semql.autoplan import autoplan
    from semql.federate import FederationMode
    from semql.semijoin import compile_semi_join_query
    from semql_engine import run_semi_join

    original, engine = residual_sources
    query = SemanticQuery(
        dimensions=["residual_facts.id"] if grouped else [],
        measures=["residual_facts.n", "residual_facts.amount"],
        filters=[Filter(dimension="customers.id", op="gt", values=[1000])],
        having=[
            Filter(
                dimension="residual_facts.n",
                op="eq",
                values=[0 if tail == "having-pass" else 1],
            )
        ]
        if tail in ("having-pass", "having-reject")
        else [],
        limit=0 if tail == "limit-zero" else 1 if tail == "offset" else None,
        offset=1 if tail == "offset" else None,
    )
    expected = [] if grouped or tail in ("having-reject", "limit-zero", "offset") else [(0, None)]
    for size_hint in (1, 10_001):
        catalog = dict(original)
        catalog["customers"] = catalog["customers"].model_copy(update={"size_hint": size_hint})
        planned = autoplan(query, catalog)
        assert [decision.strategy for decision in planned.decisions] == [
            "semi_join" if size_hint == 1 else "bridge_merge"
        ]
        result = (
            run_semi_join(
                compile_semi_join_query(planned.query, catalog, mode=cast(FederationMode, mode)),
                engine,
            )
            if planned.query.semi_joins
            else engine.run(
                compile_federated_query(planned.query, catalog, mode=cast(FederationMode, mode))
            )
        )
        assert result.rows == expected
        assert result.columns == (["id"] if grouped else []) + ["n", "amount"]
        assert [meta.name for meta in result.column_meta] == result.columns
        assert result.analysis is not None
        assert [output.sql_alias for output in result.analysis.outputs] == result.columns


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("op", ["in", "not_in"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("mask_case", ["unmasked", "null", "constant"])
def test_native_empty_semi_join_foreign_binding_keeps_scalar_and_missing_lookup_semantics(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    op: Literal["in", "not_in"],
    grouped: bool,
    mask_case: str,
) -> None:
    from semql import SemiJoin, compile_semi_join_query
    from semql.federate import FederationMode
    from semql_engine import run_semi_join

    original, engine = residual_sources
    catalog = dict(original)
    customers = catalog["customers"]
    if mask_case != "unmasked":
        catalog["customers"] = customers.model_copy(
            update={
                "dimensions": [
                    dimension.model_copy(
                        update={
                            "required_roles": ["reader"],
                            "mask_roles": ["reader"],
                            "mask_value": "'HIDDEN'" if mask_case == "constant" else None,
                        }
                    )
                    if dimension.name == "region"
                    else dimension
                    for dimension in customers.dimensions
                ]
            }
        )
    binding = "customers.region" if mask_case == "unmasked" else "customers.id"
    query = SemanticQuery(
        dimensions=["residual_facts.id"] if grouped else [],
        measures=["residual_facts.n", "residual_facts.amount"],
        semi_joins=[
            SemiJoin(
                dimension=binding,
                op=op,
                select=binding,
                source=SemanticQuery(
                    dimensions=[binding],
                    filters=[Filter(dimension="customers.id", op="gt", values=[1000])],
                ),
            )
        ],
        where=BoolExpr(
            op="or",
            children=[
                Filter(dimension="customers.region", op="is_null"),
                Filter(dimension="customers.region", op="not_null"),
            ],
        )
        if mask_case != "unmasked"
        else None,
        order=[("residual_facts.id", "asc")] if grouped else [],
    )
    plan = compile_semi_join_query(
        query,
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        mode=cast(FederationMode, mode),
    )
    result = run_semi_join(plan, engine)
    expected: list[tuple[object, ...]]
    if op == "in":
        expected = [] if grouped else [(0, None)]
    else:
        # Fact 5 has no lookup. Empty NOT IN must not turn the LEFT lookup
        # into membership in just the represented customer IDs.
        expected = (
            [(1, 2, 10), (2, 1, 20), (3, 1, 30), (4, 1, 40), (5, 1, 50)] if grouped else [(6, 150)]
        )
    assert result.rows == expected
    assert result.columns == (["id"] if grouped else []) + ["n", "amount"]
    assert [(meta.name, meta.masked) for meta in result.column_meta] == [
        (name, False) for name in result.columns
    ]
    assert result.analysis is not None
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns


@pytest.fixture(scope="module")
def postgres_contains_sources(
    backend: _Backend,
) -> collections.abc.Iterator[tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection]]:
    if backend.dialect != Dialect.POSTGRES:
        pytest.skip("PostgreSQL ILIKE escape-character equivalence")
    labels = [r"a\b", "ab", r"a\_b", "a_b", r"a\%b", "a%b", "plain", None, "g_ld", "gold"]
    table = backend.prefix + "escaped_lookup"
    backend.setup(f"CREATE TABLE {table} (id INTEGER, label VARCHAR)")
    for key, label in enumerate(labels, 1):
        backend.adapter.execute(
            f"INSERT INTO {table} VALUES (%(id)s, %(label)s) RETURNING id",
            {"id": key, "label": label},
        )
    lookup = Cube(
        name="escaped_lookup",
        table=table,
        alias="p",
        dialect=Dialect.POSTGRES,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{p}.id", type="number"),
            Dimension(name="label", sql="{p}.label", type="string"),
        ],
    )
    facts = Cube(
        name="escaped_facts",
        table="escaped_facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
        measures=[Measure(name="n", sql="*", agg="count")],
        joins=[Join(to=lookup.name, on="{f}.id = {p}.id", relationship="many_to_one")],
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE escaped_facts (id INTEGER)")
        connection.execute(
            "INSERT INTO escaped_facts VALUES (1),(1),(2),(3),(4),(5),(6),(7),"
            "(8),(9),(10),(99),(NULL)"
        )
        connection.execute("CREATE TABLE escaped_lookup (id INTEGER, label VARCHAR)")
        connection.executemany(
            "INSERT INTO escaped_lookup VALUES (?, ?)", list(enumerate(labels, 1))
        )
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), Dialect.POSTGRES: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        yield {lookup.name: lookup, facts.name: facts}, engine, connection


@pytest.fixture(scope="module")
def postgres_unicode_sources(
    backend: _Backend,
) -> collections.abc.Iterator[tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection]]:
    if backend.dialect != Dialect.POSTGRES:
        pytest.skip("actual PostgreSQL/DuckDB Unicode ILIKE semantics")
    table = backend.prefix + "unicode_lookup"
    # Keep the PostgreSQL/DuckDB counterexample independent of the database locale.
    backend.setup(f'CREATE TABLE {table} (id INTEGER, label VARCHAR COLLATE "C", visible BOOLEAN)')
    labels = [
        (1, "ı", True),
        (2, "i", True),
        (3, "I", True),
        (4, "İ", True),
        (5, None, True),
        (6, "İ", False),
        (7, "other", True),
    ]
    for key, label, visible in labels:
        backend.adapter.execute(
            f"INSERT INTO {table} VALUES (%(id)s, %(label)s, %(visible)s) RETURNING id",
            {"id": key, "label": label, "visible": visible},
        )
    lookup = Cube(
        name="unicode_lookup",
        table=table,
        alias="p",
        dialect=Dialect.POSTGRES,
        primary_key="id",
        scope="visible",
        dimensions=[
            Dimension(name="id", sql="{p}.id", type="number"),
            Dimension(name="label", sql="{p}.label", type="string"),
            Dimension(name="visible", sql="{p}.visible", type="bool"),
        ],
    )
    facts = Cube(
        name="unicode_facts",
        table="unicode_facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
        measures=[Measure(name="n", sql="*", agg="count")],
        joins=[Join(to=lookup.name, on="{f}.id = {p}.id", relationship="many_to_one")],
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE unicode_facts (id INTEGER)")
        connection.execute(
            "INSERT INTO unicode_facts VALUES (1),(2),(2),(3),(4),(5),(6),(7),(99),(NULL)"
        )
        connection.execute(
            "CREATE TABLE unicode_lookup (id INTEGER, label VARCHAR, visible BOOLEAN)"
        )
        connection.executemany("INSERT INTO unicode_lookup VALUES (?, ?, ?)", labels)
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), Dialect.POSTGRES: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        yield {lookup.name: lookup, facts.name: facts}, engine, connection


def _unicode_visible(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
    return ScopePredicate(sql="{p}.visible = TRUE")


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize(
    ("value", "shape", "scanned_ids", "expected_ids", "oracle_where"),
    [
        ("i", "flat", [1, 2, 3, 4, 5, 7], [2, 2, 3, 4], "p.label ILIKE $pattern"),
        ("İ", "flat", [1, 2, 3, 4, 5, 7], [2, 2, 3, 4], "p.label ILIKE $pattern"),
        ("_", "flat", [1, 2, 3, 4, 5, 7], [1, 2, 2, 3, 4, 7], "p.label ILIKE $pattern"),
        ("i", "not", [1, 2, 3, 4, 5, 7], [1, 7], "NOT (p.label ILIKE $pattern)"),
        (
            "i",
            "mixed-or",
            [1, 2, 3, 4, 5, 7],
            [2, 2, 3, 4, 6, 99, None],
            "p.label ILIKE $pattern OR p.id IS NULL",
        ),
        (
            "i",
            "null-conjunction",
            [1, 2, 3, 4, 5, 7],
            [],
            "p.label ILIKE $pattern AND p.label IS NULL",
        ),
        ("i", "safe-scope", [2, 4, 5], [2, 2, 4], "p.label ILIKE $pattern AND p.id IN (2,4,5)"),
        (
            "i",
            "nested-not",
            [1, 2, 3, 4, 7],
            [1, 7],
            "NOT (p.label ILIKE $pattern OR p.label IS NULL)",
        ),
        (
            "i",
            "boolean-scope",
            [1, 2, 3, 4, 5, 7],
            [2, 2, 3, 4],
            "p.label ILIKE $pattern AND p.visible = TRUE",
        ),
    ],
)
def test_postgres_unicode_contains_preserves_merge_membership_scopes_and_scan(
    backend: _Backend,
    postgres_unicode_sources: tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection],
    mode: Literal["distributive", "raw_rows"],
    value: str,
    shape: str,
    scanned_ids: list[int],
    expected_ids: list[int | None],
    oracle_where: str,
) -> None:
    from semql.autoplan import autoplan
    from semql.federate import FederatedPlan

    catalog, engine, connection = postgres_unicode_sources
    leaf = Filter(dimension="unicode_lookup.label", op="contains", values=[value])
    predicate: Filter | BoolExpr = leaf
    if shape == "not":
        predicate = BoolExpr(op="not", children=[leaf])
    elif shape in ("mixed-or", "null-conjunction", "safe-scope", "boolean-scope"):
        companion = (
            Filter(dimension="unicode_lookup.id", op="is_null")
            if shape == "mixed-or"
            else Filter(dimension="unicode_lookup.label", op="is_null")
            if shape == "null-conjunction"
            else Filter(dimension="unicode_lookup.visible", op="eq", values=[True])
            if shape == "boolean-scope"
            else Filter(dimension="unicode_lookup.id", op="in", values=[2, 4, 5])
        )
        predicate = BoolExpr(op="or" if shape == "mixed-or" else "and", children=[leaf, companion])
    elif shape == "nested-not":
        predicate = BoolExpr(
            op="not",
            children=[
                BoolExpr(
                    op="or",
                    children=[leaf, Filter(dimension="unicode_lookup.label", op="is_null")],
                )
            ],
        )
    query = SemanticQuery(
        dimensions=["unicode_facts.id"],
        measures=["unicode_facts.n"],
        filters=[leaf] if shape == "flat" else [],
        where=predicate if isinstance(predicate, BoolExpr) else None,
    )
    assert autoplan(query, catalog).query is query
    plan = compile_federated_query(
        query,
        catalog,
        mode=mode,
        viewer=AuthContext(viewer_id="reader"),
        scope_fns={"visible": _unicode_visible},
    )
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    foreign = next(
        fragment for fragment in restored.fragments if fragment.dialect == Dialect.POSTGRES
    )
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    index = scanned.columns.index("id")
    assert Counter(row[index] for row in scanned.rows) == Counter(scanned_ids)
    oracle = connection.execute(
        "SELECT f.id FROM unicode_facts f LEFT JOIN "
        "(SELECT * FROM unicode_lookup WHERE visible = TRUE) p ON f.id = p.id "
        f"WHERE {oracle_where}",
        {"pattern": "%" + value + "%"},
    ).fetchall()
    assert Counter(row[0] for row in oracle) == Counter(expected_ids)
    for artifact in (plan, restored):
        result = engine.run(artifact)
        assert Counter({row[0]: int(row[1]) for row in result.rows}) == Counter(expected_ids)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_postgres_unicode_required_contains_refuses_before_io(
    postgres_unicode_sources: tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection],
    mode: Literal["distributive", "raw_rows"],
) -> None:
    from semql.autoplan import autoplan

    original, _engine, _connection = postgres_unicode_sources
    catalog = dict(original)
    catalog["unicode_lookup"] = catalog["unicode_lookup"].model_copy(
        update={"required_filters": ["label"]}
    )
    query = SemanticQuery(
        dimensions=["unicode_facts.id"],
        measures=["unicode_facts.n"],
        filters=[Filter(dimension="unicode_lookup.label", op="contains", values=["i"])],
    )
    assert autoplan(query, catalog).query is query
    with pytest.raises(CompileError, match="requires a filter on 'label'"):
        Engine().run(
            compile_federated_query(
                query,
                catalog,
                mode=mode,
                viewer=AuthContext(viewer_id="reader"),
                scope_fns={"visible": _unicode_visible},
            )
        )


def test_postgres_primary_contains_keeps_native_truth_and_masked_output(
    backend: _Backend,
    postgres_unicode_sources: tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection],
) -> None:
    original, _engine, connection = postgres_unicode_sources
    lookup = original["unicode_lookup"]
    lookup = lookup.model_copy(
        update={
            "dimensions": [
                dim.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": "'REDACTED'",
                    }
                )
                if dim.name == "label"
                else dim
                for dim in lookup.dimensions
            ]
        }
    )
    query = SemanticQuery(
        dimensions=["unicode_lookup.id", "unicode_lookup.label"],
        filters=[Filter(dimension="unicode_lookup.label", op="contains", values=["i"])],
    )
    compiled = compile_query(
        query,
        {lookup.name: lookup},
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        scope_fns={"visible": _unicode_visible},
    )
    rows = backend.rows(CompiledQuery.model_validate(json.loads(json.dumps(compiled.model_dump()))))
    # PostgreSQL's native truth remains native; it is not a merge predicate.
    assert Counter((row["id"], row["label"]) for row in rows) == Counter(
        [(2, "REDACTED"), (3, "REDACTED")]
    )
    assert connection.execute(
        "SELECT id FROM unicode_lookup WHERE visible AND label ILIKE '%i%' ORDER BY id"
    ).fetchall() == [(2,), (3,), (4,)]


@pytest.fixture(scope="module")
def postgres_decimal_sources(
    backend: _Backend,
) -> collections.abc.Iterator[tuple[dict[str, Cube], Engine]]:
    if backend.dialect != Dialect.POSTGRES:
        pytest.skip("actual exact Decimal parameter and residual round-trip")
    table = backend.prefix + "decimal_lookup"
    backend.setup(f"CREATE TABLE {table} (id INTEGER, value NUMERIC(38,18))")
    numbers = [
        (1, Decimal("9007199254740993.100000000000000001")),
        (2, Decimal("9007199254740993.100000000000000002")),
        (3, Decimal("9007199254740992.999999999999999999")),
        (4, Decimal("-9007199254740993.100000000000000001")),
        (5, None),
        (6, Decimal("0.000000000000000001")),
        (7, Decimal("0.000000000000000000")),
    ]
    for key, value in numbers:
        backend.adapter.execute(
            f"INSERT INTO {table} VALUES (%(id)s, %(value)s) RETURNING id",
            {"id": key, "value": value},
        )
    lookup = Cube(
        name="decimal_lookup",
        table=table,
        alias="p",
        dialect=Dialect.POSTGRES,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{p}.id", type="number"),
            Dimension(name="value", sql="{p}.value", type="number"),
        ],
    )
    facts = Cube(
        name="decimal_facts",
        table="decimal_facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
        measures=[
            Measure(name="n", sql="*", agg="count"),
            Measure(name="total", sql="{f}.amount", agg="sum"),
        ],
        joins=[Join(to=lookup.name, on="{f}.id = {p}.id", relationship="many_to_one")],
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE decimal_facts (id INTEGER, amount DECIMAL(38,18))")
        connection.executemany(
            "INSERT INTO decimal_facts VALUES (?, ?)",
            [*numbers, numbers[0], (99, None), (None, None)],
        )
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), Dialect.POSTGRES: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        yield {lookup.name: lookup, facts.name: facts}, engine


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize(
    ("op", "texts", "shape", "expected_ids"),
    [
        ("eq", ["9007199254740993.100000000000000001"], "flat", [1, 1]),
        ("neq", ["9007199254740993.100000000000000001"], "flat", [2, 3, 4, 6, 7]),
        ("gt", ["9007199254740993.100000000000000001"], "flat", [2]),
        ("lt", ["0.000000000000000001"], "flat", [4, 7]),
        ("in", ["9007199254740993.100000000000000001", "0.000000000000000001"], "flat", [1, 1, 6]),
        (
            "not_in",
            ["9007199254740993.100000000000000001", "0.000000000000000001"],
            "flat",
            [2, 3, 4, 7],
        ),
        ("eq", ["9007199254740993.100000000000000001"], "not", [2, 3, 4, 6, 7]),
        (
            "in",
            ["9007199254740993.100000000000000001", "0.000000000000000001"],
            "not",
            [2, 3, 4, 7],
        ),
        ("eq", ["9007199254740993.100000000000000001"], "mixed-or", [1, 1, 99]),
        ("eq", ["9007199254740993.100000000000000001"], "null-or", [1, 1, 5, 99, None]),
        ("eq", ["-9007199254740993.100000000000000001"], "flat", [4]),
    ],
)
def test_exact_decimal_residual_json_executes_losslessly(
    postgres_decimal_sources: tuple[dict[str, Cube], Engine],
    mode: Literal["distributive", "raw_rows"],
    op: FilterOp,
    texts: list[str],
    shape: str,
    expected_ids: list[int | None],
) -> None:
    from semql.federate import FederatedPlan
    from semql_engine.merge.duckdb import render_merge_sql

    catalog, engine = postgres_decimal_sources
    values = [DecimalLiteral(value=text) for text in texts]
    leaf = Filter(dimension="decimal_lookup.value", op=op, values=values)
    predicate: Filter | BoolExpr = leaf
    if shape == "not":
        predicate = BoolExpr(op="not", children=[leaf])
    elif shape in ("mixed-or", "null-or"):
        predicate = BoolExpr(
            op="or",
            children=[
                leaf,
                Filter(dimension="decimal_facts.id", op="eq", values=[99])
                if shape == "mixed-or"
                else Filter(dimension="decimal_lookup.value", op="is_null"),
            ],
        )
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["decimal_facts.id"],
            measures=["decimal_facts.n"],
            filters=[leaf] if shape == "flat" else [],
            where=predicate if isinstance(predicate, BoolExpr) else None,
        ),
        catalog,
        mode=mode,
    )
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    assert restored == plan
    residual_values = [
        value
        for clause in restored.merge_spec.cross_partition_clauses
        for literal in clause
        for value in literal[4]
        if isinstance(value, DecimalLiteral)
    ]
    assert [value.value for value in residual_values] == texts
    _sql, params = render_merge_sql(restored.merge_spec)
    decimals = [value for value in params.values() if isinstance(value, Decimal)]
    assert [value.as_tuple() for value in decimals] == [Decimal(text).as_tuple() for text in texts]
    for artifact in (plan, restored):
        result = engine.run(artifact)
        assert Counter({row[0]: int(row[1]) for row in result.rows}) == Counter(expected_ids)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_exact_decimal_fragment_residual_and_having_share_lossless_json(
    postgres_decimal_sources: tuple[dict[str, Cube], Engine],
    mode: Literal["distributive", "raw_rows"],
) -> None:
    from semql.federate import FederatedPlan

    catalog, engine = postgres_decimal_sources
    high = DecimalLiteral(value="9007199254740993.100000000000000001")
    upper = DecimalLiteral(value="9007199254740993.100000000000000002")
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["decimal_facts.id"],
            measures=["decimal_facts.n", "decimal_facts.total"],
            filters=[Filter(dimension="decimal_lookup.value", op="in", values=[high, upper])],
            having=[Filter(dimension="decimal_facts.total", op="eq", values=[upper])],
        ),
        catalog,
        mode=mode,
    )
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    foreign = next(
        fragment for fragment in restored.fragments if fragment.dialect == Dialect.POSTGRES
    )
    assert all(isinstance(value, Decimal) for value in foreign.params.values())
    assert {value.as_tuple() for value in foreign.params.values()} == {
        Decimal(high.value).as_tuple(),
        Decimal(upper.value).as_tuple(),
    }
    assert tuple(restored.merge_spec.having[0].values) == (upper,)
    for artifact in (plan, restored):
        assert engine.run(artifact).rows == [(2, 1, Decimal(upper.value))]


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize(
    ("value", "shape", "scanned_ids", "expected_ids"),
    [
        (r"a\b", "flat", list(range(1, 11)), [1, 1]),
        (r"a\_b", "flat", list(range(1, 11)), [3, 5]),
        (r"a\%b", "flat", list(range(1, 11)), [1, 1, 3, 5]),
        ("gold", "flat", list(range(1, 11)), [10]),
        ("_", "flat", list(range(1, 11)), [1, 1, 2, 3, 4, 5, 6, 7, 9, 10]),
        (r"a\b", "not", list(range(1, 11)), [2, 3, 4, 5, 6, 7, 9, 10]),
        (r"a\b", "or", list(range(1, 11)), [1, 1, 99, None]),
        (r"a\b", "and", [1, 2, 3], [1, 1]),
    ],
    ids=[
        "backslash",
        "escaped-underscore",
        "escaped-percent",
        "ordinary",
        "wildcard",
        "not",
        "mixed-or",
        "independent-safe-scope",
    ],
)
def test_postgres_contains_escaping_preserves_actual_scan_and_final_bag(
    backend: _Backend,
    postgres_contains_sources: tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection],
    mode: str,
    required: bool,
    value: str,
    shape: str,
    scanned_ids: list[int],
    expected_ids: list[int | None],
) -> None:
    from semql.autoplan import autoplan
    from semql.federate import FederationMode

    original, engine, connection = postgres_contains_sources
    catalog = dict(original)
    catalog["escaped_lookup"] = catalog["escaped_lookup"].model_copy(
        update={"required_filters": ["label"] if required else []}
    )
    contains = Filter(dimension="escaped_lookup.label", op="contains", values=[value])
    predicate: Filter | BoolExpr = contains
    oracle_where = "p.label ILIKE $pattern"
    if shape == "not":
        predicate = BoolExpr(op="not", children=[contains])
        oracle_where = "NOT (p.label ILIKE $pattern)"
    elif shape == "or":
        predicate = BoolExpr(
            op="or", children=[contains, Filter(dimension="escaped_lookup.id", op="is_null")]
        )
        oracle_where = "p.label ILIKE $pattern OR p.id IS NULL"
    elif shape == "and":
        predicate = BoolExpr(
            op="and",
            children=[contains, Filter(dimension="escaped_lookup.id", op="in", values=[1, 2, 3])],
        )
        oracle_where = "p.label ILIKE $pattern AND p.id IN (1,2,3)"
    query = SemanticQuery(
        dimensions=["escaped_facts.id"],
        measures=["escaped_facts.n"],
        filters=[contains] if shape == "flat" else [],
        where=predicate if isinstance(predicate, BoolExpr) else None,
    )
    assert not autoplan(query, catalog).query.semi_joins
    if required:
        with pytest.raises(CompileError, match="requires a filter on 'label'"):
            engine.run(compile_federated_query(query, catalog, mode=cast(FederationMode, mode)))
        return
    plan = compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    index = scanned.columns.index("id")
    assert Counter(int(row[index]) for row in scanned.rows) == Counter(scanned_ids)
    result = engine.run(plan)
    members = Counter({row[0]: int(row[1]) for row in result.rows})
    oracle = connection.execute(
        "SELECT f.id FROM escaped_facts f LEFT JOIN escaped_lookup p ON f.id = p.id "
        f"WHERE {oracle_where}",
        {"pattern": "%" + value + "%"},
    ).fetchall()
    assert members == Counter(row[0] for row in oracle) == Counter(expected_ids)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("shape", ["flat", "not", "mixed-or"])
@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
@pytest.mark.parametrize("value", [r"a\b", "i", "İ", "_"])
def test_protected_postgres_contains_refuses_before_adapter_io(
    postgres_contains_sources: tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection],
    mode: str,
    shape: str,
    mask_value: str | None,
    value: str,
) -> None:
    from semql.errors import FederationError
    from semql.federate import FederationMode

    original, _engine, _connection = postgres_contains_sources
    engine = Engine()
    catalog = dict(original)
    lookup = catalog["escaped_lookup"]
    catalog[lookup.name] = lookup.model_copy(
        update={
            "dimensions": [
                dim.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": mask_value,
                    }
                )
                if dim.name == "label"
                else dim
                for dim in lookup.dimensions
            ]
        }
    )
    leaf = Filter(dimension="escaped_lookup.label", op="contains", values=[value])
    predicate = (
        BoolExpr(op="not", children=[leaf])
        if shape == "not"
        else BoolExpr(
            op="or", children=[leaf, Filter(dimension="escaped_facts.id", op="eq", values=[99])]
        )
    )
    with pytest.raises(FederationError) as error:
        engine.run(
            compile_federated_query(
                SemanticQuery(
                    dimensions=["escaped_facts.id"],
                    measures=["escaped_facts.n"],
                    filters=[leaf] if shape == "flat" else [],
                    where=None if shape == "flat" else predicate,
                ),
                catalog,
                viewer=AuthContext(viewer_id="reader", roles=["reader"]),
                mode=cast(FederationMode, mode),
            )
        )
    assert error.value.reason == "residual_predicate_not_equivalent"
    assert "parameter codec" in str(error.value)
    assert "values=" not in str(error.value)
    if "\\" in value:
        assert value not in str(error.value)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("shape", ["flat", "not", "mixed-or"])
@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
def test_protected_clickhouse_contains_refuses_incompatible_truth_before_adapter_io(
    backend: _Backend,
    operand_sources: tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection],
    mode: str,
    shape: str,
    mask_value: str | None,
) -> None:
    from semql.errors import FederationError
    from semql.federate import FederationMode

    if backend.dialect != Dialect.CLICKHOUSE:
        pytest.skip("ClickHouse literal contains is not the merge ILIKE")
    original, engine, _connection = operand_sources
    catalog = dict(original)
    lookup = catalog["operand_lookup"]
    catalog[lookup.name] = lookup.model_copy(
        update={
            "dimensions": [
                dim.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": mask_value,
                    }
                )
                if dim.name == "label"
                else dim
                for dim in lookup.dimensions
            ]
        }
    )
    leaf = Filter(dimension="operand_lookup.label", op="contains", values=["_"])
    predicate = (
        BoolExpr(op="not", children=[leaf])
        if shape == "not"
        else BoolExpr(
            op="or", children=[leaf, Filter(dimension="operand_facts.id", op="eq", values=[99])]
        )
    )
    with pytest.raises(FederationError) as error:
        engine.run(
            compile_federated_query(
                SemanticQuery(
                    dimensions=["operand_facts.id"],
                    measures=["operand_facts.n"],
                    filters=[leaf] if shape == "flat" else [],
                    where=None if shape == "flat" else predicate,
                ),
                catalog,
                viewer=AuthContext(viewer_id="reader", roles=["reader"]),
                mode=cast(FederationMode, mode),
            )
        )
    assert error.value.reason == "residual_predicate_not_equivalent"
    assert "authorized unmasked field" in str(error.value)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("shape", ["flat", "not", "mixed-or"])
@pytest.mark.parametrize("kind", ["fractional", "Float32", "Decimal(38, 0)"])
def test_protected_clickhouse_numeric_truth_refuses_unproven_codecs_before_io(
    exact_integer_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    shape: str,
    kind: str,
) -> None:
    from semql.autoplan import autoplan
    from semql.errors import FederationError
    from semql.federate import FederationMode

    original, engine = exact_integer_sources
    catalog = dict(original)
    lookup = catalog["integer_lookup"]
    catalog[lookup.name] = lookup.model_copy(
        update={
            "dimensions": [
                dim.model_copy(update={"required_roles": ["reader"], "mask_roles": ["reader"]})
                if dim.name == "signed_id"
                else dim
                for dim in lookup.dimensions
            ]
        }
    )
    dialects: dict[Dialect, DialectStrategy] | None = (
        None if kind == "fractional" else {Dialect.CLICKHOUSE: _CustomNumericClickHouse(kind)}
    )
    leaf = Filter(
        dimension="integer_lookup.signed_id",
        op="neq" if kind == "fractional" else "eq",
        values=(
            [DecimalLiteral(value="9007199254740992.1")]
            if kind == "fractional"
            else [9007199254740993]
        ),
    )
    predicate = (
        BoolExpr(op="not", children=[leaf])
        if shape == "not"
        else BoolExpr(
            op="or", children=[leaf, Filter(dimension="integer_facts.id", op="eq", values=[99])]
        )
    )
    query = SemanticQuery(
        dimensions=["integer_facts.id"],
        measures=["integer_facts.n"],
        filters=[leaf] if shape == "flat" else [],
        where=None if shape == "flat" else predicate,
    )
    assert not autoplan(query, catalog, dialects=dialects).query.semi_joins
    with pytest.raises(FederationError) as error:
        engine.run(
            compile_federated_query(
                query,
                catalog,
                viewer=AuthContext(viewer_id="reader", roles=["reader"]),
                dialects=dialects,
                mode=cast(FederationMode, mode),
            )
        )
    assert error.value.reason == "residual_predicate_not_equivalent"
    assert "9007199254740992" not in str(error.value)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
@pytest.mark.parametrize(
    ("field", "op", "values", "negated", "expected_ids", "oracle_where"),
    [
        ("score", "neq", [20], False, [1, 1, 3, 4, 5, 6, 7], "p.id * 10 <> 20"),
        ("score", "eq", [20], True, [1, 1, 3, 4, 5, 6, 7], "NOT (p.id * 10 = 20)"),
        ("score", "not_null", [], False, [1, 1, 2, 3, 4, 5, 6, 7], "p.id * 10 IS NOT NULL"),
        ("score", "is_null", [], False, [99], "p.id * 10 IS NULL"),
        ("eligible", "eq", [False], False, [1, 1, 2, 5, 7], "(p.a AND p.b) = FALSE"),
        ("eligible", "eq", [False], True, [3], "NOT ((p.a AND p.b) = FALSE)"),
        ("eligible", "is_null", [], False, [4, 6, 99], "(p.a AND p.b) IS NULL"),
        (
            "eligible",
            "is_null",
            [],
            True,
            [1, 1, 2, 3, 5, 7],
            "NOT ((p.a AND p.b) IS NULL)",
        ),
        ("eligible", "not_null", [], True, [4, 6, 99], "NOT ((p.a AND p.b) IS NOT NULL)"),
    ],
)
def test_supported_protected_numeric_boolean_truth_preserves_unknown_and_masks(
    backend: _Backend,
    operand_sources: tuple[dict[str, Cube], Engine, duckdb.DuckDBPyConnection],
    mode: str,
    mask_value: str | None,
    field: str,
    op: FilterOp,
    values: list[int | bool],
    negated: bool,
    expected_ids: list[int],
    oracle_where: str,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("protected residuals require a foreign native backend")
    original, engine, connection = operand_sources
    catalog = dict(original)
    lookup = catalog["operand_lookup"]
    dimensions = [*lookup.dimensions, Dimension(name="score", sql="{p}.id * 10", type="number")]
    catalog[lookup.name] = lookup.model_copy(
        update={
            "dimensions": [
                dim.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": mask_value,
                    }
                )
                if dim.name == field
                else dim
                for dim in dimensions
            ]
        }
    )
    leaf = Filter(dimension=f"operand_lookup.{field}", op=op, values=values)
    query = SemanticQuery(
        dimensions=["operand_facts.id", f"operand_lookup.{field}"],
        measures=["operand_facts.n"],
        filters=[] if negated else [leaf],
        where=BoolExpr(op="not", children=[leaf]) if negated else None,
    )
    plan = compile_federated_query(
        query,
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    protected_index = scanned.columns.index(field)
    assert all(row[protected_index] == ("REDACTED" if mask_value else None) for row in scanned.rows)
    result = engine.run(FederatedPlan.model_validate(plan.model_dump()))
    members = Counter({int(row[0]): int(row[2]) for row in result.rows})
    oracle = connection.execute(
        "SELECT f.id FROM operand_facts f LEFT JOIN operand_lookup p ON f.id = p.id "
        f"WHERE {oracle_where}"
    ).fetchall()
    assert members == Counter(int(row[0]) for row in oracle) == Counter(expected_ids)
    frequencies = Counter(expected_ids)
    assert Counter(tuple(row) for row in result.rows) == Counter(
        (key, "REDACTED" if mask_value and key != 99 else None, count)
        for key, count in frequencies.items()
    )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
@pytest.mark.parametrize(
    ("field", "op", "values", "codec", "expected_ids", "oracle_where"),
    [
        (
            "signed_id",
            "eq",
            [DecimalLiteral(value="9007199254740993")],
            None,
            [2],
            "p.signed_id = 9007199254740993",
        ),
        (
            "unsigned_id",
            "eq",
            [18446744073709551615],
            None,
            [4],
            "p.unsigned_id = 18446744073709551615",
        ),
        (
            "signed_id",
            "not_null",
            [],
            "Float32",
            [1, 1, 2, 3, 4, 5],
            "p.signed_id IS NOT NULL",
        ),
        (
            "signed_id",
            "is_null",
            [],
            "Decimal(38, 0)",
            [99],
            "p.signed_id IS NULL",
        ),
    ],
    ids=["integral-decimal", "unsigned-exact", "custom-codec-not-null", "custom-codec-null"],
)
def test_protected_clickhouse_exact_and_null_truth_retains_supported_numeric_contracts(
    backend: _Backend,
    exact_integer_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    mask_value: str | None,
    field: str,
    op: FilterOp,
    values: list[int | DecimalLiteral],
    codec: str | None,
    expected_ids: list[int],
    oracle_where: str,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    original, engine = exact_integer_sources
    catalog = dict(original)
    lookup = catalog["integer_lookup"]
    catalog[lookup.name] = lookup.model_copy(
        update={
            "dimensions": [
                dim.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": mask_value,
                    }
                )
                if dim.name == field
                else dim
                for dim in lookup.dimensions
            ]
        }
    )
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["integer_facts.id", f"integer_lookup.{field}"],
            measures=["integer_facts.n"],
            filters=[Filter(dimension=f"integer_lookup.{field}", op=op, values=values)],
        ),
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        dialects={Dialect.CLICKHOUSE: _CustomNumericClickHouse(codec)} if codec else None,
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    index = scanned.columns.index(field)
    assert all(row[index] == ("REDACTED" if mask_value else None) for row in scanned.rows)
    result = engine.run(FederatedPlan.model_validate(plan.model_dump()))
    frequencies = Counter(expected_ids)
    assert Counter(tuple(row) for row in result.rows) == Counter(
        (key, "REDACTED" if mask_value and key != 99 else None, count)
        for key, count in frequencies.items()
    )
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}integer_facts f "
        f"LEFT JOIN {backend.prefix}integer_lookup p ON f.id = p.id WHERE {oracle_where}",
        {},
    )
    assert Counter(int(row[0]) for row in oracle.rows) == frequencies


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("shape", ["not-null", "not", "mixed"])
def test_protected_null_truth_stays_compact_with_native_missing_and_real_null_rows(
    backend: _Backend,
    residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    mask_value: str | None,
    width: int,
    shape: str,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    original, engine = residual_sources
    catalog = dict(original)
    lookup = catalog["customers"]
    catalog[lookup.name] = lookup.model_copy(
        update={
            "dimensions": [
                *lookup.dimensions,
                *[
                    Dimension(
                        name=f"wide{i}",
                        sql="{c}.tier",
                        type="string",
                        required_roles=["reader"],
                        mask_roles=["reader"],
                        mask_value=mask_value,
                    )
                    for i in range(width)
                ],
            ]
        }
    )
    wide = BoolExpr(
        op="or",
        children=[Filter(dimension=f"customers.wide{i}", op="not_null") for i in range(width)],
    )
    predicate = wide
    expected = [(1, 10, 2), (2, 20, 1), (4, 40, 1)]
    oracle_where = "c.tier IS NOT NULL"
    if shape == "not":
        predicate = BoolExpr(op="not", children=[wide])
        expected = [(3, 30, 1), (5, 50, 1)]
        oracle_where = "NOT (c.tier IS NOT NULL)"
    elif shape == "mixed":
        predicate = BoolExpr(
            op="and",
            children=[
                BoolExpr(
                    op="or", children=[Filter(dimension="customers.tier", op="is_null"), wide]
                ),
                BoolExpr(
                    op="not",
                    children=[Filter(dimension="customers.tier", op="eq", values=["silver"])],
                ),
            ],
        )
        expected = [(1, 10, 2), (4, 40, 1)]
        oracle_where = "(c.tier IS NULL OR c.tier IS NOT NULL) AND NOT (c.tier = 'silver')"
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["residual_facts.id"],
            measures=["residual_facts.amount", "residual_facts.n"],
            where=predicate,
        ),
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        mode=cast(FederationMode, mode),
    )
    clauses = plan.merge_spec.cross_partition_clauses
    assert sum(len(clause) for clause in clauses) <= width + 2
    assert len(json.dumps(clauses)) < 512 * (width + 2)
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    assert all(value not in ("gold", "silver") for row in scanned.rows for value in row)
    result = engine.run(FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump()))))
    assert Counter(tuple(row) for row in result.rows) == Counter(expected)
    oracle = backend.adapter.execute(
        f"SELECT f.id FROM {backend.prefix}residual_facts f "
        f"LEFT JOIN {backend.prefix}residual_customers c ON f.customer_id = c.id "
        f"WHERE {oracle_where}",
        {},
    )
    assert Counter({int(row[0]): int(row[2]) for row in result.rows}) == Counter(
        int(row[0]) for row in oracle.rows
    )


@pytest.mark.parametrize("backend", [Dialect.POSTGRES], indirect=True)
@pytest.mark.parametrize("shape", ["window", "flat", "where"])
@pytest.mark.parametrize(
    "case",
    [
        "session-clock",
        "submicrosecond-start",
        "submicrosecond-end",
        "implicit-clock",
        "calendar-date",
    ],
)
def test_postgres_time_rollup_requires_physical_clock_and_exact_boundary(
    backend: _Backend, case: str, shape: str
) -> None:
    table = backend.prefix + "review_clock_" + case.replace("-", "_") + "_" + shape
    stored = table + "_daily"
    timestamp = (
        "DATE"
        if case == "calendar-date"
        else "TIMESTAMPTZ"
        if case in ("session-clock", "implicit-clock")
        else "TIMESTAMP"
    )
    backend.setup(f"CREATE TABLE {table} (occurred_at {timestamp}, amount DOUBLE PRECISION)")
    stored_type = "DATE" if case == "calendar-date" else "TIMESTAMP"
    backend.setup(f"CREATE TABLE {stored} (occurred_at_day {stored_type}, amount DOUBLE PRECISION)")
    start, end = "2026-01-01", "2026-01-02"
    if case == "calendar-date":
        source_values = "('2026-01-01',10),('2026-01-02',20)"
        stored_values = source_values
        expected = 10
    elif case == "submicrosecond-end":
        source_values = (
            "('2026-01-01 12:00:00',10),('2026-01-02 00:00:00',20),('2026-01-02 12:00:00',99)"
        )
        stored_values = "('2026-01-01 00:00:00',10),('2026-01-02 00:00:00',119)"
        end = "2026-01-02T00:00:00.0000009"
        expected = 30
    else:
        first = (
            "2026-01-01 00:00:00" if case == "submicrosecond-start" else "2026-01-01 01:00:00+00"
        )
        source_values = f"('{first}',10),('2026-01-01 12:00:00+00',20)"
        stored_values = (
            "('2025-12-31 00:00:00',10),('2026-01-01 00:00:00',20)"
            if case == "implicit-clock"
            else "('2026-01-01 00:00:00',30)"
        )
        if case == "submicrosecond-start":
            start = "2026-01-01T00:00:00.0000009"
        expected = 20
    backend.setup(f"INSERT INTO {table} VALUES {source_values}")
    backend.setup(f"INSERT INTO {stored} VALUES {stored_values}")
    cube = Cube(
        name="timed",
        table=table,
        alias="t",
        dialect=backend.dialect,
        timezone="UTC" if case == "session-clock" else None,
        measures=[Measure(name="amount", sql="{t}.amount", agg="sum")],
        time_dimensions=[
            TimeDimension(
                name="occurred_at",
                sql="{t}.occurred_at",
                type="date" if case == "calendar-date" else "time",
            )
        ],
        rollups=[
            Rollup(
                name="daily",
                physical_table=stored,
                measures=["amount"],
                time_dimension="occurred_at",
                granularity="day",
            )
        ],
    )
    filters = [
        Filter(dimension="timed.occurred_at", op="gte", values=[start]),
        Filter(dimension="timed.occurred_at", op="lt", values=[end]),
    ]
    query = SemanticQuery(
        measures=["timed.amount"],
        time_dimension=TimeWindow(
            dimension="timed.occurred_at", granularity="day", range=(start, end)
        )
        if shape == "window"
        else None,
        filters=filters if shape == "flat" else [],
        where=BoolExpr(op="and", children=filters) if shape == "where" else None,
    )
    previous = next(iter(backend.adapter.execute("SHOW TIME ZONE", {}).rows))[0]
    try:
        backend.setup("SET TIME ZONE 'America/New_York'")
        base = compile_query(query, {"timed": cube.model_copy(update={"rollups": []})})
        # Independent native population/group oracle, not agreement between
        # routes or just an equal grand total hiding a different bucket bag.
        if shape == "window" and case == "session-clock":
            expected_amounts = [30]
        elif shape == "window" and case in ("submicrosecond-end", "implicit-clock"):
            expected_amounts = [10, 20]
        else:
            expected_amounts = [expected]
        base_amounts = [row["amount"] for row in backend.rows(base)]
        assert Counter(base_amounts) == Counter(expected_amounts)
        routed = compile_query(query, {"timed": cube})
        assert Counter(row["amount"] for row in backend.rows(routed)) == Counter(expected_amounts)
        assert routed.applied_rollup == (
            "daily"
            if case == "calendar-date" or (case == "implicit-clock" and shape != "window")
            else None
        )
        if shape == "window" and case in ("session-clock", "implicit-clock"):
            expected_buckets = (
                [(dt.datetime(2026, 1, 1), 30)]
                if case == "session-clock"
                else [
                    (dt.datetime(2025, 12, 31, tzinfo=ZoneInfo("America/New_York")), 10),
                    (dt.datetime(2026, 1, 1, tzinfo=ZoneInfo("America/New_York")), 20),
                ]
            )
            for artifact in (base, routed):
                assert Counter(
                    (row["occurred_at_day"], row["amount"]) for row in backend.rows(artifact)
                ) == Counter(expected_buckets)
        if case.startswith("submicrosecond"):
            endpoint = start if case.endswith("start") else end
            bound = endpoint + "+00:00" if shape == "window" else endpoint
            assert bound in base.params.values()
            assert bound in routed.params.values()
    finally:
        backend.adapter.execute(
            "SELECT set_config('TimeZone', %(zone)s, false)", {"zone": previous}
        )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("side", ["primary", "foreign"])
@pytest.mark.parametrize("mask_value", [None, "'A'"])
def test_bridge_mask_refuses_instead_of_changing_native_membership(
    backend: _Backend, mode: str, side: str, mask_value: str | None
) -> None:
    from semql import SemiJoin, compile_semi_join_query
    from semql.autoplan import autoplan
    from semql.errors import FederationError
    from semql.federate import FederationMode

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("requires a native bridge")

    def key(name: str, sql: str, masked: bool) -> Dimension:
        return Dimension(
            name=name,
            sql=sql,
            type="string",
            required_roles=["reader"] if masked else [],
            mask_roles=["reader"] if masked else [],
            mask_value=mask_value if masked else None,
        )

    lookup = Cube(
        name="lookup",
        table=backend.prefix + "regions",
        alias="l",
        dialect=backend.dialect,
        primary_key="id",
        dimensions=[
            key("id", "{l}.id", side == "foreign"),
            Dimension(name="label", sql="{l}.label", type="string"),
        ],
    )
    facts = Cube(
        name="facts",
        table="facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        dimensions=[key("key", "{f}.key", side == "primary")],
        measures=[Measure(name="total", sql="{f}.amount", agg="sum")],
        joins=[Join(to="lookup", relationship="many_to_one", on="{f}.key = {l}.id")],
    )
    viewer = AuthContext(viewer_id="reader", roles=["reader"])
    # All four public paths must refuse before a plan can reach an adapter.
    # Independent underlying membership: A/B -> Shared, total 10 + 40 = 50.
    bridge_query = SemanticQuery(dimensions=["lookup.label"], measures=["facts.total"])
    with pytest.raises(FederationError) as error:
        compile_federated_query(
            bridge_query,
            {"facts": facts, "lookup": lookup},
            viewer=viewer,
            mode=cast(FederationMode, mode),
        )
    assert error.value.reason == "masked_bridge_key"
    for hint in (1, 10_001):
        catalog = {"facts": facts, "lookup": lookup.model_copy(update={"size_hint": hint})}
        query = SemanticQuery(
            measures=["facts.total"],
            filters=[Filter(dimension="lookup.label", op="not_null")],
        )
        planned = autoplan(query, catalog)
        assert [decision.strategy for decision in planned.decisions] == [
            "semi_join" if hint == 1 else "bridge_merge"
        ]
        with pytest.raises(FederationError) as error:
            if planned.query.semi_joins:
                compile_semi_join_query(
                    planned.query, catalog, viewer=viewer, mode=cast(FederationMode, mode)
                )
            else:
                compile_federated_query(
                    planned.query, catalog, viewer=viewer, mode=cast(FederationMode, mode)
                )
        assert error.value.reason == "masked_bridge_key"
    staged = SemanticQuery(
        measures=["facts.total"],
        semi_joins=[
            SemiJoin(
                dimension="facts.key",
                select="lookup.id",
                source=SemanticQuery(dimensions=["lookup.id"]),
            )
        ],
    )
    with pytest.raises(FederationError) as error:
        compile_semi_join_query(
            staged,
            {"facts": facts, "lookup": lookup},
            viewer=viewer,
            mode=cast(FederationMode, mode),
        )
    assert error.value.reason == "masked_bridge_key"


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("control", ["no_viewer", "authorized", "nonkey_mask"])
def test_native_bridge_keeps_unmasked_identity_and_masked_nonkey_outputs(
    backend: _Backend, mode: str, control: str
) -> None:
    from semql import SemiJoin, compile_semi_join_query
    from semql.federate import FederatedPlan, FederationMode
    from semql_engine import run_semi_join

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("requires a native bridge")
    lookup = Cube(
        name="lookup",
        table=backend.prefix + "regions",
        alias="l",
        dialect=backend.dialect,
        dimensions=[
            Dimension(
                name="id",
                sql="{l}.id",
                type="string",
                aliases=["identifier"],
                required_roles=["reader", "admin"],
                mask_roles=[] if control == "nonkey_mask" else ["reader"],
            ),
            Dimension(
                name="label",
                sql="{l}.label",
                type="string",
                required_roles=["reader", "admin"],
                mask_roles=["reader"] if control == "nonkey_mask" else [],
                mask_value="'HIDDEN'",
            ),
        ],
    )
    facts = Cube(
        name="facts",
        table="facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="key", sql="{f}.key", type="string")],
        measures=[Measure(name="total", sql="{f}.amount", agg="sum")],
        joins=[Join(to="lookup", relationship="many_to_one", on="{f}.key = {l}.id")],
    )
    viewer = (
        None
        if control == "no_viewer"
        else AuthContext(
            viewer_id="viewer", roles=["admin" if control == "authorized" else "reader"]
        )
    )
    with duckdb.connect(":memory:") as local:
        local.execute("CREATE TABLE facts (key VARCHAR, amount DOUBLE)")
        local.execute("INSERT INTO facts VALUES ('A',10),('B',40)")
        query = SemanticQuery(dimensions=["lookup.label"], measures=["facts.total"])
        plan = compile_federated_query(
            query,
            {"facts": facts, "lookup": lookup},
            viewer=viewer,
            mode=cast(FederationMode, mode),
        )
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(local), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
        label = "HIDDEN" if control == "nonkey_mask" else "Shared"
        assert engine.run(restored).rows == [(label, 50)]
        staged = compile_semi_join_query(
            SemanticQuery(
                measures=["facts.total"],
                semi_joins=[
                    SemiJoin(
                        dimension="facts.key",
                        select="lookup.identifier",
                        source=SemanticQuery(
                            dimensions=["lookup.identifier"],
                            aliases={"exported": "lookup.identifier"},
                            filters=[Filter(dimension="lookup.label", op="eq", values=["Shared"])],
                        ),
                    )
                ],
            ),
            {"facts": facts, "lookup": lookup},
            viewer=viewer,
            mode=cast(FederationMode, mode),
        )
        assert run_semi_join(staged, engine).rows == [(50,)]


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("listing", [False, True])
def test_row_preserving_lookup_does_not_read_collapsed_rollup(
    backend: _Backend, multiplying_lookup: Cube, mode: str, listing: bool
) -> None:
    from semql.autoplan import autoplan
    from semql.federate import FederatedPlan, FederationMode

    table = backend.prefix + "bag_rollup_" + mode + str(int(listing))
    suffix = " ENGINE=Memory" if backend.dialect == Dialect.CLICKHOUSE else ""
    backend.setup(
        f"CREATE TABLE {table}{suffix} AS SELECT DISTINCT id, label FROM {multiplying_lookup.table}"
    )
    lookup = multiplying_lookup.model_copy(
        update={
            "rollups": [Rollup(name="collapsed", physical_table=table, dimensions=["id", "label"])]
        }
    )
    with duckdb.connect(":memory:") as local:
        local.execute("CREATE TABLE bag_facts (id INTEGER, amount DOUBLE)")
        local.execute("INSERT INTO bag_facts VALUES (1,10),(2,40)")
        query = SemanticQuery(
            dimensions=["bag_facts.id", "bag_lookup.label"] if listing else [],
            measures=[]
            if listing
            else ["bag_facts.amount", "bag_facts.n", "bag_facts.nonnull", "bag_facts.mean"],
            filters=[Filter(dimension="bag_lookup.label", op="not_null")],
            ungrouped=listing,
            limit=10 if listing else None,
        )
        catalog = {"bag_facts": _bag_facts_cube(), "bag_lookup": lookup}
        planned = autoplan(query, catalog)
        plan = compile_federated_query(
            planned.query,
            catalog,
            mode=cast(FederationMode, mode),
        )
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(local), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
        # Each of the two facts has two real lookup occurrences. Full bags,
        # not distinct output grain, determine SUM/COUNT/non-NULL COUNT/AVG.
        expected = [(1, "X"), (1, "X"), (2, "Y"), (2, "Z")] if listing else [(100, 4, 4, 25)]
        assert Counter(engine.run(restored).rows) == Counter(expected)
        assert all(fragment.applied_rollup is None for fragment in plan.fragments)
        grouped = compile_query(
            SemanticQuery(dimensions=["bag_lookup.id", "bag_lookup.label"]), {"bag_lookup": lookup}
        )
        assert grouped.applied_rollup == "collapsed"
        assert Counter((row["id"], row["label"]) for row in backend.rows(grouped)) == Counter(
            set(_BAG_LOOKUP_ROWS)
        )


@pytest.mark.parametrize("masked", [False, True])
def test_avg_component_declaration_does_not_resolve_real_measure(
    backend: _Backend, masked: bool
) -> None:
    from semql.federate import FederatedPlan

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("requires native foreign fragments")
    lookup = Cube(
        name="lookup",
        table=backend.prefix + "regions",
        alias="l",
        dialect=backend.dialect,
        dimensions=[
            Dimension(name="id", sql="{l}.id", type="string"),
            Dimension(name="label", sql="{l}.label", type="string"),
        ],
    )
    facts = Cube(
        name="facts",
        table="facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        dimensions=[
            Dimension(
                name="key",
                sql="{f}.key",
                type="string",
                aliases=["mean__avg_sum_", "selected_mean__avg_count"],
            ),
        ],
        time_dimensions=[TimeDimension(name="mean__avg_count_", sql="{f}.occurred_at")],
        segments=[Segment(name="selected_mean__avg_sum", sql="{f}.amount > 0")],
        measures=[
            Measure(name="mean", sql="{f}.amount", agg="avg", unit="currency"),
            Measure(
                name="selected_mean",
                sql="{f}.amount",
                agg="avg",
                filter="{f}.amount > 10",
                unit="currency",
                required_roles=["reader"],
                mask_roles=["reader"] if masked else [],
                mask_value="'HIDDEN'",
            ),
            Measure(name="mean__avg_sum", sql="{f}.amount * 10", agg="sum"),
            Measure(name="mean__avg_count", sql="{f}.amount * 100", agg="sum"),
        ],
        joins=[Join(to="lookup", relationship="many_to_one", on="{f}.key = {l}.id")],
    )
    with duckdb.connect(":memory:") as local:
        local.execute("CREATE TABLE facts (key VARCHAR, amount DOUBLE, occurred_at TIMESTAMP)")
        local.execute("INSERT INTO facts VALUES ('A',10,NULL),('B',40,NULL),('B',NULL,NULL)")
        query = SemanticQuery(
            dimensions=["lookup.label"],
            measures=[
                "facts.mean",
                "facts.selected_mean",
                "facts.mean__avg_sum",
                "facts.mean__avg_count",
            ],
        )
        catalog = {"facts": facts, "lookup": lookup}
        viewer = AuthContext(viewer_id="reader", roles=["reader"])
        plan = compile_federated_query(query, catalog, viewer=viewer)
        assert compile_federated_query(query, catalog, viewer=viewer) == plan
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(local), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
        assert engine.run(restored).rows == [("Shared", 25, "HIDDEN" if masked else 40, 500, 5000)]
        assert plan.column_meta[1].unit == plan.column_meta[2].unit == "currency"
        assert plan.column_meta[2].masked == masked


@pytest.mark.parametrize("shape", ["window", "flat", "where"])
@pytest.mark.parametrize(
    ("start", "end", "expected", "routed"),
    [
        ("2024-01-01T12:00:00", "2024-01-02T00:00:00", [20], False),
        ("2024-01-01T00:00:00", "2024-01-01T12:00:00", [10], False),
        ("2024-01-01T00:00:00", "2024-01-02T00:00:00", [30], True),
        ("2024-01-01T12:00:00", "2024-01-01T12:00:00", [], False),
    ],
    ids=["partial-start", "partial-end", "whole-day", "empty"],
)
def test_partial_time_bucket_rollup_falls_back_to_native_base(
    backend: _Backend, shape: str, start: str, end: str, expected: list[int], routed: bool
) -> None:
    token = uuid.uuid4().hex
    table = backend.prefix + "partial_bucket_base_" + token
    stored = backend.prefix + "partial_bucket_daily_" + token
    # Windows denote UTC instants. Flat/where controls retain their original
    # native wall-clock codec, so their source uses that same server clock.
    timestamp = "TIMESTAMP"
    if backend.dialect == Dialect.CLICKHOUSE:
        timestamp = "DateTime('UTC')" if shape == "window" else "DateTime"
    number = "Float64" if backend.dialect == Dialect.CLICKHOUSE else "DOUBLE PRECISION"
    suffix = " ENGINE=Memory" if backend.dialect == Dialect.CLICKHOUSE else ""
    backend.setup(f"CREATE TABLE {table} (occurred_at {timestamp}, amount {number}){suffix}")
    backend.setup(f"CREATE TABLE {stored} (occurred_at_day {timestamp}, amount {number}){suffix}")
    backend.setup(
        f"INSERT INTO {table} VALUES ('2024-01-01 06:00:00',10),('2024-01-01 18:00:00',20),"
        "('2024-01-02 00:00:00',99)"
    )
    backend.setup(
        f"INSERT INTO {stored} VALUES ('2024-01-01 00:00:00',30),('2024-01-02 00:00:00',99)"
    )
    cube = Cube(
        name="timed",
        table=table,
        alias="t",
        dialect=backend.dialect,
        measures=[Measure(name="amount", sql="{t}.amount", agg="sum")],
        time_dimensions=[TimeDimension(name="occurred_at", sql="{t}.occurred_at")],
        rollups=[
            Rollup(
                name="daily",
                physical_table=stored,
                measures=["amount"],
                time_dimension="occurred_at",
                granularity="day",
            )
        ],
    )
    filters = [
        Filter(dimension="timed.occurred_at", op="gte", values=[start]),
        Filter(dimension="timed.occurred_at", op="lt", values=[end]),
    ]
    query = SemanticQuery(
        measures=["timed.amount"],
        time_dimension=TimeWindow(
            dimension="timed.occurred_at", granularity="day", range=(start, end)
        )
        if shape == "window"
        else None,
        filters=filters if shape == "flat" else [],
        where=BoolExpr(op="and", children=filters) if shape == "where" else None,
    )
    compiled = compile_query(query, {"timed": cube})
    actual_rows = backend.rows(compiled)
    actual = [row["amount"] for row in actual_rows]
    # Preserve each native backend's ordinary empty SUM identity.
    assert actual == (
        [0 if backend.dialect == Dialect.CLICKHOUSE else None]
        if not expected and shape != "window"
        else expected
    )
    # PG/DuckDB timestamp windows have no physical/bucket-clock proof.
    # Their ordinary flat/where codecs retain the separate session-clock proof.
    proven_route = (
        routed and shape != "window" and backend.dialect in (Dialect.POSTGRES, Dialect.DUCKDB)
    )
    assert compiled.applied_rollup == ("daily" if proven_route else None)
    base = compile_query(query, {"timed": cube.model_copy(update={"rollups": []})})
    assert actual_rows == backend.rows(base)


_BAG_LOOKUP_ROWS: tuple[tuple[int, str | None], ...] = (
    (1, "X"),
    (1, "X"),
    (2, "Y"),
    (2, "Z"),
    (3, None),
    (4, "N"),
    (4, "N"),
)


@pytest.fixture(scope="module")
def multiplying_lookup(backend: _Backend) -> Cube:
    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("multiplying lookup cells use a native foreign fragment")
    table = backend.prefix + "multiplying_lookup"
    columns = (
        "id Int32, label Nullable(String)"
        if backend.dialect == Dialect.CLICKHOUSE
        else "id INTEGER, label VARCHAR"
    )
    suffix = " ENGINE=Memory" if backend.dialect == Dialect.CLICKHOUSE else ""
    backend.setup(f"CREATE TABLE {table} ({columns}){suffix}")
    backend.setup(
        f"INSERT INTO {table} VALUES (1,'X'),(1,'X'),(2,'Y'),(2,'Z'),(3,NULL),(4,'N'),(4,'N')"
    )
    return Cube(
        name="bag_lookup",
        table=table,
        alias="l",
        dialect=backend.dialect,
        dimensions=[
            Dimension(name="id", sql="{l}.id", type="number"),
            Dimension(name="label", sql="{l}.label", type="string"),
        ],
    )


def _bag_facts_cube() -> Cube:
    return Cube(
        name="bag_facts",
        table="bag_facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
        measures=[
            Measure(name="amount", sql="{f}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
            Measure(name="nonnull", sql="{f}.amount", agg="count"),
            Measure(name="mean", sql="{f}.amount", agg="avg"),
        ],
        joins=[Join(to="bag_lookup", on="{f}.id = {l}.id", relationship="one_to_many")],
    )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize(
    ("fact_rows", "op", "expected_aggregate"),
    [
        ([(1, 10), (2, 40)], "not_null", (100, 4, 4, 25)),
        ([(1, 10), (2, 40), (4, None)], "not_null", (100, 6, 4, 25)),
        ([(4, None)], "not_null", (None, 2, 0, None)),
        ([(1, 10), (2, 40)], "is_null", (None, 0, 0, None)),
        ([], "not_null", (None, 0, 0, None)),
        ([(5, 7)], "is_null", (7, 1, 1, 7)),
        ([(3, 7)], "is_null", (7, 1, 1, 7)),
    ],
    ids=[
        "weighted-duplicates",
        "nullable-input",
        "all-null-input",
        "all-filtered",
        "empty-primary",
        "missing-match",
        "real-null-match",
    ],
)
def test_multiplying_lookup_preserves_occurrences_and_aggregate_identities(
    backend: _Backend,
    multiplying_lookup: Cube,
    mode: str,
    grouped: bool,
    protected: bool,
    fact_rows: list[tuple[int, int | None]],
    op: FilterOp,
    expected_aggregate: tuple[int | None, int, int, int | None],
) -> None:
    from semql.autoplan import autoplan
    from semql.federate import FederatedPlan, FederationMode

    lookup = multiplying_lookup.model_copy(
        update={
            "dimensions": [
                dim.model_copy(update={"required_roles": ["reader"], "mask_roles": ["reader"]})
                if protected and dim.name == "label"
                else dim
                for dim in multiplying_lookup.dimensions
            ]
        }
    )
    viewer = AuthContext(viewer_id="reader", roles=["reader"]) if protected else None
    # Independent occurrence-level LEFT join; repeated equal lookup values are
    # still separate matches. SQL NULL tests are total, including missing rows.
    joined: list[tuple[int, int | None]] = []
    for key, amount in fact_rows:
        labels = [label for lookup_key, label in _BAG_LOOKUP_ROWS if lookup_key == key]
        for label in labels or [None]:
            if (label is None) == (op == "is_null"):
                joined.append((key, amount))

    def aggregate(rows: list[tuple[int, int | None]]) -> tuple[int | None, int, int, float | None]:
        values = [amount for _key, amount in rows if amount is not None]
        total = sum(values) if values else None
        return total, len(rows), len(values), total / len(values) if total is not None else None

    assert aggregate(joined) == expected_aggregate
    expected_rows: list[tuple[object, ...]] = (
        [
            (key, *aggregate([row for row in joined if row[0] == key]))
            for key in sorted({key for key, _amount in joined})
        ]
        if grouped
        else [aggregate(joined)]
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE bag_facts (id INTEGER, amount DOUBLE)")
        if fact_rows:
            connection.executemany("INSERT INTO bag_facts VALUES (?, ?)", fact_rows)
        connection.execute("CREATE TABLE oracle_lookup (id INTEGER, label VARCHAR)")
        connection.executemany("INSERT INTO oracle_lookup VALUES (?, ?)", _BAG_LOOKUP_ROWS)
        oracle = connection.execute(
            "SELECT "
            + ("f.id, " if grouped else "")
            + "SUM(f.amount), COUNT(*), COUNT(f.amount), AVG(f.amount) FROM bag_facts f "
            "LEFT JOIN oracle_lookup l ON f.id = l.id "
            f"WHERE l.label IS {'NOT ' if op == 'not_null' else ''}NULL "
            + ("GROUP BY f.id" if grouped else "")
        ).fetchall()
        assert Counter(oracle) == Counter(expected_rows)
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        query = SemanticQuery(
            dimensions=["bag_facts.id"] if grouped else [],
            measures=["bag_facts.amount", "bag_facts.n", "bag_facts.nonnull", "bag_facts.mean"],
            filters=[Filter(dimension="bag_lookup.label", op=op)],
        )
        for hint in (None, 1, 10_001):
            catalog = {
                "bag_facts": _bag_facts_cube(),
                "bag_lookup": lookup.model_copy(update={"size_hint": hint}),
            }
            planned = autoplan(query, catalog)
            assert [decision.strategy for decision in planned.decisions] == ["bridge_merge"]
            plan = compile_federated_query(
                planned.query, catalog, viewer=viewer, mode=cast(FederationMode, mode)
            )
            foreign = next(f for f in plan.fragments if f.dialect == backend.dialect)
            scanned = backend.adapter.execute(foreign.sql, foreign.params)
            index = scanned.columns.index("id")
            expected_scan = Counter(
                key for key, label in _BAG_LOOKUP_ROWS if op == "is_null" or label is not None
            )
            assert Counter(int(row[index]) for row in scanned.rows) == expected_scan
            if protected:
                assert all(
                    value not in ("X", "Y", "Z", "N") for row in scanned.rows for value in row
                )
            restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
            assert Counter(tuple(row) for row in engine.run(restored).rows) == Counter(
                expected_rows
            )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("empty_primary", [False, True])
@pytest.mark.parametrize("mask_value", [None, "'HIDDEN'"])
@pytest.mark.parametrize("masked", [False, True])
def test_aggregate_only_count_keeps_zero_but_never_replaces_a_mask(
    backend: _Backend,
    multiplying_lookup: Cube,
    mode: str,
    empty_primary: bool,
    mask_value: str | None,
    masked: bool,
) -> None:
    from semql.autoplan import autoplan
    from semql.federate import FederatedPlan, FederationMode

    fact = _bag_facts_cube()
    fact = fact.model_copy(
        update={
            "measures": [
                measure.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": mask_value,
                    }
                )
                if masked and measure.name == "n"
                else measure
                for measure in fact.measures
            ]
        }
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE bag_facts (id INTEGER, amount DOUBLE)")
        if not empty_primary:
            connection.execute("INSERT INTO bag_facts VALUES (1,10),(2,40)")
        catalog = {"bag_facts": fact, "bag_lookup": multiplying_lookup}
        query = SemanticQuery(
            measures=["bag_facts.n"],
            filters=[Filter(dimension="bag_lookup.label", op="is_null")],
        )
        planned = autoplan(query, catalog)
        plan = compile_federated_query(
            planned.query,
            catalog,
            viewer=AuthContext(viewer_id="reader", roles=["reader"]),
            mode=cast(FederationMode, mode),
        )
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        result = engine.run(FederatedPlan.model_validate(plan.model_dump()))
        expected: int | str | None = ("HIDDEN" if mask_value else None) if masked else 0
        assert result.rows == [(expected,)]
        assert result.column_meta[0].masked == masked


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("ungrouped", [False, True])
def test_dimension_only_projection_grain_is_separate_from_foreign_fragment_bag(
    backend: _Backend,
    multiplying_lookup: Cube,
    mode: str,
    ungrouped: bool,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE bag_facts (id INTEGER, amount DOUBLE)")
        connection.execute("INSERT INTO bag_facts VALUES (1,10),(2,40)")
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        # The host key is unique as declared. The foreign X row has two
        # occurrences, but a grouped dimension-only request still returns X once.
        fact = _bag_facts_cube()
        lookup = multiplying_lookup
        query = SemanticQuery(
            dimensions=["bag_facts.id", "bag_lookup.label"],
            filters=[Filter(dimension="bag_lookup.label", op="not_null")],
            ungrouped=ungrouped,
            limit=10 if ungrouped else None,
        )
        plan = compile_federated_query(
            query,
            {"bag_facts": fact, "bag_lookup": lookup},
            mode=cast(FederationMode, mode),
        )
        restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
        assert restored.merge_spec.distinct == (not ungrouped)
        result = engine.run(restored)
        expected = [(1, "X"), (1, "X"), (2, "Y"), (2, "Z")]
        if not ungrouped:
            expected = list(set(expected))
        assert Counter(tuple(row) for row in result.rows) == Counter(expected)


def _utc_time_expression(dialect: Dialect, alias: str) -> str:
    def instant(value: str) -> str:
        if dialect == Dialect.CLICKHOUSE:
            return f"toDateTime('{value}', 'UTC')"
        return f"CAST('{value}+00:00' AS TIMESTAMPTZ)"

    return (
        "CASE WHEN {"
        + alias
        + "}.id = 2 THEN "
        + instant("2026-01-02 00:30:00")
        + " ELSE "
        + instant("2026-01-01 23:30:00")
        + " END"
    )


def test_multiplying_lookup_time_bucket_keeps_occurrences_and_owning_timezone(
    backend: _Backend,
    multiplying_lookup: Cube,
) -> None:
    from semql.federate import FederatedPlan

    lookup = multiplying_lookup.model_copy(
        update={
            "timezone": "America/Los_Angeles",
            "time_dimensions": [
                TimeDimension(
                    name="at",
                    display_name="Lookup Time",
                    sql=_utc_time_expression(backend.dialect, "l"),
                )
            ],
        }
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE bag_facts (id INTEGER, amount DOUBLE)")
        connection.execute("INSERT INTO bag_facts VALUES (1,10),(2,40)")
        query = SemanticQuery(
            measures=["bag_facts.amount", "bag_facts.n", "bag_facts.mean"],
            time_dimension=TimeWindow(
                dimension="bag_lookup.at",
                granularity="day",
                range=("2026-01-01", "2026-01-03"),
            ),
        )
        plan = compile_federated_query(
            query,
            {"bag_facts": _bag_facts_cube(), "bag_lookup": lookup},
        )
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        result = engine.run(FederatedPlan.model_validate(plan.model_dump()))
        # Both UTC instants belong to January 1 in the owning cube's timezone.
        # Equal projected bucket values must not collapse the two X occurrences.
        assert result.columns == ["at_day", "amount", "n", "mean"]
        assert len(result.rows) == 1
        bucket = result.rows[0][0]
        assert isinstance(bucket, dt.datetime)
        if backend.dialect == Dialect.CLICKHOUSE:
            assert bucket.tzinfo is not None
            assert bucket.astimezone(dt.UTC) == dt.datetime(2026, 1, 1, 8, tzinfo=dt.UTC)
        else:
            # PostgreSQL's explicit UTC instant AT TIME ZONE produces a
            # local wall-clock bucket, not an instant in the session zone.
            assert bucket == dt.datetime(2026, 1, 1)
            instants = backend.adapter.execute(
                "SELECT "
                + _utc_time_expression(backend.dialect, "l").replace("{l}", "l")
                + f" AS instant FROM {multiplying_lookup.table} l WHERE l.id = 1",
                {},
            )
            for row in instants.rows:
                instant = row[0]
                assert isinstance(instant, dt.datetime) and instant.tzinfo is not None
                assert instant.astimezone(dt.UTC) == dt.datetime(2026, 1, 1, 23, 30, tzinfo=dt.UTC)
        assert tuple(result.rows[0][1:]) == (100, 4, 25)
        assert result.column_meta[0].kind == "time"
        assert result.column_meta[0].display_name == "Lookup Time"


def test_symmetric_absent_fact_count_retains_null_instead_of_ordinary_empty_count_zero(
    backend: _Backend,
) -> None:
    from semql.federate import FederatedPlan

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("symmetric count witness needs a native fact and a DuckDB fact")
    suffix = uuid.uuid4().hex
    left_table = backend.prefix + "count_left_" + suffix
    right_table = backend.prefix + "count_right_" + suffix
    bridge_table = backend.prefix + "count_bridge_" + suffix
    string_type = "String" if backend.dialect == Dialect.CLICKHOUSE else "VARCHAR"
    engine_suffix = " ENGINE=Memory" if backend.dialect == Dialect.CLICKHOUSE else ""
    for table in (left_table, right_table, bridge_table):
        backend.setup(f"CREATE TABLE {table} (id {string_type}){engine_suffix}")
    backend.setup(f"INSERT INTO {left_table} VALUES ('A'),('A')")
    backend.setup(f"INSERT INTO {right_table} VALUES ('B'),('B'),('B')")
    backend.setup(f"INSERT INTO {bridge_table} VALUES ('A'),('B'),('Unused')")
    bridge = Cube(
        name="count_bridge",
        table=bridge_table,
        alias="b",
        dialect=backend.dialect,
        primary_key="id",
        dimensions=[Dimension(name="id", sql="{b}.id", type="string")],
    )
    left = Cube(
        name="count_left",
        table=left_table,
        alias="l",
        dialect=backend.dialect,
        dimensions=[Dimension(name="id", sql="{l}.id", type="string")],
        measures=[Measure(name="left_n", sql="*", agg="count")],
        joins=[Join(to=bridge.name, on="{l}.id = {b}.id", relationship="many_to_one")],
    )
    right = Cube(
        name="count_right",
        table=right_table,
        alias="r",
        dialect=backend.dialect,
        dimensions=[Dimension(name="id", sql="{r}.id", type="string")],
        measures=[Measure(name="right_n", sql="*", agg="count")],
        joins=[Join(to=bridge.name, on="{r}.id = {b}.id", relationship="many_to_one")],
    )
    query = SemanticQuery(
        dimensions=["count_bridge.id"],
        measures=["count_left.left_n", "count_right.right_n"],
    )
    expected = Counter([("A", 2, None), ("B", None, 3)])
    native = compile_query(query, {cube.name: cube for cube in (left, right, bridge)})
    assert Counter(tuple(row.values()) for row in backend.rows(native)) == expected
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE count_bridge (id VARCHAR)")
        connection.execute("INSERT INTO count_bridge VALUES ('A'),('B'),('Unused')")
        connection.execute("CREATE TABLE count_right (id VARCHAR)")
        connection.execute("INSERT INTO count_right VALUES ('B'),('B'),('B')")
        bridge = bridge.model_copy(update={"dialect": Dialect.DUCKDB, "table": "count_bridge"})
        right = right.model_copy(update={"dialect": Dialect.DUCKDB, "table": "count_right"})
        plan = compile_federated_query(query, {cube.name: cube for cube in (left, right, bridge)})
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        result = engine.run(FederatedPlan.model_validate(plan.model_dump()))
        assert Counter(tuple(row) for row in result.rows) == expected


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("limit", [None, 1001, 2])
def test_public_ungrouped_limit_is_validated_before_internal_fragment_exemptions(
    backend: _Backend,
    multiplying_lookup: Cube,
    mode: str,
    limit: int | None,
) -> None:
    from semql.federate import FederationMode

    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE bag_facts (id INTEGER, amount DOUBLE)")
        connection.execute("INSERT INTO bag_facts VALUES (1,10),(2,40)")
        query = SemanticQuery(
            dimensions=["bag_facts.id", "bag_lookup.label"],
            ungrouped=True,
            limit=limit,
            order=[("bag_facts.id", "asc"), ("bag_lookup.label", "asc")],
        )
        catalog = {"bag_facts": _bag_facts_cube(), "bag_lookup": multiplying_lookup}
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        if limit is None or limit > 1000:
            with pytest.raises(CompileError, match="Ungrouped query requires limit <= 1000"):
                engine.run(compile_federated_query(query, catalog, mode=cast(FederationMode, mode)))
        else:
            result = engine.run(
                compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
            )
            assert result.rows == [(1, "X"), (1, "X")]


@pytest.fixture(scope="module")
def native_ungrouped_facts(backend: _Backend, multiplying_lookup: Cube) -> Cube:
    table = backend.prefix + "ungrouped_native_facts"
    columns = (
        "id Int32, amount Float64"
        if backend.dialect == Dialect.CLICKHOUSE
        else "id INTEGER, amount DOUBLE PRECISION"
    )
    suffix = " ENGINE=Memory" if backend.dialect == Dialect.CLICKHOUSE else ""
    backend.setup(f"CREATE TABLE {table} ({columns}){suffix}")
    backend.setup(f"INSERT INTO {table} VALUES (1,10),(2,40)")
    return _bag_facts_cube().model_copy(update={"dialect": backend.dialect, "table": table})


@pytest.fixture(scope="module")
def grouped_window_sources(
    backend: _Backend,
) -> collections.abc.Iterator[
    tuple[dict[str, Cube], dict[str, Cube], Engine, duckdb.DuckDBPyConnection]
]:
    """Several instants per region, boundary rows and an absent foreign witness."""
    facts_values = (
        "(1,10,'2026-01-01 01:00:00','visible'),"
        "(1,20,'2026-01-01 02:00:00','visible'),"
        "(2,30,'2026-01-02 03:00:00','visible'),"
        "(3,90,'2026-01-03 00:00:00','visible'),"
        "(4,80,'2025-12-31 23:59:59','visible'),"
        "(99,70,'2026-01-01 04:00:00','visible'),"
        "(1,500,'2026-01-01 05:00:00','hidden')"
    )
    lookup_values = (
        "(1,'Shared','2026-01-01 06:00:00','visible'),"
        "(2,'Shared','2026-01-02 07:00:00','visible'),"
        "(3,'Shared','2026-01-03 00:00:00','visible'),"
        "(4,'Shared','2025-12-31 23:59:59','visible')"
    )
    native_suffix = " ENGINE=Memory" if backend.dialect == Dialect.CLICKHOUSE else ""
    fact_columns = (
        "id Int32, amount Float64, occurred_at DateTime('UTC'), tenant String"
        if backend.dialect == Dialect.CLICKHOUSE
        else "id INTEGER, amount DOUBLE PRECISION, occurred_at TIMESTAMP, tenant VARCHAR"
    )
    lookup_columns = (
        "id Int32, region String, occurred_at DateTime('UTC'), tenant String"
        if backend.dialect == Dialect.CLICKHOUSE
        else "id INTEGER, region VARCHAR, occurred_at TIMESTAMP, tenant VARCHAR"
    )
    backend.setup(f"CREATE TABLE {backend.prefix}window_facts ({fact_columns}){native_suffix}")
    backend.setup(f"CREATE TABLE {backend.prefix}window_lookup ({lookup_columns}){native_suffix}")
    backend.setup(f"INSERT INTO {backend.prefix}window_facts VALUES {facts_values}")
    backend.setup(f"INSERT INTO {backend.prefix}window_lookup VALUES {lookup_values}")
    facts = Cube(
        name="window_facts",
        table=backend.prefix + "window_facts",
        alias="f",
        dialect=backend.dialect,
        dimensions=[
            Dimension(name="id", sql="{f}.id", type="number"),
            Dimension(name="tenant", sql="{f}.tenant", type="string"),
            Dimension(name="stamp", sql="{f}.occurred_at", type="time"),
        ],
        measures=[
            Measure(name="amount", sql="{f}.amount", agg="sum", unit="currency"),
            Measure(name="n", sql="*", agg="count"),
            Measure(name="mean", sql="{f}.amount", agg="avg"),
        ],
        time_dimensions=[
            TimeDimension(name="at", sql="{f}.occurred_at", display_name="Event Time")
        ],
        joins=[Join(to="window_lookup", on="{f}.id = {l}.id", relationship="many_to_one")],
    )
    lookup = Cube(
        name="window_lookup",
        table=backend.prefix + "window_lookup",
        alias="l",
        dialect=backend.dialect,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{l}.id", type="number"),
            Dimension(name="region", sql="{l}.region", type="string"),
            Dimension(name="tenant", sql="{l}.tenant", type="string"),
            Dimension(name="stamp", sql="{l}.occurred_at", type="time"),
        ],
        time_dimensions=[
            TimeDimension(name="at", sql="{l}.occurred_at", display_name="Lookup Time")
        ],
    )
    native = {cube.name: cube for cube in (facts, lookup)}
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE window_facts "
            "(id INTEGER, amount DOUBLE, occurred_at TIMESTAMP, tenant VARCHAR)"
        )
        connection.execute(
            "CREATE TABLE window_lookup "
            "(id INTEGER, region VARCHAR, occurred_at TIMESTAMP, tenant VARCHAR)"
        )
        connection.execute(f"INSERT INTO window_facts VALUES {facts_values}")
        connection.execute(f"INSERT INTO window_lookup VALUES {lookup_values}")
        # The primary fact is native for primary windows, and DuckDB for foreign
        # windows. The caller swaps the other source, never translates its SQL.
        local = {
            name: cube.model_copy(update={"dialect": Dialect.DUCKDB, "table": name})
            for name, cube in native.items()
        }
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter}
            if backend.dialect != Dialect.DUCKDB
            else {Dialect.DUCKDB: DuckDBAdapter(connection)},
            merge_engine=DuckDBMergeEngine(),
        )
        yield native, local, engine, connection


@pytest.fixture(scope="module")
def date_window_sources(
    backend: _Backend,
) -> collections.abc.Iterator[tuple[dict[str, Cube], dict[str, Cube], Engine]]:
    fact_columns = (
        "id Int32, amount Float64, occurred_on Date, tenant String"
        if backend.dialect == Dialect.CLICKHOUSE
        else "id INTEGER, amount DOUBLE PRECISION, occurred_on DATE, tenant VARCHAR"
    )
    lookup_columns = (
        "id Int32, region String, occurred_on Date"
        if backend.dialect == Dialect.CLICKHOUSE
        else "id INTEGER, region VARCHAR, occurred_on DATE"
    )
    suffix = " ENGINE=Memory" if backend.dialect == Dialect.CLICKHOUSE else ""
    fact_values = (
        "(1,10,'2026-01-01','visible'),(1,15,'2026-01-01','visible'),"
        "(2,20,'2026-01-02','visible'),(3,90,'2026-01-03','visible'),"
        "(99,70,'2026-01-01','visible'),(1,500,'2026-01-01','hidden')"
    )
    lookup_values = "(1,'Shared','2026-01-01'),(2,'Shared','2026-01-02'),(3,'Shared','2026-01-03')"
    for name, columns, values in (
        ("date_window_facts", fact_columns, fact_values),
        ("date_window_lookup", lookup_columns, lookup_values),
    ):
        backend.setup(f"CREATE TABLE {backend.prefix}{name} ({columns}){suffix}")
        backend.setup(f"INSERT INTO {backend.prefix}{name} VALUES {values}")
    facts = Cube(
        name="date_window_facts",
        table=backend.prefix + "date_window_facts",
        alias="f",
        dialect=backend.dialect,
        # DATE axes are calendar coordinates, not instants to shift into the
        # cube timezone (nor the provider session's independently chosen zone).
        timezone="America/Los_Angeles",
        security_sql="{f}.tenant = 'visible'",
        required_filters=["tenant"],
        dimensions=[
            Dimension(name="id", sql="{f}.id", type="number"),
            Dimension(name="tenant", sql="{f}.tenant", type="string"),
            Dimension(name="stamp", sql="{f}.occurred_on", type="date", required_roles=["reader"]),
        ],
        time_dimensions=[
            TimeDimension(name="day", sql="{f}.occurred_on", type="date", required_roles=["reader"])
        ],
        measures=[
            Measure(name="amount", sql="{f}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
        joins=[Join(to="date_window_lookup", on="{f}.id = {l}.id", relationship="many_to_one")],
    )
    lookup = Cube(
        name="date_window_lookup",
        table=backend.prefix + "date_window_lookup",
        alias="l",
        dialect=backend.dialect,
        timezone="America/Los_Angeles",
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{l}.id", type="number"),
            Dimension(name="region", sql="{l}.region", type="string"),
            Dimension(name="stamp", sql="{l}.occurred_on", type="date", required_roles=["reader"]),
        ],
        time_dimensions=[
            TimeDimension(name="day", sql="{l}.occurred_on", type="date", required_roles=["reader"])
        ],
    )
    native = {cube.name: cube for cube in (facts, lookup)}
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE date_window_facts "
            "(id INTEGER, amount DOUBLE, occurred_on DATE, tenant VARCHAR)"
        )
        connection.execute(
            "CREATE TABLE date_window_lookup (id INTEGER, region VARCHAR, occurred_on DATE)"
        )
        connection.execute(f"INSERT INTO date_window_facts VALUES {fact_values}")
        connection.execute(f"INSERT INTO date_window_lookup VALUES {lookup_values}")
        local = {
            name: cube.model_copy(update={"dialect": Dialect.DUCKDB, "table": name})
            for name, cube in native.items()
        }
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter}
            if backend.dialect != Dialect.DUCKDB
            else {Dialect.DUCKDB: DuckDBAdapter(connection)},
            merge_engine=DuckDBMergeEngine(),
        )
        yield native, local, engine


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("owner", ["primary", "foreign"])
@pytest.mark.parametrize(
    ("selected_date", "granularity"), [(False, None), (True, None), (False, "day")]
)
@pytest.mark.parametrize(
    "window",
    [
        ("2026-01-01T00:00:00", "2026-01-01T12:00:00"),
        ("2026-01-01T12:00:00", "2026-01-03T00:00:00"),
        ("2026-01-01T00:00:00", "2026-01-02T00:00:00"),
        ("2026-01-01T00:00:00", "2026-01-02T00:00:00.000001"),
        ("2026-01-01T00:00:00.000001", "2026-01-03T00:00:00"),
        ("2026-01-01", "2026-01-02"),
        ("2026-01-01T00:00:00+00:00", "2026-01-01T05:00:00+05:00"),
        ("2026-01-01T05:00:00+05:00", "2026-01-01T17:00:00+05:00"),
        ("2025-12-31T19:00:00-05:00", "2026-01-01T07:00:00-05:00"),
    ],
    ids=[
        "subday-upper",
        "subday-lower",
        "exclusive-end",
        "microsecond-upper",
        "microsecond-lower",
        "date-only",
        "offset-equal",
        "offset-positive",
        "offset-negative",
    ],
)
def test_date_axis_window_keeps_timestamp_bounds_and_declared_date_projection(
    backend: _Backend,
    date_window_sources: tuple[dict[str, Cube], dict[str, Cube], Engine],
    mode: str,
    owner: str,
    selected_date: bool,
    granularity: Literal["day"] | None,
    window: tuple[str, str],
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    native, local, engine = date_window_sources
    timed = "date_window_facts" if owner == "primary" else "date_window_lookup"
    query = SemanticQuery(
        dimensions=["date_window_lookup.region", *([f"{timed}.stamp"] if selected_date else [])],
        measures=["date_window_facts.amount", "date_window_facts.n"],
        aliases={"calendar_day": f"{timed}.stamp"} if selected_date else {},
        filters=[Filter(dimension="date_window_facts.tenant", op="eq", values=["visible"])],
        time_dimension=TimeWindow(dimension=f"{timed}.day", granularity=granularity, range=window),
    )
    viewer = AuthContext(viewer_id="reader", roles=["reader"])
    endpoints = [dt.datetime.fromisoformat(value) for value in window]
    start, end = (
        value.replace(tzinfo=dt.UTC) if value.tzinfo is None else value.astimezone(dt.UTC)
        for value in endpoints
    )
    facts = [(1, 10, 1), (1, 15, 1), (2, 20, 2), (3, 90, 3), (99, 70, 1)]
    lookup_days = {1: 1, 2: 2, 3: 3}

    def expected_rows(*, federated: bool) -> Counter[tuple[object, ...]]:
        groups: dict[tuple[object, ...], list[int]] = {}
        for key, amount, fact_day in facts:
            foreign_day = lookup_days.get(key)
            axis_day = fact_day if owner == "primary" else foreign_day
            admitted = (
                axis_day is not None
                and start <= dt.datetime(2026, 1, axis_day, tzinfo=dt.UTC) < end
            )
            if owner == "primary" and not admitted:
                continue
            if not federated and (foreign_day is None or not admitted):
                continue
            if owner == "foreign" and not admitted:
                foreign_day = None
            group: tuple[object, ...] = ("Shared" if foreign_day is not None else None,)
            if selected_date:
                projected = fact_day if owner == "primary" else foreign_day
                group += (dt.date(2026, 1, projected) if projected is not None else None,)
            if granularity is not None:
                bucket_day = fact_day if owner == "primary" else foreign_day
                group += (dt.datetime(2026, 1, bucket_day) if bucket_day is not None else None,)
            groups.setdefault(group, []).append(amount)
        return Counter((*key, sum(values), len(values)) for key, values in groups.items())

    def normalized(
        rows: collections.abc.Iterable[collections.abc.Sequence[object]],
    ) -> Counter[tuple[object, ...]]:
        out: Counter[tuple[object, ...]] = Counter()
        for row in rows:
            values = tuple(row)
            if selected_date and isinstance(row[1], str):
                values = (row[0], dt.date.fromisoformat(row[1]), *row[2:])
            elif granularity is not None and isinstance(row[1], str):
                values = (row[0], dt.datetime.fromisoformat(row[1]), *row[2:])
            out[values] += 1
        return out

    compiled = compile_query(query, native, viewer=viewer)
    native_rows = backend.rows(compiled)
    assert normalized(tuple(row.values()) for row in native_rows) == expected_rows(federated=False)
    if selected_date:
        assert compiled.column_meta[1].storage_type == "date"
    if backend.dialect == Dialect.DUCKDB:
        return
    catalog = {
        "date_window_facts": native["date_window_facts"]
        if owner == "primary"
        else local["date_window_facts"],
        "date_window_lookup": local["date_window_lookup"]
        if owner == "primary"
        else native["date_window_lookup"],
    }
    plan = compile_federated_query(query, catalog, viewer=viewer, mode=cast(FederationMode, mode))
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    result = engine.run(restored)
    assert normalized(result.rows) == expected_rows(federated=True)
    if granularity is not None and mode == "raw_rows":
        source = plan.merge_spec.dimensions[-1].sources[0]
        meta = next(
            meta
            for meta in plan.fragments[source.fragment_index].column_meta
            if meta.name == source.column_name
        )
        assert meta.storage_type == "date"
    assert result.columns == compiled.columns
    assert [meta.name for meta in result.column_meta] == result.columns
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns
    if selected_date:
        assert result.column_meta[1].storage_type == "date"
        projection = plan.merge_spec.dimensions[1].sources[0]
        meta = next(
            meta
            for meta in plan.fragments[projection.fragment_index].column_meta
            if meta.name == projection.column_name
        )
        assert meta.storage_type == "date"


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("owner", ["primary", "foreign"])
def test_date_axis_window_bucket_is_a_zone_free_calendar_coordinate_without_group_aliases(
    backend: _Backend,
    date_window_sources: tuple[dict[str, Cube], dict[str, Cube], Engine],
    mode: str,
    owner: str,
) -> None:
    from semql.federate import FederationMode

    native, local, engine = date_window_sources
    timed = "date_window_facts" if owner == "primary" else "date_window_lookup"
    query = SemanticQuery(
        dimensions=["date_window_lookup.region"],
        measures=["date_window_facts.amount", "date_window_facts.n"],
        filters=[Filter(dimension="date_window_facts.tenant", op="eq", values=["visible"])],
        time_dimension=TimeWindow(
            dimension=f"{timed}.day",
            granularity="day",
            range=("2026-01-01T05:00:00+05:00", "2026-01-01T17:00:00+05:00"),
        ),
    )
    viewer = AuthContext(viewer_id="reader", roles=["reader"])
    midnight = dt.datetime(2026, 1, 1)

    def calendar_rows(
        rows: collections.abc.Iterable[collections.abc.Sequence[object]],
    ) -> Counter[tuple[object, ...]]:
        out: Counter[tuple[object, ...]] = Counter()
        for row in rows:
            bucket = dt.datetime.fromisoformat(row[1]) if isinstance(row[1], str) else row[1]
            # Never strip a meaningful zone to make native and merge agree.
            # A declared DATE bucket must be a zone-free midnight coordinate.
            assert bucket is None or isinstance(bucket, dt.datetime) and bucket.tzinfo is None
            out[(row[0], bucket, *row[2:])] += 1
        return out

    compiled = compile_query(query, native, viewer=viewer, group_by_alias=False)
    expected: Counter[tuple[object, ...]] = Counter([("Shared", midnight, 25, 2)])
    assert calendar_rows(tuple(row.values()) for row in backend.rows(compiled)) == expected
    if backend.dialect == Dialect.DUCKDB:
        return
    catalog = {
        "date_window_facts": native["date_window_facts"]
        if owner == "primary"
        else local["date_window_facts"],
        "date_window_lookup": local["date_window_lookup"]
        if owner == "primary"
        else native["date_window_lookup"],
    }
    plan = compile_federated_query(
        query,
        catalog,
        viewer=viewer,
        group_by_alias=False,
        mode=cast(FederationMode, mode),
    )
    result = engine.run(plan)
    expected[(None, midnight, 70, 1) if owner == "primary" else (None, None, 180, 3)] += 1
    assert calendar_rows(result.rows) == expected
    assert result.analysis.result is not None
    assert result.analysis.result.time_policy is not None
    assert result.analysis.result.time_policy.timezone is None


@pytest.mark.parametrize(
    ("window", "bucket", "amount", "count"),
    [
        (
            ("2026-01-01T19:00:00-05:00", "2026-01-02T00:00:00-05:00"),
            "2026-01-02",
            20,
            1,
        ),
        (
            ("2026-01-03T05:00:00+05:00", "2026-01-03T10:00:00+05:00"),
            "2026-01-03",
            90,
            1,
        ),
        (
            ("2026-01-03T19:00:00-05:00", "2026-01-04T00:00:00-05:00"),
            "2026-01-04",
            0,
            0,
        ),
        (
            ("2026-01-04T05:00:00+05:00", "2026-01-04T10:00:00+05:00"),
            "2026-01-04",
            0,
            0,
        ),
    ],
    ids=[
        "negative-offset-fact",
        "positive-offset-fact",
        "negative-offset-empty",
        "positive-offset-empty",
    ],
)
def test_date_axis_window_dense_fill_uses_the_same_effective_utc_interval(
    backend: _Backend,
    date_window_sources: tuple[dict[str, Cube], dict[str, Cube], Engine],
    window: tuple[str, str],
    bucket: str,
    amount: int,
    count: int,
) -> None:
    native, _local, _engine = date_window_sources
    compiled = compile_query(
        SemanticQuery(
            measures=["date_window_facts.amount", "date_window_facts.n"],
            filters=[Filter(dimension="date_window_facts.tenant", op="eq", values=["visible"])],
            time_dimension=TimeWindow(
                dimension="date_window_facts.day",
                granularity="day",
                range=window,
                fill_nulls_with=0,
            ),
        ),
        native,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
    )
    expected_bucket = dt.datetime.fromisoformat(bucket)
    rows = backend.rows(compiled)
    observed: Counter[tuple[object, ...]] = Counter()
    for row in rows:
        value = row["day_day"]
        value = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
        assert isinstance(value, dt.datetime) and value.tzinfo is None
        observed[(value, row["amount"], row["n"])] += 1
    assert observed == Counter([(expected_bucket, amount, count)])
    assert compiled.columns == ["day_day", "amount", "n"]


@pytest.mark.parametrize(
    ("physical_type", "stamp", "window", "expected"),
    [
        ("Date", "1970-01-01", ("1969-12-31T23:59:59.999999", "1970-01-01T00:00:00.000001"), 17),
        ("Date", "2149-06-06", ("2149-06-06", "2149-06-07"), 17),
        ("Date", "2149-06-06", ("2149-06-06T00:00:00.000001", "2149-06-07"), 0),
        ("Date32", "1900-01-01", ("1899-12-31T23:59:59.999999", "1900-01-01T00:00:00.000001"), 17),
        ("Date32", "2299-12-31", ("2299-12-31", "2300-01-01"), 17),
    ],
)
def test_clickhouse_date_window_preserves_native_range_and_microseconds(
    backend: _Backend,
    physical_type: str,
    stamp: str,
    window: tuple[str, str],
    expected: int,
) -> None:
    if backend.dialect != Dialect.CLICKHOUSE:
        pytest.skip("ClickHouse native DATE representation witness")
    table = backend.prefix + "date_precision_" + uuid.uuid4().hex
    backend.setup(f"CREATE TABLE {table} (d {physical_type}, amount Int32) ENGINE=Memory")
    backend.setup(f"INSERT INTO {table} VALUES ('{stamp}',17)")
    cube = Cube(
        name="calendar",
        table=table,
        alias="c",
        dialect=backend.dialect,
        time_dimensions=[TimeDimension(name="at", sql="{c}.d", type="date")],
        dimensions=[Dimension(name="stamp", sql="{c}.d", type="date")],
        measures=[Measure(name="amount", sql="{c}.amount", agg="sum")],
    )
    query = SemanticQuery(
        measures=["calendar.amount"],
        time_dimension=TimeWindow(dimension="calendar.at", range=window),
    )
    # The complete scalar bag includes ClickHouse's ordinary empty SUM identity.
    assert Counter(
        tuple(row.values()) for row in backend.rows(compile_query(query, {"calendar": cube}))
    ) == Counter([(expected,)])
    if physical_type == "Date" and expected:
        listed = query.model_copy(
            update={
                "dimensions": ["calendar.stamp"],
                "measures": [],
                "ungrouped": True,
                "limit": 10,
            }
        )
        compiled = compile_query(listed, {"calendar": cube})
        result = backend.rows(compiled)
        assert result == [{"stamp": stamp}]
        assert compiled.column_meta[0].storage_type == "date"


@pytest.mark.parametrize("fill", [None, 0])
@pytest.mark.parametrize("week_start", ["monday", "sunday"])
@pytest.mark.parametrize(
    ("grain", "stamp", "monday_bucket", "sunday_bucket"),
    [
        ("day", "1900-01-01", "1900-01-01", "1900-01-01"),
        ("week", "1900-01-01", "1900-01-01", "1899-12-31"),
        ("month", "1900-01-01", "1900-01-01", "1900-01-01"),
        ("quarter", "1900-01-01", "1900-01-01", "1900-01-01"),
        ("year", "1900-01-01", "1900-01-01", "1900-01-01"),
        ("day", "2200-06-15", "2200-06-15", "2200-06-15"),
        ("week", "2200-06-15", "2200-06-09", "2200-06-15"),
        ("month", "2200-06-15", "2200-06-01", "2200-06-01"),
        ("quarter", "2200-06-15", "2200-04-01", "2200-04-01"),
        ("year", "2200-06-15", "2200-01-01", "2200-01-01"),
        ("day", "2299-12-31", "2299-12-31", "2299-12-31"),
        ("week", "2299-12-31", "2299-12-25", "2299-12-31"),
        ("month", "2299-12-31", "2299-12-01", "2299-12-01"),
        ("quarter", "2299-12-31", "2299-10-01", "2299-10-01"),
        ("year", "2299-12-31", "2299-01-01", "2299-01-01"),
    ],
)
def test_clickhouse_date32_calendar_truncation_preserves_range_before_and_after_fill(
    backend: _Backend,
    fill: int | None,
    week_start: Literal["monday", "sunday"],
    grain: str,
    stamp: str,
    monday_bucket: str,
    sunday_bucket: str,
) -> None:
    if backend.dialect != Dialect.CLICKHOUSE:
        pytest.skip("ClickHouse Date32 native calendar range witness")
    table = backend.prefix + "calendar32_" + uuid.uuid4().hex
    backend.setup(f"CREATE TABLE {table} (occurred_on Date32, amount Int32) ENGINE=Memory")
    backend.setup(f"INSERT INTO {table} VALUES ('{stamp}',7),('{stamp}',10)")
    cube = Cube(
        name="calendar",
        table=table,
        alias="c",
        dialect=backend.dialect,
        week_start=week_start,
        timezone="America/Los_Angeles",
        time_dimensions=[TimeDimension(name="at", sql="{c}.occurred_on", type="date")],
        measures=[
            Measure(name="amount", sql="{c}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
    )
    query = SemanticQuery(
        measures=["calendar.amount", "calendar.n"],
        time_dimension=TimeWindow(
            dimension="calendar.at",
            granularity=cast(GranularityLiteral, grain),
            range=(stamp + "T00:00:00", stamp + "T12:00:00"),
            fill_nulls_with=fill,
        ),
    )
    compiled = compile_query(query, {"calendar": cube})
    bucket = monday_bucket if week_start == "monday" else sunday_bucket
    assert Counter(
        (dt.datetime.fromisoformat(row["at_" + grain]), row["amount"], row["n"])
        for row in backend.rows(compiled)
    ) == Counter([(dt.datetime.fromisoformat(bucket), 17, 2)])
    assert compiled.column_meta[0].kind == "time"
    assert compiled.column_meta[0].storage_type == "time"


@pytest.mark.parametrize(
    ("grain", "window", "facts", "expected"),
    [
        (
            "hour",
            ("2026-03-08T09:00:00+00:00", "2026-03-08T11:00:00+00:00"),
            [
                ("2026-03-08T09:30:00+00:00", 7),
                ("2026-03-08T10:30:00+00:00", 11),
                ("2026-03-08T10:30:00+00:00", 13),
            ],
            [("2026-03-08T01:00:00", 7, 1), ("2026-03-08T03:00:00", 24, 2)],
        ),
        (
            "hour",
            ("2026-11-01T08:45:00+00:00", "2026-11-01T09:00:00+00:00"),
            [("2026-11-01T08:45:00+00:00", 17), ("2026-11-01T09:15:00+00:00", 19)],
            [("2026-11-01T01:00:00", 17, 1)],
        ),
        (
            "hour",
            ("2026-11-01T08:00:00+00:00", "2026-11-01T10:00:00+00:00"),
            [("2026-11-01T08:45:00+00:00", 17), ("2026-11-01T09:15:00+00:00", 19)],
            [("2026-11-01T01:00:00", 36, 2)],
        ),
        (
            "hour",
            ("2026-11-01T08:45:00+00:00", "2026-11-01T10:15:00+00:00"),
            [
                ("2026-11-01T08:45:00+00:00", 17),
                ("2026-11-01T09:15:00+00:00", 19),
                ("2026-11-01T10:05:00+00:00", 23),
            ],
            [("2026-11-01T01:00:00", 36, 2), ("2026-11-01T02:00:00", 23, 1)],
        ),
        (
            "hour",
            ("2026-03-08T09:59:00+00:00", "2026-03-08T10:00:30+00:00"),
            [("2026-03-08T10:00:15+00:00", 29)],
            [("2026-03-08T01:00:00", 0, 0), ("2026-03-08T03:00:00", 29, 1)],
        ),
        (
            "minute",
            ("2026-03-08T09:59:00+00:00", "2026-03-08T10:01:00+00:00"),
            [("2026-03-08T09:59:30+00:00", 7), ("2026-03-08T10:00:15+00:00", 11)],
            [("2026-03-08T01:59:00", 7, 1), ("2026-03-08T03:00:00", 11, 1)],
        ),
        (
            "second",
            ("2026-03-08T09:59:59+00:00", "2026-03-08T10:00:01+00:00"),
            [("2026-03-08T09:59:59.5+00:00", 7), ("2026-03-08T10:00:00.5+00:00", 11)],
            [("2026-03-08T01:59:59", 7, 1), ("2026-03-08T03:00:00", 11, 1)],
        ),
        (
            "minute",
            ("2026-11-01T08:59:00+00:00", "2026-11-01T09:01:00+00:00"),
            [("2026-11-01T08:59:30+00:00", 7), ("2026-11-01T09:00:15+00:00", 11)],
            [("2026-11-01T01:59:00", 7, 1), ("2026-11-01T01:00:00", 11, 1)],
        ),
        (
            "second",
            ("2026-11-01T08:59:59+00:00", "2026-11-01T09:00:01+00:00"),
            [("2026-11-01T08:59:59.5+00:00", 7), ("2026-11-01T09:00:00.5+00:00", 11)],
            [("2026-11-01T01:59:59", 7, 1), ("2026-11-01T01:00:00", 11, 1)],
        ),
        (
            "hour",
            ("2026-11-01T08:45:00+00:00", "2026-11-01T08:45:00+00:00"),
            [("2026-11-01T08:45:00+00:00", 17)],
            [],
        ),
    ],
)
def test_named_zone_subday_dense_spine_steps_instants_through_dst(
    backend: _Backend,
    grain: str,
    window: tuple[str, str],
    facts: list[tuple[str, int]],
    expected: list[tuple[str, int, int]],
) -> None:
    if backend.dialect == Dialect.CLICKHOUSE:
        pytest.skip("PostgreSQL/DuckDB local-coordinate DST spine witness")
    table = backend.prefix + "dst_spine_" + uuid.uuid4().hex
    backend.setup(f"CREATE TABLE {table} (occurred_at TIMESTAMPTZ, amount INTEGER)")
    values = ",".join(f"('{stamp}',{amount})" for stamp, amount in facts)
    backend.setup(f"INSERT INTO {table} VALUES {values}")
    cube = Cube(
        name="events",
        table=table,
        alias="e",
        dialect=backend.dialect,
        timezone="America/Los_Angeles",
        time_dimensions=[TimeDimension(name="at", sql="{e}.occurred_at")],
        measures=[
            Measure(name="amount", sql="{e}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
    )
    query = SemanticQuery(
        measures=["events.amount", "events.n"],
        time_dimension=TimeWindow(
            dimension="events.at",
            granularity=cast(GranularityLiteral, grain),
            range=window,
            fill_nulls_with=0,
        ),
    )
    compiled = compile_query(query, {"events": cube})
    observed = Counter(
        (row["at_" + grain], row["amount"], row["n"]) for row in backend.rows(compiled)
    )
    assert observed == Counter(
        (dt.datetime.fromisoformat(bucket), amount, count) for bucket, amount, count in expected
    )


@pytest.mark.parametrize(
    ("window", "facts", "expected"),
    [
        (
            ("2026-10-03T15:45:00+00:00", "2026-10-03T16:15:00+00:00"),
            [("2026-10-03T15:45:00+00:00", 7), ("2026-10-03T16:05:00+00:00", 11)],
            [("2026-10-04T02:00:00", 7, 1), ("2026-10-04T03:00:00", 11, 1)],
        ),
        (
            ("2026-10-03T15:45:00+00:00", "2026-10-03T16:00:00+00:00"),
            [("2026-10-03T15:45:00+00:00", 7), ("2026-10-03T16:05:00+00:00", 11)],
            [("2026-10-04T02:00:00", 7, 1)],
        ),
        (
            ("2026-10-03T15:45:00+00:00", "2026-10-03T15:45:00+00:00"),
            [("2026-10-03T15:45:00+00:00", 7)],
            [],
        ),
        (
            ("2026-10-03T15:30:00+00:00", "2026-10-03T15:45:00+00:00"),
            [("2026-10-03T15:45:00+00:00", 7)],
            [("2026-10-04T02:00:00", 0, 0)],
        ),
        (
            ("2026-04-04T14:45:00+00:00", "2026-04-04T15:15:00+00:00"),
            [("2026-04-04T14:45:00+00:00", 7), ("2026-04-04T15:05:00+00:00", 11)],
            [("2026-04-05T01:00:00", 18, 2)],
        ),
    ],
)
def test_lord_howe_dense_spine_excludes_out_of_window_anchors_and_keeps_partial_hours(
    backend: _Backend,
    window: tuple[str, str],
    facts: list[tuple[str, int]],
    expected: list[tuple[str, int, int]],
) -> None:
    if backend.dialect == Dialect.CLICKHOUSE:
        pytest.skip("PostgreSQL/DuckDB civil-coordinate non-hour DST spine witness")
    table = backend.prefix + "lord_howe_spine_" + uuid.uuid4().hex
    backend.setup(f"CREATE TABLE {table} (occurred_at TIMESTAMPTZ, amount INTEGER)")
    values = ",".join(f"('{stamp}',{amount})" for stamp, amount in facts)
    backend.setup(f"INSERT INTO {table} VALUES {values}")
    cube = Cube(
        name="events",
        table=table,
        alias="e",
        dialect=backend.dialect,
        timezone="Australia/Lord_Howe",
        time_dimensions=[TimeDimension(name="at", sql="{e}.occurred_at")],
        measures=[
            Measure(name="amount", sql="{e}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
    )
    query = SemanticQuery(
        measures=["events.amount", "events.n"],
        time_dimension=TimeWindow(
            dimension="events.at",
            granularity="hour",
            range=window,
            fill_nulls_with=0,
        ),
    )
    compiled = compile_query(query, {"events": cube})
    assert Counter(
        (row["at_hour"], row["amount"], row["n"]) for row in backend.rows(compiled)
    ) == Counter(
        (dt.datetime.fromisoformat(bucket), amount, count) for bucket, amount, count in expected
    )


@pytest.mark.parametrize(
    "window",
    [
        ("2026-10-03T15:10:00+00:00", "2026-10-03T16:20:00+00:00"),
        ("2026-04-04T14:00:00+00:00", "2026-10-03T16:15:00+00:00"),
    ],
)
def test_lord_howe_dense_spine_covers_interior_short_hours_across_offset_changes(
    backend: _Backend, window: tuple[str, str]
) -> None:
    if backend.dialect == Dialect.CLICKHOUSE:
        pytest.skip("PostgreSQL/DuckDB civil-coordinate interior DST witness")
    table = backend.prefix + "interior_offset_" + uuid.uuid4().hex
    backend.setup(f"CREATE TABLE {table} (occurred_at TIMESTAMPTZ, amount INTEGER)")
    backend.setup(f"INSERT INTO {table} VALUES ('2026-10-03T15:45:00+00:00',7)")
    cube = Cube(
        name="events",
        table=table,
        alias="e",
        dialect=backend.dialect,
        timezone="Australia/Lord_Howe",
        time_dimensions=[TimeDimension(name="at", sql="{e}.occurred_at")],
        measures=[
            Measure(name="amount", sql="{e}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
    )
    query = SemanticQuery(
        measures=["events.amount", "events.n"],
        time_dimension=TimeWindow(
            dimension="events.at", granularity="hour", range=window, fill_nulls_with=0
        ),
    )
    compiled = compile_query(query, {"events": cube})
    # Independent finite calendar oracle for Lord Howe's two half-hour
    # seasonal changes: enumerate half-hour instants, not SQL's adaptive
    # offset-interval refinement. Check every empty bucket and full bag.
    cursor = dt.datetime.fromisoformat(window[0])
    end = dt.datetime.fromisoformat(window[1])
    owner_clock = ZoneInfo("Australia/Lord_Howe")
    labels: set[dt.datetime] = set()
    while cursor < end:
        labels.add(
            cursor.astimezone(owner_clock).replace(tzinfo=None, minute=0, second=0, microsecond=0)
        )
        cursor += dt.timedelta(minutes=30)
    labels.add(
        (end - dt.timedelta(microseconds=1))
        .astimezone(owner_clock)
        .replace(tzinfo=None, minute=0, second=0, microsecond=0)
    )
    nonempty = dt.datetime(2026, 10, 4, 2)
    expected = Counter(
        (label, 7 if label == nonempty else 0, 1 if label == nonempty else 0) for label in labels
    )
    assert (
        Counter((row["at_hour"], row["amount"], row["n"]) for row in backend.rows(compiled))
        == expected
    )


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (
            ("2018-05-04T14:00:00+00:00", "2018-05-04T16:00:00+00:00"),
            [
                (dt.datetime(2018, 5, 4, 22), 0, 0),
                (dt.datetime(2018, 5, 4, 23), 7, 1),
                (dt.datetime(2018, 5, 5), 0, 0),
            ],
        ),
        (
            ("2018-05-04T14:00:00+00:00", "2018-05-04T15:00:00+00:00"),
            [(dt.datetime(2018, 5, 4, 22), 0, 0), (dt.datetime(2018, 5, 4, 23), 7, 1)],
        ),
        (("2018-05-04T15:00:00+00:00", "2018-05-04T15:00:00+00:00"), []),
    ],
)
def test_pyongyang_dense_spine_observes_transition_at_coarse_upper_boundary(
    backend: _Backend, window: tuple[str, str], expected: list[tuple[dt.datetime, int, int]]
) -> None:
    if backend.dialect == Dialect.CLICKHOUSE:
        pytest.skip("PostgreSQL/DuckDB civil-coordinate upper-boundary transition witness")
    table = backend.prefix + "boundary_offset_" + uuid.uuid4().hex
    backend.setup(f"CREATE TABLE {table} (occurred_at TIMESTAMPTZ, amount INTEGER)")
    backend.setup(f"INSERT INTO {table} VALUES ('2018-05-04T14:45:00+00:00',7)")
    cube = Cube(
        name="events",
        table=table,
        alias="e",
        dialect=backend.dialect,
        timezone="Asia/Pyongyang",
        time_dimensions=[TimeDimension(name="at", sql="{e}.occurred_at")],
        measures=[
            Measure(name="amount", sql="{e}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
    )
    query = SemanticQuery(
        measures=["events.amount", "events.n"],
        time_dimension=TimeWindow(
            dimension="events.at", granularity="hour", range=window, fill_nulls_with=0
        ),
    )
    compiled = compile_query(query, {"events": cube})
    assert Counter(
        (row["at_hour"], row["amount"], row["n"]) for row in backend.rows(compiled)
    ) == Counter(expected)


@pytest.mark.parametrize("precision", [0, 3, 6])
@pytest.mark.parametrize("empty", [False, True])
def test_native_clickhouse_civil_temporal_json_plan_crosses_materialization_and_streams(
    backend: _Backend, precision: int, empty: bool
) -> None:
    from semql.federate import FederatedPlan

    if backend.dialect != Dialect.CLICKHOUSE:
        pytest.skip("Native ClickHouse DateTime64/Date32 to DuckDB boundary witness")
    table = backend.prefix + "civil_codecs_" + uuid.uuid4().hex
    backend.setup(
        f"CREATE TABLE {table} "
        f"(occurred_at Nullable(DateTime64({precision})), occurred_on Nullable(Date32)) "
        "ENGINE=Memory"
    )
    fraction = "123456"[:precision]
    stamp = "2200-06-15 12:34:56" + ("." + fraction if fraction else "")
    if not empty:
        backend.setup(f"INSERT INTO {table} VALUES ('{stamp}','2299-12-31'),(NULL,NULL)")
    cube = Cube(
        name="clocks",
        table=table,
        alias="c",
        dialect=Dialect.CLICKHOUSE,
        dimensions=[
            Dimension(name="at", sql="{c}.occurred_at", type="time"),
            Dimension(name="day", sql="{c}.occurred_on", type="date"),
        ],
    )
    plan = compile_federated_query(
        SemanticQuery(dimensions=["clocks.at", "clocks.day"]), {"clocks": cube}
    )
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    expected: Counter[tuple[object, ...]] = Counter()
    if not empty:
        expected.update(
            [
                (
                    dt.datetime(
                        2200,
                        6,
                        15,
                        12,
                        34,
                        56,
                        microsecond=int(fraction.ljust(6, "0")),
                    ),
                    dt.date(2299, 12, 31),
                ),
                (None, None),
            ]
        )
    engine = Engine(
        adapters={Dialect.CLICKHOUSE: backend.adapter}, merge_engine=DuckDBMergeEngine()
    )
    assert Counter(engine.run(restored).rows) == expected
    stream = engine.iter_rows(restored)
    try:
        assert (
            Counter(tuple(row[column] for column in restored.columns) for row in stream) == expected
        )
    finally:
        stream.close()

    async def drive() -> None:
        async_engine = AsyncEngine(adapters={Dialect.CLICKHOUSE: to_async_adapter(backend.adapter)})
        assert Counter((await async_engine.run(restored)).rows) == expected
        chunks = async_engine.iter_run(restored, chunk_rows=1)
        try:
            assert Counter([row async for chunk in chunks for row in chunk]) == expected
        finally:
            await chunks.aclose()

    asyncio.run(drive())
    assert restored.column_meta[0].storage_type == "time"
    assert restored.column_meta[1].storage_type == "date"


@pytest.mark.parametrize("grain", ["day", "week", "month"])
def test_clickhouse_dense_date_high_boundary_does_not_wrap_datetime_or_date(
    backend: _Backend, grain: str
) -> None:
    if backend.dialect != Dialect.CLICKHOUSE:
        pytest.skip("ClickHouse high DATE range witness")
    table = backend.prefix + "dense_high_date_" + uuid.uuid4().hex
    backend.setup(f"CREATE TABLE {table} (d Date, amount Int32) ENGINE=Memory")
    backend.setup(f"INSERT INTO {table} VALUES ('2149-06-06',17)")
    cube = Cube(
        name="calendar",
        table=table,
        alias="c",
        dialect=backend.dialect,
        week_start="monday",
        time_dimensions=[TimeDimension(name="at", sql="{c}.d", type="date")],
        measures=[Measure(name="amount", sql="{c}.amount", agg="sum")],
    )
    query = SemanticQuery(
        measures=["calendar.amount"],
        time_dimension=TimeWindow(
            dimension="calendar.at",
            granularity=cast(GranularityLiteral, grain),
            range=("2149-06-06", "2149-06-07"),
            fill_nulls_with=0,
        ),
    )
    compiled = compile_query(query, {"calendar": cube})
    bucket = {"day": "2149-06-06", "week": "2149-06-02", "month": "2149-06-01"}[grain]
    rows = backend.rows(compiled)
    assert Counter(
        (dt.datetime.fromisoformat(row["at_" + grain]), row["amount"]) for row in rows
    ) == Counter([(dt.datetime.fromisoformat(bucket), 17)])


@pytest.mark.parametrize("week_start", ["monday", "sunday"])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("populated", [False, True])
@pytest.mark.parametrize("grain", ["week", "month"])
def test_date_dense_spine_matches_owning_calendar_and_empty_half_open_interval(
    backend: _Backend,
    date_window_sources: tuple[dict[str, Cube], dict[str, Cube], Engine],
    week_start: str,
    empty: bool,
    populated: bool,
    grain: str,
) -> None:
    native, _, _ = date_window_sources
    cube = native["date_window_facts"].model_copy(update={"week_start": week_start})
    # January 1-3 facts total 10+15+20+90+70=205; the hidden 500 is excluded.
    # The range begins/ends inside a week/month, not at a bucket boundary.
    window = ("2026-01-01T00:00:00", "2026-01-04T12:00:00")
    if empty:
        window = ("2026-01-02T12:00:00", "2026-01-02T12:00:00")
    query = SemanticQuery(
        measures=["date_window_facts.amount", "date_window_facts.n"],
        filters=[Filter(dimension="date_window_facts.tenant", op="eq", values=["visible"])],
        time_dimension=TimeWindow(
            dimension="date_window_facts.day",
            granularity=cast(GranularityLiteral, grain),
            range=window,
            fill_nulls_with=0,
        ),
    )
    if not populated:
        query = query.model_copy(
            update={
                "filters": [
                    *query.filters,
                    Filter(dimension="date_window_facts.id", op="eq", values=[-1]),
                ]
            }
        )
    compiled = compile_query(
        query,
        {cube.name: cube},
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
    )
    expected: list[tuple[dt.datetime, int, int]]
    if empty:
        expected = []
    elif grain == "month":
        expected = [(dt.datetime(2026, 1, 1), 205, 5)]
    elif week_start == "monday":
        expected = [(dt.datetime(2025, 12, 29), 205, 5)]
    else:
        expected = [
            (dt.datetime(2025, 12, 28), 205, 5),
            (dt.datetime(2026, 1, 4), 0, 0),
        ]
    if not populated:
        expected = [(bucket, 0, 0) for bucket, _, _ in expected]
    actual: Counter[tuple[object, ...]] = Counter()
    for row in backend.rows(compiled):
        value = row["day_" + grain]
        bucket = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
        assert isinstance(bucket, dt.datetime) and bucket.tzinfo is None
        actual[(bucket, row["amount"], row["n"])] += 1
    assert actual == Counter(expected)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("week_start", ["monday", "sunday"])
@pytest.mark.parametrize("grain", ["day", "week"])
@pytest.mark.parametrize("empty", [False, True])
def test_raw_bucket_clock_keeps_duplicate_bags_selected_instants_and_null_lookup(
    backend: _Backend,
    multiplying_lookup: Cube,
    mode: str,
    week_start: str,
    grain: str,
    empty: bool,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    clock_sql = (
        "CASE WHEN {l}.id = 3 THEN NULL ELSE " + _utc_time_expression(backend.dialect, "l") + " END"
    )
    lookup = multiplying_lookup.model_copy(
        update={
            "timezone": "America/Los_Angeles",
            "week_start": week_start,
            "dimensions": [
                *multiplying_lookup.dimensions,
                Dimension(name="stamp", sql=clock_sql, type="time"),
            ],
            "time_dimensions": [
                TimeDimension(name="at", sql=clock_sql, display_name="Owning Clock")
            ],
        }
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE bag_facts (id INTEGER, amount DOUBLE)")
        if not empty:
            connection.execute("INSERT INTO bag_facts VALUES (1,10),(2,40),(3,70),(99,90)")
        query = SemanticQuery(
            dimensions=["bag_lookup.stamp"],
            aliases={"instant": "bag_lookup.stamp", "bucket": "bag_lookup.at"},
            measures=["bag_facts.amount", "bag_facts.n", "bag_facts.mean"],
            time_dimension=TimeWindow(
                dimension="bag_lookup.at",
                granularity=cast(GranularityLiteral, grain),
                range=("2026-01-01", "2026-01-03"),
            ),
        )
        plan = compile_federated_query(
            query,
            {"bag_facts": _bag_facts_cube(), "bag_lookup": lookup},
            mode=cast(FederationMode, mode),
        )
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
        result = engine.run(restored)
        expected: Counter[tuple[object, ...]] = Counter()
        if not empty:
            bucket_day = (
                "2026-01-01"
                if grain == "day"
                else "2025-12-29"
                if week_start == "monday"
                else "2025-12-28"
            )
            expected = Counter(
                [
                    (dt.datetime(2026, 1, 1, 23, 30, tzinfo=dt.UTC), bucket_day, 20, 2, 10),
                    (dt.datetime(2026, 1, 2, 0, 30, tzinfo=dt.UTC), bucket_day, 80, 2, 40),
                    (None, None, 160, 2, 80),
                ]
            )
        observed: Counter[tuple[object, ...]] = Counter()
        for instant, bucket, amount, count, mean in result.rows:
            if instant is not None:
                assert isinstance(instant, dt.datetime) and instant.tzinfo is not None
                instant = instant.astimezone(dt.UTC)
            if bucket is not None:
                assert isinstance(bucket, (dt.date, dt.datetime))
                if isinstance(bucket, dt.datetime) and bucket.tzinfo is not None:
                    from zoneinfo import ZoneInfo

                    bucket = bucket.astimezone(ZoneInfo("America/Los_Angeles"))
                bucket = (
                    bucket.date().isoformat()
                    if isinstance(bucket, dt.datetime)
                    else bucket.isoformat()
                )
            observed[(instant, bucket, amount, count, mean)] += 1
        assert observed == expected
        assert result.columns == ["instant", "bucket", "amount", "n", "mean"]
        assert result.column_meta[1].display_name == "Owning Clock"
        assert result.analysis.result is not None
        assert result.analysis.result.time_policy is not None
        assert result.analysis.result.time_policy.timezone == "America/Los_Angeles"
        assert result.analysis.result.time_policy.week_start == (
            week_start if grain == "week" else None
        )


@pytest.mark.parametrize(
    "current",
    [
        ("2026-01-02", "2026-01-03T00:00:00+00:00"),
        ("2026-01-02T05:00:00+05:00", "2026-01-02T19:00:00-05:00"),
    ],
)
def test_date_axis_window_compare_normalizes_each_actual_effective_period(
    backend: _Backend,
    date_window_sources: tuple[dict[str, Cube], dict[str, Cube], Engine],
    current: tuple[str, str],
) -> None:
    native, _local, _engine = date_window_sources
    compiled = compile_query(
        SemanticQuery(
            measures=["date_window_facts.amount"],
            filters=[Filter(dimension="date_window_facts.tenant", op="eq", values=["visible"])],
            time_dimension=TimeWindow(
                dimension="date_window_facts.day",
                granularity="day",
                range=current,
            ),
            compare=CompareWindow(mode="previous_period"),
        ),
        native,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
    )
    assert compiled.columns == [
        "day_day",
        "amount_current",
        "amount_prior",
        "amount_delta",
        "amount_pct_change",
    ]
    observed: Counter[tuple[object, ...]] = Counter()
    for row in backend.rows(compiled):
        bucket = row["day_day"]
        bucket = dt.datetime.fromisoformat(bucket) if isinstance(bucket, str) else bucket
        assert isinstance(bucket, dt.datetime) and bucket.tzinfo is None
        observed[(bucket, *(row[name] for name in compiled.columns[1:]))] += 1
    # Comparison joins actual bucket coordinates, not relative period positions.
    # Current January 2 contributes 20; prior January 1 contributes 10 + 15 + 70.
    # The hidden 500 must not enter either period.
    assert observed == Counter(
        [
            (dt.datetime(2026, 1, 2), 20, None, 20, None),
            (dt.datetime(2026, 1, 1), None, 95, -95, None),
        ]
    )


def test_previous_period_equal_instants_in_different_offsets_is_empty(
    backend: _Backend,
    date_window_sources: tuple[dict[str, Cube], dict[str, Cube], Engine],
) -> None:
    native, _, _ = date_window_sources
    query = SemanticQuery(
        measures=["date_window_facts.amount"],
        filters=[Filter(dimension="date_window_facts.tenant", op="eq", values=["visible"])],
        time_dimension=TimeWindow(
            dimension="date_window_facts.day",
            granularity="week",
            range=("2026-01-02T00:00:00+00:00", "2026-01-02T05:00:00+05:00"),
        ),
        compare=CompareWindow(mode="previous_period"),
    )
    for compiled in (
        compile_query(query, native, viewer=AuthContext(viewer_id="reader", roles=["reader"])),
        compile_plan(
            to_logical_plan(query, native),
            native,
            viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        ),
    ):
        assert backend.rows(compiled) == []


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("owner", ["primary", "foreign"])
@pytest.mark.parametrize("flat", [False, True])
def test_date_window_keeps_real_date_predicates_and_authorization_guards(
    backend: _Backend,
    date_window_sources: tuple[dict[str, Cube], dict[str, Cube], Engine],
    mode: str,
    owner: str,
    flat: bool,
) -> None:
    from semql.errors import FilterTypeError
    from semql.federate import FederationMode

    native, local, engine = date_window_sources
    timed = "date_window_facts" if owner == "primary" else "date_window_lookup"
    tenant = Filter(dimension="date_window_facts.tenant", op="eq", values=["visible"])
    selected_day = Filter(dimension=f"{timed}.stamp", op="eq", values=["2026-01-01"])
    query = SemanticQuery(
        dimensions=["date_window_lookup.region"],
        measures=["date_window_facts.amount", "date_window_facts.n"],
        filters=[tenant, selected_day] if flat else [tenant],
        where=None if flat else BoolExpr(op="and", children=[selected_day, selected_day]),
        time_dimension=TimeWindow(
            dimension=f"{timed}.day", range=("2026-01-01T00:00:00", "2026-01-03T00:00:00")
        ),
    )
    viewer = AuthContext(viewer_id="reader", roles=["reader"])
    compiled = compile_query(query, native, viewer=viewer)
    assert Counter(tuple(row.values()) for row in backend.rows(compiled)) == Counter(
        [("Shared", 25, 2)]
    )
    catalog = (
        native
        if backend.dialect == Dialect.DUCKDB
        else {
            "date_window_facts": native["date_window_facts"]
            if owner == "primary"
            else local["date_window_facts"],
            "date_window_lookup": local["date_window_lookup"]
            if owner == "primary"
            else native["date_window_lookup"],
        }
    )
    plan = compile_federated_query(query, catalog, viewer=viewer, mode=cast(FederationMode, mode))
    result = (
        backend.adapter.execute(plan.fragments[0].sql, plan.fragments[0].params)
        if backend.dialect == Dialect.DUCKDB
        else engine.run(plan)
    )
    expected: Counter[tuple[str | None, int, int]] = Counter([("Shared", 25, 2)])
    if backend.dialect != Dialect.DUCKDB and owner == "primary":
        expected[(None, 70, 1)] += 1
    assert Counter(tuple(row) for row in result.rows) == expected

    with pytest.raises(CompileError, match="day|stamp"):
        compile_federated_query(
            query,
            catalog,
            viewer=AuthContext(viewer_id="guest", roles=["guest"]),
            mode=cast(FederationMode, mode),
        )
    # A window cannot discharge the separate owning cube's flat-filter gate.
    without_tenant = query.model_copy(update={"filters": [selected_day] if flat else []})
    with pytest.raises(CompileError, match="tenant"):
        compile_federated_query(
            without_tenant, catalog, viewer=viewer, mode=cast(FederationMode, mode)
        )
    invalid = selected_day.model_copy(update={"values": [1]})
    invalid_query = query.model_copy(
        update={
            "filters": [tenant, invalid] if flat else [tenant],
            "where": None if flat else BoolExpr(op="and", children=[invalid, selected_day]),
        }
    )
    with pytest.raises(FilterTypeError):
        compile_federated_query(
            invalid_query, catalog, viewer=viewer, mode=cast(FederationMode, mode)
        )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("owner", ["primary", "foreign"])
@pytest.mark.parametrize(
    ("selected_time", "granularity"), [(False, None), (True, None), (False, "day")]
)
@pytest.mark.parametrize("empty_window", [False, True])
def test_grouped_time_window_matches_independent_population_without_implicit_time_grain(
    backend: _Backend,
    grouped_window_sources: tuple[
        dict[str, Cube], dict[str, Cube], Engine, duckdb.DuckDBPyConnection
    ],
    mode: str,
    owner: str,
    selected_time: bool,
    granularity: Literal["day"] | None,
    empty_window: bool,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    native, local, engine, _connection = grouped_window_sources
    time_cube = f"window_{'facts' if owner == 'primary' else 'lookup'}"
    time_ref = f"{time_cube}.at"
    stamp_ref = f"{time_cube}.stamp"
    query = SemanticQuery(
        dimensions=["window_lookup.region", *([stamp_ref] if selected_time else [])],
        measures=["window_facts.amount", "window_facts.n", "window_facts.mean"],
        aliases={
            "area": "window_lookup.region",
            **({"instant": stamp_ref} if selected_time else {}),
        },
        filters=[Filter(dimension="window_facts.tenant", op="eq", values=["visible"])],
        time_dimension=TimeWindow(
            dimension=time_ref,
            granularity=granularity,
            range=("2027-01-01", "2027-01-03") if empty_window else ("2026-01-01", "2026-01-03"),
        ),
    )
    # Independent numeric oracle for the native INNER join. Federation's LEFT
    # lookup applies the window to its owner before joining: absent and
    # out-of-window lookups retain primary contributions in the NULL group,
    # independently of whether the window also requests a bucket.
    witnesses = (
        [
            ("Shared", dt.datetime(2026, 1, 1, 1 if owner == "primary" else 6), 10),
            ("Shared", dt.datetime(2026, 1, 1, 2 if owner == "primary" else 6), 20),
            ("Shared", dt.datetime(2026, 1, 2, 3 if owner == "primary" else 7), 30),
        ]
        if not empty_window
        else []
    )
    groups: dict[tuple[object, ...], list[int]] = {}
    for region, instant, amount in witnesses:
        if backend.dialect == Dialect.CLICKHOUSE:
            instant = instant.replace(tzinfo=dt.UTC)
        key: tuple[object, ...] = (region,)
        if selected_time:
            key += (instant,)
        if granularity is not None:
            key += (instant.replace(hour=0),)
        groups.setdefault(key, []).append(amount)
    expected_native = Counter(
        (*key, sum(values), len(values), sum(values) / len(values))
        for key, values in groups.items()
    )

    def normalized(
        rows: collections.abc.Iterable[collections.abc.Sequence[object]],
        *,
        materialized: bool = False,
    ) -> Counter[tuple[object, ...]]:
        # The CH fixture explicitly owns a UTC timestamp type. HTTP prints its
        # wall-clock text without the zone; typed materialization must retain
        # aware instants, regardless of the merge session's display timezone.
        temporal_count = int(selected_time) + int(granularity is not None)
        bag: Counter[tuple[object, ...]] = Counter()
        for row in rows:
            coordinates: list[object] = []
            for value in row[1 : 1 + temporal_count]:
                if isinstance(value, str):
                    assert not materialized
                    value = dt.datetime.fromisoformat(value)
                    if backend.dialect == Dialect.CLICKHOUSE:
                        value = value.replace(tzinfo=dt.UTC)
                if materialized and value is not None:
                    assert isinstance(value, dt.datetime)
                    if backend.dialect == Dialect.CLICKHOUSE:
                        assert value.utcoffset() is not None
                coordinates.append(value)
            # Preserve exact numeric values when native JSON quotes UInt64.
            metrics = tuple(
                Decimal(value) if isinstance(value, str) else value
                for value in row[1 + temporal_count :]
            )
            bag[(row[0], *coordinates, *metrics)] += 1
        return bag

    compiled = compile_query(query, native)
    native_rows = backend.rows(compiled)
    assert normalized(tuple(row.values()) for row in native_rows) == expected_native
    if backend.dialect == Dialect.DUCKDB:
        return
    catalog = {
        "window_facts": native["window_facts"] if owner == "primary" else local["window_facts"],
        "window_lookup": local["window_lookup"] if owner == "primary" else native["window_lookup"],
    }
    expected = expected_native.copy()
    if owner == "primary" and not empty_window:
        missing_key: tuple[object, ...] = (None,)
        clock = dt.UTC if backend.dialect == Dialect.CLICKHOUSE else None
        if selected_time:
            missing_key += (dt.datetime(2026, 1, 1, 4, tzinfo=clock),)
        if granularity is not None:
            missing_key += (dt.datetime(2026, 1, 1, tzinfo=clock),)
        expected[(*missing_key, 70, 1, 70)] += 1
    elif owner == "foreign":
        missing_lookup_key: tuple[object, ...] = (None,)
        if selected_time:
            missing_lookup_key += (None,)
        if granularity is not None:
            missing_lookup_key += (None,)
        total, count = (300, 6) if empty_window else (240, 3)
        expected[(*missing_lookup_key, total, count, total / count)] += 1
    plan = compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    result = engine.run(restored)
    assert normalized(result.rows, materialized=True) == expected
    expected_columns = ["area", *(["instant"] if selected_time else [])]
    if granularity is not None:
        expected_columns.append("instant" if selected_time else "at_day")
    expected_columns += ["amount", "n", "mean"]
    assert result.columns == compiled.columns == expected_columns
    assert [meta.name for meta in result.column_meta] == result.columns
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns
    assert result.analysis.result is not None
    assert len(result.analysis.result.grain_node_ids) == 1 + selected_time + (
        granularity is not None
    )
    assert result.analysis.result.time_policy is not None
    assert result.analysis.result.time_policy.granularity == granularity
    if granularity is None:
        assert all(meta.kind != "time" for meta in result.column_meta)
    else:
        assert result.column_meta[1].kind == "time"
    assert plan.merge_spec.cross_partition_clauses == ()


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_filter_only_window_keeps_explicit_temporal_where_after_the_lookup(
    backend: _Backend,
    grouped_window_sources: tuple[
        dict[str, Cube], dict[str, Cube], Engine, duckdb.DuckDBPyConnection
    ],
    mode: str,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    if backend.dialect == Dialect.DUCKDB:
        pytest.skip("federation needs a native foreign lookup")
    native, local, engine, connection = grouped_window_sources
    catalog = {"window_facts": local["window_facts"], "window_lookup": native["window_lookup"]}
    query = SemanticQuery(
        dimensions=["window_lookup.region"],
        measures=["window_facts.amount", "window_facts.n"],
        aliases={"area": "window_lookup.region"},
        filters=[Filter(dimension="window_facts.tenant", op="eq", values=["visible"])],
        where=BoolExpr(
            op="or",
            children=[
                Filter(dimension="window_lookup.at", op="lt", values=["2026-01-02T00:00:00"]),
                Filter(dimension="window_facts.id", op="eq", values=[99]),
            ],
        ),
        time_dimension=TimeWindow(
            dimension="window_lookup.at",
            range=("2026-01-01", "2026-01-03"),
        ),
    )
    # This request predicate is post-join (unlike the source-local window).
    # Its OR admits the missing witness 99 but not the rejected matches 3/4.
    oracle = connection.execute(
        "SELECT l.region, SUM(f.amount), COUNT(*) FROM window_facts f "
        "LEFT JOIN (SELECT * FROM window_lookup WHERE occurred_at >= '2026-01-01' "
        "AND occurred_at < '2026-01-03') l ON f.id = l.id "
        "WHERE f.tenant = 'visible' AND (l.occurred_at < '2026-01-02' OR f.id = 99) "
        "GROUP BY l.region"
    ).fetchall()
    expected = Counter([("Shared", 30, 2), (None, 70, 1)])
    assert Counter(oracle) == expected
    plan = compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
    assert plan.merge_spec.cross_partition_clauses
    for clause in plan.merge_spec.cross_partition_clauses:
        for _negated, index, column, op, _values in clause:
            if op == "lt":
                meta = next(
                    meta for meta in plan.fragments[index].column_meta if meta.name == column
                )
                assert meta.storage_type == "time"
    result = engine.run(FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump()))))
    assert Counter(tuple(row) for row in result.rows) == expected
    assert result.columns == ["area", "amount", "n"]
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("empty_primary", [False, True])
@pytest.mark.parametrize("window", [("2026-01-01", "2026-02-01"), ("2028-01-01", "2028-02-01")])
@pytest.mark.parametrize("mask_region", [False, True])
def test_filter_only_window_prunes_owning_sources_without_changing_authorized_left_population(
    backend: _Backend,
    physical_residual_sources: tuple[dict[str, Cube], Engine],
    mode: str,
    empty_primary: bool,
    window: tuple[str, str],
    mask_region: bool,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    original, engine = physical_residual_sources
    catalog = dict(original)
    customers = catalog["customers"]
    catalog["customers"] = customers.model_copy(
        update={
            "physical_sources": [
                source.model_copy(
                    update={
                        "range_start": "2025-01-01" if source.name == "archive" else "2026-01-01",
                        "range_end": "2026-01-01" if source.name == "archive" else "2027-01-01",
                    }
                )
                for source in customers.physical_sources
            ],
            "dimensions": [
                dimension.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": "'HIDDEN'",
                    }
                )
                if mask_region and dimension.name == "region"
                else dimension
                for dimension in customers.dimensions
            ],
        }
    )

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{c}.owner = {ctx.viewer_id}", ctx_keys=["ctx.viewer_id"])

    query = SemanticQuery(
        dimensions=["customers.region"],
        measures=["residual_facts.amount", "residual_facts.n"],
        filters=[Filter(dimension="residual_facts.id", op="eq", values=[-1])]
        if empty_primary
        else [],
        time_dimension=TimeWindow(dimension="customers.created_at", range=window),
    )
    plan = compile_federated_query(
        query,
        catalog,
        viewer=AuthContext(viewer_id="reader", tenant="acme", roles=["reader"]),
        scope_fns={"owned": owned},
        mode=cast(FederationMode, mode),
    )
    foreign = next(fragment for fragment in plan.fragments if fragment.dialect == backend.dialect)
    in_range = window[0] == "2026-01-01"
    assert foreign.physical_sources_hit == (("current",) if in_range else ())
    scanned = backend.adapter.execute(foreign.sql, foreign.params)
    assert Counter(tuple(row) for row in scanned.rows) == (
        Counter([("HIDDEN" if mask_region else "Shared", 10)]) if in_range else Counter()
    )
    result = engine.run(FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump()))))
    expected: Counter[tuple[object, ...]] = Counter()
    if not empty_primary:
        expected = (
            Counter([("HIDDEN" if mask_region else "Shared", 10, 2), (None, 140, 4)])
            if in_range
            else Counter([(None, 150, 6)])
        )
    assert Counter(tuple(row) for row in result.rows) == expected
    assert result.columns == ["region", "amount", "n"]
    assert [meta.name for meta in result.column_meta] == result.columns
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns
    assert result.column_meta[0].masked == mask_region
    assert result.analysis.result is not None
    assert len(result.analysis.result.grain_node_ids) == 1

    # Synthetic window/filter coordinates cannot discharge a required flat
    # filter on the owning backend, nor waive that cube's row scope.
    required = dict(catalog)
    required["customers"] = catalog["customers"].model_copy(
        update={"required_filters": ["company_id"]}
    )
    with pytest.raises(CompileError, match="company_id"):
        compile_federated_query(
            query,
            required,
            viewer=AuthContext(viewer_id="reader", tenant="acme", roles=["reader"]),
            scope_fns={"owned": owned},
            mode=cast(FederationMode, mode),
        )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("owner", ["primary", "foreign"])
@pytest.mark.parametrize("timezone", ["UTC", "America/Los_Angeles"])
def test_public_ungrouped_time_window_filters_without_declaring_a_bucket(
    backend: _Backend,
    multiplying_lookup: Cube,
    native_ungrouped_facts: Cube,
    mode: str,
    owner: str,
    timezone: str,
) -> None:
    from semql.federate import FederatedPlan, FederationMode

    facts = _bag_facts_cube()
    lookup = multiplying_lookup
    source = facts if owner == "primary" else lookup
    timed = source.model_copy(
        update={
            "timezone": timezone,
            "time_dimensions": [
                TimeDimension(
                    name="at",
                    sql=_utc_time_expression(source.dialect, source.alias),
                )
            ],
        }
    )
    catalog = {
        "bag_facts": timed if owner == "primary" else facts,
        "bag_lookup": timed if owner == "foreign" else lookup,
    }
    native_catalog = {
        name: cube.model_copy(
            update={
                "dialect": backend.dialect,
                "table": native_ungrouped_facts.table if name == "bag_facts" else lookup.table,
                "time_dimensions": [
                    TimeDimension(
                        name="at",
                        sql=_utc_time_expression(backend.dialect, cube.alias),
                    )
                ]
                if name == timed.name
                else list(cube.time_dimensions),
            }
        )
        for name, cube in catalog.items()
    }
    query = SemanticQuery(
        dimensions=["bag_facts.id", "bag_lookup.label"],
        ungrouped=True,
        limit=10,
        time_dimension=TimeWindow(
            dimension=f"{timed.name}.at",
            granularity="day",
            range=("2026-01-01", "2026-01-03"),
        ),
    )
    expected = Counter([(1, "X"), (1, "X"), (2, "Y"), (2, "Z")])
    native = compile_query(query, native_catalog)
    native_rows = backend.rows(native)
    assert native.columns == ["id", "label"]
    assert [meta.name for meta in native.column_meta] == native.columns
    assert [output.sql_alias for output in native.analysis.outputs] == native.columns
    assert Counter((row["id"], row["label"]) for row in native_rows) == expected
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE bag_facts (id INTEGER, amount DOUBLE)")
        connection.execute("INSERT INTO bag_facts VALUES (1,10),(2,40)")
        plan = compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
        restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
        engine = Engine(
            adapters={Dialect.DUCKDB: DuckDBAdapter(connection), backend.dialect: backend.adapter},
            merge_engine=DuckDBMergeEngine(),
        )
        result = engine.run(restored)
        assert result.columns == ["id", "label"]
        assert [meta.name for meta in result.column_meta] == result.columns
        assert [output.sql_alias for output in result.analysis.outputs] == result.columns
        assert Counter(tuple(row) for row in result.rows) == expected
