"""Tests for AsyncEngine + AsyncAdapter.

Mirrors test_engine.py but exercises the async surface: per-fragment
adapters run in parallel via ``asyncio.gather``, the merge step still
happens in DuckDB, and ``iter_run`` streams merge-cursor rows in
chunks via ``fetchmany``.

We use ``asyncio.run`` directly (no pytest-asyncio dependency) — the
test surface is small enough that the boilerplate is worth less than
the extra dep.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import time
from collections.abc import Awaitable, Iterator, Mapping
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import pytest
from semql import (
    Cube,
    Dialect,
    Dimension,
    Join,
    Measure,
    SemanticQuery,
    compile_federated_query,
)
from semql.federate import FederatedPlan
from semql_engine import (
    AdapterResult,
    AsyncDuckDBAdapter,
    AsyncEngine,
    AsyncMergeEngine,
    DuckDBAdapter,
    DuckDBMergeEngine,
    EngineError,
    ExecutionContractError,
    to_async_adapter,
    to_async_merge_engine,
)


def _run[T](coro: Awaitable[T]) -> T:
    return asyncio.run(coro)  # type: ignore[arg-type]


def _temporal_plan(*, calendar: bool = False) -> FederatedPlan:
    clocks = Cube(
        name="clocks",
        table="clocks",
        alias="c",
        dialect=Dialect.POSTGRES,
        dimensions=[Dimension(name="at", sql="{c}.at", type="date" if calendar else "time")],
    )
    return compile_federated_query(
        SemanticQuery(dimensions=["clocks.at"]),
        {"clocks": clocks},
    )


class _TemporalIterator(Iterator[tuple[object, ...]]):
    def __init__(self, values: list[object]) -> None:
        self.values = values
        self.consumed = 0
        self.close_calls = 0

    def __next__(self) -> tuple[object, ...]:
        if self.consumed == len(self.values):
            raise StopIteration
        value = self.values[self.consumed]
        self.consumed += 1
        return (value,)

    def close(self) -> None:
        self.close_calls += 1


class _TemporalAdapter:
    def __init__(self, values: list[object], declared: str) -> None:
        self.values = values
        self.declared = declared
        self.iterators: list[_TemporalIterator] = []

    async def execute(self, sql: str, params: Mapping[str, Any]) -> AdapterResult:
        rows = _TemporalIterator(self.values)
        self.iterators.append(rows)
        return AdapterResult(columns=["at"], rows=rows, column_types=[self.declared])


@pytest.mark.parametrize(
    ("declared", "values", "expected"),
    [
        (
            "DateTime('America/Los_Angeles')",
            ["2026-01-01 00:00:00", "2026-01-01 01:00:00"],
            [dt.datetime(2026, 1, 1, 8, tzinfo=dt.UTC), dt.datetime(2026, 1, 1, 9, tzinfo=dt.UTC)],
        ),
        (
            "DateTime64(3, 'UTC')",
            ["2026-01-01 00:00:00.123", "2026-01-01 00:00:01.456"],
            [
                dt.datetime(2026, 1, 1, microsecond=123000, tzinfo=dt.UTC),
                dt.datetime(2026, 1, 1, 0, 0, 1, microsecond=456000, tzinfo=dt.UTC),
            ],
        ),
        (
            "DateTime('America/New_York')",
            [
                dt.datetime(2026, 11, 1, 1, 30, fold=0, tzinfo=ZoneInfo("America/New_York")),
                dt.datetime(2026, 11, 1, 1, 30, fold=1, tzinfo=ZoneInfo("America/New_York")),
            ],
            [
                dt.datetime(2026, 11, 1, 5, 30, tzinfo=dt.UTC),
                dt.datetime(2026, 11, 1, 6, 30, tzinfo=dt.UTC),
            ],
        ),
    ],
    ids=["http-local-clock", "http-fractional", "aware-sdk-folds"],
)
def test_async_temporal_fast_stream_matches_materialized_instants_without_read_ahead(
    declared: str,
    values: list[object],
    expected: list[dt.datetime],
) -> None:
    plan = _temporal_plan()
    adapter = _TemporalAdapter(values, declared)
    engine = AsyncEngine(adapters={Dialect.POSTGRES: adapter})

    async def drive() -> None:
        materialized = await engine.run(plan)
        assert [row[0].astimezone(dt.UTC) for row in materialized.rows] == expected
        stream = engine.iter_run(plan, chunk_rows=1)
        try:
            first = await stream.__anext__()
            assert [row[0].astimezone(dt.UTC) for row in first] == expected[:1]
            assert adapter.iterators[-1].consumed == 1
            rest = [row async for chunk in stream for row in chunk]
            assert [row[0].astimezone(dt.UTC) for row in rest] == expected[1:]
        finally:
            await stream.aclose()
        assert all(rows.close_calls == 1 for rows in adapter.iterators)
        assert engine.last_iter_run_used_fast_path

    _run(drive())


@pytest.mark.parametrize(
    ("declared", "values", "expected"),
    [
        (
            "DateTime64(0)",
            ["2200-06-15 12:34:56", None],
            [dt.datetime(2200, 6, 15, 12, 34, 56), None],
        ),
        (
            "LowCardinality(Nullable(DateTime64(6)))",
            ["2200-06-15 12:34:56.123456", None],
            [dt.datetime(2200, 6, 15, 12, 34, 56, microsecond=123456), None],
        ),
        (
            "Nullable(DateTime64(3))",
            [dt.datetime(2200, 6, 15, microsecond=123000), None],
            [dt.datetime(2200, 6, 15, microsecond=123000), None],
        ),
        (
            "Nullable(Date32)",
            ["1900-01-01", dt.date(2299, 12, 31), None],
            [dt.date(1900, 1, 1), dt.date(2299, 12, 31), None],
        ),
        ("Nullable(DateTime64(6))", [], []),
        ("Nullable(Date32)", [], []),
    ],
)
def test_async_civil_temporal_json_plan_stream_matches_materialized_values_lazily(
    declared: str, values: list[object], expected: list[object]
) -> None:
    plan = _temporal_plan(calendar="Date32" in declared)
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    adapter = _TemporalAdapter(values, declared)
    engine = AsyncEngine(adapters={Dialect.POSTGRES: adapter})

    async def drive() -> None:
        assert [row[0] for row in (await engine.run(restored)).rows] == expected
        stream = engine.iter_run(restored, chunk_rows=1)
        try:
            if expected:
                first = await stream.__anext__()
                assert [row[0] for row in first] == expected[:1]
                assert adapter.iterators[-1].consumed == 1
                assert [row[0] async for chunk in stream for row in chunk] == expected[1:]
            else:
                assert [row async for chunk in stream for row in chunk] == []
        finally:
            await stream.aclose()
        assert all(rows.close_calls == 1 for rows in adapter.iterators)
        assert engine.last_iter_run_used_fast_path

    _run(drive())


def test_async_civil_temporal_stream_refuses_later_loss_without_read_ahead() -> None:
    adapter = _TemporalAdapter(
        ["2200-06-15 12:34:56.123456", "2200-06-15 12:34:56.1234567", None],
        "Nullable(DateTime64(6))",
    )
    engine = AsyncEngine(adapters={Dialect.POSTGRES: adapter})

    async def drive() -> None:
        stream = engine.iter_run(_temporal_plan(), chunk_rows=1)
        try:
            assert await stream.__anext__() == [
                (dt.datetime(2200, 6, 15, 12, 34, 56, microsecond=123456),)
            ]
            assert adapter.iterators[-1].consumed == 1
            with pytest.raises(ExecutionContractError) as error:
                await stream.__anext__()
            assert error.value.reason == "physical_schema_incompatible"
            assert adapter.iterators[-1].consumed == 2
        finally:
            await stream.aclose()
        assert adapter.iterators[-1].close_calls == 1

    _run(drive())


@pytest.mark.parametrize("terminal", ["early-close", "decode-error"])
def test_temporal_fast_stream_closes_rows_without_eagerly_reading_later_values(
    terminal: str,
) -> None:
    plan = _temporal_plan()
    adapter = _TemporalAdapter(
        ["2026-11-01 00:00:00", "2026-11-01 01:30:00", "2026-11-01 03:00:00"],
        "DateTime('America/New_York')",
    )
    engine = AsyncEngine(adapters={Dialect.POSTGRES: adapter})

    async def drive() -> None:
        if terminal == "decode-error":
            with pytest.raises(ExecutionContractError) as materialized_error:
                await engine.run(plan)
            assert materialized_error.value.reason == "physical_schema_incompatible"
            assert adapter.iterators[-1].close_calls == 1
        stream = engine.iter_run(plan, chunk_rows=1)
        first = await stream.__anext__()
        assert first[0][0].astimezone(dt.UTC) == dt.datetime(2026, 11, 1, 4, tzinfo=dt.UTC)
        assert adapter.iterators[-1].consumed == 1
        if terminal == "decode-error":
            with pytest.raises(ExecutionContractError) as error:
                await stream.__anext__()
            assert error.value.reason == "physical_schema_incompatible"
            assert adapter.iterators[-1].consumed == 2
        await stream.aclose()
        assert adapter.iterators[-1].close_calls == 1

    _run(drive())


def test_temporal_fast_stream_cancellation_preserves_row_iterator_ownership() -> None:
    adapter = _TemporalAdapter(
        ["2026-01-01 00:00:00", "2026-01-01 01:00:00"],
        "DateTime('America/Los_Angeles')",
    )
    engine = AsyncEngine(adapters={Dialect.POSTGRES: adapter})

    async def drive() -> None:
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        async def consume() -> None:
            stream = engine.iter_run(_temporal_plan(), chunk_rows=1)
            try:
                chunk = await stream.__anext__()
                assert chunk[0][0].astimezone(dt.UTC) == dt.datetime(2026, 1, 1, 8, tzinfo=dt.UTC)
                ready.set_result(None)
                await asyncio.Future[None]()
            except BaseException as error:
                if not ready.done():
                    ready.set_exception(error)
                raise
            finally:
                await stream.aclose()

        task = asyncio.create_task(consume())
        try:
            await ready
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert adapter.iterators[-1].consumed == 1
        assert adapter.iterators[-1].close_calls == 1

    _run(drive())


@pytest.mark.parametrize(
    "declared",
    ["DateTime64(9, 'UTC')", "DateTime64(7)", "LowCardinality(Nullable(DateTime64(9)))"],
)
def test_temporal_fast_stream_refuses_unsupported_precision_before_consuming_rows(
    declared: str,
) -> None:
    adapter = _TemporalAdapter(
        ["2026-01-01 00:00:00.000000001"],
        declared,
    )
    engine = AsyncEngine(adapters={Dialect.POSTGRES: adapter})

    async def drive() -> None:
        stream = engine.iter_run(_temporal_plan(), chunk_rows=1)
        with pytest.raises(ExecutionContractError) as error:
            await stream.__anext__()
        assert error.value.reason == "physical_schema_unsupported"
        assert adapter.iterators[-1].consumed == 0
        assert adapter.iterators[-1].close_calls == 1

    _run(drive())


# ---------------------------------------------------------------------------
# Test-only adapters: stand in for non-DuckDB async backends.
# ---------------------------------------------------------------------------


class _AsyncDialectTranslatingAdapter:
    """Rewrites Postgres ``%(name)s`` and BigQuery ``@name`` placeholders
    to DuckDB ``$name`` so a single in-memory DuckDB can stand in for
    multiple backends in tests — async variant of the helper in
    test_engine.py."""

    def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
        self._inner = AsyncDuckDBAdapter(connection)

    async def execute(self, sql: str, params: Mapping[str, Any]) -> AdapterResult:
        sql = re.sub(r"%\((\w+)\)s", r"$\1", sql)
        sql = re.sub(r"@(\w+)", r"$\1", sql)
        return await self._inner.execute(sql, params)


# ---------------------------------------------------------------------------
# Cube fixtures — shared shape with the sync engine tests.
# ---------------------------------------------------------------------------


def _orders_cube(dialect: Dialect = Dialect.POSTGRES) -> Cube:
    return Cube(
        name="orders",
        dialect=dialect,
        table="orders",
        alias="o",
        primary_key="id",
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum", unit="currency"),
            Measure(name="order_count", sql="*", agg="count", unit="count"),
            Measure(name="avg_amount", sql="{o}.amount", agg="avg", unit="currency"),
        ],
        dimensions=[
            Dimension(name="id", sql="{o}.id", type="number"),
            Dimension(
                name="customer_id",
                sql="{o}.customer_id",
                type="number",
                foreign_key="customers",
            ),
            Dimension(name="status", sql="{o}.status", type="string"),
        ],
        joins=[
            Join(to="customers", relationship="many_to_one", on="{o}.customer_id = {c}.id"),
        ],
    )


def _customers_cube(dialect: Dialect = Dialect.BIGQUERY) -> Cube:
    return Cube(
        name="customers",
        dialect=dialect,
        table="customers",
        alias="c",
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{c}.id", type="number"),
            Dimension(name="region", sql="{c}.region", type="string"),
            Dimension(name="tier", sql="{c}.tier", type="string"),
        ],
    )


@pytest.fixture()
def pg_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE orders (id INTEGER, customer_id INTEGER, status TEXT, amount DOUBLE)")
    con.execute(
        "INSERT INTO orders VALUES "
        "(1, 10, 'paid', 100.0), "
        "(2, 10, 'paid', 200.0), "
        "(3, 11, 'paid', 50.0), "
        "(4, 11, 'pending', 25.0), "
        "(5, 12, 'paid', 300.0)"
    )
    return con


@pytest.fixture()
def bq_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE customers (id INTEGER, region TEXT, tier TEXT)")
    con.execute(
        "INSERT INTO customers VALUES (10, 'EU', 'gold'), (11, 'US', 'silver'), (12, 'EU', 'gold')"
    )
    return con


def _catalog(*cubes: Cube) -> dict[str, Cube]:
    return {c.name: c for c in cubes}


# ---------------------------------------------------------------------------
# AsyncEngine: two-fragment federation + merge
# ---------------------------------------------------------------------------


def test_async_engine_runs_two_fragment_plan(
    pg_con: duckdb.DuckDBPyConnection,
    bq_con: duckdb.DuckDBPyConnection,
) -> None:
    catalog = _catalog(_orders_cube(), _customers_cube())
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
        ),
        catalog,
    )
    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, _AsyncDialectTranslatingAdapter(pg_con))
    engine.register(Dialect.BIGQUERY, _AsyncDialectTranslatingAdapter(bq_con))

    result = _run(engine.run(plan))
    assert result.columns == ["region", "revenue"]
    rows = {r[0]: r[1] for r in result.rows}
    assert rows == {"EU": 600.0, "US": 75.0}


def test_async_engine_single_fragment_plan(
    pg_con: duckdb.DuckDBPyConnection,
) -> None:
    catalog = _catalog(_orders_cube())
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["orders.status"],
        ),
        catalog,
    )
    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, AsyncDuckDBAdapter(pg_con))
    result = _run(engine.run(plan))
    rows = {r[0]: r[1] for r in result.rows}
    assert rows == {"paid": 650.0, "pending": 25.0}


def test_async_engine_refuses_unregistered_backend(
    pg_con: duckdb.DuckDBPyConnection,
) -> None:
    catalog = _catalog(_orders_cube(), _customers_cube())
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
        ),
        catalog,
    )
    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, AsyncDuckDBAdapter(pg_con))
    with pytest.raises(EngineError, match="No adapter registered"):
        _run(engine.run(plan))


# ---------------------------------------------------------------------------
# Parallelism: fragments run concurrently via asyncio.gather
# ---------------------------------------------------------------------------


class _SleepyAdapter:
    """Adapter that sleeps for ``delay`` seconds before delegating, so
    we can observe whether two fragments actually overlap on the event
    loop."""

    def __init__(self, inner: AsyncDuckDBAdapter, delay: float) -> None:
        self._inner = inner
        self._delay = delay

    async def execute(self, sql: str, params: Mapping[str, Any]) -> AdapterResult:
        await asyncio.sleep(self._delay)
        return await self._inner.execute(sql, params)


def test_async_engine_runs_fragments_in_parallel(
    pg_con: duckdb.DuckDBPyConnection,
    bq_con: duckdb.DuckDBPyConnection,
) -> None:
    """Two fragments each sleeping 100ms should finish in ~100ms total,
    not ~200ms — proving ``asyncio.gather`` overlaps them."""
    catalog = _catalog(_orders_cube(), _customers_cube())
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
        ),
        catalog,
    )
    engine = AsyncEngine()
    pg_inner = _AsyncDialectTranslatingAdapter(pg_con)
    bq_inner = _AsyncDialectTranslatingAdapter(bq_con)
    engine.register(Dialect.POSTGRES, _SleepyAdapter(pg_inner, delay=0.1))  # type: ignore[arg-type]
    engine.register(Dialect.BIGQUERY, _SleepyAdapter(bq_inner, delay=0.1))  # type: ignore[arg-type]

    t0 = time.perf_counter()
    _run(engine.run(plan))
    elapsed = time.perf_counter() - t0
    # Serial would be ~0.2s; parallel ~0.1s. Add slack for CI jitter
    # but stay well under the serial cost.
    assert elapsed < 0.18, f"fragments didn't overlap: {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# iter_run: chunked streaming over the merge cursor
# ---------------------------------------------------------------------------


def test_iter_run_yields_chunks_summing_to_full_result(
    pg_con: duckdb.DuckDBPyConnection,
    bq_con: duckdb.DuckDBPyConnection,
) -> None:
    catalog = _catalog(_orders_cube(), _customers_cube())
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
        ),
        catalog,
    )
    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, _AsyncDialectTranslatingAdapter(pg_con))
    engine.register(Dialect.BIGQUERY, _AsyncDialectTranslatingAdapter(bq_con))

    async def collect() -> list[tuple[Any, ...]]:
        out: list[tuple[Any, ...]] = []
        async for chunk in engine.iter_run(plan, chunk_rows=1):
            out.extend(chunk)
        return out

    rows = _run(collect())
    assert {r[0] for r in rows} == {"EU", "US"}


def test_iter_run_chunk_size_one_yields_one_row_per_chunk(
    pg_con: duckdb.DuckDBPyConnection,
    bq_con: duckdb.DuckDBPyConnection,
) -> None:
    catalog = _catalog(_orders_cube(), _customers_cube())
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
        ),
        catalog,
    )
    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, _AsyncDialectTranslatingAdapter(pg_con))
    engine.register(Dialect.BIGQUERY, _AsyncDialectTranslatingAdapter(bq_con))

    async def collect() -> list[int]:
        sizes: list[int] = []
        async for chunk in engine.iter_run(plan, chunk_rows=1):
            sizes.append(len(chunk))
        return sizes

    sizes = _run(collect())
    # Each chunk should have exactly one row.
    assert all(s == 1 for s in sizes)
    # Total chunks == row count == 2 regions.
    assert sum(sizes) == 2


def test_iter_run_rejects_non_positive_chunk_rows(
    pg_con: duckdb.DuckDBPyConnection,
) -> None:
    catalog = _catalog(_orders_cube())
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["orders.status"]),
        catalog,
    )
    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, AsyncDuckDBAdapter(pg_con))

    async def call() -> None:
        async for _ in engine.iter_run(plan, chunk_rows=0):
            pass

    with pytest.raises(EngineError, match="chunk_rows must be positive"):
        _run(call())


# ---------------------------------------------------------------------------
# to_async_adapter: bridge a sync adapter into the async engine
# ---------------------------------------------------------------------------


def test_to_async_adapter_bridges_sync_into_async_engine(
    pg_con: duckdb.DuckDBPyConnection,
) -> None:
    catalog = _catalog(_orders_cube())
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["orders.status"]),
        catalog,
    )
    engine = AsyncEngine()
    # DuckDBAdapter is sync; wrap it for AsyncEngine.
    engine.register(Dialect.POSTGRES, to_async_adapter(DuckDBAdapter(pg_con)))
    result = _run(engine.run(plan))
    rows = {r[0]: r[1] for r in result.rows}
    assert rows == {"paid": 650.0, "pending": 25.0}


def test_to_async_merge_engine_bridges_sync_merge_engine() -> None:
    from semql import MergeSpec

    class RecordingMergeEngine:
        def merge(self, fragment_results: list[AdapterResult], spec: MergeSpec) -> AdapterResult:
            return AdapterResult(columns=["count"], rows=[(len(fragment_results),)])

    wrapped = to_async_merge_engine(RecordingMergeEngine())
    assert isinstance(wrapped, AsyncMergeEngine)


# ---------------------------------------------------------------------------
# iter_run single-fragment fast path
# ---------------------------------------------------------------------------
#
# For one-fragment plans, iter_run skips the DuckDB CREATE TABLE +
# INSERT roundtrip and runs the merge (column rename + identity-SUM +
# optional ORDER / LIMIT + AVG decomposition) in Python directly
# against the adapter rows. The fast path is opt-in by shape: the
# parser bails on anything it doesn't immediately recognise (HAVING,
# unusual expressions) and falls through to the DuckDB merge.
#
# ``last_iter_run_used_fast_path`` records which path the most recent
# ``iter_run`` call took — tests assert on it directly.


def test_iter_run_single_fragment_takes_fast_path(
    pg_con: duckdb.DuckDBPyConnection,
) -> None:
    """A single-cube SUM aggregation by a dimension is the canonical
    fast-path shape: 1 fragment, merge SQL has only identity SUMs."""
    catalog = _catalog(_orders_cube())
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["orders.status"]),
        catalog,
    )
    assert len(plan.fragments) == 1

    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, AsyncDuckDBAdapter(pg_con))

    async def collect() -> list[tuple[Any, ...]]:
        out: list[tuple[Any, ...]] = []
        async for chunk in engine.iter_run(plan, chunk_rows=100):
            out.extend(chunk)
        return out

    rows = _run(collect())
    assert engine.last_iter_run_used_fast_path
    assert {r[0]: r[1] for r in rows} == {"paid": 650.0, "pending": 25.0}


def test_iter_run_single_fragment_fast_path_uses_merge_spec(
    pg_con: duckdb.DuckDBPyConnection,
) -> None:
    catalog = _catalog(_orders_cube())
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], order=[("revenue", "desc")], limit=1),
        catalog,
    )
    # The single-fragment fast path streams straight from merge_spec and
    # never renders/executes merge SQL — proven by last_iter_run_used_fast_path
    # below plus the correct rows, with no merge step in the loop.

    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, AsyncDuckDBAdapter(pg_con))

    async def collect() -> list[tuple[Any, ...]]:
        out: list[tuple[Any, ...]] = []
        async for chunk in engine.iter_run(plan, chunk_rows=100):
            out.extend(chunk)
        return out

    rows = _run(collect())
    assert rows == [(675.0,)]
    assert engine.last_iter_run_used_fast_path


def test_iter_run_multi_fragment_skips_fast_path(
    pg_con: duckdb.DuckDBPyConnection,
    bq_con: duckdb.DuckDBPyConnection,
) -> None:
    """Two fragments → the merge needs a JOIN; can only run in DuckDB."""
    catalog = _catalog(_orders_cube(), _customers_cube())
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
        ),
        catalog,
    )
    assert len(plan.fragments) == 2

    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, _AsyncDialectTranslatingAdapter(pg_con))
    engine.register(Dialect.BIGQUERY, _AsyncDialectTranslatingAdapter(bq_con))

    async def collect() -> list[tuple[Any, ...]]:
        out: list[tuple[Any, ...]] = []
        async for chunk in engine.iter_run(plan, chunk_rows=100):
            out.extend(chunk)
        return out

    rows = _run(collect())
    assert not engine.last_iter_run_used_fast_path
    assert {r[0] for r in rows} == {"EU", "US"}


def test_iter_run_fast_path_applies_order_by_and_limit(
    pg_con: duckdb.DuckDBPyConnection,
) -> None:
    """The Python-side merge handles ORDER BY + LIMIT correctly —
    so a fast-path result is identical to what DuckDB would return."""
    catalog = _catalog(_orders_cube())
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["orders.status"],
            order=[("revenue", "desc")],
            limit=1,
        ),
        catalog,
    )
    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, AsyncDuckDBAdapter(pg_con))

    async def collect() -> list[tuple[Any, ...]]:
        out: list[tuple[Any, ...]] = []
        async for chunk in engine.iter_run(plan, chunk_rows=100):
            out.extend(chunk)
        return out

    rows = _run(collect())
    assert engine.last_iter_run_used_fast_path
    assert len(rows) == 1
    # paid (650) outranks pending (25); LIMIT 1 keeps only paid.
    assert rows[0] == ("paid", 650.0)


def test_iter_run_fast_path_handles_avg_decomposition(
    pg_con: duckdb.DuckDBPyConnection,
) -> None:
    """An AVG measure decomposes into stored sum + count columns at
    the fragment; the merge composes them via SUM(sum)/NULLIF(SUM(count),
    0). The fast path recognises this shape and computes the division
    in Python."""
    catalog = _catalog(_orders_cube())
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.avg_amount"],
            dimensions=["orders.status"],
        ),
        catalog,
    )
    assert len(plan.fragments) == 1
    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, AsyncDuckDBAdapter(pg_con))

    async def collect() -> list[tuple[Any, ...]]:
        out: list[tuple[Any, ...]] = []
        async for chunk in engine.iter_run(plan, chunk_rows=100):
            out.extend(chunk)
        return out

    rows = _run(collect())
    assert engine.last_iter_run_used_fast_path
    by_status = {r[0]: r[1] for r in rows}
    # paid: (100+200+50+300)/4 = 162.5
    # pending: 25/1 = 25.0
    assert abs(by_status["paid"] - 162.5) < 1e-9
    assert abs(by_status["pending"] - 25.0) < 1e-9


def test_iter_run_fast_path_streams_in_requested_chunks(
    pg_con: duckdb.DuckDBPyConnection,
) -> None:
    """``chunk_rows=1`` yields one row per chunk even on the fast path."""
    catalog = _catalog(_orders_cube())
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["orders.status"]),
        catalog,
    )
    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, AsyncDuckDBAdapter(pg_con))

    async def collect() -> list[int]:
        sizes: list[int] = []
        async for chunk in engine.iter_run(plan, chunk_rows=1):
            sizes.append(len(chunk))
        return sizes

    sizes = _run(collect())
    assert engine.last_iter_run_used_fast_path
    assert sizes == [1, 1]  # two status groups, one row each


@pytest.mark.parametrize("explicit_merge", [False, True], ids=["inline", "explicit"])
@pytest.mark.parametrize(
    ("amount_type", "source_rows", "expected"),
    [
        ("DECIMAL(12, 2)", [(1, 10, Decimal("12.34"))], [("EU", Decimal("12.34"))]),
        ("DECIMAL(12, 2)", [(1, 10, None)], [("EU", None)]),
        ("DECIMAL(12, 2)", [], []),
        ("INTEGER", [(1, 10, 12)], [("EU", 12)]),
        ("DOUBLE", [(1, 10, 12.5)], [("EU", 12.5)]),
    ],
    ids=["decimal", "all-null", "empty", "integer", "float"],
)
def test_async_merge_preserves_physical_numeric_schema(
    amount_type: str,
    explicit_merge: bool,
    source_rows: list[tuple[int, int, Any]],
    expected: list[tuple[Any, ...]],
) -> None:
    orders = duckdb.connect(":memory:")
    orders.execute(f"CREATE TABLE orders (id INTEGER, customer_id INTEGER, amount {amount_type})")
    if source_rows:
        orders.executemany("INSERT INTO orders VALUES (?, ?, ?)", source_rows)
    customers = duckdb.connect(":memory:")
    customers.execute("CREATE TABLE customers (id INTEGER, region TEXT)")
    customers.execute("INSERT INTO customers VALUES (10, 'EU')")
    catalog = _catalog(_orders_cube(), _customers_cube())
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["customers.region"]),
        catalog,
    )

    class AsyncTypedAdapter:
        def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
            self.inner = DuckDBAdapter(connection)

        async def execute(self, sql: str, params: Mapping[str, Any]) -> AdapterResult:
            return self.inner.execute(sql, params)

    merge_engine = to_async_merge_engine(DuckDBMergeEngine()) if explicit_merge else None
    engine = AsyncEngine(merge_engine=merge_engine)
    engine.register(Dialect.POSTGRES, AsyncTypedAdapter(orders))
    engine.register(Dialect.BIGQUERY, AsyncTypedAdapter(customers))

    result = _run(engine.run(plan))

    assert result.rows == expected
    if source_rows and source_rows[0][2] is not None:
        assert type(result.rows[0][1]) is type(source_rows[0][2])


@pytest.mark.parametrize(
    ("terminal", "expected_rows"),
    [
        ("exhaustion", [("paid", 650.0), ("pending", 25.0)]),
        ("early-close", [("paid", 650.0)]),
        ("iteration-error", []),
        ("validation-error", []),
    ],
    ids=["exhaustion", "early-close", "iteration-error", "validation-error"],
)
def test_fast_stream_closes_acquired_adapter_rows(
    pg_con: duckdb.DuckDBPyConnection,
    terminal: str,
    expected_rows: list[tuple[Any, ...]],
) -> None:
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["orders.status"]),
        _catalog(_orders_cube()),
    )

    class CloseableRows:
        def __init__(self) -> None:
            self.rows = iter([("paid", 650.0), ("pending", 25.0)])
            self.closed = False
            self.calls = 0

        def __iter__(self) -> CloseableRows:
            return self

        def __next__(self) -> tuple[Any, ...]:
            self.calls += 1
            if terminal == "iteration-error" and self.calls == 2:
                raise RuntimeError("row iteration failed")
            return next(self.rows)

        def close(self) -> None:
            self.closed = True

    rows = CloseableRows()

    class CloseableAdapter:
        async def execute(self, sql: str, params: Mapping[str, Any]) -> AdapterResult:
            columns = (
                ["wrong"] if terminal == "validation-error" else list(plan.fragments[0].columns)
            )
            return AdapterResult(columns=columns, rows=rows)

    engine = AsyncEngine()
    engine.register(Dialect.POSTGRES, CloseableAdapter())

    async def drive() -> list[tuple[Any, ...]]:
        stream = engine.iter_run(plan, chunk_rows=1)
        out: list[tuple[Any, ...]] = []
        if terminal == "early-close":
            out.extend(await stream.__anext__())
            await stream.aclose()
        elif terminal == "iteration-error":
            with pytest.raises(RuntimeError, match="row iteration failed"):
                while True:
                    await stream.__anext__()
        elif terminal == "validation-error":
            with pytest.raises(ExecutionContractError, match="columns do not match"):
                await stream.__anext__()
        else:
            async for chunk in stream:
                out.extend(chunk)
        return out

    actual = _run(drive())

    assert actual == expected_rows
    assert rows.closed
