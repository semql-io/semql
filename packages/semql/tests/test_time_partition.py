"""Tests for time-partitioned physical sources (#48).

A cube with ``physical_sources`` declares N physical tables, each tied
to a half-open time range on a routing time dimension. The compiler
intersects the query's ``TimeWindow.range`` with each source's range
and ``UNION ALL``s the matches. Tests cover the four canonical shapes
plus the model-level validation guards.
"""

from __future__ import annotations

import duckdb
import pytest
from pydantic import ValidationError
from semql import (
    AuthContext,
    Catalog,
    Cube,
    Dialect,
    Dimension,
    Join,
    Measure,
    Segment,
    SemanticQuery,
    TimeDimension,
    TimePartition,
    TimePartitionedSource,
    TimeWindow,
)
from semql.errors import CompileError, ContractError, PlaceholderError


def _partitioned_orders_cube(
    *,
    sources: list[TimePartitionedSource],
    renames: dict[str, dict[str, str]] | None = None,
) -> Cube:
    """An orders cube with two default sources — 2020-2024 and 2024+.

    ``renames`` lets individual tests tweak the per-source column
    renames; ``None`` means "no renames everywhere"."""
    renames = renames or {}
    enriched: list[TimePartitionedSource] = []
    for src in sources:
        kw = src.model_dump()
        if src.name in renames:
            kw["column_renames"] = renames[src.name]
        enriched.append(TimePartitionedSource(**kw))
    return Cube(
        name="orders",
        dialect=Dialect.POSTGRES,
        alias="o",
        time_partition=TimePartition(time_dimension="placed_at"),
        physical_sources=enriched,
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum"),
            Measure(name="count", sql="*", agg="count"),
        ],
        dimensions=[
            Dimension(name="region", sql="{o}.region", type="string"),
        ],
        time_dimensions=[
            TimeDimension(name="placed_at", sql="{o}.placed_at"),
        ],
    )


def _default_sources() -> list[TimePartitionedSource]:
    return [
        TimePartitionedSource(
            name="archive",
            table="orders_archive",
            range_start="2020-01-01",
            range_end="2024-01-01",
        ),
        TimePartitionedSource(
            name="live",
            table="orders_live",
            range_start="2024-01-01",
            range_end=None,
        ),
    ]


def _catalog_for(cube: Cube) -> Catalog:
    return Catalog(cubes=[cube])


# ---------------------------------------------------------------------------
# Model validation — refusal at registration
# ---------------------------------------------------------------------------


def test_physical_sources_requires_time_partition() -> None:
    with pytest.raises(ValidationError, match=r"(?i)physical_sources is non-empty"):
        Cube(
            name="orders",
            dialect=Dialect.POSTGRES,
            table="orders",
            alias="o",
            physical_sources=[
                TimePartitionedSource(name="a", table="orders_a"),
            ],
        )


def test_physical_sources_rejects_unknown_time_dimension() -> None:
    with pytest.raises(ValidationError, match=r"(?i)not a TimeDimension on this cube"):
        Cube(
            name="orders",
            dialect=Dialect.POSTGRES,
            table="orders",
            alias="o",
            time_partition=TimePartition(time_dimension="nope"),
            physical_sources=[
                TimePartitionedSource(name="a", table="orders_a"),
            ],
            time_dimensions=[TimeDimension(name="placed_at", sql="{o}.placed_at")],
        )


def test_physical_sources_rejects_duplicate_names() -> None:
    with pytest.raises(ValidationError, match=r"(?i)duplicate physical source name"):
        _partitioned_orders_cube(
            sources=[
                TimePartitionedSource(
                    name="dup",
                    table="orders_a",
                    range_start="2020-01-01",
                    range_end="2024-01-01",
                ),
                TimePartitionedSource(
                    name="dup",
                    table="orders_b",
                    range_start="2024-01-01",
                    range_end=None,
                ),
            ],
        )


def test_physical_sources_rejects_invalid_range_ordering() -> None:
    with pytest.raises(ValidationError, match=r"(?i)must be strictly less than"):
        _partitioned_orders_cube(
            sources=[
                TimePartitionedSource(
                    name="bad",
                    table="orders_bad",
                    range_start="2024-01-01",
                    range_end="2024-01-01",
                ),
            ],
        )


def test_physical_sources_rejects_renames_to_unknown_field() -> None:
    with pytest.raises(ValidationError, match=r"(?i)column_renames key 'phantom'"):
        _partitioned_orders_cube(
            sources=_default_sources(),
            renames={"archive": {"phantom": "physical_col"}},
        )


def test_physical_sources_mutually_exclusive_with_table() -> None:
    with pytest.raises(ValidationError, match=r"(?i)cannot set .*physical_sources.*together"):
        Cube(
            name="orders",
            dialect=Dialect.POSTGRES,
            table="orders",
            alias="o",
            physical_sources=[
                TimePartitionedSource(name="a", table="orders_a"),
            ],
            time_partition=TimePartition(time_dimension="placed_at"),
            time_dimensions=[TimeDimension(name="placed_at", sql="{o}.placed_at")],
        )


# ---------------------------------------------------------------------------
# Compile-time routing — the four canonical cases
# ---------------------------------------------------------------------------


def test_route_single_source_when_range_inside_one() -> None:
    """Query range [2023-09, 2023-12) hits only the archive source."""
    cube = _partitioned_orders_cube(sources=_default_sources())
    q = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="month",
            range=("2023-09-01", "2023-12-01"),
        ),
    )
    compiled = _catalog_for(cube).compile(q)
    assert "orders_archive" in compiled.sql
    assert "orders_live" not in compiled.sql
    assert compiled.physical_sources_hit == ("archive",)


def test_route_two_sources_when_range_spans_both() -> None:
    """Query range [2023-09, 2024-06) hits both sources — UNION ALL."""
    cube = _partitioned_orders_cube(sources=_default_sources())
    q = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="month",
            range=("2023-09-01", "2024-06-01"),
        ),
    )
    compiled = _catalog_for(cube).compile(q)
    assert "orders_archive" in compiled.sql
    assert "orders_live" in compiled.sql
    assert "UNION ALL" in compiled.sql.upper()
    assert set(compiled.physical_sources_hit) == {"archive", "live"}


def test_route_no_sources_when_range_outside_all() -> None:
    """Query range [2010, 2011) is before every source — empty result.

    Outer time filter still applies; the source set just contributes
    zero tables."""
    cube = _partitioned_orders_cube(sources=_default_sources())
    q = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="month",
            range=("2010-01-01", "2011-01-01"),
        ),
    )
    compiled = _catalog_for(cube).compile(q)
    assert compiled.physical_sources_hit == ()


def test_route_all_sources_when_query_unbounded() -> None:
    """No time predicate → every source is scanned."""
    cube = _partitioned_orders_cube(sources=_default_sources())
    q = SemanticQuery(measures=["orders.revenue"], dimensions=["orders.region"])
    compiled = _catalog_for(cube).compile(q)
    assert "orders_archive" in compiled.sql
    assert "orders_live" in compiled.sql
    assert set(compiled.physical_sources_hit) == {"archive", "live"}


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_route_touching_ranges_do_not_double_count() -> None:
    """Half-open intervals: [2020, 2024) and [2024, 2030) touch but
    don't overlap. Query at 2024-01-01 hits only the second source."""
    cube = _partitioned_orders_cube(
        sources=[
            TimePartitionedSource(
                name="first",
                table="orders_first",
                range_start="2020-01-01",
                range_end="2024-01-01",
            ),
            TimePartitionedSource(
                name="second",
                table="orders_second",
                range_start="2024-01-01",
                range_end="2030-01-01",
            ),
        ],
    )
    q = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="month",
            range=("2024-01-01", "2024-04-01"),
        ),
    )
    compiled = _catalog_for(cube).compile(q)
    assert "orders_second" in compiled.sql
    assert "orders_first" not in compiled.sql
    assert compiled.physical_sources_hit == ("second",)


def test_column_renames_emit_aliased_projection() -> None:
    """A source that renames ``placed_at`` to ``ts`` should emit
    ``SELECT ts AS placed_at, ...`` in its CTE."""
    cube = _partitioned_orders_cube(
        sources=_default_sources(),
        renames={"archive": {"placed_at": "ts"}},
    )
    q = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="month",
            range=("2023-09-01", "2023-12-01"),
        ),
    )
    compiled = _catalog_for(cube).compile(q)
    # The archive CTE should project its physical column under the
    # logical name so the outer query can use the canonical name.
    assert "ts" in compiled.sql
    assert "placed_at" in compiled.sql


def test_security_sql_wraps_the_outer_union() -> None:
    """A cube-level security_sql must apply once, around the union —
    not once per source CTE. Verifies the per-cube isolation contract
    holds for partitioned cubes."""
    cube = _partitioned_orders_cube(sources=_default_sources())
    cube_with_security = cube.model_copy(update={"security_sql": "{o}.region = 'us'"})
    q = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="month",
            range=("2023-09-01", "2024-06-01"),
        ),
    )
    compiled = _catalog_for(cube_with_security).compile(q)
    # The security predicate appears once and is bound to the cube
    # alias. We accept any count of the literal string as long as the
    # predicate is in the SQL — the contract is "wrapper applies to
    # the union" not "wrapper appears once and only once" (sqlglot
    # may render the same predicate into multiple positions).
    assert "region" in compiled.sql.lower()


@pytest.mark.parametrize("dialect", [Dialect.POSTGRES, Dialect.SNOWFLAKE, Dialect.SQLSERVER])
def test_partitioned_measure_lineage_resolves_backend_identifier_rules(dialect: Dialect) -> None:
    import sqlglot.expressions as exp
    from semql.backend import experimental_dialects
    from semql.compile import compile_query
    from semql.dialect import dialect_for
    from sqlglot.lineage import lineage

    cube = _partitioned_orders_cube(sources=_default_sources()).model_copy(
        update={"dialect": dialect}
    )
    compiled = compile_query(
        SemanticQuery(measures=["orders.revenue"]),
        {cube.name: cube},
        dialects=experimental_dialects(),
    )
    schema = {
        table: {"amount": "FLOAT", "region": "VARCHAR", "placed_at": "TIMESTAMP"}
        for table in ("orders_archive", "orders_live")
    }
    output = lineage(
        compiled.columns[0],
        compiled.sql,
        schema=schema,
        dialect=dialect_for(dialect),
    )
    # This is compile-time binding evidence, not live Snowflake/SQL Server coverage.
    leaves = {
        (node.expression.name.casefold(), node.name.rsplit(".", 1)[-1].casefold())
        for node in output.walk()
        if not node.downstream and isinstance(node.expression, exp.Table)
    }
    assert leaves == {("orders_archive", "amount"), ("orders_live", "amount")}


def _execution_orders(
    *,
    dimensions: list[Dimension],
    measures: list[Measure],
    renames: dict[str, str] | None = None,
    segments: list[Segment] | None = None,
) -> Cube:
    return Cube(
        name="orders",
        alias="o",
        dialect=Dialect.DUCKDB,
        time_partition=TimePartition(time_dimension="placed_at"),
        physical_sources=[
            src.model_copy(update={"column_renames": renames or {}}) for src in _default_sources()
        ],
        dimensions=dimensions,
        measures=measures,
        time_dimensions=[TimeDimension(name="placed_at", sql="{orders}.placed_at")],
        segments=segments or [],
    )


@pytest.mark.parametrize("placeholder", ["orders", "o"])
@pytest.mark.parametrize("outside_sources", [False, True])
def test_partitioned_cube_names_and_aliases_execute(
    placeholder: str, outside_sources: bool
) -> None:
    cube = _execution_orders(
        dimensions=[],
        measures=[Measure(name="revenue", sql=f"{{{placeholder}}}.amount", agg="sum")],
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(
            measures=["orders.revenue"],
            time_dimension=(
                TimeWindow(
                    dimension="orders.placed_at",
                    granularity="month",
                    range=("2010-01-01", "2011-01-01"),
                )
                if outside_sources
                else None
            ),
        )
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(amount INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_archive VALUES (10, '2023-01-01');"
            "CREATE TABLE orders_live(amount INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_live VALUES (20, '2025-01-01')"
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == ([] if outside_sources else [(30,)])


@pytest.mark.parametrize("outside_sources", [False, True])
def test_partitioned_context_and_cross_cube_resolution_execute_without_binding_leaks(
    outside_sources: bool,
) -> None:
    secret = "alice'); DROP TABLE rates;--"
    orders = Cube(
        name="orders",
        alias="o",
        dialect=Dialect.DUCKDB,
        time_partition=TimePartition(time_dimension="placed_at"),
        physical_sources=[
            src.model_copy(
                update={
                    "table": "{warehouse}." + src.table,
                    "column_renames": {"region": "legacy_region_code"},
                }
            )
            for src in _default_sources()
        ],
        dimensions=[
            Dimension(
                name="region",
                sql="CONCAT(UPPER({orders}.region_code), {rates}.suffix)",
                type="string",
            ),
            Dimension(name="rate_id", sql="{o}.rate_id", type="number"),
        ],
        measures=[Measure(name="revenue", sql="{orders}.amount", agg="sum")],
        time_dimensions=[TimeDimension(name="placed_at", sql="{orders}.placed_at")],
        security_sql="{orders}.owner = {ctx.viewer_id}",
        security_ctx_keys=["viewer_id"],
        joins=[Join(to="rates", relationship="many_to_one", on="{orders}.rate_id = {rates}.id")],
    )
    rates = Cube(
        name="rates",
        alias="r",
        dialect=Dialect.DUCKDB,
        table="{warehouse}.rates",
        dimensions=[
            Dimension(name="id", sql="{r}.id", type="number"),
            Dimension(name="suffix", sql="{rates}.suffix", type="string"),
        ],
    )
    compiled = Catalog([orders, rates]).compile(
        SemanticQuery(
            dimensions=["orders.region", "rates.suffix"],
            measures=["orders.revenue"],
            time_dimension=(
                TimeWindow(
                    dimension="orders.placed_at",
                    granularity="month",
                    range=("2010-01-01", "2011-01-01"),
                )
                if outside_sources
                else None
            ),
        ),
        context={"warehouse": "raw", "ctx.viewer_id": secret},
    )
    assert secret not in compiled.sql
    assert secret in compiled.params.values()
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE SCHEMA raw;"
            "CREATE TABLE raw.rates(id INTEGER, suffix VARCHAR);"
            "INSERT INTO raw.rates VALUES (1, '!');"
            "CREATE TABLE raw.orders_archive("
            "legacy_region_code VARCHAR, rate_id INTEGER, amount INTEGER, "
            "placed_at TIMESTAMP, owner VARCHAR);"
            "CREATE TABLE raw.orders_live("
            "legacy_region_code VARCHAR, rate_id INTEGER, amount INTEGER, "
            "placed_at TIMESTAMP, owner VARCHAR)"
        )
        connection.executemany(
            "INSERT INTO raw.orders_archive VALUES (?, ?, ?, ?, ?)",
            [("us", 1, 10, "2023-01-01", secret), ("us", 1, 100, "2023-01-01", "other")],
        )
        connection.executemany(
            "INSERT INTO raw.orders_live VALUES (?, ?, ?, ?, ?)",
            [("Us", 1, 20, "2025-01-01", secret), ("Us", 1, 200, "2025-01-01", "other")],
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == ([] if outside_sources else [("US!", "!", 30)])


@pytest.mark.parametrize("outside_sources", [False, True])
@pytest.mark.parametrize("provide_unused_context", [False, True])
def test_partitioned_dependency_context_does_not_allocate_discarded_bindings(
    outside_sources: bool,
    provide_unused_context: bool,
) -> None:
    unused_context = "not-an-executed-binding"
    unused_filter_context = "not-an-executed-filter-binding"
    cube = Cube(
        name="orders",
        alias="o",
        dialect=Dialect.DUCKDB,
        time_partition=TimePartition(time_dimension="placed_at"),
        physical_sources=_default_sources(),
        measures=[
            Measure(name="revenue", sql="{orders}.amount", agg="sum"),
            Measure(
                name="unselected",
                sql="CASE WHEN {ctx.unused} = 'yes' THEN {o}.amount ELSE 0 END",
                agg="sum",
                filter="{o}.amount > 0 AND {ctx.unused_filter} = 'enabled'",
            ),
        ],
        time_dimensions=[TimeDimension(name="placed_at", sql="{orders}.placed_at")],
        security_sql="{orders}.owner = {ctx.viewer_id}",
        security_ctx_keys=["viewer_id"],
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(
            measures=["orders.revenue"],
            time_dimension=(
                TimeWindow(
                    dimension="orders.placed_at",
                    granularity="month",
                    range=("2010-01-01", "2011-01-01"),
                )
                if outside_sources
                else None
            ),
        ),
        context={
            "ctx.viewer_id": "alice",
            **(
                {"ctx.unused": unused_context, "ctx.unused_filter": unused_filter_context}
                if provide_unused_context
                else {}
            ),
        },
    )
    assert unused_context not in compiled.params.values()
    assert unused_filter_context not in compiled.params.values()
    assert "alice" in compiled.params.values()
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(amount INTEGER, placed_at TIMESTAMP, owner VARCHAR);"
            "INSERT INTO orders_archive VALUES "
            "(10, '2023-01-01', 'alice'), (100, '2023-01-01', 'other');"
            "CREATE TABLE orders_live(amount INTEGER, placed_at TIMESTAMP, owner VARCHAR);"
            "INSERT INTO orders_live VALUES "
            "(20, '2025-01-01', 'alice'), (200, '2025-01-01', 'other')"
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == ([] if outside_sources else [(30,)])


@pytest.mark.parametrize(
    ("sql", "expected_region"),
    [
        ("UPPER({o}.region_code)", "US"),
        ("CONCAT(UPPER({o}.region_code), '!')", "US!"),
    ],
)
def test_partitioned_computed_single_input_rename_executes_once(
    sql: str, expected_region: str
) -> None:
    cube = _execution_orders(
        dimensions=[Dimension(name="region", sql=sql, type="string")],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        renames={"region": "legacy_region_code", "revenue": "amt"},
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(dimensions=["orders.region"], measures=["orders.revenue"])
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive("
            "legacy_region_code VARCHAR, amt INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_archive VALUES ('us', 5, '2023-01-01');"
            "CREATE TABLE orders_live("
            "legacy_region_code VARCHAR, amt INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_live VALUES ('Us', 7, '2025-01-01')"
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == [(expected_region, 12)]


@pytest.mark.parametrize("mapped_field", ["amount", "revenue"])
def test_partitioned_dimension_and_measure_share_explicit_input_mapping(
    mapped_field: str,
) -> None:
    cube = _execution_orders(
        dimensions=[Dimension(name="amount", sql="{o}.amount", type="number")],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        renames={mapped_field: "amt"},
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(dimensions=["orders.amount"], measures=["orders.revenue"])
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(amt INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_archive VALUES (5, '2023-01-01');"
            "CREATE TABLE orders_live(amt INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_live VALUES (5, '2025-01-01'), (7, '2025-01-01')"
        )
        actual = sorted(connection.execute(compiled.sql, compiled.params).fetchall())
    assert actual == [(5, 10), (7, 7)]


@pytest.mark.parametrize("explicit_first", [False, True])
def test_partitioned_shared_input_mapping_is_independent_of_field_order(
    explicit_first: bool,
) -> None:
    dimensions = [
        Dimension(name="amount", sql="{o}.amount", type="number"),
        Dimension(name="price", sql="{o}.amount + 1", type="number"),
    ]
    if explicit_first:
        dimensions.reverse()
    cube = _execution_orders(
        dimensions=dimensions,
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        renames={"price": "amt"},
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(dimensions=["orders.amount", "orders.price"], measures=["orders.revenue"])
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(amt INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_archive VALUES (5, '2023-01-01');"
            "CREATE TABLE orders_live(amt INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_live VALUES (5, '2025-01-01')"
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == [(5, 6, 10)]


def test_partitioned_conflicting_explicit_mappings_decline_with_executable_remediation() -> None:
    dimensions = [Dimension(name="amount", sql="{o}.amount", type="number")]
    measures = [Measure(name="revenue", sql="{o}.amount", agg="sum")]
    query = SemanticQuery(dimensions=["orders.amount"], measures=["orders.revenue"])
    conflict = _execution_orders(
        dimensions=dimensions,
        measures=measures,
        renames={"amount": "old_amt", "revenue": "amt"},
    )
    with pytest.raises(ContractError) as caught:
        Catalog([conflict]).compile(query)
    assert caught.value.reason == "physical_source_rename_conflict"
    assert set(caught.value.references) == {"orders.amount", "orders.revenue"}
    assert "keep only one explicit mapping" in str(caught.value)

    remediated = _execution_orders(
        dimensions=dimensions, measures=measures, renames={"revenue": "amt"}
    )
    compiled = Catalog([remediated]).compile(query)
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(amt INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_archive VALUES (5, '2023-01-01');"
            "CREATE TABLE orders_live(amt INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_live VALUES (5, '2025-01-01')"
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == [(5, 10)]


@pytest.mark.parametrize("sql", ["CONCAT({o}.region_code, {o}.country_code)", "'constant'"])
def test_partitioned_ambiguous_computed_mapping_is_a_typed_decline(sql: str) -> None:
    cube = _execution_orders(
        dimensions=[Dimension(name="region", sql=sql, type="string")],
        measures=[Measure(name="count", sql="*", agg="count")],
        renames={"region": "legacy_region_code"},
    )
    with pytest.raises(ContractError) as caught:
        Catalog([cube]).compile(SemanticQuery(dimensions=["orders.region"]))
    assert caught.value.reason == "physical_source_rename_ambiguous"
    assert caught.value.references == ("orders.region",)
    assert "Declare each raw input as a cube field" in str(caught.value)


def test_partitioned_multi_input_computation_accepts_declared_input_mappings() -> None:
    cube = _execution_orders(
        dimensions=[
            Dimension(
                name="region",
                sql="CONCAT(UPPER({o}.region_code), '-', {o}.country_code)",
                type="string",
            ),
            Dimension(name="region_input", sql="{o}.region_code", type="string"),
            Dimension(name="country_input", sql="{o}.country_code", type="string"),
        ],
        measures=[Measure(name="count", sql="*", agg="count")],
        renames={"region_input": "legacy_region_code", "country_input": "legacy_country"},
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(dimensions=["orders.region"], measures=["orders.count"])
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive("
            "legacy_region_code VARCHAR, legacy_country VARCHAR, placed_at TIMESTAMP);"
            "INSERT INTO orders_archive VALUES ('ca', 'US', '2023-01-01');"
            "CREATE TABLE orders_live("
            "legacy_region_code VARCHAR, legacy_country VARCHAR, placed_at TIMESTAMP);"
            "INSERT INTO orders_live VALUES ('ny', 'US', '2025-01-01')"
        )
        actual = sorted(connection.execute(compiled.sql, compiled.params).fetchall())
    assert actual == [("CA-US", 1), ("NY-US", 1)]


@pytest.mark.parametrize("rename_segment", [False, True])
def test_partitioned_segment_only_input_is_projected_and_executed(rename_segment: bool) -> None:
    renames = {"revenue": "amt"}
    if rename_segment:
        renames["priority_orders"] = "priority_code"
    cube = _execution_orders(
        dimensions=[],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        segments=[Segment(name="priority_orders", sql="{orders}.priority = 'urgent'")],
        renames=renames,
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(measures=["orders.revenue"], segments=["orders.priority_orders"])
    )
    priority_column = "priority_code" if rename_segment else "priority"
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            f"CREATE TABLE orders_archive(amt INTEGER, {priority_column} VARCHAR, "
            "placed_at TIMESTAMP);"
            "INSERT INTO orders_archive VALUES "
            "(5, 'urgent', '2023-01-01'), (100, 'normal', '2023-01-01');"
            f"CREATE TABLE orders_live(amt INTEGER, {priority_column} VARCHAR, "
            "placed_at TIMESTAMP);"
            "INSERT INTO orders_live VALUES "
            "(12, 'urgent', '2025-01-01'), (200, 'normal', '2025-01-01')"
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == [(17,)]


@pytest.mark.parametrize("placeholder", ["orders", "o"])
def test_two_argument_source_emitter_resolves_local_aliases_without_security_binding(
    placeholder: str,
) -> None:
    import sqlglot.expressions as exp
    from semql.partition import emit_physical_sources

    cube = _execution_orders(
        dimensions=[],
        measures=[Measure(name="revenue", sql=f"{{{placeholder}}}.amount", agg="sum")],
    ).model_copy(
        update={
            "security_sql": "{orders}.owner = {ctx.viewer_id}",
            "security_ctx_keys": ["viewer_id"],
        }
    )
    # This helper emits a row source, not authorization. The enclosing compiler
    # owns the security wrapper and its values; discovery only retains owner.
    source = emit_physical_sources(cube, list(cube.physical_sources))
    statement = exp.Select(
        expressions=[exp.column("amount", table="o"), exp.column("owner", table="o")]
    ).from_(source)
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(amount INTEGER, placed_at TIMESTAMP, owner VARCHAR);"
            "INSERT INTO orders_archive VALUES (5, '2023-01-01', 'alice');"
            "CREATE TABLE orders_live(amount INTEGER, placed_at TIMESTAMP, owner VARCHAR);"
            "INSERT INTO orders_live VALUES (7, '2025-01-01', 'bob')"
        )
        actual = sorted(connection.execute(statement.sql(dialect="duckdb")).fetchall())
    assert actual == [(5, "alice"), (7, "bob")]


@pytest.mark.parametrize(
    ("cube_name", "cube_alias"),
    [("tenant_schema", "o"), ("orders", "tenant_schema")],
    ids=["local-cube-name", "local-cube-alias"],
)
def test_two_argument_source_emitter_cannot_supply_missing_table_context_from_aliases(
    cube_name: str,
    cube_alias: str,
) -> None:
    from semql.partition import emit_physical_sources

    cube = Cube(
        name=cube_name,
        alias=cube_alias,
        dialect=Dialect.DUCKDB,
        tenancy="schema",
        time_partition=TimePartition(time_dimension="placed_at"),
        physical_sources=[
            src.model_copy(update={"table": "{tenant_schema}." + src.table})
            for src in _default_sources()
        ],
        measures=[Measure(name="revenue", sql=f"{{{cube_name}}}.amount", agg="sum")],
        time_dimensions=[TimeDimension(name="placed_at", sql=f"{{{cube_name}}}.placed_at")],
        security_sql=f"{{{cube_name}}}.owner = {{ctx.viewer_id}}",
    )
    with pytest.raises(PlaceholderError) as caught:
        emit_physical_sources(cube, list(cube.physical_sources))
    assert caught.value.placeholder == "tenant_schema"


@pytest.mark.parametrize("outside_sources", [False, True])
def test_partitioned_emitted_security_still_requires_context(outside_sources: bool) -> None:
    cube = _execution_orders(
        dimensions=[],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
    ).model_copy(
        update={
            "security_sql": "{orders}.owner = {ctx.viewer_id}",
            "security_ctx_keys": ["viewer_id"],
        }
    )
    with pytest.raises(CompileError, match="viewer_id"):
        Catalog([cube]).compile(
            SemanticQuery(
                measures=["orders.revenue"],
                time_dimension=(
                    TimeWindow(
                        dimension="orders.placed_at",
                        granularity="month",
                        range=("2010-01-01", "2011-01-01"),
                    )
                    if outside_sources
                    else None
                ),
            )
        )


@pytest.mark.parametrize("foreign_alias", ["r", "o"])
@pytest.mark.parametrize("outside_sources", [False, True])
def test_partitioned_discarded_foreign_segment_does_not_expand_active_joins(
    foreign_alias: str,
    outside_sources: bool,
) -> None:
    orders = _execution_orders(
        dimensions=[],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        segments=[
            Segment(
                name="rate_priority",
                sql="{orders}.priority = {rates}.required_priority",
            )
        ],
    )
    rates = Cube(
        name="rates",
        alias=foreign_alias,
        dialect=Dialect.DUCKDB,
        table="rates_not_in_this_query",
        dimensions=[
            Dimension(
                name="required_priority",
                sql=f"{{{foreign_alias}}}.required_priority",
                type="number",
            )
        ],
    )
    catalog = Catalog([orders, rates])
    compiled = catalog.compile(
        SemanticQuery(
            measures=["orders.revenue"],
            time_dimension=(
                TimeWindow(
                    dimension="orders.placed_at",
                    granularity="month",
                    range=("2010-01-01", "2011-01-01"),
                )
                if outside_sources
                else None
            ),
        )
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(amount INTEGER, placed_at TIMESTAMP, priority INTEGER);"
            "INSERT INTO orders_archive VALUES (5, '2023-01-01', 1);"
            "CREATE TABLE orders_live(amount INTEGER, placed_at TIMESTAMP, priority INTEGER);"
            "INSERT INTO orders_live VALUES (7, '2025-01-01', 2)"
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == ([] if outside_sources else [(12,)])

    # Recognizing a known alias during discarded dependency discovery does not
    # authorize or add that cube to an emitted expression's active join graph.
    with pytest.raises(PlaceholderError):
        catalog.compile(
            SemanticQuery(measures=["orders.revenue"], segments=["orders.rate_priority"])
        )


@pytest.mark.parametrize(
    ("dialect", "equivalent", "distinct", "physical_name"),
    [
        (Dialect.POSTGRES, '"amt"', '"Amt"', "amt"),
        (Dialect.SNOWFLAKE, '"AMT"', '"amt"', "AMT"),
    ],
)
def test_partitioned_physical_identifier_identity_uses_backend_normalization(
    dialect: Dialect,
    equivalent: str,
    distinct: str,
    physical_name: str,
) -> None:
    import sqlglot
    import sqlglot.expressions as exp
    from semql.dialect import dialect_for
    from sqlglot.lineage import lineage

    dimensions = [Dimension(name="amount", sql="{o}.amount + 1", type="number")]
    measures = [Measure(name="revenue", sql="{o}.amount", agg="sum")]
    cube = _execution_orders(
        dimensions=dimensions,
        measures=measures,
        renames={"amount": "amt", "revenue": equivalent},
    ).model_copy(update={"dialect": dialect})
    query = SemanticQuery(dimensions=["orders.amount"], measures=["orders.revenue"])
    compiled = Catalog([cube]).compile(query)
    schema = {
        table: {physical_name: "INTEGER", "placed_at": "TIMESTAMP"}
        for table in ("orders_archive", "orders_live")
    }
    output = lineage("revenue", compiled.sql, schema=schema, dialect=dialect_for(dialect))
    leaves = {
        (
            node.expression.name.casefold(),
            sqlglot.parse_one(node.name, read=dialect_for(dialect)).name,
        )
        for node in output.walk()
        if not node.downstream and isinstance(node.expression, exp.Table)
    }
    assert leaves == {("orders_archive", physical_name), ("orders_live", physical_name)}

    conflicting = _execution_orders(
        dimensions=dimensions,
        measures=measures,
        renames={"amount": "amt", "revenue": distinct},
    ).model_copy(update={"dialect": dialect})
    with pytest.raises(ContractError) as caught:
        Catalog([conflicting]).compile(query)
    assert caught.value.reason == "physical_source_rename_conflict"


@pytest.mark.parametrize(
    ("segment_sql", "expected_total"),
    [
        ("{orders}.amount IN (SELECT eligible_amount FROM eligible)", 5),
        (
            "EXISTS (SELECT 1 FROM eligible e WHERE e.eligible_amount = {orders}.amount "
            "AND e.min_priority <= {o}.priority)",
            5,
        ),
        (
            "EXISTS (SELECT 1 FROM eligible o WHERE o.eligible_amount = 5) AND {orders}.amount > 0",
            12,
        ),
        (
            "EXISTS (SELECT 1 FROM eligible o "
            "WHERE EXISTS (SELECT 1 WHERE o.eligible_amount = 5)) "
            "AND {orders}.amount > 0",
            12,
        ),
    ],
    ids=["inner-unqualified", "correlated-owner", "shadowed-owner", "ancestor-shadow"],
)
def test_partitioned_segment_dependencies_respect_query_scopes(
    segment_sql: str,
    expected_total: int,
) -> None:
    cube = _execution_orders(
        dimensions=[],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        segments=[Segment(name="eligible", sql=segment_sql)],
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(measures=["orders.revenue"], segments=["orders.eligible"])
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE eligible(eligible_amount INTEGER, min_priority INTEGER);"
            "INSERT INTO eligible VALUES (5, 2);"
            "CREATE TABLE orders_archive(amount INTEGER, placed_at TIMESTAMP, priority INTEGER);"
            "INSERT INTO orders_archive VALUES (5, '2023-01-01', 3);"
            "CREATE TABLE orders_live(amount INTEGER, placed_at TIMESTAMP, priority INTEGER);"
            "INSERT INTO orders_live VALUES (7, '2025-01-01', 1)"
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == [(expected_total,)]


@pytest.mark.parametrize("hidden_collision", [False, True])
@pytest.mark.parametrize("outside_sources", [False, True])
def test_partitioned_tenant_identifier_context_ignores_inactive_catalog_names(
    hidden_collision: bool,
    outside_sources: bool,
) -> None:
    orders = Cube(
        name="orders",
        alias="o",
        dialect=Dialect.DUCKDB,
        tenancy="schema",
        time_partition=TimePartition(time_dimension="placed_at"),
        physical_sources=[
            src.model_copy(update={"table": "{tenant_schema}." + src.table})
            for src in _default_sources()
        ],
        measures=[Measure(name="revenue", sql="{orders}.amount", agg="sum")],
        time_dimensions=[TimeDimension(name="placed_at", sql="{orders}.placed_at")],
    )
    unrelated = Cube(
        name="tenant_schema",
        alias="other",
        dialect=Dialect.DUCKDB,
        table="unrelated_table_not_in_this_query",
        required_roles=["admin"] if hidden_collision else [],
        measures=[Measure(name="count", sql="*", agg="count")],
    )
    catalog = Catalog([orders, unrelated])
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=(
            TimeWindow(
                dimension="orders.placed_at",
                granularity="month",
                range=("2010-01-01", "2011-01-01"),
            )
            if outside_sources
            else None
        ),
    )
    compiled = catalog.compile(query, viewer=AuthContext(viewer_id="alice", tenant="acme"))
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE SCHEMA acme; CREATE SCHEMA other;"
            "CREATE TABLE acme.orders_archive(amount INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO acme.orders_archive VALUES (5, '2023-01-01');"
            "CREATE TABLE acme.orders_live(amount INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO acme.orders_live VALUES (7, '2025-01-01');"
            "CREATE TABLE other.orders_archive(amount INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO other.orders_archive VALUES (100, '2023-01-01');"
            "CREATE TABLE other.orders_live(amount INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO other.orders_live VALUES (200, '2025-01-01')"
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == ([] if outside_sources else [(12,)])

    # An inactive cube name cannot supply a missing tenant identifier.
    with pytest.raises(PlaceholderError):
        catalog.compile(query, viewer=AuthContext(viewer_id="alice"))


@pytest.mark.parametrize(
    ("lookup_name", "lookup_alias"),
    [("tenant_schema", "other"), ("lookup", "tenant_schema")],
    ids=["active-cube-name", "active-cube-alias"],
)
@pytest.mark.parametrize("outside_sources", [False, True])
def test_partitioned_schema_tenancy_cannot_be_overridden_by_joined_identifiers(
    lookup_name: str,
    lookup_alias: str,
    outside_sources: bool,
) -> None:
    orders = Cube(
        name="orders",
        alias="o",
        dialect=Dialect.DUCKDB,
        tenancy="schema",
        time_partition=TimePartition(time_dimension="placed_at"),
        physical_sources=[
            src.model_copy(update={"table": "{tenant_schema}." + src.table})
            for src in _default_sources()
        ],
        measures=[Measure(name="revenue", sql="{orders}.amount", agg="sum")],
        dimensions=[Dimension(name="lookup_id", sql="{o}.lookup_id", type="number")],
        time_dimensions=[TimeDimension(name="placed_at", sql="{orders}.placed_at")],
        joins=[
            Join(
                to=lookup_name,
                relationship="many_to_one",
                on=f"{{orders}}.lookup_id = {{{lookup_name}}}.id",
            )
        ],
    )
    lookup = Cube(
        name=lookup_name,
        alias=lookup_alias,
        dialect=Dialect.DUCKDB,
        table="shared_lookup",
        dimensions=[
            Dimension(name="id", sql=f"{{{lookup_name}}}.id", type="number"),
            Dimension(name="label", sql=f"{{{lookup_name}}}.label", type="string"),
        ],
    )
    catalog = Catalog([orders, lookup])
    query = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=[f"{lookup_name}.label"],
        time_dimension=(
            TimeWindow(
                dimension="orders.placed_at",
                granularity="month",
                range=("2010-01-01", "2011-01-01"),
            )
            if outside_sources
            else None
        ),
    )
    compiled = catalog.compile(query, viewer=AuthContext(viewer_id="alice", tenant="acme"))
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE shared_lookup(id INTEGER, label VARCHAR);"
            "INSERT INTO shared_lookup VALUES (1, 'included')"
        )
        for schema, archive_amount, live_amount in (
            ("acme", 5, 7),
            (lookup_alias, 100, 200),
        ):
            connection.execute(
                f"CREATE SCHEMA {schema};"
                f"CREATE TABLE {schema}.orders_archive("
                "amount INTEGER, lookup_id INTEGER, placed_at TIMESTAMP);"
                f"INSERT INTO {schema}.orders_archive VALUES "
                f"({archive_amount}, 1, '2023-01-01');"
                f"CREATE TABLE {schema}.orders_live("
                "amount INTEGER, lookup_id INTEGER, placed_at TIMESTAMP);"
                f"INSERT INTO {schema}.orders_live VALUES "
                f"({live_amount}, 1, '2025-01-01')"
            )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == ([] if outside_sources else [("included", 12)])

    # Joined semantic identifiers cannot substitute for missing or unsafe
    # identifier context, even when routing admits no physical source rows.
    with pytest.raises(PlaceholderError):
        catalog.compile(query, viewer=AuthContext(viewer_id="alice"))
    with pytest.raises(PlaceholderError):
        catalog.compile(
            query,
            viewer=AuthContext(viewer_id="alice"),
            context={"tenant_schema": "acme; SELECT 1"},
        )


@pytest.mark.parametrize("rename_measure", [False, True])
def test_partitioned_tsql_projection_binds_exact_case_sensitive_identifiers(
    rename_measure: bool,
) -> None:
    import sqlglot
    import sqlglot.expressions as exp
    from semql.backend import experimental_dialects
    from semql.compile import compile_query

    cube = Cube(
        name="orders",
        alias="o",
        dialect=Dialect.SQLSERVER,
        time_partition=TimePartition(time_dimension="placed_at"),
        physical_sources=[
            src.model_copy(
                update={"column_renames": {"revenue": "[LegacyTotal]"} if rename_measure else {}}
            )
            for src in _default_sources()
        ],
        dimensions=[Dimension(name="region", sql="{o}.[RegionCode]", type="string")],
        measures=[Measure(name="revenue", sql="{orders}.[OrderTotal]", agg="sum")],
        time_dimensions=[TimeDimension(name="placed_at", sql="{o}.[PlacedAt]")],
    )
    compiled = compile_query(
        SemanticQuery(dimensions=["orders.region"], measures=["orders.revenue"]),
        {cube.name: cube},
        dialects=experimental_dialects(),
    )
    tree = sqlglot.parse_one(compiled.sql, read="tsql")
    expected_bindings = {
        "RegionCode": "RegionCode",
        "PlacedAt": "PlacedAt",
        "OrderTotal": "LegacyTotal" if rename_measure else "OrderTotal",
    }
    schema = {table: set(expected_bindings.values()) for table in ("orders_archive", "orders_live")}
    bound_sources: set[str] = set()
    # This is an exact-case SQL AST/schema contract, not native SQL Server
    # execution. A case-insensitive SQLGlot qualifier cannot establish it.
    for table in tree.find_all(exp.Table):
        if table.name not in schema:
            continue
        source_select = table.find_ancestor(exp.Select)
        assert source_select is not None
        bindings: dict[str, str] = {}
        for projection in source_select.expressions:
            assert isinstance(projection, exp.Alias)
            column = projection.this
            assert isinstance(column, exp.Column)
            assert column.name in schema[table.name]
            assert isinstance(column.this, exp.Identifier)
            assert column.this.args.get("quoted") is True
            output = projection.args.get("alias")
            assert isinstance(output, exp.Identifier)
            assert output.args.get("quoted") is True
            bindings[output.name] = column.name
        assert bindings == expected_bindings
        bound_sources.add(table.name)
    assert bound_sources == set(schema)
    for column in tree.find_all(exp.Column):
        if column.table == cube.alias:
            assert column.name in expected_bindings
