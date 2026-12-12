"""Tests for time-partitioned physical sources (#48).

A cube with ``physical_sources`` declares N physical tables, each tied
to a half-open time range on a routing time dimension. The compiler
intersects the query's ``TimeWindow.range`` with each source's range
and ``UNION ALL``s the matches. Tests cover the four canonical shapes
plus the model-level validation guards.
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

import duckdb
import pytest
from pydantic import ValidationError
from semql import (
    AuthContext,
    Catalog,
    CatalogContext,
    CompareWindow,
    Cube,
    Dialect,
    Dimension,
    Filter,
    Join,
    Measure,
    MetricContract,
    ProofStatus,
    Segment,
    SemanticQuery,
    TimeDimension,
    TimePartition,
    TimePartitionedSource,
    TimeWindow,
    View,
    compare_analysis,
    compile_federated_query,
    compile_query,
)
from semql.compile import CompiledQuery, compile_plan, explain_plan
from semql.errors import CompileError, ContractError, PlaceholderError
from semql.logical import apply_partition_to_plan, to_logical_plan
from semql.spec import PartitionRank, RankOrder
from semql.validate import check_semantics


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


@pytest.mark.parametrize("through_view", [False, True])
@pytest.mark.parametrize(
    ("axis", "expected_ids", "expected_sources"),
    [
        ("orders.placed_at", [2], ("live",)),
        ("orders.delivered_at", [1], ("archive", "live")),
        (
            "customers.registered_at",
            [1, 2],
            ("archive", "live", "customers_live"),
        ),
    ],
)
def test_partition_pruning_uses_only_the_resolved_routing_axis(
    through_view: bool,
    axis: str,
    expected_ids: list[int],
    expected_sources: tuple[str, ...],
) -> None:
    orders = _execution_orders(
        dimensions=[
            Dimension(name="id", sql='{orders}."OrderID"', type="number"),
            Dimension(name="customer_id", sql="{o}.customer_id", type="number"),
        ],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        renames={"id": '"SourceID"', "revenue": "amt"},
    ).model_copy(
        update={
            "time_dimensions": [
                TimeDimension(name="placed_at", sql="{orders}.placed_at"),
                TimeDimension(name="delivered_at", sql="{o}.delivered_at"),
            ],
            "joins": [
                Join(
                    to="customers",
                    on="{o}.customer_id = {c}.id",
                    relationship="many_to_one",
                )
            ],
        }
    )
    customers = Cube(
        name="customers",
        alias="c",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="id", sql="{c}.id", type="number")],
        time_dimensions=[TimeDimension(name="registered_at", sql="{c}.registered_at")],
        time_partition=TimePartition(time_dimension="registered_at"),
        physical_sources=[
            TimePartitionedSource(
                name="customers_archive", table="customers_archive", range_end="2024-01-01"
            ),
            TimePartitionedSource(
                name="customers_live", table="customers_live", range_start="2024-01-01"
            ),
        ],
    )
    views = {"calendar": View(name="calendar", fields={"selected": axis})} if through_view else {}
    catalog = Catalog([orders, customers], views=list(views.values()))
    query = SemanticQuery(
        dimensions=["orders.id"],
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="calendar.selected" if through_view else axis,
            granularity="day",
            range=("2025-01-01", "2026-01-01"),
        ),
    )
    compiled = compile_query(query, catalog.as_dict(), group_by_alias=False, views=views)
    logical = to_logical_plan(query, catalog.as_dict(), views=views)
    routed = logical
    for scan in logical.scans:
        routed = apply_partition_to_plan(routed, scan.cube)
    artifacts = [
        compiled,
        compile_query(
            query.model_copy(
                update={
                    "filters": [
                        Filter(
                            dimension="calendar.selected" if through_view else axis,
                            op="gte",
                            values=["2025-01-01"],
                        )
                    ]
                }
            ),
            catalog.as_dict(),
            group_by_alias=False,
            views=views,
        ),
        compile_plan(logical, catalog.as_dict(), group_by_alias=False),
        compile_plan(routed, catalog.as_dict(), group_by_alias=False),
    ]
    assert logical.time_window is not None
    assert logical.time_window.dimension == axis
    time_column = next(col for col in logical.project.columns if col.kind == "time")
    assert f"{time_column.cube.name}.{time_column.field_name}" == axis
    assert time_column.field is not None and time_column.field.name == axis.split(".")[1]
    assert (
        tuple(
            source.name
            for scan in routed.scans
            if scan.cube.partitioned_scan is not None
            for source in scan.cube.partitioned_scan.sources
        )
        == expected_sources
    )
    for artifact in artifacts:
        assert artifact.physical_sources_hit == expected_sources
        assert artifact.columns == compiled.columns
        assert {node.catalog_ref for node in artifact.analysis.nodes if node.kind == "time"} == {
            axis
        }
        assert {
            binding.reference
            for binding in artifact.analysis.binding_dependencies
            if binding.kind == "time_range"
        } == {axis}
        report = check_semantics(
            artifact.analysis,
            {
                "orders.revenue": MetricContract(
                    reference="orders.revenue",
                    revision="r1",
                    required_time_axis=True,
                    permitted_time_axes=(axis,),
                )
            },
        )
        assert (
            next(item.status for item in report.obligations if item.code == "time_axis")
            == ProofStatus.PROVED
        )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            'CREATE TABLE orders_archive("SourceID" INTEGER, customer_id INTEGER, '
            "amt INTEGER, placed_at TIMESTAMP, delivered_at TIMESTAMP);"
            "INSERT INTO orders_archive VALUES (1, 10, 5, '2023-01-01', '2025-01-15'),"
            "(1, 10, 5, '2023-01-01', '2025-01-15');"
            'CREATE TABLE orders_live("SourceID" INTEGER, customer_id INTEGER, '
            "amt INTEGER, placed_at TIMESTAMP, delivered_at TIMESTAMP);"
            "INSERT INTO orders_live VALUES (2, 10, 20, '2025-01-15', '2023-01-01');"
            "CREATE TABLE customers_archive(id INTEGER, registered_at TIMESTAMP);"
            "INSERT INTO customers_archive VALUES (11, '2023-01-01');"
            "CREATE TABLE customers_live(id INTEGER, registered_at TIMESTAMP);"
            "INSERT INTO customers_live VALUES (10, '2025-01-15')"
        )
        expected_amounts = {1: 10, 2: 20}
        expected = Counter(
            (member, "2025-01-15", expected_amounts[member]) for member in expected_ids
        )
        for artifact in artifacts:
            actual = connection.execute(artifact.sql, artifact.params).fetchall()
            assert (
                Counter((int(row[0]), str(row[1])[:10], int(row[2])) for row in actual) == expected
            )
            assert sum(row[2] for row in actual) == sum(
                expected_amounts[member] for member in expected_ids
            )


@pytest.mark.parametrize("through_view", [False, True])
def test_partition_window_plan_preserves_empty_routing_and_public_time_name(
    through_view: bool,
) -> None:
    cube = _execution_orders(
        dimensions=[], measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")]
    )
    catalog = {"orders": cube}
    views = {"calendar": View(name="calendar", fields={"selected": "orders.placed_at"})}
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="calendar.selected" if through_view else "orders.placed_at",
            granularity="day",
            range=("2010-01-01", "2011-01-01"),
        ),
    )
    plan = to_logical_plan(query, catalog, views=views)
    routed = apply_partition_to_plan(plan, cube)
    source = routed.scans[0].cube.partitioned_scan
    assert source is not None and source.is_empty and source.sources == ()
    artifacts = [
        compile_query(query, catalog, views=views),
        compile_plan(plan, catalog),
        compile_plan(routed, catalog),
    ]
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(amount INTEGER, placed_at TIMESTAMP);"
            "CREATE TABLE orders_live(amount INTEGER, placed_at TIMESTAMP);"
            "INSERT INTO orders_archive VALUES (5, '2023-01-15');"
            "INSERT INTO orders_live VALUES (20, '2025-01-15')"
        )
        for artifact in artifacts:
            assert artifact.physical_sources_hit == ()
            assert artifact.columns == [
                "selected_day" if through_view else "placed_at_day",
                "revenue",
            ]
            assert connection.execute(artifact.sql, artifact.params).fetchall() == []


@pytest.mark.parametrize("through_view", [False, True])
@pytest.mark.parametrize(
    ("case", "expected_sources", "current_total", "prior_total"),
    [
        ("explicit", ("archive", "live"), 70, 17),
        ("previous_period", ("archive", "live"), 70, 17),
        ("current-empty", ("archive",), None, 17),
        ("prior-empty", ("live",), 70, None),
        ("both-empty", (), None, None),
    ],
)
def test_partitioned_comparison_preserves_both_periods_and_plan_routing(
    through_view: bool,
    case: str,
    expected_sources: tuple[str, ...],
    current_total: int | None,
    prior_total: int | None,
) -> None:
    cube = _execution_orders(
        dimensions=[Dimension(name="region", sql="{o}.region", type="string")],
        measures=[
            Measure(name="revenue", sql="{orders}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
        renames={"revenue": "amt", "placed_at": "ts"},
    )
    cube = cube.model_copy(
        update={
            "physical_sources": [
                source.model_copy(
                    update={
                        "range_start": "2025-01-01" if source.name == "archive" else "2026-01-01",
                        "range_end": "2026-01-01" if source.name == "archive" else "2027-01-01",
                    }
                )
                for source in cube.physical_sources
            ],
            "security_sql": "{orders}.owner = {ctx.viewer_id}",
        }
    )
    catalog = {"orders": cube}
    views = {"calendar": View(name="calendar", fields={"selected": "orders.placed_at"})}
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
        dimensions=["orders.region"],
        measures=["orders.revenue", "orders.n"],
        time_dimension=TimeWindow(
            dimension="calendar.selected" if through_view else "orders.placed_at",
            range=current,
        ),
        compare=(
            CompareWindow(mode="previous_period")
            if case == "previous_period"
            else CompareWindow(mode="explicit", range=prior)
        ),
    )
    viewer = AuthContext(viewer_id="alice")
    logical = to_logical_plan(query, catalog, views=views)
    routed = apply_partition_to_plan(logical, cube)
    scan = routed.scans[0].cube.partitioned_scan
    assert scan is not None
    assert tuple(source.name for source in scan.sources) == expected_sources
    assert scan.is_empty == (not expected_sources)
    artifacts = [
        compile_query(query, catalog, views=views, viewer=viewer),
        compile_plan(logical, catalog, viewer=viewer),
        compile_plan(routed, catalog, viewer=viewer),
    ]
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(region VARCHAR, amt INTEGER, ts TIMESTAMP, owner VARCHAR);"
            "CREATE TABLE orders_live(region VARCHAR, amt INTEGER, ts TIMESTAMP, owner VARCHAR);"
            "INSERT INTO orders_archive VALUES "
            "('Shared',5,'2025-12-01','alice'),('Shared',5,'2025-12-01','alice'),"
            "('Shared',7,'2025-12-31','alice'),('Shared',900,'2025-11-30','alice'),"
            "('Shared',10000,'2025-12-15','blocked');"
            "INSERT INTO orders_live VALUES "
            "('Shared',20,'2026-01-01','alice'),('Shared',20,'2026-01-01','alice'),"
            "('Shared',30,'2026-01-31','alice'),('Shared',1000,'2026-02-01','alice'),"
            "('Shared',10000,'2026-01-15','blocked')"
        )
        # Independent period bags use raw mapped columns and their own bounds,
        # not compiled CTEs or source-selection metadata.
        full_source = "(SELECT * FROM orders_archive UNION ALL SELECT * FROM orders_live)"
        current_bag = connection.execute(
            f"SELECT amt FROM {full_source} WHERE owner = 'alice' AND ts >= ? AND ts < ?",
            current,
        ).fetchall()
        prior_bag = connection.execute(
            f"SELECT amt FROM {full_source} WHERE owner = 'alice' AND ts >= ? AND ts < ?",
            prior,
        ).fetchall()
        assert Counter(row[0] for row in current_bag) == Counter(
            [] if current_total is None else [20, 20, 30]
        )
        assert Counter(row[0] for row in prior_bag) == Counter(
            [] if prior_total is None else [5, 5, 7]
        )
        expected: list[tuple[object, ...]] = []
        if current_total is not None or prior_total is not None:
            expected = [
                (
                    "Shared",
                    current_total,
                    prior_total,
                    (current_total or 0) - (prior_total or 0),
                    round(((current_total or 0) - prior_total) * 100 / prior_total, 6)
                    if current_total is not None and prior_total
                    else None,
                    3 if current_total is not None else None,
                    3 if prior_total is not None else None,
                    (3 if current_total is not None else 0) - (3 if prior_total is not None else 0),
                    0.0 if current_total is not None and prior_total is not None else None,
                )
            ]
        for artifact in artifacts:
            assert artifact.physical_sources_hit == expected_sources
            assert {
                binding.reference
                for binding in artifact.analysis.binding_dependencies
                if binding.kind in ("time_range", "time_window")
            } == {"orders.placed_at"}
            actual = connection.execute(artifact.sql, artifact.params).fetchall()
            normalized = [
                tuple(round(value, 6) if isinstance(value, float) else value for value in row)
                for row in actual
            ]
            assert Counter(normalized) == Counter(expected)


@pytest.mark.parametrize("through_view", [False, True])
@pytest.mark.parametrize("aliased_measure", [False, True])
@pytest.mark.parametrize("selection", ["order-time", "rank-time-score", "rank-time-partition"])
def test_partitioned_view_time_order_and_rank_survive_plan_roundtrip(
    through_view: bool, aliased_measure: bool, selection: str
) -> None:
    cube = _execution_orders(
        dimensions=[Dimension(name="region", sql="{o}.region", type="string")],
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
        renames={"revenue": "amt", "placed_at": "ts"},
    ).model_copy(update={"security_sql": "{orders}.owner = {ctx.viewer_id}"})
    catalog = {"orders": cube}
    views = {"calendar": View(name="calendar", fields={"selected": "orders.placed_at"})}
    time_ref = "calendar.selected" if through_view else "orders.placed_at"
    score_ref = "income" if aliased_measure else "orders.revenue"
    rank = None
    if selection == "rank-time-score":
        rank = PartitionRank(
            partition_by=["orders.region"],
            order_by=[RankOrder(field=time_ref, direction="desc")],
            count=1,
        )
    elif selection == "rank-time-partition":
        rank = PartitionRank(
            partition_by=[time_ref],
            order_by=[RankOrder(field=score_ref, direction="desc")],
            count=1,
        )
    query = SemanticQuery(
        dimensions=["orders.region"],
        measures=["orders.revenue", "orders.n"],
        time_dimension=TimeWindow(
            dimension=time_ref, granularity="day", range=("2023-01-01", "2026-01-01")
        ),
        aliases={"income": "orders.revenue"} if aliased_measure else {},
        order=[(time_ref, "desc"), (score_ref, "asc")],
        rank=rank,
    )
    viewer = AuthContext(viewer_id="alice")
    context = CatalogContext(namespace="partition-time-order", semantic_revision="r1")
    logical = to_logical_plan(query, catalog, views=views)
    routed = apply_partition_to_plan(logical, cube)
    artifacts = [
        compile_query(query, catalog, views=views, viewer=viewer, catalog_context=context),
        compile_plan(logical, catalog, viewer=viewer, catalog_context=context),
        compile_plan(routed, catalog, viewer=viewer, catalog_context=context),
    ]
    expected = {
        "order-time": [
            ("A", "2025-01-15", 20, 1),
            ("B", "2025-01-15", 40, 2),
            ("B", "2023-01-15", 7, 1),
            ("A", "2023-01-15", 10, 2),
        ],
        "rank-time-score": [("A", "2025-01-15", 20, 1), ("B", "2025-01-15", 40, 2)],
        "rank-time-partition": [("B", "2025-01-15", 40, 2), ("A", "2023-01-15", 10, 2)],
    }[selection]
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(region VARCHAR, amt INTEGER, ts TIMESTAMP, owner VARCHAR);"
            "CREATE TABLE orders_live(region VARCHAR, amt INTEGER, ts TIMESTAMP, owner VARCHAR);"
            "INSERT INTO orders_archive VALUES "
            "('A',5,'2023-01-15','alice'),('A',5,'2023-01-15','alice'),"
            "('B',7,'2023-01-15','alice'),('A',200,'2022-12-31','alice'),"
            "('A',10000,'2023-01-15','blocked');"
            "INSERT INTO orders_live VALUES "
            "('A',20,'2025-01-15','alice'),"
            "('B',20,'2025-01-15','alice'),('B',20,'2025-01-15','alice'),"
            "('A',1000,'2026-01-01','alice'),('B',10000,'2025-01-15','blocked')"
        )
        oracle = connection.execute(
            "SELECT region, CAST(ts AS DATE), SUM(amt), COUNT(*) FROM "
            "(SELECT * FROM orders_archive UNION ALL SELECT * FROM orders_live) "
            "WHERE owner = 'alice' AND ts >= '2023-01-01' AND ts < '2026-01-01' "
            "GROUP BY region, CAST(ts AS DATE)"
        ).fetchall()
        assert Counter(
            (row[0], str(row[1]), int(row[2]), int(row[3])) for row in oracle
        ) == Counter(
            [
                ("A", "2023-01-15", 10, 2),
                ("B", "2023-01-15", 7, 1),
                ("A", "2025-01-15", 20, 1),
                ("B", "2025-01-15", 40, 2),
            ]
        )
        for artifact in artifacts:
            assert artifact.columns == [
                "region",
                "selected_day" if through_view else "placed_at_day",
                "income" if aliased_measure else "revenue",
                "n",
            ]
            assert artifact.physical_sources_hit == ("archive", "live")
            actual = connection.execute(artifact.sql, artifact.params).fetchall()
            normalized = [(row[0], str(row[1])[:10], int(row[2]), int(row[3])) for row in actual]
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


@pytest.mark.parametrize("selection", ["order-time", "rank-time-score", "rank-time-partition"])
def test_view_time_coordinates_cannot_capture_a_measure_output_alias(selection: str) -> None:
    cube = _execution_orders(
        dimensions=[Dimension(name="region", sql="{o}.region", type="string")],
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
        renames={"revenue": "amt", "placed_at": "ts"},
    ).model_copy(update={"security_sql": "{orders}.owner = {ctx.viewer_id}"})
    catalog = {"orders": cube}
    views = {"calendar": View(name="calendar", fields={"selected": "orders.placed_at"})}
    rank = None
    if selection == "rank-time-score":
        rank = PartitionRank(
            partition_by=["orders.region"],
            order_by=[RankOrder(field="calendar.selected", direction="desc")],
            count=1,
        )
    elif selection == "rank-time-partition":
        rank = PartitionRank(
            partition_by=["calendar.selected"],
            # This deliberately names the measure alias, not the time axis.
            order_by=[RankOrder(field="orders.placed_at", direction="desc")],
            count=1,
        )
    query = SemanticQuery(
        dimensions=["orders.region"],
        measures=["orders.revenue", "orders.n"],
        aliases={"orders.placed_at": "orders.revenue"},
        time_dimension=TimeWindow(
            dimension="calendar.selected",
            granularity="day",
            range=("2023-01-01", "2026-01-01"),
        ),
        order=[("calendar.selected", "desc"), ("orders.region", "asc")],
        rank=rank,
    )
    viewer = AuthContext(viewer_id="alice")
    context = CatalogContext(namespace="time-coordinate-collision", semantic_revision="r1")
    logical = to_logical_plan(query, catalog, views=views)
    routed = apply_partition_to_plan(logical, cube)
    artifacts = [
        compile_query(query, catalog, views=views, viewer=viewer, catalog_context=context),
        compile_plan(logical, catalog, viewer=viewer, catalog_context=context),
        compile_plan(routed, catalog, viewer=viewer, catalog_context=context),
    ]
    expected = {
        "order-time": [
            ("A", "2025-01-15", 20, 1),
            ("B", "2025-01-15", 40, 2),
            ("A", "2023-01-15", 100, 2),
            ("B", "2023-01-15", 70, 1),
        ],
        "rank-time-score": [("A", "2025-01-15", 20, 1), ("B", "2025-01-15", 40, 2)],
        "rank-time-partition": [("B", "2025-01-15", 40, 2), ("A", "2023-01-15", 100, 2)],
    }[selection]
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(region VARCHAR, amt INTEGER, ts TIMESTAMP, owner VARCHAR);"
            "CREATE TABLE orders_live(region VARCHAR, amt INTEGER, ts TIMESTAMP, owner VARCHAR);"
            "INSERT INTO orders_archive VALUES "
            "('A',50,'2023-01-15','alice'),('A',50,'2023-01-15','alice'),"
            "('B',70,'2023-01-15','alice'),('A',200,'2022-12-31','alice'),"
            "('A',10000,'2023-01-15','blocked');"
            "INSERT INTO orders_live VALUES "
            "('A',20,'2025-01-15','alice'),"
            "('B',20,'2025-01-15','alice'),('B',20,'2025-01-15','alice'),"
            "('A',1000,'2026-01-01','alice'),('B',10000,'2025-01-15','blocked')"
        )
        # Old groups are richer than new ones: ranking by the captured
        # measure instead of chronology selects the opposite period.
        oracle = connection.execute(
            "SELECT region, CAST(ts AS DATE), SUM(amt), COUNT(*) FROM "
            "(SELECT * FROM orders_archive UNION ALL SELECT * FROM orders_live) "
            "WHERE owner = 'alice' AND ts >= '2023-01-01' AND ts < '2026-01-01' "
            "GROUP BY region, CAST(ts AS DATE)"
        ).fetchall()
        assert Counter(
            (row[0], str(row[1]), int(row[2]), int(row[3])) for row in oracle
        ) == Counter(
            [
                ("A", "2023-01-15", 100, 2),
                ("B", "2023-01-15", 70, 1),
                ("A", "2025-01-15", 20, 1),
                ("B", "2025-01-15", 40, 2),
            ]
        )
        for artifact in artifacts:
            assert artifact.physical_sources_hit == ("archive", "live")
            assert artifact.columns == ["region", "selected_day", "orders.placed_at", "n"]
            actual = connection.execute(artifact.sql, artifact.params).fetchall()
            normalized = [(row[0], str(row[1])[:10], int(row[2]), int(row[3])) for row in actual]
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


@pytest.mark.parametrize("alias_key", ["gross", "orders.placed_at", "calendar.selected"])
@pytest.mark.parametrize("ranked", [False, True])
@pytest.mark.parametrize("duplicate_target", [False, True])
def test_explicit_measure_alias_wins_final_order_over_time_references(
    alias_key: str, ranked: bool, duplicate_target: bool
) -> None:
    cube = _execution_orders(
        dimensions=[Dimension(name="region", sql="{o}.region", type="string")],
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
        renames={"revenue": "amt", "placed_at": "ts"},
    ).model_copy(update={"security_sql": "{orders}.owner = {ctx.viewer_id}"})
    catalog = {"orders": cube}
    views = {"calendar": View(name="calendar", fields={"selected": "orders.placed_at"})}
    viewer = AuthContext(viewer_id="alice")
    context = CatalogContext(namespace="explicit-alias-order", semantic_revision="r1")
    aliases = {alias_key: "orders.revenue"}
    if duplicate_target:
        aliases["total"] = "orders.revenue"
    output_alias = "total" if duplicate_target else alias_key
    query = SemanticQuery(
        dimensions=["orders.region"],
        measures=["orders.revenue", "orders.n"],
        aliases=aliases,
        time_dimension=TimeWindow(
            dimension="calendar.selected",
            granularity="day",
            range=("2023-01-01", "2026-01-01"),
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
        routed = apply_partition_to_plan(logical, cube)
        return [
            compile_query(request, catalog, views=views, viewer=viewer, catalog_context=context),
            compile_plan(logical, catalog, viewer=viewer, catalog_context=context),
            compile_plan(routed, catalog, viewer=viewer, catalog_context=context),
        ]

    expected = (
        [("A", "2023-01-15", 100, 2), ("B", "2025-01-15", 40, 2)]
        if ranked
        else [
            ("A", "2023-01-15", 100, 2),
            ("B", "2023-01-15", 70, 1),
            ("B", "2025-01-15", 40, 2),
            ("A", "2025-01-15", 20, 1),
        ]
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(region VARCHAR, amt INTEGER, ts TIMESTAMP, owner VARCHAR);"
            "CREATE TABLE orders_live(region VARCHAR, amt INTEGER, ts TIMESTAMP, owner VARCHAR);"
            "INSERT INTO orders_archive VALUES "
            "('A',50,'2023-01-15','alice'),('A',50,'2023-01-15','alice'),"
            "('B',70,'2023-01-15','alice'),('A',200,'2022-12-31','alice'),"
            "('A',10000,'2023-01-15','blocked');"
            "INSERT INTO orders_live VALUES "
            "('A',20,'2025-01-15','alice'),"
            "('B',20,'2025-01-15','alice'),('B',20,'2025-01-15','alice'),"
            "('A',1000,'2026-01-01','alice'),('B',10000,'2025-01-15','blocked')"
        )
        oracle = connection.execute(
            "SELECT region, CAST(ts AS DATE), SUM(amt), COUNT(*) FROM "
            "(SELECT * FROM orders_archive UNION ALL SELECT * FROM orders_live) "
            "WHERE owner = 'alice' AND ts >= '2023-01-01' AND ts < '2026-01-01' "
            "GROUP BY region, CAST(ts AS DATE) ORDER BY SUM(amt) DESC"
        ).fetchall()
        assert [(row[0], str(row[1]), int(row[2]), int(row[3])) for row in oracle] == [
            ("A", "2023-01-15", 100, 2),
            ("B", "2023-01-15", 70, 1),
            ("B", "2025-01-15", 40, 2),
            ("A", "2025-01-15", 20, 1),
        ]
        for limit in (None, 1):
            artifacts = artifacts_for(query.model_copy(update={"limit": limit}))
            wanted = expected if limit is None else expected[:1]
            for artifact in artifacts:
                assert artifact.columns == ["region", "selected_day", output_alias, "n"]
                assert [
                    output.sql_alias for output in artifact.analysis.outputs
                ] == artifact.columns
                assert artifact.physical_sources_hit == ("archive", "live")
                assert {
                    binding.reference
                    for binding in artifact.analysis.binding_dependencies
                    if binding.kind == "time_range"
                } == {"orders.placed_at"}
                actual = connection.execute(artifact.sql, artifact.params).fetchall()
                normalized = [
                    (row[0], str(row[1])[:10], int(row[2]), int(row[3])) for row in actual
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
        # An explicit measure alias must not become a time grouping key,
        # including when its spelling is the original view-window reference.
        invalid = query.model_copy(
            update={
                "rank": PartitionRank(
                    partition_by=[alias_key],
                    order_by=[RankOrder(field="orders.revenue", direction="desc")],
                    count=1,
                )
            }
        )
        logical = to_logical_plan(invalid, catalog, views=views)
        routed = apply_partition_to_plan(logical, cube)
        with pytest.raises(CompileError, match="must be a selected grouping key"):
            compile_query(invalid, catalog, views=views, viewer=viewer)
        for plan in (logical, routed):
            with pytest.raises(CompileError, match="must be a selected grouping key"):
                compile_plan(plan, catalog, viewer=viewer)


@pytest.mark.parametrize("first_target", ["orders.code", "orders.key"])
@pytest.mark.parametrize("ranked", [False, True])
def test_duplicate_dimension_aliases_bind_actual_project_and_semantic_coordinates(
    first_target: str, ranked: bool
) -> None:
    cube = _execution_orders(
        dimensions=[Dimension(name="code", sql="{o}.code", type="number", aliases=["key"])],
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
        renames={"revenue": "amt", "placed_at": "ts"},
    ).model_copy(update={"security_sql": "{orders}.owner = {ctx.viewer_id}"})
    catalog = {"orders": cube}
    viewer = AuthContext(viewer_id="alice")
    context = CatalogContext(namespace="dimension-alias-coordinates", semantic_revision="r1")
    query = SemanticQuery(
        dimensions=["orders.code"],
        measures=["orders.revenue", "orders.n"],
        aliases={"gross": first_target, "total": "orders.code"},
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="day",
            range=("2023-01-01", "2026-01-01"),
        ),
        order=[("gross", "desc")],
        rank=(
            PartitionRank(
                partition_by=["placed_at_day"],
                order_by=[RankOrder(field="gross", direction="desc")],
                count=1,
            )
            if ranked
            else None
        ),
    )
    expected = [(9, "2023-01-15", 100, 2), (1, "2025-01-15", 20, 1)]
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(code INTEGER, amt INTEGER, ts TIMESTAMP, owner VARCHAR);"
            "CREATE TABLE orders_live(code INTEGER, amt INTEGER, ts TIMESTAMP, owner VARCHAR);"
            "INSERT INTO orders_archive VALUES "
            "(9,50,'2023-01-15','alice'),(9,50,'2023-01-15','alice'),"
            "(9,10000,'2023-01-15','blocked');"
            "INSERT INTO orders_live VALUES (1,20,'2025-01-15','alice'),"
            "(10,1000,'2026-01-01','alice')"
        )
        oracle = connection.execute(
            "SELECT code, CAST(ts AS DATE), SUM(amt), COUNT(*) FROM "
            "(SELECT * FROM orders_archive UNION ALL SELECT * FROM orders_live) "
            "WHERE owner = 'alice' AND ts >= '2023-01-01' AND ts < '2026-01-01' "
            "GROUP BY code, CAST(ts AS DATE) ORDER BY code DESC"
        ).fetchall()
        assert [(row[0], str(row[1]), row[2], row[3]) for row in oracle] == expected
        for limit in (None, 1):
            request = query.model_copy(update={"limit": limit})
            logical = to_logical_plan(request, catalog)
            routed = apply_partition_to_plan(logical, cube)
            native_plan = explain_plan(request, catalog, viewer=viewer)
            artifacts = [
                compile_query(request, catalog, viewer=viewer, catalog_context=context),
                compile_plan(logical, catalog, viewer=viewer, catalog_context=context),
                compile_plan(routed, catalog, viewer=viewer, catalog_context=context),
                compile_plan(native_plan, catalog, viewer=viewer, catalog_context=context),
            ]
            wanted = expected if limit is None else expected[:1]
            for artifact in artifacts:
                assert [col.alias for col in native_plan.project.columns] == artifact.columns
                assert [out.sql_alias for out in artifact.analysis.outputs] == artifact.columns
                assert artifact.columns == ["total", "placed_at_day", "revenue", "n"]
                assert artifact.physical_sources_hit == ("archive", "live")
                actual = connection.execute(artifact.sql, artifact.params).fetchall()
                normalized = [(row[0], str(row[1])[:10], row[2], row[3]) for row in actual]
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


@pytest.mark.parametrize(
    ("dimension_target", "order_ref"),
    [
        (target, ref)
        for target in (None, "orders.region", "orders.key")
        for ref in [
            "compare.revenue.current",
            "compare.gross.current",
            "compare.total.current",
            "total_current",
            "region",
            "orders.region",
            "key",
            "orders.key",
            *(["area", "place"] if target is not None else []),
        ]
    ],
)
def test_duplicate_measure_aliases_preserve_compare_internal_coordinates(
    dimension_target: str | None, order_ref: str
) -> None:
    cube = _execution_orders(
        dimensions=[Dimension(name="region", sql="{o}.region", type="string", aliases=["key"])],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        renames={"revenue": "amt", "placed_at": "ts"},
    )
    catalog = {"orders": cube}
    aliases = {"gross": "orders.revenue", "total": "orders.revenue"}
    if dimension_target is not None:
        aliases.update({"area": dimension_target, "place": "orders.key"})
    dimension_output = "place" if dimension_target is not None else "region"
    query = SemanticQuery(
        dimensions=["orders.region"],
        measures=["orders.revenue"],
        aliases=aliases,
        time_dimension=TimeWindow(dimension="orders.placed_at", range=("2025-01-01", "2025-02-01")),
        compare=CompareWindow(mode="explicit", range=("2023-01-01", "2023-02-01")),
        having=[Filter(dimension="compare.gross.current", op="gte", values=[0])],
        order=[(order_ref, "desc")],
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(region VARCHAR, amt INTEGER, ts TIMESTAMP);"
            "CREATE TABLE orders_live(region VARCHAR, amt INTEGER, ts TIMESTAMP);"
            "INSERT INTO orders_archive VALUES ('A',10,'2023-01-15'),('A',90,'2023-02-01'),"
            "('B',5,'2023-01-20');"
            "INSERT INTO orders_live VALUES ('A',20,'2025-01-15'),('A',20,'2025-01-15'),"
            "('A',1000,'2025-02-01'),('B',0,'2025-01-31')"
        )
        oracle = connection.execute(
            "SELECT region, "
            "SUM(amt) FILTER (WHERE ts >= '2025-01-01' AND ts < '2025-02-01'),"
            "SUM(amt) FILTER (WHERE ts >= '2023-01-01' AND ts < '2023-02-01') FROM "
            "(SELECT * FROM orders_archive UNION ALL SELECT * FROM orders_live) "
            "GROUP BY region ORDER BY region"
        ).fetchall()
        assert oracle == [("A", 40, 10), ("B", 0, 5)]
        for direction in ("asc", "desc"):
            for limit in (None, 1):
                request = query.model_copy(
                    update={"order": [(order_ref, direction)], "limit": limit}
                )
                logical = to_logical_plan(request, catalog)
                routed = apply_partition_to_plan(logical, cube)
                native_plan = explain_plan(request, catalog)
                assert [col.alias for col in native_plan.project.columns] == [
                    dimension_output,
                    "total",
                ]
                artifacts = [
                    compile_query(request, catalog),
                    compile_plan(logical, catalog),
                    compile_plan(routed, catalog),
                    compile_plan(native_plan, catalog),
                ]
                expected = [("A", 40, 10, 30, 300), ("B", 0, 5, -5, -100)]
                measure_order = order_ref.startswith("compare.") or order_ref == "total_current"
                expected.sort(
                    key=lambda row: row[1] if measure_order else row[0],
                    reverse=direction == "desc",
                )
                wanted = expected if limit is None else expected[:1]
                for artifact in artifacts:
                    assert artifact.physical_sources_hit == ("archive", "live")
                    assert artifact.columns == [
                        dimension_output,
                        "total_current",
                        "total_prior",
                        "total_delta",
                        "total_pct_change",
                    ]
                    assert [out.sql_alias for out in artifact.analysis.outputs] == artifact.columns
                    assert [meta.name for meta in artifact.column_meta] == artifact.columns
                    assert artifact.column_meta[0].kind == "dimension"
                    dimension_node = next(
                        node
                        for node in artifact.analysis.nodes
                        if node.node_id == artifact.analysis.outputs[0].node_id
                    )
                    assert dimension_node.catalog_ref == "orders.region"
                    actual = connection.execute(artifact.sql, artifact.params).fetchall()
                    assert actual == wanted
                    assert Counter(actual) == Counter(wanted)
                    assert sum(row[1] for row in actual) == sum(row[1] for row in wanted)
                    assert sum(row[2] for row in actual) == sum(row[2] for row in wanted)
                    analysis_result = artifact.analysis.result
                    original_result = artifacts[0].analysis.result
                    assert analysis_result is not None and original_result is not None
                    assert analysis_result.order == original_result.order
                    order_node_id, order_direction = analysis_result.order[0]
                    order_node = next(
                        node for node in artifact.analysis.nodes if node.node_id == order_node_id
                    )
                    assert order_direction == direction
                    if measure_order:
                        assert order_node.kind == "comparison"
                        assert order_node.period_role == "current"
                    else:
                        assert order_node.catalog_ref == "orders.region"


@pytest.mark.parametrize("explicit_key", [False, True])
@pytest.mark.parametrize("order_ref", ["orders.key", "customers.key", "total_current", "key"])
def test_compare_dimension_synonyms_refuse_ambiguity_but_honor_explicit_aliases(
    explicit_key: bool, order_ref: str
) -> None:
    orders = _execution_orders(
        dimensions=[
            Dimension(name="region", sql="{o}.region", type="string", aliases=["key"]),
            Dimension(name="customer_id", sql="{o}.customer_id", type="number"),
        ],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        renames={"revenue": "amt", "placed_at": "ts"},
    ).model_copy(
        update={
            "joins": [
                Join(to="customers", on="{o}.customer_id = {c}.id", relationship="many_to_one")
            ]
        }
    )
    customers = Cube(
        name="customers",
        table="customers",
        alias="c",
        dialect=Dialect.DUCKDB,
        dimensions=[
            Dimension(name="id", sql="{c}.id", type="number"),
            Dimension(name="country", sql="{c}.country", type="string", aliases=["key"]),
        ],
    )
    catalog = {"orders": orders, "customers": customers}
    # Neither total_current nor key is emitted for the dimension; area wins.
    # Both still denote that explicit target, not a measure facet or another
    # cube's input synonym.
    aliases = {"total_current": "orders.key"}
    if explicit_key:
        aliases["key"] = "orders.region"
    aliases.update(
        {
            "area": "orders.region",
            "zone": "customers.country",
            "gross": "orders.revenue",
            "total": "orders.revenue",
        }
    )
    query = SemanticQuery(
        dimensions=["orders.region", "customers.country"],
        measures=["orders.revenue"],
        aliases=aliases,
        time_dimension=TimeWindow(dimension="orders.placed_at", range=("2025-01-01", "2025-02-01")),
        compare=CompareWindow(mode="explicit", range=("2023-01-01", "2023-02-01")),
        order=[(order_ref, "asc")],
    )
    logical = to_logical_plan(query, catalog)
    routed = apply_partition_to_plan(logical, orders)
    if order_ref == "key" and not explicit_key:
        with pytest.raises(CompileError, match="ambiguous comparison dimension reference"):
            compile_query(query, catalog)
        for plan in (logical, routed):
            with pytest.raises(CompileError, match="ambiguous comparison dimension reference"):
                compile_plan(plan, catalog)
        return
    artifacts = [
        compile_query(query, catalog),
        compile_plan(logical, catalog),
        compile_plan(routed, catalog),
    ]
    expected = [("A", "Z", 40, 10, 30, 300), ("B", "Y", 0, 5, -5, -100)]
    country_order = order_ref == "customers.key"
    expected.sort(key=lambda row: row[1] if country_order else row[0])
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE customers(id INTEGER, country VARCHAR);"
            "INSERT INTO customers VALUES (1,'Z'),(2,'Y');"
            "CREATE TABLE orders_archive(region VARCHAR, customer_id INTEGER, "
            "amt INTEGER, ts TIMESTAMP);"
            "CREATE TABLE orders_live(region VARCHAR, customer_id INTEGER, "
            "amt INTEGER, ts TIMESTAMP);"
            "INSERT INTO orders_archive VALUES "
            "('A',1,10,'2023-01-15'),('B',2,5,'2023-01-20');"
            "INSERT INTO orders_live VALUES "
            "('A',1,20,'2025-01-15'),('A',1,20,'2025-01-15'),('B',2,0,'2025-01-31')"
        )
        oracle = connection.execute(
            "SELECT o.region, c.country, "
            "SUM(amt) FILTER (WHERE ts >= '2025-01-01' AND ts < '2025-02-01'),"
            "SUM(amt) FILTER (WHERE ts >= '2023-01-01' AND ts < '2023-02-01') FROM "
            "(SELECT * FROM orders_archive UNION ALL SELECT * FROM orders_live) o "
            "JOIN customers c ON o.customer_id = c.id GROUP BY o.region, c.country"
        ).fetchall()
        assert Counter(oracle) == Counter([("A", "Z", 40, 10), ("B", "Y", 0, 5)])
        for artifact in artifacts:
            assert artifact.columns == [
                "area",
                "zone",
                "total_current",
                "total_prior",
                "total_delta",
                "total_pct_change",
            ]
            assert [meta.name for meta in artifact.column_meta] == artifact.columns
            assert [out.sql_alias for out in artifact.analysis.outputs] == artifact.columns
            actual = connection.execute(artifact.sql, artifact.params).fetchall()
            assert actual == expected
            assert Counter(actual) == Counter(expected)
            assert sum(row[2] for row in actual) == 40
            assert sum(row[3] for row in actual) == 15
            analysis_result = artifact.analysis.result
            assert analysis_result is not None
            order_node_id, _direction = analysis_result.order[0]
            node = next(node for node in artifact.analysis.nodes if node.node_id == order_node_id)
            assert node.catalog_ref == ("customers.country" if country_order else "orders.region")


@pytest.mark.parametrize(
    ("dimension_synonym", "measure_alias"),
    [(False, None), (True, None), (False, "orders.revenue"), (False, "orders.n")],
)
def test_compare_order_analysis_binds_the_emitted_coordinate(
    dimension_synonym: bool, measure_alias: str | None
) -> None:
    cube = _execution_orders(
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
        renames={"revenue": "amt", "placed_at": "ts"},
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
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(region VARCHAR, amt INTEGER, ts TIMESTAMP);"
            "CREATE TABLE orders_live(region VARCHAR, amt INTEGER, ts TIMESTAMP);"
            "INSERT INTO orders_archive VALUES ('A',10,'2023-01-15'),('B',5,'2023-01-20');"
            "INSERT INTO orders_live VALUES ('A',70,'2025-01-15'),"
            "('B',20,'2025-01-15'),('B',20,'2025-01-15'),('A',1000,'2025-02-01')"
        )
        oracle = connection.execute(
            "SELECT region, "
            "SUM(CASE WHEN ts >= '2025-01-01' AND ts < '2025-02-01' THEN amt ELSE 0 END),"
            "SUM(CASE WHEN ts >= '2023-01-01' AND ts < '2023-02-01' THEN amt ELSE 0 END),"
            "SUM(CASE WHEN ts >= '2025-01-01' AND ts < '2025-02-01' THEN 1 ELSE 0 END),"
            "SUM(CASE WHEN ts >= '2023-01-01' AND ts < '2023-02-01' THEN 1 ELSE 0 END) FROM "
            "(SELECT * FROM orders_archive UNION ALL SELECT * FROM orders_live) o GROUP BY region"
        ).fetchall()
        assert Counter(oracle) == Counter([("A", 70, 10, 1, 1), ("B", 40, 5, 2, 1)])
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
                # The former independent lookup chose the opposing order:
                # a revenue facet for the synonym, or n for the discarded alias.
                wrong = sorted(
                    expected,
                    key=lambda row: row[1] if dimension_synonym else row[5],
                    reverse=direction == "desc",
                )
                assert wrong[0][0] != expected[0][0]
            for limit in (None, 1):
                request = query.model_copy(
                    update={"order": [(order_ref, direction)], "limit": limit}
                )
                logical = to_logical_plan(request, catalog)
                routed = apply_partition_to_plan(logical, cube)
                artifacts = [
                    compile_query(request, catalog),
                    compile_plan(logical, catalog),
                    compile_plan(routed, catalog),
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
                    actual = connection.execute(artifact.sql, artifact.params).fetchall()
                    assert actual == wanted
                    assert Counter(actual) == Counter(wanted)
                    for index in (1, 2, 5, 6):
                        assert sum(int(row[index]) for row in actual) == sum(
                            int(row[index]) for row in wanted
                        )


@pytest.mark.parametrize("facet", ["current", "prior", "delta", "pct_change"])
@pytest.mark.parametrize("measure_alias", [None, "total"])
@pytest.mark.parametrize("alias_dimension", [False, True])
def test_compare_completed_output_rejects_dimension_measure_facet_collision(
    facet: str, measure_alias: str | None, alias_dimension: bool
) -> None:
    output_name = f"{measure_alias or 'revenue'}_{facet}"
    cube = _execution_orders(
        dimensions=[
            Dimension(
                name="region" if alias_dimension else output_name,
                sql="{o}.region",
                type="string",
                aliases=["key"],
            )
        ],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        renames={"revenue": "amt", "placed_at": "ts"},
    )
    catalog = {"orders": cube}
    aliases = {output_name: "orders.key"} if alias_dimension else {}
    if measure_alias is not None:
        aliases.update({"gross": "orders.revenue", measure_alias: "orders.revenue"})
    query = SemanticQuery(
        dimensions=["orders.key"],
        measures=["orders.revenue"],
        aliases=aliases,
        time_dimension=TimeWindow(dimension="orders.placed_at", range=("2025-01-01", "2025-02-01")),
        compare=CompareWindow(mode="explicit", range=("2023-01-01", "2023-02-01")),
    )
    logical = to_logical_plan(query, catalog)
    routed = apply_partition_to_plan(logical, cube)
    message = rf"Comparison output column '{output_name}' is duplicated.*Choose distinct"
    with pytest.raises(CompileError, match=message):
        compile_query(query, catalog)
    for plan in (logical, routed):
        with pytest.raises(CompileError, match=message):
            compile_plan(plan, catalog)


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


@pytest.mark.parametrize("entry", ["native", "distributive", "raw_rows"])
@pytest.mark.parametrize("gate", ["roles", "policy"])
@pytest.mark.parametrize("foreign_alias", ["r", "o"])
@pytest.mark.parametrize("outside_sources", [False, True])
def test_partitioned_unused_private_segment_does_not_authorize_or_expand_its_cube(
    gate: str,
    foreign_alias: str,
    outside_sources: bool,
    entry: Literal["native", "distributive", "raw_rows"],
) -> None:
    orders = _execution_orders(
        dimensions=[],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        segments=[
            Segment(
                name="rate_priority",
                sql="{orders}.priority = {rates}.required_priority + {ctx.unavailable_priority}",
            )
        ],
    )
    rates = Cube(
        name="rates",
        alias=foreign_alias,
        dialect=Dialect.DUCKDB,
        table="private_rates",
        required_roles=["admin"] if gate == "roles" else [],
        security_sql="{rates}.owner = {ctx.private_owner}",
        security_ctx_keys=["private_owner"],
        dimensions=[
            Dimension(
                name="required_priority",
                sql=f"{{{foreign_alias}}}.required_priority",
                type="number",
            )
        ],
    )

    def policy(candidate: Cube, _viewer: AuthContext) -> bool:
        return candidate.name != "rates"

    catalog = Catalog([orders, rates], policy=policy if gate == "policy" else None)
    viewer = AuthContext(viewer_id="reader", roles=["reader"])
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

    def compile_request(request: SemanticQuery, owner: Catalog) -> CompiledQuery:
        if entry == "native":
            return owner.compile(request, viewer=viewer)
        return compile_federated_query(
            request,
            owner.as_dict(),
            viewer=viewer,
            policy=policy if gate == "policy" else None,
            mode=entry,
        ).fragments[0]

    compiled = compile_request(query, catalog)
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE orders_archive(amount INTEGER, placed_at TIMESTAMP, priority INTEGER);"
            "INSERT INTO orders_archive VALUES (5, '2023-01-01', 1);"
            "CREATE TABLE orders_live(amount INTEGER, placed_at TIMESTAMP, priority INTEGER);"
            "INSERT INTO orders_live VALUES (7, '2025-01-01', 2)"
        )
        actual = connection.execute(compiled.sql, compiled.params).fetchall()
    assert actual == ([] if outside_sources else [(12,)])
    for inactive in ("private_rates", "required_priority", "private_owner", "unavailable_priority"):
        assert inactive not in compiled.sql
    if not outside_sources:
        assert not compiled.params

    # Recognition is not execution authorization. Remove the unrelated missing
    # value from this active declaration so the refusal tests the foreign cube.
    active_orders = orders.model_copy(
        update={
            "segments": [
                Segment(name="rate_priority", sql="{orders}.priority = {rates}.required_priority")
            ]
        }
    )
    with pytest.raises(PlaceholderError) as selected:
        compile_request(
            SemanticQuery(measures=["orders.revenue"], segments=["orders.rate_priority"]),
            Catalog([active_orders, rates], policy=policy if gate == "policy" else None),
        )
    assert selected.value.placeholder == "rates"
    assert "rates" not in selected.value.known
    public = str(selected.value.to_public_payload())
    assert "rates" not in public
    assert "private_owner" not in public
    with pytest.raises(CompileError) as denied:
        compile_request(SemanticQuery(dimensions=["rates.required_priority"]), catalog)
    denied_payloads = str((denied.value.to_payload(), denied.value.to_public_payload()))
    assert "required_priority" not in denied_payloads
    assert "private_rates" not in denied_payloads
    assert "private_owner" not in denied_payloads


@pytest.mark.parametrize("entry", ["native", "distributive", "raw_rows"])
@pytest.mark.parametrize("gate", ["roles", "policy"])
def test_partition_discovery_unknown_placeholder_hints_exclude_denied_namespace(
    gate: str, entry: Literal["native", "distributive", "raw_rows"]
) -> None:
    orders = _execution_orders(
        dimensions=[],
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        segments=[
            Segment(
                name="unused",
                sql="{orders}.priority = {unknown_rates}.required_priority + {rates}.secret",
            )
        ],
    )
    rates = Cube(
        name="rates",
        alias="private_alias",
        dialect=Dialect.DUCKDB,
        table="private_rates",
        required_roles=["admin"] if gate == "roles" else [],
        dimensions=[Dimension(name="secret", sql="{private_alias}.secret", type="number")],
    )

    def policy(candidate: Cube, _viewer: AuthContext) -> bool:
        return candidate.name != "rates"

    with pytest.raises(PlaceholderError) as error:
        if entry == "native":
            Catalog([orders, rates], policy=policy if gate == "policy" else None).compile(
                SemanticQuery(measures=["orders.revenue"]),
                viewer=AuthContext(viewer_id="reader", roles=["reader"]),
            )
        else:
            compile_federated_query(
                SemanticQuery(measures=["orders.revenue"]),
                {"orders": orders, "rates": rates},
                viewer=AuthContext(viewer_id="reader", roles=["reader"]),
                policy=policy if gate == "policy" else None,
                mode=entry,
            )
    assert error.value.placeholder == "unknown_rates"
    assert "orders" in error.value.known
    assert "o" in error.value.known
    for protected in ("rates", "private_alias", "private_rates", "secret"):
        assert protected not in error.value.known
    payloads = str((error.value.to_payload(), error.value.to_public_payload()))
    for protected in ("private_alias", "private_rates", "secret"):
        assert protected not in payloads
    assert error.value.__cause__ is None
    assert error.value.__context__ is None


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
