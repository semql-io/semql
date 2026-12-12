"""Tests for pre-aggregation / rollup routing (DEFERRED §5).

A ``Rollup`` on a cube declares a materialised table holding rows
pre-grouped at a given grain (dims + optional time bucket). The
compiler matches a query against each rollup; on a fit, the SQL is
rewritten to read the rollup's ``physical_table`` instead of the
cube's base ``table`` — without the planner / caller knowing.

Phase 1 matching is conservative: exact-grain (granularity matches),
all referenced dims / measures stored, every filter touches only
stored columns, no joins / segments / compare windows. When multiple
rollups fit, the one with the fewest stored dimensions wins (smallest
table = fastest read). The applied rollup name is surfaced on
``CompiledQuery.applied_rollup`` for observability.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime

import duckdb
import pytest
from pydantic import ValidationError
from semql import (
    BoolExpr,
    Catalog,
    Cube,
    Dialect,
    Dimension,
    Filter,
    Measure,
    Rollup,
    Segment,
    SemanticQuery,
    TimeDimension,
    TimeWindow,
)
from semql.compile import compile_query
from semql.model import GranularityLiteral, WeekStartLiteral
from semql.spec import CompareWindow, FilterOp


def _orders_cube(*, rollups: list[Rollup] | None = None) -> Cube:
    return Cube(
        name="orders",
        dialect=Dialect.POSTGRES,
        table="orders",
        alias="o",
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum"),
            Measure(name="count", sql="*", agg="count"),
            Measure(name="min_amount", sql="{o}.amount", agg="min"),
            Measure(name="max_amount", sql="{o}.amount", agg="max"),
        ],
        dimensions=[
            Dimension(name="region", sql="{o}.region", type="string"),
            Dimension(name="status", sql="{o}.status", type="string"),
        ],
        time_dimensions=[
            TimeDimension(name="placed_at", sql="{o}.placed_at"),
        ],
        rollups=rollups or [],
    )


# ---------------------------------------------------------------------------
# Catalog validation — refusal at registration
# ---------------------------------------------------------------------------


def test_public_row_listing_keeps_the_source_bag_instead_of_rollup_states() -> None:
    cube = _orders_cube(
        rollups=[
            Rollup(
                name="by_region",
                physical_table="orders_region",
                dimensions=["region"],
                measures=["revenue"],
            )
        ]
    ).model_copy(update={"dialect": Dialect.DUCKDB})
    catalog = Catalog([cube])
    raw = catalog.compile(
        SemanticQuery(
            dimensions=["orders.region"],
            ungrouped=True,
            limit=10,
        )
    )
    grouped = catalog.compile(
        SemanticQuery(
            dimensions=["orders.region"],
            measures=["orders.revenue"],
        )
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE orders (region VARCHAR, amount DOUBLE)")
        connection.execute("INSERT INTO orders VALUES ('us',10),('us',20)")
        connection.execute("CREATE TABLE orders_region (region VARCHAR, revenue DOUBLE)")
        connection.execute("INSERT INTO orders_region VALUES ('us',30)")
        assert connection.execute(raw.sql, raw.params).fetchall() == [("us",), ("us",)]
        assert connection.execute(grouped.sql, grouped.params).fetchall() == [("us", 30)]
    assert raw.applied_rollup is None
    assert grouped.applied_rollup == "by_region"


@pytest.mark.parametrize("dialect", [Dialect.POSTGRES, Dialect.DUCKDB])
@pytest.mark.parametrize(
    ("grain", "start", "end", "week_start", "timezone", "date_field", "routed"),
    [
        ("second", "2026-01-01T00:00:00", "2026-01-01T00:00:01", "monday", None, False, True),
        ("second", "2026-01-01T00:00:00.1", "2026-01-01T00:00:01", "monday", None, False, False),
        ("minute", "2026-01-01T00:00:00", "2026-01-01T00:01:00", "monday", None, False, True),
        ("minute", "2026-01-01T00:00:01", "2026-01-01T00:01:00", "monday", None, False, False),
        ("hour", "2026-01-01T00:00:00", "2026-01-01T01:00:00", "monday", None, False, True),
        ("hour", "2026-01-01T00:30:00", "2026-01-01T01:00:00", "monday", None, False, False),
        ("day", "2026-01-01", "2026-01-02", "monday", None, False, True),
        ("day", "2026-01-01T12:00:00", "2026-01-02", "monday", None, False, False),
        ("day", "2026-01-01", "2026-01-01T12:00:00", "monday", None, False, False),
        ("day", "2026-01-01T00:00:00Z", "2026-01-02T00:00:00+00:00", "monday", "UTC", False, False),
        ("day", "2026-01-01", "2026-01-02", "monday", "UTC", False, False),
        ("day", "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z", "monday", None, False, False),
        ("day", "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z", "monday", "UTC", True, True),
        ("day", "2026-01-01T00:00:00.0000009", "2026-01-02", "monday", None, False, False),
        ("day", "2026-01-01", "2026-01-02T00:00:00.0000009", "monday", None, False, False),
        ("day", "2026-01-01T00:00:00.0000000", "2026-01-02", "monday", None, False, False),
        ("day", "2026-01-01T00:00:00.000000", "2026-01-02", "monday", None, False, True),
        (
            "day",
            "2026-01-01T05:00:00+05:00",
            "2026-01-02T05:00:00+05:00",
            "monday",
            None,
            False,
            False,
        ),
        ("day", "2026-01-01", "2026-01-02", "monday", "America/New_York", False, False),
        ("day", "2026-01-01", "2026-01-02", "monday", "America/New_York", True, True),
        ("week", "2026-01-05", "2026-01-12", "monday", None, False, True),
        ("week", "2026-01-04", "2026-01-11", "sunday", None, False, True),
        ("week", "2026-01-05", "2026-01-12", "sunday", None, False, False),
        ("month", "2026-01-01", "2026-02-01", "monday", None, False, True),
        ("month", "2026-01-02", "2026-02-01", "monday", None, False, False),
        ("quarter", "2026-01-01", "2026-04-01", "monday", None, False, True),
        ("quarter", "2026-02-01", "2026-04-01", "monday", None, False, False),
        ("year", "2026-01-01", "2027-01-01", "monday", None, False, True),
        ("year", "2026-07-01", "2027-01-01", "monday", None, False, False),
        ("day", "not-an-instant", "still-not-an-instant", "monday", None, False, False),
    ],
)
def test_time_rollup_requires_proven_whole_buckets_under_the_owning_clock(
    grain: GranularityLiteral,
    start: str,
    end: str,
    week_start: WeekStartLiteral,
    timezone: str | None,
    date_field: bool,
    routed: bool,
    dialect: Dialect,
) -> None:
    cube = _orders_cube().model_copy(
        update={
            "dialect": dialect,
            "timezone": timezone,
            "week_start": week_start,
            "time_dimensions": [
                TimeDimension(
                    name="placed_at", sql="{o}.placed_at", type="date" if date_field else "time"
                )
            ],
            "rollups": [
                Rollup(
                    name="stored",
                    physical_table="stored",
                    measures=["revenue"],
                    time_dimension="placed_at",
                    granularity=grain,
                )
            ],
        }
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(
            measures=["orders.revenue"],
            time_dimension=TimeWindow(
                dimension="orders.placed_at", granularity=grain, range=(start, end)
            ),
        )
    )
    # Both native codecs bind timestamp-window bounds as UTC even when the
    # source/session clock is not. DATE retains its separate calendar proof.
    proven_route = routed and date_field
    assert compiled.applied_rollup == ("stored" if proven_route else None)


def test_duckdb_utc_window_rollup_fallback_keeps_session_buckets_and_flat_filter_routing() -> None:
    cube = _orders_cube(
        rollups=[
            Rollup(
                name="daily",
                physical_table="orders_daily",
                measures=["revenue"],
                time_dimension="placed_at",
                granularity="day",
            )
        ]
    ).model_copy(update={"dialect": Dialect.DUCKDB})
    base_cube = cube.model_copy(update={"rollups": []})
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="day",
            range=("2026-01-01", "2026-01-02"),
        ),
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("SET TimeZone = 'America/New_York'")
        connection.execute("CREATE TABLE orders (placed_at TIMESTAMPTZ, amount INTEGER)")
        connection.execute(
            "INSERT INTO orders VALUES ('2026-01-01T01:00:00Z',10),('2026-01-01T12:00:00Z',20)"
        )
        connection.execute("CREATE TABLE orders_daily (placed_at_day TIMESTAMP, revenue INTEGER)")
        connection.execute(
            "INSERT INTO orders_daily VALUES ('2025-12-31 00:00:00',10),('2026-01-01 00:00:00',20)"
        )
        expected = Counter(
            [
                (datetime(2025, 12, 31, 5, tzinfo=UTC), 10),
                (datetime(2026, 1, 1, 5, tzinfo=UTC), 20),
            ]
        )
        for source in (base_cube, cube):
            compiled = compile_query(query, {"orders": source})
            assert compiled.applied_rollup is None
            assert (
                Counter(
                    (stamp.astimezone(UTC), amount)
                    for stamp, amount in connection.execute(
                        compiled.sql, compiled.params
                    ).fetchall()
                )
                == expected
            )
        predicates = [
            Filter(dimension="orders.placed_at", op="gte", values=["2026-01-01"]),
            Filter(dimension="orders.placed_at", op="lt", values=["2026-01-02"]),
        ]
        for shape in ("flat", "where"):
            scalar = SemanticQuery(
                measures=["orders.revenue"],
                filters=predicates if shape == "flat" else [],
                where=BoolExpr(op="and", children=predicates) if shape == "where" else None,
            )
            # Ordinary filters keep the session-clock population: only 12Z.
            for source in (base_cube, cube):
                compiled = compile_query(scalar, {"orders": source})
                assert compiled.applied_rollup == ("daily" if source is cube else None)
                assert connection.execute(compiled.sql, compiled.params).fetchall() == [(20,)]


def test_time_rollup_does_not_assume_an_override_uses_standard_bucket_boundaries() -> None:
    from semql.backend import PostgresDialect

    cube = _orders_cube(
        rollups=[
            Rollup(
                name="daily",
                physical_table="daily",
                measures=["revenue"],
                time_dimension="placed_at",
                granularity="day",
            )
        ]
    )
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at", granularity="day", range=("2026-01-01", "2026-01-02")
        ),
    )
    # An override has no declared bucket-boundary proof, even if it happens
    # to use the standard implementation. The valid base query still compiles.
    compiled = compile_query(
        query, {cube.name: cube}, dialects={Dialect.POSTGRES: PostgresDialect()}
    )
    assert compiled.applied_rollup is None


@pytest.mark.parametrize("shape", ["flat", "where", "negated"])
@pytest.mark.parametrize(
    ("op", "value", "routed"),
    [
        ("gte", "2026-01-01", True),
        ("lt", "2026-01-02", True),
        ("gte", "2026-01-01T12:00:00", False),
        ("lt", "2026-01-01T12:00:00", False),
        ("gte", "2026-01-01T00:00:00.0000009", False),
        ("lt", "2026-01-02T00:00:00.0000009", False),
        ("gte", "2026-01-01T00:00:00Z", False),
        ("eq", "2026-01-01", False),
        ("neq", "2026-01-01", False),
        ("in", "2026-01-01", False),
        ("not_in", "2026-01-01", False),
        ("gt", "2026-01-01", False),
        ("lte", "2026-01-01", False),
        ("is_null", None, True),
        ("not_null", None, True),
    ],
)
def test_stored_time_filters_require_bucket_constant_predicates(
    shape: str, op: FilterOp, value: str | None, routed: bool
) -> None:
    cube = _orders_cube(
        rollups=[
            Rollup(
                name="daily",
                physical_table="daily",
                measures=["revenue"],
                time_dimension="placed_at",
                granularity="day",
            )
        ]
    )
    predicate = Filter(dimension="orders.placed_at", op=op, values=[] if value is None else [value])
    where = (
        BoolExpr(op="not", children=[predicate])
        if shape == "negated"
        else BoolExpr(
            op="and",
            children=[
                predicate,
                Filter(dimension="orders.placed_at", op="lt", values=["2026-02-01"]),
            ],
        )
    )
    compiled = Catalog([cube]).compile(
        SemanticQuery(
            measures=["orders.revenue"],
            filters=[predicate] if shape == "flat" else [],
            where=None if shape == "flat" else where,
        )
    )
    assert compiled.applied_rollup == ("daily" if routed else None)


def test_rollup_unknown_dimension_rejected() -> None:
    with pytest.raises(ValidationError, match=r"(?i)dimension 'nope' is not declared"):
        _orders_cube(
            rollups=[
                Rollup(
                    name="by_nope",
                    physical_table="orders_by_nope",
                    dimensions=["nope"],
                    measures=["revenue"],
                )
            ]
        )


def test_rollup_unknown_measure_rejected() -> None:
    with pytest.raises(ValidationError, match=r"(?i)measure 'phantom' is not declared"):
        _orders_cube(
            rollups=[
                Rollup(
                    name="by_phantom",
                    physical_table="orders_phantom",
                    dimensions=["region"],
                    measures=["phantom"],
                )
            ]
        )


def test_rollup_non_distributive_agg_rejected() -> None:
    """``count_distinct`` / ``avg`` / ``median`` / ``ratio`` can't be
    re-aggregated trivially over a rollup grain. Refuse at registration."""
    with pytest.raises(ValidationError, match=r"(?i)agg='count_distinct'"):
        Cube(
            name="orders",
            dialect=Dialect.POSTGRES,
            table="orders",
            alias="o",
            measures=[
                Measure(name="users", sql="{o}.user_id", agg="count_distinct"),
            ],
            dimensions=[Dimension(name="region", sql="{o}.region", type="string")],
            rollups=[
                Rollup(
                    name="dau",
                    physical_table="orders_dau",
                    dimensions=["region"],
                    measures=["users"],
                )
            ],
        )


def test_rollup_unpaired_time_dim_rejected() -> None:
    """``time_dimension`` set without ``granularity`` is meaningless;
    ``granularity`` without a time dim has nothing to address."""
    with pytest.raises(ValidationError, match=r"(?i)must both be set or both be unset"):
        Rollup(
            name="bad",
            physical_table="x",
            time_dimension="placed_at",
        )


def test_rollup_time_dim_not_on_cube_rejected() -> None:
    with pytest.raises(ValidationError, match=r"(?i)time_dimension 'not_a_time'"):
        _orders_cube(
            rollups=[
                Rollup(
                    name="bad",
                    physical_table="orders_bad",
                    time_dimension="not_a_time",
                    granularity="day",
                    measures=["revenue"],
                )
            ]
        )


def test_rollup_granularity_not_allowed_on_time_dim_rejected() -> None:
    with pytest.raises(ValidationError, match=r"(?i)granularity 'hour' not permitted"):
        Cube(
            name="orders",
            dialect=Dialect.POSTGRES,
            table="orders",
            alias="o",
            measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
            dimensions=[Dimension(name="region", sql="{o}.region", type="string")],
            time_dimensions=[
                # Only day / week permitted on this TD; the rollup asks for hour.
                TimeDimension(name="placed_at", sql="{o}.placed_at", granularities=("day", "week")),
            ],
            rollups=[
                Rollup(
                    name="hourly",
                    physical_table="orders_hourly",
                    time_dimension="placed_at",
                    granularity="hour",
                    measures=["revenue"],
                )
            ],
        )


def test_rollup_duplicate_names_rejected() -> None:
    with pytest.raises(ValidationError, match=r"(?i)duplicate rollup name"):
        _orders_cube(
            rollups=[
                Rollup(name="r", physical_table="t1", measures=["revenue"]),
                Rollup(name="r", physical_table="t2", measures=["count"]),
            ]
        )


# ---------------------------------------------------------------------------
# Routing — match path
# ---------------------------------------------------------------------------


def _cat_with_daily_rollup() -> Catalog:
    # Positive routing cases use a DATE axis with a provable calendar clock.
    # Timestamp-window fallback is covered independently above.
    cube = _orders_cube(
        rollups=[
            Rollup(
                name="daily_region",
                physical_table="orders_daily_region",
                alias="o",
                dimensions=["region"],
                time_dimension="placed_at",
                granularity="day",
                measures=["revenue", "count"],
            )
        ]
    ).model_copy(
        update={
            "time_dimensions": [TimeDimension(name="placed_at", sql="{o}.placed_at", type="date")]
        }
    )
    return Catalog([cube])


def test_exact_grain_match_routes_to_rollup_table() -> None:
    """Dims + measures + time grain all match → rollup table picked."""
    cat = _cat_with_daily_rollup()
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="day",
            range=("2026-01-01", "2026-02-01"),
        ),
    )
    out = cat.compile(q)
    assert out.applied_rollup == "daily_region"
    # The rollup's physical_table is the FROM source.
    assert "orders_daily_region" in out.sql
    # Base table is NOT referenced.
    assert " orders " not in out.sql.lower().replace("orders_daily_region", "")
    # The measure SQL points at the stored column ``revenue``, not amount.
    assert "revenue" in out.sql
    assert "amount" not in out.sql


def test_filter_on_stored_dimension_routes_to_rollup() -> None:
    cat = _cat_with_daily_rollup()
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
        filters=[Filter(dimension="orders.region", op="eq", values=["us"])],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="day",
            range=("2026-01-01", "2026-02-01"),
        ),
    )
    out = cat.compile(q)
    assert out.applied_rollup == "daily_region"
    assert "WHERE" in out.sql.upper()


# ---------------------------------------------------------------------------
# Routing — miss / fall-back paths
# ---------------------------------------------------------------------------


def test_dimension_not_stored_falls_back_to_base_table() -> None:
    """Query asks for a dim (``status``) not in the rollup grain →
    rollup can't answer → compile uses the base table."""
    cat = _cat_with_daily_rollup()
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.status"],  # status not in rollup
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="day",
            range=("2026-01-01", "2026-02-01"),
        ),
    )
    out = cat.compile(q)
    assert out.applied_rollup is None
    assert "orders_daily_region" not in out.sql


def test_measure_not_stored_falls_back_to_base_table() -> None:
    cat = _cat_with_daily_rollup()
    q = SemanticQuery(
        measures=["orders.min_amount"],  # not in rollup
        dimensions=["orders.region"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="day",
            range=("2026-01-01", "2026-02-01"),
        ),
    )
    out = cat.compile(q)
    assert out.applied_rollup is None


def test_granularity_mismatch_falls_back_to_base_table() -> None:
    """Rollup is daily; query asks for hourly → no match (Phase 1
    doesn't down-aggregate a daily-bucketed column)."""
    cube = (
        _cat_with_daily_rollup()
        .as_dict()["orders"]
        .model_copy(
            update={
                "dialect": Dialect.DUCKDB,
                "time_dimensions": [TimeDimension(name="placed_at", sql="{o}.placed_at")],
            }
        )
    )
    # Keep a valid hourly timestamp base query; DATE axes cannot exercise
    # this fallback or preserve the requested hourly output.
    cat = Catalog([cube])
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="hour",
            range=("2026-01-01", "2026-02-01"),
        ),
    )
    out = cat.compile(q)
    assert out.applied_rollup is None
    assert out.columns == ["region", "placed_at_hour", "revenue"]
    assert "orders_daily_region" not in out.sql


def test_filter_on_non_stored_dimension_falls_back() -> None:
    """``status`` isn't in the rollup grain — filtering by it on the
    rollup would silently include rows the planner expected to filter
    out. Phase 1 refuses; fall back."""
    cat = _cat_with_daily_rollup()
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
        filters=[Filter(dimension="orders.status", op="eq", values=["paid"])],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="day",
            range=("2026-01-01", "2026-02-01"),
        ),
    )
    out = cat.compile(q)
    assert out.applied_rollup is None


def test_segments_in_query_disable_rollup_routing() -> None:
    """Segments are SQL fragments templated against the cube's base
    alias — re-keying them at a rollup grain isn't safe. Refuse."""
    cube = _orders_cube(
        rollups=[
            Rollup(
                name="daily_region",
                physical_table="orders_daily_region",
                dimensions=["region"],
                time_dimension="placed_at",
                granularity="day",
                measures=["revenue"],
            )
        ],
    )
    cube_with_seg = cube.model_copy(
        update={
            "segments": [Segment(name="paid", sql="{o}.status = 'paid'")],
        }
    )
    cat = Catalog([cube_with_seg])
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
        segments=["orders.paid"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="day",
            range=("2026-01-01", "2026-02-01"),
        ),
    )
    out = cat.compile(q)
    assert out.applied_rollup is None


def test_compare_window_disables_rollup_routing() -> None:
    """Compare CTEs need row-level time access to derive the prior
    window. Daily-bucketed time has no sub-day resolution; refuse."""
    cat = _cat_with_daily_rollup()
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
        time_dimension=TimeWindow(
            dimension="orders.placed_at",
            granularity="day",
            range=("2026-01-01", "2026-02-01"),
        ),
        compare=CompareWindow(mode="previous_period"),
    )
    out = cat.compile(q)
    assert out.applied_rollup is None


def test_no_rollup_means_no_routing() -> None:
    """Cube without rollups: applied_rollup stays None."""
    cat = Catalog([_orders_cube()])
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
    )
    out = cat.compile(q)
    assert out.applied_rollup is None
    assert "orders" in out.sql


# ---------------------------------------------------------------------------
# Routing — multi-rollup tiebreak
# ---------------------------------------------------------------------------


def test_smallest_matching_rollup_wins() -> None:
    """Two rollups can both answer the query — pick the one with
    fewer stored dimensions (smaller table)."""
    cube = _orders_cube(
        rollups=[
            # Wider rollup: region + status. Could answer ``region``-only too.
            Rollup(
                name="region_status",
                physical_table="orders_region_status",
                dimensions=["region", "status"],
                measures=["revenue"],
            ),
            # Narrower rollup: region-only.
            Rollup(
                name="region_only",
                physical_table="orders_region_only",
                dimensions=["region"],
                measures=["revenue"],
            ),
        ]
    )
    cat = Catalog([cube])
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
    )
    out = cat.compile(q)
    # The smaller rollup (region only) is chosen.
    assert out.applied_rollup == "region_only"
    assert "orders_region_only" in out.sql
    assert "orders_region_status" not in out.sql


def test_time_dim_only_rollup_serves_query_without_time() -> None:
    """A rollup that stores a time bucket can still answer a query that
    omits ``time_dimension`` — SUM-over-all-days is correctly the
    SUM-over-rows-of-stored-daily-sums."""
    cube = _orders_cube(
        rollups=[
            Rollup(
                name="daily_region",
                physical_table="orders_daily_region",
                dimensions=["region"],
                time_dimension="placed_at",
                granularity="day",
                measures=["revenue"],
            )
        ]
    )
    cat = Catalog([cube])
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
    )
    out = cat.compile(q)
    assert out.applied_rollup == "daily_region"


def test_count_rollup_sums_stored_partial_counts() -> None:
    cube = _orders_cube(
        rollups=[
            Rollup(
                name="region_count",
                physical_table="orders_region_count",
                dimensions=["region"],
                measures=["count"],
            )
        ]
    )
    query = SemanticQuery(measures=["orders.count"], dimensions=["orders.region"])
    compiled = Catalog([cube]).compile(query)
    assert compiled.applied_rollup == "region_count"
    assert "SUM(o.count)" in compiled.sql
    assert "COUNT(o.count)" not in compiled.sql


def test_count_rollup_execution_sums_partial_counts_not_rows() -> None:
    cube = _orders_cube(
        rollups=[
            Rollup(
                name="region_count",
                physical_table="orders_region_count",
                dimensions=["region"],
                measures=["count"],
            )
        ]
    ).model_copy(update={"dialect": Dialect.DUCKDB})
    compiled = Catalog([cube]).compile(
        SemanticQuery(measures=["orders.count"], dimensions=["orders.region"])
    )
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE orders_region_count (region VARCHAR, count BIGINT)")
        con.execute(
            "INSERT INTO orders_region_count VALUES ('north', 2), ('north', 3), ('south', 7)"
        )
        actual = {
            region: count for region, count in con.execute(compiled.sql, compiled.params).fetchall()
        }
    finally:
        con.close()
    assert actual == {"north": 5, "south": 7}


# ---------------------------------------------------------------------------
# Routing — multi-cube queries disabled
# ---------------------------------------------------------------------------


def test_multi_cube_query_skips_rollup_routing() -> None:
    """Phase 1 routes only single-cube queries."""
    orders = _orders_cube(
        rollups=[
            Rollup(
                name="r",
                physical_table="orders_rollup",
                dimensions=["region"],
                measures=["revenue"],
            )
        ]
    )
    # Add a second cube + FK so the join graph resolves.
    customers = Cube(
        name="customers",
        dialect=Dialect.POSTGRES,
        table="customers",
        alias="c",
        primary_key="id",
        dimensions=[Dimension(name="id", sql="{c}.id", type="number")],
        measures=[Measure(name="signups", sql="*", agg="count")],
    )
    orders_with_fk = orders.model_copy(
        update={
            "dimensions": [
                *orders.dimensions,
                Dimension(
                    name="customer_id",
                    sql="{o}.customer_id",
                    type="number",
                    foreign_key="customers",
                ),
            ]
        }
    )
    cat = Catalog([orders_with_fk, customers])
    # Multi-cube via a customers *dimension* (forces the join) rather than
    # customers.signups: COUNT(customers) across the many_to_one join would
    # fan out (count order-rows, not customers) and is now refused. The
    # rollup-routing skip is what this test cares about, not the measure.
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region", "customers.id"],
    )
    out = cat.compile(q)
    assert out.applied_rollup is None
