"""Tests for the refined LogicalPlan IR node vocabulary.

Stage 1 of the LogicalPlan IR refactor (see
``docs/notes/logical-plan-ir-design.org``):

- ``Filter.expr`` is the spec tree (``BoolExpr | Filter``), not a SQL string.
- New types: ``ColumnRef``, ``TimeBreakdown``, ``OrderBy``, ``Limit``,
  ``CompareSplit``.
- ``Project.columns`` is ``list[ColumnRef]`` carrying kind metadata.
- ``LogicalPlan`` carries ``order``, ``limit``, ``time_window``,
  ``compare`` so the plan is self-contained for emission.
- Each node has a readable ``__repr__`` for the explain() use case.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from typing import Literal

import pytest
from semql.compile import CompiledQuery, compile_plan, compile_query
from semql.errors import ContractError
from semql.logical import (
    ColumnRef,
    CompareSplit,
    Join,
    Limit,
    LogicalPlan,
    OrderBy,
    Predicate,
    Scan,
    TimeBreakdown,
    to_logical_plan,
)
from semql.model import (
    Cube,
    Dialect,
    Dimension,
    Measure,
    TimeDimension,
    TimePartition,
    TimePartitionedSource,
)
from semql.spec import (
    BoolExpr,
    CompareWindow,
    SemanticQuery,
    TimeWindow,
)
from semql.spec import (
    Filter as SpecFilter,
)


def _orders_catalog() -> dict[str, Cube]:
    return {
        "orders": Cube(
            name="orders",
            alias="o",
            table="prod.orders",
            dialect=Dialect.POSTGRES,
            dimensions=[Dimension(name="region", sql="{o}.region", type="string")],
            time_dimensions=[
                TimeDimension(
                    name="created_at",
                    sql="{o}.created_at",
                    granularities=("day", "month"),
                )
            ],
            measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        )
    }


def test_filter_carries_spec_tree_not_sql_string() -> None:
    """Filter.expr is a BoolExpr | Filter from semql.spec, not a string."""
    catalog = _orders_catalog()
    query = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
        where=BoolExpr(
            op="and",
            children=[
                SpecFilter(dimension="orders.region", op="eq", values=["us"]),
                SpecFilter(dimension="orders.region", op="neq", values=["ca"]),
            ],
        ),
    )

    plan = to_logical_plan(query, catalog)

    assert len(plan.filters) == 1
    assert isinstance(plan.filters[0], Predicate)
    assert isinstance(plan.filters[0].expr, BoolExpr)
    assert plan.filters[0].expr.op == "and"
    # Tree is preserved verbatim, not lowered to SQL.
    assert all(isinstance(c, SpecFilter) for c in plan.filters[0].expr.children)


def test_filter_node_carries_flat_filter_leaf() -> None:
    """A flat ``q.filters`` list yields one Filter node per leaf."""
    catalog = _orders_catalog()
    query = SemanticQuery(
        measures=["orders.revenue"],
        filters=[
            SpecFilter(dimension="orders.region", op="eq", values=["us"]),
            SpecFilter(dimension="orders.region", op="neq", values=["ca"]),
        ],
    )

    plan = to_logical_plan(query, catalog)

    assert len(plan.filters) == 2
    assert all(isinstance(f.expr, SpecFilter) for f in plan.filters)


def test_project_columns_carry_kind_metadata() -> None:
    """Project.columns are ColumnRef with kind set per the field type."""
    catalog = _orders_catalog()
    query = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
    )

    plan = to_logical_plan(query, catalog)

    assert len(plan.project.columns) == 2
    by_kind = {col.kind for col in plan.project.columns}
    assert by_kind == {"dimension", "measure"}
    for col in plan.project.columns:
        assert isinstance(col, ColumnRef)
        assert col.cube.name == "orders"
        assert col.alias  # non-empty


def test_aggregate_time_breakdown_from_time_dimension() -> None:
    """A query with granularity populates Aggregate.time."""
    catalog = _orders_catalog()
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="day",
            range=("2025-01-01T00:00:00", "2025-01-02T00:00:00"),
        ),
    )

    plan = to_logical_plan(query, catalog)

    assert plan.aggregate is not None
    assert plan.aggregate.time is not None
    assert isinstance(plan.aggregate.time, TimeBreakdown)
    assert plan.aggregate.time.field_name == "created_at"
    assert plan.aggregate.time.granularity == "day"
    assert plan.time_window is query.time_dimension


def test_order_limit_captured_on_plan() -> None:
    catalog = _orders_catalog()
    query = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
        order=[("orders.revenue", "desc")],
        limit=10,
        offset=5,
    )

    plan = to_logical_plan(query, catalog)

    assert isinstance(plan.order, OrderBy)
    assert plan.order.keys == [("orders.revenue", "desc")]
    assert isinstance(plan.limit, Limit)
    assert plan.limit.limit == 10
    assert plan.limit.offset == 5


def test_compare_sets_compare_split_node() -> None:
    """CompareWindow wraps the plan in a CompareSplit node."""
    catalog = _orders_catalog()
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="day",
            range=("2025-01-01T00:00:00", "2025-01-02T00:00:00"),
        ),
        compare=CompareWindow(mode="previous_period"),
    )

    plan = to_logical_plan(query, catalog)

    assert plan.compare is not None
    assert isinstance(plan.compare, CompareSplit)
    # The CompareSplit is a *template* — it carries one inner plan
    # the emitter instantiates twice.  The two ranges are computed
    # at plan-build time (previous_period shifts the current_range
    # back by its own duration).
    assert plan.compare.plan is not None
    assert plan.compare.plan.compare is None
    assert plan.compare.current_range == (
        "2025-01-01T00:00:00+00:00",
        "2025-01-02T00:00:00+00:00",
    )
    assert plan.compare.prior_range == (
        "2024-12-31T00:00:00+00:00",
        "2025-01-01T00:00:00+00:00",
    )


@pytest.mark.parametrize(
    ("window", "current", "prior"),
    [
        (
            ("2026-01-02", "2026-01-03T00:00:00+00:00"),
            ("2026-01-02T00:00:00+00:00", "2026-01-03T00:00:00+00:00"),
            ("2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
        ),
        (
            ("2026-01-02T05:00:00+05:00", "2026-01-02T19:00:00-05:00"),
            ("2026-01-02T00:00:00+00:00", "2026-01-03T00:00:00+00:00"),
            ("2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
        ),
        (
            ("2026-01-02T00:00:00+00:00", "2026-01-02T05:00:00+05:00"),
            ("2026-01-02T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
            ("2026-01-02T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
        ),
        (
            ("2026-01-02T05:00:00.000001000+05:00", "2026-01-02T19:00:00.000003000-05:00"),
            ("2026-01-02T00:00:00.000001+00:00", "2026-01-03T00:00:00.000003+00:00"),
            ("2025-12-31T23:59:59.999999+00:00", "2026-01-02T00:00:00.000001+00:00"),
        ),
        (
            ("0001-01-01T02:00:00+01:00", "0001-01-01T02:30:00+01:00"),
            ("0001-01-01T01:00:00+00:00", "0001-01-01T01:30:00+00:00"),
            ("0001-01-01T00:30:00+00:00", "0001-01-01T01:00:00+00:00"),
        ),
        (
            ("9999-12-31T22:00:00-01:00", "9999-12-31T22:30:00-01:00"),
            ("9999-12-31T23:00:00+00:00", "9999-12-31T23:30:00+00:00"),
            ("9999-12-31T22:30:00+00:00", "9999-12-31T23:00:00+00:00"),
        ),
    ],
)
def test_previous_period_uses_common_utc_instants(
    window: tuple[str, str], current: tuple[str, str], prior: tuple[str, str]
) -> None:
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(dimension="orders.created_at", range=window),
        compare=CompareWindow(mode="previous_period"),
    )
    plan = to_logical_plan(query, _orders_catalog())
    assert plan.compare is not None
    assert plan.compare.current_range == current
    assert plan.compare.prior_range == prior
    assert plan.compare.mode == "previous_period"
    # Emission through both public paths consumes the same normalized periods.
    for compiled in (
        compile_query(query, _orders_catalog()),
        compile_plan(plan, _orders_catalog()),
    ):
        assert set(compiled.params.values()) == {*current, *prior}
        assert compiled.analysis.result is not None
        assert compiled.analysis.result.time_policy is not None
        assert compiled.analysis.result.time_policy.prior_binding_ref is not None
        assert compiled.analysis.result.time_policy.alignment == "previous_period"
        assert [
            binding.operator
            for binding in compiled.analysis.binding_dependencies
            if binding.stage == "compare"
        ] == ["previous_period"]
        restored = CompiledQuery.model_validate(json.loads(json.dumps(compiled.model_dump())))
        assert restored.analysis == compiled.analysis


@pytest.mark.parametrize(
    "window",
    [
        ("0001-01-01", "0001-01-02"),
        ("0001-01-01T00:00:00+05:00", "0001-01-02T00:00:00+05:00"),
        ("9999-12-30T23:00:00-02:00", "9999-12-31T23:00:00-02:00"),
        ("not-an-instant", "2026-01-03"),
        ("2026-01-02T00:00:00.0000001Z", "2026-01-03"),
        ("2026-01-02T00:00:00,0000001Z", "2026-01-03"),
        ("2026-01-02", "2026-01-03T00:00:00.0000001Z"),
        ("2026-01-02T00:00:00+01:00:00.0000001", "2026-01-03"),
        ("2026-01-02T00:00:00-00:00:00.000001", "2026-01-03"),
        ("2026-01-02T00:00:00+00:00:00.000001", "2026-01-03"),
    ],
)
def test_previous_period_unrepresentable_bounds_are_typed_and_sanitized(
    window: tuple[str, str],
) -> None:
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(dimension="orders.created_at", range=window),
        compare=CompareWindow(mode="previous_period"),
    )
    for lower in (to_logical_plan, compile_query):
        with pytest.raises(ContractError) as failure:
            lower(query, _orders_catalog())
        assert failure.value.reason == "comparison_range_unrepresentable"
        payload = str(failure.value.to_payload())
        assert all(endpoint not in payload for endpoint in window)
        assert failure.value.__cause__ is None


@pytest.mark.parametrize("mode", ["previous_period", "explicit"])
def test_comparison_mode_survives_authoritative_plan_range_rewrites(
    mode: Literal["previous_period", "explicit"],
) -> None:
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.created_at", range=("2026-01-02", "2026-01-03")
        ),
        compare=CompareWindow(
            mode=mode,
            range=("2025-01-01", "2025-01-02") if mode == "explicit" else None,
        ),
    )
    catalog = _orders_catalog()
    plan = to_logical_plan(query, catalog)
    assert plan.compare is not None
    rewritten = replace(
        plan,
        compare=replace(
            plan.compare,
            current_range=("2026-03-02", "2026-03-03"),
            # Deliberately not a previous-duration interval: a trusted host's
            # stored effective bounds must not be recomputed from its mode.
            prior_range=("2024-07-01", "2024-08-01"),
        ),
    )
    compiled = compile_plan(rewritten, catalog)
    assert {datetime.fromisoformat(value) for value in compiled.params.values()} == {
        datetime(2026, 3, 2, tzinfo=UTC),
        datetime(2026, 3, 3, tzinfo=UTC),
        datetime(2024, 7, 1, tzinfo=UTC),
        datetime(2024, 8, 1, tzinfo=UTC),
    }
    restored = CompiledQuery.model_validate(json.loads(json.dumps(compiled.model_dump())))
    assert restored.analysis.result is not None
    assert restored.analysis.result.time_policy is not None
    assert restored.analysis.result.time_policy.alignment == mode
    assert [
        binding.operator
        for binding in restored.analysis.binding_dependencies
        if binding.stage == "compare"
    ] == [mode]


def test_previous_period_partition_routing_uses_both_normalized_intervals() -> None:
    from semql.logical import apply_partition_to_plan

    cube = Cube(
        name="events",
        alias="e",
        dialect=Dialect.DUCKDB,
        time_dimensions=[TimeDimension(name="at", sql="{e}.at", type="date")],
        time_partition=TimePartition(time_dimension="at"),
        physical_sources=[
            TimePartitionedSource(
                name="prior",
                table="prior_events",
                range_start="2026-01-01",
                range_end="2026-01-02",
            ),
            TimePartitionedSource(
                name="current",
                table="current_events",
                range_start="2026-01-02",
                range_end="2026-01-03",
            ),
        ],
        measures=[Measure(name="amount", sql="{e}.amount", agg="sum")],
    )
    query = SemanticQuery(
        measures=["events.amount"],
        time_dimension=TimeWindow(
            dimension="events.at",
            range=("2026-01-02", "2026-01-02T19:00:00-05:00"),
        ),
        compare=CompareWindow(mode="previous_period"),
    )
    catalog = {"events": cube}
    plan = to_logical_plan(query, catalog)
    routed = apply_partition_to_plan(plan, cube)
    for compiled in (
        compile_query(query, catalog),
        compile_plan(plan, catalog),
        compile_plan(routed, catalog),
    ):
        assert compiled.physical_sources_hit == ("prior", "current")
        assert set(compiled.params.values()) == {
            "2026-01-01 00:00:00",
            "2026-01-02 00:00:00",
            "2026-01-03 00:00:00",
        }


def test_plan_repr_is_one_line_per_node() -> None:
    """LogicalPlan.__repr__ is human-readable (one short line per node)."""
    catalog = _orders_catalog()
    query = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
    )
    plan = to_logical_plan(query, catalog)

    text = repr(plan)
    # One line per node category at minimum.
    assert "scans=" in text
    assert "joins=" in text
    assert "filters=" in text
    assert "aggregate=" in text
    assert "project=" in text


def test_to_logical_plan_simple() -> None:
    """Backwards-compat: pre-existing simple case still works."""
    orders = Cube(
        name="orders",
        alias="orders",
        table="raw_orders",
        dialect=Dialect.POSTGRES,
        dimensions=[Dimension(name="id", sql="id", type="string")],
        measures=[Measure(name="revenue", sql="amount", agg="sum")],
    )
    catalog = {"orders": orders}
    query = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.id"],
    )

    plan = to_logical_plan(query, catalog)
    assert isinstance(plan, LogicalPlan)
    assert len(plan.scans) == 1
    assert isinstance(plan.scans[0], Scan)
    assert plan.scans[0].cube.name == "orders"


@pytest.mark.xfail(
    reason=(
        "Pre-wire-up regression guard.  Before Stage 2 of the LogicalPlan "
        "IR refactor landed, compile_query did NOT call to_logical_plan. "
        "After Stage 2 the IR is wired in (see "
        "test_compile_query_lowers_via_logical_plan for the positive "
        "assertion).  This xfail preserves the breadcrumb."
    ),
    strict=True,
)
def test_compile_query_does_not_depend_on_partial_logical_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-wire-up regression guard.  Marked xfail to keep the breadcrumb.

    Before the LogicalPlan wire-up (Stage 2), compile_query did NOT
    call to_logical_plan — the IR was an inert intermediate scaffolding
    that lived in semql.logical without driving the compiler.  This
    test pinned that "no dependency" state.

    After Stage 2 the IR is wired in.  See
    ``test_compile_query_lowers_via_logical_plan`` for the positive
    assertion that replaces this guard.
    """
    orders = Cube(
        name="orders",
        alias="orders",
        table="raw_orders",
        dialect=Dialect.POSTGRES,
        dimensions=[Dimension(name="id", sql="id", type="string")],
        measures=[Measure(name="revenue", sql="amount", agg="sum")],
    )

    def fail_if_called(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "compile_query must not call the partial LogicalPlan lowering; "
            "see test_compile_query_lowers_via_logical_plan for the post-wire-up check."
        )

    monkeypatch.setattr("semql.logical.to_logical_plan", fail_if_called)
    compiled = compile_query(SemanticQuery(measures=["orders.revenue"]), {"orders": orders})
    assert "SUM" in compiled.sql


def test_compile_query_lowers_via_logical_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive post-wire-up assertion.  compile_query must lower the
    SemanticQuery through to_logical_plan and reach the emitter; the
    output SQL is unchanged from the pre-wire-up path."""
    orders = Cube(
        name="orders",
        alias="orders",
        table="raw_orders",
        dialect=Dialect.POSTGRES,
        dimensions=[Dimension(name="id", sql="id", type="string")],
        measures=[Measure(name="revenue", sql="amount", agg="sum")],
    )
    catalog = {"orders": orders}
    query = SemanticQuery(measures=["orders.revenue"])

    call_count = {"n": 0}

    real_to_logical_plan = to_logical_plan

    def counting(*args: object, **kwargs: object) -> object:
        call_count["n"] += 1
        return real_to_logical_plan(*args, **kwargs)  # type: ignore[arg-type]

    # Patch at the binding site (semql.compile) — the test was
    # patching semql.logical.to_logical_plan originally, but the
    # top-level import in compile.py binds the function name at
    # module load, so the source-of-truth monkey-patch site is
    # semql.compile._logical_mod.to_logical_plan.
    monkeypatch.setattr("semql.compile._logical_mod.to_logical_plan", counting)
    compiled = compile_query(query, catalog)

    assert call_count["n"] >= 1, "compile_query must call to_logical_plan"
    assert "SUM" in compiled.sql
    # The plan is also exposed on the env (introspection surface).
    assert compiled  # smoke: build succeeded


def test_join_node_unchanged_shape() -> None:
    """The Join node shape stays the same — Scan/Join/Filter/Aggregate/Project/LogicalPlan
    scaffolding remains compatible."""
    catalog = _orders_catalog()
    query = SemanticQuery(measures=["orders.revenue"])
    plan = to_logical_plan(query, catalog)
    # No joins in single-cube query.
    assert plan.joins == []
    assert all(isinstance(j, Join) for j in plan.joins)


def test_project_columns_default_to_cube_local_name() -> None:
    """When no name collision, ColumnRef.alias matches the field local-name."""
    catalog = _orders_catalog()
    query = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
    )
    plan = to_logical_plan(query, catalog)
    aliases = {c.alias for c in plan.project.columns}
    assert "revenue" in aliases
    assert "region" in aliases
