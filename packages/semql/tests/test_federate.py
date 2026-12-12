"""Tests for ``semql.federate.compile_federated_query``.

We verify both refusals (every v1 restriction has a structured
``FederationError``) and the happy path: per-backend fragment SQL plus
a DuckDB merge SQL that the in-process executor (or any sans-io
caller) can run against materialised fragment results.
"""

from __future__ import annotations

import json
from typing import Literal

import pytest
from semql.compile import CompileError, compile_query
from semql.errors import FederationError
from semql.federate import (
    FederatedPlan,
    MergeKeyRequirement,
    MergeSpec,
    compile_federated_query,
)
from semql.model import (
    AuthContext,
    Cube,
    Dialect,
    Dimension,
    Join,
    Measure,
    Segment,
    TimeDimension,
    View,
)
from semql.spec import Filter, InlineDerived, SemanticQuery, TimeWindow

# ---------------------------------------------------------------------------
# Fixtures — a two-backend catalog: orders (Postgres fact) + customers
# (BigQuery dim). The "id" / "customer_id" columns are declared as
# Dimensions so federation can project them as join keys.
# ---------------------------------------------------------------------------


def _orders(dialect: Dialect = Dialect.POSTGRES) -> Cube:
    return Cube(
        name="orders",
        dialect=dialect,
        table="orders",
        alias="o",
        primary_key="id",
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum", unit="currency"),
            Measure(name="count", sql="*", agg="count", unit="count"),
            Measure(name="avg_amount", sql="{o}.amount", agg="avg", unit="currency"),
            Measure(name="distinct_customers", sql="{o}.customer_id", agg="count_distinct"),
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
        time_dimensions=[TimeDimension(name="created_at", sql="{o}.created_at")],
        joins=[Join(to="customers", relationship="many_to_one", on="{o}.customer_id = {c}.id")],
    )


def _customers(dialect: Dialect = Dialect.BIGQUERY) -> Cube:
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


def _catalog(*cubes: Cube) -> dict[str, Cube]:
    return {c.name: c for c in cubes}


def _federated_catalog() -> dict[str, Cube]:
    return _catalog(_orders(), _customers())


# ---------------------------------------------------------------------------
# Single-backend degenerate path — wraps CompiledQuery in a one-fragment plan.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["dimension", "time", "segment", "synonym"])
def test_selected_catalog_names_are_not_shadowed_by_mean_state_declarations(kind: str) -> None:
    orders = _orders()
    dimensions = list(orders.dimensions)
    time_dimensions = list(orders.time_dimensions)
    segments = list(orders.segments)
    ref = "orders.avg_amount__avg_sum"
    query = SemanticQuery(dimensions=["customers.region"], measures=["orders.avg_amount"])
    if kind == "dimension":
        dimensions.append(Dimension(name="avg_amount__avg_sum", sql="{o}.amount", type="number"))
        query = query.model_copy(update={"dimensions": [*query.dimensions, ref]})
    elif kind == "time":
        time_dimensions.append(TimeDimension(name="avg_amount__avg_sum", sql="{o}.created_at"))
        query = query.model_copy(
            update={"time_dimension": TimeWindow(dimension=ref, range=("2026-01-01", "2026-02-01"))}
        )
    elif kind == "segment":
        segments.append(Segment(name="avg_amount__avg_sum", sql="{o}.amount > 0"))
        query = query.model_copy(update={"segments": [ref]})
    else:
        dimensions = [
            dimension.model_copy(update={"aliases": ["avg_amount__avg_sum"]})
            if dimension.name == "status"
            else dimension
            for dimension in dimensions
        ]
        query = query.model_copy(update={"dimensions": [*query.dimensions, ref]})
    orders = orders.model_copy(
        update={
            "dimensions": dimensions,
            "time_dimensions": time_dimensions,
            "segments": segments,
        }
    )
    plan = compile_federated_query(query, _catalog(orders, _customers()))
    assert plan.columns == (
        ["region", "avg_amount__avg_sum", "avg_amount"]
        if kind == "dimension"
        else ["region", "status", "avg_amount"]
        if kind == "synonym"
        else ["region", "avg_amount"]
    )
    # Logical AVG remains the declared metric, independent of its physical state.
    averages = [
        node
        for node in plan.analysis.nodes
        if node.kind == "aggregate" and node.catalog_ref == "orders.avg_amount"
    ]
    assert len(averages) == 1 and averages[0].aggregate == "avg"


def test_single_backend_query_returns_one_fragment_plan() -> None:
    """When all touched cubes share a backend, no real federation is
    needed; we still return a ``FederatedPlan`` for API uniformity, but
    with a single fragment and a trivial pass-through merge."""
    catalog = _catalog(_orders())
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["orders.status"]),
        catalog,
    )
    assert len(plan.fragments) == 1
    assert plan.fragments[0].dialect is Dialect.POSTGRES
    # Degenerate single-backend merge: every measure passes through, no
    # re-aggregation (the engine renders this as a plain projection).
    assert all(m.merge_agg == "passthrough" for m in plan.merge_spec.measures)
    assert plan.merge_spec.cross_partition_clauses == ()
    # Columns + meta match the underlying CompiledQuery.
    assert plan.columns == plan.fragments[0].columns
    assert [m.name for m in plan.column_meta] == plan.columns


def test_single_fragment_preserves_emitted_last_alias_analysis_and_round_trip() -> None:
    catalog = _catalog(_orders())
    query = SemanticQuery(
        dimensions=["orders.status"],
        aliases={"first": "orders.status", "second": "orders.status"},
        order=[("second", "asc")],
        limit=2,
    )
    plan = compile_federated_query(query, catalog)
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    for artifact in (plan, restored):
        assert artifact.columns == ["second"]
        assert [meta.name for meta in artifact.column_meta] == ["second"]
        assert artifact.analysis == artifact.fragments[0].analysis
        assert artifact.merge_spec.analysis == artifact.analysis
        assert [output.sql_alias for output in artifact.analysis.outputs] == ["second"]
        nodes = {node.node_id: node for node in artifact.analysis.nodes}
        assert nodes[artifact.analysis.outputs[0].node_id].catalog_ref == "orders.status"
        assert artifact.analysis.result is not None
        ((ordered_id, direction),) = artifact.analysis.result.order
        assert nodes[ordered_id].catalog_ref == "orders.status"
        assert direction == "asc"


# ---------------------------------------------------------------------------
# Two-backend enrichment — fact (PG) + dim (BQ).
# ---------------------------------------------------------------------------


def test_cross_backend_enrichment_emits_two_fragments() -> None:
    """The classic federated dashboard shape: fact in Postgres, dim
    label in BigQuery. We get one fragment per backend, plus a DuckDB
    merge that joins them on the bridge key."""
    catalog = _federated_catalog()
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
        ),
        catalog,
    )
    assert isinstance(plan, FederatedPlan)
    assert len(plan.fragments) == 2

    # Primary partition (Postgres) comes first.
    assert plan.fragments[0].dialect is Dialect.POSTGRES
    assert plan.fragments[1].dialect is Dialect.BIGQUERY

    # Primary fragment exposes the bridge key (customer_id) + revenue.
    assert "customer_id" in plan.fragments[0].columns
    assert "revenue" in plan.fragments[0].columns
    # Dim fragment exposes the bridge key (id) + region.
    assert "id" in plan.fragments[1].columns
    assert "region" in plan.fragments[1].columns


def test_merge_spec_joins_fragments_on_bridge_keys() -> None:
    catalog = _federated_catalog()
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
        ),
        catalog,
    )
    spec = plan.merge_spec
    assert spec.primary_index == 0
    # One bridge join, primary (frag 0) customer_id == satellite (frag 1) id.
    (bridge,) = spec.bridges
    assert (bridge.left.fragment_index, bridge.left.column_name) == (0, "customer_id")
    assert (bridge.right.fragment_index, bridge.right.column_name) == (1, "id")
    # Revenue re-aggregates with SUM, sourced from the primary fragment.
    (measure,) = spec.measures
    assert measure.output_name == "revenue"
    assert measure.merge_agg == "sum"
    assert measure.source is not None
    assert (measure.source.fragment_index, measure.source.column_name) == (0, "revenue")


def test_final_columns_match_user_query_shape() -> None:
    """``FederatedPlan.columns`` is the user-facing output column order
    — same convention as ``CompiledQuery.columns`` (dims, then time, then
    measures)."""
    catalog = _federated_catalog()
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue", "orders.count"],
            dimensions=["customers.region"],
        ),
        catalog,
    )
    assert plan.columns == ["region", "revenue", "count"]


# ---------------------------------------------------------------------------
# Avg decomposition — sum / count pair in the fragment, recomposed at merge.
# ---------------------------------------------------------------------------


def test_avg_measure_decomposed_in_primary_fragment() -> None:
    catalog = _federated_catalog()
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.avg_amount"],
            dimensions=["customers.region"],
        ),
        catalog,
    )
    # Primary fragment exposes both decomposed columns.
    primary_cols = plan.fragments[0].columns
    assert any(c.endswith("__avg_sum") for c in primary_cols)
    assert any(c.endswith("__avg_count") for c in primary_cols)
    # Spec recomposes avg from the decomposed sum/count sources (the
    # engine renders SUM(sum) / NULLIF(SUM(count), 0)).
    (measure,) = plan.merge_spec.measures
    assert measure.merge_agg == "avg_recomposed"
    assert measure.sum_source is not None and measure.count_source is not None
    # Final output column is the original measure name.
    assert "avg_amount" in plan.columns


# ---------------------------------------------------------------------------
# Filters route to the correct fragment.
# ---------------------------------------------------------------------------


def test_filter_on_fact_routes_to_fact_fragment() -> None:
    catalog = _federated_catalog()
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
            filters=[Filter(dimension="orders.status", op="eq", values=["paid"])],
        ),
        catalog,
    )
    # The filter value lands in the fact fragment's params.
    assert "paid" in plan.fragments[0].params.values()
    assert "paid" not in plan.fragments[1].params.values()


def test_filter_only_foreign_cube_engages_federation() -> None:
    """A cross-backend query whose foreign cube is referenced *only* by a
    filter (no grouping dimension) must still engage federation.

    "How many orders did this customer-tier place?" with the measure in
    Postgres (orders) and the filtered dimension in BigQuery (customers),
    and NO ``customers`` dimension in the output. The foreign cube enters
    the touched set via the filter; without that, the query collapses to
    a single (Postgres) backend, falls to single-backend compile, and the
    BigQuery ``customers`` bridge gets pulled onto the join path —
    invalid/cross-dialect SQL. Federation must split it into two
    fragments and retain the filter as a post-join merge restriction."""
    catalog = _federated_catalog()
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            filters=[Filter(dimension="customers.tier", op="eq", values=["gold"])],
        ),
        catalog,
    )
    assert len(plan.fragments) == 2
    # Equality safely reduces the lookup scan, but must also remain post-join
    # so rows whose matches were filtered away cannot survive null extension.
    bq_idx = next(i for i, f in enumerate(plan.fragments) if f.dialect is Dialect.BIGQUERY)
    assert "tier" in plan.fragments[bq_idx].columns
    assert "gold" in plan.fragments[bq_idx].params.values()
    (clause,) = plan.merge_spec.cross_partition_clauses
    assert clause == ((False, bq_idx, "tier", "eq", ("gold",)),)
    # And the merge still bridges the two fragments on the join key.
    assert plan.merge_spec.bridges


# ---------------------------------------------------------------------------
# Refusals — every v1 restriction surfaces as FederationError with a
# structured ``reason``.
# ---------------------------------------------------------------------------


def test_refuses_non_distributive_aggregation() -> None:
    catalog = _federated_catalog()
    with pytest.raises(FederationError) as exc:
        compile_federated_query(
            SemanticQuery(
                measures=["orders.distinct_customers"],
                dimensions=["customers.region"],
            ),
            catalog,
        )
    assert exc.value.reason.startswith("non_distributive_aggregation")


def test_distributive_mode_lifts_where_tree() -> None:
    """Distributive federation now lifts the where-tree: per-partition
    clauses land in the fragment, the cross-partition residual lives
    in the merge SQL. The raw_rows-only refusal is gone.
    """
    catalog = _federated_catalog()
    from semql.spec import BoolExpr

    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        where=BoolExpr(
            op="or",
            children=[
                Filter(dimension="orders.status", op="eq", values=["paid"]),
                Filter(dimension="customers.tier", op="eq", values=["gold"]),
            ],
        ),
    )
    plan = compile_federated_query(q, catalog)
    # Both fragments now exist; the where-tree is split.
    assert len(plan.fragments) == 2
    frags_sql = "\n".join(f.sql for f in plan.fragments)
    # orders fragment carries its local piece
    assert "status" in frags_sql or "paid" in frags_sql
    # customers fragment carries its local piece
    assert "tier" in frags_sql or "gold" in frags_sql


def test_refuses_compare_mode() -> None:
    from semql.spec import CompareWindow

    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="day",
            range=("2026-01-01", "2026-02-01"),
        ),
        compare=CompareWindow(mode="previous_period"),
    )
    with pytest.raises(FederationError) as exc:
        compile_federated_query(q, catalog)
    assert exc.value.reason == "compare_in_federated"


def test_refuses_multi_column_join_key() -> None:
    """Cross-backend Join.on must be a single equality. Compound keys
    are refused in v1."""
    orders = _orders().model_copy(
        update={
            "joins": [
                Join(
                    to="customers",
                    relationship="many_to_one",
                    on="{o}.customer_id = {c}.id AND {o}.tenant = {c}.tenant",
                ),
            ]
        }
    )
    catalog = _catalog(orders, _customers())
    q = SemanticQuery(measures=["orders.revenue"], dimensions=["customers.region"])
    with pytest.raises(FederationError) as exc:
        compile_federated_query(q, catalog)
    assert exc.value.reason == "bridge_join_not_simple_equality"


def test_refuses_join_key_not_declared_as_dimension() -> None:
    """If the FK column isn't declared as a Dimension, federation can't
    project it. Catalog author must opt in by declaring the dim."""
    orders = _orders().model_copy(
        update={
            "dimensions": [
                # No customer_id dimension declared.
                Dimension(name="status", sql="{o}.status", type="string"),
            ]
        }
    )
    catalog = _catalog(orders, _customers())
    q = SemanticQuery(measures=["orders.revenue"], dimensions=["customers.region"])
    with pytest.raises(FederationError) as exc:
        compile_federated_query(q, catalog)
    assert exc.value.reason == "join_key_not_a_dimension"


def test_refuses_measures_spanning_multiple_backends() -> None:
    """v1 requires all measures on one backend. Customers cube doesn't
    have a measure; let's bolt one on for the test."""
    customers_with_measure = _customers().model_copy(
        update={
            "measures": [
                Measure(name="customer_count", sql="*", agg="count", unit="count"),
            ]
        }
    )
    catalog = _catalog(_orders(), customers_with_measure)
    q = SemanticQuery(
        measures=["orders.revenue", "customers.customer_count"],
        dimensions=["customers.region"],
    )
    with pytest.raises(FederationError) as exc:
        compile_federated_query(q, catalog)
    assert exc.value.reason == "measures_span_backends"


def test_refuses_when_no_cross_backend_join_declared() -> None:
    """Two cubes on different backends with no Join between them can't
    be federated."""
    orders_no_join = _orders().model_copy(update={"joins": []})
    catalog = _catalog(orders_no_join, _customers())
    q = SemanticQuery(measures=["orders.revenue"], dimensions=["customers.region"])
    with pytest.raises(FederationError) as exc:
        compile_federated_query(q, catalog)
    assert exc.value.reason == "no_cross_backend_join"


# ---------------------------------------------------------------------------
# Single-backend uses the existing compile path unchanged.
# ---------------------------------------------------------------------------


def test_single_backend_path_matches_compile_query_output() -> None:
    """The degenerate single-backend ``FederatedPlan`` should hold the
    same SQL as a direct ``compile_query`` call would produce — same
    output columns, same params."""
    catalog = _catalog(_orders())
    q = SemanticQuery(measures=["orders.revenue"], dimensions=["orders.status"])
    direct = compile_query(q, catalog)
    plan = compile_federated_query(q, catalog)
    assert plan.fragments[0].sql == direct.sql
    assert plan.fragments[0].params == direct.params


# ---------------------------------------------------------------------------
# Plan IR shape — basic sanity checks.
# ---------------------------------------------------------------------------


def test_plan_carries_structured_merge_spec() -> None:
    catalog = _federated_catalog()
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["customers.region"]),
        catalog,
    )
    assert isinstance(plan.merge_spec, MergeSpec)
    assert plan.merge_spec.measures  # at least the revenue measure
    assert not hasattr(plan, "merge")  # no rendered merge SQL on the plan


# ---------------------------------------------------------------------------
# Raw-row mode — lifts non-distributive aggs and having
# ---------------------------------------------------------------------------


def test_raw_rows_lifts_count_distinct_refusal() -> None:
    """``count_distinct`` was refused in distributive mode (sum-of-counts
    isn't a count of distinct values). Raw-row mode emits raw value
    columns from the primary fragment and defers the COUNT(DISTINCT ...)
    to the merge."""
    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.distinct_customers"],
        dimensions=["customers.region"],
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    # Primary fragment is ungrouped — selects raw customer_id values.
    primary = plan.fragments[0]
    assert "customer_id" in primary.sql.lower()
    # Merge re-aggregates with COUNT(DISTINCT ...).
    (measure,) = plan.merge_spec.measures
    assert measure.merge_agg == "count_distinct"
    assert plan.columns == ["region", "distinct_customers"]


def test_raw_rows_supports_min_and_max() -> None:
    orders = _orders().model_copy(
        update={
            "measures": [
                Measure(name="min_amount", sql="{o}.amount", agg="min"),
                Measure(name="max_amount", sql="{o}.amount", agg="max"),
            ]
        }
    )
    catalog = _catalog(orders, _customers())
    q = SemanticQuery(
        measures=["orders.min_amount", "orders.max_amount"],
        dimensions=["customers.region"],
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    aggs = {m.output_name: m.merge_agg for m in plan.merge_spec.measures}
    assert aggs == {"min_amount": "min", "max_amount": "max"}


def test_raw_rows_handles_count_star() -> None:
    """COUNT(*) measures have no raw column — the merge emits
    COUNT(*) directly over the joined rows."""
    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.count"],
        dimensions=["customers.region"],
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    # COUNT(*) has no raw source column — the merge emits COUNT(*).
    (measure,) = plan.merge_spec.measures
    assert measure.merge_agg == "count"
    assert measure.source is not None and measure.source.column_name == ""


def test_raw_rows_having_lands_on_merge_spec() -> None:
    """Raw-row mode applies HAVING at merge against the recomposed
    measure aliases (count_distinct isn't distributive, so this shape
    is only expressible in raw-row mode)."""
    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.distinct_customers"],
        dimensions=["customers.region"],
        having=[
            Filter(dimension="orders.distinct_customers", op="gte", values=[2]),
        ],
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    (having,) = plan.merge_spec.having
    assert (having.op, tuple(having.values)) == ("gte", (2,))
    assert having.dimension in {measure.output_name for measure in plan.merge_spec.measures}
    assert all("HAVING" not in fragment.sql.upper() for fragment in plan.fragments)


def test_raw_rows_having_rejects_unknown_measure() -> None:
    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.distinct_customers"],
        dimensions=["customers.region"],
        having=[Filter(dimension="orders.revenue", op="gt", values=[100])],
    )
    with pytest.raises(FederationError) as exc:
        compile_federated_query(q, catalog, mode="raw_rows")
    assert exc.value.reason == "having_unknown_measure"


def test_distributive_mode_applies_having_at_merge() -> None:
    """Distributive fragments pre-aggregate without HAVING; the predicate
    lands on the MergeSpec and is applied post-re-aggregation."""
    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        having=[Filter(dimension="orders.revenue", op="gt", values=[100])],
    )
    plan = compile_federated_query(q, catalog)
    (having,) = plan.merge_spec.having
    assert (having.op, tuple(having.values)) == ("gt", (100,))
    assert having.dimension in {measure.output_name for measure in plan.merge_spec.measures}
    # Fragments never see the HAVING — it's a merge-only concern.
    assert all("HAVING" not in frag.sql.upper() for frag in plan.fragments)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("clause", ["having", "order"])
def test_nonemitted_dimension_alias_shadows_measure_reference(
    mode: Literal["distributive", "raw_rows"], clause: str
) -> None:
    query = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        aliases={"area": "customers.region", "orders.revenue": "customers.region"},
        having=[Filter(dimension="orders.revenue", op="gte", values=[2])]
        if clause == "having"
        else [],
        order=[("orders.revenue", "desc")] if clause == "order" else [],
    )
    if clause == "having":
        with pytest.raises(FederationError) as error:
            compile_federated_query(query, _federated_catalog(), mode=mode)
        assert error.value.reason == "having_unknown_measure"
        return
    plan = compile_federated_query(query, _federated_catalog(), mode=mode)
    assert plan.merge_spec.order_by == [("area", "desc")]
    assert plan.analysis.result is not None
    nodes = {node.node_id: node for node in plan.analysis.nodes}
    ((ordered_id, _direction),) = plan.analysis.result.order
    assert nodes[ordered_id].catalog_ref == "customers.region"


def test_distributive_having_rejects_unknown_measure() -> None:
    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        having=[Filter(dimension="orders.count", op="gt", values=[1])],
    )
    with pytest.raises(FederationError) as exc:
        compile_federated_query(q, catalog)
    assert exc.value.reason == "having_unknown_measure"


def test_single_backend_having_pushed_into_fragment() -> None:
    """Degenerate single-backend plan: compile_query applies HAVING in
    the fragment itself; the passthrough merge carries no having."""
    catalog = _catalog(_orders())
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.status"],
        having=[Filter(dimension="orders.revenue", op="gt", values=[100])],
    )
    plan = compile_federated_query(q, catalog)
    assert len(plan.fragments) == 1
    assert "HAVING" in plan.fragments[0].sql.upper()
    assert plan.merge_spec.having == []


def test_raw_rows_supports_ratio_measure() -> None:
    """Ratio measures expand recursively in raw-row mode: numerator
    and denominator each get a raw-column projection, and the merge
    composes ``<num_agg>(num_col) / NULLIF(<den_agg>(den_col), 0)``."""
    orders = _orders().model_copy(
        update={
            "measures": [
                Measure(name="revenue", sql="{o}.amount", agg="sum"),
                Measure(name="count", sql="*", agg="count"),
                Measure(
                    name="aov",
                    sql="",
                    agg="ratio",
                    numerator="revenue",
                    denominator="count",
                ),
            ]
        }
    )
    catalog = _catalog(orders, _customers())
    q = SemanticQuery(measures=["orders.aov"], dimensions=["customers.region"])
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    # The spec recomposes the ratio from its per-side aggregates (the
    # engine renders SUM(revenue_raw) / NULLIF(COUNT(*), 0)).
    (measure,) = plan.merge_spec.measures
    assert measure.merge_agg == "ratio"
    assert measure.numerator_agg == "sum"
    assert measure.denominator_agg == "count"
    assert "aov" in plan.columns


def test_raw_rows_rejects_nested_ratio_measures() -> None:
    """A ratio whose numerator or denominator is itself a ratio is
    refused — the raw-row expander only walks one level deep."""
    orders = _orders().model_copy(
        update={
            "measures": [
                Measure(name="revenue", sql="{o}.amount", agg="sum"),
                Measure(name="count", sql="*", agg="count"),
                Measure(
                    name="aov",
                    sql="",
                    agg="ratio",
                    numerator="revenue",
                    denominator="count",
                ),
                Measure(
                    name="aov_of_aov",
                    sql="",
                    agg="ratio",
                    numerator="aov",
                    denominator="count",
                ),
            ]
        }
    )
    catalog = _catalog(orders, _customers())
    q = SemanticQuery(measures=["orders.aov_of_aov"], dimensions=["customers.region"])
    with pytest.raises(FederationError) as exc:
        compile_federated_query(q, catalog, mode="raw_rows")
    assert exc.value.reason == "nested_ratio_in_raw_rows"


def test_raw_rows_supports_filtered_measure() -> None:
    """Filtered measures project ``CASE WHEN <filter> THEN <sql> ELSE NULL END``
    as the raw column; the merge agg ignores NULLs, so filter
    semantics compose for SUM / COUNT / AVG / MIN / MAX /
    COUNT(DISTINCT)."""
    orders = _orders().model_copy(
        update={
            "measures": [
                Measure(
                    name="paid_revenue",
                    sql="{o}.amount",
                    agg="sum",
                    filter="{o}.status = 'paid'",
                )
            ]
        }
    )
    catalog = _catalog(orders, _customers())
    q = SemanticQuery(measures=["orders.paid_revenue"], dimensions=["customers.region"])
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    # Primary fragment carries a CASE-WHEN-wrapped raw column.
    primary = plan.fragments[0]
    assert "CASE WHEN" in primary.sql.upper()
    # Merge SUMs the projected (filtered-by-NULL) raw col.
    (measure,) = plan.merge_spec.measures
    assert measure.merge_agg == "sum"


def test_raw_rows_supports_filtered_count_star() -> None:
    """COUNT(*) FILTER(...) becomes ``CASE WHEN <filter> THEN 1 ELSE NULL END``
    projected at the fragment and ``COUNT(<col>)`` at merge — counting
    non-NULL gives the filtered count."""
    orders = _orders().model_copy(
        update={
            "measures": [
                Measure(
                    name="paid_count",
                    sql="*",
                    agg="count",
                    filter="{o}.status = 'paid'",
                )
            ]
        }
    )
    catalog = _catalog(orders, _customers())
    q = SemanticQuery(measures=["orders.paid_count"], dimensions=["customers.region"])
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    primary = plan.fragments[0]
    assert "CASE WHEN" in primary.sql.upper()
    # Filtered COUNT(*) → COUNT(col) at merge (not COUNT(*)): the measure
    # carries a real raw source column, so it's not the count-star sentinel.
    (measure,) = plan.merge_spec.measures
    assert measure.merge_agg == "count"
    assert measure.source is not None and measure.source.column_name != ""


def test_raw_rows_supports_time_dimension() -> None:
    """Raw-row mode projects an owning-backend bucket per source occurrence."""
    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.distinct_customers"],
        dimensions=["customers.region"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="day",
            range=("2026-01-01", "2026-02-01"),
        ),
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    # The merge passes through the actual source bucket without reinterpreting
    # its clock in the merge connection's timezone.
    time_out = next(d for d in plan.merge_spec.dimensions if d.output_name == "created_at_day")
    assert time_out.time_grain is None
    # Output column name reflects the bucketed grain.
    assert "created_at_day" in plan.columns
    # The owning fragment retains ordinary bounds independently of its bucket.
    primary = plan.fragments[0]
    assert "2026-01-01" in str(primary.params.values()) or "2026-01-01" in primary.sql


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("owner", ["orders", "customers"])
@pytest.mark.parametrize("selected_timestamp", [False, True])
def test_grouped_filter_only_window_has_only_requested_output_grain(
    mode: str, owner: str, selected_timestamp: bool
) -> None:
    orders = _orders()
    customers = _customers().model_copy(
        update={
            "time_dimensions": [
                TimeDimension(name="created_at", sql="{c}.created_at"),
            ]
        }
    )
    cubes = {"orders": orders, "customers": customers}
    timed = cubes[owner]
    cubes[owner] = timed.model_copy(
        update={
            "dimensions": [
                *timed.dimensions,
                Dimension(name="timestamp", sql=f"{{{timed.alias}}}.created_at", type="time"),
            ]
        }
    )
    stamp = f"{owner}.timestamp"
    query = SemanticQuery(
        dimensions=["customers.region", *([stamp] if selected_timestamp else [])],
        measures=["orders.revenue", "orders.count", "orders.avg_amount"],
        # A filter-only TimeDimension name is not a selected output and must
        # not reserve an alias against a separately selected timestamp.
        aliases={"created_at": stamp} if selected_timestamp else {},
        time_dimension=TimeWindow(
            dimension=f"{owner}.created_at",
            range=("2026-01-01T01:30:00", "2026-01-02T02:45:00"),
        ),
    )
    plan = compile_federated_query(query, cubes, mode=mode)  # type: ignore[arg-type]
    expected_columns = [
        "region",
        *(["created_at"] if selected_timestamp else []),
        "revenue",
        "count",
        "avg_amount",
    ]
    assert plan.columns == expected_columns
    assert [meta.name for meta in plan.column_meta] == expected_columns
    assert [output.sql_alias for output in plan.analysis.outputs] == expected_columns
    assert [output.output_name for output in plan.merge_spec.dimensions] == expected_columns[
        : 1 + selected_timestamp
    ]
    assert plan.analysis.result is not None
    assert len(plan.analysis.result.grain_node_ids) == 1 + selected_timestamp
    assert all(output.time_grain is None for output in plan.merge_spec.dimensions)
    assert plan.analysis.result.time_policy is not None
    assert plan.analysis.result.time_policy.granularity is None
    assert plan.analysis.result.time_policy.alignment == "half_open"
    assert plan.merge_spec.cross_partition_clauses == ()
    for output in plan.merge_spec.dimensions:
        for source in output.sources:
            assert source.column_name in plan.fragments[source.fragment_index].columns
    if selected_timestamp:
        assert plan.column_meta[1].storage_type == "time"


@pytest.mark.parametrize(
    "window",
    [
        ("9999-12-31T22:00:00+00:00", "9999-12-31T23:30:00-01:00"),
        ("0001-01-01T00:30:00+01:00", "0001-01-01T02:00:00+00:00"),
    ],
    ids=["utc-overflow", "utc-underflow"],
)
@pytest.mark.parametrize("entrypoint", ["native", "distributive", "raw_rows"])
def test_date_axis_window_utc_conversion_range_errors_are_structured(
    window: tuple[str, str], entrypoint: str
) -> None:
    from semql.errors import CompileError

    orders = _orders().model_copy(
        update={
            "time_dimensions": [TimeDimension(name="created_at", sql="{o}.created_at", type="date")]
        }
    )
    query = SemanticQuery(
        dimensions=["customers.region"],
        measures=["orders.revenue"],
        time_dimension=TimeWindow(dimension="orders.created_at", range=window),
    )
    catalog = _catalog(
        orders, _customers(Dialect.POSTGRES if entrypoint == "native" else Dialect.BIGQUERY)
    )
    with pytest.raises(CompileError, match="UTC") as error:
        if entrypoint == "native":
            compile_query(query, catalog)
        else:
            compile_federated_query(query, catalog, mode=entrypoint)  # type: ignore[arg-type]
    assert all(value not in str(error.value) for value in window)


@pytest.mark.parametrize(
    ("window", "normalized"),
    [
        (
            ("9999-12-31T22:00:00+00:00", "9999-12-31T22:30:00-01:00"),
            ("9999-12-31 22:00:00", "9999-12-31 23:30:00"),
        ),
        (
            ("0001-01-01T01:00:00+01:00", "0001-01-01T02:00:00+00:00"),
            ("0001-01-01 00:00:00", "0001-01-01 02:00:00"),
        ),
    ],
    ids=["legal-max-year", "legal-min-year"],
)
@pytest.mark.parametrize("entrypoint", ["native", "distributive", "raw_rows"])
def test_date_axis_window_utc_conversion_preserves_legal_calendar_boundaries(
    window: tuple[str, str], normalized: tuple[str, str], entrypoint: str
) -> None:
    orders = _orders().model_copy(
        update={
            "time_dimensions": [TimeDimension(name="created_at", sql="{o}.created_at", type="date")]
        }
    )
    query = SemanticQuery(
        dimensions=["customers.region"],
        measures=["orders.revenue"],
        time_dimension=TimeWindow(dimension="orders.created_at", range=window),
    )
    catalog = _catalog(
        orders, _customers(Dialect.POSTGRES if entrypoint == "native" else Dialect.BIGQUERY)
    )
    if entrypoint == "native":
        compiled = compile_query(query, catalog)
    else:
        compiled = compile_federated_query(
            query,
            catalog,
            mode=entrypoint,  # type: ignore[arg-type]
        ).fragments[0]
    assert tuple(compiled.params.values()) == normalized


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_filter_only_time_axis_is_not_an_aliasable_output(mode: str) -> None:
    query = SemanticQuery(
        dimensions=["customers.region"],
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.created_at", range=("2026-01-01", "2026-02-01")
        ),
        aliases={"instant": "orders.created_at"},
    )
    with pytest.raises(FederationError) as error:
        compile_federated_query(query, _federated_catalog(), mode=mode)  # type: ignore[arg-type]
    assert error.value.reason == "alias_target_not_selected"


def test_raw_rows_single_partition_where_routes_to_fragment() -> None:
    """A where-tree whose leaves all live on one cube routes into
    that cube's fragment — even when the tree is an OR (which can't
    be expressed via flat ``filters``)."""
    from semql.spec import BoolExpr

    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.distinct_customers"],
        dimensions=["customers.region"],
        where=BoolExpr(
            op="or",
            children=[
                Filter(dimension="orders.status", op="eq", values=["paid"]),
                Filter(dimension="orders.status", op="eq", values=["pending"]),
            ],
        ),
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    primary = plan.fragments[0]
    # Both branch values made it into the orders fragment.
    assert "paid" in str(primary.params.values())
    assert "pending" in str(primary.params.values())
    # No cross-partition residual — the clause stayed inside the fragment.
    assert plan.merge_spec.cross_partition_clauses == ()


def test_raw_rows_cross_partition_or_lifted_to_merge() -> None:
    """An OR clause that spans backends can't push down to either
    fragment; the merge SQL emits the disjunction after the JOIN."""
    from semql.spec import BoolExpr

    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.distinct_customers"],
        dimensions=["customers.region"],
        where=BoolExpr(
            op="or",
            children=[
                Filter(dimension="orders.status", op="eq", values=["paid"]),
                Filter(dimension="customers.tier", op="eq", values=["gold"]),
            ],
        ),
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    # Both partitions had to project the referenced dim — even though
    # neither was in the query's dimension list.
    primary = plan.fragments[0]
    satellite = plan.fragments[1]
    assert "status" in primary.columns
    assert "tier" in satellite.columns
    # The OR rides into the spec as one cross-partition clause with two
    # literals (the engine renders it as a post-join WHERE ... OR ...).
    (clause,) = plan.merge_spec.cross_partition_clauses
    assert len(clause) == 2
    cols = {col for _neg, _idx, col, _op, _vals in clause}
    assert cols == {"status", "tier"}


def test_raw_rows_cross_partition_and_splits_by_cnf() -> None:
    """CNF splits A from B: both equalities safely filter their fragments,
    while B also remains a post-join restriction."""
    from semql.spec import BoolExpr

    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.distinct_customers"],
        dimensions=["customers.region"],
        where=BoolExpr(
            op="and",
            children=[
                Filter(dimension="orders.status", op="eq", values=["paid"]),
                Filter(dimension="customers.tier", op="eq", values=["gold"]),
            ],
        ),
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    primary = plan.fragments[0]
    satellite = plan.fragments[1]
    assert "paid" in str(primary.params.values())
    assert "gold" in satellite.params.values()
    assert "tier" in satellite.columns
    (clause,) = plan.merge_spec.cross_partition_clauses
    assert clause == ((False, 1, "tier", "eq", ("gold",)),)


def test_raw_rows_where_tree_with_not_routes_correctly() -> None:
    """``NOT(filter)`` on a leaf is preserved through CNF — the
    fragment-side WHERE keeps the negation."""
    from semql.spec import BoolExpr

    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.distinct_customers"],
        dimensions=["customers.region"],
        where=BoolExpr(
            op="not",
            children=[
                Filter(dimension="orders.status", op="eq", values=["pending"]),
            ],
        ),
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    primary = plan.fragments[0]
    # 'pending' is the filtered-out value; it should still appear as
    # a bound param on the fragment side.
    assert "pending" in str(primary.params.values())


def test_raw_rows_routes_single_partition_segment() -> None:
    """A Segment whose predicate references one cube routes to that
    cube's partition and AND-composes into the fragment's WHERE."""
    from semql.model import Segment

    orders = _orders().model_copy(
        update={
            "segments": [
                Segment(name="paid", sql="{o}.status = 'paid'"),
            ]
        }
    )
    catalog = _catalog(orders, _customers())
    q = SemanticQuery(
        measures=["orders.distinct_customers"],
        dimensions=["customers.region"],
        segments=["orders.paid"],
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    primary = plan.fragments[0]
    assert "status" in primary.sql.lower()
    assert "paid" in str(primary.params.values()) or "'paid'" in primary.sql


def test_raw_rows_single_backend_path_is_unchanged() -> None:
    """Single-backend queries still delegate to compile_query
    regardless of ``mode`` — the mode only kicks in when fragments
    span backends."""
    catalog = _catalog(_orders())
    q = SemanticQuery(measures=["orders.revenue"], dimensions=["orders.status"])
    distributive = compile_federated_query(q, catalog, mode="distributive")
    raw_rows = compile_federated_query(q, catalog, mode="raw_rows")
    assert distributive.fragments[0].sql == raw_rows.fragments[0].sql


def test_raw_rows_fragment_is_ungrouped_with_large_limit_ok() -> None:
    """Sanity: the raw-row fragment compiles without the 1000-row
    ``ungrouped`` cap tripping. (The flag is internal; verifying via
    a compiled query that would otherwise have raised.)"""
    catalog = _federated_catalog()
    q = SemanticQuery(
        measures=["orders.distinct_customers"],
        dimensions=["customers.region"],
    )
    plan = compile_federated_query(q, catalog, mode="raw_rows")
    # Fragment sql has no LIMIT clause — raw-row mode releases the cap.
    assert "LIMIT" not in plan.fragments[0].sql.upper()


# ---------------------------------------------------------------------------
# Cross-backend symmetric aggregation: two additive-measure facts on
# different backends, conformed to one shared bridge cube.
# ---------------------------------------------------------------------------


def _activity_fact(dialect: Dialect = Dialect.POSTGRES) -> Cube:
    return Cube(
        name="activity",
        dialect=dialect,
        table="activity",
        alias="a",
        primary_key="id",
        measures=[
            Measure(name="active_secs", sql="{a}.secs", agg="sum", unit="duration"),
            Measure(name="avg_secs", sql="{a}.secs", agg="avg", unit="duration"),
        ],
        dimensions=[
            Dimension(name="id", sql="{a}.id", type="number"),
            Dimension(
                name="employee_id", sql="{a}.employee_id", type="number", foreign_key="employees"
            ),
        ],
        joins=[Join(to="employees", relationship="many_to_one", on="{a}.employee_id = {e}.id")],
    )


def _worklog_fact(dialect: Dialect = Dialect.BIGQUERY) -> Cube:
    return Cube(
        name="worklog",
        dialect=dialect,
        table="worklog",
        alias="w",
        primary_key="id",
        measures=[Measure(name="hours", sql="{w}.hours", agg="sum", unit="duration")],
        dimensions=[
            Dimension(name="id", sql="{w}.id", type="number"),
            Dimension(
                name="employee_id", sql="{w}.employee_id", type="number", foreign_key="employees"
            ),
        ],
        joins=[Join(to="employees", relationship="many_to_one", on="{w}.employee_id = {e}.id")],
    )


def _employees_bridge(dialect: Dialect = Dialect.POSTGRES) -> Cube:
    return Cube(
        name="employees",
        dialect=dialect,
        table="employees",
        alias="e",
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{e}.id", type="number", aliases=["badge"]),
            Dimension(name="name", sql="{e}.name", type="string"),
            Dimension(
                name="region",
                sql="{e}.region",
                type="string",
                aliases=["territory"],
                display_name="Territory",
            ),
        ],
    )


def _symmetric_catalog() -> dict[str, Cube]:
    return _catalog(_activity_fact(), _worklog_fact(), _employees_bridge())


@pytest.mark.parametrize("owner", ["activity", "worklog", "employees"])
@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("selected_key", [False, True])
def test_symmetric_fragments_refuse_masked_keys_even_on_shared_backend(
    owner: str, mode: Literal["distributive", "raw_rows"], selected_key: bool
) -> None:
    catalog = _symmetric_catalog()
    cube = catalog[owner]
    key = "id" if owner == "employees" else "employee_id"
    catalog[owner] = cube.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(
                    update={"required_roles": ["reader"], "mask_roles": ["reader"]}
                )
                if dimension.name == key
                else dimension
                for dimension in cube.dimensions
            ]
        }
    )
    with pytest.raises(FederationError) as error:
        compile_federated_query(
            SemanticQuery(
                measures=["activity.active_secs", "worklog.hours"],
                dimensions=["employees.badge"] if selected_key else ["employees.name"],
            ),
            catalog,
            viewer=AuthContext(viewer_id="reader", roles=["reader"]),
            mode=mode,
        )
    assert error.value.reason == "masked_bridge_key"


@pytest.mark.parametrize("owner", ["orders", "customers"])
@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_view_projection_cannot_bypass_bridge_key_mask(
    owner: str, mode: Literal["distributive", "raw_rows"]
) -> None:
    catalog = _federated_catalog()
    cube = catalog[owner]
    key = "customer_id" if owner == "orders" else "id"
    catalog[owner] = cube.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": "'same'",
                    }
                )
                if dimension.name == key
                else dimension
                for dimension in cube.dimensions
            ]
        }
    )
    with pytest.raises(FederationError) as error:
        compile_federated_query(
            SemanticQuery(measures=["orders.revenue"], dimensions=["public.region"]),
            catalog,
            views={"public": View(name="public", fields={"region": "customers.region"})},
            viewer=AuthContext(viewer_id="reader", roles=["reader"]),
            mode=mode,
        )
    assert error.value.reason == "masked_bridge_key"


def test_cross_backend_symmetric_compiles_to_bridge_plus_facts() -> None:
    """Two additive measures on two backends, conformed to one bridge,
    grouped by a bridge dimension — emits a bridge-primary plan with each
    fact LEFT-joined on the conformed key (no measures_span refusal)."""
    plan = compile_federated_query(
        SemanticQuery(
            measures=["activity.active_secs", "worklog.hours"],
            dimensions=["employees.name"],
        ),
        _symmetric_catalog(),
    )
    assert isinstance(plan, FederatedPlan)
    assert len(plan.fragments) == 3  # bridge + 2 facts
    spec = plan.merge_spec
    assert spec.primary_index == 0  # bridge is the FROM target
    # One LEFT join per fact, both anchored on the bridge fragment.
    assert len(spec.bridges) == 2
    assert all(b.left.fragment_index == 0 and b.join_kind == "left" for b in spec.bridges)
    assert {b.right.fragment_index for b in spec.bridges} == {1, 2}
    # Both measures re-aggregate with SUM (sum-of-sums / sum-of-counts).
    assert [m.merge_agg for m in spec.measures] == ["sum", "sum"]
    assert [m.output_name for m in spec.measures] == ["active_secs", "hours"]
    # Dimension comes from the bridge fragment only.
    assert [d.output_name for d in spec.dimensions] == ["name"]
    assert spec.dimensions[0].sources == [plan.merge_spec.dimensions[0].sources[0]]
    assert plan.columns == ["name", "active_secs", "hours"]


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("synonyms", [False, True])
@pytest.mark.parametrize("alias_style", ["default", "plain", "qualified"])
def test_symmetric_bridge_coordinates_are_canonical_but_outputs_are_selected(
    mode: Literal["distributive", "raw_rows"], synonyms: bool, alias_style: str
) -> None:
    dimensions = (
        ["employees.territory", "employees.badge"]
        if synonyms
        else ["employees.region", "employees.id"]
    )
    names = (
        ["region", "id", "active_secs", "hours"]
        if alias_style == "default"
        else ["area", "employee", "active_secs", "hours"]
        if alias_style == "plain"
        else ["worklog.hours", "employees.region", "active_secs", "hours"]
    )
    aliases = dict(zip(names[:2], dimensions, strict=True)) if alias_style != "default" else {}
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=dimensions,
            measures=["activity.active_secs", "worklog.hours"],
            aliases=aliases,
            having=[Filter(dimension="hours", op="gte", values=[1])],
            order=[(names[0] if aliases else "employees.territory", "desc")],
        ),
        _symmetric_catalog(),
        mode=mode,
    )
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    assert restored.columns == names
    assert restored.fragments[0].columns == ["region", "id"]
    assert [meta.name for meta in restored.fragments[0].column_meta] == ["region", "id"]
    assert [
        (dimension.output_name, [(s.fragment_index, s.column_name) for s in dimension.sources])
        for dimension in restored.merge_spec.dimensions
    ] == [(names[0], [(0, "region")]), (names[1], [(0, "id")])]
    assert all(bridge.left.column_name == "id" for bridge in restored.merge_spec.bridges)
    assert restored.merge_spec.merge_key_requirements == (
        MergeKeyRequirement(fragment_index=0, columns=("id",)),
    )
    assert [meta.name for meta in restored.column_meta] == names
    assert restored.column_meta[0].display_name == "Territory"
    assert [output.sql_alias for output in restored.analysis.outputs] == names
    nodes = {node.node_id: node for node in restored.analysis.nodes}
    assert [nodes[output.node_id].catalog_ref for output in restored.analysis.outputs] == [
        "employees.region",
        "employees.id",
        "activity.active_secs",
        "worklog.hours",
    ]
    assert restored.merge_spec.order_by == [(names[0], "desc")]
    assert restored.merge_spec.having[0].dimension == "hours"
    assert restored.analysis.result is not None
    ((ordered_id, direction),) = restored.analysis.result.order
    assert (nodes[ordered_id].catalog_ref, direction) == ("employees.region", "desc")
    derivations = {
        node_id: derivation
        for derivation in restored.analysis.derivations
        if derivation.recipe == "federated_projection"
        for node_id in derivation.logical_node_ids
    }
    assert [
        derivations[output.node_id].physical_refs for output in restored.analysis.outputs[:2]
    ] == [("fragment:0.region",), ("fragment:0.id",)]


@pytest.mark.parametrize("owner", ["employees", "activity", "worklog"])
def test_symmetric_bridge_synonyms_do_not_bypass_required_scope(owner: str) -> None:
    catalog = _symmetric_catalog()
    catalog[owner] = catalog[owner].model_copy(update={"scope": "required_scope"})
    with pytest.raises(CompileError, match="requires registered ScopeFn"):
        compile_federated_query(
            SemanticQuery(
                dimensions=["employees.territory", "employees.badge"],
                measures=["activity.active_secs", "worklog.hours"],
            ),
            catalog,
            viewer=AuthContext(viewer_id="reader"),
        )


def test_cross_backend_symmetric_requires_a_bridge_dimension() -> None:
    """No grouping dimension: v1 refuses (the bridge isn't referenced, and
    pure cross-backend totals are a separate, simpler plan)."""
    with pytest.raises(FederationError) as exc:
        compile_federated_query(
            SemanticQuery(measures=["activity.active_secs", "worklog.hours"]),
            _symmetric_catalog(),
        )
    assert exc.value.reason == "measures_span_backends"


def test_cross_backend_symmetric_avg_falls_back_to_refusal() -> None:
    """Non-additive measure (avg) is out of the conservative shape — the
    generic measures_span refusal still fires."""
    with pytest.raises(FederationError) as exc:
        compile_federated_query(
            SemanticQuery(
                measures=["activity.avg_secs", "worklog.hours"],
                dimensions=["employees.name"],
            ),
            _symmetric_catalog(),
        )
    assert exc.value.reason == "measures_span_backends"


def test_cross_backend_symmetric_non_bridge_dimension_refuses() -> None:
    """A dimension on a fact (not the shared bridge) changes the grain the
    emit path doesn't model — refuse rather than risk a wrong shape."""
    with pytest.raises(FederationError) as exc:
        compile_federated_query(
            SemanticQuery(
                measures=["activity.active_secs", "worklog.hours"],
                dimensions=["activity.employee_id"],
            ),
            _symmetric_catalog(),
        )
    assert exc.value.reason == "measures_span_backends"


def test_symmetric_population_filters_apply_before_fact_presence() -> None:
    plan = compile_federated_query(
        SemanticQuery(
            measures=["activity.active_secs", "worklog.hours"],
            dimensions=["employees.name"],
            filters=[Filter(dimension="activity.employee_id", op="eq", values=[1])],
        ),
        _symmetric_catalog(),
    )
    assert 1 in plan.fragments[1].params.values()
    assert 1 not in plan.fragments[2].params.values()


def test_raw_rows_aliases_follow_requested_order() -> None:
    orders = _orders().model_copy(
        update={
            "measures": [
                *_orders().measures,
                Measure(
                    name="aov",
                    sql="",
                    agg="ratio",
                    numerator="revenue",
                    denominator="count",
                ),
            ]
        }
    )
    query = SemanticQuery(
        measures=["orders.aov", "orders.avg_amount", "orders.revenue"],
        dimensions=["customers.region"],
        aliases={
            "rate": "orders.aov",
            "mean_amount": "orders.avg_amount",
            "net": "orders.revenue",
        },
    )
    plan = compile_federated_query(query, _catalog(orders, _customers()), mode="raw_rows")
    assert plan.columns == ["region", "rate", "mean_amount", "net"]
    assert [measure.output_name for measure in plan.merge_spec.measures] == [
        "rate",
        "mean_amount",
        "net",
    ]


def test_symmetric_spec_records_fact_presence_and_exact_materialized_keys() -> None:
    plan = compile_federated_query(
        SemanticQuery(
            measures=["activity.active_secs", "worklog.hours"],
            dimensions=["employees.name"],
        ),
        _symmetric_catalog(),
    )
    assert plan.merge_spec.observed_fact_sources == (
        plan.merge_spec.bridges[0].right,
        plan.merge_spec.bridges[1].right,
    )
    assert plan.merge_spec.merge_key_requirements == (
        MergeKeyRequirement(fragment_index=0, columns=("id",)),
    )

    assert plan.analysis.populations[0].inclusion == "observed_facts"
    assumptions = {item.reference: item for item in plan.analysis.assumptions}
    assert assumptions["fragment:0.id"].kind == "unique_merge_key"
    assert assumptions["fragment:0.id"].verification == "catalog_trust"


def test_symmetric_analysis_and_obligations_survive_round_trip() -> None:
    from semql.analysis import CatalogContext

    plan = compile_federated_query(
        SemanticQuery(
            measures=["activity.active_secs", "worklog.hours"],
            dimensions=["employees.name"],
        ),
        _symmetric_catalog(),
        catalog_context=CatalogContext(namespace="tenant_a", semantic_revision="rev-4"),
    )
    restored = FederatedPlan.model_validate(plan.model_dump())
    assert restored == plan
    assert restored.merge_spec.analysis.outputs == plan.analysis.outputs
    assert restored.merge_spec.observed_fact_sources == plan.merge_spec.observed_fact_sources
    assert restored.merge_spec.merge_key_requirements == plan.merge_spec.merge_key_requirements
    assert restored.analysis.derivations == plan.analysis.derivations
    assert restored.analysis.assumptions == plan.analysis.assumptions
    assert restored.analysis.joins == plan.analysis.joins
    assert restored.analysis.catalog_context == CatalogContext(
        namespace="tenant_a", semantic_revision="rev-4"
    )


def test_federated_analysis_keeps_logical_avg_and_count_with_physical_recipes() -> None:
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.avg_amount", "orders.count"],
            dimensions=["customers.region"],
        ),
        _catalog(_orders(), _customers()),
    )
    outputs = {item.sql_alias: item for item in plan.analysis.outputs}
    nodes = {item.node_id: item for item in plan.analysis.nodes}
    derivations = {
        node_id: derivation
        for derivation in plan.analysis.derivations
        for node_id in derivation.logical_node_ids
    }

    sum_source = plan.merge_spec.measures[0].sum_source
    count_source = plan.merge_spec.measures[0].count_source
    assert sum_source is not None
    assert count_source is not None

    avg_node_id = outputs["avg_amount"].node_id
    count_node_id = outputs["count"].node_id
    assert nodes[avg_node_id].aggregate == "avg"
    assert nodes[count_node_id].aggregate == "count"
    assert derivations[avg_node_id].operation == "avg"
    assert derivations[avg_node_id].recipe == "sum_count_recomposition"
    assert derivations[avg_node_id].physical_refs == (
        f"sum=fragment:{sum_source.fragment_index}.{sum_source.column_name}",
        f"count=fragment:{count_source.fragment_index}.{count_source.column_name}",
    )
    assert derivations[count_node_id].operation == "count"
    assert derivations[count_node_id].recipe == "sum_stored_partial_counts"
    restored = FederatedPlan.model_validate(plan.model_dump())
    assert restored.analysis.derivations == plan.analysis.derivations
    assert restored.merge_spec.analysis.derivations == plan.merge_spec.analysis.derivations
    assert restored.analysis.assumptions == plan.analysis.assumptions


def test_federated_analysis_records_scope_fn_that_returns_none() -> None:
    orders = _orders().model_copy(update={"scope": "viewer_scope"})
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
        ),
        _catalog(orders, _customers()),
        viewer=AuthContext(viewer_id="viewer-1"),
        scope_fns={"viewer_scope": lambda _cube, _viewer: None},
    )
    (population,) = plan.analysis.populations
    assert population.evaluated_scopes == ("viewer_scope",)
    assert "scope:viewer_scope" not in population.policy_refs
    assert plan.analysis.coverage.status == "complete"


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_multi_backend_inline_derived_outputs_are_typed_rejections(mode: str) -> None:
    query = SemanticQuery(
        measures=["orders.revenue", "orders.avg_amount"],
        dimensions=["customers.region"],
        derived_measures=[
            InlineDerived(
                name="share",
                op="ratio",
                operands=["orders.revenue", "orders.count"],
            )
        ],
    )
    with pytest.raises(FederationError) as exc:
        compile_federated_query(query, _federated_catalog(), mode=mode)  # type: ignore[arg-type]
    assert exc.value.reason == "inline_derived_multibackend"


def test_federated_alias_to_unselected_field_is_rejected() -> None:
    query = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        aliases={"count": "orders.count"},
    )
    with pytest.raises(FederationError) as exc:
        compile_federated_query(query, _federated_catalog())
    assert exc.value.reason == "alias_target_not_selected"
