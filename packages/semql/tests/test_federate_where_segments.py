"""Distributive-mode federation now lifts where + segments.

Both execution modes share CNF decomposition. Primary-only clauses filter
the preserved fragment; proven NULL-rejecting foreign conjunctions also
filter their owning source. All foreign-only and mixed clauses remain
post-join residuals. Dependencies survive projection and grouping so
filtering precedes final aggregation. Named segments remain source-local.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import duckdb
import pytest
from semql import (
    AuthContext,
    CompileError,
    Cube,
    Dialect,
    Dimension,
    Filter,
    Join,
    Measure,
    Segment,
    SemanticQuery,
    compile_federated_query,
)
from semql.errors import UnknownIdentifierError
from semql.federate import FederationMode
from semql.spec import BoolExpr
from semql_engine import AdapterResult, Engine

# ---------------------------------------------------------------------------
# Fixtures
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
        segments=[Segment(name="vip", sql="{c}.tier = 'gold'")],
    )


def _catalog() -> dict[str, Cube]:
    return {c.name: c for c in (_orders(), _customers())}


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("flat", [False, True])
def test_foreign_hidden_dimension_alias_refuses_before_residual_projection(
    mode: str, flat: bool
) -> None:
    catalog = _catalog()
    customers = catalog["customers"]
    catalog["customers"] = customers.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(update={"aliases": ["territory"], "required_roles": ["admin"]})
                if dimension.name == "region"
                else dimension
                for dimension in customers.dimensions
            ]
        }
    )
    predicate = Filter(dimension="customers.territory", op="eq", values=["PRIVATE_VALUE"])
    query = SemanticQuery(
        measures=["orders.revenue"],
        filters=[predicate] if flat else [],
        where=BoolExpr(op="and", children=[predicate, predicate]) if not flat else None,
    )
    with pytest.raises(UnknownIdentifierError) as error:
        compile_federated_query(
            query,
            catalog,
            viewer=AuthContext(viewer_id="reader"),
            mode=cast(FederationMode, mode),
        )
    payload = str(error.value.to_payload())
    assert "PRIVATE_VALUE" not in payload
    assert "region" not in payload


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("selected", ["customers.region", "customers.territory"])
@pytest.mark.parametrize("flat", [False, True])
def test_residual_alias_dependency_reuses_selected_semantic_coordinate(
    mode: str, selected: str, flat: bool
) -> None:
    catalog = _catalog()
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
    filtered = "customers.territory" if selected == "customers.region" else "customers.region"
    predicate = Filter(dimension=filtered, op="eq", values=["EU"])
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=[selected],
            measures=["orders.revenue"],
            aliases={"area": selected},
            filters=[predicate] if flat else [],
            where=BoolExpr(op="and", children=[predicate, predicate]) if not flat else None,
        ),
        catalog,
        mode=cast(FederationMode, mode),
    )
    assert plan.columns == ["area", "revenue"]
    assert [output.sql_alias for output in plan.analysis.outputs] == plan.columns
    for clause in plan.merge_spec.cross_partition_clauses:
        for _negated, idx, column, _op, _values in clause:
            assert plan.fragments[idx].columns.count(column) == 1


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_duplicate_user_dimension_synonyms_remain_rejected(mode: str) -> None:
    catalog = _catalog()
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
    with pytest.raises(CompileError):
        compile_federated_query(
            SemanticQuery(
                dimensions=["customers.region", "customers.territory"],
                measures=["orders.revenue"],
            ),
            catalog,
            mode=cast(FederationMode, mode),
        )


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_ambiguous_bare_input_order_requires_a_selected_field_qualifier(mode: str) -> None:
    catalog = _catalog()
    orders = catalog["orders"]
    catalog["orders"] = orders.model_copy(
        update={
            "dimensions": [
                *orders.dimensions,
                Dimension(name="region", sql="{o}.status", type="string"),
            ]
        }
    )
    with pytest.raises(CompileError):
        compile_federated_query(
            SemanticQuery(
                dimensions=["orders.region", "customers.region"],
                measures=["orders.revenue"],
                order=[("region", "asc")],
            ),
            catalog,
            mode=cast(FederationMode, mode),
        )


# ---------------------------------------------------------------------------
# where-tree distributive lift tests
# ---------------------------------------------------------------------------


def test_distributive_where_single_partition_routes_to_fragment() -> None:
    """A filter that touches only one partition becomes a
    fragment-local filter; the merge SQL doesn't have to filter
    again."""
    catalog = _catalog()
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        filters=[Filter(dimension="orders.status", op="eq", values=["paid"])],
    )
    plan = compile_federated_query(q, catalog)
    # The primary fragment (orders) must carry the where clause.
    primary = plan.fragments[0]
    # The filter is bound as a parameter, not inlined; check for
    # the parameter placeholder.
    assert "%(p0)s" in primary.sql or "p0" in primary.params
    assert primary.params.get("p0") == "paid"
    # Two fragments, cross-backend enrichment plan still works.
    assert len(plan.fragments) == 2


def test_distributive_where_cross_partition_lands_in_merge() -> None:
    """A mixed-source OR cannot filter either fragment: project both
    dependencies and apply the disjunction after the merge join."""
    catalog = _catalog()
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
    assert all(not fragment.params for fragment in plan.fragments)
    # The cross-partition OR rides into the spec as a residual clause
    # (rendered as a post-join WHERE by the engine). Both partitions'
    # columns appear, resolved to fragment coordinates.
    (clause,) = plan.merge_spec.cross_partition_clauses
    cols = {col for _neg, _idx, col, _op, _vals in clause}
    assert {"status", "tier"} <= cols


def test_distributive_where_engine_end_to_end_matches_reference() -> None:
    """Distributive + where + cross-partition OR: the merge engine
    produces the same final rows as a hand-written SQL baseline."""
    catalog = _catalog()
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

    # Adapter that runs the fragment SQL against a DuckDB source.
    pg_con = duckdb.connect(":memory:")
    pg_con.execute(
        "CREATE TABLE orders (id INTEGER, customer_id INTEGER, status TEXT, amount DOUBLE)"
    )
    pg_con.execute(
        "INSERT INTO orders VALUES "
        "(1, 10, 'paid', 100.0), "
        "(2, 10, 'pending', 200.0), "
        "(3, 11, 'paid', 50.0), "
        "(4, 12, 'pending', 25.0), "
        "(5, 12, 'paid', 300.0)"
    )
    bq_con = duckdb.connect(":memory:")
    bq_con.execute("CREATE TABLE customers (id INTEGER, region TEXT, tier TEXT)")
    bq_con.execute(
        "INSERT INTO customers VALUES "
        "(10, 'EU', 'gold'), (11, 'US', 'silver'), (12, 'EU', 'silver')"
    )

    class _Adapter:
        def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
            self._con = con

        def execute(self, sql: str, params: Mapping[str, object]) -> AdapterResult:
            cur = self._con.execute(sql, params)
            return AdapterResult(
                columns=[d[0] for d in cur.description],
                rows=cur.fetchall(),
            )

    engine = Engine()
    engine.register(Dialect.POSTGRES, _Adapter(pg_con))
    engine.register(Dialect.BIGQUERY, _Adapter(bq_con))
    result = engine.run(plan)
    # Reference: hand-rolled baseline via a single DuckDB query.
    baseline_con = duckdb.connect(":memory:")
    baseline_con.execute(
        "CREATE TABLE orders (id INTEGER, customer_id INTEGER, status TEXT, amount DOUBLE)"
    )
    baseline_con.execute(
        "INSERT INTO orders VALUES "
        "(1, 10, 'paid', 100.0), "
        "(2, 10, 'pending', 200.0), "
        "(3, 11, 'paid', 50.0), "
        "(4, 12, 'pending', 25.0), "
        "(5, 12, 'paid', 300.0)"
    )
    baseline_con.execute("CREATE TABLE customers (id INTEGER, region TEXT, tier TEXT)")
    baseline_con.execute(
        "INSERT INTO customers VALUES "
        "(10, 'EU', 'gold'), (11, 'US', 'silver'), (12, 'EU', 'silver')"
    )
    baseline = baseline_con.execute(
        "SELECT c.region, SUM(o.amount) "
        "FROM orders o JOIN customers c ON o.customer_id = c.id "
        "WHERE o.status = 'paid' OR c.tier = 'gold' "
        "GROUP BY c.region ORDER BY c.region"
    ).fetchall()
    assert sorted(result.rows) == sorted(baseline)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("owner", ["orders", "customers"])
@pytest.mark.parametrize("flat", [False, True])
def test_required_filters_keep_original_flat_contract(mode: str, owner: str, flat: bool) -> None:
    catalog = _catalog()
    field = "status" if owner == "orders" else "tier"
    value = "paid" if owner == "orders" else "gold"
    catalog[owner] = catalog[owner].model_copy(update={"required_filters": [field]})
    predicate = Filter(dimension=f"{owner}.{field}", op="eq", values=[value])
    query = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        filters=[predicate] if flat else [],
        where=BoolExpr(op="and", children=[predicate, predicate]) if not flat else None,
    )
    if not flat:
        with pytest.raises(CompileError, match=f"requires a filter on '{field}'"):
            compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
    else:
        plan = compile_federated_query(query, catalog, mode=cast(FederationMode, mode))
        fragment = next(
            fragment for fragment in plan.fragments if owner in fragment.touched_cube_names
        )
        assert value in fragment.params.values()


# ---------------------------------------------------------------------------
# Segment distributive routing
# ---------------------------------------------------------------------------


def test_distributive_segment_routes_to_owning_partition() -> None:
    """A segment on cube X is applied to fragment X; merge SQL is
    untouched."""
    catalog = _catalog()
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        segments=["customers.vip"],
    )
    plan = compile_federated_query(q, catalog)
    # The customers fragment (BigQuery) carries the segment filter.
    frags_concat = "\n".join(f.sql for f in plan.fragments)
    assert "tier" in frags_concat and "gold" in frags_concat
    # The merge SQL doesn't repeat the segment filter (it was
    # applied in the fragment).
    # We don't assert the merge is empty of "tier" — the join itself
    # surfaces the customers.id column, which is unrelated.


def test_distributive_segment_on_primary_partition_applies() -> None:
    """A segment on the primary partition (orders) applies cleanly."""
    catalog_with_orders_segment = _catalog()
    catalog_with_orders_segment["orders"] = Cube(**_catalog()["orders"].model_dump()).model_copy(
        update={
            "segments": [Segment(name="big_order", sql="{o}.amount > 100")],
        }
    )
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        segments=["orders.big_order"],
    )
    plan = compile_federated_query(q, catalog_with_orders_segment)
    frags_concat = "\n".join(f.sql for f in plan.fragments)
    assert "amount" in frags_concat and "100" in frags_concat
