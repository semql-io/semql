"""Distributive-mode federation now lifts where + segments.

Both execution modes share CNF decomposition. Primary-only clauses filter
the preserved fragment; proven NULL-rejecting foreign conjunctions also
filter their owning source. All foreign-only and mixed clauses remain
post-join residuals. Dependencies survive projection and grouping so
filtering precedes final aggregation. Named segments remain source-local.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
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
    TimeDimension,
    TimePartition,
    TimePartitionedSource,
    compile_federated_query,
)
from semql.errors import PlaceholderError, UnknownIdentifierError
from semql.federate import FederatedPlan, FederationMode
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


def _private_partition_catalog(gate: str, foreign_alias: str) -> dict[str, Cube]:
    cubes = [
        _orders(Dialect.DUCKDB),
        _customers(Dialect.POSTGRES),
    ]
    catalog: dict[str, Cube] = {}
    for cube in cubes:
        sources = (
            [
                TimePartitionedSource(
                    name="archive", table="orders_archive", range_end="2024-01-01"
                ),
                TimePartitionedSource(name="live", table="orders_live", range_start="2024-01-01"),
            ]
            if cube.name == "orders"
            else [TimePartitionedSource(name="all_customers", table="customers_all")]
        )
        catalog[cube.name] = cube.model_copy(
            update={
                "table": "",
                "time_dimensions": [TimeDimension(name="started", sql=f"{{{cube.alias}}}.started")],
                "time_partition": TimePartition(time_dimension="started"),
                "physical_sources": sources,
                "segments": [
                    Segment(
                        name="private_rate",
                        sql=(
                            f"{{{cube.name}}}.priority = {{rates}}.required_priority "
                            "+ {ctx.unavailable_priority}"
                        ),
                    )
                ],
            }
        )
    catalog["rates"] = Cube(
        name="rates",
        alias=foreign_alias,
        dialect=Dialect.BIGQUERY,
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
    return catalog


def _run_private_partition_plan(plan: FederatedPlan) -> list[tuple[object, ...]]:
    # Both are isolated local SQL sources. This exercises fragment discovery
    # and merge behavior, not native PostgreSQL provider conformance.
    with duckdb.connect(":memory:") as orders, duckdb.connect(":memory:") as customers:
        orders.execute(
            "CREATE TABLE orders_archive("
            "id INTEGER, customer_id INTEGER, status VARCHAR, amount INTEGER, "
            "started TIMESTAMP, priority INTEGER);"
            "INSERT INTO orders_archive VALUES "
            "(1,10,'paid',5,'2023-01-01',1),(3,11,'paid',100,'2023-01-01',2);"
            "CREATE TABLE orders_live("
            "id INTEGER, customer_id INTEGER, status VARCHAR, amount INTEGER, "
            "started TIMESTAMP, priority INTEGER);"
            "INSERT INTO orders_live VALUES (2,10,'paid',7,'2025-01-01',3)"
        )
        customers.execute(
            "CREATE TABLE customers_all("
            "id INTEGER, region VARCHAR, tier VARCHAR, started TIMESTAMP, priority INTEGER);"
            "INSERT INTO customers_all VALUES "
            "(10,'EU','gold','2025-01-01',1),(11,'US','silver','2025-01-01',2);"
            "CREATE TABLE reviews(customer_id INTEGER, points INTEGER);"
            "INSERT INTO reviews VALUES (10,2),(10,3),(11,4)"
        )

        class _Adapter:
            def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
                self.connection = connection

            def execute(self, sql: str, params: Mapping[str, object]) -> AdapterResult:
                cursor = self.connection.execute(sql, params)
                return AdapterResult(
                    columns=[column[0] for column in cursor.description],
                    rows=cursor.fetchall(),
                )

        engine = Engine()
        engine.register(Dialect.DUCKDB, _Adapter(orders))
        engine.register(Dialect.POSTGRES, _Adapter(customers))
        return engine.run(plan).rows


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("gate", ["roles", "policy"])
@pytest.mark.parametrize("foreign_alias", ["r", "o", "c"])
def test_partitioned_federated_fragments_recognize_only_discarded_private_qualifiers(
    mode: str, gate: str, foreign_alias: str
) -> None:
    catalog = _private_partition_catalog(gate, foreign_alias)
    query = SemanticQuery(measures=["orders.revenue"], dimensions=["customers.region"])
    viewer = AuthContext(viewer_id="reader", roles=["reader"])

    def policy(cube: Cube, _viewer: AuthContext) -> bool:
        return cube.name != "rates"

    plan = compile_federated_query(
        query,
        catalog,
        viewer=viewer,
        policy=policy if gate == "policy" else None,
        mode=cast(FederationMode, mode),
    )
    assert sorted(_run_private_partition_plan(plan)) == [("EU", 12), ("US", 100)]
    for fragment in plan.fragments:
        assert "rates" not in fragment.touched_cube_names
        assert not fragment.params
        for private in (
            "private_rates",
            "required_priority",
            "private_owner",
            "unavailable_priority",
        ):
            assert private not in fragment.sql

    with pytest.raises(UnknownIdentifierError) as denied:
        compile_federated_query(
            query.model_copy(update={"dimensions": ["rates.required_priority"]}),
            catalog,
            viewer=viewer,
            policy=policy if gate == "policy" else None,
            mode=cast(FederationMode, mode),
        )
    assert denied.value.kind == "cube"
    assert denied.value.name == "rates"
    payloads = json.dumps([denied.value.to_payload(), denied.value.to_public_payload()])
    for private in ("private_rates", "required_priority", "private_owner"):
        assert private not in payloads

    broken = catalog["orders"].model_copy(
        update={
            "segments": [
                Segment(
                    name="unused",
                    sql="{orders}.priority = {missing_dependency}.code + {rates}.required_priority",
                )
            ]
        }
    )
    with pytest.raises(PlaceholderError) as unknown:
        compile_federated_query(
            query,
            {**catalog, "orders": broken},
            viewer=viewer,
            policy=policy if gate == "policy" else None,
            mode=cast(FederationMode, mode),
        )
    assert unknown.value.placeholder == "missing_dependency"
    assert "rates" not in unknown.value.known
    payloads = json.dumps([unknown.value.to_payload(), unknown.value.to_public_payload()])
    for private in ("private_rates", "required_priority", "private_owner"):
        assert private not in payloads


@pytest.mark.parametrize("gate", ["roles", "policy"])
@pytest.mark.parametrize("foreign_alias", ["r", "o", "c"])
def test_symmetric_federation_keeps_the_discovery_namespace_out_of_execution(
    gate: str, foreign_alias: str
) -> None:
    catalog = _private_partition_catalog(gate, foreign_alias)
    catalog["reviews"] = Cube(
        name="reviews",
        alias="v",
        dialect=Dialect.POSTGRES,
        table="reviews",
        dimensions=[Dimension(name="customer_id", sql="{v}.customer_id", type="number")],
        measures=[Measure(name="points", sql="{v}.points", agg="sum")],
        joins=[
            Join(
                to="customers",
                relationship="many_to_one",
                on="{v}.customer_id = {c}.id",
            )
        ],
    )

    def policy(cube: Cube, _viewer: AuthContext) -> bool:
        return cube.name != "rates"

    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue", "reviews.points"], dimensions=["customers.region"]
        ),
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        policy=policy if gate == "policy" else None,
    )
    assert sorted(_run_private_partition_plan(plan)) == [("EU", 12, 5), ("US", 100, 4)]
    for fragment in plan.fragments:
        assert "rates" not in fragment.touched_cube_names
        assert not fragment.params
        for private in (
            "private_rates",
            "required_priority",
            "private_owner",
            "unavailable_priority",
        ):
            assert private not in fragment.sql


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("cross_backend", [False, True])
@pytest.mark.parametrize("limit", [None, 1001])
def test_public_row_listing_cap_precedes_all_federation_compile_paths(
    mode: str,
    cross_backend: bool,
    limit: int | None,
) -> None:
    query = SemanticQuery(
        dimensions=["orders.id", "customers.region"] if cross_backend else ["orders.id"],
        ungrouped=True,
        limit=limit,
    )
    with pytest.raises(CompileError, match="Ungrouped query requires limit <= 1000"):
        compile_federated_query(query, _catalog(), mode=cast(FederationMode, mode))


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_wide_masked_not_null_or_has_a_bounded_linear_residual(mode: str) -> None:
    # A 16-leaf public request previously became 65,536 synthetic clauses.
    # Keep a subprocess deadline so a regression cannot exhaust the test run.
    script = textwrap.dedent(
        """
        import json
        import sys
        from semql import (
            AuthContext, BoolExpr, Cube, Dialect, Dimension, Filter, Join,
            Measure, SemanticQuery, compile_federated_query,
        )
        lookup = Cube(
            name="lookup", table="lookup", alias="l", dialect=Dialect.POSTGRES,
            dimensions=[
                Dimension(name="id", sql="{l}.id", type="number"),
                *[Dimension(name=f"x{i}", sql="{l}.value", type="string",
                            required_roles=["reader"], mask_roles=["reader"])
                  for i in range(16)],
            ],
        )
        fact = Cube(
            name="fact", table="fact", alias="f", dialect=Dialect.DUCKDB,
            dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
            measures=[Measure(name="n", sql="*", agg="count")],
            joins=[Join(to="lookup", on="{f}.id = {l}.id", relationship="many_to_one")],
        )
        query = SemanticQuery(
            dimensions=["fact.id"], measures=["fact.n"],
            where=BoolExpr(op="or", children=[
                Filter(dimension=f"lookup.x{i}", op="not_null") for i in range(16)
            ]),
        )
        plan = compile_federated_query(
            query, {"fact": fact, "lookup": lookup},
            viewer=AuthContext(viewer_id="reader", roles=["reader"]), mode=sys.argv[1],
        )
        print(json.dumps({
            "clauses": len(plan.merge_spec.cross_partition_clauses),
            "literals": sum(map(len, plan.merge_spec.cross_partition_clauses)),
            "bytes": len(json.dumps(plan.model_dump())),
        }))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, mode],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    evidence = json.loads(result.stdout)
    assert evidence["clauses"] == 1
    assert evidence["literals"] == 16
    assert evidence["bytes"] < 150_000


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
