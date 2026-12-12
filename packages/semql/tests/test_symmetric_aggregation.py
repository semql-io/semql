"""Multi-fact symmetric aggregation.

Two or more fact cubes that each carry an additive measure and share a
conformed bridge cube (e.g. ``orders`` and ``reviews`` both joining
``users`` on an identity id) form a "chasm trap": a flat
``orders ⋈ users ⋈ reviews`` join cross-multiplies the rows, so every
COUNT/SUM is inflated by the other fact's matching cardinality.

The compiler answers this fan-safely: each fact is pre-aggregated to the
conformed-dimension grain in its own subquery, the subqueries are FULL
OUTER JOINed on that key, and the bridge cube is joined on
``bridge_key = COALESCE(fact keys)``. Fact-cube filters land inside the
owning subquery; bridge-cube filters land on the outer query.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest
from semql.compile import compile_plan, compile_query, explain_plan
from semql.errors import CompileError
from semql.logical import to_logical_plan
from semql.model import AuthContext, Cube, Dialect, Dimension, DimTypeLiteral, Join, Measure, View
from semql.spec import Filter, PartitionRank, RankOrder, SemanticQuery


def _catalog(dialect: Dialect = Dialect.DUCKDB) -> dict[str, Cube]:
    users = Cube(
        name="users",
        dialect=dialect,
        table="users",
        alias="u",
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{u}.id", type="number"),
            Dimension(name="name", sql="{u}.name", type="string"),
        ],
    )
    orders = Cube(
        name="orders",
        dialect=dialect,
        table="orders",
        alias="o",
        measures=[Measure(name="count", sql="*", agg="count", unit="count")],
        dimensions=[
            Dimension(name="identity_id", sql="{o}.identity_id", type="number"),
            Dimension(name="status", sql="{o}.status", type="string"),
        ],
        joins=[Join(to="users", relationship="many_to_one", on="{o}.identity_id = {u}.id")],
    )
    reviews = Cube(
        name="reviews",
        dialect=dialect,
        table="reviews",
        alias="r",
        measures=[Measure(name="count", sql="*", agg="count", unit="count")],
        dimensions=[Dimension(name="identity_id", sql="{r}.identity_id", type="number")],
        joins=[Join(to="users", relationship="many_to_one", on="{r}.identity_id = {u}.id")],
    )
    return {c.name: c for c in (users, orders, reviews)}


@pytest.mark.parametrize("score", ["orders.count", "orders_count"])
def test_symmetric_ranking_rejects_masked_qualified_and_output_references(score: str) -> None:
    catalog = _catalog()
    orders = catalog["orders"]
    catalog["orders"] = orders.model_copy(
        update={
            "measures": [
                orders.measures[0].model_copy(
                    update={"required_roles": ["analyst"], "mask_roles": ["analyst"]}
                )
            ]
        }
    )
    query = SemanticQuery(
        dimensions=["users.id"],
        measures=["orders.count", "reviews.count"],
        rank=PartitionRank(
            order_by=[RankOrder(field=score, direction="desc")], count=1, ties="include"
        ),
    )
    with pytest.raises(CompileError):
        compile_query(query, catalog, viewer=AuthContext(viewer_id="reader", roles=["analyst"]))


# ---------------------------------------------------------------------------
# Plan detection
# ---------------------------------------------------------------------------


def test_plan_flags_symmetric_for_chasm_query() -> None:
    cat = _catalog()
    plan = explain_plan(
        SemanticQuery(
            measures=["orders.count", "reviews.count"],
            filters=[Filter(dimension="users.name", op="eq", values=["Nikhil"])],
        ),
        cat,
    )
    assert plan.symmetric is not None
    assert {f.cube.name for f in plan.symmetric.facts} == {"orders", "reviews"}
    assert plan.symmetric.bridge.name == "users"


def test_plan_leaves_single_fact_unflagged() -> None:
    cat = _catalog()
    plan = explain_plan(
        SemanticQuery(measures=["orders.count"], dimensions=["users.name"]),
        cat,
    )
    assert plan.symmetric is None


# ---------------------------------------------------------------------------
# Emitted SQL shape
# ---------------------------------------------------------------------------


def test_symmetric_sql_shape() -> None:
    cat = _catalog()
    out = compile_query(
        SemanticQuery(
            measures=["orders.count", "reviews.count"],
            filters=[Filter(dimension="users.name", op="eq", values=["Nikhil"])],
        ),
        cat,
    )
    sql = out.sql
    # Distinct, collision-prefixed output columns — not two identical COUNT(*).
    assert out.columns == ["orders_count", "reviews_count"]
    assert sql.count("COUNT(*)") == 2
    # Joined fan-safely, bridged on the coalesced key.
    assert "FULL OUTER JOIN" in sql
    assert "COALESCE" in sql
    # Bridge filter is on the outer query.
    assert "name" in sql and "Nikhil" in out.params.values()


def test_fact_filter_lands_inside_its_subquery() -> None:
    # orders.status filter must constrain rows *before* the COUNT, i.e. live
    # inside the orders subquery — never on the outer query (which would
    # filter an already-aggregated row).
    cat = _catalog()
    out = compile_query(
        SemanticQuery(
            measures=["orders.count", "reviews.count"],
            filters=[
                Filter(dimension="users.name", op="eq", values=["Nikhil"]),
                Filter(dimension="orders.status", op="eq", values=["shipped"]),
            ],
        ),
        cat,
    )
    sql = out.sql
    # The status predicate appears before the FULL OUTER JOIN — i.e. within
    # the first (orders) subquery, not in the trailing outer WHERE.
    status_pos = sql.index("status")
    join_pos = sql.index("FULL OUTER JOIN")
    assert status_pos < join_pos
    assert "shipped" in out.params.values()


def test_three_facts_chain_full_outer_joins() -> None:
    cat = _catalog()
    payments = Cube(
        name="payments",
        dialect=Dialect.DUCKDB,
        table="payments",
        alias="p",
        measures=[Measure(name="count", sql="*", agg="count", unit="count")],
        dimensions=[Dimension(name="identity_id", sql="{p}.identity_id", type="number")],
        joins=[Join(to="users", relationship="many_to_one", on="{p}.identity_id = {u}.id")],
    )
    cat["payments"] = payments
    out = compile_query(
        SemanticQuery(measures=["orders.count", "reviews.count", "payments.count"]),
        cat,
    )
    assert out.columns == ["orders_count", "reviews_count", "payments_count"]
    assert out.sql.count("FULL OUTER JOIN") == 2


# ---------------------------------------------------------------------------
# End-to-end correctness — the load-bearing test. 3 orders + 5 reviews for
# one user must report (3, 5), NEVER the (15, 15) cross-product.
# ---------------------------------------------------------------------------


def test_symmetric_aggregation_counts_are_not_inflated() -> None:
    duckdb = pytest.importorskip("duckdb")
    cat = _catalog(Dialect.DUCKDB)
    out = compile_query(
        SemanticQuery(
            measures=["orders.count", "reviews.count"],
            filters=[Filter(dimension="users.name", op="eq", values=["Nikhil"])],
        ),
        cat,
    )
    con = duckdb.connect()
    con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
    con.execute("INSERT INTO users VALUES (1, 'Nikhil'), (2, 'Other')")
    con.execute("CREATE TABLE orders(identity_id INTEGER, status VARCHAR)")
    con.execute("INSERT INTO orders VALUES (1,'shipped'),(1,'shipped'),(1,'pending'),(2,'shipped')")
    con.execute("CREATE TABLE reviews(identity_id INTEGER)")
    con.execute("INSERT INTO reviews VALUES (1),(1),(1),(1),(1),(2),(2)")
    rows = con.execute(out.sql, out.params).fetchall()
    # Nikhil (id=1): 3 orders, 5 reviews — not 3*5=15.
    assert rows == [(3, 5)]


def test_symmetric_aggregation_full_outer_keeps_one_sided_identities() -> None:
    # A user with reviews but no orders still appears, with a NULL/absent
    # orders count — the FULL OUTER JOIN preserves both sides.
    duckdb = pytest.importorskip("duckdb")
    cat = _catalog(Dialect.DUCKDB)
    out = compile_query(
        SemanticQuery(measures=["orders.count", "reviews.count"], dimensions=["users.name"]),
        cat,
    )
    con = duckdb.connect()
    con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
    con.execute("INSERT INTO users VALUES (1, 'Nikhil'), (2, 'ReviewerOnly')")
    con.execute("CREATE TABLE orders(identity_id INTEGER, status VARCHAR)")
    con.execute("INSERT INTO orders VALUES (1,'shipped'),(1,'shipped')")
    con.execute("CREATE TABLE reviews(identity_id INTEGER)")
    con.execute("INSERT INTO reviews VALUES (1),(2),(2),(2)")
    assert Counter(con.execute(out.sql, out.params).fetchall()) == Counter(
        [("Nikhil", 2, 1), ("ReviewerOnly", None, 3)]
    )
    con.close()


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("population", ["observed", "filtered", "empty"])
def test_symmetric_requested_grain_uses_independent_fact_bags(
    grouped: bool, population: str
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    catalog["users"] = catalog["users"].model_copy(update={"base_predicate": "{u}.id <> 6"})
    orders = catalog["orders"]
    catalog["orders"] = orders.model_copy(
        update={
            "measures": [
                *orders.measures,
                Measure(name="total", sql="{o}.amount", agg="sum"),
            ]
        }
    )
    filters = []
    if population == "filtered":
        filters = [
            Filter(dimension="orders.status", op="eq", values=["shipped"]),
            Filter(dimension="reviews.identity_id", op="neq", values=[1]),
            Filter(dimension="users.name", op="eq", values=["Shared"]),
        ]
    elif population == "empty":
        filters = [Filter(dimension="users.id", op="eq", values=[4])]
    compiled = compile_query(
        SemanticQuery(
            dimensions=["users.name"] if grouped else [],
            measures=["orders.total", "reviews.count", "orders.count"],
            filters=filters,
        ),
        catalog,
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute(
            "INSERT INTO users VALUES (1,'Shared'),(2,'Shared'),(3,'OnlyReview'),"
            "(4,'Absent'),(5,NULL),(6,'Hidden')"
        )
        con.execute("CREATE TABLE orders(identity_id INTEGER, status VARCHAR, amount INTEGER)")
        con.execute(
            "INSERT INTO orders VALUES (1,'shipped',10),(1,'pending',20),"
            "(2,'shipped',90),(5,'shipped',NULL),(6,'shipped',99),"
            "(99,'shipped',700),(NULL,'shipped',800)"
        )
        con.execute("CREATE TABLE reviews(identity_id INTEGER)")
        con.execute("INSERT INTO reviews VALUES (1),(1),(1),(2),(3),(3),(5),(6),(99),(NULL)")
        actual: Counter[tuple[object, ...]] = Counter(
            con.execute(compiled.sql, compiled.params).fetchall()
        )
    expected: list[tuple[object, ...]]
    if population == "empty":
        expected = [] if grouped else [(None, None, None)]
    elif population == "filtered":
        expected = [("Shared", 100, 1, 2)] if grouped else [(100, 1, 2)]
    else:
        expected = (
            [("Shared", 120, 4, 3), ("OnlyReview", None, 2, None), (None, None, 1, 1)]
            if grouped
            else [(120, 7, 4)]
        )
    assert actual == Counter(expected)
    assert compiled.columns == (
        ["name", "total", "reviews_count", "orders_count"]
        if grouped
        else ["total", "reviews_count", "orders_count"]
    )
    assert [meta.name for meta in compiled.column_meta] == compiled.columns
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("mask", [None, "'REDACTED'", "'7'"])
def test_symmetric_all_masked_outputs_are_final_constants(
    grouped: bool, empty: bool, mask: str | None
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    for name in ("orders", "reviews"):
        cube = catalog[name]
        catalog[name] = cube.model_copy(
            update={
                "measures": [
                    cube.measures[0].model_copy(
                        update={
                            "sql": f"{{{cube.alias}}}.protected_missing_column",
                            "required_roles": ["reader"],
                            "mask_roles": ["reader"],
                            "mask_value": mask,
                        }
                    )
                ]
            }
        )
    query = SemanticQuery(
        dimensions=["users.name"] if grouped else [],
        measures=["orders.count", "reviews.count"],
        aliases={"left_mask": "orders.count", "right_mask": "reviews.count"},
    )
    compiled = compile_query(query, catalog, viewer=AuthContext(viewer_id="v", roles=["reader"]))
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Shared'),(2,'Shared'),(3,'OnlyReview')")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("CREATE TABLE reviews(identity_id INTEGER)")
        if not empty:
            con.execute("INSERT INTO orders VALUES (1),(1),(2)")
            con.execute("INSERT INTO reviews VALUES (1),(3)")
        actual: Counter[tuple[object, ...]] = Counter(
            con.execute(compiled.sql, compiled.params).fetchall()
        )
    value = mask.strip("'") if mask is not None else None
    expected: list[tuple[object, ...]]
    if grouped:
        expected = [] if empty else [("Shared", value, value), ("OnlyReview", value, value)]
    else:
        expected = [(value, value)]
    assert actual == Counter(expected)
    assert [(meta.name, meta.kind, meta.masked) for meta in compiled.column_meta] == (
        ([("name", "dimension", False)] if grouped else [])
        + [("left_mask", "measure", True), ("right_mask", "measure", True)]
    )
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("ranked", [False, True])
def test_canonical_dimension_reference_is_not_shadowed_by_a_synonym(
    symmetric: bool, ranked: bool
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    users = catalog["users"]
    catalog["users"] = users.model_copy(
        update={
            "dimensions": [
                users.dimensions[0],
                users.dimensions[1].model_copy(update={"aliases": ["id"]}),
            ]
        }
    )
    compiled = compile_query(
        SemanticQuery(
            dimensions=["users.id", "users.name"],
            measures=["orders.count", "reviews.count"] if symmetric else ["orders.count"],
            aliases={"identity": "users.id", "label": "users.name"},
            rank=(
                PartitionRank(order_by=[RankOrder(field="users.id", direction="desc")], count=1)
                if ranked
                else None
            ),
            order=[("users.id", "desc")],
            limit=1,
        ),
        catalog,
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Z'),(2,'A')")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("INSERT INTO orders VALUES (1),(2),(2)")
        con.execute("CREATE TABLE reviews(identity_id INTEGER)")
        con.execute("INSERT INTO reviews VALUES (1),(2)")
        assert con.execute(compiled.sql, compiled.params).fetchall() == [
            (2, "A", 2, 1) if symmetric else (2, "A", 2)
        ]
    assert compiled.analysis.result is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    ((ordered_id, _direction),) = compiled.analysis.result.order
    assert nodes[ordered_id].catalog_ref == "users.id"
    if ranked:
        ranking = compiled.analysis.result.ranking
        assert ranking is not None
        ((ranked_id, _direction, _nulls),) = ranking.order
        assert nodes[ranked_id].catalog_ref == "users.id"


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("rank_clause", ["order", "partition"])
def test_ranking_input_synonyms_match_the_selected_output_and_analysis(
    symmetric: bool, rank_clause: str
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    users = catalog["users"]
    catalog["users"] = users.model_copy(
        update={
            "dimensions": [
                users.dimensions[0],
                users.dimensions[1].model_copy(update={"aliases": ["label"]}),
            ]
        }
    )
    compiled = compile_query(
        SemanticQuery(
            dimensions=["users.name"],
            measures=["orders.count", "reviews.count"] if symmetric else ["orders.count"],
            rank=PartitionRank(
                partition_by=["users.label"] if rank_clause == "partition" else [],
                order_by=[
                    RankOrder(
                        field="orders.count" if rank_clause == "partition" else "users.label",
                        direction="desc",
                    )
                ],
                count=1,
            ),
        ),
        catalog,
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'A'),(2,'Z')")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("INSERT INTO orders VALUES (1),(1),(2)")
        con.execute("CREATE TABLE reviews(identity_id INTEGER)")
        con.execute("INSERT INTO reviews VALUES (1),(2),(2),(2)")
        rows: Counter[tuple[object, ...]] = Counter(
            con.execute(compiled.sql, compiled.params).fetchall()
        )
    expected: list[tuple[object, ...]] = [("Z", 1, 3)] if symmetric else [("Z", 1)]
    if rank_clause == "partition":
        expected.append(("A", 2, 1) if symmetric else ("A", 2))
    assert rows == Counter(expected)
    assert compiled.analysis.result is not None
    ranking = compiled.analysis.result.ranking
    assert ranking is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    if rank_clause == "partition":
        assert [nodes[node_id].catalog_ref for node_id in ranking.partition_node_ids] == [
            "users.name"
        ]
    else:
        ((ranked_id, _direction, _nulls),) = ranking.order
        assert nodes[ranked_id].catalog_ref == "users.name"


@pytest.mark.parametrize("symmetric", [False, True])
def test_alias_target_requires_selected_canonical_identity(symmetric: bool) -> None:
    catalog = _catalog()
    catalog["users"] = catalog["users"].model_copy(
        update={"measures": [Measure(name="total", sql="0", agg="sum")]}
    )
    catalog["orders"] = catalog["orders"].model_copy(
        update={"measures": [Measure(name="total", sql="{o}.identity_id", agg="sum")]}
    )
    query = SemanticQuery(
        dimensions=["users.name"],
        measures=["orders.total", "reviews.count"] if symmetric else ["orders.total"],
        aliases={"sales": "users.total"},
        order=[("sales", "desc")],
    )
    with pytest.raises(CompileError, match="not selected"):
        compile_query(query, catalog)


@pytest.mark.parametrize("empty", [False, True])
def test_literal_bridge_dimension_is_a_group_not_a_select_ordinal(empty: bool) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    catalog["users"] = catalog["users"].model_copy(
        update={"dimensions": [Dimension(name="zero", sql="0", type="number")]}
    )
    compiled = compile_query(
        SemanticQuery(
            dimensions=["users.zero"],
            measures=["orders.count", "reviews.count"],
            aliases={"bucket": "users.zero"},
        ),
        catalog,
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER)")
        con.execute("INSERT INTO users VALUES (1),(2)")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("CREATE TABLE reviews(identity_id INTEGER)")
        if not empty:
            con.execute("INSERT INTO orders VALUES (1),(1),(2)")
            con.execute("INSERT INTO reviews VALUES (1),(2),(2),(2)")
        assert con.execute(compiled.sql, compiled.params).fetchall() == (
            [] if empty else [(0, 3, 4)]
        )
    assert compiled.columns == ["bucket", "orders_count", "reviews_count"]
    assert [meta.name for meta in compiled.column_meta] == compiled.columns
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("mode", ["rows", "ordinary", "symmetric"])
@pytest.mark.parametrize("mask", [None, "'HIDDEN'"])
def test_masked_view_synonym_order_uses_the_projected_mask(
    entrypoint: str, mode: str, mask: str | None
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    users = catalog["users"]
    catalog["users"] = users.model_copy(
        update={
            "dimensions": [
                users.dimensions[0],
                users.dimensions[1].model_copy(
                    update={
                        "aliases": ["label"],
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": mask,
                    }
                ),
            ]
        }
    )
    views = {"public": View(name="public", fields={"safe_name": "users.name"})}
    query = SemanticQuery(
        dimensions=["users.id", "public.safe_name"],
        measures=(
            []
            if mode == "rows"
            else ["orders.count", "reviews.count"]
            if mode == "symmetric"
            else ["orders.count"]
        ),
        ungrouped=mode == "rows",
        aliases={"presentation": "public.safe_name"},
        order=[("users.label", "asc"), ("users.id", "asc")],
        limit=1,
    )
    viewer = AuthContext(viewer_id="masked-view-reader", roles=["reader"])
    if entrypoint == "plan":
        plan = to_logical_plan(query, catalog, views=views)
        view_column = next(col for col in plan.project.columns if col.input_ref is not None)
        assert (view_column.cube.name, view_column.field_name, view_column.input_ref) == (
            "users",
            "name",
            "public.safe_name",
        )
        assert view_column.field is not None and view_column.field.name == "name"
        # Plan compilation must restore this declaration's mask, not the
        # security policy of a same-named local output.
        plan = replace(
            plan,
            project=replace(
                plan.project,
                columns=[
                    replace(
                        col,
                        field=col.field.model_copy(
                            update={"required_roles": [], "mask_roles": [], "mask_value": None}
                        ),
                    )
                    if col.input_ref is not None and col.field is not None
                    else col
                    for col in plan.project.columns
                ],
            ),
        )
        compiled = compile_plan(plan, catalog, views=views, viewer=viewer)
    else:
        compiled = compile_query(query, catalog, views=views, viewer=viewer)
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Z'),(2,'A')")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("INSERT INTO orders VALUES (1),(2),(2)")
        con.execute("CREATE TABLE reviews(identity_id INTEGER)")
        con.execute("INSERT INTO reviews VALUES (1),(2)")
        value = mask.strip("'") if mask is not None else None
        expected = (
            (1, value)
            if mode == "rows"
            else (1, value, 1, 1)
            if mode == "symmetric"
            else (1, value, 1)
        )
        assert con.execute(compiled.sql, compiled.params).fetchall() == [expected]
    assert compiled.columns[:2] == ["id", "presentation"]
    assert [(meta.name, meta.masked) for meta in compiled.column_meta[:2]] == [
        ("id", False),
        ("presentation", True),
    ]
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert [nodes[output.node_id].catalog_ref for output in compiled.analysis.outputs[:2]] == [
        "users.id",
        "users.name",
    ]


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("score", ["users.name", "users.label", "public.safe_name"])
def test_view_rank_uses_declaration_identity_and_preserves_its_mask(
    entrypoint: str, symmetric: bool, masked: bool, score: str
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    users = catalog["users"]
    catalog["users"] = users.model_copy(
        update={
            "dimensions": [
                users.dimensions[0],
                users.dimensions[1].model_copy(
                    update={
                        "aliases": ["label"],
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"] if masked else [],
                    }
                ),
            ]
        }
    )
    views = {"public": View(name="public", fields={"safe_name": "users.name"})}
    query = SemanticQuery(
        dimensions=["users.id", "public.safe_name"],
        measures=["orders.count", "reviews.count"] if symmetric else ["orders.count"],
        rank=PartitionRank(
            order_by=[RankOrder(field=score, direction="desc")], count=1, ties="include"
        ),
    )
    viewer = AuthContext(viewer_id="view-rank-reader", roles=["reader"])
    plan = to_logical_plan(query, catalog, views=views)
    if masked:
        with pytest.raises(CompileError, match="masked"):
            if entrypoint == "plan":
                compile_plan(plan, catalog, views=views, viewer=viewer)
            else:
                compile_query(query, catalog, views=views, viewer=viewer)
        return
    compiled = (
        compile_plan(plan, catalog, views=views, viewer=viewer)
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, viewer=viewer)
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Z'),(2,'A')")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("INSERT INTO orders VALUES (1),(2),(2)")
        con.execute("CREATE TABLE reviews(identity_id INTEGER)")
        con.execute("INSERT INTO reviews VALUES (1),(2)")
        assert con.execute(compiled.sql, compiled.params).fetchall() == [
            (1, "Z", 1, 1) if symmetric else (1, "Z", 1)
        ]
    assert compiled.analysis.result is not None
    ranking = compiled.analysis.result.ranking
    assert ranking is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    ((ranked_id, _direction, _nulls),) = ranking.order
    assert nodes[ranked_id].catalog_ref == "users.name"
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("target", ["users.name", "users.id", "public.name"])
def test_view_alias_targets_the_underlying_selected_declaration(
    entrypoint: str, symmetric: bool, target: str
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    views = {"public": View(name="public", fields={"name": "users.id"})}
    query = SemanticQuery(
        dimensions=["public.name"],
        measures=["orders.count", "reviews.count"] if symmetric else ["orders.count"],
        aliases={"early_sort": target, "sort_key": target},
        order=[("early_sort", "asc")],
    )
    plan = to_logical_plan(query, catalog, views=views)
    if target == "users.name":
        with pytest.raises(CompileError, match="not selected"):
            if entrypoint == "plan":
                compile_plan(plan, catalog, views=views)
            else:
                compile_query(query, catalog, views=views)
        return
    compiled = (
        compile_plan(plan, catalog, views=views)
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views)
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Z'),(2,'A')")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("INSERT INTO orders VALUES (1),(2),(2)")
        con.execute("CREATE TABLE reviews(identity_id INTEGER)")
        con.execute("INSERT INTO reviews VALUES (1),(2)")
        assert con.execute(compiled.sql, compiled.params).fetchall() == (
            [(1, 1, 1), (2, 2, 1)] if symmetric else [(1, 1), (2, 2)]
        )
    assert compiled.columns[0] == "sort_key"
    assert compiled.column_meta[0].kind == "dimension"
    assert compiled.column_meta[0].storage_type == "number"
    assert compiled.analysis.result is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert nodes[compiled.analysis.outputs[0].node_id].catalog_ref == "users.id"
    ((ordered_id, _direction),) = compiled.analysis.result.order
    assert nodes[ordered_id].catalog_ref == "users.id"
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns


def test_view_plan_restores_authorization_from_the_declaration_not_its_local_name() -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    users = catalog["users"]
    catalog["users"] = users.model_copy(
        update={
            "dimensions": [
                users.dimensions[0],
                users.dimensions[1].model_copy(
                    update={"required_roles": ["reader"], "mask_roles": ["reader"]}
                ),
            ]
        }
    )
    # The presentation label is the name of a different, public declaration.
    views = {"public": View(name="public", fields={"id": "users.name"})}
    query = SemanticQuery(dimensions=["public.id"], ungrouped=True, limit=1)
    plan = to_logical_plan(query, catalog, views=views)
    column = plan.project.columns[0]
    assert column.field is not None
    plan = replace(
        plan,
        project=replace(
            plan.project,
            columns=[
                replace(
                    column,
                    field=column.field.model_copy(
                        update={"required_roles": [], "mask_roles": [], "mask_value": None}
                    ),
                )
            ],
        ),
    )
    with pytest.raises(CompileError):
        compile_plan(
            plan, catalog, views=views, viewer=AuthContext(viewer_id="unauthorized", roles=[])
        )
    compiled = compile_plan(
        plan, catalog, views=views, viewer=AuthContext(viewer_id="reader", roles=["reader"])
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Z'),(2,'A')")
        assert con.execute(compiled.sql, compiled.params).fetchall() == [(None,)]
    assert compiled.columns == ["id"]
    assert compiled.column_meta[0].masked
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert nodes[compiled.analysis.outputs[0].node_id].catalog_ref == "users.name"


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("having_alias", [False, True])
def test_having_view_alias_binds_its_selected_sum_not_a_same_named_count(
    entrypoint: str, having_alias: bool
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    catalog["orders"] = catalog["orders"].model_copy(
        update={
            "measures": [
                Measure(name="amount", sql="{o}.amount", agg="sum"),
                Measure(name="n", sql="*", agg="count"),
            ]
        }
    )
    views = {"public": View(name="public", fields={"n": "orders.amount"})}
    query = SemanticQuery(
        dimensions=["users.name"],
        measures=["orders.amount", "orders.n"],
        aliases={"early_sales": "orders.amount", "sales": "public.n"},
        having=[Filter(dimension="sales", op="gt", values=[10])],
    )
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog, views=views),
            catalog,
            views=views,
            having_alias=having_alias,
        )
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, having_alias=having_alias)
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Shared'),(2,'Shared')")
        con.execute("CREATE TABLE orders(identity_id INTEGER, amount INTEGER)")
        con.execute("INSERT INTO orders VALUES (1,10),(1,20),(1,30),(2,90)")
        assert con.execute(compiled.sql, compiled.params).fetchall() == [("Shared", 150, 4)]
    assert compiled.columns == ["name", "sales", "n"]
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns
    assert compiled.analysis.result is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    (predicate_id,) = compiled.analysis.result.predicate_ids
    assert nodes[predicate_id].catalog_ref == "orders.amount"


def test_having_does_not_reinterpret_a_dimension_alias_as_a_measure() -> None:
    catalog = _catalog()
    catalog["orders"] = catalog["orders"].model_copy(
        update={"measures": [Measure(name="amount", sql="{o}.identity_id", agg="sum")]}
    )
    query = SemanticQuery(
        dimensions=["users.name"],
        measures=["orders.amount"],
        aliases={"orders.amount": "users.name"},
        having=[Filter(dimension="orders.amount", op="gt", values=[10])],
    )
    with pytest.raises(CompileError, match="not a measure"):
        compile_query(query, catalog)


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
def test_view_having_alias_does_not_enable_unsupported_multi_fact_having(entrypoint: str) -> None:
    catalog = _catalog()
    catalog["orders"] = catalog["orders"].model_copy(
        update={"measures": [Measure(name="amount", sql="{o}.identity_id", agg="sum")]}
    )
    views = {"public": View(name="public", fields={"n": "orders.amount"})}
    query = SemanticQuery(
        dimensions=["users.name"],
        measures=["orders.amount", "reviews.count"],
        aliases={"sales": "public.n"},
        having=[Filter(dimension="sales", op="gt", values=[10])],
    )
    with pytest.raises(CompileError):
        if entrypoint == "plan":
            compile_plan(to_logical_plan(query, catalog, views=views), catalog, views=views)
        else:
            compile_query(query, catalog, views=views)


@pytest.mark.parametrize("change", ["retarget", "missing", "malformed"])
def test_stored_view_projection_requires_the_same_canonical_declaration(change: str) -> None:
    catalog = _catalog()
    users = catalog["users"]
    catalog["users"] = users.model_copy(
        update={
            "dimensions": [
                users.dimensions[0],
                users.dimensions[1].model_copy(
                    update={"required_roles": ["reader"], "mask_roles": ["reader"]}
                ),
            ]
        }
    )
    views = {"public": View(name="public", fields={"safe_name": "users.name"})}
    query = SemanticQuery(
        dimensions=["users.id", "public.safe_name"],
        ungrouped=True,
        order=[("users.name", "asc"), ("users.id", "asc")],
        limit=1,
    )
    plan = to_logical_plan(query, catalog, views=views)
    if change == "retarget":
        views = {"public": View(name="public", fields={"safe_name": "users.id"})}
    elif change == "missing":
        views = {"public": View(name="public", fields={"other": "users.name"})}
    else:
        plan = replace(
            plan,
            project=replace(
                plan.project,
                columns=[
                    replace(col, input_ref="safe_name") if col.input_ref else col
                    for col in plan.project.columns
                ],
            ),
        )
    with pytest.raises(CompileError, match="Recompile"):
        compile_plan(
            plan,
            catalog,
            views=views,
            viewer=AuthContext(viewer_id="stale-reader", roles=["reader"]),
        )


def test_view_plan_identity_check_preserves_same_declaration_physical_rewrites() -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    users = catalog["users"]
    catalog["users"] = users.model_copy(
        update={
            "dimensions": [
                users.dimensions[0],
                users.dimensions[1].model_copy(update={"aliases": ["label"]}),
            ]
        }
    )
    original_views = {"public": View(name="public", fields={"safe_name": "users.name"})}
    current_views = {"public": View(name="public", fields={"safe_name": "users.label"})}
    query = SemanticQuery(
        dimensions=["users.id", "public.safe_name"],
        ungrouped=True,
        order=[("users.name", "asc"), ("users.id", "asc")],
        limit=1,
    )
    plan = to_logical_plan(query, catalog, views=original_views)
    plan = replace(
        plan,
        scans=[
            replace(scan, cube=scan.cube.model_copy(update={"table": "physical_users"}))
            for scan in plan.scans
        ],
        project=replace(
            plan.project,
            columns=[
                replace(col, field=col.field.model_copy(update={"sql": "LOWER({u}.name)"}))
                if col.input_ref and col.field is not None
                else col
                for col in plan.project.columns
            ],
        ),
    )
    compiled = compile_plan(plan, catalog, views=current_views)
    with duckdb.connect() as con:
        con.execute("CREATE TABLE physical_users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO physical_users VALUES (1,'Z'),(2,'A')")
        assert con.execute(compiled.sql, compiled.params).fetchall() == [(2, "a")]


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("score", ["amount", "orders.amount", "sales"])
def test_symmetric_rank_hands_actual_alias_coordinates_to_analysis(
    entrypoint: str, score: str
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    catalog["orders"] = catalog["orders"].model_copy(
        update={"measures": [Measure(name="amount", sql="{o}.amount", agg="sum")]}
    )
    query = SemanticQuery(
        dimensions=["users.name"],
        measures=["orders.amount", "reviews.count"],
        aliases={"area": "users.name", "sales": "orders.amount"},
        rank=PartitionRank(order_by=[RankOrder(field=score, direction="desc")], count=1),
    )
    compiled = (
        compile_plan(to_logical_plan(query, catalog), catalog)
        if entrypoint == "plan"
        else compile_query(query, catalog)
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Shared'),(2,'Other')")
        con.execute("CREATE TABLE orders(identity_id INTEGER, amount INTEGER)")
        con.execute("INSERT INTO orders VALUES (1,10),(1,20),(2,90)")
        con.execute("CREATE TABLE reviews(identity_id INTEGER)")
        con.execute("INSERT INTO reviews VALUES (1),(2)")
        assert con.execute(compiled.sql, compiled.params).fetchall() == [("Other", 90, 1)]
    assert compiled.columns == ["area", "sales", "count"]
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns
    assert compiled.analysis.result is not None and compiled.analysis.result.ranking is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    ((ranked_id, _direction, _nulls),) = compiled.analysis.result.ranking.order
    assert nodes[ranked_id].catalog_ref == "orders.amount"


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("mode", ["rows", "ordinary", "symmetric"])
def test_alias_only_view_target_keeps_duplicate_aliases_on_the_final_coordinate(
    entrypoint: str, mode: str
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    views = {"public": View(name="public", fields={"name": "users.id"})}
    query = SemanticQuery(
        dimensions=["users.id"],
        measures=(
            []
            if mode == "rows"
            else ["orders.count", "reviews.count"]
            if mode == "symmetric"
            else ["orders.count"]
        ),
        ungrouped=mode == "rows",
        aliases={"early": "users.id", "final": "public.name"},
        order=[("final", "desc")],
        limit=10,
    )
    compiled = (
        compile_plan(to_logical_plan(query, catalog, views=views), catalog, views=views)
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views)
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'A'),(2,'B')")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("INSERT INTO orders VALUES (1),(2),(2)")
        con.execute("CREATE TABLE reviews(identity_id INTEGER)")
        con.execute("INSERT INTO reviews VALUES (1),(2)")
        expected = (
            [(2,), (1,)]
            if mode == "rows"
            else [(2, 2, 1), (1, 1, 1)]
            if mode == "symmetric"
            else [(2, 2), (1, 1)]
        )
        assert con.execute(compiled.sql, compiled.params).fetchall() == expected
    assert compiled.columns[0] == "final"
    assert compiled.column_meta[0].name == "final"
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns
    assert compiled.analysis.result is not None
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    ((ordered_id, _direction),) = compiled.analysis.result.order
    assert nodes[ordered_id].catalog_ref == "users.id"


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("masked", [False, True])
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
def test_ordinary_view_constant_grouping_preserves_empty_and_masked_groups(
    entrypoint: str,
    empty: bool,
    masked: bool,
    sql: str,
    dim_type: DimTypeLiteral,
    value: object,
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    catalog["users"] = catalog["users"].model_copy(
        update={
            "dimensions": [
                Dimension(
                    name="bucket",
                    sql=sql,
                    type=dim_type,
                    required_roles=["reader"],
                    mask_roles=["reader"] if masked else [],
                )
            ]
        }
    )
    views = {"public": View(name="public", fields={"bucket": "users.bucket"})}
    query = SemanticQuery(dimensions=["public.bucket"], measures=["orders.count"])
    viewer = AuthContext(viewer_id="constant-reader", roles=["reader"])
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
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER)")
        con.execute("INSERT INTO users VALUES (1),(2)")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        if not empty:
            con.execute("INSERT INTO orders VALUES (1),(1),(2)")
        assert con.execute(compiled.sql, compiled.params).fetchall() == (
            [] if empty else [(None if masked else value, 3)]
        )


def test_positional_grouping_does_not_collapse_a_masked_nonliteral_view_dimension() -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    catalog["users"] = catalog["users"].model_copy(
        update={
            "dimensions": [
                Dimension(
                    name="group",
                    sql="UPPER({u}.name)",
                    type="string",
                    required_roles=["reader"],
                    mask_roles=["reader"],
                )
            ]
        }
    )
    views = {"public": View(name="public", fields={"safe_group": "users.group"})}
    compiled = compile_query(
        SemanticQuery(dimensions=["public.safe_group"], measures=["orders.count"]),
        catalog,
        views=views,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'A'),(2,'B')")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("INSERT INTO orders VALUES (1),(2),(2)")
        actual: Counter[tuple[object, ...]] = Counter(
            con.execute(compiled.sql, compiled.params).fetchall()
        )
    assert actual == Counter([(None, 1), (None, 2)])


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("target", ["count", "orders.", "public.", ".count", "orders.count.extra"])
@pytest.mark.parametrize("with_views", [False, True])
def test_malformed_alias_target_keeps_the_public_compile_error_contract(
    entrypoint: str, target: str, with_views: bool
) -> None:
    catalog = _catalog()
    views = {"public": View(name="public", fields={"amount": "orders.count"})} if with_views else {}
    query = SemanticQuery(measures=["orders.count"], aliases={"sales": target})
    with pytest.raises(CompileError, match="aliases.*sales"):
        if entrypoint == "plan":
            compile_plan(to_logical_plan(query, catalog, views=views), catalog, views=views)
        else:
            compile_query(query, catalog, views=views)


@pytest.mark.parametrize("entrypoint", ["query", "plan"])
@pytest.mark.parametrize("having_alias", [False, True])
@pytest.mark.parametrize(
    "reference",
    ["orders.amount", "public.turnover", "turnover", "sales", "chain-sum", "chain-count"],
)
def test_having_analysis_uses_the_emitted_aggregate_binding(
    entrypoint: str, having_alias: bool, reference: str
) -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    catalog["orders"] = catalog["orders"].model_copy(
        update={
            "measures": [
                Measure(name="amount", sql="{o}.amount", agg="sum"),
                Measure(name="n", sql="*", agg="count"),
            ]
        }
    )
    views = {"public": View(name="public", fields={"turnover": "orders.amount"})}
    chained = reference.startswith("chain-")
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
    )
    compiled = (
        compile_plan(
            to_logical_plan(query, catalog, views=views),
            catalog,
            views=views,
            having_alias=having_alias,
        )
        if entrypoint == "plan"
        else compile_query(query, catalog, views=views, having_alias=having_alias)
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE orders(identity_id INTEGER, amount INTEGER)")
        con.execute("INSERT INTO orders VALUES (1,10),(1,20),(2,3)")
        assert con.execute(compiled.sql, compiled.params).fetchall() == [(33, 3)]
    nodes = {node.node_id: node for node in compiled.analysis.nodes}
    assert compiled.analysis.result is not None
    (predicate_id,) = compiled.analysis.result.predicate_ids
    predicate = nodes[predicate_id]
    expected_ref = "orders.n" if reference == "chain-count" else "orders.amount"
    assert predicate.catalog_ref == expected_ref
    assert nodes[predicate.operand_ids[0]].catalog_ref == expected_ref
    assert [output.sql_alias for output in compiled.analysis.outputs] == compiled.columns


def test_changed_view_spelling_cannot_change_a_plan_output_coordinate() -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    users = catalog["users"]
    catalog["users"] = users.model_copy(
        update={
            "dimensions": [
                users.dimensions[0],
                users.dimensions[1].model_copy(
                    update={"required_roles": ["reader"], "mask_roles": ["reader"]}
                ),
            ]
        }
    )
    views = {
        "public": View(name="public", fields={"safe_name": "users.name", "name": "users.name"})
    }
    query = SemanticQuery(
        dimensions=["users.id", "public.safe_name"],
        ungrouped=True,
        order=[("users.name", "asc"), ("users.id", "asc")],
        limit=1,
    )
    viewer = AuthContext(viewer_id="coordinate-reader", roles=["reader"])
    plan = to_logical_plan(query, catalog, views=views)
    control = compile_plan(plan, catalog, views=views, viewer=viewer)
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Z'),(2,'A')")
        assert con.execute(control.sql, control.params).fetchall() == [(1, None)]
    assert control.columns == ["id", "safe_name"]
    assert [(meta.name, meta.masked) for meta in control.column_meta] == [
        ("id", False),
        ("safe_name", True),
    ]
    assert [output.sql_alias for output in control.analysis.outputs] == control.columns
    altered = replace(
        plan,
        project=replace(
            plan.project,
            columns=[
                replace(col, input_ref="public.name") if col.input_ref else col
                for col in plan.project.columns
            ],
        ),
    )
    with pytest.raises(CompileError, match="output coordinate.*Recompile"):
        compile_plan(altered, catalog, views=views, viewer=viewer)


def test_plan_grouping_cannot_retarget_the_restored_projection_declaration() -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    users = catalog["users"]
    catalog["users"] = users.model_copy(
        update={
            "dimensions": [
                users.dimensions[0],
                users.dimensions[1].model_copy(
                    update={"required_roles": ["reader"], "mask_roles": ["reader"]}
                ),
            ]
        }
    )
    views = {"public": View(name="public", fields={"name": "users.id"})}
    query = SemanticQuery(dimensions=["users.name"], measures=["orders.count"])
    viewer = AuthContext(viewer_id="group-reader", roles=["reader"])
    plan = to_logical_plan(query, catalog, views=views)
    # Physical expressions may change without changing declaration identity.
    plan = replace(
        plan,
        project=replace(
            plan.project,
            columns=[
                replace(col, field=col.field.model_copy(update={"sql": "LOWER({u}.name)"}))
                if col.kind == "dimension" and col.field is not None
                else col
                for col in plan.project.columns
            ],
        ),
    )
    control = compile_plan(plan, catalog, views=views, viewer=viewer)
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Z'),(2,'A')")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("INSERT INTO orders VALUES (1),(2),(2)")
        assert Counter(con.execute(control.sql, control.params).fetchall()) == Counter(
            [(None, 1), (None, 2)]
        )
    assert control.column_meta[0].masked
    assert plan.aggregate is not None
    altered = replace(plan, aggregate=replace(plan.aggregate, group_by=["public.name"]))
    with pytest.raises(CompileError, match="Aggregate grouping declarations.*Project"):
        compile_plan(altered, catalog, views=views, viewer=viewer)


def test_view_projection_identity_does_not_use_clause_alias_precedence() -> None:
    duckdb = pytest.importorskip("duckdb")
    catalog = _catalog()
    users = catalog["users"]
    catalog["users"] = users.model_copy(
        update={
            "dimensions": [
                users.dimensions[0],
                users.dimensions[1].model_copy(
                    update={"required_roles": ["reader"], "mask_roles": ["reader"]}
                ),
            ]
        }
    )
    views = {"public": View(name="public", fields={"safe_name": "users.name"})}
    query = SemanticQuery(
        dimensions=["public.safe_name"],
        measures=["orders.count"],
        aliases={"public.safe_name": "orders.count"},
        order=[("public.safe_name", "desc")],
    )
    viewer = AuthContext(viewer_id="alias-reader", roles=["reader"])
    direct = compile_query(query, catalog, views=views, viewer=viewer)
    restored = compile_plan(
        to_logical_plan(query, catalog, views=views), catalog, views=views, viewer=viewer
    )
    with duckdb.connect() as con:
        con.execute("CREATE TABLE users(id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO users VALUES (1,'Z'),(2,'A')")
        con.execute("CREATE TABLE orders(identity_id INTEGER)")
        con.execute("INSERT INTO orders VALUES (1),(2),(2)")
        for compiled in (direct, restored):
            assert con.execute(compiled.sql, compiled.params).fetchall() == [(None, 2), (None, 1)]
    assert restored.columns == direct.columns == ["safe_name", "public.safe_name"]
    assert restored.column_meta == direct.column_meta
    assert restored.analysis == direct.analysis
    assert direct.column_meta[0].masked and not direct.column_meta[1].masked
    assert direct.analysis.result is not None
    nodes = {node.node_id: node for node in direct.analysis.nodes}
    ((ordered_id, direction),) = direct.analysis.result.order
    assert nodes[ordered_id].catalog_ref == "orders.count" and direction == "desc"


# ---------------------------------------------------------------------------
# Refusals — shapes the symmetric path doesn't handle stay refused, never
# silently emit a cross-product.
# ---------------------------------------------------------------------------


def test_non_additive_measure_in_chasm_is_not_symmetric() -> None:
    # An avg measure isn't handled by symmetric aggregation; the plan must
    # not flag it (it falls back to the non-symmetric path).
    cat = _catalog()
    cat["orders"] = cat["orders"].model_copy(
        update={
            "measures": [
                Measure(name="count", sql="*", agg="count", unit="count"),
                Measure(name="avg_id", sql="{o}.identity_id", agg="avg", unit="count"),
            ]
        }
    )
    plan = explain_plan(
        SemanticQuery(measures=["orders.avg_id", "reviews.count"]),
        cat,
    )
    assert plan.symmetric is None


def test_fact_dimension_in_chasm_refuses() -> None:
    # A dimension on a fact cube (not the bridge) is out of scope for v1
    # symmetric aggregation, so the chasm guard refuses rather than emit.
    cat = _catalog()
    with pytest.raises(CompileError):
        compile_query(
            SemanticQuery(
                measures=["orders.count", "reviews.count"],
                dimensions=["orders.status"],
            ),
            cat,
        )
