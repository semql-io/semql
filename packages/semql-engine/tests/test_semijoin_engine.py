"""Cross-backend semi-join, end-to-end.

The user case: "active time per employee, but only for employees in the Sales
department." ``active_secs`` lives on one backend (BigQuery here), the
``employees`` directory on another (Postgres). Instead of joining across the
boundary, the Sales employee ids are read from Postgres and shipped to
BigQuery as a literal ``IN`` list.

Two in-memory DuckDBs stand in for the two backends, exactly as
``test_engine.py`` / ``test_cross_backend_symmetric.py`` do.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Literal

import duckdb
import pytest
from semql import (
    AuthContext,
    BoolExpr,
    Cube,
    Dialect,
    Dimension,
    Filter,
    Join,
    Measure,
    ScopePredicate,
    SemanticQuery,
    SemiJoin,
    compile_semi_join_query,
)
from semql_engine import (
    AdapterResult,
    DuckDBAdapter,
    Engine,
    ExecutionContractError,
    run_semi_join,
)


class _DialectTranslatingAdapter:
    """Rewrites Postgres ``%(name)s`` / BigQuery ``@name`` placeholders to
    DuckDB ``$name`` so one in-memory DuckDB stands in for each backend."""

    def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
        self._inner = DuckDBAdapter(connection)

    def execute(self, sql: str, params: Mapping[str, Any]) -> AdapterResult:
        sql = re.sub(r"%\((\w+)\)s", r"$\1", sql)
        sql = re.sub(r"@(\w+)", r"$\1", sql)
        return self._inner.execute(sql, params)


def _activity_cube() -> Cube:
    return Cube(
        name="activity",
        dialect=Dialect.BIGQUERY,
        table="activity",
        alias="a",
        primary_key="id",
        measures=[Measure(name="active_secs", sql="{a}.secs", agg="sum", unit="duration")],
        dimensions=[
            Dimension(name="id", sql="{a}.id", type="number"),
            Dimension(
                name="employee_id", sql="{a}.employee_id", type="number", foreign_key="employees"
            ),
        ],
        joins=[Join(to="employees", relationship="many_to_one", on="{a}.employee_id = {e}.id")],
    )


def _employees_cube() -> Cube:
    return Cube(
        name="employees",
        dialect=Dialect.POSTGRES,
        table="employees",
        alias="e",
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{e}.id", type="number"),
            Dimension(name="dept", sql="{e}.dept", type="string"),
        ],
    )


@pytest.fixture()
def pg_con() -> duckdb.DuckDBPyConnection:
    """Postgres stand-in: the employees directory."""
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE employees (id INTEGER, dept TEXT)")
    # Ana + Cay in Sales; Bob in Ops.
    con.execute("INSERT INTO employees VALUES (1, 'Sales'), (2, 'Ops'), (3, 'Sales')")
    return con


@pytest.fixture()
def bq_con() -> duckdb.DuckDBPyConnection:
    """BigQuery stand-in: the activity fact."""
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE activity (id INTEGER, employee_id INTEGER, secs DOUBLE)")
    # Ana(1)=100+200=300, Bob(2)=50, Cay(3)=5.
    con.execute(
        "INSERT INTO activity VALUES (1, 1, 100.0), (2, 1, 200.0), (3, 2, 50.0), (4, 3, 5.0)"
    )
    return con


def _engine(pg: duckdb.DuckDBPyConnection, bq: duckdb.DuckDBPyConnection) -> Engine:
    engine = Engine()
    engine.register(Dialect.POSTGRES, _DialectTranslatingAdapter(pg))
    engine.register(Dialect.BIGQUERY, _DialectTranslatingAdapter(bq))
    return engine


def _catalog() -> dict[str, Cube]:
    return {c.name: c for c in (_activity_cube(), _employees_cube())}


def _semi_join_query(op: str = "in") -> SemanticQuery:
    return SemanticQuery(
        measures=["activity.active_secs"],
        dimensions=["activity.employee_id"],
        semi_joins=[
            SemiJoin(
                dimension="activity.employee_id",
                op=op,  # type: ignore[arg-type]
                select="employees.id",
                source=SemanticQuery(
                    dimensions=["employees.id"],
                    filters=[Filter(dimension="employees.dept", op="eq", values=["Sales"])],
                ),
            )
        ],
    )


@pytest.mark.parametrize("stale", ["wrapper", "inner", "later_inner"])
@pytest.mark.parametrize("legacy_version", [3, 4])
def test_stale_semi_join_artifacts_refuse_before_any_inner_io(
    stale: str, legacy_version: int
) -> None:
    plan = compile_semi_join_query(_semi_join_query(), _catalog())
    if stale == "wrapper":
        plan = replace(plan, version=99)
    elif stale == "inner":
        plan = replace(plan, inner_plans=(replace(plan.inner_plans[0], version=legacy_version),))
    else:
        plan = replace(
            plan,
            inner_plans=(
                plan.inner_plans[0],
                replace(plan.inner_plans[0], version=legacy_version),
            ),
            bindings=(plan.bindings[0], plan.bindings[0]),
        )
    # No adapters: a premature first-stage execution would fail differently,
    # including when an empty first IN could otherwise hide a stale later plan.
    with pytest.raises(ExecutionContractError) as error:
        run_semi_join(plan, Engine())
    assert error.value.reason == "artifact_version_unsupported"


@pytest.mark.parametrize("stale_inner_index", [0, 1])
@pytest.mark.parametrize("fragment_version", [0, 1, 99])
def test_stale_compiled_fragment_in_any_inner_refuses_before_all_staged_io(
    stale_inner_index: int, fragment_version: int
) -> None:
    cube = Cube(
        name="rows",
        table="rows",
        alias="r",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="id", sql="{r}.id", type="number")],
    )
    query = SemanticQuery(
        dimensions=["rows.id"],
        semi_joins=[
            SemiJoin(
                dimension="rows.id",
                select="rows.id",
                source=SemanticQuery(dimensions=["rows.id"]),
            )
        ],
    )
    plan = compile_semi_join_query(query, {cube.name: cube})
    current = plan.inner_plans[0]
    stale = replace(current, fragments=[replace(current.fragments[0], version=fragment_version)])
    plan = replace(
        plan,
        inner_plans=(stale, current) if stale_inner_index == 0 else (current, stale),
        bindings=(plan.bindings[0], plan.bindings[0]),
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE rows(id INTEGER)")
        connection.execute("INSERT INTO rows VALUES (1)")

        class CountingAdapter:
            def __init__(self) -> None:
                self.calls = 0
                self.inner = DuckDBAdapter(connection)

            def execute(self, sql: str, params: Mapping[str, Any]) -> AdapterResult:
                self.calls += 1
                return self.inner.execute(sql, params)

        adapter = CountingAdapter()
        with pytest.raises(ExecutionContractError) as error:
            run_semi_join(plan, Engine(adapters={Dialect.DUCKDB: adapter}))
        assert error.value.reason == "artifact_version_unsupported"
        assert adapter.calls == 0


def test_semi_join_restricts_outer_to_inner_value_list(
    pg_con: duckdb.DuckDBPyConnection, bq_con: duckdb.DuckDBPyConnection
) -> None:
    """Only Sales employees (1, 3) survive; Bob (2) is excluded."""
    plan = compile_semi_join_query(_semi_join_query(), _catalog())
    result = run_semi_join(plan, _engine(pg_con, bq_con))
    assert result.columns == ["employee_id", "active_secs"]
    rows = {r[0]: r[1] for r in result.rows}
    assert rows == {1: 300.0, 3: 5.0}  # no employee 2 (Ops)


def test_semi_join_not_in_excludes_inner_value_list(
    pg_con: duckdb.DuckDBPyConnection, bq_con: duckdb.DuckDBPyConnection
) -> None:
    """not_in Sales -> only the Ops employee (2) survives."""
    plan = compile_semi_join_query(_semi_join_query(op="not_in"), _catalog())
    result = run_semi_join(plan, _engine(pg_con, bq_con))
    rows = {r[0]: r[1] for r in result.rows}
    assert rows == {2: 50.0}


def test_semi_join_empty_in_has_no_groups(
    pg_con: duckdb.DuckDBPyConnection, bq_con: duckdb.DuckDBPyConnection
) -> None:
    """No employee matches the inner filter, so there are no employee groups."""
    q = SemanticQuery(
        measures=["activity.active_secs"],
        dimensions=["activity.employee_id"],
        semi_joins=[
            SemiJoin(
                dimension="activity.employee_id",
                select="employees.id",
                source=SemanticQuery(
                    dimensions=["employees.id"],
                    filters=[Filter(dimension="employees.dept", op="eq", values=["Nonexistent"])],
                ),
            )
        ],
    )
    plan = compile_semi_join_query(q, _catalog())
    result = run_semi_join(plan, _engine(pg_con, bq_con))
    assert result.columns == ["employee_id", "active_secs"]
    assert result.rows == []


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("mask_case", ["unmasked", "null", "constant"])
@pytest.mark.parametrize("tail", ["none", "having-pass", "having-reject", "limit-zero", "offset"])
def test_empty_semi_join_executes_outer_aggregate_identity_and_tail(
    pg_con: duckdb.DuckDBPyConnection,
    bq_con: duckdb.DuckDBPyConnection,
    grouped: bool,
    mask_case: str,
    tail: str,
) -> None:
    activity = _activity_cube()
    total = activity.measures[0]
    if mask_case != "unmasked":
        total = total.model_copy(
            update={
                "sql": "{a}.protected_column_does_not_exist",
                "required_roles": ["reader"],
                "mask_roles": ["reader"],
                "mask_value": "" if mask_case == "constant" else None,
            }
        )
    activity = activity.model_copy(
        update={
            "dialect": Dialect.DUCKDB,
            "measures": [Measure(name="n", sql="*", agg="count"), total],
            "scope": "owned",
            "required_filters": ["employee_id"],
        }
    )
    catalog = {"activity": activity, "employees": _employees_cube()}

    def owned(_cube: Cube, _viewer: AuthContext) -> ScopePredicate:
        return ScopePredicate(sql="{a}.employee_id >= 1")

    query = _semi_join_query().model_copy(
        update={
            "measures": ["activity.n", "activity.active_secs"],
            "dimensions": ["activity.employee_id"] if grouped else [],
            "filters": [Filter(dimension="activity.employee_id", op="gte", values=[1])],
            "semi_joins": [
                SemiJoin(
                    dimension="activity.employee_id",
                    select="employees.id",
                    source=SemanticQuery(
                        dimensions=["employees.id"],
                        filters=[Filter(dimension="employees.dept", op="eq", values=["Absent"])],
                    ),
                )
            ],
            "having": [
                Filter(dimension="activity.n", op="eq", values=[0 if tail == "having-pass" else 1])
            ]
            if tail in ("having-pass", "having-reject")
            else [],
            "limit": 0 if tail == "limit-zero" else 1 if tail == "offset" else None,
            "offset": 1 if tail == "offset" else None,
        }
    )
    plan = compile_semi_join_query(
        query,
        catalog,
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
        scope_fns={"owned": owned},
    )
    engine = Engine()
    engine.register(Dialect.POSTGRES, _DialectTranslatingAdapter(pg_con))
    engine.register(Dialect.DUCKDB, DuckDBAdapter(bq_con))
    result = run_semi_join(plan, engine)
    expected = (
        []
        if grouped or tail in ("having-reject", "limit-zero", "offset")
        else [(0, "" if mask_case == "constant" else None)]
    )
    assert result.rows == expected
    assert result.columns == (["employee_id"] if grouped else []) + ["n", "active_secs"]
    assert [meta.name for meta in result.column_meta] == result.columns
    assert [meta.masked for meta in result.column_meta] == ([False] if grouped else []) + [
        False,
        mask_case != "unmasked",
    ]
    assert result.analysis is not None
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns
    assert "scope:owned" in result.analysis.populations[0].policy_refs


@pytest.mark.parametrize("op", ["in", "not_in"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("mask_case", ["unmasked", "null", "constant"])
def test_empty_semi_join_on_foreign_dimension_preserves_population_and_missing_lookup(
    pg_con: duckdb.DuckDBPyConnection,
    bq_con: duckdb.DuckDBPyConnection,
    op: Literal["in", "not_in"],
    grouped: bool,
    mask_case: str,
) -> None:
    # The unmatched employee is a real outer occurrence, not a fixture
    # inferred from agreement between two implementations.
    bq_con.execute("INSERT INTO activity VALUES (5,99,7)")
    activity = _activity_cube()
    activity = activity.model_copy(
        update={
            "dialect": Dialect.DUCKDB,
            "measures": [Measure(name="n", sql="*", agg="count"), *activity.measures],
        }
    )
    employees = _employees_cube()
    if mask_case != "unmasked":
        employees = employees.model_copy(
            update={
                "dimensions": [
                    dimension.model_copy(
                        update={
                            "required_roles": ["reader"],
                            "mask_roles": ["reader"],
                            "mask_value": "'HIDDEN'" if mask_case == "constant" else None,
                        }
                    )
                    if dimension.name == "dept"
                    else dimension
                    for dimension in employees.dimensions
                ]
            }
        )
    binding = "employees.dept" if mask_case == "unmasked" else "employees.id"
    query = SemanticQuery(
        dimensions=["activity.employee_id"] if grouped else [],
        measures=["activity.n", "activity.active_secs"],
        semi_joins=[
            SemiJoin(
                dimension=binding,
                op=op,
                select=binding,
                source=SemanticQuery(
                    dimensions=[binding],
                    filters=[Filter(dimension="employees.id", op="gt", values=[1000])],
                ),
            )
        ],
        where=BoolExpr(
            op="or",
            children=[
                Filter(dimension="employees.dept", op="is_null"),
                Filter(dimension="employees.dept", op="not_null"),
            ],
        )
        if mask_case != "unmasked"
        else None,
        order=[("activity.employee_id", "asc")] if grouped else [],
    )
    plan = compile_semi_join_query(
        query,
        {"activity": activity, "employees": employees},
        viewer=AuthContext(viewer_id="reader", roles=["reader"]),
    )
    engine = Engine()
    engine.register(Dialect.DUCKDB, DuckDBAdapter(bq_con))
    engine.register(Dialect.POSTGRES, _DialectTranslatingAdapter(pg_con))
    result = run_semi_join(plan, engine)
    expected: list[tuple[object, ...]]
    if op == "in":
        expected = [] if grouped else [(0, None)]
    else:
        expected = [(1, 2, 300), (2, 1, 50), (3, 1, 5), (99, 1, 7)] if grouped else [(5, 362)]
    assert result.rows == expected
    assert result.columns == (["employee_id"] if grouped else []) + ["n", "active_secs"]
    assert [meta.name for meta in result.column_meta] == result.columns
    assert not any(meta.masked for meta in result.column_meta)
    assert result.analysis is not None
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns


def test_semi_join_empty_not_in_is_a_noop(
    pg_con: duckdb.DuckDBPyConnection, bq_con: duckdb.DuckDBPyConnection
) -> None:
    """not_in (empty) restricts nothing -> every employee survives."""
    q = SemanticQuery(
        measures=["activity.active_secs"],
        dimensions=["activity.employee_id"],
        semi_joins=[
            SemiJoin(
                dimension="activity.employee_id",
                op="not_in",
                select="employees.id",
                source=SemanticQuery(
                    dimensions=["employees.id"],
                    filters=[Filter(dimension="employees.dept", op="eq", values=["Nonexistent"])],
                ),
            )
        ],
    )
    plan = compile_semi_join_query(q, _catalog())
    result = run_semi_join(plan, _engine(pg_con, bq_con))
    rows = {r[0]: r[1] for r in result.rows}
    assert rows == {1: 300.0, 2: 50.0, 3: 5.0}
