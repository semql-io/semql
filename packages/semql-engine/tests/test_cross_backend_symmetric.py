"""Cross-backend symmetric aggregation, end-to-end.

The user case: "compare active time vs hours worked per employee", where
``active_secs`` lives on one backend (BigQuery here) and ``hours`` on another
(Postgres), both conformed to a shared ``employees`` bridge. Each fact is
pre-aggregated to the employee grain on its own backend, then LEFT-joined to
the employee universe at the merge — so counts can't fan out, and an employee
present on only one side still appears (NULL on the missing measure).

Two in-memory DuckDBs stand in for the two backends, exactly as
``test_engine.py`` does; the catalog says they're different dialects so the
federated compiler emits one fragment per fact plus the bridge.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, Literal

import duckdb
import pytest
from semql import (
    Cube,
    Dialect,
    Dimension,
    Filter,
    Join,
    Measure,
    SemanticQuery,
    compile_federated_query,
)
from semql.errors import FederationError
from semql.federate import FederatedPlan
from semql_engine import AdapterResult, DuckDBAdapter, Engine


class _DialectTranslatingAdapter:
    """Rewrites Postgres ``%(name)s`` / BigQuery ``@name`` placeholders to
    DuckDB ``$name`` so one in-memory DuckDB stands in for each backend."""

    def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
        self._inner = DuckDBAdapter(connection)

    def execute(self, sql: str, params: Mapping[str, Any]) -> AdapterResult:
        sql = re.sub(r"%\((\w+)\)s", r"$\1", sql)
        sql = re.sub(r"@(\w+)", r"$\1", sql)
        return self._inner.execute(sql, params)


def _activity_cube(dialect: Dialect = Dialect.BIGQUERY) -> Cube:
    return Cube(
        name="activity",
        dialect=dialect,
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


def _worklog_cube(dialect: Dialect = Dialect.POSTGRES) -> Cube:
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


def _employees_cube(dialect: Dialect = Dialect.POSTGRES) -> Cube:
    return Cube(
        name="employees",
        dialect=dialect,
        table="employees",
        alias="e",
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{e}.id", type="number"),
            Dimension(name="name", sql="{e}.name", type="string"),
        ],
    )


@pytest.fixture()
def pg_con() -> duckdb.DuckDBPyConnection:
    """Postgres stand-in: holds the employees bridge + the worklog fact."""
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE employees (id INTEGER, name TEXT)")
    con.execute("INSERT INTO employees VALUES (1, 'Ana'), (2, 'Bob'), (3, 'Cay')")
    con.execute("CREATE TABLE worklog (id INTEGER, employee_id INTEGER, hours DOUBLE)")
    # Ana=8, Cay=5; Bob has no worklog row.
    con.execute("INSERT INTO worklog VALUES (1, 1, 8.0), (2, 3, 5.0)")
    return con


@pytest.fixture()
def bq_con() -> duckdb.DuckDBPyConnection:
    """BigQuery stand-in: holds the activity fact."""
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE activity (id INTEGER, employee_id INTEGER, secs DOUBLE)")
    # Ana=100+200=300, Bob=50; Cay has no activity row.
    con.execute("INSERT INTO activity VALUES (1, 1, 100.0), (2, 1, 200.0), (3, 2, 50.0)")
    return con


def _engine(pg: duckdb.DuckDBPyConnection, bq: duckdb.DuckDBPyConnection) -> Engine:
    engine = Engine()
    engine.register(Dialect.POSTGRES, _DialectTranslatingAdapter(pg))
    engine.register(Dialect.BIGQUERY, _DialectTranslatingAdapter(bq))
    return engine


def test_cross_backend_two_measures_per_employee(
    pg_con: duckdb.DuckDBPyConnection, bq_con: duckdb.DuckDBPyConnection
) -> None:
    """active_secs (BQ) + hours (PG) per employee — no fan-out, every
    employee present, NULL where one side is missing."""
    catalog = {c.name: c for c in (_activity_cube(), _worklog_cube(), _employees_cube())}
    plan = compile_federated_query(
        SemanticQuery(
            measures=["activity.active_secs", "worklog.hours"],
            dimensions=["employees.name"],
        ),
        catalog,
    )
    assert isinstance(plan, FederatedPlan)
    # One fragment per fact + the bridge.
    assert len(plan.fragments) == 3

    result = _engine(pg_con, bq_con).run(plan)
    assert result.columns == ["name", "active_secs", "hours"]
    rows = {r[0]: (r[1], r[2]) for r in result.rows}
    assert rows == {
        "Ana": (300.0, 8.0),  # both sides
        "Bob": (50.0, None),  # activity only — still present
        "Cay": (None, 5.0),  # worklog only — still present
    }


def test_cross_backend_symmetric_does_not_inflate(
    pg_con: duckdb.DuckDBPyConnection, bq_con: duckdb.DuckDBPyConnection
) -> None:
    """Ana has 2 activity rows and 1 worklog row; a naive join would
    cross-multiply. Pre-aggregation per fact keeps active=300, hours=8."""
    catalog = {c.name: c for c in (_activity_cube(), _worklog_cube(), _employees_cube())}
    plan = compile_federated_query(
        SemanticQuery(
            measures=["activity.active_secs", "worklog.hours"],
            dimensions=["employees.name"],
        ),
        catalog,
    )
    result = _engine(pg_con, bq_con).run(plan)
    ana = next(r for r in result.rows if r[0] == "Ana")
    assert ana == ("Ana", 300.0, 8.0)  # not 300*1 / 8*2 cross-product


def test_cross_backend_symmetric_applies_having(
    pg_con: duckdb.DuckDBPyConnection, bq_con: duckdb.DuckDBPyConnection
) -> None:
    """HAVING on the symmetric path lands on the MergeSpec (not silently
    dropped) and filters the merged, re-aggregated rows."""
    from semql.spec import Filter

    catalog = {c.name: c for c in (_activity_cube(), _worklog_cube(), _employees_cube())}
    plan = compile_federated_query(
        SemanticQuery(
            measures=["activity.active_secs", "worklog.hours"],
            dimensions=["employees.name"],
            having=[Filter(dimension="activity.active_secs", op="gte", values=[100])],
        ),
        catalog,
    )
    (having,) = plan.merge_spec.having
    assert (having.op, tuple(having.values)) == ("gte", (100,))
    assert having.dimension in {measure.output_name for measure in plan.merge_spec.measures}
    assert all("HAVING" not in fragment.sql.upper() for fragment in plan.fragments)

    result = _engine(pg_con, bq_con).run(plan)
    # Ana=300 passes; Bob=50 fails; Cay has no activity (NULL fails too).
    assert {r[0]: (r[1], r[2]) for r in result.rows} == {"Ana": (300.0, 8.0)}


def test_cross_backend_symmetric_having_rejects_unknown_measure() -> None:
    from semql.errors import FederationError
    from semql.spec import Filter

    catalog = {c.name: c for c in (_activity_cube(), _worklog_cube(), _employees_cube())}
    with pytest.raises(FederationError) as exc:
        compile_federated_query(
            SemanticQuery(
                measures=["activity.active_secs", "worklog.hours"],
                dimensions=["employees.name"],
                having=[Filter(dimension="employees.headcount", op="gte", values=[1])],
            ),
            catalog,
        )
    assert exc.value.reason == "having_unknown_measure"


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("clause", ["order", "having", "both"])
def test_symmetric_nonemitted_alias_binds_its_selected_measure(
    pg_con: duckdb.DuckDBPyConnection,
    bq_con: duckdb.DuckDBPyConnection,
    mode: Literal["distributive", "raw_rows"],
    clause: str,
) -> None:
    bq_con.execute("UPDATE activity SET secs = 400 WHERE employee_id = 2")
    catalog = {c.name: c for c in (_activity_cube(), _worklog_cube(), _employees_cube())}
    plan = compile_federated_query(
        SemanticQuery(
            measures=["activity.active_secs", "worklog.hours"],
            dimensions=["employees.name"],
            aliases={"first": "activity.active_secs", "worklog.hours": "activity.active_secs"},
            having=[Filter(dimension="worklog.hours", op="gte", values=[350])]
            if clause != "order"
            else [],
            order=[("worklog.hours", "desc")] if clause != "having" else [],
            limit=1,
        ),
        catalog,
        mode=mode,
    )
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    result = _engine(pg_con, bq_con).run(restored)
    assert result.columns == ["name", "first", "hours"]
    assert result.rows == [("Bob", 400, None)]
    assert [meta.name for meta in result.column_meta] == result.columns
    assert [output.sql_alias for output in result.analysis.outputs] == result.columns
    assert result.analysis.result is not None
    nodes = {node.node_id: node for node in result.analysis.nodes}
    if clause != "having":
        ((ordered_id, direction),) = result.analysis.result.order
        assert nodes[ordered_id].catalog_ref == "activity.active_secs"
        assert direction == "desc"
    if clause != "order":
        (predicate_id,) = result.analysis.result.predicate_ids
        assert nodes[nodes[predicate_id].operand_ids[0]].catalog_ref == "activity.active_secs"


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_symmetric_having_refuses_dimension_alias_shadowing_measure(
    mode: Literal["distributive", "raw_rows"],
) -> None:
    catalog = {c.name: c for c in (_activity_cube(), _worklog_cube(), _employees_cube())}
    query = SemanticQuery(
        dimensions=["employees.name"],
        measures=["activity.active_secs", "worklog.hours"],
        aliases={"area": "employees.name", "activity.active_secs": "employees.name"},
        having=[Filter(dimension="activity.active_secs", op="gte", values=[100])],
    )
    with pytest.raises(FederationError) as error:
        compile_federated_query(query, catalog, mode=mode)
    assert error.value.reason == "having_unknown_measure"


def test_symmetric_population_uses_fact_presence_not_nullable_measures() -> None:
    """Null-valued fact rows count as observed; bridge-only entity 4 does not."""
    pg = duckdb.connect(":memory:")
    bq = duckdb.connect(":memory:")
    try:
        pg.execute("CREATE TABLE employees (id INTEGER, name TEXT)")
        pg.execute("INSERT INTO employees VALUES (1, 'Ana'), (2, 'Bob'), (3, 'Cay'), (4, 'Dee')")
        pg.execute("CREATE TABLE worklog (id INTEGER, employee_id INTEGER, hours DOUBLE)")
        pg.execute("INSERT INTO worklog VALUES (1, 1, 8.0), (2, 3, NULL)")
        bq.execute("CREATE TABLE activity (id INTEGER, employee_id INTEGER, secs DOUBLE)")
        bq.execute("INSERT INTO activity VALUES (1, 1, 300.0), (2, 2, 50.0), (3, 3, NULL)")

        catalog = {c.name: c for c in (_activity_cube(), _worklog_cube(), _employees_cube())}
        plan = compile_federated_query(
            SemanticQuery(
                measures=["activity.active_secs", "worklog.hours"],
                dimensions=["employees.name"],
            ),
            catalog,
        )
        result = _engine(pg, bq).run(plan)

        assert {row[0]: (row[1], row[2]) for row in result.rows} == {
            "Ana": (300.0, 8.0),
            "Bob": (50.0, None),
            "Cay": (None, None),
        }
        assert "Dee" not in {row[0] for row in result.rows}
    finally:
        pg.close()
        bq.close()
