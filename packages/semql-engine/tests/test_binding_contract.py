"""Execution-boundary tests for final SQL placeholder manifests."""

from __future__ import annotations

import json
from decimal import Decimal

import duckdb
import pytest
from semql import Dialect
from semql.bindings import BindingRequirement, final_binding_requirements, validate_bindings
from semql.compile import CompiledQuery
from semql.errors import ContractError


@pytest.mark.parametrize(
    ("dialect", "sql", "name", "driver_type"),
    [
        (Dialect.POSTGRES, "SELECT %(p0)s", "p0", None),
        (Dialect.BIGQUERY, "SELECT @p0", "p0", None),
        (Dialect.DUCKDB, "SELECT $p0", "p0", None),
        (Dialect.CLICKHOUSE, "SELECT {p0:String}", "p0", "String"),
    ],
)
def test_final_bindings_cover_named_dialect_syntax(
    dialect: Dialect, sql: str, name: str, driver_type: str | None
) -> None:
    assert final_binding_requirements(sql, dialect, {name: "private"}) == (
        BindingRequirement(name=name, driver_type=driver_type),
    )


def test_compiled_json_round_trip_keeps_decimal_and_host_struct_bindings_distinct() -> None:
    exact = Decimal("9007199254740993.100000000000000001")
    collision = {"kind": "decimal", "value": "1.00"}
    extra = {"kind": "decimal", "value": "1.00", "host": "owned"}
    other = {"codec": "host", "nested": {"kind": "decimal", "value": "1.00"}}
    compiled = CompiledQuery(
        dialect=Dialect.DUCKDB,
        sql="SELECT $exact AS exact, $collision AS collision, $extra AS extra, $other AS other",
        params={"exact": exact, "collision": collision, "extra": extra, "other": other},
        columns=["exact", "collision", "extra", "other"],
    )
    payload = json.loads(json.dumps(compiled.model_dump()))
    assert payload["decimal_params"] == ["exact"]
    restored = CompiledQuery.model_validate(payload)
    restored_exact = restored.params["exact"]
    assert isinstance(restored_exact, Decimal)
    assert restored_exact.as_tuple() == exact.as_tuple()
    with duckdb.connect(":memory:") as connection:
        for artifact in (compiled, restored):
            rows = connection.execute(artifact.sql, artifact.params).fetchall()
            assert rows == [(exact, collision, extra, other)]
            assert isinstance(rows[0][0], Decimal)
            assert rows[0][0].as_tuple() == exact.as_tuple()
            assert all(isinstance(value, dict) for value in rows[0][1:])


@pytest.mark.parametrize("version", [0, 1])
def test_legacy_compiled_json_keeps_colliding_host_struct_native_execution(version: int) -> None:
    value = {"kind": "decimal", "value": "1.00", "host": "owned"}
    compiled = CompiledQuery(
        Dialect.DUCKDB, "SELECT $p0 AS value", {"p0": value}, ["value"], version=version
    )
    restored = CompiledQuery.model_validate(json.loads(json.dumps(compiled.model_dump())))
    with duckdb.connect(":memory:") as connection:
        assert connection.execute(restored.sql, restored.params).fetchall() == [(value,)]


def test_logical_and_driver_types_remain_distinct() -> None:
    requirement = BindingRequirement(name="p0", logical_type="time", driver_type="String")
    validate_bindings(
        "SELECT {p0:String}",
        Dialect.CLICKHOUSE,
        {"p0": "private"},
        (requirement,),
        artifact="fragment_0",
    )

    assert requirement.model_dump() == {
        "name": "p0",
        "logical_type": "time",
        "driver_type": "String",
    }

    with pytest.raises(ContractError) as raised:
        validate_bindings(
            "SELECT {p0:String}",
            Dialect.CLICKHOUSE,
            {"p0": "private"},
            (BindingRequirement("p0", logical_type="time", driver_type="DateTime64"),),
            artifact="fragment_0",
        )

    assert raised.value.reason == "binding_type_mismatch"


def test_literals_comments_and_quoted_identifiers_are_not_bindings() -> None:
    sql = "SELECT %(used)s, '%(literal)s', \"%(identifier)s\" -- %(comment)s\n/* %(block)s */"
    assert final_binding_requirements(sql, Dialect.POSTGRES, {"used": 7}) == (
        BindingRequirement("used"),
    )


def test_missing_or_renamed_binding_fails_without_disclosing_values() -> None:
    with pytest.raises(ContractError) as raised:
        validate_bindings(
            "SELECT @expected",
            Dialect.BIGQUERY,
            {"renamed": "secret-value"},
            (BindingRequirement("expected"),),
            artifact="fragment_0",
        )

    error = raised.value
    assert error.reason == "binding_values_mismatch"
    assert set(error.names) == {"expected", "renamed"}
    assert "secret-value" not in str(error)


def test_manifest_must_match_the_final_executable_projection() -> None:
    with pytest.raises(ContractError) as raised:
        validate_bindings(
            "SELECT $actual",
            Dialect.DUCKDB,
            {"actual": 1},
            (BindingRequirement("stale"),),
            artifact="fragment_0",
        )
    assert raised.value.reason == "binding_manifest_mismatch"
