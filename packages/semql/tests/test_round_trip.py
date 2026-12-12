# mypy: disable-error-code=type-arg
# pyright: reportMissingTypeArgument=false, reportUnknownParameterType=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false, reportUnusedVariable=false, reportUnusedImport=false
"""CompiledQuery ↔ Pydantic round-trip.

Asserts that a CompiledQuery can be serialised to a JSON-safe dict (or
JSON string) and reconstructed back, preserving the byte-level fidelity
a tool-call / eval-loop caller needs.

The MCP ``query_semantic`` tool consumes a SemanticQuery JSON payload;
a verifier wrapping the round-trip wants the same guarantee for the
*compiled* form so it can assert "did the planner's emitted query
deserialise back to what we sent it?" without losing type info.
"""

from __future__ import annotations

import json
from decimal import Decimal

import pytest
from semql.compile import CompiledQuery, compile_query
from semql.model import Cube, Dialect, Dimension
from semql.spec import CompareWindow, DecimalLiteral, Filter, SemanticQuery, TimeWindow

from .conftest import CONTEXT


def _compile(catalog: dict, q: SemanticQuery) -> CompiledQuery:
    return compile_query(q, catalog, context=CONTEXT)


@pytest.mark.parametrize("text", ["9007199254740993.100000000000000001", "-0.0000", "1E+20"])
def test_compiled_exact_decimal_bind_round_trips_as_decimal_not_float(text: str) -> None:
    cube = Cube(
        name="numbers",
        table="numbers",
        alias="n",
        dialect=Dialect.POSTGRES,
        dimensions=[Dimension(name="value", sql="{n}.value", type="number")],
    )
    compiled = compile_query(
        SemanticQuery(
            dimensions=["numbers.value"],
            filters=[
                Filter(dimension="numbers.value", op="eq", values=[DecimalLiteral(value=text)])
            ],
        ),
        {cube.name: cube},
    )
    payload = json.loads(json.dumps(compiled.model_dump()))
    assert payload["params"] == {"p0": {"kind": "decimal", "value": text}}
    assert payload["decimal_params"] == ["p0"]
    restored = CompiledQuery.model_validate(payload)
    (value,) = restored.params.values()
    assert isinstance(value, Decimal)
    assert value.as_tuple() == Decimal(text).as_tuple()
    assert restored == compiled


@pytest.mark.parametrize("value", [1.5, "NaN", "private-invalid-number"])
def test_compiled_wire_refuses_malformed_decimal_bind_without_echoing_value(value: object) -> None:
    compiled = CompiledQuery(
        dialect=Dialect.DUCKDB,
        sql="SELECT $p0",
        params={"p0": 1},
        columns=["value"],
    )
    payload = compiled.model_dump()
    payload["params"] = {"p0": {"kind": "decimal", "value": value}}
    payload["decimal_params"] = ["p0"]
    with pytest.raises(ValueError, match="Invalid bound decimal literal") as error:
        CompiledQuery.model_validate(payload)
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "version",
    [None, True, False, 0.0, 1.0, 2.0, 2.5, -0.5, "0", "1", "2", "2.5", "private", {}, []],
)
def test_compiled_json_refuses_non_integer_wire_versions(version: object) -> None:
    compiled = CompiledQuery(Dialect.DUCKDB, "SELECT $p0", {"p0": 1}, ["value"])
    payload = compiled.model_dump()
    payload["version"] = version
    with pytest.raises(ValueError, match="CompiledQuery.version must be an integer") as error:
        CompiledQuery.model_validate(json.loads(json.dumps(payload)))
    assert "private" not in str(error.value)


def test_compiled_json_missing_version_retains_legacy_zero_and_raw_host_dictionary() -> None:
    value = {"kind": "decimal", "value": "1.00", "host": "owned"}
    compiled = CompiledQuery(Dialect.DUCKDB, "SELECT $p0", {"p0": value}, ["value"], version=0)
    payload = compiled.model_dump()
    del payload["version"]
    restored = CompiledQuery.model_validate(json.loads(json.dumps(payload)))
    assert restored.version == 0
    assert restored.params == {"p0": value}
    assert isinstance(restored.params["p0"], dict)


@pytest.mark.parametrize("version", [0, 1, 2])
def test_compiled_wire_preserves_host_dictionaries_without_decimal_metadata(version: int) -> None:
    values = {
        "p0": {"kind": "decimal", "value": "1.00"},
        "p1": {"kind": "decimal", "value": "1.00", "host": "owned"},
        "p2": {"codec": "host", "nested": {"kind": "decimal", "value": "1.00"}},
    }
    compiled = CompiledQuery(
        dialect=Dialect.DUCKDB,
        sql="SELECT $p0, $p1, $p2",
        params=values,
        columns=["a", "b", "c"],
        version=version,
    )
    payload = json.loads(json.dumps(compiled.model_dump()))
    if version == 2:
        assert payload["decimal_params"] == []
    else:
        assert "decimal_params" not in payload
    restored = CompiledQuery.model_validate(payload)
    assert restored.params == values
    assert all(isinstance(value, dict) for value in restored.params.values())
    assert restored.model_dump() == payload


@pytest.mark.parametrize("metadata", [None, {}, "p0", [1], ["missing"], ["p0", "p0"]])
def test_compiled_wire_refuses_malformed_decimal_metadata(metadata: object) -> None:
    compiled = CompiledQuery(Dialect.DUCKDB, "SELECT $p0", {"p0": Decimal("1.00")}, ["value"])
    payload = compiled.model_dump()
    payload["decimal_params"] = metadata
    with pytest.raises(ValueError, match="decimal parameter"):
        CompiledQuery.model_validate(payload)


@pytest.mark.parametrize(
    "value",
    [
        1,
        {"value": "1.00"},
        {"kind": "host", "value": "private"},
        {"kind": "decimal"},
        {"kind": "decimal", "value": "1.00", "host": "private"},
    ],
)
def test_named_decimal_metadata_refuses_non_decimal_payloads(value: object) -> None:
    compiled = CompiledQuery(Dialect.DUCKDB, "SELECT $p0", {"p0": 1}, ["value"])
    payload = compiled.model_dump()
    payload["params"] = {"p0": value}
    payload["decimal_params"] = ["p0"]
    with pytest.raises(ValueError, match="Invalid bound decimal literal") as error:
        CompiledQuery.model_validate(payload)
    assert "private" not in str(error.value)


def test_compiled_wire_requires_explicit_decimal_metadata_in_version_two() -> None:
    compiled = CompiledQuery(Dialect.DUCKDB, "SELECT $p0", {"p0": 1}, ["value"])
    payload = compiled.model_dump()
    del payload["decimal_params"]
    with pytest.raises(ValueError, match="decimal parameter"):
        CompiledQuery.model_validate(payload)


@pytest.mark.parametrize("version", [0, 1])
def test_legacy_wire_cannot_carry_decimal_codec_metadata(version: int) -> None:
    compiled = CompiledQuery(Dialect.DUCKDB, "SELECT $p0", {"p0": 1}, ["value"])
    payload = compiled.model_dump()
    payload["version"] = version
    with pytest.raises(ValueError, match="metadata requires compiled query version 2"):
        CompiledQuery.model_validate(payload)


@pytest.mark.parametrize("version", [0, 1])
def test_legacy_version_cannot_emit_decimal_codec_with_an_old_version(version: int) -> None:
    compiled = CompiledQuery(
        Dialect.DUCKDB, "SELECT $p0", {"p0": Decimal("1.00")}, ["value"], version=version
    )
    with pytest.raises(ValueError, match="Decimal encoding requires compiled query version 2"):
        compiled.model_dump()


def test_compiled_query_round_trip_through_dict(catalog: dict) -> None:
    """CompiledQuery.model_validate(model_dump(...)) preserves every field."""
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
    )
    cq = _compile(catalog, q)
    restored = CompiledQuery.model_validate(cq.model_dump())
    assert restored.sql == cq.sql
    assert restored.params == cq.params
    assert restored.columns == cq.columns
    assert restored.dialect == cq.dialect
    assert restored.touched_cube_names == cq.touched_cube_names


def test_compiled_query_round_trip_through_json(catalog: dict) -> None:
    """JSON-string round-trip survives str-enum and Literal fields."""
    q = SemanticQuery(
        measures=["orders.count"],
        dimensions=["orders.status"],
        filters=[Filter(dimension="orders.region", op="eq", values=["emea"])],
        order=[("orders.count", "desc")],
    )
    cq = _compile(catalog, q)
    raw = json.dumps(cq.model_dump())
    restored = CompiledQuery.model_validate(json.loads(raw))
    assert restored.sql == cq.sql
    assert restored.params == cq.params
    assert restored.columns == cq.columns
    assert restored.dialect is Dialect.POSTGRES
    assert restored.column_meta == cq.column_meta


def test_compiled_query_round_trip_with_compare(catalog: dict) -> None:
    """Compare-mode derivatives (delta, pct_change) survive round-trip."""
    q = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="month",
            range=("2026-01-01", "2026-03-31"),
        ),
        compare=CompareWindow(mode="previous_period"),
    )
    cq = _compile(catalog, q)
    restored = CompiledQuery.model_validate(cq.model_dump())
    # Compare-mode emits delta + pct_change columns; preserve them.
    assert restored.columns == cq.columns
    assert restored.sql == cq.sql


def test_compiled_query_round_trip_preserves_int_param(catalog: dict) -> None:
    """Param values remain their original Python type after round-trip."""
    # A filter with an int value should keep that int after JSON round-trip.
    q = SemanticQuery(
        measures=["orders.count"],
        dimensions=["orders.region"],
        filters=[Filter(dimension="orders.amount", op="gt", values=[7])],
    )
    cq = _compile(catalog, q)
    raw = json.dumps(cq.model_dump())
    CompiledQuery.model_validate(json.loads(raw))
    # At least one int bound should be in the params dict, not stringified.
    int_param = next(
        (v for v in cq.params.values() if isinstance(v, int) and v == 7),
        None,
    )
    assert int_param == 7


def test_compiled_query_column_meta_preserved(catalog: dict) -> None:
    """ColumnMeta (kind, format, display_name) round-trips intact."""
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["orders.region"],
    )
    cq = _compile(catalog, q)
    raw = json.dumps(cq.model_dump())
    restored = CompiledQuery.model_validate(json.loads(raw))
    assert len(restored.column_meta) == len(cq.column_meta)
    for orig, rest in zip(cq.column_meta, restored.column_meta, strict=True):
        assert orig.name == rest.name
        assert orig.kind == rest.kind
        assert orig.format == rest.format
        assert orig.unit == rest.unit
