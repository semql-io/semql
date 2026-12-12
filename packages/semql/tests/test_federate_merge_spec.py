"""F-M1: the MergeSpec must carry everything a renderer needs to
regenerate the merge SQL without the original SemanticQuery, catalog, or
partition plans.

These assert the gaps closed in F-M1:

- time ``DimensionOutput`` coordinates carry owning-backend buckets in both modes,
- ``MeasureOutput.merge_agg`` faithfully records raw-rows aggregates
  (``avg`` / percentiles) and ``ratio`` carries its per-side aggs,
- ``cross_partition_clauses`` are resolved to fragment coordinates
  (``(negated, fragment_index, column_name, op, values)``), so no
  catalog / cube-index lookup is needed at render time.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Literal

import pytest
from semql import (
    Catalog,
    Cube,
    Dialect,
    Dimension,
    Join,
    Measure,
    SemanticQuery,
    TimeDimension,
)
from semql.errors import CompileError, FederationError
from semql.federate import DimensionOutput, FederatedPlan, MeasureOutput, compile_federated_query
from semql.spec import BoolExpr, DecimalLiteral, Filter, TimeWindow


def _orders(dialect: Dialect = Dialect.POSTGRES) -> Cube:
    return Cube(
        name="orders",
        dialect=dialect,
        timezone="UTC",
        table="orders",
        alias="o",
        primary_key="id",
        measures=[
            Measure(name="revenue", sql="{o}.amount", agg="sum", unit="currency"),
            Measure(name="count", sql="*", agg="count", unit="count"),
            Measure(name="avg_amount", sql="{o}.amount", agg="avg", unit="currency"),
            Measure(name="amount_median", sql="{o}.amount", agg="median"),
            Measure(name="aov", sql="", agg="ratio", numerator="revenue", denominator="count"),
        ],
        dimensions=[
            Dimension(name="id", sql="{o}.id", type="number"),
            Dimension(
                name="customer_id", sql="{o}.customer_id", type="number", foreign_key="customers"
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


def _catalog() -> dict[str, Cube]:
    return Catalog([_orders(), _customers()]).as_dict()


def _time_output(spec_dims: list[DimensionOutput], name: str) -> DimensionOutput:
    return next(d for d in spec_dims if d.output_name == name)


def _measure(spec_measures: list[MeasureOutput], name: str) -> MeasureOutput:
    return next(m for m in spec_measures if m.output_name == name)


# ---------------------------------------------------------------------------
# Time-bucket grain on the spec
# ---------------------------------------------------------------------------


def test_raw_rows_time_output_carries_source_bucket() -> None:
    """Raw-row fragments bucket without collapsing their occurrence bags."""
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="day",
            range=("2020-01-01", "2020-02-01"),
        ),
    )
    plan = compile_federated_query(q, _catalog(), mode="raw_rows")
    time_out = _time_output(plan.merge_spec.dimensions, "created_at_day")
    assert time_out.time_grain is None


def test_genuine_raw_rows_dense_fill_refuses_without_refusing_native_plans() -> None:
    query = SemanticQuery(
        measures=["orders.revenue"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="week",
            range=("2026-01-01", "2026-01-08"),
            fill_nulls_with=0,
        ),
    )
    # A real second source is required; selecting raw_rows for a native query
    # must retain its ordinary dense fill, metadata and analysis.
    native = compile_federated_query(query, _catalog(), mode="raw_rows")
    assert len(native.fragments) == 1
    assert native.analysis.result is not None
    assert native.analysis.result.time_policy is not None
    assert native.analysis.result.time_policy.fill_value == 0
    foreign = query.model_copy(
        update={"filters": [Filter(dimension="customers.region", op="eq", values=["A"])]}
    )
    with pytest.raises(FederationError) as failure:
        compile_federated_query(foreign, _catalog(), mode="raw_rows")
    assert failure.value.reason == "dense_fill_in_raw_rows_federation"


def test_distributive_time_output_has_no_grain() -> None:
    """Distributive buckets in the fragment; the merge passes the column
    through, so its grain is ``None`` (no re-bucketing at merge)."""
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="day",
            range=("2020-01-01", "2020-02-01"),
        ),
    )
    plan = compile_federated_query(q, _catalog(), mode="distributive")
    time_out = _time_output(plan.merge_spec.dimensions, "created_at_day")
    assert time_out.time_grain is None


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("alias", [None, "created_at", "when"])
@pytest.mark.parametrize("ordered", [False, True])
def test_time_output_alias_equal_to_base_name_is_explicit(
    mode: Literal["distributive", "raw_rows"], alias: str | None, ordered: bool
) -> None:
    coordinate = alias if alias is not None else "created_at_day"
    query = SemanticQuery(
        measures=["orders.count"],
        dimensions=["customers.region"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="day",
            range=("2020-01-01", "2020-01-03"),
        ),
        aliases={alias: "orders.created_at"} if alias is not None else {},
        order=[(coordinate, "asc")] if ordered else [],
    )
    plan = compile_federated_query(query, _catalog(), mode=mode)
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    for artifact in (plan, restored):
        assert artifact.columns == ["region", coordinate, "count"]
        assert [(meta.name, meta.kind) for meta in artifact.column_meta] == [
            ("region", "dimension"),
            (coordinate, "time"),
            ("count", "measure"),
        ]
        assert [output.sql_alias for output in artifact.analysis.outputs] == artifact.columns
        (time_output,) = [
            output for output in artifact.merge_spec.dimensions if output.column_meta.kind == "time"
        ]
        assert time_output.output_name == coordinate
        assert time_output.column_meta.name == coordinate
        assert time_output.time_grain is None
        nodes = {node.node_id: node for node in artifact.analysis.nodes}
        assert nodes[artifact.analysis.outputs[1].node_id].catalog_ref == "orders.created_at"
        assert artifact.analysis.result is not None
        if ordered:
            assert artifact.merge_spec.order_by == [(coordinate, "asc")]
            ((ordered_id, direction),) = artifact.analysis.result.order
            assert nodes[ordered_id].catalog_ref == "orders.created_at"
            assert direction == "asc"
        else:
            assert artifact.merge_spec.order_by == []
            assert artifact.analysis.result.order == ()


def test_distributive_granularity_column_meta_aligned() -> None:
    """Regression: distributive federation with a granularity used to
    crash — the time column was emitted as ``created_at_day`` but its
    ColumnMeta was misnamed ``created_at`` (the bare dimension), so the
    output column list and meta list disagreed. They must align."""
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        time_dimension=TimeWindow(
            dimension="orders.created_at",
            granularity="month",
            range=("2020-01-01", "2020-02-01"),
        ),
    )
    plan = compile_federated_query(q, _catalog(), mode="distributive")
    assert "created_at_month" in plan.columns
    assert [m.name for m in plan.column_meta] == plan.columns


# ---------------------------------------------------------------------------
# merge_agg faithfully records every raw-rows aggregate
# ---------------------------------------------------------------------------


def test_raw_rows_percentile_merge_agg() -> None:
    q = SemanticQuery(measures=["orders.amount_median"], dimensions=["customers.region"])
    plan = compile_federated_query(q, _catalog(), mode="raw_rows")
    assert _measure(plan.merge_spec.measures, "amount_median").merge_agg == "median"


def test_raw_rows_avg_merge_agg() -> None:
    q = SemanticQuery(measures=["orders.avg_amount"], dimensions=["customers.region"])
    plan = compile_federated_query(q, _catalog(), mode="raw_rows")
    assert _measure(plan.merge_spec.measures, "avg_amount").merge_agg == "avg"


def test_raw_rows_ratio_carries_per_side_aggs() -> None:
    """A ratio recomposes ``num_agg(num) / NULLIF(den_agg(den), 0)`` — the
    per-side aggs must be on the spec, not only in the rendered SQL."""
    q = SemanticQuery(measures=["orders.aov"], dimensions=["customers.region"])
    plan = compile_federated_query(q, _catalog(), mode="raw_rows")
    aov = _measure(plan.merge_spec.measures, "aov")
    assert aov.merge_agg == "ratio"
    assert aov.numerator_agg == "sum"
    assert aov.denominator_agg == "count"


# ---------------------------------------------------------------------------
# cross_partition_clauses resolved to fragment coordinates
# ---------------------------------------------------------------------------


def test_cross_partition_clause_resolved_to_fragment_coords() -> None:
    """An OR spanning two backends becomes a single cross-partition
    clause whose literals carry ``(negated, fragment_index, column,
    op, values)`` — fully resolved, no cube name left to look up."""
    q = SemanticQuery(
        measures=["orders.revenue"],
        dimensions=["customers.region"],
        where=BoolExpr(
            op="or",
            children=[
                Filter(dimension="orders.status", op="eq", values=["shipped"]),
                Filter(dimension="customers.tier", op="eq", values=["gold"]),
            ],
        ),
    )
    plan = compile_federated_query(q, _catalog(), mode="distributive")
    clauses = plan.merge_spec.cross_partition_clauses
    assert len(clauses) == 1
    literals = clauses[0]
    # Every literal is a fully-resolved 5-tuple with an int fragment idx.
    for negated, frag_idx, col, op, values in literals:
        assert isinstance(negated, bool)
        assert isinstance(frag_idx, int)
        assert isinstance(col, str)
        assert isinstance(op, str)
        assert isinstance(values, tuple)
    coords = {(frag_idx, col) for _neg, frag_idx, col, _op, _vals in literals}
    assert coords == {(0, "status"), (1, "tier")}


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_residual_wire_restores_exact_decimals_simple_values_and_private_truth(
    mode: Literal["distributive", "raw_rows"],
) -> None:
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["customers.region"]),
        _catalog(),
        mode=mode,
    )
    exact = DecimalLiteral(value="9007199254740993.100000000000000001")
    values = ("text", 2**64 - 1, 0.25, True, exact)
    spec = replace(
        plan.merge_spec,
        cross_partition_clauses=(
            ((False, 1, "id", "in", values),),
            ((False, 1, "truth", "is_true", ()), (True, 1, "truth", "is_not_false", ())),
        ),
        having=[Filter(dimension="revenue", op="gte", values=[exact])],
    )
    plan = replace(plan, merge_spec=spec)
    payload = json.loads(json.dumps(plan.model_dump()))
    encoded = payload["merge_spec"]["cross_partition_clauses"][0][0][4]
    assert encoded[-1] == {"kind": "decimal", "value": exact.value}
    restored = FederatedPlan.model_validate(payload)
    assert restored == plan
    restored_values = restored.merge_spec.cross_partition_clauses[0][0][4]
    assert [type(value) for value in restored_values] == [str, int, float, bool, DecimalLiteral]
    assert tuple(restored.merge_spec.having[0].values) == (exact,)
    assert restored.merge_spec.cross_partition_clauses[1] == spec.cross_partition_clauses[1]


@pytest.mark.parametrize(
    "literal",
    [
        [False, 1, "id", "eq", [{"kind": "decimal", "value": 1.5}]],
        [False, 1, "id", "eq", [{"kind": "decimal", "value": "NaN"}]],
        [False, 1, "id", "eq", [{"kind": "decimal", "value": "private-invalid-number"}]],
        [False, 1, "id", "eq", [{"kind": "decimal", "value": "1.0", "extra": "private"}]],
        [False, 1, "id", "eq", [{"kind": "unknown", "value": "private"}]],
        [False, 1, "id", "eq", [{"value": "private"}]],
        [False, 1, "id", "eq", [None]],
        [False, 1, "id", "eq", [list[object]()]],
        [False, 1, "id", "in", []],
        [False, 1, "id", "not_in", []],
        [False, 1, "id", "eq", []],
        [False, 1, "truth", "is_true", [True]],
        [False, 1, "truth", "is_not_false", [False]],
        [False, 1, "id", "unknown", ["private"]],
        ["false", 1, "id", "eq", [1]],
        [False, True, "id", "eq", [1]],
        [False, 1, "id", "eq"],
    ],
)
def test_residual_wire_refuses_malformed_values_without_echoing_payload(literal: Any) -> None:
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["customers.region"]), _catalog()
    )
    payload = json.loads(json.dumps(plan.model_dump()))
    payload["merge_spec"]["cross_partition_clauses"] = [[literal]]
    with pytest.raises(ValueError) as error:
        FederatedPlan.model_validate(payload)
    assert "private" not in str(error.value)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("op", ["in", "not_in"])
def test_public_empty_membership_still_refuses_before_residual_encoding(
    mode: Literal["distributive", "raw_rows"], op: Literal["in", "not_in"]
) -> None:
    with pytest.raises(CompileError, match="requires at least one value"):
        compile_federated_query(
            SemanticQuery(
                measures=["orders.revenue"],
                filters=[Filter(dimension="customers.id", op=op, values=[])],
            ),
            _catalog(),
            mode=mode,
        )


@pytest.mark.parametrize("clauses", [None, {}, [[]]])
def test_residual_wire_refuses_malformed_clause_structure(clauses: Any) -> None:
    plan = compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["customers.region"]), _catalog()
    )
    payload = json.loads(json.dumps(plan.model_dump()))
    payload["merge_spec"]["cross_partition_clauses"] = clauses
    with pytest.raises(ValueError, match="Residual"):
        FederatedPlan.model_validate(payload)


def test_many_to_one_merge_records_exact_materialized_one_side_key() -> None:
    plan = compile_federated_query(
        SemanticQuery(
            measures=["orders.revenue"],
            dimensions=["customers.region"],
        ),
        _catalog(),
        mode="distributive",
    )
    (requirement,) = plan.merge_spec.merge_key_requirements
    assert requirement.fragment_index == 1
    assert requirement.columns == ("id",)
    assert requirement.nulls_equal is False
