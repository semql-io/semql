"""Materialized merge obligations and symmetric population rendering."""

from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pytest
from semql import (
    BoolExpr,
    Cube,
    Dialect,
    Dimension,
    Filter,
    Join,
    Measure,
    SemanticQuery,
    compile_federated_query,
)
from semql.errors import ContractError
from semql.federate import FederatedPlan, FragmentColumn, MergeKeyRequirement
from semql.spec import DecimalLiteral
from semql_engine import AdapterResult, DuckDBMergeEngine, Engine
from semql_engine.merge import render_merge_sql


def _clock_plan(*, calendar: bool = False) -> Any:
    cube = Cube(
        name="clocks",
        table="clocks",
        alias="c",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="at", sql="{c}.at", type="date" if calendar else "time")],
    )
    return compile_federated_query(
        SemanticQuery(dimensions=["clocks.at"]),
        {cube.name: cube},
    )


@pytest.mark.parametrize(
    ("declared", "value", "expected"),
    [
        (
            "DateTime('UTC')",
            "2026-01-01 00:00:00",
            dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        ),
        (
            "Nullable(DateTime('America/Los_Angeles'))",
            "2026-01-01 00:00:00",
            dt.datetime(2026, 1, 1, 8, tzinfo=dt.UTC),
        ),
        (
            "DateTime64(3, 'America/Los_Angeles')",
            "2026-01-01 00:00:00.123",
            dt.datetime(2026, 1, 1, 8, microsecond=123_000, tzinfo=dt.UTC),
        ),
        (
            "DateTime64(3, 'America/Los_Angeles')",
            "2026-01-01 00:00:00.1230000",
            dt.datetime(2026, 1, 1, 8, microsecond=123_000, tzinfo=dt.UTC),
        ),
        (
            "LowCardinality(Nullable(DateTime64(6, 'America/Los_Angeles')))",
            dt.datetime(
                2026, 1, 1, 10, microsecond=123456, tzinfo=dt.timezone(dt.timedelta(hours=2))
            ),
            dt.datetime(2026, 1, 1, 8, microsecond=123456, tzinfo=dt.UTC),
        ),
        (
            "DateTime('America/Los_Angeles')",
            dt.datetime(2026, 11, 1, 1, 30, fold=1, tzinfo=ZoneInfo("America/New_York")),
            dt.datetime(2026, 11, 1, 6, 30, tzinfo=dt.UTC),
        ),
    ],
    ids=[
        "utc-http",
        "local-http",
        "fractional-http",
        "trailing-zero-precision",
        "aware-sdk-different-zone",
        "aware-sdk-fold",
    ],
)
def test_zoned_clickhouse_values_materialize_as_their_original_instants(
    declared: str,
    value: str | dt.datetime,
    expected: dt.datetime,
) -> None:
    result = DuckDBMergeEngine().merge(
        [AdapterResult(columns=["at"], rows=[(value,)], column_types=[declared])],
        _clock_plan().merge_spec,
    )
    rows = list(result.rows)
    assert len(rows) == 1
    timestamp = rows[0][0]
    assert isinstance(timestamp, dt.datetime) and timestamp.tzinfo is not None
    assert timestamp.astimezone(dt.UTC) == expected


@pytest.mark.parametrize(
    ("declared", "value", "reason"),
    [
        (
            "DateTime('America/New_York')",
            "2026-11-01 01:30:00",
            "physical_schema_incompatible",
        ),
        (
            "DateTime('America/New_York')",
            "2026-03-08 02:30:00",
            "physical_schema_incompatible",
        ),
        (
            "DateTime64(9, 'UTC')",
            "2026-01-01 00:00:00.000000001",
            "physical_schema_unsupported",
        ),
        (
            "DateTime64(3, 'UTC')",
            "2026-01-01 00:00:00.1234567",
            "physical_schema_incompatible",
        ),
    ],
    ids=[
        "ambiguous-wall-time",
        "nonexistent-wall-time",
        "nanosecond-precision",
        "mismatched-value-precision",
    ],
)
def test_zoned_temporal_values_without_a_lossless_instant_refuse(
    declared: str,
    value: str,
    reason: str,
) -> None:
    with pytest.raises(ContractError) as error:
        DuckDBMergeEngine().merge(
            [AdapterResult(columns=["at"], rows=[(value,)], column_types=[declared])],
            _clock_plan().merge_spec,
        )
    assert error.value.reason == reason


@pytest.mark.parametrize("precision", range(7))
@pytest.mark.parametrize("sdk", [False, True])
def test_unzoned_datetime64_materializes_exact_naive_coordinates(precision: int, sdk: bool) -> None:
    fraction = "123456"[:precision]
    expected = dt.datetime(2200, 6, 15, 12, 34, 56, microsecond=int(fraction.ljust(6, "0")))
    value = expected if sdk else "2200-06-15 12:34:56" + ("." + fraction if fraction else "")
    result = DuckDBMergeEngine().merge(
        [
            AdapterResult(
                columns=["at"],
                rows=[(value,), (None,)],
                column_types=[f"DateTime64({precision})"],
            )
        ],
        _clock_plan().merge_spec,
    )
    assert Counter(result.rows) == Counter([(expected,), (None,)])


@pytest.mark.parametrize(
    "declared",
    [
        "DateTime64(0)",
        "DateTime64(6)",
        "Nullable(DateTime64(6))",
        "LowCardinality(Nullable(DateTime64(6)))",
        "Date32",
        "Nullable(LowCardinality(Date32))",
    ],
)
@pytest.mark.parametrize("empty", [False, True])
def test_declared_civil_temporal_schema_survives_empty_and_null_results(
    declared: str, empty: bool
) -> None:
    result = DuckDBMergeEngine().merge(
        [AdapterResult(columns=["at"], rows=[] if empty else [(None,)], column_types=[declared])],
        _clock_plan(calendar="Date32" in declared).merge_spec,
    )
    assert list(result.rows) == ([] if empty else [(None,)])


@pytest.mark.parametrize("sdk", [False, True])
def test_date32_materializes_as_dates_without_calendar_range_narrowing(sdk: bool) -> None:
    expected = [dt.date(1900, 1, 1), dt.date(2299, 12, 31)]
    values = expected if sdk else [value.isoformat() for value in expected]
    result = DuckDBMergeEngine().merge(
        [
            AdapterResult(
                columns=["at"],
                rows=[(value,) for value in values] + [(None,)],
                column_types=["LowCardinality(Nullable(Date32))"],
            )
        ],
        _clock_plan(calendar=True).merge_spec,
    )
    assert Counter(result.rows) == Counter([(value,) for value in expected] + [(None,)])


@pytest.mark.parametrize(
    ("declared", "value"),
    [
        ("DateTime64(0)", "2026-01-01 00:00:00.1"),
        ("DateTime64(3)", "2026-01-01 00:00:00.1234567"),
        ("DateTime64(6)", "2026-01-01 00:00:00.1234567"),
        ("DateTime64(0)", dt.datetime(2026, 1, 1, microsecond=1)),
        ("DateTime64(6)", "2026-01-01T00:00:00+00:00"),
        ("DateTime64(6)", dt.datetime(2026, 1, 1, tzinfo=dt.UTC)),
        ("DateTime64(6)", "private-invalid-timestamp"),
        ("Date32", "private-invalid-date"),
        ("Date32", "2026-01-01T00:00:00"),
        ("Date32", dt.datetime(2026, 1, 1, 12)),
    ],
)
def test_civil_temporal_cells_refuse_precision_loss_or_timezone_erasure(
    declared: str, value: object
) -> None:
    with pytest.raises(ContractError) as error:
        DuckDBMergeEngine().merge(
            [AdapterResult(columns=["at"], rows=[(value,)], column_types=[declared])],
            _clock_plan(calendar="Date32" in declared).merge_spec,
        )
    assert error.value.reason == "physical_schema_incompatible"
    assert "private-invalid" not in str(error.value)
    assert "private-invalid" not in json.dumps(error.value.to_public_payload())


@pytest.mark.parametrize(
    "declared",
    ["DateTime64(7)", "Nullable(DateTime64(9))", "LowCardinality(Nullable(DateTime64(8)))"],
)
@pytest.mark.parametrize("rows", [[], [(None,)], [("2026-01-01 00:00:00.000000001",)]])
def test_unzoned_datetime64_unsupported_precision_refuses_even_without_values(
    declared: str, rows: list[tuple[object, ...]]
) -> None:
    with pytest.raises(ContractError) as error:
        DuckDBMergeEngine().merge(
            [AdapterResult(columns=["at"], rows=rows, column_types=[declared])],
            _clock_plan().merge_spec,
        )
    assert error.value.reason == "physical_schema_unsupported"


def test_unzoned_datetime64_accepts_only_lossless_extra_zero_fraction_digits() -> None:
    result = DuckDBMergeEngine().merge(
        [
            AdapterResult(
                columns=["at"],
                rows=[("2200-06-15 12:34:56.1230000",)],
                column_types=["LowCardinality(Nullable(DateTime64(3)))"],
            )
        ],
        _clock_plan().merge_spec,
    )
    assert list(result.rows) == [(dt.datetime(2200, 6, 15, 12, 34, 56, microsecond=123000),)]


def _plan() -> Any:
    cube = Cube(
        name="orders",
        dialect=Dialect.DUCKDB,
        table="orders",
        alias="o",
        primary_key="id",
        measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
        dimensions=[Dimension(name="status", sql="{o}.status", type="string")],
    )
    return compile_federated_query(
        SemanticQuery(measures=["orders.revenue"], dimensions=["orders.status"]),
        {"orders": cube},
    )


class _Rows:
    def __init__(
        self,
        columns: list[str],
        rows: list[tuple[Any, ...]],
        *,
        numeric_type: str = "BIGINT",
    ) -> None:
        self.columns = columns
        self.rows = rows
        self.calls = 0
        self.column_types: list[str | None] = []
        for column_index, column in enumerate(columns):
            if column == "status":
                self.column_types.append("VARCHAR")
            elif numeric_type != "BIGINT":
                self.column_types.append(numeric_type)
            else:
                sample = next(
                    (row[column_index] for row in rows if row[column_index] is not None),
                    1,
                )
                if isinstance(sample, bool):
                    self.column_types.append("BOOLEAN")
                elif isinstance(sample, int):
                    self.column_types.append("BIGINT")
                elif isinstance(sample, float):
                    self.column_types.append("DOUBLE")
                elif isinstance(sample, Decimal):
                    self.column_types.append("DECIMAL(38, 18)")
                else:
                    self.column_types.append("VARCHAR")

    def execute(self, sql: str, params: Any) -> AdapterResult:
        self.calls += 1
        return AdapterResult(
            columns=self.columns,
            rows=iter(self.rows),
            column_types=self.column_types,
        )


class _Merge:
    def __init__(self, columns: list[str]) -> None:
        self.columns = columns
        self.calls = 0

    def merge(self, fragment_results: list[AdapterResult], spec: Any) -> AdapterResult:
        self.calls += 1
        return AdapterResult(columns=self.columns, rows=[])


@pytest.mark.parametrize(
    ("declared", "values", "expected"),
    [
        (
            "Nullable(DateTime64(6))",
            [("2200-06-15 12:34:56.123456",), (None,)],
            [(dt.datetime(2200, 6, 15, 12, 34, 56, microsecond=123456),), (None,)],
        ),
        (
            "Nullable(Date32)",
            [("2299-12-31",), (None,)],
            [(dt.date(2299, 12, 31),), (None,)],
        ),
    ],
)
def test_civil_temporal_json_plans_match_sync_materialization_and_streaming(
    declared: str, values: list[tuple[object, ...]], expected: list[tuple[object, ...]]
) -> None:
    plan = _clock_plan(calendar="Date32" in declared)
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    adapter = _Rows(["at"], values)
    adapter.column_types = [declared]
    engine = Engine(adapters={Dialect.DUCKDB: adapter}, merge_engine=DuckDBMergeEngine())
    assert Counter(engine.run(restored).rows) == Counter(expected)
    stream = engine.iter_rows(restored)
    try:
        assert Counter((row["at"],) for row in stream) == Counter(expected)
    finally:
        stream.close()


@pytest.mark.parametrize(
    ("declared", "sdk"),
    [
        ("DateTime64(6)", dt.datetime(2200, 6, 15, microsecond=123456)),
        ("Nullable(Date32)", dt.date(2299, 12, 31)),
    ],
)
def test_civil_temporal_merge_keys_compare_http_and_sdk_values_losslessly(
    declared: str, sdk: dt.date
) -> None:
    plan = _clock_plan(calendar="Date32" in declared)
    plan = replace(
        plan,
        merge_spec=replace(
            plan.merge_spec,
            merge_key_requirements=(MergeKeyRequirement(0, ("at",)),),
        ),
    )
    adapter = _Rows(["at"], [(sdk.isoformat(),), (sdk,)])
    adapter.column_types = [declared]
    with pytest.raises(ContractError) as error:
        Engine(adapters={Dialect.DUCKDB: adapter}).run(plan)
    assert error.value.reason == "merge_key_uniqueness_violation"


def test_zoned_merge_keys_detect_equal_instants_across_http_and_sdk_codecs() -> None:
    plan = _clock_plan()
    adapter = _Rows(
        ["at"],
        [
            ("2026-01-01 00:00:00",),
            (dt.datetime(2026, 1, 1, 10, tzinfo=dt.timezone(dt.timedelta(hours=2))),),
        ],
    )
    adapter.column_types = ["DateTime('America/Los_Angeles')"]
    plan = replace(
        plan,
        merge_spec=replace(
            plan.merge_spec,
            merge_key_requirements=(MergeKeyRequirement(0, ("at",)),),
        ),
    )
    with pytest.raises(ContractError) as error:
        Engine(adapters={Dialect.DUCKDB: adapter}).run(plan)
    assert error.value.reason == "merge_key_uniqueness_violation"


def test_distinct_dst_fold_instants_survive_key_validation_and_cached_execution() -> None:
    zone = ZoneInfo("America/New_York")
    values = [
        dt.datetime(2026, 11, 1, 1, 30, fold=0, tzinfo=zone),
        dt.datetime(2026, 11, 1, 1, 30, fold=1, tzinfo=zone),
    ]
    plan = _clock_plan()
    plan = replace(
        plan,
        merge_spec=replace(
            plan.merge_spec,
            merge_key_requirements=(MergeKeyRequirement(0, ("at",)),),
        ),
    )
    adapter = _Rows(["at"], [(value,) for value in values])
    adapter.column_types = ["DateTime('America/New_York')"]
    engine = Engine(
        adapters={Dialect.DUCKDB: adapter},
        merge_engine=DuckDBMergeEngine(),
        cache_size=2,
    )
    expected = [
        dt.datetime(2026, 11, 1, 5, 30, tzinfo=dt.UTC),
        dt.datetime(2026, 11, 1, 6, 30, tzinfo=dt.UTC),
    ]
    for _ in range(2):
        result = engine.run(plan)
        assert sorted(row[0].astimezone(dt.UTC) for row in result.rows) == expected
        assert result.validation_evidence[0].status == "validated"
    streamed = list(engine.iter_rows(plan))
    assert sorted(row["at"].astimezone(dt.UTC) for row in streamed) == expected
    assert adapter.calls == 1


@pytest.mark.parametrize("fold", [0, 1])
def test_same_dst_fold_instant_in_another_zone_refuses_duplicate_merge_key(fold: int) -> None:
    value = dt.datetime(2026, 11, 1, 1, 30, fold=fold, tzinfo=ZoneInfo("America/New_York"))
    adapter = _Rows(["at"], [(value,), (value.astimezone(dt.UTC),)])
    adapter.column_types = ["DateTime('America/New_York')"]
    plan = _clock_plan()
    plan = replace(
        plan,
        merge_spec=replace(
            plan.merge_spec,
            merge_key_requirements=(MergeKeyRequirement(0, ("at",)),),
        ),
    )
    with pytest.raises(ContractError) as error:
        Engine(adapters={Dialect.DUCKDB: adapter}, merge_engine=DuckDBMergeEngine()).run(plan)
    assert error.value.reason == "merge_key_uniqueness_violation"


def test_known_composite_merge_key_violation_rejects_before_custom_join() -> None:
    plan = _plan()
    cols = list(plan.fragments[0].columns)
    key_cols = ("status", "revenue")
    assert set(key_cols).issubset(cols)
    adapter = _Rows(cols, [("paid", 1), ("paid", 1)])
    merger = _Merge(list(plan.columns))
    requirement = MergeKeyRequirement(0, key_cols)
    plan = replace(plan, merge_spec=replace(plan.merge_spec, merge_key_requirements=(requirement,)))
    engine = Engine(adapters={Dialect.DUCKDB: adapter}, merge_engine=merger)

    with pytest.raises(ContractError) as raised:
        engine.run(plan)

    assert raised.value.reason == "merge_key_uniqueness_violation"
    assert adapter.calls == 1
    assert merger.calls == 0


def test_null_composite_keys_follow_declared_null_equality() -> None:
    plan = _plan()
    cols = list(plan.fragments[0].columns)
    key_cols = ("status", "revenue")
    assert set(key_cols).issubset(cols)
    requirement = MergeKeyRequirement(0, key_cols, nulls_equal=True)
    plan = replace(plan, merge_spec=replace(plan.merge_spec, merge_key_requirements=(requirement,)))
    adapter = _Rows(cols, [(None, 1), (None, 1)])
    merger = _Merge(list(plan.columns))
    engine = Engine(adapters={Dialect.DUCKDB: adapter}, merge_engine=merger)

    with pytest.raises(ContractError) as raised:
        engine.run(plan)

    assert raised.value.reason == "merge_key_uniqueness_violation"
    assert merger.calls == 0


def test_composite_null_keys_are_ignored_when_nulls_are_distinct() -> None:
    plan = _plan()
    cols = list(plan.fragments[0].columns)
    requirement = MergeKeyRequirement(0, ("status", "revenue"))
    plan = replace(
        plan,
        merge_spec=replace(plan.merge_spec, merge_key_requirements=(requirement,)),
    )
    adapter = _Rows(cols, [(None, 1), (None, 1)])
    merger = _Merge(list(plan.columns))

    result = Engine(adapters={Dialect.DUCKDB: adapter}, merge_engine=merger).run(plan)

    assert merger.calls == 1
    assert result.validation_evidence[0].status == "validated"


def test_duckdb_nan_values_compare_equal_for_merge_key_uniqueness() -> None:
    plan = _plan()
    cols = list(plan.fragments[0].columns)
    requirement = MergeKeyRequirement(0, ("status", "revenue"))
    plan = replace(
        plan,
        merge_spec=replace(plan.merge_spec, merge_key_requirements=(requirement,)),
    )
    adapter = _Rows(
        cols,
        [("paid", float("nan")), ("paid", float("nan"))],
        numeric_type="DOUBLE",
    )

    with pytest.raises(ContractError) as raised:
        Engine(
            adapters={Dialect.DUCKDB: adapter},
            merge_engine=_Merge(list(plan.columns)),
        ).run(plan)

    assert raised.value.reason == "merge_key_uniqueness_violation"
    assert adapter.calls == 1


def test_duckdb_integer_casts_are_applied_before_key_uniqueness_check() -> None:
    plan = _plan()
    cols = list(plan.fragments[0].columns)
    requirement = MergeKeyRequirement(0, ("status", "revenue"))
    plan = replace(
        plan,
        merge_spec=replace(plan.merge_spec, merge_key_requirements=(requirement,)),
    )
    adapter = _Rows(cols, [("paid", 1), ("paid", "1")])

    with pytest.raises(ContractError) as raised:
        Engine(
            adapters={Dialect.DUCKDB: adapter},
            merge_engine=_Merge(list(plan.columns)),
        ).run(plan)

    assert raised.value.reason == "merge_key_uniqueness_violation"


def test_uncheckable_explicit_merge_key_fails_before_custom_join() -> None:
    plan = _plan()
    cols = list(plan.fragments[0].columns)
    requirement = MergeKeyRequirement(0, ("status", "revenue"))
    plan = replace(
        plan,
        merge_spec=replace(plan.merge_spec, merge_key_requirements=(requirement,)),
    )
    adapter = _Rows(cols, [(["unhashable"], 1)])
    merger = _Merge(list(plan.columns))

    with pytest.raises(ContractError) as raised:
        Engine(adapters={Dialect.DUCKDB: adapter}, merge_engine=merger).run(plan)

    assert raised.value.reason == "merge_key_validation_uncheckable"
    assert merger.calls == 0


def test_no_materialized_merge_key_obligation_does_not_reject_unhashable_rows() -> None:
    plan = _plan()
    cols = list(plan.fragments[0].columns)
    adapter = _Rows(cols, [(["unhashable"], 1)])
    merger = _Merge(list(plan.columns))

    result = Engine(adapters={Dialect.DUCKDB: adapter}, merge_engine=merger).run(plan)

    assert merger.calls == 1
    assert result.validation_evidence == ()


@pytest.mark.parametrize("alias", ["facts.total", "facts.other"])
@pytest.mark.parametrize("clause", ["order", "having", "both", "real_total", "real_total_having"])
@pytest.mark.parametrize("nonemitted_alias", [False, True])
@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
def test_merge_output_clauses_keep_exact_qualified_looking_coordinates(
    alias: str, clause: str, nonemitted_alias: bool, mode: Literal["distributive", "raw_rows"]
) -> None:
    facts = Cube(
        name="facts",
        table="facts",
        alias="f",
        dialect=Dialect.POSTGRES,
        dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
        measures=[
            Measure(name="n", sql="*", agg="count"),
            Measure(name="total", sql="{f}.amount", agg="sum"),
        ],
        joins=[Join(to="cities", relationship="many_to_one", on="{f}.id = {c}.id")],
    )
    cities = Cube(
        name="cities",
        table="cities",
        alias="c",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{c}.id", type="number"),
            Dimension(name="city", sql="{c}.city", type="string"),
        ],
    )
    emitted_alias = "first" if nonemitted_alias else alias
    real_total = clause in {"real_total", "real_total_having"}
    plan = compile_federated_query(
        SemanticQuery(
            dimensions=["cities.city"],
            measures=["facts.n", "facts.total"],
            aliases=(
                {"first": "facts.n", alias: "facts.n"} if nonemitted_alias else {alias: "facts.n"}
            ),
            having=(
                [Filter(dimension="total", op="gte", values=[5])]
                if clause == "real_total_having"
                else [Filter(dimension=alias, op="gte", values=[2])]
                if clause in {"having", "both"}
                else []
            ),
            order=([] if clause == "having" else [("total" if real_total else alias, "desc")]),
            limit=1,
        ),
        {cube.name: cube for cube in (facts, cities)},
        mode=mode,
    )
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    # Materialized SQL aggregate results at the renderer's public boundary.
    # Delhi has more rows; Rome has the larger sum. Their sort orders disagree.
    fact_values: dict[str, list[Any]] = (
        {"id": [1, 1, 2]} if mode == "raw_rows" else {"id": [1, 2], "n": [2, 1], "total": [3, 6]}
    )
    city_values: dict[str, list[Any]] = {"id": [1, 2], "city": ["Delhi", "Rome"]}
    for artifact in (plan, restored):
        if mode == "raw_rows":
            total = next(
                measure
                for measure in artifact.merge_spec.measures
                if measure.output_name == "total"
            )
            assert total.source is not None
            fact_values[total.source.column_name] = [1, 2, 6]
        fragments: list[AdapterResult] = []
        for fragment in artifact.fragments:
            values = fact_values if fragment.dialect == Dialect.POSTGRES else city_values
            fragments.append(
                AdapterResult(
                    columns=fragment.columns,
                    rows=list(zip(*(values[column] for column in fragment.columns), strict=True)),
                    column_types=[
                        "VARCHAR" if column == "city" else "BIGINT" for column in fragment.columns
                    ],
                )
            )
        merged = DuckDBMergeEngine().merge(fragments, artifact.merge_spec)
        assert merged.columns == ["city", emitted_alias, "total"]
        assert list(merged.rows) == ([("Rome", 1, 6)] if real_total else [("Delhi", 2, 3)])
        assert [
            (meta.name, meta.kind, meta.storage_type, meta.masked) for meta in artifact.column_meta
        ] == [
            ("city", "dimension", "string", False),
            (emitted_alias, "measure", "integer", False),
            ("total", "measure", "number", False),
        ]
        assert [output.sql_alias for output in artifact.analysis.outputs] == merged.columns
        assert artifact.analysis.result is not None
        nodes = {node.node_id: node for node in artifact.analysis.nodes}
        if clause == "having":
            assert artifact.analysis.result.order == ()
            assert artifact.merge_spec.order_by == []
        else:
            ((ordered_id, direction),) = artifact.analysis.result.order
            assert nodes[ordered_id].catalog_ref == ("facts.total" if real_total else "facts.n")
            assert direction == "desc"
            assert artifact.merge_spec.order_by == [
                ("total" if real_total else emitted_alias, "desc")
            ]
        if clause in {"having", "both", "real_total_having"}:
            (predicate_id,) = artifact.analysis.result.predicate_ids
            assert nodes[nodes[predicate_id].operand_ids[0]].catalog_ref == (
                "facts.total" if real_total else "facts.n"
            )
            assert artifact.merge_spec.having[0].dimension == (
                "total" if real_total else emitted_alias
            )


@pytest.mark.parametrize(
    ("clause", "coordinate"),
    [
        ("having", "orders.revenue"),
        ("having", "unknown.revenue"),
        ("having", "status"),
        ("order", "orders.status"),
        ("order", "unknown.status"),
    ],
)
def test_merge_renderer_rejects_stale_or_wrong_role_output_coordinates(
    clause: str, coordinate: str
) -> None:
    plan = _plan()
    spec = replace(
        plan.merge_spec,
        having=[Filter(dimension=coordinate, op="gt", values=[2])] if clause == "having" else [],
        order_by=[(coordinate, "desc")] if clause == "order" else [],
    )
    restored = FederatedPlan.model_validate(
        json.loads(json.dumps(replace(plan, merge_spec=spec).model_dump()))
    )
    for artifact in (spec, restored.merge_spec):
        with pytest.raises(ValueError, match="not a selected"):
            render_merge_sql(artifact)


@pytest.mark.parametrize("mode", ["distributive", "raw_rows"])
@pytest.mark.parametrize("shape", ["eq", "membership", "mixed-or"])
def test_exact_decimal_wire_executes_at_materialized_merge_boundary(
    mode: Literal["distributive", "raw_rows"], shape: str
) -> None:
    high = DecimalLiteral(value="9007199254740993.100000000000000001")
    lower = DecimalLiteral(value="9007199254740992.999999999999999999")
    upper = Decimal("9007199254740993.100000000000000002")
    lookup = Cube(
        name="numbers",
        table="numbers",
        alias="p",
        dialect=Dialect.POSTGRES,
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{p}.id", type="number"),
            Dimension(name="value", sql="{p}.value", type="number"),
        ],
    )
    facts = Cube(
        name="facts",
        table="facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="id", sql="{f}.id", type="number")],
        measures=[Measure(name="n", sql="*", agg="count")],
        joins=[Join(to=lookup.name, on="{f}.id = {p}.id", relationship="many_to_one")],
    )
    leaf = Filter(
        dimension="numbers.value",
        op="in" if shape == "membership" else "eq",
        values=[high, lower] if shape == "membership" else [high],
    )
    # A primary disjunct prevents pushdown; this test supplies the real
    # materialized fragment boundary, not a stand-in source SQL dialect.
    query = SemanticQuery(
        dimensions=["facts.id"],
        measures=["facts.n"],
        where=BoolExpr(
            op="or",
            children=[
                leaf,
                Filter(dimension="facts.id", op="eq", values=[99 if shape == "mixed-or" else -1]),
            ],
        ),
    )
    plan = compile_federated_query(query, {cube.name: cube for cube in (facts, lookup)}, mode=mode)
    restored = FederatedPlan.model_validate(json.loads(json.dumps(plan.model_dump())))
    assert restored == plan
    ids = [1, 1, 2, 3, 4, 99] if mode == "raw_rows" else [1, 2, 3, 4, 99]
    counts = [1] * 6 if mode == "raw_rows" else [2, 1, 1, 1, 1]
    lookup_values: dict[str, list[Any]] = {
        "id": [1, 2, 3, 4],
        "value": [Decimal(high.value), upper, Decimal(lower.value), None],
    }
    for artifact in (plan, restored):
        fragments: list[AdapterResult] = []
        for fragment in artifact.fragments:
            values = (
                {column: ids if column == "id" else counts for column in fragment.columns}
                if fragment.dialect == Dialect.DUCKDB
                else lookup_values
            )
            fragments.append(
                AdapterResult(
                    columns=fragment.columns,
                    rows=list(zip(*(values[column] for column in fragment.columns), strict=True)),
                    column_types=[
                        "DECIMAL(38,18)" if column == "value" else "BIGINT"
                        for column in fragment.columns
                    ],
                )
            )
        _sql, params = render_merge_sql(artifact.merge_spec)
        exact_params = [value for value in params.values() if isinstance(value, Decimal)]
        assert [value.as_tuple() for value in exact_params] == [
            Decimal(value.value).as_tuple()
            for value in leaf.values
            if isinstance(value, DecimalLiteral)
        ]
        result = DuckDBMergeEngine().merge(fragments, artifact.merge_spec)
        expected = (
            [(1, 2), (3, 1)]
            if shape == "membership"
            else ([(1, 2), (99, 1)] if shape == "mixed-or" else [(1, 2)])
        )
        assert sorted(result.rows, key=lambda row: row[0]) == expected


def test_observed_fact_presence_renders_a_non_null_source_predicate() -> None:
    plan = _plan()
    spec = replace(
        plan.merge_spec,
        observed_fact_sources=(FragmentColumn(0, "status"),),
    )

    sql, _ = render_merge_sql(spec)

    assert '"f0"."status"' in sql
    assert "IS NULL" in sql or "IS NOT NULL" in sql
    assert "COUNT(" not in sql


def test_cache_retains_validation_evidence_for_the_cached_rows() -> None:
    plan = _plan()
    requirement = MergeKeyRequirement(0, ("status",))
    plan = replace(
        plan,
        merge_spec=replace(plan.merge_spec, merge_key_requirements=(requirement,)),
    )
    adapter = _Rows(list(plan.columns), [("paid", 1), ("pending", 2)])
    engine = Engine(adapters={Dialect.DUCKDB: adapter}, cache_size=2)
    first = engine.run(plan)
    cached = engine.run(plan)
    assert first.validation_evidence[0].status == "validated"
    assert cached.validation_evidence == first.validation_evidence
    assert cached.rows == [("paid", 1), ("pending", 2)]
    assert adapter.calls == 1


@pytest.mark.parametrize(
    ("declared_type", "values"),
    [
        ("INTEGER", [1, 1]),
        ("HUGEINT", [2**70, 2**70]),
        ("DECIMAL(12,2)", [Decimal("1.0"), Decimal("1.00")]),
    ],
    ids=["declared-integer", "declared-hugeint", "decimal-scale-equivalence"],
)
def test_declared_numeric_merge_keys_use_duckdb_value_semantics(
    declared_type: str,
    values: list[Any],
) -> None:
    plan = _plan()
    columns = list(plan.fragments[0].columns)
    requirement = MergeKeyRequirement(0, ("status", "revenue"))
    plan = replace(
        plan,
        merge_spec=replace(plan.merge_spec, merge_key_requirements=(requirement,)),
    )
    physical_types = [declared_type if column == "revenue" else "VARCHAR" for column in columns]

    class TypedRows:
        def execute(self, sql: str, params: Any) -> AdapterResult:
            return AdapterResult(
                columns=columns,
                rows=[("paid", value) for value in values],
                column_types=physical_types,
            )

    with pytest.raises(ContractError) as raised:
        Engine(
            adapters={Dialect.DUCKDB: TypedRows()},
            merge_engine=_Merge(list(plan.columns)),
        ).run(plan)

    assert raised.value.reason == "merge_key_uniqueness_violation"
