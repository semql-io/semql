"""Materialized merge obligations and symmetric population rendering."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from semql import Cube, Dialect, Dimension, Measure, SemanticQuery, compile_federated_query
from semql.errors import ContractError
from semql.federate import FragmentColumn, MergeKeyRequirement
from semql_engine import AdapterResult, DuckDBMergeEngine, Engine
from semql_engine.merge import render_merge_sql


def _clock_plan() -> Any:
    cube = Cube(
        name="clocks",
        table="clocks",
        alias="c",
        dialect=Dialect.DUCKDB,
        dimensions=[Dimension(name="at", sql="{c}.at", type="time")],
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
