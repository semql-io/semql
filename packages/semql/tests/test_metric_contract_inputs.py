"""Metric proofs consume the same input-aware vocabulary as comparison."""

import dataclasses

import pytest
from semql import (
    Catalog,
    Cube,
    Dialect,
    Dimension,
    Filter,
    Join,
    Measure,
    MetricContract,
    ProofStatus,
    Segment,
    SemanticAnalysis,
    SemanticExpectations,
    SemanticNode,
    SemanticQuery,
    TimeDimension,
    check_semantics,
)
from semql.analysis import SemanticJoin
from semql.contracts import SemanticCheck


def _catalog(**requirements: object) -> Catalog:
    users = Cube(
        name="users",
        table="users",
        alias="u",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        dimensions=[Dimension(name="id", sql="{u}.id", type="number")],
        time_dimensions=[TimeDimension(name="created", sql="{u}.created", type="date")],
        segments=[Segment(name="active", sql="{u}.active")],
    )
    facts = [
        Cube(
            name=name,
            table=name,
            alias=alias,
            dialect=Dialect.DUCKDB,
            measures=[Measure(name="count", sql="*", agg="count")],
            dimensions=[Dimension(name="user_id", sql=f"{{{alias}}}.user_id", type="number")],
            time_dimensions=[
                TimeDimension(name="created", sql=f"{{{alias}}}.created", type="date")
            ],
            segments=[Segment(name="paid", sql=f"{{{alias}}}.paid")],
            joins=[
                Join(to="users", relationship="many_to_one", on=f"{{{alias}}}.user_id = {{u}}.id")
            ],
        )
        for name, alias in (("orders", "o"), ("reviews", "r"))
    ]
    contract = MetricContract.model_validate(
        {"reference": "orders.count", "revision": "r1", **requirements}
    )
    return Catalog([users, *facts], metric_contracts={contract.reference: contract})


def _query(*filters: Filter) -> SemanticQuery:
    return SemanticQuery(
        measures=["orders.count", "reviews.count"], dimensions=["users.id"], filters=filters
    )


def _status(report: SemanticCheck, code: str) -> ProofStatus:
    return next(
        item.status for item in (*report.obligations, *report.alignment) if item.code == code
    )


def test_compiled_union_retains_known_contract_and_catalog_proofs() -> None:
    catalog = _catalog(required_dimensions=("users.id",))
    compiled = catalog.compile(_query())
    assert compiled.analysis.required_semantics == ("aggregation_inputs",)
    report = catalog.check_semantics(compiled)
    assert report.accepted
    assert report.structural_validity == ProofStatus.PROVED
    assert _status(report, "analysis_coverage") == ProofStatus.PROVED
    assert _status(report, "required_grain") == ProofStatus.PROVED


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize(
    "change",
    [
        {"source_ref": None},
        {"weighting": None},
        {"weighting": "entity_once"},
        {"population_ref": None},
        {"aggregate": "future_aggregate"},
    ],
)
def test_catalog_never_certifies_missing_or_unknown_metric_inputs(
    hidden: bool, change: dict[str, object]
) -> None:
    catalog = _catalog()
    compiled = catalog.compile(_query())
    analysis = compiled.analysis
    target = next(node for node in analysis.nodes if node.catalog_ref == "orders.count")
    changed = target.model_copy(update=change)
    if hidden:
        nodes = (*analysis.nodes, changed.model_copy(update={"node_id": "hidden"}))
    else:
        nodes = tuple(
            changed if node.node_id == target.node_id else node for node in analysis.nodes
        )
    report = catalog.check_semantics(
        dataclasses.replace(compiled, analysis=analysis.model_copy(update={"nodes": nodes}))
    )
    assert report.structural_validity == ProofStatus.PROVED
    assert _status(report, "analysis_coverage") == ProofStatus.NOT_ESTABLISHED
    assert not report.accepted


@pytest.mark.parametrize(
    "defect",
    ["operation", "union_inputs", "source", "join_kind", "relationship", "join_inputs", "marker"],
)
def test_unknown_or_missing_population_input_meaning_is_not_a_structural_error(defect: str) -> None:
    catalog = _catalog()
    analysis = catalog.compile(_query()).analysis
    root = next(p for p in analysis.populations if p.inclusion == "observed_facts")
    child = next(p for p in analysis.populations if p.inclusion == "query_rows")
    if defect == "marker":
        changed = analysis.model_copy(update={"required_semantics": ()})
    else:
        target = root if defect in {"operation", "union_inputs"} else child
        join = SemanticJoin(
            source_ref="orders", target_ref="users", kind="inner", relationship="many_to_one"
        )
        defects: dict[str, dict[str, object]] = {
            "operation": {"inclusion": "intersection"},
            "union_inputs": {"input_population_refs": ()},
            "source": {"source_refs": ()},
            "join_kind": {"joins": (join.model_copy(update={"kind": "future_join"}),)},
            "relationship": {
                "joins": (join.model_copy(update={"relationship": "future_relationship"}),)
            },
            "join_inputs": {"joins": ()},
        }
        changed = analysis.model_copy(
            update={
                "populations": tuple(
                    population.model_copy(update=defects[defect])
                    if population.population_id == target.population_id
                    else population
                    for population in analysis.populations
                )
            }
        )
    report = check_semantics(changed, catalog.metric_contracts)
    assert report.structural_validity == ProofStatus.PROVED
    assert _status(report, "analysis_coverage") == ProofStatus.NOT_ESTABLISHED
    assert not report.accepted


@pytest.mark.parametrize("edge", ["dangling", "cycle", "hidden_cycle"])
def test_invalid_union_lineage_is_structurally_disproved(edge: str) -> None:
    catalog = _catalog()
    analysis = catalog.compile(_query()).analysis
    root = next(p for p in analysis.populations if p.inclusion == "observed_facts")
    changed_root = root.model_copy(
        update={"input_population_refs": ("missing" if edge == "dangling" else root.population_id,)}
    )
    if edge == "hidden_cycle":
        hidden = changed_root.model_copy(
            update={"population_id": "hidden", "input_population_refs": ("hidden",)}
        )
        populations = (*analysis.populations, hidden)
    else:
        populations = tuple(
            changed_root if population.population_id == root.population_id else population
            for population in analysis.populations
        )
    report = check_semantics(
        analysis.model_copy(update={"populations": populations}), catalog.metric_contracts
    )
    assert report.structural_validity == ProofStatus.DISPROVED
    assert not report.accepted


def _with_segment(
    analysis: SemanticAnalysis, reference: str, sources: tuple[str, ...]
) -> SemanticAnalysis:
    node = SemanticNode(
        node_id="named-segment", kind="predicate", aggregate="segment", catalog_ref=reference
    )
    return analysis.model_copy(
        update={
            "nodes": (*analysis.nodes, node),
            "populations": tuple(
                population.model_copy(
                    update={"predicate_ids": (*population.predicate_ids, node.node_id)}
                )
                if population.inclusion == "query_rows"
                and any(source in population.source_refs for source in sources)
                else population
                for population in analysis.populations
            ),
        }
    )


@pytest.mark.parametrize("all_inputs", [False, True])
def test_required_union_segment_needs_every_input_but_metric_uses_own_population(
    all_inputs: bool,
) -> None:
    catalog = _catalog(required_segments=("users.active",))
    analysis = _with_segment(
        catalog.compile(_query()).analysis,
        "users.active",
        ("orders", "reviews") if all_inputs else ("orders",),
    )
    expectations = SemanticExpectations(
        required_segments=("users.active",),
        origin="independently_confirmed",
        evidence_ref="request:active",
    )
    report = check_semantics(
        analysis, catalog.metric_contracts, expectations, require_confirmed_intent=True
    )
    assert _status(report, "required_population") == ProofStatus.PROVED
    expected = ProofStatus.PROVED if all_inputs else ProofStatus.DISPROVED
    assert _status(report, "intent_required_segments") == expected
    assert report.accepted is all_inputs
    reviews_contract = MetricContract(
        reference="reviews.count", revision="r1", required_segments=("users.active",)
    )
    reviews = check_semantics(analysis, {reviews_contract.reference: reviews_contract})
    assert _status(reviews, "required_population") == expected
    root = next(p for p in analysis.populations if p.inclusion == "observed_facts")
    union_metric = analysis.model_copy(
        update={
            "nodes": tuple(
                node.model_copy(update={"population_ref": root.population_id})
                if node.catalog_ref == "orders.count"
                else node
                for node in analysis.nodes
            )
        }
    )
    union_report = check_semantics(union_metric, catalog.metric_contracts)
    assert _status(union_report, "required_population") == expected


def test_forbidden_union_child_is_visible_globally_not_borrowed_by_another_fact() -> None:
    catalog = _catalog(forbidden_segments=("reviews.paid",))
    analysis = _with_segment(catalog.compile(_query()).analysis, "reviews.paid", ("reviews",))
    expectations = SemanticExpectations(
        forbidden_segments=("reviews.paid",),
        origin="independently_confirmed",
        evidence_ref="request:unfiltered",
    )
    report = check_semantics(
        analysis, catalog.metric_contracts, expectations, require_confirmed_intent=True
    )
    assert _status(report, "forbidden_population") == ProofStatus.PROVED
    assert _status(report, "intent_forbidden_segments") == ProofStatus.DISPROVED
    assert not report.accepted
    reviews_contract = MetricContract(
        reference="reviews.count", revision="r1", forbidden_segments=("reviews.paid",)
    )
    reviews = check_semantics(analysis, {reviews_contract.reference: reviews_contract})
    assert _status(reviews, "forbidden_population") == ProofStatus.DISPROVED
    root = next(p for p in analysis.populations if p.inclusion == "observed_facts")
    union_metric = analysis.model_copy(
        update={
            "nodes": tuple(
                node.model_copy(update={"population_ref": root.population_id})
                if node.catalog_ref == "orders.count"
                else node
                for node in analysis.nodes
            )
        }
    )
    union_report = check_semantics(union_metric, catalog.metric_contracts)
    assert _status(union_report, "forbidden_population") == ProofStatus.DISPROVED


@pytest.mark.parametrize("both_inputs", [False, True])
def test_compiled_temporal_fact_inputs_do_not_prove_global_time_absence(both_inputs: bool) -> None:
    catalog = _catalog(required_time_axis=True, permitted_time_axes=("orders.created",))
    filters = [Filter(dimension="orders.created", op="gte", values=["2026-01-01"])]
    if both_inputs:
        filters.append(Filter(dimension="reviews.created", op="gte", values=["2026-01-01"]))
    analysis = catalog.compile(_query(*filters)).analysis
    expectations = SemanticExpectations(
        time_axis="orders.created",
        origin="independently_confirmed",
        evidence_ref="request:orders-time",
    )
    report = check_semantics(
        analysis, catalog.metric_contracts, expectations, require_confirmed_intent=True
    )
    assert _status(report, "analysis_coverage") == ProofStatus.PROVED
    assert _status(report, "time_axis_required") == ProofStatus.PROVED
    assert _status(report, "time_axis") == ProofStatus.PROVED
    assert _status(report, "intent_time_axis") == ProofStatus.NOT_ESTABLISHED
    assert not report.accepted
    reviews_contract = MetricContract(
        reference="reviews.count", revision="r1", permitted_time_axes=()
    )
    reviews = check_semantics(analysis, {reviews_contract.reference: reviews_contract})
    assert _status(reviews, "time_axis") == (
        ProofStatus.DISPROVED if both_inputs else ProofStatus.PROVED
    )
    root = next(p for p in analysis.populations if p.inclusion == "observed_facts")
    union_metric = analysis.model_copy(
        update={
            "nodes": tuple(
                node.model_copy(update={"population_ref": root.population_id})
                if node.catalog_ref == "orders.count"
                else node
                for node in analysis.nodes
            )
        }
    )
    no_time = MetricContract(
        reference="orders.count",
        revision="r1",
        permitted_time_axes=(),
        permitted_granularities=(None,),
    )
    absence = check_semantics(union_metric, {no_time.reference: no_time})
    assert _status(absence, "time_axis") == ProofStatus.NOT_ESTABLISHED
    assert _status(absence, "time_granularity") == ProofStatus.NOT_ESTABLISHED
    assert not absence.accepted


def test_uniform_union_temporal_axis_remains_provable() -> None:
    catalog = _catalog()
    analysis = catalog.compile(
        _query(Filter(dimension="users.created", op="gte", values=["2026-01-01"]))
    ).analysis
    expectations = SemanticExpectations(
        time_axis="users.created",
        origin="independently_confirmed",
        evidence_ref="request:bridge-time",
    )
    report = check_semantics(
        analysis, catalog.metric_contracts, expectations, require_confirmed_intent=True
    )
    assert _status(report, "intent_time_axis") == ProofStatus.PROVED
    assert report.accepted


def test_legacy_metric_proofs_remain_available_without_new_input_claims() -> None:
    catalog = _catalog()
    analysis = catalog.compile(SemanticQuery(measures=["orders.count"])).analysis
    legacy = analysis.model_copy(
        update={
            "required_semantics": (),
            "nodes": tuple(
                node.model_copy(update={"weighting": None, "source_ref": None})
                for node in analysis.nodes
            ),
        }
    )
    report = check_semantics(legacy, catalog.metric_contracts)
    assert report.structural_validity == ProofStatus.PROVED
    assert report.accepted
