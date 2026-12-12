"""Public aggregation-input contracts, including hidden and legacy artifacts."""

from __future__ import annotations

import json

import pytest
from semql import CatalogContext, Cube, Dialect, Dimension, Measure, SemanticQuery, compile_query
from semql.analysis import SemanticAnalysis, SemanticNode, SemanticPopulation, compare_analysis
from semql.compile import CompiledQuery
from semql.errors import ContractError


def _compiled() -> CompiledQuery:
    cube = Cube(
        name="models",
        table="models",
        alias="m",
        dialect=Dialect.DUCKDB,
        primary_key="id",
        dimensions=[Dimension(name="id", sql="{m}.id", type="number")],
        measures=[
            Measure(name="mean", sql="{m}.capacity", agg="avg"),
            Measure(name="distinct_capacity", sql="{m}.capacity", agg="count_distinct"),
            Measure(name="minimum", sql="{m}.capacity", agg="min"),
            Measure(name="maximum", sql="{m}.capacity", agg="max"),
            Measure(name="restricted", sql="{m}.capacity", agg="avg", filter="{m}.secret = 7341"),
            Measure(name="rate", sql="", agg="ratio", numerator="restricted", denominator="mean"),
        ],
    )
    return compile_query(
        SemanticQuery(
            measures=["models.rate", "models.distinct_capacity", "models.minimum", "models.maximum"]
        ),
        {cube.name: cube},
        catalog_context=CatalogContext(namespace="aggregation", semantic_revision="1"),
    )


def _replace_node(analysis: SemanticAnalysis, node: SemanticNode) -> SemanticAnalysis:
    return analysis.model_copy(
        update={
            "nodes": tuple(node if old.node_id == node.node_id else old for old in analysis.nodes)
        }
    )


def test_public_round_trip_preserves_hidden_ownership_weighting_and_filtered_population() -> None:
    compiled = _compiled()
    restored = CompiledQuery.model_validate(json.loads(json.dumps(compiled.model_dump())))
    assert restored.analysis == compiled.analysis
    analysis = restored.analysis
    assert "aggregation_inputs" in analysis.required_semantics
    nodes = {node.catalog_ref: node for node in analysis.nodes}
    assert {node.source_ref for node in analysis.nodes} == {"models"}
    assert {node.grain_refs for node in analysis.nodes} == {()}
    assert nodes["models.rate"].weighting == "operand_defined"
    assert nodes["models.mean"].weighting == "row_occurrences"
    assert nodes["models.distinct_capacity"].weighting == "distinct_values"
    assert nodes["models.minimum"].weighting == "duplicate_insensitive"
    assert nodes["models.maximum"].weighting == "duplicate_insensitive"
    assert set(nodes["models.rate"].operand_ids) == {
        nodes["models.mean"].node_id,
        nodes["models.restricted"].node_id,
    }
    populations = {population.population_id: population for population in analysis.populations}
    restricted = populations[nodes["models.restricted"].population_ref or ""]
    common = populations[nodes["models.mean"].population_ref or ""]
    assert restricted.policy_refs == (*common.policy_refs, "catalog:models.restricted:filter")
    assert restricted.predicate_ids == common.predicate_ids
    assert restricted.source_refs == common.source_refs
    assert "7341" not in analysis.model_dump_json()
    assert "secret" not in analysis.model_dump_json()
    assert compare_analysis(compiled.analysis, analysis, scope="result").outcome == "equivalent"


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize(
    "change",
    [
        {"weighting": None},
        {"weighting": "entity_once"},
        {"source_ref": None},
        {"population_ref": None},
    ],
)
def test_missing_or_unknown_required_inputs_never_certify_even_hidden_nodes(
    hidden: bool, change: dict[str, object]
) -> None:
    analysis = _compiled().analysis
    ref = "models.mean" if hidden else "models.rate"
    node = next(node for node in analysis.nodes if node.catalog_ref == ref)
    changed = _replace_node(analysis, node.model_copy(update=change))
    for left, right in ((analysis, changed), (changed, changed)):
        assert compare_analysis(left, right).outcome == "not_established"


@pytest.mark.parametrize(
    "change",
    [
        {"source_ref": "other_models"},
        {"weighting": "distinct_values"},
        {"grain_refs": ("models.id",)},
    ],
)
def test_known_locality_weighting_and_output_grouping_changes_are_meaningful(
    change: dict[str, object],
) -> None:
    analysis = _compiled().analysis
    hidden = next(node for node in analysis.nodes if node.catalog_ref == "models.mean")
    changed = _replace_node(analysis, hidden.model_copy(update=change))
    assert compare_analysis(analysis, changed).outcome == "different"


def test_legacy_comparison_is_retained_but_cannot_prove_new_input_contracts() -> None:
    analysis = _compiled().analysis
    legacy = analysis.model_copy(
        update={
            "required_semantics": (),
            "nodes": tuple(
                node.model_copy(update={"source_ref": None, "weighting": None})
                for node in analysis.nodes
            ),
        }
    )
    assert compare_analysis(legacy, legacy).outcome == "equivalent"
    for left, right in ((analysis, legacy), (legacy, analysis)):
        assert compare_analysis(left, right).outcome == "not_established"
    unmarked = analysis.model_copy(update={"required_semantics": ()})
    assert compare_analysis(unmarked, unmarked).outcome == "not_established"
    future = analysis.model_copy(update={"required_semantics": ("aggregation_inputs_v2",)})
    assert compare_analysis(future, future).outcome == "not_established"


def _union_analysis() -> SemanticAnalysis:
    analysis = _compiled().analysis
    common = analysis.populations[0]
    return analysis.model_copy(
        update={
            "populations": (
                common.model_copy(
                    update={
                        "inclusion": "observed_facts",
                        "input_population_refs": ("first", "second"),
                    }
                ),
                *analysis.populations[1:],
                SemanticPopulation(
                    population_id="first", inclusion="query_rows", source_refs=("fact_a",)
                ),
                SemanticPopulation(
                    population_id="second", inclusion="query_rows", source_refs=("fact_b",)
                ),
            )
        }
    )


def test_union_population_local_ids_and_input_order_do_not_define_meaning() -> None:
    analysis = _union_analysis()
    renamed = analysis.model_copy(
        update={
            "populations": tuple(
                population.model_copy(
                    update={
                        "population_id": {"first": "x", "second": "y"}.get(
                            population.population_id, population.population_id
                        ),
                        "input_population_refs": ("y", "x")
                        if population.input_population_refs
                        else (),
                    }
                )
                for population in analysis.populations
            )
        }
    )
    restored = SemanticAnalysis.model_validate_json(renamed.model_dump_json())
    assert compare_analysis(analysis, restored, scope="result").outcome == "equivalent"
    changed = analysis.model_copy(
        update={
            "populations": tuple(
                population.model_copy(update={"source_refs": ("other_fact",)})
                if population.population_id == "second"
                else population
                for population in analysis.populations
            )
        }
    )
    assert compare_analysis(analysis, changed).outcome == "different"


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("inclusion", ["future_union", "intersection"])
def test_unknown_population_operation_cannot_certify(hidden: bool, inclusion: str) -> None:
    analysis = _union_analysis()
    target = "first" if hidden else "p1"
    changed = analysis.model_copy(
        update={
            "populations": tuple(
                population.model_copy(update={"inclusion": inclusion})
                if population.population_id == target
                else population
                for population in analysis.populations
            )
        }
    )
    assert compare_analysis(changed, changed).outcome == "not_established"


@pytest.mark.parametrize("defect", ["dangling", "cycle", "hidden_cycle"])
def test_union_reference_integrity_includes_unprojected_populations(defect: str) -> None:
    analysis = _union_analysis()
    hidden = SemanticPopulation(
        population_id="hidden", inclusion="observed_facts", input_population_refs=("hidden",)
    )
    if defect == "hidden_cycle":
        populations = (*analysis.populations, hidden)
    else:
        populations = tuple(
            population.model_copy(
                update={"input_population_refs": ("missing" if defect == "dangling" else "p1",)}
            )
            if population.population_id == "p1"
            else population
            for population in analysis.populations
        )
    changed = analysis.model_copy(update={"populations": populations})
    with pytest.raises(ContractError) as error:
        compare_analysis(changed, changed)
    assert error.value.reason == (
        "dangling_population_reference" if defect == "dangling" else "cyclic_semantic_graph"
    )


@pytest.mark.parametrize("weighting", [None, "entity_once"])
def test_unreferenced_aggregate_inputs_are_not_ignored(weighting: str | None) -> None:
    analysis = _compiled().analysis
    orphan = SemanticNode(
        node_id="orphan",
        kind="aggregate",
        aggregate="sum",
        catalog_ref="models.unprojected",
        source_ref="models",
        population_ref="p1",
        weighting=weighting,
    )
    changed = analysis.model_copy(update={"nodes": (*analysis.nodes, orphan)})
    assert compare_analysis(changed, changed).outcome == "not_established"


@pytest.mark.parametrize("inclusion", ["query_rows", "observed_facts"])
def test_required_population_operators_need_their_inputs(inclusion: str) -> None:
    analysis = _union_analysis()
    changed = analysis.model_copy(
        update={
            "populations": tuple(
                population.model_copy(
                    update={
                        "inclusion": inclusion,
                        "input_population_refs": ("first",) if inclusion == "query_rows" else (),
                    }
                )
                if population.population_id == "p1"
                else population
                for population in analysis.populations
            )
        }
    )
    assert compare_analysis(changed, changed).outcome == "not_established"


def test_legacy_unknown_population_operation_is_not_certified() -> None:
    analysis = _compiled().analysis
    legacy = analysis.model_copy(
        update={
            "required_semantics": (),
            "nodes": tuple(node.model_copy(update={"weighting": None}) for node in analysis.nodes),
            "populations": tuple(
                population.model_copy(update={"inclusion": "future_union"})
                for population in analysis.populations
            ),
        }
    )
    assert compare_analysis(legacy, legacy).outcome == "not_established"


@pytest.mark.parametrize("weighting", [None, "entity_once"])
def test_inline_arithmetic_requires_known_operand_defined_inputs(weighting: str | None) -> None:
    from semql import InlineDerived

    cube = Cube(
        name="facts",
        table="facts",
        alias="f",
        dialect=Dialect.DUCKDB,
        measures=[
            Measure(name="amount", sql="{f}.amount", agg="sum"),
            Measure(name="n", sql="*", agg="count"),
        ],
    )
    analysis = compile_query(
        SemanticQuery(
            measures=["facts.amount"],
            derived_measures=[
                InlineDerived(name="rate", op="ratio", operands=["facts.amount", "facts.n"])
            ],
        ),
        {cube.name: cube},
        catalog_context=CatalogContext(namespace="aggregation", semantic_revision="1"),
    ).analysis
    inline = next(node for node in analysis.nodes if node.kind == "arithmetic")
    assert inline.weighting == "operand_defined"
    changed = _replace_node(analysis, inline.model_copy(update={"weighting": weighting}))
    assert compare_analysis(analysis, changed).outcome == "not_established"


def test_population_join_round_trip_and_join_kind_change_aggregate_meaning() -> None:
    from semql.analysis import SemanticJoin

    analysis = _compiled().analysis
    inner = SemanticJoin(
        source_ref="models", target_ref="events", kind="inner", relationship="one_to_many"
    )
    joined = analysis.model_copy(
        update={
            "joins": (inner,),
            "populations": tuple(
                population.model_copy(
                    update={"source_refs": ("models", "events"), "joins": (inner,)}
                )
                for population in analysis.populations
            ),
        }
    )
    restored = SemanticAnalysis.model_validate_json(joined.model_dump_json())
    assert compare_analysis(joined, restored, scope="result").outcome == "equivalent"
    for kind in ("left", "right", "full"):
        changed = joined.model_copy(
            update={
                "populations": tuple(
                    population.model_copy(
                        update={"joins": (inner.model_copy(update={"kind": kind}),)}
                    )
                    for population in joined.populations
                )
            }
        )
        # Input populations differ even when top-level joins are left untouched.
        assert compare_analysis(joined, changed).outcome == "different"


@pytest.mark.parametrize("defect", ["unknown_kind", "unknown_relationship", "missing", "unmarked"])
def test_population_join_unknown_or_missing_input_semantics_fail_closed(defect: str) -> None:
    from semql.analysis import SemanticJoin

    analysis = _compiled().analysis
    join = SemanticJoin(
        source_ref="models",
        target_ref="events",
        kind="future_join" if defect == "unknown_kind" else "left",
        relationship="future_relationship" if defect == "unknown_relationship" else "one_to_many",
    )
    changed = analysis.model_copy(
        update={
            "populations": tuple(
                population.model_copy(
                    update={
                        "source_refs": ("models", "events"),
                        "joins": () if defect == "missing" else (join,),
                    }
                )
                for population in analysis.populations
            ),
            "required_semantics": () if defect == "unmarked" else analysis.required_semantics,
            "nodes": tuple(
                node.model_copy(update={"weighting": None}) if defect == "unmarked" else node
                for node in analysis.nodes
            ),
        }
    )
    assert compare_analysis(changed, changed).outcome == "not_established"


def test_unprojected_population_unknown_join_kind_is_not_ignored() -> None:
    from semql.analysis import SemanticJoin

    analysis = _compiled().analysis
    hidden = SemanticPopulation(
        population_id="hidden",
        inclusion="query_rows",
        source_refs=("models", "events"),
        joins=(
            SemanticJoin(
                source_ref="models",
                target_ref="events",
                kind="future_join",
                relationship="one_to_many",
            ),
        ),
    )
    changed = analysis.model_copy(update={"populations": (*analysis.populations, hidden)})
    assert compare_analysis(changed, changed).outcome == "not_established"


@pytest.mark.parametrize(("kind", "reverse_kind"), [("inner", "inner"), ("left", "right")])
def test_population_join_direction_normalizes_outer_side_and_relationship_together(
    kind: str, reverse_kind: str
) -> None:
    from semql.analysis import SemanticJoin

    analysis = _compiled().analysis
    forward = SemanticJoin(
        source_ref="models", target_ref="events", kind=kind, relationship="one_to_many"
    )
    reverse = SemanticJoin(
        source_ref="events", target_ref="models", kind=reverse_kind, relationship="many_to_one"
    )

    def with_join(join: SemanticJoin) -> SemanticAnalysis:
        return analysis.model_copy(
            update={
                "joins": (join,),
                "populations": tuple(
                    population.model_copy(
                        update={"source_refs": ("models", "events"), "joins": (join,)}
                    )
                    for population in analysis.populations
                ),
            }
        )

    assert compare_analysis(with_join(forward), with_join(reverse), scope="result").outcome == (
        "equivalent"
    )


def test_required_population_source_locality_cannot_be_missing() -> None:
    analysis = _compiled().analysis
    changed = analysis.model_copy(
        update={
            "populations": tuple(
                population.model_copy(update={"source_refs": ()})
                for population in analysis.populations
            )
        }
    )
    assert compare_analysis(changed, changed).outcome == "not_established"
