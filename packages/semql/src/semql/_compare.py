"""Structured comparison of semantic descriptors, not executable SQL or local IDs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Literal, cast

from pydantic import BaseModel

from semql.errors import ContractError

if TYPE_CHECKING:
    from semql.analysis import Comparison, ComparisonScope, SemanticAnalysis


class _UnknownSemantics(Exception):
    """A well-formed artifact uses a semantic vocabulary this reader cannot prove."""


_KINDS = frozenset({"aggregate", "dimension", "time", "arithmetic", "comparison", "predicate"})
_AGGREGATES = frozenset(
    {
        "sum",
        "count",
        "count_distinct",
        "avg",
        "min",
        "max",
        "median",
        "p75",
        "p90",
        "p95",
        "ratio",
    }
)
_ARITHMETIC = frozenset({"sum", "diff", "ratio"})
_WEIGHTINGS = frozenset(
    {"row_occurrences", "distinct_values", "duplicate_insensitive", "operand_defined"}
)
_PREDICATES = frozenset(
    {
        "eq",
        "neq",
        "in",
        "not_in",
        "gt",
        "lt",
        "gte",
        "lte",
        "contains",
        "is_null",
        "not_null",
        "and",
        "or",
        "not",
        "segment",
        "scope",
        "tenancy",
        "security",
        "base_predicate",
        "half_open_range",
    }
)

_REQUIRED_SEMANTICS = frozenset({"partition_ranking", "aggregation_inputs"})


def _has_unmarked_inputs(analysis: SemanticAnalysis) -> bool:
    return "aggregation_inputs" not in analysis.required_semantics and (
        any(node.weighting is not None for node in analysis.nodes)
        or any(
            population.input_population_refs or population.joins
            for population in analysis.populations
        )
    )


def _invalid(reason: str) -> ContractError:
    return ContractError(
        "Semantic artifact reference graph is invalid.",
        reason=reason,
        operation="compare",
        stage="analysis",
    )


def validate_analysis_references(analysis: SemanticAnalysis) -> None:
    """Shared structural guard; unknown semantic vocabulary is checked separately."""
    _Graph(analysis).validate_references()


def analysis_semantics_known(analysis: SemanticAnalysis) -> bool:
    """Check supported meaning without recursively expanding graph descriptors.

    Reference integrity is a separate obligation; unknown meaning is not a
    malformed local graph.
    """
    try:
        _Graph(analysis).validate_vocabulary()
    except _UnknownSemantics:
        return False
    return True


def _value(value: object) -> object:
    """Normalize typed descriptor values while ignoring optional annotations."""
    if isinstance(value, BaseModel):
        return tuple((name, _value(getattr(value, name))) for name in type(value).model_fields)
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return tuple(sorted((str(key), _value(item)) for key, item in mapping.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_value(item) for item in cast(Sequence[object], value))
    if isinstance(value, (set, frozenset)):
        members = cast(set[object] | frozenset[object], value)
        return tuple(sorted((_value(item) for item in members), key=repr))
    return value


class _Graph:
    def __init__(
        self, analysis: SemanticAnalysis, context: Mapping[str, object] | None = None
    ) -> None:
        self.analysis = analysis
        self.private_context = context
        self.nodes = {node.node_id: node for node in analysis.nodes}
        self.populations = {
            population.population_id: population for population in analysis.populations
        }
        self.bindings = {binding.slot: binding for binding in analysis.binding_dependencies}
        if len(self.nodes) != len(analysis.nodes) or any(not key for key in self.nodes):
            raise _invalid("invalid_node_ids")
        if len(self.populations) != len(analysis.populations) or any(
            not key for key in self.populations
        ):
            raise _invalid("invalid_population_ids")
        if len(self.bindings) != len(analysis.binding_dependencies) or any(
            not key for key in self.bindings
        ):
            raise _invalid("invalid_binding_ids")
        output_ids = {output.output_id for output in analysis.outputs}
        aliases = {output.sql_alias for output in analysis.outputs}
        if len(output_ids) != len(analysis.outputs) or "" in output_ids:
            raise _invalid("invalid_output_ids")
        if len(aliases) != len(analysis.outputs):
            raise _invalid("duplicate_output_alias")
        self.active: set[tuple[str, str]] = set()
        self.memo: dict[tuple[str, str], object] = {}
        for output in analysis.outputs:
            if output.node_id not in self.nodes:
                raise _invalid("dangling_node_reference")
        for provenance in analysis.enrichments:
            if provenance.output_id not in output_ids:
                raise _invalid("dangling_enrichment_reference")

    def binding(self, slot: str) -> object:
        binding = self.bindings.get(slot)
        if binding is None:
            raise _invalid("dangling_binding_reference")
        definition = tuple(
            (name, _value(getattr(binding, name)))
            for name in type(binding).model_fields
            if name != "slot"
        )
        if self.private_context is not None:
            return (*definition, ("private_value", _value(self.private_context[slot])))
        return definition

    def node(self, node_id: str) -> object:
        return self._visit("node", node_id)

    def population(self, population_id: str) -> object:
        return self._visit("population", population_id)

    def _visit(self, domain: str, local_id: str) -> object:
        key = (domain, local_id)
        if key in self.active:
            raise _invalid("cyclic_semantic_graph")
        if key in self.memo:
            return self.memo[key]
        model = self.nodes.get(local_id) if domain == "node" else self.populations.get(local_id)
        if model is None:
            raise _invalid(f"dangling_{domain}_reference")
        self.active.add(key)
        try:
            descriptor = self.descriptor(model)
        finally:
            self.active.remove(key)
        self.memo[key] = descriptor
        return descriptor

    def descriptor(self, model: BaseModel) -> object:
        from semql.analysis import SemanticJoin

        if (
            isinstance(model, SemanticJoin)
            and "aggregation_inputs" in self.analysis.required_semantics
        ):
            source, target = model.source_ref, model.target_ref
            kind, relationship = model.kind, model.relationship
            if source > target:
                source, target = target, source
                kind = {"left": "right", "right": "left"}.get(kind, kind)
                relationship = {
                    "one_to_many": "many_to_one",
                    "many_to_one": "one_to_many",
                }.get(relationship, relationship)
            return (
                ("source_ref", source),
                ("target_ref", target),
                ("kind", kind),
                ("relationship", relationship),
            )
        fields: list[tuple[str, object]] = []
        for name in type(model).model_fields:
            if name in {"node_id", "population_id", "slot", "evaluated_scopes"}:
                continue
            value = getattr(model, name)
            if value is None:
                normalized: object = None
            elif name in {"operand_ids", "predicate_ids"}:
                normalized = tuple(self.node(item) for item in value)
                if name == "predicate_ids":
                    normalized = tuple(sorted(normalized, key=repr))
            elif name == "population_ref":
                normalized = self.population(value)
            elif name == "input_population_refs":
                normalized = tuple(sorted((self.population(item) for item in value), key=repr))
            elif name == "joins":
                normalized = tuple(self.descriptor(join) for join in value)
            elif name == "binding_refs":
                normalized = tuple(sorted((self.binding(item) for item in value), key=repr))
            elif name.endswith("binding_ref"):
                normalized = self.binding(value)
            elif name in {"grain_node_ids", "partition_node_ids"}:
                normalized = tuple(sorted((self.node(item) for item in value), key=repr))
            elif name == "tie_breaker_node_ids":
                normalized = tuple(self.node(item) for item in value)
            elif name == "order":
                normalized = tuple(
                    (
                        self.node(item[0]),
                        *item[1:],
                    )
                    for item in value
                )
            elif name in {"grain_refs", "source_refs", "policy_refs", "mask_roles"}:
                normalized = tuple(sorted(value))
            elif isinstance(value, BaseModel):
                normalized = self.descriptor(value)
            else:
                normalized = _value(value)
            fields.append((name, normalized))
        return tuple(fields)

    def validate_references(self) -> None:
        """Validate all local edges without recursively expanding descriptors."""
        edges: dict[tuple[str, str], set[tuple[str, str]]] = {
            ("node", ref): set() for ref in self.nodes
        }
        edges.update({("population", ref): set() for ref in self.populations})
        for node in self.nodes.values():
            dependencies = edges[("node", node.node_id)]
            dependencies.update(("node", ref) for ref in node.operand_ids)
            if node.population_ref is not None:
                dependencies.add(("population", node.population_ref))
            if any(ref not in self.bindings for ref in node.binding_refs):
                raise _invalid("dangling_binding_reference")
        for population in self.populations.values():
            edges[("population", population.population_id)].update(
                ("node", ref) for ref in population.predicate_ids
            )
            edges[("population", population.population_id)].update(
                ("population", ref) for ref in population.input_population_refs
            )
        dependants: dict[tuple[str, str], list[tuple[str, str]]] = {key: [] for key in edges}
        for key, dependencies in edges.items():
            for dependency in dependencies:
                if dependency not in edges:
                    raise _invalid(f"dangling_{dependency[0]}_reference")
                dependants[dependency].append(key)
        remaining = {key: len(dependencies) for key, dependencies in edges.items()}
        ready = [key for key, count in remaining.items() if not count]
        visited = 0
        while ready:
            key = ready.pop()
            visited += 1
            for dependant in dependants[key]:
                remaining[dependant] -= 1
                if not remaining[dependant]:
                    ready.append(dependant)
        if visited != len(edges):
            raise _invalid("cyclic_semantic_graph")

        def require_nodes(refs: Sequence[str]) -> None:
            if any(ref not in self.nodes for ref in refs):
                raise _invalid("dangling_node_reference")

        for annotation in self.analysis.check_annotations:
            require_nodes(annotation.node_ids)
        for derivation in self.analysis.derivations:
            require_nodes(derivation.logical_node_ids)
        result = self.analysis.result
        if result is None:
            return
        require_nodes((*result.grain_node_ids, *result.predicate_ids))
        require_nodes(tuple(item[0] for item in result.order))
        if result.population_ref is not None and result.population_ref not in self.populations:
            raise _invalid("dangling_population_reference")
        if result.time_policy is not None and any(
            ref is not None and ref not in self.bindings
            for ref in (
                result.time_policy.current_binding_ref,
                result.time_policy.prior_binding_ref,
            )
        ):
            raise _invalid("dangling_binding_reference")
        if result.ranking is not None:
            require_nodes(
                (
                    *result.ranking.partition_node_ids,
                    *result.ranking.tie_breaker_node_ids,
                    *(item[0] for item in result.ranking.order),
                )
            )

    def validate(self) -> None:
        self.validate_references()
        self.validate_vocabulary()
        # Validate the complete artifact, including hidden/unprojected nodes.
        for node_id in self.nodes:
            self.node(node_id)
        for population_id in self.populations:
            self.population(population_id)
        if self.analysis.result is not None:
            self.descriptor(self.analysis.result)
        for derivation in self.analysis.derivations:
            for node_id in derivation.logical_node_ids:
                self.node(node_id)
        descriptors = self.outputs()
        if len(set(descriptors)) != len(descriptors):
            raise _invalid("duplicate_semantic_output")

    def validate_vocabulary(self) -> None:
        if (
            self.analysis.schema_version != 1
            or not set(self.analysis.required_semantics) <= _REQUIRED_SEMANTICS
            or _has_unmarked_inputs(self.analysis)
        ):
            raise _UnknownSemantics
        for population in self.populations.values():
            if population.inclusion not in {"query_rows", "observed_facts"}:
                raise _UnknownSemantics
            if population.input_population_refs and population.inclusion != "observed_facts":
                raise _UnknownSemantics
            if (
                "aggregation_inputs" in self.analysis.required_semantics
                and population.inclusion == "observed_facts"
                and not population.input_population_refs
            ):
                raise _UnknownSemantics
            if (
                "aggregation_inputs" in self.analysis.required_semantics
                and not population.source_refs
            ):
                raise _UnknownSemantics
            if (
                "aggregation_inputs" in self.analysis.required_semantics
                and population.inclusion == "query_rows"
                and len(population.source_refs) > 1
                and not population.joins
            ):
                raise _UnknownSemantics
        for join in chain(
            self.analysis.joins,
            chain.from_iterable(population.joins for population in self.populations.values()),
        ):
            if join.kind not in {"inner", "left", "right", "full"} or join.relationship not in {
                "one_to_one",
                "many_to_one",
                "one_to_many",
                "many_to_many",
            }:
                raise _UnknownSemantics
        for node in self.nodes.values():
            if node.weighting is not None and node.weighting not in _WEIGHTINGS:
                raise _UnknownSemantics
            if (
                "aggregation_inputs" in self.analysis.required_semantics
                and node.kind == "aggregate"
            ):
                if not node.source_ref or node.weighting is None or node.population_ref is None:
                    raise _UnknownSemantics
                if node.aggregate == "ratio" and len(node.operand_ids) != 2:
                    raise _UnknownSemantics
            if (
                "aggregation_inputs" in self.analysis.required_semantics
                and node.kind == "arithmetic"
                and (node.weighting is None or node.population_ref is None or not node.operand_ids)
            ):
                raise _UnknownSemantics
            if node.kind not in _KINDS:
                raise _UnknownSemantics
            if node.kind == "aggregate" and node.aggregate not in _AGGREGATES:
                raise _UnknownSemantics
            if node.kind == "arithmetic" and node.aggregate not in _ARITHMETIC:
                raise _UnknownSemantics
            if node.kind == "predicate" and node.aggregate not in _PREDICATES:
                raise _UnknownSemantics
            if node.kind == "comparison" and node.aggregate not in {
                "current",
                "prior",
                "delta",
                "pct_change",
            }:
                raise _UnknownSemantics
            if node.kind in {"dimension", "time"} and node.aggregate is not None:
                raise _UnknownSemantics

    def outputs(self) -> tuple[object, ...]:
        return tuple(
            sorted((self.node(output.node_id) for output in self.analysis.outputs), key=repr)
        )

    def context(self, values: Mapping[str, object]) -> object | None:
        if not self.bindings.keys() <= values.keys():
            return None
        # Retain the binding's position in the expression graph: comparing a
        # bag of values would lose correlations across Boolean branches.
        bound = _Graph(self.analysis, values)
        return (
            bound.outputs(),
            bound.descriptor(self.analysis.result) if self.analysis.result is not None else None,
            tuple(sorted((bound.binding(slot) for slot in self.bindings), key=repr)),
        )


def compare_analysis(
    left: SemanticAnalysis,
    right: SemanticAnalysis,
    *,
    scope: ComparisonScope | Literal["expression", "result"] = "expression",
    left_context: Mapping[str, object] | None = None,
    right_context: Mapping[str, object] | None = None,
    shared_catalog_snapshot: bool = False,
    bound_context_equal: bool | None = None,
) -> Comparison:
    """Follow local references and compare their declared logical meanings.

    Private context maps use each artifact's binding-dependency slots, not SQL
    parameter names. The trusted equality attestation is an alternative to
    supplying those values; neither values nor hashes of them are returned.
    """
    from semql.analysis import Comparison, ComparisonResult, ComparisonScope

    selected_scope = ComparisonScope(scope)

    def result(outcome: ComparisonResult, *reasons: str) -> Comparison:
        return Comparison(outcome=outcome, scope=selected_scope, reasons=reasons)

    if left.schema_version != 1 or right.schema_version != 1:
        return result(ComparisonResult.NOT_ESTABLISHED, "analysis_version_unsupported")
    if not (set(left.required_semantics) | set(right.required_semantics)) <= _REQUIRED_SEMANTICS:
        return result(ComparisonResult.NOT_ESTABLISHED, "required_semantics_unsupported")
    left_inputs = "aggregation_inputs" in left.required_semantics
    right_inputs = "aggregation_inputs" in right.required_semantics
    if left_inputs != right_inputs:
        return result(ComparisonResult.NOT_ESTABLISHED, "aggregation_inputs_not_established")
    if _has_unmarked_inputs(left) or _has_unmarked_inputs(right):
        return result(ComparisonResult.NOT_ESTABLISHED, "aggregation_inputs_capability_missing")
    lg, rg = _Graph(left), _Graph(right)
    try:
        lg.validate()
        rg.validate()
    except _UnknownSemantics:
        return result(ComparisonResult.NOT_ESTABLISHED, "unknown_semantic_vocabulary")
    if left.coverage.status != "complete" or right.coverage.status != "complete":
        return result(ComparisonResult.NOT_ESTABLISHED, "analysis_coverage_incomplete")
    lc, rc = left.catalog_context, right.catalog_context
    if lc is None or rc is None or not lc.namespace or not rc.namespace:
        if not shared_catalog_snapshot:
            return result(ComparisonResult.NOT_ESTABLISHED, "catalog_context_missing")
    elif lc.namespace != rc.namespace:
        return result(ComparisonResult.NOT_ESTABLISHED, "catalog_namespace_incompatible")
    if lc is None or rc is None or lc.semantic_revision is None or rc.semantic_revision is None:
        if not shared_catalog_snapshot:
            return result(ComparisonResult.NOT_ESTABLISHED, "catalog_revision_missing")
    elif lc.semantic_revision != rc.semantic_revision:
        return result(ComparisonResult.NOT_ESTABLISHED, "catalog_revision_incompatible")
    if lg.outputs() != rg.outputs():
        return result(ComparisonResult.DIFFERENT, "semantic_descriptors_differ")
    if selected_scope is ComparisonScope.EXPRESSION:
        return result(ComparisonResult.EQUIVALENT)
    if left.result is None or right.result is None:
        return result(ComparisonResult.NOT_ESTABLISHED, "result_contract_missing")
    if lg.descriptor(left.result) != rg.descriptor(right.result):
        return result(ComparisonResult.DIFFERENT, "result_contract_differs")
    if tuple(lg.descriptor(join) for join in left.joins) != tuple(
        rg.descriptor(join) for join in right.joins
    ):
        return result(ComparisonResult.DIFFERENT, "join_semantics_differ")
    # Materialized merge-key obligations describe a physical strategy.
    # All other declared preconditions belong to logical result equivalence.
    left_assumptions = tuple(
        sorted(
            (lg.descriptor(item) for item in left.assumptions if item.kind != "unique_merge_key"),
            key=repr,
        )
    )
    right_assumptions = tuple(
        sorted(
            (rg.descriptor(item) for item in right.assumptions if item.kind != "unique_merge_key"),
            key=repr,
        )
    )
    if left_assumptions != right_assumptions:
        return result(ComparisonResult.DIFFERENT, "logical_assumptions_differ")
    if left_context is not None and right_context is not None:
        lcontext, rcontext = lg.context(left_context), rg.context(right_context)
        if lcontext is None or rcontext is None:
            return result(ComparisonResult.NOT_ESTABLISHED, "bound_context_incomplete")
        if lcontext != rcontext:
            return result(ComparisonResult.DIFFERENT, "bound_context_differs")
        bound_context_equal = True
    if bound_context_equal is False:
        return result(ComparisonResult.DIFFERENT, "bound_context_differs")
    if (lg.bindings or rg.bindings) and bound_context_equal is None:
        return result(ComparisonResult.NOT_ESTABLISHED, "bound_context_not_attested")
    return result(ComparisonResult.EQUIVALENT)
