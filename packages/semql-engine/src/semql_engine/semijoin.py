"""Executor for a staged cross-backend semi-join.

:func:`semql.compile_semi_join_query` produces a :class:`SemiJoinPlan`: a set
of compiled inner plans plus a recipe for folding their results into an outer
query. This module drives the stages — run each inner, project its key column
to a de-duplicated value list, splice the lists into the outer query as
``in`` / ``not_in`` filters, then compile and run the outer.

Empty value lists are handled here, not at compile time, because the list is
only known after the inner runs:

- ``in`` over an empty list matches no input rows. The outer compiler still
  owns grouping, aggregate identities, masks, HAVING and pagination.
- ``not_in`` over an empty list restricts nothing — the filter is dropped.

NULL keys are dropped from every list: ``x IN (NULL)`` never matches and
would only bloat the list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from semql.spec import Filter

from semql_engine.engine import (
    ExecutionContractError,
    ExecutionResult,
    validate_federated_plan_version,
)

if TYPE_CHECKING:
    from semql.semijoin import SemiJoinBinding, SemiJoinPlan

    from semql_engine.engine import Engine

SUPPORTED_SEMI_JOIN_PLAN_VERSION = 1


def _project_values(result: ExecutionResult, column: str) -> list[Any]:
    """De-duplicated, NULL-free, order-preserving values of ``column``."""
    idx = result.columns.index(column)
    seen: set[Any] = set()
    out: list[Any] = []
    for row in result.rows:
        v = row[idx]
        if v is None or v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def run_semi_join(
    plan: SemiJoinPlan,
    engine: Engine,
    *,
    cache_namespace: str | None = None,
) -> ExecutionResult:
    """Execute a :class:`SemiJoinPlan` end-to-end on ``engine``.

    Each inner plan runs first; its ``select_column`` is projected to a value
    list and bound as a literal filter on the outer query. ``cache_namespace``
    is forwarded to every stage's :meth:`Engine.run`."""
    if plan.version != SUPPORTED_SEMI_JOIN_PLAN_VERSION:
        raise ExecutionContractError(
            "Semi-join plan uses an unsupported version.",
            reason="artifact_version_unsupported",
            artifact="semi_join_plan",
            operation="execute",
            stage="preflight",
        )
    for inner_plan in plan.inner_plans:
        validate_federated_plan_version(inner_plan)
    filters: list[Filter] = []
    binding: SemiJoinBinding
    for inner_plan, binding in zip(plan.inner_plans, plan.bindings, strict=True):
        inner_result = engine.run(inner_plan, cache_namespace=cache_namespace)
        values = _project_values(inner_result, binding.select_column)
        if not values:
            if binding.op == "in":
                # Express an empty population using existing predicates, not a
                # public empty IN list. This remains false for NULL-extended
                # foreign rows and travels through every normal compiler path.
                filters.extend(
                    [
                        Filter(dimension=binding.bind_dimension, op="is_null"),
                        Filter(dimension=binding.bind_dimension, op="not_null"),
                    ]
                )
            # not_in (empty) restricts nothing -> drop the filter.
            continue
        filters.append(Filter(dimension=binding.bind_dimension, op=binding.op, values=values))

    outer_plan = plan.bind_outer(filters)
    return engine.run(outer_plan, cache_namespace=cache_namespace)


__all__ = ["run_semi_join"]
