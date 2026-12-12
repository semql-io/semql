"""Cross-backend semi-join: staged value-list filtering.

A :class:`semql.spec.SemiJoin` restricts an outer dimension to the value set
produced by an inner query. Unlike a federated join, nothing crosses the
backend boundary as a join: the inner ``source`` runs first on its own
backend(s), its ``select`` column is projected to a de-duplicated literal
list, and that list is spliced into the outer query as an ``in`` / ``not_in``
``Filter``. The product is a :class:`SemiJoinPlan` — the compiled inner plans
plus a recipe (``bindings`` + ``bind_outer``) for folding their results into
the outer query.

Execution is inherently sequential (every inner runs before the outer can be
compiled, because the outer's ``IN`` list isn't known until the inner has
run), so this is *not* a single :class:`FederatedPlan`. The executor that
drives the stages lives in ``semql_engine`` (``run_semi_join``); this module
only compiles.

Type safety mirrors a cross-backend bridge join: the outer ``dimension`` and
the inner ``select`` dimension must share an accepted type (see
:func:`semql.federate._accepted_types` / ``Dimension.coerce_to``), or the
compiler refuses with ``cross_cube_type_coercion`` rather than shipping a
value list that the outer backend would silently coerce.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from semql._resolve import resolve_field_declaration
from semql.compile import visible_query_catalog
from semql.errors import CompileError, FederationError, UnknownIdentifierError
from semql.federate import (
    # ``_accepted_types`` is the single source of truth for the cross-backend
    # type-coercion rule, shared with bridge joins; reusing it keeps semi-joins
    # and joins from diverging on what counts as a safe key comparison.
    FederationMode,
    _accepted_types,  # pyright: ignore[reportPrivateUsage]
    _require_unmasked_key,  # pyright: ignore[reportPrivateUsage]
    compile_federated_query,
)
from semql.model import Dimension
from semql.refs import is_qualified
from semql.spec import Filter, SemanticQuery

if TYPE_CHECKING:
    from collections.abc import Callable

    from semql.backend import DialectStrategy
    from semql.compile import ColumnMeta
    from semql.federate import FederatedPlan
    from semql.introspect import PolicyFn, ScopeFn
    from semql.model import AuthContext, Cube, Dialect, Measure, Segment, TimeDimension, View


SEMI_JOIN_PLAN_VERSION = 1


@dataclass(frozen=True)
class SemiJoinBinding:
    """How one resolved semi-join folds its inner result into the outer query.

    ``select_column`` is the output column of the matching inner plan to
    project to a value list; that list becomes a ``Filter(bind_dimension,
    op, values)`` AND-composed onto the outer query."""

    bind_dimension: str
    op: Literal["in", "not_in"]
    select_column: str


@dataclass(frozen=True)
class SemiJoinPlan:
    """A staged plan: run each inner, project its ``select_column``, bind the
    resulting value lists as ``in`` / ``not_in`` filters, then compile + run
    the outer query.

    ``inner_plans[i]`` pairs with ``bindings[i]``. ``bind_outer`` recompiles
    the outer query with the executor-supplied literal filters spliced in and
    returns the final :class:`FederatedPlan` to run. ``columns`` /
    ``column_meta`` describe the final output shape — identical to the outer
    query's, since an ``IN`` filter never changes the projection.

    Frozen, like every node in the compile IR; ``bind_outer`` is excluded from
    equality/repr (it's an opaque closure over the catalog + compile options)."""

    inner_plans: tuple[FederatedPlan, ...]
    bindings: tuple[SemiJoinBinding, ...]
    bind_outer: Callable[[list[Filter]], FederatedPlan] = field(compare=False, repr=False)
    columns: list[str]
    column_meta: list[ColumnMeta]
    version: int = SEMI_JOIN_PLAN_VERSION


def _unavailable_key(ref: str, role: str) -> FederationError:
    """Hidden and absent keys share a diagnostic containing only the submitted ref."""
    return FederationError(
        f"SemiJoin {role} reference {ref!r}: unknown or inaccessible dimension.",
        reason="unqualified_or_unknown_reference",
    )


def _resolve_key_declaration(
    catalog: dict[str, Cube],
    ref: str,
    role: str,
    views: dict[str, View],
    viewer: AuthContext | None = None,
) -> tuple[Cube, Measure | Dimension | TimeDimension | Segment]:
    """Resolve key declarations, never their view labels or public masks."""
    if not is_qualified(ref):
        raise FederationError(
            f"SemiJoin {role} reference {ref!r} must be qualified as ``cube.field``.",
            reason="unqualified_or_unknown_reference",
        )
    try:
        cube, dimension = resolve_field_declaration(ref, catalog, views)
    except CompileError as error:
        if viewer is None:
            raise FederationError(
                f"SemiJoin {role} reference {ref!r}: {error}",
                reason="unqualified_or_unknown_reference",
            ) from error
    else:
        return cube, dimension
    # Raise outside the handler so even exception context cannot retain the
    # underlying identity. Match the visibility gate's hidden-view-key failure.
    raise _unavailable_key(ref, role)


def _visible_key_declaration(
    catalog: dict[str, Cube],
    ref: str,
    role: str,
    views: dict[str, View],
    viewer: AuthContext | None,
    policy: PolicyFn | None,
) -> tuple[Cube, Measure | Dimension | TimeDimension | Segment]:
    """Gate and resolve one key before inspecting the next submitted reference."""
    if viewer is None:
        return _resolve_key_declaration(catalog, ref, role, views)
    try:
        catalog = visible_query_catalog(
            SemanticQuery(dimensions=[ref]), catalog, viewer, policy, views
        )
    except UnknownIdentifierError:
        if ref.partition(".")[0] not in views:
            raise
    else:
        return _resolve_key_declaration(catalog, ref, role, views, viewer)
    # Normalize hidden and missing view labels to the staged key contract.
    # Raise outside the handler so exception context cannot retain diagnostics.
    raise _unavailable_key(ref, role)


def _check_key_types(
    catalog: dict[str, Cube],
    dimension: str,
    select: str,
    views: dict[str, View],
    viewer: AuthContext | None,
    policy: PolicyFn | None,
) -> tuple[Cube, Dimension]:
    """Refuse a semi-join whose outer dimension and inner ``select`` key have
    incompatible declared types — the value list would be silently coerced on
    the outer backend (a uuid matched as text, a number read from a string),
    dropping or inventing matches. Same rule as a cross-backend bridge join."""
    # Resolve each key immediately after its gate, so a missing outer view
    # label has the same precedence as a hidden one even with an invalid inner
    # key. Only inspect declaration kinds/masks/types once both are authorized.
    outer_cube, outer = _visible_key_declaration(
        catalog, dimension, "dimension", views, viewer, policy
    )
    inner_cube, inner = _visible_key_declaration(catalog, select, "select", views, viewer, policy)
    if not isinstance(outer, Dimension):
        raise FederationError(
            f"SemiJoin dimension reference {dimension!r} must name a dimension.",
            reason="unqualified_or_unknown_reference",
        )
    if not isinstance(inner, Dimension):
        raise FederationError(
            f"SemiJoin select reference {select!r} must name a dimension.",
            reason="unqualified_or_unknown_reference",
        )
    _require_unmasked_key(outer_cube, outer, viewer)
    _require_unmasked_key(inner_cube, inner, viewer)
    if _accepted_types(outer) & _accepted_types(inner):
        return outer_cube, outer
    raise FederationError(
        f"Semi-join would compare {dimension} (type={outer.type!r}) against the value list "
        f"from {select} (type={inner.type!r}); the list would be silently coerced, which can "
        f"drop or invent matches. Make the types match, or opt in by setting "
        f"coerce_to={inner.type!r} on {dimension} (or coerce_to={outer.type!r} on {select}).",
        reason="cross_cube_type_coercion",
    )


def _resolve_select_column(
    select: str,
    source: SemanticQuery,
    inner: FederatedPlan,
    catalog: dict[str, Cube],
    views: dict[str, View],
) -> str:
    """Locate the selected declaration in the actual emitted dimension coordinates."""
    cube, dimension = _resolve_key_declaration(catalog, select, "select", views)
    matches: list[str] = []
    for index, ref in enumerate(source.dimensions):
        owner, field = resolve_field_declaration(ref, catalog, views)
        if (
            owner.name == cube.name
            and isinstance(field, Dimension)
            and field.name == dimension.name
        ):
            matches.append(inner.columns[index])
    if len(matches) != 1:
        raise FederationError(
            f"Semi-join inner query must project {select!r} as exactly one output column; "
            f"inner plan columns are {inner.columns!r}.",
            reason="semi_join_select_not_projected",
        )
    return matches[0]


def compile_semi_join_query(
    q: SemanticQuery,
    catalog: dict[str, Cube],
    *,
    context: dict[str, str] | None = None,
    group_by_alias: bool = True,
    having_alias: bool = False,
    dialects: dict[Dialect, DialectStrategy] | None = None,
    views: dict[str, View] | None = None,
    viewer: AuthContext | None = None,
    policy: PolicyFn | None = None,
    scope_fns: dict[str, ScopeFn] | None = None,
    mode: FederationMode = "distributive",
) -> SemiJoinPlan:
    """Compile a ``SemanticQuery`` carrying ``semi_joins`` into a staged
    :class:`SemiJoinPlan`. Compile options pass through to every stage (inner
    sources and the outer query)."""
    if not q.semi_joins:
        raise FederationError(
            "compile_semi_join_query requires q.semi_joins; compile a plain query with "
            "compile_query / compile_federated_query.",
            reason="semi_join_absent",
        )

    def _compile(query: SemanticQuery) -> FederatedPlan:
        return compile_federated_query(
            query,
            catalog,
            context=context,
            group_by_alias=group_by_alias,
            having_alias=having_alias,
            dialects=dialects,
            views=views,
            viewer=viewer,
            policy=policy,
            scope_fns=scope_fns,
            mode=mode,
        )

    inner_plans: list[FederatedPlan] = []
    bindings: list[SemiJoinBinding] = []
    for sj in q.semi_joins:
        outer_cube, outer_key = _check_key_types(
            catalog, sj.dimension, sj.select, views or {}, viewer, policy
        )
        inner = _compile(sj.source)
        bindings.append(
            SemiJoinBinding(
                bind_dimension=f"{outer_cube.name}.{outer_key.name}",
                op=sj.op,
                select_column=_resolve_select_column(
                    sj.select, sj.source, inner, catalog, views or {}
                ),
            )
        )
        inner_plans.append(inner)

    residual = q.model_copy(update={"semi_joins": []})

    def bind_outer(extra_filters: list[Filter]) -> FederatedPlan:
        bound = residual.model_copy(update={"filters": [*residual.filters, *extra_filters]})
        return _compile(bound)

    # The IN list never changes the projection, so the residual (no
    # value-list filters) already has the final output shape.
    shape = _compile(residual)
    return SemiJoinPlan(
        inner_plans=tuple(inner_plans),
        bindings=tuple(bindings),
        bind_outer=bind_outer,
        columns=shape.columns,
        column_meta=shape.column_meta,
    )


__all__ = [
    "SEMI_JOIN_PLAN_VERSION",
    "SemiJoinBinding",
    "SemiJoinPlan",
    "compile_semi_join_query",
]
