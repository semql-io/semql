"""Compile-level tests for the cross-backend semi-join staged compiler.

A semi-join restricts an outer dimension to the value set of an inner query,
shipping the values as a literal ``IN`` list rather than joining across
backends. These tests cover the compile artifact (:class:`SemiJoinPlan`) and
the refusals; end-to-end execution lives in
``semql-engine/tests/test_semijoin_engine.py``.
"""

from __future__ import annotations

import json

import pytest
from semql import (
    AuthContext,
    Cube,
    Dialect,
    Dimension,
    Filter,
    Join,
    Measure,
    SemanticQuery,
    SemiJoin,
    View,
)
from semql.compile import compile_query
from semql.errors import CompileError, FederationError, UnknownIdentifierError
from semql.federate import compile_federated_query
from semql.semijoin import SemiJoinPlan, compile_semi_join_query


def _activity(dialect: Dialect = Dialect.BIGQUERY) -> Cube:
    return Cube(
        name="activity",
        dialect=dialect,
        table="activity",
        alias="a",
        primary_key="id",
        measures=[Measure(name="active_secs", sql="{a}.secs", agg="sum", unit="duration")],
        dimensions=[
            Dimension(name="id", sql="{a}.id", type="number"),
            Dimension(
                name="employee_id", sql="{a}.employee_id", type="number", foreign_key="employees"
            ),
        ],
        joins=[Join(to="employees", relationship="many_to_one", on="{a}.employee_id = {e}.id")],
    )


def _employees(dialect: Dialect = Dialect.POSTGRES) -> Cube:
    return Cube(
        name="employees",
        dialect=dialect,
        table="employees",
        alias="e",
        primary_key="id",
        dimensions=[
            Dimension(name="id", sql="{e}.id", type="number"),
            Dimension(name="dept", sql="{e}.dept", type="string"),
            # A deliberately incompatible key: string where activity.employee_id is number.
            Dimension(name="badge", sql="{e}.badge", type="string"),
        ],
    )


def _catalog() -> dict[str, Cube]:
    return {c.name: c for c in (_activity(), _employees())}


def _sales_semi_join(op: str = "in") -> SemiJoin:
    return SemiJoin(
        dimension="activity.employee_id",
        op=op,  # type: ignore[arg-type]
        select="employees.id",
        source=SemanticQuery(
            dimensions=["employees.id"],
            filters=[Filter(dimension="employees.dept", op="eq", values=["Sales"])],
        ),
    )


def _query(op: str = "in") -> SemanticQuery:
    return SemanticQuery(
        measures=["activity.active_secs"],
        dimensions=["activity.employee_id"],
        semi_joins=[_sales_semi_join(op)],
    )


def test_compiles_to_staged_plan() -> None:
    plan = compile_semi_join_query(_query(), _catalog())
    assert isinstance(plan, SemiJoinPlan)
    assert len(plan.inner_plans) == 1
    assert len(plan.bindings) == 1
    # Inner projects the select dimension under its bare field name.
    assert plan.inner_plans[0].columns == ["id"]
    b = plan.bindings[0]
    assert (b.bind_dimension, b.op, b.select_column) == ("activity.employee_id", "in", "id")
    # Output shape is the outer query's — the IN list never changes projection.
    assert plan.columns == ["employee_id", "active_secs"]


def test_bind_outer_splices_value_list_into_outer_query() -> None:
    plan = compile_semi_join_query(_query(), _catalog())
    outer = plan.bind_outer([Filter(dimension="activity.employee_id", op="in", values=[1, 4, 7])])
    sql = outer.fragments[0].sql
    assert "a.employee_id IN" in sql
    # The outer touches only one backend, so it's a single-fragment plan.
    assert len(outer.fragments) == 1
    assert outer.columns == ["employee_id", "active_secs"]


def test_not_in_is_carried_into_the_binding() -> None:
    plan = compile_semi_join_query(_query(op="not_in"), _catalog())
    assert plan.bindings[0].op == "not_in"


def test_inner_filter_lands_in_inner_plan_not_outer() -> None:
    plan = compile_semi_join_query(_query(), _catalog())
    # The dept='Sales' predicate belongs to the inner (employees) plan.
    assert "e.dept" in plan.inner_plans[0].fragments[0].sql
    # The outer shape carries no employees predicate.
    assert "dept" not in str(plan.columns)


def test_type_incompatible_key_refuses() -> None:
    # activity.employee_id is number; employees.badge is string — coercing the
    # value list would drop or invent matches, so refuse.
    q = SemanticQuery(
        measures=["activity.active_secs"],
        dimensions=["activity.employee_id"],
        semi_joins=[
            SemiJoin(
                dimension="activity.employee_id",
                select="employees.badge",
                source=SemanticQuery(dimensions=["employees.badge"]),
            )
        ],
    )
    with pytest.raises(FederationError) as ei:
        compile_semi_join_query(q, _catalog())
    assert ei.value.reason == "cross_cube_type_coercion"


def test_unknown_select_reference_refuses() -> None:
    q = SemanticQuery(
        measures=["activity.active_secs"],
        dimensions=["activity.employee_id"],
        semi_joins=[
            SemiJoin(
                dimension="activity.employee_id",
                select="employees.nope",
                source=SemanticQuery(dimensions=["employees.nope"]),
            )
        ],
    )
    with pytest.raises(FederationError) as ei:
        compile_semi_join_query(q, _catalog())
    assert ei.value.reason == "unqualified_or_unknown_reference"


def test_compile_semi_join_query_requires_semi_joins() -> None:
    q = SemanticQuery(measures=["activity.active_secs"], dimensions=["activity.employee_id"])
    with pytest.raises(FederationError) as ei:
        compile_semi_join_query(q, _catalog())
    assert ei.value.reason == "semi_join_absent"


@pytest.mark.parametrize("side", ["outer", "inner"])
@pytest.mark.parametrize("missing", ["field", "cube", "view"])
@pytest.mark.parametrize("cube_gate", ["roles", "policy"])
def test_semi_join_key_diagnostics_cannot_enumerate_hidden_catalog(
    side: str, missing: str, cube_gate: str
) -> None:
    catalog = _catalog()
    for name, cube in list(catalog.items()):
        catalog[name] = cube.model_copy(
            update={
                "dimensions": [
                    *cube.dimensions,
                    Dimension(
                        name="salary",
                        sql="0",
                        type="number",
                        required_roles=["admin"],
                        aliases=["payroll"],
                    ),
                ],
            }
        )
    catalog["sealed_cube"] = Cube(
        name="sealed_cube",
        table="sealed",
        alias="s",
        dialect=Dialect.POSTGRES,
        required_roles=["admin"] if cube_gate == "roles" else [],
        dimensions=[Dimension(name="id", sql="{s}.id", type="number")],
    )
    owner = "activity" if side == "outer" else "employees"
    views = {
        "keys": View(
            name="keys",
            fields={
                "visible": f"{owner}.id",
                "classified": f"{owner}.salary",
            },
        )
    }
    ref = (
        f"{owner}.missing"
        if missing == "field"
        else "missing_cube.id"
        if missing == "cube"
        else "keys.missing"
    )
    outer = ref if side == "outer" else "activity.employee_id"
    inner = ref if side == "inner" else "employees.id"
    query = SemanticQuery(
        measures=["activity.active_secs"],
        semi_joins=[
            SemiJoin(
                dimension=outer,
                select=inner,
                source=SemanticQuery(dimensions=[inner]),
            )
        ],
    )

    def policy(cube: Cube, _viewer: AuthContext) -> bool:
        return cube.name != "sealed_cube"

    with pytest.raises(CompileError) as error:
        compile_semi_join_query(
            query,
            catalog,
            views=views,
            viewer=AuthContext(viewer_id="reader", roles=["reader"]),
            policy=policy if cube_gate == "policy" else None,
        )
    diagnostic = json.dumps(error.value.to_payload())
    assert "salary" not in diagnostic
    assert "payroll" not in diagnostic
    assert "classified" not in diagnostic
    assert "sealed_cube" not in diagnostic


@pytest.mark.parametrize("side", ["outer", "inner"])
@pytest.mark.parametrize("naming", ["canonical", "synonym", "view"])
def test_semi_join_hides_inaccessible_keys_before_type_comparison(side: str, naming: str) -> None:
    catalog = _catalog()
    owner = "activity" if side == "outer" else "employees"
    cube = catalog[owner]
    catalog[owner] = cube.model_copy(
        update={
            "dimensions": [
                *cube.dimensions,
                Dimension(
                    name="salary",
                    sql="'private'",
                    type="string",
                    required_roles=["admin"],
                    aliases=["payroll"],
                ),
            ],
        }
    )
    views = {"keys": View(name="keys", fields={"private": f"{owner}.salary"})}
    hidden_ref = (
        f"{owner}.salary"
        if naming == "canonical"
        else f"{owner}.payroll"
        if naming == "synonym"
        else "keys.private"
    )
    outer = hidden_ref if side == "outer" else "activity.employee_id"
    inner = hidden_ref if side == "inner" else "employees.id"
    query = SemanticQuery(
        measures=["activity.active_secs"],
        semi_joins=[
            SemiJoin(
                dimension=outer,
                select=inner,
                source=SemanticQuery(dimensions=[inner]),
            )
        ],
    )
    expected_error = FederationError if naming == "view" else UnknownIdentifierError
    with pytest.raises(expected_error) as error:
        compile_semi_join_query(
            query, catalog, views=views, viewer=AuthContext(viewer_id="reader", roles=["reader"])
        )
    if isinstance(error.value, UnknownIdentifierError):
        assert error.value.hint != "salary"
        assert "salary" not in error.value.valid_alternatives
    else:
        assert isinstance(error.value, FederationError)
        assert error.value.reason == "unqualified_or_unknown_reference"
        assert str(error.value) == (
            f"SemiJoin {'dimension' if side == 'outer' else 'select'} reference "
            f"{hidden_ref!r}: unknown or inaccessible dimension."
        )


@pytest.mark.parametrize("side", ["outer", "inner"])
@pytest.mark.parametrize(
    "target", ["canonical", "synonym", "role_hidden_cube", "policy_hidden_cube"]
)
def test_hidden_and_missing_view_keys_have_identical_safe_public_diagnostics(
    side: str, target: str
) -> None:
    catalog = _catalog()
    owner = "activity" if side == "outer" else "employees"
    cube = catalog[owner]
    catalog[owner] = cube.model_copy(
        update={
            "required_roles": ["admin"] if target == "role_hidden_cube" else [],
            "dimensions": [
                *cube.dimensions,
                Dimension(
                    name="salary",
                    sql="'secret'",
                    type="string",
                    required_roles=["admin"],
                    aliases=["payroll"],
                ),
            ],
        }
    )
    views = {
        "keys": View(
            name="keys",
            fields={
                "private": f"{owner}.{'payroll' if target == 'synonym' else 'salary'}",
            },
        )
    }
    viewer = AuthContext(viewer_id="reader", roles=["reader"])

    def policy(candidate: Cube, _viewer: AuthContext) -> bool:
        return candidate.name != owner

    public_payloads: list[dict[str, object]] = []
    trusted_payloads: list[dict[str, object]] = []
    for ref in ("keys.private", "keys.missing"):
        outer = ref if side == "outer" else "activity.employee_id"
        inner = ref if side == "inner" else "employees.id"
        query = SemanticQuery(
            measures=["activity.active_secs"],
            semi_joins=[
                SemiJoin(
                    dimension=outer,
                    select=inner,
                    source=SemanticQuery(dimensions=[inner]),
                )
            ],
        )
        with pytest.raises(FederationError) as error:
            compile_semi_join_query(
                query,
                catalog,
                views=views,
                viewer=viewer,
                policy=policy if target == "policy_hidden_cube" else None,
            )
        role = "dimension" if side == "outer" else "select"
        expected_message = f"SemiJoin {role} reference {ref!r}: unknown or inaccessible dimension."
        assert str(error.value) == expected_message
        assert error.value.reason == "unqualified_or_unknown_reference"
        assert error.value.args == (expected_message,)
        assert error.value.__cause__ is None
        assert error.value.__context__ is None
        for attribute in ("cube", "name", "hint", "valid_alternatives"):
            assert getattr(error.value, attribute, None) is None
        trusted = json.loads(json.dumps(error.value.to_payload()))
        public = json.loads(json.dumps(error.value.to_public_payload()))
        assert trusted["message"] == expected_message
        assert public["reason"] == trusted["reason"] == "unqualified_or_unknown_reference"
        assert public["code"] == trusted["code"] == error.value.code
        serialized = json.dumps([trusted, public])
        for protected_name in ("salary", "payroll", "employees", "activity"):
            assert protected_name not in serialized
        # Only the submitted ref differs in the trusted message; public error
        # classification and the complete safe payload are indistinguishable.
        trusted["message"] = trusted["message"].replace(repr(ref), repr("<submitted>"))
        trusted_payloads.append(trusted)
        public_payloads.append(public)
    assert trusted_payloads[0] == trusted_payloads[1]
    assert public_payloads[0] == public_payloads[1]


@pytest.mark.parametrize("side", ["outer", "inner"])
@pytest.mark.parametrize(
    "other_key",
    [
        "missing_field",
        "missing_cube",
        "missing_view",
        "hidden_field",
        "hidden_view",
        "wrong_kind",
        "masked",
        "valid",
    ],
)
def test_paired_invalid_keys_cannot_distinguish_hidden_and_missing_view_labels(
    side: str, other_key: str
) -> None:
    catalog = _catalog()
    for name, cube in list(catalog.items()):
        catalog[name] = cube.model_copy(
            update={
                "dimensions": [
                    *cube.dimensions,
                    Dimension(
                        name="salary",
                        sql="'secret'",
                        type="string",
                        required_roles=["admin"],
                    ),
                    Dimension(
                        name="token",
                        sql="0",
                        type="number",
                        required_roles=["reader"],
                        mask_roles=["reader"],
                    ),
                ],
            }
        )
    employees = catalog["employees"]
    catalog["employees"] = employees.model_copy(
        update={
            "measures": [Measure(name="rows", sql="*", agg="count")],
        }
    )
    owner = "activity" if side == "outer" else "employees"
    other_owner = "employees" if side == "outer" else "activity"
    views = {
        "keys": View(name="keys", fields={"private": f"{owner}.salary"}),
        "other_keys": View(name="other_keys", fields={"private": f"{other_owner}.salary"}),
    }
    other_ref = {
        "missing_field": f"{other_owner}.missing",
        "missing_cube": "missing_cube.id",
        "missing_view": "other_keys.missing",
        "hidden_field": f"{other_owner}.salary",
        "hidden_view": "other_keys.private",
        "wrong_kind": "employees.rows" if side == "outer" else "activity.active_secs",
        "masked": f"{other_owner}.token",
        "valid": f"{other_owner}.id",
    }[other_key]
    public_payloads: list[dict[str, object]] = []
    trusted_payloads: list[dict[str, object]] = []
    for ref in ("keys.private", "keys.missing"):
        outer = ref if side == "outer" else other_ref
        inner = ref if side == "inner" else other_ref
        query = SemanticQuery(
            measures=["activity.active_secs"],
            semi_joins=[
                SemiJoin(
                    dimension=outer,
                    select=inner,
                    source=SemanticQuery(dimensions=[inner]),
                )
            ],
        )
        with pytest.raises(CompileError) as error:
            compile_semi_join_query(
                query,
                catalog,
                views=views,
                viewer=AuthContext(viewer_id="reader", roles=["reader"]),
            )
        # A first key which resolves to an authorized non-dimension or masked
        # dimension cannot expose that kind/mask before authorizing key two.
        if side == "outer" or other_key in ("wrong_kind", "masked", "valid"):
            assert isinstance(error.value, FederationError)
            role = "dimension" if side == "outer" else "select"
            assert error.value.reason == "unqualified_or_unknown_reference"
            assert str(error.value) == (
                f"SemiJoin {role} reference {ref!r}: unknown or inaccessible dimension."
            )
        trusted = json.loads(json.dumps(error.value.to_payload()))
        public = json.loads(json.dumps(error.value.to_public_payload()))
        assert owner not in json.dumps([trusted, public])
        trusted["message"] = trusted["message"].replace(repr(ref), repr("<submitted>"))
        trusted_payloads.append(trusted)
        public_payloads.append(public)
    assert trusted_payloads[0] == trusted_payloads[1]
    assert public_payloads[0] == public_payloads[1]


@pytest.mark.parametrize("side", ["outer", "inner"])
def test_authorized_nondimension_key_keeps_its_kind_diagnostic(side: str) -> None:
    catalog = _catalog()
    employees = catalog["employees"]
    catalog["employees"] = employees.model_copy(
        update={
            "measures": [Measure(name="rows", sql="*", agg="count")],
        }
    )
    outer = "activity.active_secs" if side == "outer" else "activity.employee_id"
    inner = "employees.rows" if side == "inner" else "employees.id"
    query = SemanticQuery(
        measures=["activity.active_secs"],
        semi_joins=[
            SemiJoin(
                dimension=outer,
                select=inner,
                source=SemanticQuery(dimensions=[inner]),
            )
        ],
    )
    with pytest.raises(FederationError) as error:
        compile_semi_join_query(
            query, catalog, viewer=AuthContext(viewer_id="reader", roles=["reader"])
        )
    role, ref = ("dimension", outer) if side == "outer" else ("select", inner)
    assert error.value.reason == "unqualified_or_unknown_reference"
    assert str(error.value) == f"SemiJoin {role} reference {ref!r} must name a dimension."


@pytest.mark.parametrize("side", ["outer", "inner"])
def test_authorized_view_key_keeps_its_type_incompatibility_diagnostic(side: str) -> None:
    catalog = _catalog()
    owner = "activity" if side == "outer" else "employees"
    cube = catalog[owner]
    catalog[owner] = cube.model_copy(
        update={
            "dimensions": [
                *cube.dimensions,
                Dimension(name="salary", sql="'secret'", type="string", required_roles=["admin"]),
            ],
        }
    )
    views = {"keys": View(name="keys", fields={"private": f"{owner}.salary"})}
    outer = "keys.private" if side == "outer" else "activity.employee_id"
    inner = "keys.private" if side == "inner" else "employees.id"
    query = SemanticQuery(
        measures=["activity.active_secs"],
        semi_joins=[
            SemiJoin(
                dimension=outer,
                select=inner,
                source=SemanticQuery(dimensions=[inner]),
            )
        ],
    )
    with pytest.raises(FederationError) as error:
        compile_semi_join_query(
            query, catalog, views=views, viewer=AuthContext(viewer_id="admin", roles=["admin"])
        )
    assert error.value.reason == "cross_cube_type_coercion"
    assert "keys.private" in str(error.value)


@pytest.mark.parametrize("side", ["outer", "inner"])
@pytest.mark.parametrize("naming", ["canonical", "synonym", "view", "output_alias"])
@pytest.mark.parametrize("mask_value", [None, "'MASKED'"])
def test_semi_join_checks_masked_key_declarations_before_any_stage(
    side: str, naming: str, mask_value: str | None
) -> None:
    catalog = _catalog()
    owner = "activity" if side == "outer" else "employees"
    key = "employee_id" if side == "outer" else "id"
    cube = catalog[owner]
    catalog[owner] = cube.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(
                    update={
                        "required_roles": ["reader"],
                        "mask_roles": ["reader"],
                        "mask_value": mask_value,
                        "aliases": ["key_alias"],
                    }
                )
                if dimension.name == key
                else dimension
                for dimension in cube.dimensions
            ]
        }
    )
    outer, inner = "activity.employee_id", "employees.id"
    views: dict[str, View] = {}
    if naming == "synonym":
        if side == "outer":
            outer = "activity.key_alias"
        else:
            inner = "employees.key_alias"
    elif naming == "view":
        views = {
            "keys": View(name="keys", fields={"outer": outer, "inner": inner}),
        }
        outer, inner = "keys.outer", "keys.inner"
    source = SemanticQuery(
        dimensions=[inner],
        aliases={"exported": inner} if naming == "output_alias" else {},
    )
    query = SemanticQuery(
        measures=["activity.active_secs"],
        dimensions=[outer] if naming == "output_alias" else [],
        semi_joins=[SemiJoin(dimension=outer, select=inner, source=source)],
        aliases={"binding": outer} if naming == "output_alias" else {},
    )
    with pytest.raises(FederationError) as error:
        compile_semi_join_query(
            query, catalog, views=views, viewer=AuthContext(viewer_id="reader", roles=["reader"])
        )
    assert error.value.reason == "masked_bridge_key"


@pytest.mark.parametrize("naming", ["synonym", "view", "output_alias"])
def test_semi_join_unmasked_key_binding_uses_actual_emitted_coordinate(naming: str) -> None:
    catalog = _catalog()
    employees = catalog["employees"]
    catalog["employees"] = employees.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(update={"aliases": ["key_alias"]})
                if dimension.name == "id"
                else dimension
                for dimension in employees.dimensions
            ]
        }
    )
    views = {"keys": View(name="keys", fields={"identity": "employees.id"})}
    inner_ref = (
        "keys.identity"
        if naming == "view"
        else "employees.key_alias"
        if naming == "synonym"
        else "employees.id"
    )
    source = SemanticQuery(
        dimensions=[inner_ref], aliases={"exported": inner_ref} if naming == "output_alias" else {}
    )
    query = SemanticQuery(
        measures=["activity.active_secs"],
        semi_joins=[
            SemiJoin(
                dimension="activity.employee_id",
                select=inner_ref,
                source=source,
            )
        ],
    )
    plan = compile_semi_join_query(query, catalog, views=views)
    expected = "identity" if naming == "view" else "exported" if naming == "output_alias" else "id"
    assert plan.bindings[0].select_column == expected
    outer = plan.bind_outer(
        [Filter(dimension=plan.bindings[0].bind_dimension, op="in", values=[7])]
    )
    assert outer.fragments[0].params == {"p0": 7}


def test_compile_query_refuses_to_silently_drop_semi_joins() -> None:
    with pytest.raises(FederationError) as ei:
        compile_query(_query(), _catalog())
    assert ei.value.reason == "semi_join_needs_staged_compile"


def test_compile_federated_query_refuses_to_silently_drop_semi_joins() -> None:
    with pytest.raises(FederationError) as ei:
        compile_federated_query(_query(), _catalog())
    assert ei.value.reason == "semi_join_needs_staged_compile"
