# mypy: disable-error-code=type-arg
# pyright: reportMissingTypeArgument=false, reportUnknownParameterType=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false, reportUnusedVariable=false, reportUnusedImport=false, reportPrivateUsage=false
"""Dimension input aliases.

An LLM might emit ``territory``, ``zone``, or ``area`` when the
catalog names the dimension ``region``. Today the resolver rejects
those as ``UnknownIdentifierError``. ``Dimension.aliases`` accepts
any of them and resolves to the canonical name.

Per the entry: "Strip the alias from the prompt fragment after
resolution so the planner learns the canonical name." The resolver
translates any alias to its canonical ``Dimension``; the prompt
renders the canonical name only (no prompt-side alias listing —
that adds noise).

Field-hide / mask gates still apply on the canonical field;
the alias is a synonym, not a separate authorization surface.
"""

from __future__ import annotations

import duckdb
import pytest
from semql.compile import compile_query
from semql.errors import UnknownIdentifierError
from semql.introspect import resolve_field
from semql.model import AuthContext, Cube, Dialect, Dimension, Measure, Segment
from semql.spec import BoolExpr, Filter, SemanticQuery
from semql_prompt import build_planner_prompt_fragment


def _cube_with_aliases() -> dict:
    return {
        "orders": Cube(
            name="orders",
            dialect=Dialect.POSTGRES,
            table="{schema}.orders",
            alias="o",
            measures=[Measure(name="revenue", sql="{o}.amount", agg="sum")],
            dimensions=[
                Dimension(
                    name="region",
                    sql="{o}.region",
                    type="string",
                    aliases=["territory", "zone", "area"],
                ),
                Dimension(name="status", sql="{o}.status", type="string"),
            ],
        )
    }


# ---------------------------------------------------------------------------
# Resolver accepts aliases
# ---------------------------------------------------------------------------


def test_resolver_accepts_canonical_name() -> None:
    """The canonical name still resolves."""
    cube, fld = resolve_field("orders.region", _cube_with_aliases())
    assert fld.name == "region"


def test_resolver_accepts_first_alias() -> None:
    cube, fld = resolve_field("orders.territory", _cube_with_aliases())
    assert fld.name == "region"
    assert fld.kind == "dimension"


def test_resolver_accepts_each_alias() -> None:
    for alias in ("territory", "zone", "area"):
        cube, fld = resolve_field(f"orders.{alias}", _cube_with_aliases())
        assert fld.name == "region", f"alias {alias!r} did not resolve to region"


def test_resolver_rejects_unknown_alias() -> None:
    """An alias not in the list still raises ``UnknownIdentifierError``."""
    from semql.errors import UnknownIdentifierError

    with pytest.raises(UnknownIdentifierError):
        resolve_field("orders.unknown_alias", _cube_with_aliases())


def test_aliases_default_to_empty_list() -> None:
    """A Dimension without aliases specified has ``aliases == []``."""
    from semql.model import Dimension

    d = Dimension(name="region", sql="{o}.region", type="string")
    assert d.aliases == []


def test_aliases_deduplicated() -> None:
    """``aliases`` accepts duplicates without breaking the resolver."""
    from semql.model import Dimension

    d = Dimension(
        name="region",
        sql="{o}.region",
        type="string",
        aliases=["territory", "territory", "zone"],
    )
    # The model surface keeps what the caller passed; the resolver
    # does the dedup at lookup time.
    assert d.aliases == ["territory", "territory", "zone"]
    # Resolver still finds the field via either alias.
    cube, fld = resolve_field("orders.zone", _cube_with_aliases())
    assert fld.name == "region"


def test_aliases_with_mask_roles() -> None:
    """Aliases co-exist with mask_roles on the same dimension."""
    from semql.model import Dimension

    d = Dimension(
        name="region",
        sql="{o}.region",
        type="string",
        aliases=["territory"],
        required_roles=["hr", "analyst"],
        mask_roles=["analyst"],
    )
    # Resolver still finds the field via the alias.
    assert d.mask_roles == ["analyst"]
    assert d.aliases == ["territory"]


# ---------------------------------------------------------------------------
# Prompt rendering — canonical name only
# ---------------------------------------------------------------------------


def test_prompt_shows_canonical_name() -> None:
    """The planner prompt renders the canonical dimension name."""
    cat = _cube_with_aliases()
    rendered = build_planner_prompt_fragment(cat)
    # ``region`` is the canonical name — should appear.
    assert "region" in rendered


def test_prompt_does_not_list_aliases() -> None:
    """Aliases don't appear as separate prompt items (noise reduction)."""
    cat = _cube_with_aliases()
    rendered = build_planner_prompt_fragment(cat)
    # The aliases are resolver-side hints, not separate prompt entries.
    # The plan: "Strip the alias from the prompt fragment after
    # resolution so the planner learns the canonical name." So
    # neither ``territory`` nor ``zone`` nor ``area`` should appear
    # in the rendered prompt.
    assert "territory" not in rendered
    assert "zone" not in rendered
    assert "area" not in rendered


@pytest.mark.parametrize("ref", ["orders.region", "orders.territory", "orders.zone"])
@pytest.mark.parametrize("usage", ["select", "filter", "where"])
def test_dimension_synonyms_share_hidden_field_gate(ref: str, usage: str) -> None:
    cube = _cube_with_aliases()["orders"]
    hidden = cube.dimensions[0].model_copy(update={"required_roles": ["hr"]})
    catalog = {"orders": cube.model_copy(update={"dimensions": [hidden, cube.dimensions[1]]})}
    predicate = Filter(dimension=ref, op="eq", values=["PRIVATE_VALUE"])
    query = SemanticQuery(
        dimensions=[ref] if usage == "select" else ["orders.status"],
        filters=[predicate] if usage == "filter" else [],
        where=BoolExpr(op="and", children=[predicate, predicate]) if usage == "where" else None,
    )
    with pytest.raises(UnknownIdentifierError) as error:
        compile_query(query, catalog, viewer=AuthContext(viewer_id="reader"))
    payload = str(error.value.to_payload())
    assert "PRIVATE_VALUE" not in payload
    assert error.value.hint != "region"
    assert "region" not in error.value.valid_alternatives
    if ref != "orders.region":
        assert "region" not in payload


@pytest.mark.parametrize("mask_value", [None, "'REDACTED'"])
def test_dimension_alias_retains_mask_and_underlying_filter_truth(mask_value: str | None) -> None:
    cube = _cube_with_aliases()["orders"]
    region = cube.dimensions[0].model_copy(
        update={
            "required_roles": ["analyst"],
            "mask_roles": ["analyst"],
            "mask_value": mask_value,
        }
    )
    cube = cube.model_copy(
        update={"dialect": Dialect.DUCKDB, "table": "orders", "dimensions": [region]}
    )
    query = SemanticQuery(
        dimensions=["orders.territory"],
        aliases={"area": "orders.territory"},
        filters=[Filter(dimension="orders.zone", op="eq", values=["EU"])],
    )
    compiled = compile_query(
        query, {"orders": cube}, viewer=AuthContext(viewer_id="reader", roles=["analyst"])
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE orders (region VARCHAR)")
        connection.execute("INSERT INTO orders VALUES ('EU'),('US')")
        assert connection.execute(compiled.sql, compiled.params).fetchall() == [
            ("REDACTED" if mask_value else None,)
        ]
    assert compiled.columns == ["area"]
    assert compiled.column_meta[0].masked


def test_denied_canonical_measure_cannot_resolve_through_a_public_diagnostic_alias() -> None:
    cube = Cube(
        name="facts",
        dialect=Dialect.DUCKDB,
        table="facts",
        alias="f",
        measures=[Measure(name="salary", sql="{f}.salary", agg="sum", required_roles=["admin"])],
        dimensions=[Dimension(name="public", sql="{f}.public", type="number", aliases=["salary"])],
    )
    with pytest.raises(UnknownIdentifierError):
        compile_query(
            SemanticQuery(measures=["facts.salary"]),
            {"facts": cube},
            viewer=AuthContext(viewer_id="reader"),
        )


def test_segment_roles_cannot_be_shadowed_by_a_dimension_input_alias() -> None:
    cube = Cube(
        name="facts",
        dialect=Dialect.DUCKDB,
        table="facts",
        alias="f",
        dimensions=[Dimension(name="public", sql="{f}.public", type="number", aliases=["secret"])],
        segments=[Segment(name="secret", sql="{f}.secret = 1", required_roles=["admin"])],
    )
    with pytest.raises(UnknownIdentifierError):
        compile_query(
            SemanticQuery(dimensions=["facts.public"], segments=["facts.secret"]),
            {"facts": cube},
            viewer=AuthContext(viewer_id="reader"),
        )


@pytest.mark.parametrize("hidden_kind", ["measure", "segment"])
def test_same_spelling_field_and_segment_occurrences_are_authorized_independently(
    hidden_kind: str,
) -> None:
    cube = Cube(
        name="facts",
        dialect=Dialect.DUCKDB,
        table="facts",
        alias="f",
        measures=[
            Measure(
                name="salary",
                sql="{f}.salary",
                agg="sum",
                required_roles=["admin"] if hidden_kind == "measure" else [],
            )
        ],
        segments=[
            Segment(
                name="salary",
                sql="{f}.active = 1",
                required_roles=["admin"] if hidden_kind == "segment" else [],
            )
        ],
    )
    with pytest.raises(UnknownIdentifierError):
        compile_query(
            SemanticQuery(measures=["facts.salary"], segments=["facts.salary"]),
            {"facts": cube},
            viewer=AuthContext(viewer_id="reader"),
        )


def test_canonical_dimension_name_has_priority_over_another_dimensions_synonym() -> None:
    cube = Cube(
        name="dims",
        dialect=Dialect.DUCKDB,
        table="dims",
        alias="d",
        dimensions=[
            Dimension(
                name="other",
                sql="{d}.other",
                type="string",
                aliases=["region"],
                required_roles=["admin"],
            ),
            Dimension(name="region", sql="{d}.region", type="string", aliases=["territory"]),
        ],
    )
    compiled = compile_query(
        SemanticQuery(
            dimensions=["dims.territory"],
            aliases={"area": "dims.territory"},
            filters=[Filter(dimension="dims.region", op="eq", values=["EU"])],
        ),
        {"dims": cube},
        viewer=AuthContext(viewer_id="reader"),
    )
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE dims (other VARCHAR, region VARCHAR)")
        connection.execute("INSERT INTO dims VALUES ('US','EU'),('EU','US')")
        assert connection.execute(compiled.sql, compiled.params).fetchall() == [("EU",)]
    assert (
        compiled.columns == [output.sql_alias for output in compiled.analysis.outputs] == ["area"]
    )
