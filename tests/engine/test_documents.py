"""Translation of the benchmark cases and mesh assets into engine documents."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("slope_stability", reason="the engine's Python package is not installed")

from petsc_ssr.assets.registry import available_problem_assets, load_problem_asset
from petsc_ssr.cli import main as cli_main
from petsc_ssr.engine import documents, translate_asset, translate_case
from petsc_ssr.engine.policies import (
    DIFFERENCE_KINDS,
    EngineBackendError,
    UnsupportedSettingError,
)

sys.path.insert(0, str(Path(__file__).parent))
import difference_table as table

CATALOG = documents.default_catalog_directory()
if not CATALOG.is_dir():
    pytest.skip("the engine submodule is not checked out", allow_module_level=True)

CASES = table.case_files()
# These case files describe something else than the catalog case of their name.
NOT_IN_CATALOG = {
    "3d-heterogeneous-seepage-ssr-comsol",
    "3d-homogeneous-seepage-ssr-concave",
}
VARIANTS = [
    (asset, variant)
    for asset in available_problem_assets()
    for variant in load_problem_asset(asset).list_variants()
]


def _catalog_documents(directory: str) -> dict[str, dict]:
    paths = (CATALOG / directory).glob("*.json")
    items = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    return {item["id"]: item for item in items}


def test_there_are_21_case_files() -> None:
    assert len(CASES) == 21


@pytest.mark.parametrize("name", CASES)
def test_case_is_the_catalog_case_or_differs_only_as_listed(name: str) -> None:
    result = translate_case(CASES[name])
    assert sorted(table.key(item.as_dict()) for item in result.differences) == (
        table.expected_differences(name)
    ), "unreviewed or outdated differences; see tests/engine/difference_table.py"
    catalog = _catalog_documents("cases")
    if name in NOT_IN_CATALOG:
        assert result.catalog_case is None
        assert result.case.id not in catalog
        assert any(item.kind == "catalog_case" for item in result.differences)
    else:
        assert result.case.id in catalog
        origin = catalog[result.case.id]["provenance"]["origin"]
        assert origin.endswith(f"/{name}/case.toml")
        assert not any(item.kind == "catalog_case" for item in result.differences)


def test_difference_table_is_well_formed() -> None:
    entries = table.load_table()
    assert len({table.key(entry) for entry in entries}) == len(entries)
    for entry in entries:
        assert entry["kind"] in DIFFERENCE_KINDS
        assert entry["reason"]
        assert entry["cases"] and set(entry["cases"]) <= set(CASES)


def _edited(tmp_path: Path, name: str, *edits: tuple[str, str]) -> Path:
    text = CASES[name].read_text(encoding="utf-8")
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path = tmp_path / "case.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_limit_load_with_seepage_is_refused(tmp_path: Path) -> None:
    path = _edited(
        tmp_path, "2d-luzec-ssr",
        ('model = "mohr_coulomb_ssr"', 'model = "mohr_coulomb_limit_load"'),
        ('\nprofile = "indirect-classic"', '\nprofile = "direct-limit-load"'),
        ('\nprofile = "indirect-regularized-it50"', '\nprofile = "limit-load-regularized-it100"'),
    )  # fmt: skip
    with pytest.raises(UnsupportedSettingError, match=r"\[problem\]\.analysis = 'll'.*seepage"):
        translate_case(path)


def test_an_edited_case_gets_its_own_identity_and_reports_the_edit(tmp_path: Path) -> None:
    path = _edited(tmp_path, "2d-homogeneous-ssr", ("\nomega_max = 70000000.0", "\nomega_max = 500.0"))
    result = translate_case(path)
    assert result.catalog_case is None
    assert result.case.case_overrides["resolution_overrides"]["continuation.maximum_work"] == 500.0
    extra = {table.key(item.as_dict()) for item in result.differences} - set(
        table.expected_differences("2d-homogeneous-ssr")
    )
    assert len(extra) == 1 and "maximum_work" in extra.pop()
    # The document must not say where the user's file lies.
    assert str(tmp_path) not in result.case.model_dump_json()


def test_a_renamed_copy_keeps_the_tuned_policy_but_not_the_identity(tmp_path: Path) -> None:
    path = _edited(tmp_path, "2d-homogeneous-ssr", ('\nid = "2d-homogeneous-ssr"', '\nid = "mine"'))
    result = translate_case(path)
    assert result.catalog_case is None
    assert result.case.identity.name == "case.petsc-ssr.mine"
    assert result.case.profiles.pmg == "pmg.block-fgmres-p2"


LIMIT_LOADS = {
    "2d-homogeneous-ll": "CASE-002", "2d-kozinec-ll": "CASE-004", "3d-heterogeneous-ll": "CASE-008",
    "3d-homogeneous-ll": "CASE-014", "3d-siopt-ll": "CASE-020",
}  # fmt: skip


@pytest.mark.parametrize("name", LIMIT_LOADS)
def test_the_limit_loads_have_the_settings_of_their_catalog_cases(tmp_path: Path, name: str) -> None:
    assert translate_case(CASES[name]).catalog_case == LIMIT_LOADS[name]
    # Under another name the adapter returns its own document, not that of the catalog.
    own = translate_case(_edited(tmp_path, name, (f'\nid = "{name}"', '\nid = "copy"')))
    assert own.catalog_case is None
    catalog = json.loads((CATALOG / "cases" / f"{LIMIT_LOADS[name]}-canonical.json").read_text())
    settings = _settings(own)
    assert settings == documents.effective_settings(catalog, CATALOG / "profiles")
    assert settings["continuation.relative_slope_tolerance"] == 0.005
    assert settings["nonlinear.stopping_tolerance"] == 1e-6
    assert settings["linear.relative_tolerance"] == 0.1


def _settings(result) -> dict:
    case = result.case.model_dump(mode="json", exclude_none=True)
    return documents.effective_settings(case, CATALOG / "profiles")


def test_the_old_limit_load_profiles_give_the_old_settings(tmp_path: Path) -> None:
    path = _edited(
        tmp_path, "2d-homogeneous-ll",
        ('\nprofile = "limit-load-relative-slope"', '\nprofile = "direct-limit-load"'),
        ('\nprofile = "limit-load-tight-it100"', '\nprofile = "limit-load-regularized-it100"'),
    )  # fmt: skip
    result = translate_case(path)
    assert result.catalog_case is None
    settings = _settings(result)
    assert "continuation.relative_slope_tolerance" not in settings
    assert settings["continuation.factor_increment_stop"] == 1e-3
    assert settings["continuation.maximum_accepted_states"] == 100
    assert settings["nonlinear.relative_tolerance"] == settings["nonlinear.stopping_tolerance"] == 1e-4
    # The catalog's 1e-1 belongs to its Newton tolerance of 1e-6.
    assert settings["linear.relative_tolerance"] == 1e-2


@pytest.mark.parametrize(
    ("asset", "element"), [("2d_homo_slope", "P2"), ("2d_homo_slope", "P4"), ("3d_homo_slope", "P2")]
)
def test_a_generated_limit_load_has_the_tight_settings(tmp_path: Path, asset: str, element: str) -> None:
    arguments = ["mine-ll", "--asset", asset, "--analysis", "ll", "--element", element]
    created = tmp_path / "mine-ll" / "case.toml"
    assert cli_main.main(["benchmark", "init", *arguments, "--cases-root", str(tmp_path), "--no-notebooks"]) == 0
    result = translate_case(created)
    # The profile pmg.pmg-deflated-baseline is generated, so only the overrides are read here.
    settings = result.case.case_overrides["resolution_overrides"]
    assert not any(item.setting == "linear.rtol" for item in result.differences)
    assert settings["continuation.relative_slope_tolerance"] == 0.005
    assert settings["continuation.factor_increment_stop"] == 0
    assert settings["continuation.maximum_accepted_states"] == 255
    assert settings["nonlinear.relative_tolerance"] == settings["nonlinear.stopping_tolerance"] == 1e-6
    assert settings["linear.relative_tolerance"] == 0.1
    # The value that the note in the generated file names.
    assert settings["continuation.maximum_work"] == 1.2e7


@pytest.mark.parametrize(
    ("name", "setting", "message"),
    [
        ("2d-homogeneous-ll", "relative_slope_tol = 1.0", "must be at least 0 and below 1"),
        ("2d-homogeneous-ll", "relative_slope_tol = -0.1", "must be at least 0 and below 1"),
        ("2d-homogeneous-ll", "step_max = 256", "at most 255 accepted states"),
        ("2d-homogeneous-ssr", "relative_slope_tol = 0.005", "ends a limit load only"),
        ("2d-homogeneous-ssr", "step_max = 257", "at most 256 accepted states"),
    ],
)
def test_wrong_continuation_limits_are_errors(tmp_path: Path, name: str, setting: str, message: str) -> None:
    path = _edited(tmp_path, name, ("\nomega_max = ", f"\n{setting}\nomega_max = "))
    with pytest.raises(EngineBackendError, match=message):
        translate_case(path)


def test_a_new_kind_of_case_gets_generated_output_documents(tmp_path: Path) -> None:
    path = _edited(
        tmp_path, "2d-homogeneous-ssr",
        ('\nid = "2d-homogeneous-ssr"', '\nid = "mine"'), ('\nelement = "P2"', '\nelement = "P4"'),
    )
    result = translate_case(path)
    output = next(item for item in result.profiles if item.family == "output")
    assert output.identity.name == "output.petsc-ssr-ssr"
    assert result.case.discretization.field_order == 4


def test_unsupported_case_settings_are_refused(tmp_path: Path) -> None:
    quadrature = CASES["3d-homogeneous-ssr-p2"].read_text(encoding="utf-8")
    path = tmp_path / "case.toml"
    path.write_text(quadrature + "\n[geometry]\nquadrature_rule = 24\n", encoding="utf-8")
    with pytest.raises(UnsupportedSettingError, match=r"\[geometry\]\.quadrature_rule.*legacy backend"):
        translate_case(path)
    path = _edited(tmp_path, "3d-homogeneous-ssr-p2", ('\nelement = "P2"', '\nelement = "P3"'))
    with pytest.raises(UnsupportedSettingError, match=r"\[mesh\]\.element.*legacy backend"):
        translate_case(path)


@pytest.mark.parametrize("profile", ["direct-debug", "gamg-p1-baseline"])
def test_unsupported_solver_profiles_are_refused(tmp_path: Path, profile: str) -> None:
    path = _edited(
        tmp_path, "2d-homogeneous-ssr",
        ('\nprofile = "pmg-deflated-baseline"', f'\nprofile = "{profile}"'),
    )
    with pytest.raises(UnsupportedSettingError, match="legacy backend"):
        translate_case(path)


def test_ignored_support_profile_is_an_error(tmp_path: Path) -> None:
    path = _edited(
        tmp_path, "3d-homogeneous-ssr-p2", ('\ndavis = "B"', '\ndavis = "B"\nprofile = "legacy_rollers"')
    )
    with pytest.raises(EngineBackendError, match=r"set \[mesh\]\.profile"):
        translate_case(path)


def test_a_support_profile_of_other_meshes_is_an_error(tmp_path: Path) -> None:
    path = _edited(
        tmp_path, "3d-heterogeneous-ll",
        ('\nvariant = "adaptive_family_b_l1"', '\nvariant = "adaptive_family_b_l1"\nprofile = "legacy_c_rollers"'),
    )
    with pytest.raises(EngineBackendError, match="'legacy_c_rollers' does not fit mesh variant 'adaptive_family_b_l1"):
        translate_case(path)


@pytest.mark.parametrize(("asset", "variant"), VARIANTS)
def test_every_mesh_variant_has_an_asset_document(asset: str, variant: str) -> None:
    document, mesh = translate_asset(asset, variant)
    definition = load_problem_asset(asset)
    order = definition.resolve_variant(variant).metadata.get("geometry_order", 1)
    # Named after the mesh, which another asset may own.
    assert document.identity.name == f"asset.{mesh.parent.name}.{mesh.stem}.g{order}"
    assert document.coordinate_order == order
    assert mesh.is_file()
    names = {item.name.partition(":")[2] for item in document.supports if item.kind != "region"}
    regions = {item.name.partition(":")[2] for item in document.supports if item.kind == "region"}
    assert regions == set(definition.region_assignment())
    targets = {item.target for item in getattr(definition.seepage_spec(), "head_bcs", ())}
    mechanics = definition.mechanics_spec()
    if mechanics is not None:
        for name, profile in mechanics.profiles.items():
            missing = {item.target for item in profile.dirichlet} - names
            assert bool(missing) != profile.fits(definition.resolve_variant(variant).name), (name, missing)
    assert targets <= names


def test_generated_assets_equal_the_catalog_assets(tmp_path: Path) -> None:
    """Without a catalog the adapter generates the same content the catalog holds."""
    catalog = _catalog_documents("assets") | _catalog_documents("../matlab-v1.0.0/assets")
    compared = set()
    for asset, variant in VARIANTS:
        catalogued, _ = translate_asset(asset, variant)
        if catalogued.id not in catalog:
            continue
        generated, _ = translate_asset(asset, variant, catalog_directory=tmp_path)
        left, right = (item.model_dump(mode="json") for item in (generated, catalogued))
        extra = [item for item in right["supports"] if item not in left["supports"]]
        assert [item["name"] for item in extra] in (
            [], ["boundary:homogeneous_hydraulic_reference"],
        )
        right["supports"] = [item for item in right["supports"] if item not in extra]
        for key in ("id", "created_by", "provenance", "extensions"):
            left.pop(key), right.pop(key)
        if catalogued.created_by.tool == "slope-stability-mesh":
            # The engine's mesh generator puts the name in the title.
            left["identity"].pop("title"), right["identity"].pop("title")
        assert left == right
        compared.add(catalogued.id)
    assert compared == set(catalog)


# The units the engine computes in.  It does not convert numbers given in others.
_ENGINE_UNITS = {"kPa", "kN/m^3", "m", "m/s", "degree", "1"}


def _units(document: object) -> set[str]:
    content = document.model_dump(mode="json", exclude_none=True, exclude={"extensions"})
    return {unit for _, unit in documents.document_units(content)}


@pytest.mark.parametrize("name", CASES)
def test_a_case_names_engine_units_only(name: str) -> None:
    translated = translate_case(CASES[name])
    assert "kN/m^3" in _units(translated.case)
    for document in (translated.case, translated.asset, *translated.profiles):
        assert _units(document) <= _ENGINE_UNITS


@pytest.mark.parametrize(("asset", "variant"), VARIANTS)
def test_an_asset_names_engine_units_only(asset: str, variant: str) -> None:
    assert _units(translate_asset(asset, variant)[0]) <= _ENGINE_UNITS


def test_luzec_conductivities_are_converted_from_metres_per_day() -> None:
    translated = translate_case(CASES["2d-luzec-ssr"])
    values = {
        item.name: item.parameters["conductivity"]
        for item in translated.case.materials if item.name.startswith("hydraulic:")
    }
    assert values["hydraulic:S1"] == {"value": pytest.approx(1e-8), "unit": "m/s"}
    assert values["hydraulic:S2"] == {"value": pytest.approx(1e-3), "unit": "m/s"}
    assert translated.catalog_case == "CASE-006"


@pytest.mark.parametrize("path", ["unit", "length_unit"])
def test_a_document_in_another_unit_is_refused(path: str) -> None:
    with pytest.raises(EngineBackendError, match="parameters.*MPa"):
        documents._parse({"materials": [{"parameters": {"value": 1.0, path: "MPa"}}]})
    with pytest.raises(EngineBackendError, match="No conversion"):
        documents._convert(1.0, "ft/day", "m/s")


def test_the_adapter_loads_neither_mpi4py_nor_petsc4py() -> None:
    """Importing and translating must not start MPI in the calling process."""
    code = (
        "import sys\n"
        "import petsc_ssr.engine\n"
        "import petsc_ssr.engine.documents, petsc_ssr.engine.launch, petsc_ssr.engine.policies\n"
        "import petsc_ssr.engine.results\n"
        f"petsc_ssr.engine.translate_case({str(CASES['2d-luzec-ssr'])!r})\n"
        "print([n for n in ('mpi4py', 'petsc4py', 'petsc_ssr.native._core') if n in sys.modules])\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=120
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[]"
