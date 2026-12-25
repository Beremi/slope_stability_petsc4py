"""The cases of ``benchmarks/matlab-v1.0.0`` mirror the engine's MATLAB v1.0.0 set."""

from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("slope_stability", reason="the engine's Python package is not installed")

from slope_stability.catalog import compile_catalog, load_catalog
from slope_stability.compile import compile_problem

from petsc_ssr.assets.registry import repository_root
from petsc_ssr.case_config import translate_case_toml
from petsc_ssr.engine import documents, translate_case
from petsc_ssr.engine.launch import import_asset_mesh
from petsc_ssr.engine.policies import EngineBackendError, UnsupportedSettingError

SCRIPTS = documents.script_catalog_directory(documents.default_catalog_directory())
if not SCRIPTS.is_dir():
    pytest.skip("the engine submodule is not checked out", allow_module_level=True)

ROOT = repository_root()
PROFILES = documents.default_catalog_directory() / "profiles"
CASES = {path.parent.name: path for path in sorted((ROOT / "benchmarks/matlab-v1.0.0").glob("*/case.toml"))}
VARIANTS = {
    (item["case_id"], item["variant_id"]): item
    for item in json.loads((SCRIPTS / "index.json").read_text(encoding="utf-8"))["cases"]
}
#: This script already has a case among the benchmark cases, with the same problem.
IN_BENCHMARK_CASES = {("CASE-020", "canonical"): ROOT / "benchmarks/cases/3d-siopt-ll/case.toml"}
# Settings that every catalog case shares or that the engine tuned per case.  The adapter
# takes them from the catalog, so equal values here say nothing about the case file.
FROM_THE_CATALOG = {
    "linear.relative_tolerance", "linear.maximum_iterations", "linear.use_mdot_gemv",
    "nonlinear.maximum_line_search_trials", "profiles.pmg", "pmg.shared_point_balance",
    "pmg.coarse_solver", "pmg.smoother", "pmg.pre_smoothing_steps, pmg.post_smoothing_steps",
    "prescribed_saturation",
}  # fmt: skip


def _document(key: tuple[str, str]) -> dict:
    return json.loads((SCRIPTS / VARIANTS[key]["case_document"]).read_text(encoding="utf-8"))


def _case_of(key: tuple[str, str]) -> Path:
    if key in IN_BENCHMARK_CASES:
        return IN_BENCHMARK_CASES[key]
    return CASES[documents.script_case_name(_document(key)["provenance"]["origin"], key[1])]


def _edited(tmp_path: Path, name: str, *edits: tuple[str, str]) -> Path:
    text = CASES[name].read_text(encoding="utf-8")
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path = tmp_path / "case.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_every_variant_of_the_set_has_one_case() -> None:
    assert len(VARIANTS) == 29
    own = [_case_of(key) for key in VARIANTS if key not in IN_BENCHMARK_CASES]
    assert sorted(own) == sorted(CASES.values())
    assert len(set(own)) == len(own) == 28


# --------------------------------------------------------------------------
# Identity


def _compile_both(key: tuple[str, str], case: Path, directory: Path) -> tuple[str, str]:
    """Return the ``problem_id`` of the adapter's package and of the catalog's package."""
    translated = translate_case(case)
    package = compile_problem(
        asset=translated.asset,
        case=translated.case,
        mesh=import_asset_mesh(translated.asset, translated.mesh_path),
        destination=directory / "adapter",
    )
    report = compile_catalog(
        load_catalog(SCRIPTS), directory / "catalog", case_ids=[key[0]], variant_ids=[key[1]]
    )
    return package.problem_id, report["cases"][0]["problem_id"]


@pytest.fixture(scope="module")
def problem_ids(tmp_path_factory):
    directory = tmp_path_factory.mktemp("packages")
    # The large meshes first, so that no worker ends long after the others.
    order = sorted(VARIANTS, key=lambda key: -(SCRIPTS / "../../meshes" / VARIANTS[key]["mesh"]).stat().st_size)
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
        running = {
            key: pool.submit(_compile_both, key, _case_of(key), directory / "-".join(key)) for key in order
        }
        return {key: item.result() for key, item in running.items()}


@pytest.mark.parametrize("key", VARIANTS, ids="/".join)
def test_the_compiled_problem_is_that_of_the_catalog(problem_ids, key: tuple[str, str]) -> None:
    adapter, catalog = problem_ids[key]
    assert adapter == catalog


@pytest.mark.parametrize("key", VARIANTS, ids="/".join)
def test_the_input_is_that_of_the_catalog(key: tuple[str, str]) -> None:
    translated = translate_case(_case_of(key))
    # The benchmark case is known by its number in the regression catalog.
    assert translated.catalog_case == ("CASE-020" if key in IN_BENCHMARK_CASES else "/".join(key))
    assert translated.case.id == VARIANTS[key]["case_document_id"]
    assert translated.asset.id == VARIANTS[key]["asset_document_id"]
    taken = {item.engine_setting for item in translated.differences} - {""}
    if key not in IN_BENCHMARK_CASES:  # Its differences are in case_differences.json.
        assert taken <= FROM_THE_CATALOG


@pytest.mark.parametrize("name", CASES)
def test_the_case_file_itself_describes_the_problem(tmp_path: Path, name: str) -> None:
    """Compare what the case file says, not the catalog document that the adapter returns.

    Under another name a case keeps its own document.  That differs from the catalog's in
    three ways, which do not change the problem: identity and origin, the labels of
    the boundary rules, and which settings come from a profile and which from an override.
    """
    catalog = translate_case(CASES[name]).case.model_dump(mode="json", exclude_none=True)
    copy = translate_case(_edited(tmp_path, name, (f'\nid = "{name}"', '\nid = "copy"')))
    assert copy.catalog_case is None
    own = copy.case.model_dump(mode="json", exclude_none=True)
    assert own["id"] != catalog["id"]
    assert documents.effective_settings(own, PROFILES) == documents.effective_settings(catalog, PROFILES)
    for document in (own, catalog):
        for rule in document["boundary_rules"]:
            rule.pop("name")
        for key in ("id", "identity", "created_by", "provenance", "extensions", "profiles", "case_overrides"):
            document.pop(key, None)
    assert own == catalog


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("v1-2d-homo-ssr-direct", 'davis = "B"', 'davis = "A"'),
        ("v1-2d-homo-ssr-direct", "structured_h1.0", "h1.0"),
        ("v1-2d-homo-ssr-direct", 'element = "P2"', 'element = "P4"'),
        ("v1-2d-homo-ssr-direct", 'profile = "v1-direct"', 'profile = "v1-direct"\nd_lambda_init = 0.05'),
        ("v1-2d-homo-ssr-surface-load-indirect", 'profile = "surface_load"\n', ""),
        ("v1-2d-homo-ssr-surface-load-indirect", "lambda_init = 0.01", "lambda_init = 0.02"),
        ("v1-2d-homo-ssr-surface-load-indirect", "v1-indirect-it50", "v1-indirect-it100"),
        ("v1-2d-kozinec-ll", "2d_kozinec_v1", "2d_kozinec"),
        ("v1-3d-hetero-ll", 'profile = "roller_base"\n', ""),
        ("v1-3d-homo-seepage-ssr-indirect", 'element = "P2"', 'element = "P4"'),
    ],
)
def test_a_changed_case_loses_the_identity(tmp_path: Path, name: str, old: str, new: str) -> None:
    assert translate_case(CASES[name]).catalog_case is not None
    assert translate_case(_edited(tmp_path, name, (old, new))).catalog_case is None


# --------------------------------------------------------------------------
# What the adapter did not translate before


def test_direct_continuation_has_its_own_selector() -> None:
    direct = translate_case(CASES["v1-2d-homo-ssr-direct"]).case
    indirect = translate_case(CASES["v1-2d-homo-ssr-indirect"]).case
    assert direct.analysis.selector == "ssr.direct_potential"
    assert indirect.analysis.selector == "ssr.indirect_work_controlled"


def test_relaxed_states_are_allowed_only_on_request(tmp_path: Path) -> None:
    def allowed(path: Path) -> bool:
        case = translate_case(path).case.model_dump(mode="json", exclude_none=True)
        return documents.effective_settings(case, PROFILES).get("nonlinear.allow_relaxed", False)

    assert allowed(CASES["v1-2d-homo-ssr-indirect"]) is True
    assert allowed(CASES["v1-2d-homo-ssr-direct"]) is False
    assert allowed(ROOT / "benchmarks/cases/2d-homogeneous-ssr/case.toml") is False


ASSET = '''
from pathlib import Path
from petsc_ssr.assets.factories import build_problem_asset_2d

ASSET = build_problem_asset_2d(
    asset_id="loaded", asset_dir=Path({meshes!r}), default_variant="h1.0.msh",
    mesh_variants={{"h1.0.msh": {{"source": {{"path": "h1.0.msh"}}}}}},
    materials={{"soil": {{"c0": 6.0, "phi": 45.0, "psi": 0.0, "young": 4e4, "poisson": 0.3,
                          "gamma_sat": 20.0, "gamma_unsat": 20.0}}}},
    region_assignment={{"slope_mass": "soil"}},
    mechanics={{"dirichlet": [{{"target": "base", "components": ["x", "y"]}}], "neumann": [{rule!r}]}},
)
'''
PRESSURE = {"target": "crest", "kind": "traction", "value_model": {"type": "normal-pressure", "value": -50.0}}


def _loaded(tmp_path: Path, monkeypatch, rule: dict) -> Path:
    """Return a case whose asset has one Neumann rule."""
    from petsc_ssr.assets import registry

    asset = tmp_path / "meshes" / "loaded"
    asset.mkdir(parents=True)
    source = ASSET.format(meshes=str(ROOT / "meshes" / "2d_homo_slope"), rule=rule)
    (asset / "definition.py").write_text(source, encoding="utf-8")
    monkeypatch.setattr(registry, "meshes_root", lambda: tmp_path / "meshes")
    return _edited(
        tmp_path, "v1-2d-homo-ssr-indirect",
        ("2d_homo_slope", "loaded"), ("structured_h1.0", "h1.0"),
    )  # fmt: skip


def test_a_normal_pressure_becomes_a_natural_rule(tmp_path: Path, monkeypatch) -> None:
    case = translate_case(_loaded(tmp_path, monkeypatch, PRESSURE)).case
    rule = case.model_dump(mode="json", exclude_none=True)["boundary_rules"][-1]
    assert rule == {
        "name": "traction:crest",
        "field": "displacement",
        "condition": "natural",
        "support": "boundary:crest",
        "components": ["normal"],
        "value_model": "normal_pressure",
        "parameters": {"value": -50.0, "unit": "kPa"},
        "geometry_patch": "boundary:crest",
    }


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"value_model": {"type": "constant-traction", "value": [0.0, -50.0]}},
         UnsupportedSettingError, "normal-pressure"),
        ({"kind": "flux"}, UnsupportedSettingError, "normal-pressure"),
        ({"geometry": "arc"}, UnsupportedSettingError, r"neumann crest\.geometry"),
        ({"value_model": {"type": "normal-pressure"}}, EngineBackendError, "type and value"),
        ({"value_model": {"type": "normal-pressure", "value": -50.0, "scale": 2.0}},
         EngineBackendError, "type and value"),
        ({"target": "no_such_side"}, EngineBackendError, "no boundary named 'no_such_side'"),
    ],
)  # fmt: skip
def test_other_loads_are_refused(tmp_path: Path, monkeypatch, change, error, message) -> None:
    path = _loaded(tmp_path, monkeypatch, PRESSURE | change)
    with pytest.raises(error, match=message):
        translate_case(path)


# --------------------------------------------------------------------------
# What the legacy backend cannot run


@pytest.mark.parametrize("davis", ["A", "C"])
@pytest.mark.parametrize("name", ["3d-homogeneous-ssr-p2", "2d-luzec-ssr"])
def test_the_legacy_backend_refuses_davis_a_and_c(tmp_path: Path, name: str, davis: str) -> None:
    # Dry cases go to the one translator, cases with water to the other.
    translate, options = translate_case_toml, {}
    if name == "2d-luzec-ssr":
        pytest.importorskip("mpi4py", reason="the legacy backend needs mpi4py")
        from petsc_ssr.hydro_cases import translate_hydro_case_toml

        translate, options = translate_hydro_case_toml, {"allow_coupled": True}
    source = ROOT / "benchmarks/cases" / name / "case.toml"
    assert translate(source, **options).supported
    text = source.read_text(encoding="utf-8")
    assert text.count('davis = "B"') == 1
    path = tmp_path / "case.toml"
    path.write_text(text.replace('davis = "B"', f'davis = "{davis}"'), encoding="utf-8")
    refused = translate(path, **options)
    assert not refused.supported
    assert f"davis = '{davis}'" in refused.reason
    assert "Davis B only" in refused.reason and "--backend engine" in refused.reason


def test_the_legacy_backend_refuses_curved_meshes() -> None:
    refused = translate_case_toml(CASES["v1-2d-homo-ssr-indirect"])
    assert not refused.supported
    assert "geometry order 2" in refused.reason and "--backend engine" in refused.reason
