"""Translate a benchmark case and its mesh asset into the engine's input documents.

The case file (``case.toml``), the asset definition (``meshes/<asset>/definition.py``)
and the named profiles are the input.  The output is a validated set of engine
documents: one asset, one case and the selected profiles.  When the problem and the
settings that take effect equal those of a case in the engine's catalogs, the catalog's
own document is returned, so that the run has the catalog's identity.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import tomllib
from slope_protocol import content_id
from slope_stability.authoring import (
    Asset,
    Case,
    Profile,
    load_document,
    validate_documents,
)

from ..assets import load_problem_asset
from ..assets.api import HeadBCSpec, HydraulicStateSpec, NeumannBCSpec
from ..assets.factories import CanonicalProblemAsset
from ..assets.registry import repository_root
from ..config.case_schema import RunCaseConfig, load_run_case_config
from .policies import (
    CATALOG_CASE,
    LEGACY_BEHAVIOUR,
    NOT_CARRIED,
    Difference,
    EngineBackendError,
    UnsupportedSettingError,
    translate_policies,
)

_LICENSE = "BSD-2-Clause"
_VERSION = {"major": 1, "minor": 0, "patch": 0}
_CELL_TYPES = {2: "triangle", 3: "tetrahedron"}
_AXES = {2: ("x", "y"), 3: ("x", "y", "z")}
_ORDERS = {"P1": 1, "P2": 2, "P4": 4}
_SELECTORS = {
    "ll": "limit_load.work_controlled",
    "ssr": "ssr.indirect_work_controlled",
    "ssr-direct": "ssr.direct_potential",
    "seepage": "seepage.steady_unconfined",
}
_SUPPORT_KINDS = {"boundary": "boundary", "nodeset": "node_set", "region": "region"}

_FIELDS = ("displacement", "strain", "stress", "material_branch", "plastic_indicator", "yield_residual")
_OUTPUTS = {
    "ll": ("load_factor", "work_control", "maximum_displacement", *_FIELDS),
    "ssr": ("safety_factor", "continuation", *_FIELDS),
    "seepage": (
        "pore_pressure", "pressure_gradient", "saturation", "global_flux_balance",
        "nonlinear_history", "conductivity", "hydraulic_ramp", "hydraulic_epsilon",
        "pressure_flux", "darcy_velocity",
    ),
}
_COUPLED_BEFORE = ("pore_pressure", "pressure_gradient", "saturation")
_COUPLED_AFTER = (
    "conductivity", "hydraulic_ramp", "hydraulic_epsilon", "pressure_flux",
    "darcy_velocity", "global_flux_balance", "coupled_body_force",
)
# Keys that say where a document came from rather than what is computed.
_ENVELOPE = ("id", "created_by", "provenance", "extensions", "identity")


@dataclass(frozen=True)
class EngineInput:
    """Validated engine documents of one case, ready to compile and run."""

    asset: Asset
    case: Case
    profiles: tuple[Profile, ...]
    mesh_path: Path
    differences: tuple[Difference, ...]
    #: The catalog case that this input is identical to, or None: ``CASE-NNN`` of the
    #: regression catalog, or ``CASE-NNN/<variant>`` of the MATLAB v1.0.0 set.
    catalog_case: str | None
    #: The translated case file, and its text when it was read.
    source_path: Path
    source_text: str


@dataclass(frozen=True)
class _CatalogEntry:
    case_id: str
    source_case: str | None
    document: dict[str, Any]


def default_catalog_directory() -> Path:
    """Return the regression catalog of the engine submodule."""
    return repository_root() / "extern" / "slope_stability_petsc" / "cases" / "catalog"


def script_catalog_directory(catalog: Path) -> Path:
    """Return the set with the MATLAB v1.0.0 scripts, which lies beside the regression catalog."""
    return catalog.parent / "matlab-v1.0.0"


def script_case_name(origin: str, variant: str) -> str:
    """Return the name here of a variant in the engine's MATLAB v1.0.0 set.

    ``slope_stability_2D_homo_SSR.m`` with ``v1-direct`` is ``v1-2d-homo-ssr-direct``.
    A limit-load script has one variant, and its name says so already.
    """
    script = origin.rpartition("/")[2].partition(".m@")[0].removeprefix("slope_stability_")
    parts = ["v1", script.lower().replace("_", "-")]
    if variant != "v1-limit-load":
        parts.append(variant.removeprefix("v1-"))
    return "-".join(parts)


@lru_cache(maxsize=4)
def _load_catalog(directory: Path) -> tuple[_CatalogEntry, ...]:
    if not (directory / "index.json").is_file():
        raise EngineBackendError(
            f"No engine case catalog at {directory}. Fetch the engine with "
            "`git submodule update --init extern/slope_stability_petsc`."
        )
    entries = [
        _CatalogEntry(record["case_id"], record["source_case"], document)
        for record, document in _catalog_records(directory)
    ]
    known = {entry.document["id"] for entry in entries}
    scripts = script_catalog_directory(directory)
    if (scripts / "index.json").is_file():
        entries += [
            _CatalogEntry(
                f"{record['case_id']}/{record['variant_id']}",
                script_case_name(document["provenance"]["origin"], record["variant_id"]),
                document,
            )
            for record, document in _catalog_records(scripts)
            # The set also refers to documents of the regression catalog.
            if document["id"] not in known
        ]
    return tuple(entries)


def _catalog_records(directory: Path) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    records = json.loads((directory / "index.json").read_text(encoding="utf-8"))["cases"]
    return [
        (record, json.loads((directory / record["case_document"]).read_text(encoding="utf-8")))
        for record in records
    ]


# --------------------------------------------------------------------------
# Envelope


def _document(kind: str, name: str, title: str, origin: str, content: Mapping[str, Any]) -> dict[str, Any]:
    document = {
        "kind": f"slope_stability.{kind}",
        "schema_version": dict(_VERSION),
        "created_by": {
            "tool": "petsc-ssr-engine-adapter",
            "tool_version": "1",
            "source_id": content_id(dict(content)),
        },
        "provenance": {"origin": origin, "license": _LICENSE},
        "extensions": {},
        "identity": {"name": name, "title": title},
        **content,
    }
    document["id"] = content_id(document)
    return document


def _parse(document: Mapping[str, Any]) -> Any:
    _check_units(document)
    return load_document(json.dumps(document))


# The engine computes in these units and does not convert numbers given in others.
INTERNAL_UNITS = frozenset({"1", "degree", "kN/m^3", "kPa", "m", "m/s"})
# Divisors from other units to the internal ones; a division gives the catalog's numbers.
_DIVISORS = {("m/s", "m/s"): 1.0, ("m/day", "m/s"): 86400.0}


def document_units(value: Any, path: str = "") -> list[tuple[str, str]]:
    """List every unit named in a document with the place where it stands."""
    if isinstance(value, Mapping):
        found = []
        for key, item in value.items():
            where = f"{path}.{key}" if path else str(key)
            if key == "unit" or str(key).endswith("_unit"):
                found.append((where, str(item)))
            else:
                found += document_units(item, where)
        return found
    if isinstance(value, (list, tuple)):
        return [entry for item in value for entry in document_units(item, f"{path}[]")]
    return []


def _check_units(document: Mapping[str, Any]) -> None:
    # Extensions are notes; the engine does not read them.
    content = {key: item for key, item in document.items() if key != "extensions"}
    for path, unit in document_units(content):
        if unit not in INTERNAL_UNITS:
            raise EngineBackendError(f"{path} is in {unit!r}; the engine takes {sorted(INTERNAL_UNITS)}")


def _convert(value: float, source: str, target: str) -> dict[str, Any]:
    try:
        divisor = _DIVISORS[source, target]
    except KeyError:
        raise EngineBackendError(f"No conversion from {source!r} to {target!r} is known") from None
    return _quantity(float(value) / divisor, target)


def _origin(path: Path) -> str:
    """Name a source file without revealing where the checkout lives."""
    try:
        return "petsc-ssr:" + path.resolve().relative_to(repository_root()).as_posix()
    except ValueError:
        return f"petsc-ssr:{path.name}"


# --------------------------------------------------------------------------
# Mesh assets


def _physical_names(path: Path) -> list[tuple[int, str]]:
    """Read ``$PhysicalNames`` of a Gmsh 4.1 file without loading the mesh."""
    names: list[tuple[int, str]] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip() == "$PhysicalNames":
                count = int(next(stream))
                for _ in range(count):
                    dimension, _, name = next(stream).split(maxsplit=2)
                    names.append((int(dimension), name.strip().strip('"')))
                return names
            if line.strip() == "$Nodes":
                break
    raise EngineBackendError(f"{path.name} has no $PhysicalNames section")


def _supports(path: Path) -> list[dict[str, Any]]:
    supports = []
    for dimension, name in sorted(_physical_names(path), key=lambda item: item[1]):
        prefix = name.partition(":")[0]
        if prefix not in _SUPPORT_KINDS:
            raise EngineBackendError(f"{path.name}: physical group {name!r} has no known prefix")
        supports.append({"name": name, "kind": _SUPPORT_KINDS[prefix], "dimension": dimension})
    return supports


def translate_asset(
    asset: str, variant: str | None = None, *, catalog_directory: Path | None = None
) -> tuple[Asset, Path]:
    """Return the engine asset document and the mesh file of one mesh variant.

    The catalog's own document is returned when it describes the same mesh file.
    """
    definition = load_problem_asset(asset)
    document, mesh_path = _asset_document(
        definition, variant, catalog_directory or default_catalog_directory()
    )
    return _parse(document), mesh_path


def _asset_document(
    definition: CanonicalProblemAsset, variant: str | None, catalog: Path
) -> tuple[dict[str, Any], Path]:
    if definition.boundary_geometry_specs():
        raise UnsupportedSettingError(
            f"meshes/{definition.asset_id}/definition.py: boundary_geometry",
            sorted(definition.boundary_geometry_specs()),
            "the adapter translates straight-sided meshes only",
        )
    resolved = definition.resolve_variant(variant)
    mesh_path = resolved.mesh_path
    if mesh_path is None or not mesh_path.is_file():
        raise EngineBackendError(f"Mesh variant {resolved.name!r} of {definition.asset_id!r} has no mesh file")
    order = int(resolved.metadata.get("geometry_order", 1))
    digest = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
    # The document describes the mesh only.  Several definitions may use one mesh with
    # other materials or conditions, so the name comes from the mesh file.
    family, short = mesh_path.parent.name, mesh_path.stem
    name = f"asset.{family}.{short}.g{order}"
    supports = _supports(mesh_path)
    for directory in (catalog, script_catalog_directory(catalog)):
        catalog_path = directory / "assets" / f"{name}.json"
        if not catalog_path.is_file():
            continue
        document = json.loads(catalog_path.read_text(encoding="utf-8"))
        # The engine may add supports that it derives from the mesh itself.
        if document["mesh_source"]["sha256"] == digest and all(
            item in document["supports"] for item in supports
        ):
            return document, mesh_path
    content = {
        "mesh_source": {
            "importer": "gmsh.msh4",
            "path": f"meshes/{digest}.msh",
            "sha256": digest,
        },
        "dimension": definition.dimension,
        "cell_type": _CELL_TYPES[definition.dimension],
        "coordinate_order": order,
        "variants": [{"name": short}],
        "supports": supports,
    }
    title = f"{family} {short} G{order}"
    return _document("asset", name, title, _origin(mesh_path), content), mesh_path


# --------------------------------------------------------------------------
# Case content


def _quantity(value: float, unit: str) -> dict[str, Any]:
    return {"value": float(value), "unit": unit}


def _materials(definition: CanonicalProblemAsset, config: RunCaseConfig, supports: set[str]) -> list[dict[str, Any]]:
    regions = sorted(name.partition(":")[2] for name in supports if name.startswith("region:"))
    assignment = definition.region_assignment()
    missing = [region for region in regions if region not in assignment]
    if missing:
        raise EngineBackendError(f"Mesh regions {missing} have no material in {definition.asset_id!r}")
    materials = []
    models = definition.material_models()
    if config.problem.analysis != "seepage":
        for region in regions:
            values = models[assignment[region]].parameters
            if models[assignment[region]].mechanical_row() is None:
                raise EngineBackendError(f"Material {assignment[region]!r} has no mechanical parameters")
            parameters = {
                "cohesion": _quantity(values["c0"], "kPa"),
                "friction_angle": _quantity(values["phi"], "degree"),
                "dilation_angle": _quantity(values["psi"], "degree"),
                "young_modulus": _quantity(values["young"], "kPa"),
                "poisson_ratio": _quantity(values["poisson"], "1"),
                "saturated_unit_weight": _quantity(values["gamma_sat"], "kN/m^3"),
                "unsaturated_unit_weight": _quantity(values["gamma_unsat"], "kN/m^3"),
                "davis": config.problem.davis_type.strip().upper(),
            }
            materials.append(
                {
                    "name": f"mechanics:{region}",
                    "support": f"region:{region}",
                    "model": "mohr_coulomb",
                    "parameters": parameters,
                }
            )
    if _has_seepage(config):
        seepage = definition.seepage_spec()
        if seepage is None:
            raise EngineBackendError(f"Asset {definition.asset_id!r} defines no seepage data")
        values = definition.hydraulic_conductivity()
        order = {name: index for index, name in enumerate(models)}
        for region in regions:
            index = 0 if len(values) == 1 else order[assignment[region]]
            materials.append(
                {
                    "name": f"hydraulic:{region}",
                    "support": f"region:{region}",
                    "model": "steady_unconfined_darcy",
                    "parameters": {
                        "conductivity": _convert(values[index], seepage.conductivity_unit, "m/s"),
                        "water_unit_weight": _quantity(seepage.water_unit_weight, "kN/m^3"),
                    },
                }
            )
    return materials


def _has_seepage(config: RunCaseConfig) -> bool:
    return config.problem.analysis == "seepage" or config.problem.seepage_coupled


def _support(target: str, supports: set[str]) -> str:
    """Prefer the node set of that name over the boundary, as the legacy solver does."""
    for name in (f"nodeset:{target}", f"boundary:{target}"):
        if name in supports:
            return name
    raise EngineBackendError(f"The mesh has no node set or boundary named {target!r}")


def _definition_setting(definition: CanonicalProblemAsset, name: str) -> str:
    return f"meshes/{definition.asset_id}/definition.py: {name}"


def _displacement_rules(
    definition: CanonicalProblemAsset, variant: str | None, profile_name: str, supports: set[str]
) -> list[dict[str, Any]]:
    mechanics = definition.mechanics_spec()
    if mechanics is None:
        raise EngineBackendError(f"Asset {definition.asset_id!r} defines no mechanics")
    if profile_name not in mechanics.profiles:
        raise EngineBackendError(
            f"[mesh].profile = {profile_name!r} is not one of {sorted(mechanics.profiles)}"
        )
    profile = mechanics.profiles[profile_name]
    mesh = definition.resolve_variant(variant).name
    if not profile.fits(mesh):
        raise EngineBackendError(
            f"[mesh].profile = {profile_name!r} does not fit mesh variant {mesh!r}, which lacks some of its supports"
        )
    rules = []
    for index, item in enumerate(profile.dirichlet):
        values = [0.0] * len(item.components) if item.values is None else list(item.values)
        if any(values):
            raise UnsupportedSettingError(
                _definition_setting(definition, f"dirichlet {item.target}"),
                values,
                "the adapter translates zero displacements only, like the legacy solver",
            )
        rules.append(
            {
                "name": f"displacement:{profile_name}:{index:02d}",
                "field": "displacement",
                "condition": "essential",
                "support": _support(item.target, supports),
                "components": list(item.components),
                "value_model": "constant_vector",
                "parameters": {"value": values, "unit": "m"},
            }
        )
    return rules + [_traction_rule(definition, item, supports) for item in profile.neumann]


def _traction_rule(
    definition: CanonicalProblemAsset, item: NeumannBCSpec, supports: set[str]
) -> dict[str, Any]:
    """Translate a constant traction along the outward normal; a negative value is a pressure."""
    setting = _definition_setting(definition, f"neumann {item.target}")
    model = dict(item.value_model)
    kind = str(model.pop("type", "")).strip().lower().replace("_", "-")
    if item.kind.strip().lower() != "traction" or kind != "normal-pressure":
        raise UnsupportedSettingError(
            f"{setting}.value_model.type", kind, "the adapter translates `normal-pressure` tractions only"
        )
    if item.geometry is not None:
        raise UnsupportedSettingError(
            f"{setting}.geometry", item.geometry, "it takes the shape of a boundary from the mesh"
        )
    if set(model) != {"value"}:
        raise EngineBackendError(f"{setting}.value_model must have the entries type and value")
    # A load needs edges or faces, so a node set does not do.
    support = f"boundary:{item.target}"
    if support not in supports:
        raise EngineBackendError(f"The mesh has no boundary named {item.target!r}")
    return {
        "name": f"traction:{item.target}",
        "field": "displacement",
        "condition": "natural",
        "support": support,
        "components": ["normal"],
        "value_model": "normal_pressure",
        "parameters": _quantity(model["value"], "kPa"),
        "geometry_patch": support,
    }


def _points(model: Mapping[str, Any], setting: str) -> tuple[list[float], list[float]]:
    """Return coordinates and levels of a water level along x, constant outside."""
    axis = str(model.get("axis", "x")).strip().lower()
    if axis != "x":
        raise UnsupportedSettingError(f"{setting}.axis", axis, "a water level varies along x")
    for side in ("left_mode", "right_mode"):
        mode = str(model.get(side, "constant")).strip().lower()
        if mode != "constant":
            raise UnsupportedSettingError(
                f"{setting}.{side}", mode, "a water level is constant outside its points"
            )
    points = [(float(x), float(level)) for x, level in model["points"]]
    return [x for x, _ in points], [level for _, level in points]


_HEAD_KEYS = {
    "dry": set(),
    "constant_level": {"level"},
    "piecewise_linear_level": {"axis", "points", "left_mode", "right_mode"},
}


def _head_rule(
    definition: CanonicalProblemAsset,
    index: int,
    item: HeadBCSpec,
    unit_weight: float,
    supports: set[str],
    differences: list[Difference],
) -> dict[str, Any]:
    setting = _definition_setting(definition, f"head_bcs {item.target}")
    kind = item.kind.strip().lower()
    if kind not in _HEAD_KEYS:
        raise UnsupportedSettingError(f"{setting}.kind", item.kind, "it has no such head condition")
    model = dict(item.value_model)
    scope = str(model.pop("scope", "support_only")).strip().lower()
    unknown = sorted(set(model) - _HEAD_KEYS[kind])
    if unknown:
        raise UnsupportedSettingError(f"{setting}.{unknown[0]}", model[unknown[0]], "it is unknown")
    if kind == "dry":
        value_model, parameters = "constant_scalar", _quantity(0.0, "kPa")
    elif kind == "constant_level":
        value_model = "hydrostatic"
        parameters = {
            "reference_level": float(model["level"]),
            "reference_pressure": 0.0,
            "unit_weight": float(unit_weight),
            "length_unit": "m",
            "pressure_unit": "kPa",
        }
    else:
        coordinates, values = _points(model, setting)
        value_model = "piecewise_linear_level"
        parameters = {
            "coordinates": coordinates,
            "values": values,
            "coordinate_unit": "m",
            "value_unit": "m",
        }
        if len(coordinates) > 2:
            differences.append(
                Difference(
                    LEGACY_BEHAVIOUR,
                    f"{setting}.points",
                    len(coordinates),
                    "boundary_rules.piecewise_linear_level",
                    len(coordinates),
                    "the legacy solver uses only the first and the last point of the level",
                )
            )
    if scope == "domain_below_head":
        differences.append(
            Difference(
                NOT_CARRIED,
                f"{setting}.scope",
                scope,
                "",
                None,
                "it only sets the starting pressure; the engine computes its own",
            )
        )
    elif scope != "support_only":
        raise UnsupportedSettingError(f"{setting}.scope", scope, "it has no such option")
    return {
        "name": f"head:{index:02d}",
        "field": "pore_pressure",
        "condition": "essential",
        "support": _support(item.target, supports),
        "components": ["scalar"],
        "value_model": value_model,
        "parameters": parameters,
    }


def _prescribed_saturation(
    definition: CanonicalProblemAsset,
    state: HydraulicStateSpec,
    config: RunCaseConfig,
    differences: list[Difference],
) -> dict[str, Any]:
    setting = _definition_setting(definition, "hydraulic_state")
    if state.kind != "piecewise_linear_level":
        raise UnsupportedSettingError(f"{setting}.kind", state.kind, "it takes a piecewise linear level")
    if _has_seepage(config):
        raise UnsupportedSettingError(
            setting, state.kind, "it takes the saturation of a coupled case from its own seepage solution"
        )
    unknown = sorted(set(state.value_model) - _HEAD_KEYS["piecewise_linear_level"])
    if unknown:
        raise UnsupportedSettingError(f"{setting}.{unknown[0]}", state.value_model[unknown[0]], "it is unknown")
    coordinates, levels = _points(state.value_model, setting)
    differences.append(
        Difference(
            LEGACY_BEHAVIOUR,
            setting,
            state.kind,
            "prescribed_saturation",
            "applied",
            "the engine uses the unsaturated unit weight above this level; "
            "the legacy solver ignores the level and uses the saturated weight everywhere",
        )
    )
    return {"axis": "x", "coordinates": coordinates, "levels": levels, "length_unit": "m"}


def _content(
    definition: CanonicalProblemAsset,
    config: RunCaseConfig,
    asset: Mapping[str, Any],
    differences: list[Difference],
) -> dict[str, Any]:
    """Describe the physical problem of a case, without its solver settings."""
    analysis = config.problem.analysis
    element = config.problem.elem_type.strip().upper()
    if element not in _ORDERS:
        raise UnsupportedSettingError("[mesh].element", element, "it has P1, P2 and P4 elements")
    if config.geometry:
        name, value = min(config.geometry.items())
        raise UnsupportedSettingError(
            f"[geometry].{name}", value, "it fixes the quadrature rule for each element order"
        )
    mechanics = analysis != "seepage"
    seepage = _has_seepage(config)
    if seepage and analysis == "ll":
        raise UnsupportedSettingError(
            "[problem].analysis", analysis, "it does not define how a load factor acts on seepage loads"
        )
    supports = {item["name"] for item in asset["supports"]}
    direct = analysis == "ssr" and config.continuation.method == "direct"
    selector = "ssr-direct" if direct else analysis
    content: dict[str, Any] = {
        "asset": {"name": asset["identity"]["name"], "variant": asset["variants"][0]["name"]},
        "discretization": {
            "field_order": _ORDERS[element],
            "coordinate_order": asset["coordinate_order"],
        },
        "materials": _materials(definition, config, supports),
        "physics": {
            "mechanics": mechanics,
            "seepage": seepage,
            "coupling": "pressure_gradient_and_weight" if mechanics and seepage else "none",
        },
        "boundary_rules": [],
        "analysis": {"selector": _SELECTORS[selector]},
    }
    if mechanics:
        profile = config.problem.profile or definition.default_profile
        content["boundary_rules"] += _displacement_rules(
            definition, config.problem.mesh_variant, profile, supports
        )
        spec = definition.mechanics_spec()
        if spec is not None and spec.hydraulic_state is not None:
            content["prescribed_saturation"] = _prescribed_saturation(
                definition, spec.hydraulic_state, config, differences
            )
    if seepage:
        spec = definition.seepage_spec()
        if spec.flux_bcs:
            raise UnsupportedSettingError(
                _definition_setting(definition, "flux_bcs"),
                [item.target for item in spec.flux_bcs],
                "the adapter translates head conditions only",
            )
        content["boundary_rules"] += [
            _head_rule(definition, index, item, spec.water_unit_weight, supports, differences)
            for index, item in enumerate(spec.head_bcs)
        ]
    outputs: Sequence[str] = _OUTPUTS[analysis]
    if mechanics and seepage:
        outputs = (*_COUPLED_BEFORE, *outputs, *_COUPLED_AFTER)
    content["required_outputs"] = list(outputs)
    return content


# --------------------------------------------------------------------------
# Comparison with the catalog


def _find_catalog_case(
    config: RunCaseConfig, content: Mapping[str, Any], catalog: Sequence[_CatalogEntry]
) -> _CatalogEntry | None:
    """Find the catalog case of the same name, else one with the same problem."""
    comparable = [
        entry
        for entry in catalog
        if entry.document["discretization"] == content["discretization"]
        and entry.document["analysis"] == content["analysis"]
    ]
    for entry in comparable:
        if entry.source_case == config.problem.name:
            return entry
    for entry in comparable:
        if _same_problem(content, entry):
            return entry
    return None


def _same_problem(content: Mapping[str, Any], entry: _CatalogEntry) -> bool:
    """Whether a catalog case has this physical problem; labels of rules do not matter."""

    def unlabelled(value: Any) -> Any:
        return [{key: item[key] for key in item if key != "name"} for item in value]

    keys = {*content, *entry.document} - {
        *_ENVELOPE, "kind", "schema_version", "profiles", "case_overrides"
    }  # fmt: skip
    return all(
        unlabelled(content.get(key, ())) == unlabelled(entry.document.get(key, ()))
        if key == "boundary_rules"
        else content.get(key) == entry.document.get(key)
        for key in keys
    )


def _leaves(value: Any, path: str = "") -> dict[str, Any]:
    """Flatten a document; named list items are addressed by name."""
    if isinstance(value, Mapping):
        items = [(str(key), item) for key, item in value.items()]
    elif isinstance(value, list) and value and all(isinstance(i, Mapping) and "name" in i for i in value):
        items = [(f"[{item['name']}]", {k: v for k, v in item.items() if k != "name"}) for item in value]
    else:
        return {path: value}
    leaves: dict[str, Any] = {}
    for key, item in items:
        child = f"{path}{key}" if key.startswith("[") or not path else f"{path}.{key}"
        leaves.update(_leaves(item, child))
    return leaves


def _summary(value: Any) -> Any:
    if isinstance(value, list) and value and all(isinstance(item, Mapping) for item in value):
        return [item["name"] for item in value]
    return value


def _catalog_differences(
    content: Mapping[str, Any], entry: _CatalogEntry
) -> list[Difference]:
    reference = {k: v for k, v in entry.document.items() if k not in {*_ENVELOPE, "kind", "schema_version"}}
    if content["asset"] == reference["asset"]:
        ours, theirs = _leaves(content), _leaves(reference)
        reason = f"the case file differs from the catalog's {entry.case_id}"
    else:
        # Another mesh: every material and rule differs, so name them only.
        ours = {key: _summary(value) for key, value in content.items()}
        theirs = {key: _summary(value) for key, value in reference.items()}
        reason = f"the case file describes another problem than the catalog's {entry.case_id}"
    differences = []
    for key in sorted(set(ours) | set(theirs)):
        if key.startswith("profiles.") or (key in ours and key in theirs and ours[key] == theirs[key]):
            continue
        if key == "profiles":
            continue
        differences.append(
            Difference(CATALOG_CASE, key, ours.get(key), key, theirs.get(key), reason)
        )
    return differences


# --------------------------------------------------------------------------
# Entry point


def translate_case(
    path: str | Path,
    *,
    catalog_directory: str | Path | None = None,
    settings: Mapping[str, float | int] | None = None,
) -> EngineInput:
    """Translate one ``case.toml`` into validated engine documents.

    Args:
        path: The benchmark case file.
        catalog_directory: Engine case catalog; defaults to the submodule's.
        settings: Engine settings, by path, that the caller asks for in addition to the
            case file, such as ``linear.relative_tolerance``.

    Raises:
        UnsupportedSettingError: The case uses a setting that the engine lacks.
        EngineBackendError: The case or its asset is incomplete.
    """
    path = Path(path)
    directory = Path(catalog_directory or default_catalog_directory()).resolve()
    catalog = _load_catalog(directory)
    text = path.read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    _check_support_profile(raw)
    # The rank count only matters for the legacy solver's coarse-level layout.
    config = load_run_case_config(path, world_size=1)
    definition = load_problem_asset(config.problem.asset)
    asset, mesh_path = _asset_document(definition, config.problem.mesh_variant, directory)

    differences: list[Difference] = []
    content = _content(definition, config, asset, differences)
    entry = _find_catalog_case(config, content, catalog)
    profiles_directory = directory / "profiles"
    policies = translate_policies(
        config,
        profiles_directory=profiles_directory,
        catalog_case=None if entry is None else entry.document,
    )
    if settings:
        policies = policies.with_settings(settings)
    differences = [*policies.differences, *differences]
    preset = config.export.preset
    if preset != "standard":
        differences.append(
            Difference(
                NOT_CARRIED, "output.preset", preset, "", None,
                "the engine always writes its complete result; presets shape the legacy files",
            )
        )
    selections = dict(policies.selections)
    generated: dict[str, dict[str, Any]] = {}
    selections["output"] = _output_profile(content, entry, profiles_directory, generated)
    content["profiles"] = selections
    content["case_overrides"] = (
        {"resolution_overrides": policies.overrides} if policies.overrides else {}
    )

    catalog_case = None
    if entry is not None and _equals_catalog(content, entry, config.problem.name, profiles_directory):
        document, catalog_case = entry.document, entry.case_id
        # The catalog may reach the same settings with other profiles.
        selections, generated = dict(document["profiles"]), {}
    else:
        if entry is not None and entry.source_case == config.problem.name:
            differences += _catalog_differences(content, entry)
        document = _document(
            "case",
            f"case.petsc-ssr.{config.problem.name}",
            f"{config.problem.name} {config.problem.elem_type}",
            _origin(path),
            content,
        )
    profiles = tuple(
        _parse(generated[name]) if name in generated else load_document(profiles_directory / f"{name}.json")
        for _, name in sorted(selections.items())
    )
    result = EngineInput(
        asset=_parse(asset),
        case=_parse(document),
        profiles=profiles,
        mesh_path=mesh_path,
        differences=tuple(differences),
        catalog_case=catalog_case,
        source_path=path.resolve(),
        source_text=text,
    )
    validate_documents(asset=result.asset, case=result.case, profiles=result.profiles).require_valid()
    return result


def _check_support_profile(raw: Mapping[str, Any]) -> None:
    """The legacy loader accepts this second spelling but ignores it."""
    value = raw.get("physics", {}).get("mechanics", {}).get("profile")
    if value is not None and value != raw.get("mesh", {}).get("profile"):
        raise EngineBackendError(
            f"[physics.mechanics].profile = {value!r} has no effect; set [mesh].profile instead"
        )


def _output_profile(
    content: Mapping[str, Any],
    entry: _CatalogEntry | None,
    directory: Path,
    generated: dict[str, dict[str, Any]],
) -> str:
    if entry is not None and entry.document["required_outputs"] == content["required_outputs"]:
        return entry.document["profiles"]["output"]
    selector = content["analysis"]["selector"].partition(".")[0].replace("_", "-")
    coupled = "-coupled" if content["physics"]["coupling"] != "none" else ""
    name = f"output.petsc-ssr-{selector}{coupled}"
    generated[name] = _document(
        "profile", name, f"standard output of a {selector}{coupled} run", "petsc-ssr:engine-adapter",
        {
            "family": "output",
            "policy": {
                "quantities": content["required_outputs"],
                "history": True,
                "frequency": "accepted_state",
            },
        },
    )
    return name


def _equals_catalog(
    content: Mapping[str, Any], entry: _CatalogEntry, name: str, profiles_directory: Path
) -> bool:
    """Whether a case is the catalog case of its name: same problem, same effective settings."""
    return (
        entry.source_case == name
        and _same_problem(content, entry)
        and effective_settings(content, profiles_directory)
        == effective_settings(entry.document, profiles_directory)
    )


def effective_settings(
    document: Mapping[str, Any], profiles_directory: Path
) -> dict[str, Any] | None:
    """Return the settings of a case document by path: its profiles, then its overrides.

    None means that a selected profile is not a document of the catalog.
    """
    settings: dict[str, Any] = {}
    for family, name in document["profiles"].items():
        path = profiles_directory / f"{name}.json"
        if not path.is_file():
            return None
        policy = json.loads(path.read_text(encoding="utf-8"))["policy"]
        settings.update({f"{family}.{key}": value for key, value in policy.items()})
    return settings | document["case_overrides"].get("resolution_overrides", {})


__all__ = [
    "EngineInput",
    "default_catalog_directory",
    "effective_settings",
    "script_case_name",
    "script_catalog_directory",
    "translate_asset",
    "translate_case",
]
