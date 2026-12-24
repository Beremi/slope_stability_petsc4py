"""Reviewed table of the differences between the case files and the engine runs.

``case_differences.json`` lists every difference that the adapter reports for the
benchmark cases, with the cases it applies to and an optional ``review`` note.
After an intended change, rewrite the table and review the diff::

    python tests/engine/difference_table.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from petsc_ssr.engine import translate_case

ROOT = Path(__file__).resolve().parents[2]
CASE_DIRECTORY = ROOT / "benchmarks" / "cases"
TABLE = Path(__file__).with_name("case_differences.json")
_FIELDS = ("kind", "setting", "requested", "engine_setting", "engine", "reason")


def case_files() -> dict[str, Path]:
    return {path.parent.name: path for path in sorted(CASE_DIRECTORY.glob("*/case.toml"))}


def key(entry: dict[str, Any]) -> str:
    return json.dumps([entry[name] for name in _FIELDS], sort_keys=True)


def load_table() -> list[dict[str, Any]]:
    return json.loads(TABLE.read_text(encoding="utf-8"))


def expected_differences(case: str) -> list[str]:
    return sorted(key(entry) for entry in load_table() if case in entry["cases"])


def reported_differences(path: Path) -> list[str]:
    return sorted(key(item.as_dict()) for item in translate_case(path).differences)


def _write() -> None:
    notes = {key(entry): entry["review"] for entry in load_table()} if TABLE.exists() else {}
    entries: dict[str, dict[str, Any]] = {}
    for case, path in case_files().items():
        for item in translate_case(path).differences:
            identity = key(item.as_dict())
            entry = entries.setdefault(
                identity,
                {**item.as_dict(), "review": notes.get(identity, ""), "cases": []},
            )
            entry["cases"].append(case)
    ordered = sorted(entries.values(), key=lambda item: (item["kind"], item["setting"], item["engine_setting"]))
    TABLE.write_text(json.dumps(ordered, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _write()
