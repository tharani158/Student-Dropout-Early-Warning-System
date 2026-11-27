"""Auditable feature availability lists for downstream model experiments."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

CONFIG = Path(__file__).resolve().parent / "config" / "feature_groups.json"


def _key(value: str) -> str:
    return "".join(character.lower() for character in str(value) if character.isalnum())


def feature_groups(frame: pd.DataFrame, source: str) -> dict:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    groups = config.get(source)
    if not groups:
        return {"source": source, "groups": {}, "stages": {}, "unassigned_columns": list(frame.columns)}
    actual_by_key: dict[str, str] = {}
    for column in frame.columns:
        key = _key(column)
        if key in actual_by_key:
            raise ValueError(f"Ambiguous normalized column name: {actual_by_key[key]} and {column}")
        actual_by_key[key] = str(column)
    declared = [column for values in groups.values() for column in values]
    missing = [column for column in declared if _key(column) not in actual_by_key]
    if missing:
        raise ValueError(f"Feature-group columns missing from {source}: {sorted(set(missing))}")
    declared_actual = {actual_by_key[_key(column)] for column in declared}
    target_key = "Target" if source == "uci_portuguese" else "Dropout"
    target = actual_by_key.get(_key(target_key), target_key)
    identifier = actual_by_key.get(_key("Student_ID"))
    excluded = {target, identifier} - {None}
    unassigned = sorted(set(frame.columns) - declared_actual - excluded)
    actual_groups = {name: [actual_by_key[_key(column)] for column in columns]
                     for name, columns in groups.items()}
    stages = {}
    if source == "uci_portuguese":
        stages = {"enrollment": actual_groups["enrollment"],
                  "after_first_semester": actual_groups["enrollment"] + actual_groups["first_semester"],
                  "after_second_semester": actual_groups["enrollment"] + actual_groups["first_semester"] + actual_groups["second_semester"]}
    return {"source": source, "target": target, "excluded": sorted(excluded),
            "groups": actual_groups, "stages": stages, "unassigned_columns": unassigned}
