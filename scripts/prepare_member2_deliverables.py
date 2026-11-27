"""Build Member 2's reproducible integration and dataset-comparison artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from pipeline import identify_source, integrate_datasets, load_dataset, read_dataset_columns
from preprocessing import prepare_unsupervised_features

MAPPING = ROOT / "config" / "feature_mapping.json"
OUT = ROOT / "deliverables" / "member2"
SOURCES = ("kaggle_synthetic", "uci_portuguese")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_inputs() -> dict[str, Path]:
    found: dict[str, Path] = {}
    metadata_path = ROOT / "data" / "metadata.json"
    if metadata_path.exists():
        try:
            for item in json.loads(metadata_path.read_text(encoding="utf-8")).get("datasets", []):
                candidate = Path(item.get("path", ""))
                if candidate.is_file():
                    detected = identify_source(read_dataset_columns(candidate), MAPPING)["source"]
                    source = detected if detected in SOURCES else item.get("source")
                    if source in SOURCES:
                        found[source] = candidate
        except (OSError, json.JSONDecodeError):
            pass
    candidates = {
        "kaggle_synthetic": ["data/raw/kaggle_synthetic.csv", "student_dropout_project_outputs/cleaned_kaggle.csv"],
        "uci_portuguese": ["data/raw/uci_portuguese.csv", "student_dropout_project_outputs/cleaned_uci.csv"],
    }
    for source, paths in candidates.items():
        if source not in found:
            for relative in paths:
                candidate = ROOT / relative
                if candidate.is_file():
                    found[source] = candidate
                    break
    missing = [source for source in SOURCES if source not in found]
    if missing:
        raise FileNotFoundError("Could not locate source CSV(s): " + ", ".join(missing) +
                                ". Supply both --kaggle and --uci paths.")
    return found


def count_labels(series: pd.Series) -> dict[str, int]:
    return {"<UNRESOLVED>" if pd.isna(key) else str(key): int(value)
            for key, value in series.value_counts(dropna=False).items()}


def display_counts(source: str, counts: dict[str, int], binary: bool = False) -> str:
    if source == "kaggle_synthetic":
        names = {"0": "Retained (0)", "1": "Dropout (1)"}
    elif source == "uci_portuguese" and binary:
        names = {"0": "Graduate (0)", "1": "Dropout (1)", "<UNRESOLVED>": "Enrolled, unresolved"}
    else:
        names = {}
    return "<br>".join(f"{names.get(key, key)}: {value:,}" for key, value in counts.items())


def build(kaggle: Path, uci: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = {"kaggle_synthetic": kaggle.resolve(), "uci_portuguese": uci.resolve()}
    items = [{"source": source, "path": str(inputs[source])} for source in SOURCES]
    preserve = integrate_datasets(items, MAPPING, "preserve", "keep")
    binary = integrate_datasets(items, MAPPING, "binary_dropout", "keep")
    preserve_path = output_dir / "integrated_preserve_labels.csv"
    binary_path = output_dir / "integrated_binary_dropout.csv"
    preserve["data"].to_csv(preserve_path, index=False)
    binary["data"].to_csv(binary_path, index=False)

    # Prepare independent, label-free feature matrices so source effects do not
    # dominate a pooled clustering/PCA result.
    unsupervised_files: dict[str, str] = {}
    for source in SOURCES:
        part = preserve["data"].loc[preserve["data"]["source"].eq(source)].copy()
        part = part.drop(columns=[c for c in part.columns if c.endswith("__missing")])
        matrix = prepare_unsupervised_features(part)
        filename = f"{source}_unsupervised_features.csv"
        matrix.to_csv(output_dir / filename, index=False)
        unsupervised_files[source] = filename

    source_rows: list[dict[str, Any]] = []
    for source in SOURCES:
        raw = load_dataset(inputs[source])
        preserve_source = preserve["data"].loc[preserve["data"]["source"].eq(source)]
        binary_source = binary["data"].loc[binary["data"]["source"].eq(source)]
        mapped_inputs = preserve["mapping"][source]["features"]
        mapped_raw_names = {name.strip() for val in mapped_inputs.values() for name in val.split(" + ")}
        target_name = preserve["mapping"][source]["target"]
        consumed = mapped_raw_names | {target_name}
        unmapped = [str(column) for column in raw.columns if str(column) not in consumed]
        target_counts = count_labels(raw[target_name])
        binary_counts = count_labels(binary_source["target_binary_dropout"])
        source_rows.append({
            "source": source,
            "original_rows": len(raw),
            "original_columns": len(raw.columns),
            "original_missing_cells": int(raw.isna().sum().sum()),
            "exact_duplicate_rows": int(raw.duplicated().sum()),
            "integrated_rows": len(preserve_source),
            "integrated_columns": len(preserve["data"].columns),
            "integrated_missing_cells": int(preserve_source.isna().sum().sum()),
            "target_column": target_name,
            "original_target_counts_json": json.dumps(target_counts, ensure_ascii=False, sort_keys=True),
            "binary_target_counts_json": json.dumps(binary_counts, ensure_ascii=False, sort_keys=True),
            "mapped_feature_columns_json": json.dumps(mapped_inputs, ensure_ascii=False, sort_keys=True),
            "unmapped_original_columns_json": json.dumps(unmapped, ensure_ascii=False),
            "unsupervised_rows": len(preserve_source),
            "unsupervised_features": len(pd.read_csv(output_dir / unsupervised_files[source], nrows=0).columns),
        })
    comparison_path = output_dir / "original_vs_integrated_comparison.csv"
    pd.DataFrame(source_rows).to_csv(comparison_path, index=False)

    report_lines = [
        "# Member 2: dataset integration and comparison",
        "",
        "Generated by `python scripts/prepare_member2_deliverables.py`. Source rows are concatenated only after the declared feature map is applied. No records are joined by row number or assumed student identity.",
        "",
        "## Source and integrated summary",
        "",
        "| Source | Original shape | Original missing | Exact duplicates | Integrated rows | Original outcomes | Binary outcomes |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for row in source_rows:
        original_outcomes = display_counts(row["source"], json.loads(row["original_target_counts_json"]))
        binary_outcomes = display_counts(row["source"], json.loads(row["binary_target_counts_json"]), binary=True)
        report_lines.append(f"| {row['source']} | {row['original_rows']:,} × {row['original_columns']} | {row['original_missing_cells']:,} | {row['exact_duplicate_rows']:,} | {row['integrated_rows']:,} | {original_outcomes} | {binary_outcomes} |")
    report_lines += [
        "",
        "## Interpretation and handling rules",
        "",
        "- The preserved-label export keeps Kaggle's 0/1 label and UCI's Dropout, Graduate, and Enrolled labels in `target_original`.",
        "- The binary export is separate. UCI Enrolled rows receive a null binary target and are excluded by the supervised preprocessing step; they are not relabelled as graduates.",
        "- Exact duplicate rows are reported and kept in these deliverables. The interactive integration page also offers an explicit within-source removal option. No cross-source deduplication is performed.",
        "- Harmonized features are limited to the documented mapping. Source-only columns remain listed in the comparison CSV and are not silently treated as equivalent.",
        "- Unsupervised feature matrices exclude source and target columns and are prepared separately per source. Their transforms are for exploratory clustering/PCA, not supervised test metrics.",
        "- Structural missingness in the integrated output reflects fields not available in a source. It is reported and flagged, then imputed only inside a model-preparation pipeline.",
        "",
        "## Artifacts",
        "",
        f"- `{preserve_path.name}`: row-wise integrated data with original targets preserved.",
        f"- `{binary_path.name}`: separate binary dropout experiment target.",
        f"- `{comparison_path.name}`: source-level original-versus-integrated counts, mappings, and class summaries.",
    ]
    report_path = output_dir / "dataset_comparison_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    manifest = {
        "mapping_file": str(MAPPING.relative_to(ROOT)),
        "target_modes": ["preserve", "binary_dropout"],
        "duplicate_policy": "keep and report exact duplicates within each source",
        "row_operation": "feature mapping followed by row-wise concatenation; no row-number joins",
        "inputs": {source: {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                            "sha256": sha256(path)} for source, path in inputs.items()},
        "outputs": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                    for path in [preserve_path, binary_path, comparison_path, report_path]},
        "source_summary": source_rows,
        "unsupervised_feature_files": unsupervised_files,
    }
    manifest_path = output_dir / "integration_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"output_dir": str(output_dir), "source_summary": source_rows,
            "unsupervised_feature_files": unsupervised_files,
            "outputs": [str(p) for p in [preserve_path, binary_path, comparison_path, report_path, manifest_path]]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle", type=Path)
    parser.add_argument("--uci", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    defaults = discover_inputs()
    print(json.dumps(build(args.kaggle or defaults["kaggle_synthetic"],
                           args.uci or defaults["uci_portuguese"], args.output), indent=2))


if __name__ == "__main__":
    main()
