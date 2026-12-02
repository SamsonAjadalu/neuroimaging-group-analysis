#!/usr/bin/env python3
"""Run the analysis branches selected by the configured outcomes."""

import argparse
import configparser
from pathlib import Path
import re

from analysis_core import Statistics
from group_stats import items, model_predictors, run_analysis
from progress import timed


BRANCHES = {"variables": "variable_statistics", "roi": "roi_statistics", "voxelwise": "voxelwise_statistics"}
STAT_KEYS = {"multiple_comparisons", "p_threshold", "q_threshold"}
SECTIONS = {
    "run": {"source", "output", "subject_id_column"},
    "images": {"image_pattern"},
    "outcomes": {"variables", "roi_atlas", "voxelwise_mask"},
    "model": {"primary_predictors", "covariates", "missing_predictors"},
    "references": None,
    "statistics": STAT_KEYS,
    "variable_statistics": STAT_KEYS,
    "roi_statistics": STAT_KEYS | {"coefficient_header"},
    "voxelwise_statistics": STAT_KEYS,
    "roi_contrast_notes": None,
}


def statistics(settings: dict, section: str) -> Statistics:
    def threshold(name):
        raw = settings.get(name, "")
        if not raw:
            return None
        try:
            value = float(raw)
        except ValueError:
            value = float("nan")
        if not 0 < value < 1:
            raise ValueError(f"[{section}] {name} must be a finite number between 0 and 1")
        return value

    correction = settings.get("multiple_comparisons", "none").lower()
    if correction not in {"none", "fdr_bh"}:
        raise ValueError(f"[{section}] multiple_comparisons must be none or fdr_bh")
    p, q = threshold("p_threshold"), threshold("q_threshold")
    return Statistics(p, correction, q if correction == "fdr_bh" else None)


def load_config(config_path: Path) -> dict:
    config_path = config_path.expanduser().resolve()
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    with config_path.open(encoding="utf-8") as stream:
        parser.read_file(stream)
    if parser.defaults():
        raise ValueError("[DEFAULT] is not supported; put shared statistics in [statistics]")
    config = {section: dict(parser.items(section)) for section in parser.sections()}
    missing = {"run", "outcomes", "model"} - config.keys()
    if missing:
        raise ValueError(f"Missing config sections: {sorted(missing)}")
    for section, settings in config.items():
        if section not in SECTIONS and not section.startswith("coefficient_folders."):
            raise ValueError(f"Unknown config section [{section}]")
        allowed = SECTIONS.get(section)
        if allowed is not None and (unknown := settings.keys() - allowed):
            raise ValueError(f"Unknown keys in [{section}]: {sorted(unknown)}")

    run = config["run"]
    for key in ("source", "output", "subject_id_column"):
        if not run.get(key):
            raise ValueError(f"[run] must specify {key}")
    subject_column = run["subject_id_column"]
    primary, covariates = model_predictors(config["model"])
    missing_policy = config["model"].get("missing_predictors", "error").lower()
    if missing_policy not in {"error", "drop"}:
        raise ValueError("[model] missing_predictors must be error or drop")
    config["model"]["missing_predictors"] = missing_policy
    predictors = set(primary + covariates) - {"intercept"}
    references = config.get("references", {})
    if references.keys() - predictors or any(not value for value in references.values()):
        raise ValueError("[references] must specify nonempty labels for configured model variables only")
    if subject_column in predictors:
        raise ValueError("The subject ID column cannot also be a model variable")
    for section in config:
        if section.startswith("coefficient_folders.") and section.split(".", 1)[1] not in primary:
            raise ValueError(f"[{section}] must name a primary predictor")
    if config.get("roi_contrast_notes", {}).keys() - set(primary):
        raise ValueError("[roi_contrast_notes] must name primary predictors")

    def resolve(value):
        return str((config_path.parent / Path(value).expanduser()).resolve())

    outcomes = config["outcomes"]
    variables = items(outcomes.get("variables", ""), "outcome variables")
    if len(variables) != len(set(variables)):
        raise ValueError("[outcomes] variables contains duplicate outcomes")
    if overlap := set(variables) & (predictors | {subject_column}):
        raise ValueError(f"Outcome columns cannot also be model variables or the subject ID: {sorted(overlap)}")
    enabled = {
        "variables": bool(variables), "roi": bool(outcomes.get("roi_atlas")),
        "voxelwise": bool(outcomes.get("voxelwise_mask")),
    }
    config["branches"] = tuple(branch for branch in BRANCHES if enabled[branch])
    if not config["branches"]:
        raise ValueError("[outcomes] must enable at least one outcome branch")
    if enabled["roi"] or enabled["voxelwise"]:
        pattern = config.get("images", {}).get("image_pattern", "")
        if "{subject}" not in pattern or re.search(r"[{}]", pattern.replace("{subject}", "")):
            raise ValueError("[images] image_pattern must contain {subject} as its only placeholder")
        # Resolve the base without consuming wildcard syntax or the subject placeholder.
        config["images"]["image_pattern"] = resolve(pattern)
    run["source"] = resolve(run["source"])
    output = config_path.parent / Path(run["output"]).expanduser()
    run["output"] = str(output.parent.resolve() / output.name)
    for key in ("roi_atlas", "voxelwise_mask"):
        if outcomes.get(key):
            outcomes[key] = resolve(outcomes[key])
    outcomes["variables"] = variables

    shared = config.get("statistics", {})
    statistics(shared, "statistics")
    config["settings"] = {
        branch: statistics(shared | config.get(section, {}), section)
        for branch, section in BRANCHES.items()
    }
    header = config.get("roi_statistics", {}).get("coefficient_header")
    if header and not re.fullmatch(r"beta_[A-Za-z0-9_]+", header):
        raise ValueError("[roi_statistics] coefficient_header must be a beta_ name")
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="INI-style analysis config")
    args = parser.parse_args()
    try:
        with timed(f"Loading configuration: {args.config}"):
            config = load_config(args.config)
        with timed("Analysis"):
            run_analysis(config)
    except Exception as error:
        parser.exit(1, f"ERROR: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
