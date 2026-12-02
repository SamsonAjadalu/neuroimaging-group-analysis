#!/usr/bin/env python3
"""Align the cohort, build one design, and run the selected outcome branches."""

import csv
from pathlib import Path
import re

import numpy as np
import pandas as pd
import patsy

from analysis_core import build_contrasts
from progress import message, timed
from scalar_stats import run_scalar_analysis


IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
MISSING = {"", "na", "n/a", "nan", "null"}


def items(value: str, description: str) -> list[str]:
    if not value.strip():
        return []
    result = [part.strip() for part in value.split(",")]
    if not all(result):
        raise ValueError(f"{description} cannot contain empty entries")
    return result


def model_predictors(model: dict) -> tuple[list[str], list[str]]:
    if "primary_predictor" in model:
        raise ValueError("Use [model] primary_predictors for one or more predictors")
    primary = items(model.get("primary_predictors", ""), "primary_predictors")
    covariates = items(model.get("covariates", ""), "covariates")
    if not primary:
        raise ValueError("[model] must specify at least one primary predictor")
    names = primary + covariates
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Primary predictors and covariates must be unique and non-overlapping")
    invalid = [name for name in names if not IDENTIFIER.fullmatch(name) or name in {"C", "Treatment"}]
    if invalid:
        raise ValueError(f"Invalid or reserved model variable names: {invalid}")
    if any(name.lower() == "intercept" for name in names):
        if len(primary) != 1 or primary[0].lower() != "intercept" or covariates:
            raise ValueError("Intercept mode requires intercept as the sole primary predictor and no covariates")
        primary = ["intercept"]
    return primary, covariates


def _outcome_columns(header: list[str], selectors: list[str], reserved: set[str]) -> list[str]:
    """Resolve exact names or * patterns, keeping header order within each match."""
    names = set(header)
    selected, seen = [], set()
    for selector in selectors:
        if selector in names:
            matches = [selector]
        elif "*" in selector:
            pattern = re.compile(re.escape(selector).replace(r"\*", ".*"), re.DOTALL)
            matches = [name for name in header if pattern.fullmatch(name)]
            if not matches:
                raise ValueError(f"Outcome pattern {selector!r} matched no CSV columns")
        else:
            raise ValueError(f"Source CSV missing required outcome column: {selector!r}")
        for name in matches:
            if name in reserved:
                raise ValueError(f"Outcome selector {selector!r} includes a model variable or subject ID: {name!r}")
            if name in seen:
                raise ValueError(f"Outcome column {name!r} was selected more than once")
            selected.append(name)
            seen.add(name)
    return selected


def read_cohort(path: Path, subject_column: str, variables: list[str], outcomes: list[str]) -> pd.DataFrame:
    """Read selected source fields once without applying missing-value rules to IDs."""
    required = [subject_column, *variables]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header:
            raise ValueError("Source CSV has no header")
        if len(set(header)) != len(header):
            raise ValueError("Source CSV has duplicate column names")
        if missing := set(required) - set(header):
            raise ValueError(f"Source CSV missing required subject or model columns: {sorted(missing)}")
        selected = [*required, *_outcome_columns(header, outcomes, set(required))]
        positions = [header.index(column) for column in selected]
        records = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Source CSV row ending on line {reader.line_num} has the wrong number of fields")
            records.append([row[i] for i in positions])
    if not records:
        raise ValueError("Source CSV has no data rows")
    data = pd.DataFrame(records, columns=selected).set_index(subject_column, verify_integrity=False)
    invalid = [sid for sid in data.index if not sid or sid != sid.strip()]
    if invalid:
        raise ValueError(f"Source contains blank or whitespace-padded subject IDs: {invalid}")
    if data.index.has_duplicates:
        duplicates = data.index[data.index.duplicated(keep=False)].unique().tolist()
        raise ValueError(f"Duplicate subject IDs: {duplicates}")
    return data


def _parse_column(series: pd.Series, categorical: bool, *, outcome: bool = False) -> pd.Series:
    values = series.str.strip()
    values = values.mask(values.str.lower().isin(MISSING))
    numeric = pd.to_numeric(values, errors="coerce")
    infinite = np.isinf(numeric.to_numpy(dtype=float))
    if infinite.any():
        raise ValueError(f"Infinite values in {series.name}: {series.index[infinite].tolist()}")
    text = values.notna() & numeric.isna()
    if text.any():
        if categorical:
            return values.str.lower()
        hint = "" if outcome else "; categorical model variables need an explicit reference"
        raise ValueError(f"Non-numeric values in {series.name} for subjects {series.index[text].tolist()}{hint}")
    return numeric


def build_design(data, model, primary, variables, references):
    """Apply predictor missingness, then code one fixed design on those rows."""
    model_data = pd.DataFrame(index=data.index)
    for name in variables:
        model_data[name] = _parse_column(data[name], name in references)
    missing = model_data.isna()
    excluded = {
        sid: missing.columns[missing.loc[sid]].tolist()
        for sid in missing.index[missing.any(axis=1)]
    }
    if excluded and model["missing_predictors"] == "error":
        raise ValueError(f"Missing predictor values for subjects (set missing_predictors = drop to exclude): {excluded}")
    model_data = model_data.loc[~missing.any(axis=1)].copy()
    if not len(model_data):
        raise ValueError("No predictor-eligible subjects remain")
    terms = {}
    for name in variables:
        if name not in references:
            terms[name] = name
            continue
        series = model_data[name]
        label = references[name].strip().lower()
        if pd.api.types.is_numeric_dtype(series):
            try:
                label = float(label)
            except ValueError as error:
                raise ValueError(f"Reference for numeric categorical variable {name} must be numeric") from error
            # Give integral category labels stable names, even after excluding missing rows.
            if pd.api.types.is_integer_dtype(series) or (series % 1 == 0).all():
                model_data[name] = series.map(int)
                if label.is_integer():
                    label = int(label)
        if label not in set(series):
            raise ValueError(f"Configured reference {label!r} is absent from {name}")
        terms[name] = f"C({name}, Treatment(reference={label!r}))"

    rhs = " + ".join(terms.values()) or "1"
    design = patsy.dmatrix(rhs, model_data, return_type="dataframe", NA_action="raise", eval_env=-1)
    if not design.index.equals(model_data.index):
        raise ValueError("Fitted design subject IDs/order differ from the eligible cohort")
    indices = {}
    for predictor in primary:
        term = "Intercept" if predictor == "intercept" else terms[predictor]
        term_slice = design.design_info.term_name_slices[term]
        if term_slice.start == term_slice.stop:
            raise ValueError(f"Primary predictor {predictor!r} produced no design columns")
        indices[predictor] = list(range(term_slice.start, term_slice.stop))
    x = design.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Design matrix contains non-finite values")
    rank = int(np.linalg.matrix_rank(x))
    if rank != x.shape[1]:
        raise ValueError(f"Design matrix is rank deficient: rank {rank}/{x.shape[1]}")
    if len(x) <= rank:
        raise ValueError(f"Model has no residual degrees of freedom: N={len(x)}, rank={rank}")
    return rhs, design, indices, excluded


def run_analysis(config: dict) -> dict:
    """Use the normalized config from load_config; never reuse an output as input."""
    run, model, outcomes = (config[key] for key in ("run", "model", "outcomes"))
    branches, settings = config["branches"], config["settings"]
    output = Path(run["output"])
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists; choose a new run directory: {output}")

    subject_column = run["subject_id_column"]
    primary, covariates = model_predictors(model)
    references = config.get("references", {})
    variables = [] if primary == ["intercept"] else [*primary, *covariates]
    with timed("Reading source and validating model/outcome fields"):
        cohort = read_cohort(Path(run["source"]), subject_column, variables, outcomes["variables"])
        table_outcomes = cohort.drop(columns=variables).apply(_parse_column, categorical=False, outcome=True)
    with timed("Checking predictor complete cases and constructing the shared design"):
        rhs, design, primary_indices, excluded = build_design(cohort, model, primary, variables, references)
        if subject_column in design.columns:
            raise ValueError(f"Subject ID column {subject_column!r} collides with a design column")
        aliases = {name: config.get(f"coefficient_folders.{name}", {}) for name in primary}
        contrasts = build_contrasts(primary_indices, design.columns, references, aliases)
        design_df = len(design) - design.shape[1]
    message(f"Predictor-eligible subjects: {len(design)}/{len(cohort)}; residual df: {design_df}")

    images = None
    if "roi" in branches or "voxelwise" in branches:
        from prepare_data import prepare_images

        with timed("Preparing image outcomes"):
            images = prepare_images(
                design.index, config["images"]["image_pattern"],
                roi_atlas=Path(outcomes["roi_atlas"]) if "roi" in branches else None,
                voxelwise_mask=Path(outcomes["voxelwise_mask"]) if "voxelwise" in branches else None,
            )
        if images.subject_ids != tuple(design.index):
            raise ValueError("Image subject IDs/order do not match the fitted design")
        if images.rois is not None and subject_column in {f"ROI_{c}" for c in images.rois}:
            raise ValueError(f"Subject ID column {subject_column!r} collides with an extracted ROI")
    voxelwise = None
    if "voxelwise" in branches:
        import voxelwise_stats as voxelwise

    # Claim a fresh directory atomically; never clean or reuse an earlier output.
    output.mkdir(parents=True, exist_ok=False)
    design.to_csv(output / "design_matrix.csv")
    with (output / "cohort_filter.log").open("w", encoding="utf-8") as stream:
        stream.write(f"Source N: {len(cohort)}\nPredictor-eligible N: {len(design)}\nExcluded N: {len(excluded)}\n")
        for sid, fields in excluded.items():
            stream.write(f"{sid}: missing {', '.join(fields)}\n")
    summaries = {}
    if "variables" in branches:
        summaries["variables"] = run_scalar_analysis(
            branch="variables", design=design, outcomes=table_outcomes.loc[design.index],
            contrasts=contrasts, references=references, settings=settings["variables"], output_dir=output / "variables",
        )
    if "roi" in branches:
        images.rois.rename(columns=lambda c: f"ROI_{c}").to_csv(output / "roi_features.csv")
        summaries["roi"] = run_scalar_analysis(
            branch="roi", design=design, outcomes=images.rois, contrasts=contrasts,
            references=references, settings=settings["roi"], output_dir=output / "roi",
            coefficient_header=config.get("roi_statistics", {}).get("coefficient_header") or None,
        )
    if voxelwise is not None:
        summaries["voxelwise"] = voxelwise.run_voxelwise_analysis(
            design=design, outcomes=images.voxels, subject_ids=images.subject_ids, contrasts=contrasts,
            residual_df=design_df, mask=images.mask, mask_image=images.mask_image,
            settings=settings["voxelwise"], output_dir=output / "voxelwise",
        )

    lines = [
        f"Source CSV: {run['source']}",
        f"Source N: {len(cohort)}",
        f"Predictor-eligible N: {len(design)}",
        f"Predictor exclusions: {len(excluded)} (see cohort_filter.log)",
        f"Analyses: {', '.join(branches)}",
        f"Model: outcome ~ {rhs}",
        f"Primary predictors: {', '.join(primary)}",
        f"Reference coding: {', '.join(f'{name}={level}' for name, level in references.items()) or 'none'}",
        f"Design columns: {', '.join(design.columns)}",
        f"Design rank: {design.shape[1]}/{design.shape[1]}",
        f"Condition number: {np.linalg.cond(design.to_numpy()):.8g}",
        f"Residual degrees of freedom for the full design: {design_df}",
        "BH-FDR families (when enabled): one per branch and test, excluding untested outcomes.",
    ]
    if images is not None:
        lines.extend([f"Image pattern: {config['images']['image_pattern']}", f"Image subjects: {len(images.subject_ids)}"])
    if "roi" in branches:
        lines.append(f"ROI atlas: {outcomes['roi_atlas']} (ROI_ID is the original atlas label)")
        lines.append("ROI coefficient intervals: 95%")
        if header := config.get("roi_statistics", {}).get("coefficient_header"):
            lines.append(f"ROI coefficient header: {header}; each file's fitted coefficient is listed below.")
    if "voxelwise" in branches:
        lines.append(f"Voxelwise mask: {outcomes['voxelwise_mask']}")
    if "variables" in branches:
        if outcomes["variables"] != list(table_outcomes):
            lines.append(f"Source outcome selectors: {', '.join(outcomes['variables'])}")
        lines.append(f"Source outcomes: {', '.join(table_outcomes)}")
    for predictor in primary:
        lines.extend(["", f"Predictor: {predictor}"])
        if "roi" in branches and (note := config.get("roi_contrast_notes", {}).get(predictor)):
            lines.append(f"ROI interpretation: {note}")
        for branch, branch_summary in summaries.items():
            lines.extend([f"{branch} analysis:", *branch_summary[predictor]])
    (output / "analysis_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    message(f"Completed {', '.join(branches)} analysis: {output}")
    return {"design": design, "branches": summaries}
