#!/usr/bin/env python3
"""Fit the shared design once across the masked voxels and export each test."""

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.glm.contrasts import compute_contrast
from nilearn.glm.first_level import run_glm
from nilearn.glm.regression import SimpleRegressionResults
from scipy.stats import f as f_distribution
from scipy.stats import t as t_distribution

from analysis_core import Contrast, Statistics, correction_values, family_summary, threshold_suffix
from progress import progress, timed


def _save_map(data: np.ndarray, reference, path: Path, dtype) -> None:
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    image_type = nib.Nifti2Image if isinstance(header, nib.Nifti2Header) else nib.Nifti1Image
    image = image_type(data, reference.affine, header=header)
    image.set_qform(reference.affine, code=int(reference.header["qform_code"]) or 1)
    image.set_sform(reference.affine, code=int(reference.header["sform_code"]) or 1)
    nib.save(image, str(path))


def run_voxelwise_analysis(
    *, design, outcomes, subject_ids, contrasts: list[Contrast], residual_df: int,
    mask, mask_image, settings: Statistics, output_dir: Path,
) -> dict[str, list[str]]:
    """Fit masked OLS once and evaluate all tests on that fit."""
    if tuple(design.index) != tuple(subject_ids):
        raise ValueError("Voxelwise subject IDs/order do not match the fitted design")
    n_mask = int(np.count_nonzero(mask))
    if outcomes.shape != (len(design), n_mask):
        raise ValueError("Voxelwise matrix dimensions do not match the design and mask")
    varying = outcomes.min(axis=0) != outcomes.max(axis=0)
    if not varying.any():
        raise ValueError("All voxelwise outcomes are constant across subjects")
    x = design.to_numpy(dtype=float)
    with timed(f"Fitting voxelwise OLS: {len(design)} subjects, {n_mask} voxels"):
        labels, results = run_glm(outcomes, x, noise_model="ols", n_jobs=1)
        results = {label: SimpleRegressionResults(result) for label, result in results.items()}
    identity = np.eye(x.shape[1])
    mask_indices = np.flatnonzero(mask)
    summaries = {}
    index_rows = {}
    correction = ", applying BH-FDR" if settings.correction == "fdr_bh" else ""
    with timed(f"Evaluating voxelwise contrasts{correction} and saving maps"), progress(
        contrasts, label="Voxelwise tests and maps", unit="test", total=len(contrasts),
    ) as tests:
        for spec in tests:
            weights = identity[list(spec.indices)] if spec.omnibus else identity[spec.indices[0]]
            contrast = compute_contrast(labels, results, weights, "F" if spec.omnibus else "t")
            destination = output_dir / spec.predictor
            if spec.name:
                destination /= spec.name
            lines = _save_test(contrast, spec, mask_indices, varying, mask_image, residual_df, settings, destination)
            columns = ", ".join(spec.columns)
            title = f"F ({len(spec.indices)}, {residual_df})" if spec.omnibus else f"t ({residual_df})"
            summaries.setdefault(spec.predictor, []).extend([
                f"{destination.relative_to(output_dir.parent)}: {title}; {columns}", *lines,
            ])
            if spec.name and not spec.omnibus:
                index_rows.setdefault(spec.predictor, []).append({
                    "directory": spec.name, "design_column": spec.columns[0],
                })
    for predictor, rows in index_rows.items():
        pd.DataFrame(rows).to_csv(output_dir / predictor / "coefficient_index.csv", index=False)
    return summaries


def _save_test(contrast, spec, mask_indices, varying, reference, residual_df, settings, output_dir):
    statistic = np.asarray(contrast.stat()).ravel()
    variance = np.asarray(contrast.effect_variance()).ravel()
    valid = varying & np.isfinite(statistic) & np.isfinite(variance) & (variance > 0)
    effect = None
    if not spec.omnibus:
        effect = np.asarray(contrast.effect_size()).ravel()
        valid &= np.isfinite(effect)
    if not valid.any():
        raise ValueError(f"No finite valid statistical voxels for {spec.predictor} ({spec.name or 'coefficient'})")
    indices = mask_indices[valid]
    statistic = statistic[valid]
    kind = "F" if spec.omnibus else "t"
    if spec.omnibus:
        p = f_distribution.sf(np.maximum(statistic, 0), len(spec.indices), residual_df)
    else:
        p = 2.0 * t_distribution.sf(np.abs(statistic), residual_df)
    if not np.isfinite(p).all():
        raise ValueError("Voxelwise raw p-values contain non-finite values")
    q = correction_values(p, settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = spec.predictor.lower()

    def write(name, values, fill=0, dtype=np.float32):
        volume = np.full(reference.shape, fill, dtype=dtype)
        volume.flat[indices] = values
        _save_map(volume, reference, output_dir / f"{prefix}_{name}.nii.gz", dtype)

    if effect is not None:
        effect = effect[valid]
        se = np.sqrt(variance[valid])
        half_width = t_distribution.ppf(0.975, residual_df) * se
        write("effect", effect)
        write("se", se)
        write("ci_low", effect - half_width)
        write("ci_high", effect + half_width)
    write(kind, statistic)
    write("p", p, fill=1)
    if q is not None:
        write("q_fdr", q, fill=1)
    if settings.p_threshold is not None:
        suffix = threshold_suffix(settings.p_threshold, "p")
        passed = p < settings.p_threshold
        write(f"uncorrected_{suffix}_mask", passed, dtype=np.uint8)
        write(f"{kind}_uncorrected_{suffix}", np.where(passed, statistic, 0))
    if q is not None and settings.q_threshold is not None:
        suffix = threshold_suffix(settings.q_threshold, "q")
        passed = q < settings.q_threshold
        write(f"fdr_{suffix}_mask", passed, dtype=np.uint8)
        write(f"{kind}_fdr_{suffix}", np.where(passed, statistic, 0))

    lines = family_summary(p, q, settings, planned=len(mask_indices))
    lines.append(f"{kind} range: {statistic.min():.8g} to {statistic.max():.8g}")
    if effect is not None:
        lines.append(f"Effect range: {effect.min():.8g} to {effect.max():.8g}")
    return lines
