"""Fit a shared OLS design to numeric CSV variables or extracted ROI means."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from analysis_core import Contrast, Statistics, correction_values, family_summary, threshold_suffix
from progress import progress, timed


COEFFICIENT_FIELDS = ["beta", "SE", "t", "p", "CI_low", "CI_high", "direction"]


def _filename(contrast: Contrast, branch: str) -> str:
    if contrast.omnibus:
        return "omnibus_F_results.csv"
    if contrast.name:
        return f"{contrast.name}.csv"
    return "roi_results.csv" if branch == "roi" else "variable_results.csv"


def _direction(beta, predictor, references, y):
    if predictor == "intercept":
        return "zero" if abs(beta) <= np.finfo(float).eps * np.abs(y).sum() else (
            "positive" if beta > 0 else "negative"
        )
    sign = "positive" if beta > 0 else "negative" if beta < 0 else "zero"
    if predictor in references:
        return "equal_to_reference" if sign == "zero" else f"{sign}_vs_reference"
    return f"{sign}_association"


def run_scalar_analysis(
    *,
    branch: str,
    design: pd.DataFrame,
    outcomes: pd.DataFrame,
    contrasts: list[Contrast],
    references: dict,
    settings: Statistics,
    output_dir: Path,
    coefficient_header: str | None = None,
) -> dict[str, list[str]]:
    """One fit per available outcome; one correction family per contrast."""
    if not outcomes.index.equals(design.index):
        raise ValueError(f"{branch} outcome subject IDs/order do not match the fitted design")
    is_roi = branch == "roi"
    identifier = "ROI_ID" if is_roi else "outcome_name"
    x = design.to_numpy(dtype=float)
    width = x.shape[1]
    identity = np.eye(width)
    families = {contrast: [] for contrast in contrasts}
    invalid = {contrast: [] for contrast in contrasts}
    masks = {}
    for outcome in progress(outcomes, label=f"Fitting {branch} outcomes", unit="outcome", total=outcomes.shape[1]):
        values = outcomes[outcome].to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(f"Infinite outcome values for {outcome!r}")
        available = ~np.isnan(values)
        n = int(available.sum())
        keep = available.tobytes()
        subset = x if n == len(x) else x[available]
        if keep not in masks:
            # The full design was checked before any analysis. Check each distinct subset once.
            rank = width if n == len(x) else (np.linalg.matrix_rank(subset) if n else 0)
            problem = None
            if not n:
                problem = "no available values"
            elif rank < width:
                problem = f"rank deficient design ({rank}/{width})"
            elif n <= rank:
                problem = "no residual degrees of freedom"
            masks[keep] = (n - rank, problem)
        df, problem = masks[keep]
        y = values[available]
        fit = intervals = None
        if problem is None:
            if (y == y[0]).all():
                problem = "constant outcome"
            else:
                fit = sm.OLS(y, subset).fit()
                if not np.isfinite(fit.mse_resid) or fit.mse_resid <= 0:
                    problem = "invalid residual variance"
                else:
                    intervals = fit.conf_int(alpha=0.05)
        for contrast in contrasts:
            row = {identifier: outcome}
            if not is_roi:
                row["N"] = n
                if contrast.omnibus:
                    row["df_num"] = len(contrast.indices)
                row["df_resid"] = df if masks[keep][1] is None else np.nan
            fields = ["F", "p"] if contrast.omnibus else COEFFICIENT_FIELDS
            row.update(dict.fromkeys(fields, np.nan))
            reason = problem
            if reason is None:
                if contrast.omnibus:
                    test = fit.f_test(identity[list(contrast.indices)])
                    statistic, p = float(np.asarray(test.fvalue).item()), float(np.asarray(test.pvalue).item())
                    if np.isfinite(statistic) and np.isfinite(p):
                        row.update(F=statistic, p=p)
                    else:
                        reason = "nonfinite F-test"
                else:
                    i = contrast.indices[0]
                    beta, se, t, p = fit.params[i], fit.bse[i], fit.tvalues[i], fit.pvalues[i]
                    low, high = intervals[i]
                    if se > 0 and np.isfinite([beta, se, t, p, low, high]).all():
                        row.update(beta=beta, SE=se, t=t, p=p, CI_low=low, CI_high=high,
                                   direction=_direction(beta, contrast.predictor, references, y))
                    else:
                        reason = "invalid coefficient statistics"
            if reason is not None:
                invalid[contrast].append(f"{outcome}: {reason}")
            families[contrast].append(row)

    correction = " and applying BH-FDR" if settings.correction == "fdr_bh" else ""
    with timed(f"Saving {branch} result tables{correction}"):
        return _save_families(branch, families, invalid, settings, output_dir, coefficient_header, len(x) - width)


def _save_families(branch, families, invalid, settings, output_dir, coefficient_header, residual_df):
    is_roi = branch == "roi"
    summaries = {}
    for contrast, rows in families.items():
        destination = output_dir / contrast.predictor
        destination.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(rows)
        p = table["p"].to_numpy(dtype=float)
        valid = np.isfinite(p)
        q = correction_values(p, settings)
        # The ROI omnibus layout deliberately has only ID, F, p, and optional q.
        flags = not (is_roi and contrast.omnibus)
        if flags and settings.p_threshold is not None:
            name = threshold_suffix(settings.p_threshold, "p")
            table[f"p_survives_{name}"] = pd.array(np.where(valid, p < settings.p_threshold, None), dtype="boolean")
        if q is not None:
            table["q"] = q
            if flags and settings.q_threshold is not None:
                name = threshold_suffix(settings.q_threshold, "q")
                table[f"FDR_survives_{name}"] = pd.array(np.where(valid, q < settings.q_threshold, None), dtype="boolean")
        if not contrast.omnibus:
            header = (coefficient_header or f"beta_{contrast.predictor}") if is_roi else "beta"
            table = table.rename(columns={"beta": header})
        filename = _filename(contrast, branch)
        table.to_csv(destination / filename, index=False)

        lines = summaries.setdefault(contrast.predictor, [])
        lines.append(f"{branch} file: {branch}/{contrast.predictor}/{filename} — {', '.join(contrast.columns)}")
        if contrast.omnibus and is_roi:
            lines.append(f"Omnibus F-test degrees of freedom: numerator {len(contrast.indices)}, denominator {residual_df}")
        if not is_roi and valid.any():
            ns = table.loc[valid, "N"]
            lines.append(f"Subjects per tested outcome: {ns.min()}–{ns.max()} (see N and df_resid in CSV)")
        lines.extend(family_summary(p, q, settings))
        lines.extend(f"Not tested: {reason}" for reason in invalid[contrast])
    return summaries
