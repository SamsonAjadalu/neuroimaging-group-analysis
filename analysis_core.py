"""Contrast definitions and reporting helpers shared by all outcome branches."""

from dataclasses import dataclass
from decimal import Decimal
import re

import numpy as np
from statsmodels.stats.multitest import multipletests


@dataclass(frozen=True)
class Contrast:
    predictor: str
    indices: tuple[int, ...]
    columns: tuple[str, ...]
    name: str | None = None

    @property
    def omnibus(self) -> bool:
        return len(self.indices) > 1


@dataclass(frozen=True)
class Statistics:
    p_threshold: float | None = None
    correction: str = "none"
    q_threshold: float | None = None


def build_contrasts(primary_indices, design_columns, references, aliases) -> list[Contrast]:
    """Define each tested family and its output name once, independent of outcome type."""
    contrasts = []
    reserved = {"omnibus_f", "omnibus_f_results", "roi_results", "variable_results", "coefficient_index"}
    for predictor, raw_indices in primary_indices.items():
        indices = tuple(raw_indices)
        columns = tuple(design_columns[i] for i in indices)
        mapping = aliases.get(predictor, {})
        if len(indices) == 1:
            if mapping:
                raise ValueError(f"Coefficient folder aliases require multiple columns for {predictor}")
            contrasts.append(Contrast(predictor, indices, columns))
            continue
        levels = []
        for column in columns:
            match = re.search(r"\[T\.(.+)\]$", column)
            if not match:
                raise ValueError(f"Cannot identify a category for {predictor}: {column}")
            levels.append(match[1])
        if set(mapping) - set(levels):
            raise ValueError(f"Unknown coefficient folder labels for {predictor}: {sorted(set(mapping) - set(levels))}")

        def token(value):
            return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")

        names = [mapping.get(level, f"{token(level)}_vs_{token(references[predictor])}") for level in levels]
        unique = {name.casefold() for name in names}
        if (any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names)
                or len(unique) != len(names) or unique & reserved):
            raise ValueError(f"Invalid, reserved, or duplicate coefficient folder names for {predictor}: {names}")
        contrasts.append(Contrast(predictor, indices, columns, "omnibus_F"))
        contrasts.extend(Contrast(predictor, (i,), (column,), name)
                         for i, column, name in zip(indices, columns, names, strict=True))
    return contrasts


def threshold_suffix(value: float, prefix: str) -> str:
    text = format(Decimal(str(value)).normalize(), "f")
    return prefix + text.split(".", 1)[-1]


def correction_values(p, settings: Statistics) -> np.ndarray | None:
    """Correct one family only; leave untested (NaN) entries out of its size."""
    if settings.correction == "none":
        return None
    p = np.asarray(p, dtype=float)
    valid = np.isfinite(p)
    q = np.full(p.shape, np.nan)
    if valid.any():
        q[valid] = multipletests(p[valid], method="fdr_bh")[1]
    return q


def family_summary(p, q, settings: Statistics, *, planned: int | None = None) -> list[str]:
    p = np.asarray(p)
    valid = np.isfinite(p)
    n = int(valid.sum())
    planned = len(p) if planned is None else planned
    lines = [f"Planned: {planned}; tested: {n}; omitted: {planned - n}"]
    lines.append("Correction: BH-FDR" if q is not None else "Correction: none")
    if n:
        lines.append(f"Minimum raw p: {p[valid].min():.8g}")
        if q is not None:
            lines.append(f"Minimum q: {q[valid].min():.8g}")
    if settings.p_threshold is not None:
        lines.append(f"Raw p < {settings.p_threshold:g}: {np.count_nonzero(p < settings.p_threshold)}")
    if q is not None and settings.q_threshold is not None:
        lines.append(f"FDR q < {settings.q_threshold:g}: {np.count_nonzero(q < settings.q_threshold)}")
    return lines
