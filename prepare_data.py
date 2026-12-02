#!/usr/bin/env python3
"""Read each subject image once and extract only the requested outcomes."""

from dataclasses import dataclass
import glob
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from progress import message, progress


@dataclass
class ImageOutcomes:
    subject_ids: tuple[str, ...]
    rois: pd.DataFrame | None = None
    voxels: np.ndarray | None = None
    mask: np.ndarray | None = None
    mask_image: nib.spatialimages.SpatialImage | None = None


def resolve_image(pattern: str, subject_id: str) -> Path:
    """Resolve exactly one image and canonicalize its path for alignment checks."""
    expanded = pattern.replace("{subject}", glob.escape(subject_id))
    matches = sorted({Path(match).absolute() for match in glob.glob(expanded, recursive=True)
                      if Path(match).is_file()})
    if not matches:
        raise FileNotFoundError(f"No image found for subject {subject_id!r}: {expanded}")
    if len(matches) > 1:
        raise ValueError(f"Multiple images found for subject {subject_id!r}: {matches}")
    return matches[0].resolve()


def _load_3d(path: Path, description: str):
    try:
        image = nib.load(path)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        raise ValueError(f"Cannot read {description}: {path} ({error})") from error
    if not isinstance(image.header, nib.Nifti1Header):
        raise ValueError(f"{description} must be a NIfTI image: {path}")
    if len(image.shape) != 3:
        raise ValueError(f"{description} must be 3D, found shape {image.shape}: {path}")
    zooms = np.asarray(image.header.get_zooms()[:3])
    if not np.isfinite(image.affine).all() or not np.isfinite(zooms).all() or np.any(zooms <= 0):
        raise ValueError(f"{description} has an invalid affine or voxel size: {path}")
    return image


def _check_grid(image, reference, description: str, reference_name: str) -> None:
    if image.shape != reference.shape:
        raise ValueError(f"{description} shape {image.shape} does not match {reference_name} {reference.shape}")
    if not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-5):
        raise ValueError(f"{description} affine does not match {reference_name}")
    if not np.allclose(image.header.get_zooms()[:3], reference.header.get_zooms()[:3], rtol=0, atol=1e-6):
        raise ValueError(f"{description} voxel sizes do not match {reference_name}")


def _atlas_regions(image):
    values = np.asarray(image.dataobj)
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("ROI atlas must contain finite integer labels")
    if values.dtype.kind == "f" and not np.array_equal(values, np.rint(values)):
        raise ValueError("ROI atlas labels must be integers")
    inside = values != 0
    if not inside.any():
        raise ValueError("ROI atlas contains no nonzero labels")
    labels, bins, counts = np.unique(values[inside], return_inverse=True, return_counts=True)
    return [int(label) for label in labels], inside, bins.ravel(), counts


def _binary_mask(image):
    values = np.asarray(image.dataobj)
    if values.dtype.kind not in "iuf" or not np.all((values == 0) | (values == 1)):
        raise ValueError("Voxelwise mask must contain only finite 0/1 values")
    mask = values == 1
    if not mask.any():
        raise ValueError("Voxelwise mask is empty")
    return mask


def prepare_images(
    subject_ids: pd.Index, pattern: str, *,
    roi_atlas: Path | None = None, voxelwise_mask: Path | None = None,
) -> ImageOutcomes:
    """Validate one common grid, keeping only ROI means and/or masked voxels."""
    atlas_image = _load_3d(roi_atlas, "ROI atlas") if roi_atlas is not None else None
    mask_image = _load_3d(voxelwise_mask, "voxelwise mask") if voxelwise_mask is not None else None
    if atlas_image is not None and mask_image is not None:
        _check_grid(atlas_image, mask_image, "ROI atlas", "voxelwise mask")
    if atlas_image is None and mask_image is None:
        raise ValueError("Image preparation requires an atlas or mask")
    roi_data = None
    mask = _binary_mask(mask_image) if mask_image is not None else None
    if atlas_image is not None:
        labels, inside, bins, counts = _atlas_regions(atlas_image)
        roi_data = np.empty((len(subject_ids), len(labels)), dtype=np.float64)
    paths = {}
    message(f"Resolving images: {len(subject_ids)} subjects")
    for sid in progress(subject_ids, label="Resolving images", unit="subject"):
        path = resolve_image(pattern, sid)
        if path in paths:
            raise ValueError(f"Subjects {paths[path]!r} and {sid!r} share the same resolved image: {path}")
        paths[path] = sid

    voxels = None
    n_voxels = np.count_nonzero(mask) if mask is not None else 0
    message(f"Validating images and extracting configured outcomes: {len(paths)} subjects")
    # The dictionary was built in cohort order, not in directory or glob order.
    for i, (path, sid) in enumerate(progress(paths.items(), label="Reading images", unit="subject")):
        description = f"Image for subject {sid!r}"
        image = _load_3d(path, description)
        if atlas_image is not None:
            _check_grid(image, atlas_image, description, "ROI atlas")
        if mask_image is not None:
            _check_grid(image, mask_image, description, "voxelwise mask")
        try:
            if image.get_data_dtype().kind not in "iuf":
                raise ValueError("expected real scalar voxel values")
            values = np.asarray(image.dataobj)
        except (OSError, EOFError, ValueError) as error:
            raise ValueError(f"{description} data are unreadable: {path} ({error})") from error
        if not np.isfinite(values).all():
            raise ValueError(f"{description} contains non-finite voxel values")
        if roi_data is not None:
            # Preserve the precision used by the prior ROI extraction.
            roi_values = values[inside].astype(np.float32, copy=False)
            if not np.isfinite(roi_values).all():
                raise ValueError(f"{description} has ROI values outside the float32 range")
            roi_data[i] = np.bincount(bins, weights=roi_values, minlength=len(labels)) / counts
        if mask is not None:
            dtype = np.result_type(values.dtype, np.float32) if values.dtype.kind == "f" else np.float32
            if voxels is None:
                voxels = np.empty((len(paths), n_voxels), dtype=dtype)
            elif np.dtype(dtype).itemsize > voxels.dtype.itemsize:
                expanded = np.empty(voxels.shape, dtype=dtype)
                expanded[:i] = voxels[:i]
                voxels = expanded
            voxels[i] = values[mask]
    rois = pd.DataFrame(roi_data, index=subject_ids, columns=labels) if roi_data is not None else None
    return ImageOutcomes(tuple(paths.values()), rois, voxels, mask, mask_image)
