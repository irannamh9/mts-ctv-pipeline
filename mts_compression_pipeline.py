#!/usr/bin/env python3
"""
May-Thurner Syndrome (MTS) & Iliofemoral DVT CT Venography Analysis Pipeline
============================================================================

This single-file pipeline automates the anatomical segmentation and geometric
quantification of May-Thurner Syndrome (iliac vein compression) on contrast-
enhanced CT venography (CTV) volumes—supporting both single scans and full
multi-patient batch cohorts exported from PACS.

Workflow Overview:
1. Input Ingestion & Full-Scan Discovery: Loads a NIfTI (.nii/.nii.gz) volume,
   a single patient's full scan folder (recursively scanning nested DICOM
   subfolders to automatically reject scouts/dose reports and select the best
   3D CT series), or a root `--batch-dir` containing multiple patient folders.
2. Automated Segmentation: Runs TotalSegmentator v2 to segment:
   - Left and right iliac veins (`iliac_vena_left`, `iliac_vena_right`)
   - Right common iliac artery (`iliac_artery_right`)
   - Inferior vena cava (`inferior_vena_cava`)
   - L5 and L4 vertebral bodies (`vertebrae_L5`, `vertebrae_L4`)
3. Isotropic Resampling & Cleaning: Resamples CT and masks to uniform voxel
   spacing (default 1.0 mm) via SimpleITK and removes stray false-positive
   islands using connected-component filtering.
4. Centerline & True Cross-Sectional Profiling: Tracks the primary left common
   iliac vein (LCIV) branch craniocaudally, computes a smoothed 3D centerline,
   and reslices perpendicular 2D cross-sections at every millimeter to measure:
   - Maximum 2D inscribed diameter (robust against crescentic/"pancaked" lumens)
   - Minor-axis and major-axis caliper diameters
   - True cross-sectional luminal area (mm^2)
5. Crossover Localization & Compression Ratio: Identifies the anatomical pinch
   zone where the LCIV passes between the right common iliac artery anteriorly
   and L5/L4 posteriorly, compares the minimum luminal diameter/area against
   the uncompressed caudal LCIV reference segment (plus contralateral RCIV
   sanity check), and computes the percentage compression ratio.
6. Intraluminal HU Screening (DVT Check): Evaluates eroded intraluminal
   Hounsfield Unit (HU) attenuation relative to the IVC/RCIV to flag suspected
   hypoattenuating venous thrombus.
7. Reporting, Cohort Aggregation & QC: Saves per-patient JSON reports and
   multi-panel QC figures, plus an incrementally checkpointed cohort-level
   `cohort_mts_summary.csv` and `cohort_mts_summary.json` with automatic resume.

Dependencies:
    pip install TotalSegmentator SimpleITK nibabel numpy scipy matplotlib

Note:
    - Use `--demo-synthetic` to verify a single synthetic 3D phantom.
    - Use `--demo-batch 3` to verify the full multi-patient batch pipeline and
      cohort CSV export without needing local DICOMs or a GPU.

Disclaimer:
    For research and educational use only. All automated measurements and
    thrombus alerts require confirmation by a board-certified radiologist.
"""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import logging
import os
import platform
import re
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enable PyTorch CPU fallback for any 3D ops not yet natively supported on Apple
# Silicon Metal (MPS). Must be set before importing torch / TotalSegmentator.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
LOGGER = logging.getLogger("MTSPipeline")

# Exact TotalSegmentator v2 anatomical class names required for MTS/DVT analysis
TARGET_ROIS: List[str] = [
    "iliac_vena_left",
    "iliac_vena_right",
    "iliac_artery_right",
    "inferior_vena_cava",
    "vertebrae_L5",
    "vertebrae_L4",
]

# Mandatory ROIs without which May-Thurner geometric calculation cannot proceed
REQUIRED_ROIS: List[str] = [
    "iliac_vena_left",
    "iliac_artery_right",
    "vertebrae_L5",
]

# Verified MONAI VISTA-3D (MONAI/vista3d & nvidia/NV-Segment-CT) global class IDs
# corresponding to TARGET_ROIS, plus canonical names for metadata verification
VISTA3D_ROI_CLASS_IDS: Dict[str, int] = {
    "iliac_vena_left": 60,
    "iliac_vena_right": 61,
    "iliac_artery_right": 59,
    "inferior_vena_cava": 7,
    "vertebrae_L5": 33,
    "vertebrae_L4": 34,
}

VISTA3D_ROI_LABEL_NAMES: Dict[str, str] = {
    "iliac_vena_left": "left iliac vena",
    "iliac_vena_right": "right iliac vena",
    "iliac_artery_right": "right iliac artery",
    "inferior_vena_cava": "inferior vena cava",
    "vertebrae_L5": "vertebrae L5",
    "vertebrae_L4": "vertebrae L4",
}

DEFAULT_VISTA3D_BUNDLE_DIR: Path = Path.home() / ".cache" / "mts_pipeline" / "vista3d"

# In-process model cache so multi-patient batch runs only load VISTA-3D weights once
_VISTA3D_MODEL_CACHE: Dict[Tuple[str, str], Any] = {}


# =============================================================================
# Data Structures for Structured Output
# =============================================================================


@dataclass
class CrossSectionSample:
    """Stores geometric and anatomical proximity metrics at one centerline point."""

    index: int
    arc_length_mm: float
    world_coord_ras: Tuple[float, float, float]
    voxel_coord_iso: Tuple[float, float, float]
    inscribed_diameter_mm: float
    minor_axis_mm: float
    major_axis_mm: float
    area_mm2: float
    dist_to_rcia_mm: float
    dist_to_spine_mm: float
    in_crossover_zone: bool


@dataclass
class ThrombusScreeningMetrics:
    """Intraluminal Hounsfield Unit (HU) screening metrics for DVT detection."""

    lciv_median_hu: Optional[float]
    lciv_p10_hu: Optional[float]
    lciv_thrombus_window_fraction: Optional[float]
    rciv_median_hu: Optional[float]
    ivc_median_hu: Optional[float]
    reference_venous_hu: Optional[float]
    lciv_to_ref_hu_ratio: Optional[float]
    suspected_dvt_flag: bool
    screening_note: str


@dataclass
class MTSReport:
    """Final structured quantitative report for May-Thurner Syndrome analysis."""

    input_source: str
    isotropic_spacing_mm: float
    compression_diameter_ratio_pct: float
    compression_minor_axis_ratio_pct: float
    area_stenosis_pct: float
    min_inscribed_diameter_mm: float
    reference_inscribed_diameter_mm: float
    min_minor_axis_mm: float
    reference_minor_axis_mm: float
    min_area_mm2: float
    reference_area_mm2: float
    contralateral_rciv_median_diameter_mm: Optional[float]
    compression_ratio_vs_rciv_pct: Optional[float]
    peak_compression_voxel_iso: Tuple[float, float, float]
    peak_compression_world_ras: Tuple[float, float, float]
    peak_dist_to_rcia_mm: float
    peak_dist_to_spine_mm: float
    reference_segment_note: str
    clinical_severity_grade: str
    dvt_screening: ThrombusScreeningMetrics
    patient_id: Optional[str] = None
    segmentation_backend: Optional[str] = None
    series_description: Optional[str] = None
    num_slices: Optional[int] = None
    slice_thickness_mm: Optional[str] = None


# =============================================================================
# Step 1: Volume Ingestion, Recursive Full-Scan DICOM Discovery & RAS Space
# =============================================================================

# Series descriptions typically corresponding to non-diagnostic scouts/reports
_AUXILIARY_SERIES_RE = re.compile(
    r"(scout|topogram|localizer|surview|dose|protocol|summary|screen\s*save|"
    r"\bmip\b|\bminip\b|\bvrt?\b|\b3d\b|coronal|sagittal|\bcor\b|\bsag\b|mpr\s*cor|mpr\s*sag)",
    re.IGNORECASE,
)

# Non-pelvic series (e.g., CTPA / chest / lung / head) to deprioritize in combined VTE exams
_NON_PELVIC_SERIES_RE = re.compile(
    r"(chest|thorax|thoracic|ctpa|pulm|lung|mediastin|cardiac|coronary|"
    r"\bpe\b|\bbrain\b|\bhead\b|\bneck\b|c-?spine|t-?spine)",
    re.IGNORECASE,
)

# Anatomical hints confirming pelvic / abdominal / lower-limb coverage (excludes generic 'delay')
_PELVIC_ANATOMY_RE = re.compile(
    r"(venog|venous|\bctv\b|pelv|runoff|lower\s*limb|extremit|iliac|\bivc\b|abdo|femoral|\bleg\b)",
    re.IGNORECASE,
)

# Hints for pelvic / lower-extremity CT venography series (including delayed venous phase)
_CTV_HINT_RE = re.compile(
    r"(venog|venous|\bctv\b|pelv|delay|runoff|lower\s*limb|extremit|iliac|\bivc\b|abdo)",
    re.IGNORECASE,
)


class NonPelvicStudyError(ValueError):
    """Raised when a patient folder contains only non-pelvic (e.g., Chest/CTPA) series."""


def _parse_float_safe(val: str, default: float = 999.0) -> float:
    """Safely parses a DICOM numeric string into a float for ranking."""
    try:
        return float(val.split("\\")[0].strip())
    except (ValueError, AttributeError):
        return default


def _is_axial_orientation(iop_str: str) -> bool:
    """Returns True if DICOM ImageOrientationPatient (0020|0037) is axial."""
    if not iop_str:
        return True
    try:
        vals = [float(x) for x in iop_str.split("\\")]
        if len(vals) != 6:
            return True
        normal = np.cross(vals[:3], vals[3:6])
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-6:
            return True
        return abs(float(normal[2]) / norm_len) >= 0.85
    except Exception:
        return True


def _read_dicom_slice_tags(dcm_file: str) -> Dict[str, str]:
    """
    Reads lightweight DICOM header metadata (Modality, SeriesDescription,
    ProtocolName, BodyPartExamined, SliceThickness, ImageOrientationPatient)
    without loading pixel data.
    """
    tags: Dict[str, str] = {
        "modality": "",
        "series_description": "",
        "protocol_name": "",
        "body_part_examined": "",
        "slice_thickness": "",
        "image_orientation": "",
    }
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(dcm_file)
        reader.LoadPrivateTagsOn()
        reader.ReadImageInformation()
        if reader.HasMetaDataKey("0008|0060"):
            tags["modality"] = reader.GetMetaData("0008|0060").strip().upper()
        if reader.HasMetaDataKey("0008|103e"):
            tags["series_description"] = reader.GetMetaData("0008|103e").strip()
        if reader.HasMetaDataKey("0018|1030"):
            tags["protocol_name"] = reader.GetMetaData("0018|1030").strip()
        if reader.HasMetaDataKey("0018|0015"):
            tags["body_part_examined"] = reader.GetMetaData("0018|0015").strip()
        if reader.HasMetaDataKey("0018|0050"):
            tags["slice_thickness"] = reader.GetMetaData("0018|0050").strip()
        if reader.HasMetaDataKey("0020|0037"):
            tags["image_orientation"] = reader.GetMetaData("0020|0037").strip()
    except Exception:
        # Malformed or partial DICOM headers are handled gracefully
        pass
    return tags


def find_best_dicom_series_recursive(
    root_dir: Path,
    series_filter: Optional[str] = None,
    min_slices: int = 20,
    strict_series_filter: bool = False,
    allow_non_pelvic: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Recursively walks a patient's full scan folder (e.g., nested PACS Study/
    Series hierarchy), inspects all discovered DICOM series, rejects scouts and
    non-CT objects, optionally applies a regex filter, and returns the best 3D
    CT series candidate.

    Returns:
        Dict with keys `files`, `series_id`, `series_dir`, `num_slices`,
        `series_description`, `protocol_name`, `body_part_examined`,
        `slice_thickness`, `modality`, or `None` if no DICOM series exist.
    """
    candidates: List[Dict[str, Any]] = []
    reader = sitk.ImageSeriesReader()

    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Skip macOS metadata/archive folders (e.g., __MACOSX, .Spotlight-V100)
        dirnames[:] = [
            d for d in dirnames if not d.startswith(".") and d != "__MACOSX"
        ]
        visible_files = [
            f for f in filenames if not f.startswith(".") and f != ".DS_Store"
        ]
        if not visible_files:
            continue
        try:
            series_ids = reader.GetGDCMSeriesIDs(dirpath)
        except Exception:
            continue
        if not series_ids:
            continue

        for sid in series_ids:
            try:
                raw_files = reader.GetGDCMSeriesFileNames(dirpath, sid)
            except Exception:
                continue
            # Filter out macOS AppleDouble resource-fork files (._*)
            files = tuple(
                f for f in raw_files if not Path(f).name.startswith("._")
            )
            if not files:
                continue

            tags = _read_dicom_slice_tags(files[0])
            modality = tags["modality"]
            # Skip obvious non-CT modalities (e.g., SR, SC, PR, RTSTRUCT)
            if modality and modality != "CT":
                continue

            desc = tags["series_description"]
            protocol = tags["protocol_name"]
            body_part = tags["body_part_examined"]
            combined_meta = f"{desc} {protocol} {body_part}"

            is_aux = bool(_AUXILIARY_SERIES_RE.search(desc))
            is_axial = _is_axial_orientation(tags["image_orientation"])
            is_non_pelvic = bool(
                _NON_PELVIC_SERIES_RE.search(combined_meta)
                and not _PELVIC_ANATOMY_RE.search(combined_meta)
            )
            has_ctv_hint = bool(
                (not is_non_pelvic)
                and (
                    _CTV_HINT_RE.search(combined_meta)
                    or _CTV_HINT_RE.search(Path(dirpath).name)
                )
            )
            candidates.append(
                {
                    "series_id": sid,
                    "series_dir": dirpath,
                    "files": files,
                    "num_slices": len(files),
                    "modality": modality or "CT",
                    "series_description": desc or Path(dirpath).name,
                    "protocol_name": protocol,
                    "body_part_examined": body_part,
                    "slice_thickness": tags["slice_thickness"],
                    "is_auxiliary": is_aux,
                    "is_axial": is_axial,
                    "is_non_pelvic": is_non_pelvic,
                    "has_ctv_hint": has_ctv_hint,
                }
            )

    if not candidates:
        return None

    LOGGER.info(
        "Discovered %d CT DICOM series under %s:", len(candidates), root_dir.name
    )
    for idx_c, cand in enumerate(candidates, start=1):
        LOGGER.info(
            "  [%d] '%s' | protocol='%s' | body='%s' | slices=%d | thickness=%s mm | axial=%s | ctv_hint=%s | non_pelvic=%s | aux=%s",
            idx_c,
            cand["series_description"],
            cand["protocol_name"] or "-",
            cand["body_part_examined"] or "-",
            cand["num_slices"],
            cand["slice_thickness"] or "?",
            cand["is_axial"],
            cand["has_ctv_hint"],
            cand["is_non_pelvic"],
            cand["is_auxiliary"],
        )

    # Prefer true axial 3D diagnostic volumes (>= min_slices and not scout/reformat)
    diagnostic = [
        c
        for c in candidates
        if c["num_slices"] >= min_slices and not c["is_auxiliary"] and c["is_axial"]
    ]
    if not diagnostic:
        diagnostic = [
            c
            for c in candidates
            if c["num_slices"] >= min_slices and not c["is_auxiliary"]
        ]
    if not diagnostic:
        LOGGER.warning(
            "No DICOM series met >=%d axial diagnostic slices in %s; relaxing filter.",
            min_slices,
            root_dir.name,
        )
        diagnostic = [c for c in candidates if c["num_slices"] >= 5] or candidates

    # Exclude chest/CTPA/head-only series when pelvic/abdominal scans are needed
    pelvic_or_general = [c for c in diagnostic if not c["is_non_pelvic"]]
    if pelvic_or_general and len(pelvic_or_general) < len(diagnostic):
        LOGGER.info(
            "Deprioritizing %d non-pelvic/thoracic series in %s.",
            len(diagnostic) - len(pelvic_or_general),
            root_dir.name,
        )
        diagnostic = pelvic_or_general
    elif not pelvic_or_general and not allow_non_pelvic:
        summary_series = ", ".join(
            f"{c['series_description']} [protocol={c['protocol_name'] or '?'}, body={c['body_part_examined'] or '?'}]"
            for c in diagnostic[:4]
        )
        raise NonPelvicStudyError(
            f"Folder '{root_dir.name}' contains only non-pelvic/thoracic CT series "
            f"({summary_series}). Skipped before segmentation (pass --allow-non-pelvic to override)."
        )

    # Optional user regex filter (e.g., "ven|ctv|portal|pelv|delay")
    if series_filter:
        pattern = re.compile(series_filter, re.IGNORECASE)
        matched = [
            c
            for c in diagnostic
            if pattern.search(c["series_description"])
            or pattern.search(Path(c["series_dir"]).name)
        ]
        if matched:
            LOGGER.info(
                "Series filter '%s' matched %d/%d diagnostic series.",
                series_filter,
                len(matched),
                len(diagnostic),
            )
            diagnostic = matched
        elif strict_series_filter:
            available = [
                f"{c['series_description']} ({c['num_slices']} slices)"
                for c in diagnostic
            ]
            raise ValueError(
                f"No DICOM series matched strict filter '{series_filter}' in "
                f"{root_dir}. Available: {', '.join(available)}"
            )
        else:
            LOGGER.warning(
                "Series filter '%s' matched 0 series in %s; falling back to "
                "highest-resolution 3D CT volume.",
                series_filter,
                root_dir.name,
            )

    # Rank by: axial orientation -> pelvic/CTV hint -> non-thoracic -> slice count -> thinner slices
    diagnostic.sort(
        key=lambda c: (
            not c["is_axial"],
            not c["has_ctv_hint"],
            c["is_non_pelvic"],
            -c["num_slices"],
            _parse_float_safe(c["slice_thickness"]),
        )
    )
    best = diagnostic[0]
    LOGGER.info(
        "Selected series '%s' (%d slices, thickness=%s mm) from %s",
        best["series_description"],
        best["num_slices"],
        best["slice_thickness"] or "unknown",
        best["series_dir"],
    )
    return best


def convert_dicom_series_to_nifti(
    dicom_dir: Path,
    output_nifti: Path,
    series_filter: Optional[str] = None,
    min_slices: int = 20,
    strict_series_filter: bool = False,
    metadata_out: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Recursively discovers the best 3D CT DICOM series inside a patient's full
    scan directory using SimpleITK and writes a compressed NIfTI volume.

    Args:
        dicom_dir: Root directory containing DICOM slices or nested series folders.
        output_nifti: Destination filepath for the converted `.nii.gz` file.
        series_filter: Optional regex to prioritize matching series descriptions.
        min_slices: Minimum slice count to treat a series as a 3D volume.
        strict_series_filter: If True, raise if no series matches `series_filter`.
        metadata_out: Optional dict populated with selected series metadata.

    Returns:
        Path to the written NIfTI file.
    """
    LOGGER.info("Scanning full DICOM directory: %s", dicom_dir)
    best = find_best_dicom_series_recursive(
        dicom_dir,
        series_filter=series_filter,
        min_slices=min_slices,
        strict_series_filter=strict_series_filter,
    )
    if best is None:
        raise FileNotFoundError(f"No valid CT DICOM series found under {dicom_dir}")

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(best["files"])
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()

    image = reader.Execute()
    output_nifti.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(output_nifti))

    if metadata_out is not None:
        metadata_out.update(
            {
                "input_type": "dicom",
                "series_description": best["series_description"],
                "num_slices": best["num_slices"],
                "slice_thickness_mm": best["slice_thickness"] or None,
                "series_dir": best["series_dir"],
            }
        )

    LOGGER.info("Converted DICOM series to NIfTI: %s", output_nifti)
    return output_nifti


def resolve_patient_input(
    input_path: Path,
    output_dir: Path,
    series_filter: Optional[str] = None,
    min_slices: int = 20,
    strict_series_filter: bool = False,
    allow_non_pelvic: bool = False,
) -> Tuple[Path, Dict[str, Any], bool]:
    """
    Resolves a patient input path—whether a standalone NIfTI file, a flat DICOM
    directory, a nested PACS full-scan folder, or a folder containing NIfTI
    volumes—into a runnable NIfTI filepath plus provenance metadata.

    Returns:
        nifti_path:        Path to the NIfTI volume ready for processing.
        scan_meta:         Dict with `series_description`, `num_slices`, etc.
        created_temp_file: True if a temporary `converted_ctv.nii.gz` was created.
    """
    scan_meta: Dict[str, Any] = {
        "input_type": "unknown",
        "series_description": None,
        "num_slices": None,
        "slice_thickness_mm": None,
    }

    if input_path.is_file():
        scan_meta["input_type"] = "nifti"
        scan_meta["series_description"] = input_path.name
        return input_path, scan_meta, False

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    # 1. Try recursive CT DICOM series discovery across the full scan folder
    best_dcm = find_best_dicom_series_recursive(
        input_path,
        series_filter=series_filter,
        min_slices=min_slices,
        strict_series_filter=strict_series_filter,
        allow_non_pelvic=allow_non_pelvic,
    )
    if best_dcm is not None:
        converted_path = output_dir / "converted_ctv.nii.gz"
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(best_dcm["files"])
        reader.MetaDataDictionaryArrayUpdateOn()
        reader.LoadPrivateTagsOn()
        image = reader.Execute()
        converted_path.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(converted_path))

        scan_meta.update(
            {
                "input_type": "dicom",
                "series_description": best_dcm["series_description"],
                "num_slices": best_dcm["num_slices"],
                "slice_thickness_mm": best_dcm["slice_thickness"] or None,
                "series_dir": best_dcm["series_dir"],
                "dicom_files": list(best_dcm["files"]),
            }
        )
        LOGGER.info("Converted selected DICOM series to: %s", converted_path)
        return converted_path, scan_meta, True

    # 2. Fallback: look for NIfTI volumes inside the patient folder
    nifti_candidates: List[Path] = []
    for ext in ("*.nii.gz", "*.nii"):
        for cand in input_path.rglob(ext):
            # Ignore macOS AppleDouble files and segmentation/archive subfolders
            if cand.name.startswith("._"):
                continue
            if any(
                part.lower()
                in {"segmentations", "synthetic_segmentations", "masks", "__macosx"}
                or part.startswith(".")
                for part in cand.parts
            ):
                continue
            nifti_candidates.append(cand)

    if nifti_candidates:
        if series_filter:
            pattern = re.compile(series_filter, re.IGNORECASE)
            matched = [p for p in nifti_candidates if pattern.search(p.name)]
            if matched:
                nifti_candidates = matched
            elif strict_series_filter:
                raise ValueError(
                    f"No NIfTI file matched strict filter '{series_filter}' in {input_path}."
                )
        # Choose largest file by byte size (full CT scan > small auxiliary files)
        chosen = max(nifti_candidates, key=lambda p: p.stat().st_size)
        scan_meta["input_type"] = "nifti_in_folder"
        scan_meta["series_description"] = chosen.name
        LOGGER.info("Selected NIfTI volume from patient folder: %s", chosen)
        return chosen, scan_meta, False

    raise FileNotFoundError(
        f"No valid CT DICOM series or NIfTI volumes found under {input_path}"
    )


def load_and_canonicalize_nifti(nifti_path: Path) -> nib.Nifti1Image:
    """
    Loads a NIfTI image with NiBabel and reorients it to canonical RAS+ space.

    Canonical RAS+ guarantees consistent anatomical axes:
      - Axis 0 (x): Left (-)  -> Right (+)
      - Axis 1 (y): Posterior (-) -> Anterior (+)
      - Axis 2 (z): Inferior (-)  -> Superior (+)
    """
    if not nifti_path.exists():
        raise FileNotFoundError(f"NIfTI file does not exist: {nifti_path}")
    img = nib.load(str(nifti_path))
    canonical_img = nib.as_closest_canonical(img)
    return canonical_img


def nibabel_to_sitk(nib_img: nib.Nifti1Image, is_label: bool = False) -> sitk.Image:
    """
    Converts a canonical RAS+ NiBabel image into a SimpleITK image while
    preserving voxel spacing and origin metadata.

    Note: SimpleITK uses (z, y, x) NumPy array indexing whereas NiBabel uses
    (x, y, z), so arrays are transposed explicitly.
    """
    data = nib_img.get_fdata(dtype=np.float32)
    if is_label:
        data = (data > 0.5).astype(np.uint8)

    # Transpose (X, Y, Z) -> (Z, Y, X) for SimpleITK
    sitk_img = sitk.GetImageFromArray(np.transpose(data, (2, 1, 0)))

    zooms = tuple(float(z) for z in nib_img.header.get_zooms()[:3])
    origin = tuple(float(o) for o in nib_img.affine[:3, 3])
    sitk_img.SetSpacing(zooms)
    sitk_img.SetOrigin(origin)

    # Extract normalized direction cosines from the 3x3 affine block
    rot = nib_img.affine[:3, :3].copy()
    for axis in range(3):
        norm = np.linalg.norm(rot[:, axis])
        if norm > 0:
            rot[:, axis] /= norm
    sitk_img.SetDirection(tuple(float(v) for v in rot.flatten()))
    return sitk_img


def resample_sitk_isotropic(
    sitk_img: sitk.Image,
    target_spacing_mm: float = 1.0,
    is_label: bool = False,
    reference_img: Optional[sitk.Image] = None,
) -> sitk.Image:
    """
    Resamples a SimpleITK image to isotropic voxel spacing.

    Uses BSpline/Linear interpolation for CT intensities and NearestNeighbor
    interpolation for binary anatomical masks to avoid label smudging.
    """
    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(
        sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    )
    resampler.SetDefaultPixelValue(0 if is_label else -1024.0)

    if reference_img is not None:
        resampler.SetReferenceImage(reference_img)
    else:
        orig_spacing = sitk_img.GetSpacing()
        orig_size = sitk_img.GetSize()
        new_spacing = (target_spacing_mm, target_spacing_mm, target_spacing_mm)
        new_size = [
            int(round(orig_size[i] * (orig_spacing[i] / new_spacing[i])))
            for i in range(3)
        ]
        resampler.SetOutputSpacing(new_spacing)
        resampler.SetSize(new_size)
        resampler.SetOutputDirection(sitk_img.GetDirection())
        resampler.SetOutputOrigin(sitk_img.GetOrigin())

    return resampler.Execute(sitk_img)


def sitk_to_ras_numpy(sitk_img: sitk.Image) -> np.ndarray:
    """Converts a SimpleITK image back to (X, Y, Z) RAS+ NumPy array order."""
    arr_zyx = sitk.GetArrayFromImage(sitk_img)
    return np.transpose(arr_zyx, (2, 1, 0))


def keep_largest_connected_component(
    mask_sitk: sitk.Image, min_voxels: int = 25
) -> sitk.Image:
    """
    Removes isolated segmentation noise by retaining only the largest 3D
    connected component using SimpleITK. Falls back to minimumObjectSize=1
    if the mask is non-empty but smaller than `min_voxels` (e.g., severely
    compressed or near-occluded iliac vein).
    """
    binary = sitk.Cast(mask_sitk > 0, sitk.sitkUInt8)
    cc = sitk.ConnectedComponent(binary)
    relabeled = sitk.RelabelComponent(cc, minimumObjectSize=min_voxels)
    largest = sitk.Cast(relabeled == 1, sitk.sitkUInt8)
    if (
        int(sitk.GetArrayViewFromImage(largest).sum()) == 0
        and int(sitk.GetArrayViewFromImage(binary).sum()) > 0
    ):
        relabeled = sitk.RelabelComponent(cc, minimumObjectSize=1)
        largest = sitk.Cast(relabeled == 1, sitk.sitkUInt8)
    return largest


# =============================================================================
# Step 2: TotalSegmentator Wrapper
# =============================================================================


def resolve_compute_device(requested_device: str = "auto") -> str:
    """
    Resolves the best available PyTorch/TotalSegmentator inference device, with
    first-class support for macOS (Apple Silicon MPS and Intel CPU).

    - `auto`: selects `gpu` (CUDA) if available, then `mps` on Apple Silicon
      macOS, otherwise `cpu`.
    - `gpu` on macOS: automatically redirects to `mps` (if available) or `cpu`
      since NVIDIA CUDA is unavailable on macOS.
    """
    is_macos = platform.system() == "Darwin"
    has_cuda = False
    has_mps = False

    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
        has_mps = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
    except Exception:
        # Defer missing-torch errors until TotalSegmentator is actually invoked
        pass

    if requested_device == "auto":
        if has_cuda:
            return "gpu"
        if is_macos and has_mps:
            LOGGER.info("macOS Apple Silicon detected: using Metal (`mps`) device.")
            return "mps"
        if is_macos:
            LOGGER.info("macOS without MPS detected: using `cpu` device.")
        return "cpu"

    if requested_device == "gpu" and is_macos and not has_cuda:
        fallback = "mps" if has_mps else "cpu"
        LOGGER.warning(
            "CUDA `--device gpu` is not available on macOS; switching to `%s`.",
            fallback,
        )
        return fallback

    if requested_device == "mps" and not has_mps:
        LOGGER.warning(
            "Apple Metal (`mps`) is not available on this machine; switching to `cpu`."
        )
        return "cpu"

    return requested_device


def _release_accelerator_memory(device: str) -> None:
    """Frees Python and MPS/CUDA caches between patients (critical on Unified Memory Macs)."""
    gc.collect()
    try:
        import torch

        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        elif device == "gpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _is_network_error(exc: Exception) -> bool:
    """Returns True if an exception looks like a transient network/download failure."""
    net_types = (ConnectionError, TimeoutError)
    if isinstance(exc, net_types):
        return True
    msg = str(exc).lower()
    keywords = (
        "connection aborted",
        "connection reset",
        "connectionerror",
        "read timed out",
        "timed out",
        "incompleteread",
        "chunkedencodingerror",
        "remotedisconnected",
        "name resolution",
        "temporary failure",
        "sslerror",
        "http",
    )
    return any(k in msg for k in keywords)


def _start_heartbeat(label: str, interval_sec: int = 30) -> Tuple[threading.Event, threading.Thread]:
    """Starts a daemon thread that logs elapsed time periodically during long steps."""
    stop_event = threading.Event()
    t0 = time.perf_counter()

    def _beat() -> None:
        while not stop_event.wait(interval_sec):
            elapsed = time.perf_counter() - t0
            LOGGER.info("[Heartbeat] %s still running (%.0fs elapsed) ...", label, elapsed)

    thread = threading.Thread(target=_beat, daemon=True)
    thread.start()
    return stop_event, thread


def run_totalsegmentator(
    input_nifti: Path,
    seg_output_dir: Path,
    fast_mode: bool = False,
    device: str = "auto",
    max_download_retries: int = 5,
) -> Path:
    """
    Executes TotalSegmentator v2 via its Python API to segment iliac vessels
    and lumbar vertebrae.

    Includes automatic retry with backoff for transient weight-download network
    drops, Z-axis chunk splitting for very long (>1,000 slice) runoff CTs on
    Unified Memory Macs, and automatic MPS -> CPU fallback for non-network ops.
    """
    try:
        from totalsegmentator.python_api import totalsegmentator
    except ImportError as exc:
        raise ImportError(
            "TotalSegmentator is not installed in this Python environment. "
            "Install it with `pip install TotalSegmentator` or run with "
            "`--demo-synthetic` / `--seg-dir`."
        ) from exc

    resolved_device = resolve_compute_device(device)
    seg_output_dir.mkdir(parents=True, exist_ok=True)

    # Check slice count so very long full-runoff CTV scans (>1000 slices) use
    # TotalSegmentator's low-RAM split mode when supported.
    num_z_slices = 0
    try:
        num_z_slices = int(nib.load(str(input_nifti)).shape[2])
    except Exception:
        pass

    kwargs: Dict[str, Any] = {
        "ml": False,
        "fast": fast_mode,
        "device": resolved_device,
        "quiet": False,
    }
    if not fast_mode:
        kwargs["roi_subset"] = TARGET_ROIS

    try:
        ts_params = inspect.signature(totalsegmentator).parameters
        if num_z_slices > 1000 and "force_split" in ts_params:
            kwargs["force_split"] = True
            LOGGER.info(
                "Large volume detected (%d slices): enabling TotalSegmentator `force_split=True` to reduce RAM.",
                num_z_slices,
            )
    except Exception:
        pass

    LOGGER.info(
        "Running TotalSegmentator (fast=%s, device=%s) on %s ...",
        fast_mode,
        resolved_device,
        input_nifti.name,
    )

    stop_hb, _ = _start_heartbeat(f"TotalSegmentator ({input_nifti.name})", interval_sec=30)
    try:
        attempt = 0
        while True:
            attempt += 1
            try:
                totalsegmentator(str(input_nifti), str(seg_output_dir), **kwargs)
                break
            except Exception as exc:
                # 1. Retry transient network/download errors on the SAME device
                if _is_network_error(exc) and attempt <= max_download_retries:
                    wait_sec = min(30, 5 * attempt)
                    LOGGER.warning(
                        "Network/download interrupted (%s). Retrying on `%s` in %ds (attempt %d/%d) ...",
                        exc,
                        resolved_device,
                        wait_sec,
                        attempt,
                        max_download_retries,
                    )
                    time.sleep(wait_sec)
                    continue

                # 2. Fall back from Apple MPS to CPU only for non-network compute errors
                if resolved_device == "mps" and not _is_network_error(exc):
                    LOGGER.warning(
                        "TotalSegmentator compute error on Apple MPS (%s); retrying on `cpu` ...",
                        exc,
                    )
                    _release_accelerator_memory("mps")
                    resolved_device = "cpu"
                    kwargs["device"] = "cpu"
                    attempt = 0
                    continue

                raise RuntimeError(
                    f"TotalSegmentator failed on `{resolved_device}` for {input_nifti}: {exc}"
                ) from exc
    finally:
        stop_hb.set()
        _release_accelerator_memory(resolved_device)

    LOGGER.info("TotalSegmentator finished. Masks saved in: %s", seg_output_dir)
    return seg_output_dir


# =============================================================================
# Step 2B: MONAI VISTA-3D Segmentation Backend (Auto-Download + MPS/CPU/CUDA)
# =============================================================================


def _find_vista3d_checkpoint(bundle_root: Path) -> Optional[Path]:
    """Locates the VISTA-3D PyTorch weight file inside a MONAI bundle directory."""
    direct_candidates = [
        bundle_root / "vista3d" / "models" / "model.pt",
        bundle_root / "models" / "model.pt",
        bundle_root / "vista3d_pretrained_model" / "model.pt",
        bundle_root / "model.pt",
    ]
    for cand in direct_candidates:
        if cand.is_file() and cand.stat().st_size > 10_000_000:
            return cand
    for pt_file in sorted(bundle_root.rglob("*.pt")):
        if pt_file.is_file() and pt_file.stat().st_size > 10_000_000:
            return pt_file
    return None


def _ensure_vista3d_bundle(
    bundle_dir: Path, max_download_retries: int = 5
) -> Tuple[Path, Path]:
    """
    Ensures the official MONAI `vista3d` bundle is present locally, downloading
    it via `monai.bundle.download` with retry backoff on transient network drops.

    Returns:
        (bundle_path, checkpoint_path)
    """
    bundle_dir = bundle_dir.expanduser().resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)

    ckpt = _find_vista3d_checkpoint(bundle_dir)
    if ckpt is not None:
        return ckpt.parent.parent if ckpt.parent.name == "models" else ckpt.parent, ckpt

    try:
        from monai.bundle import download as monai_bundle_download
    except ImportError as exc:
        raise ImportError(
            "MONAI is required for `--backend vista3d`. Install with:\n"
            "  pip install 'monai>=1.4.0' huggingface_hub"
        ) from exc

    LOGGER.info(
        "Downloading official MONAI VISTA-3D bundle into %s (one-time download) ...",
        bundle_dir,
    )
    attempt = 0
    while True:
        attempt += 1
        try:
            monai_bundle_download(
                name="vista3d",
                bundle_dir=str(bundle_dir),
                progress=True,
            )
            break
        except Exception as exc:
            if _is_network_error(exc) and attempt <= max_download_retries:
                wait_sec = min(30, 5 * attempt)
                LOGGER.warning(
                    "VISTA-3D bundle download interrupted (%s). Retrying in %ds (attempt %d/%d) ...",
                    exc,
                    wait_sec,
                    attempt,
                    max_download_retries,
                )
                time.sleep(wait_sec)
                continue
            raise RuntimeError(
                f"Failed to download MONAI VISTA-3D bundle into {bundle_dir}: {exc}"
            ) from exc

    ckpt = _find_vista3d_checkpoint(bundle_dir)
    if ckpt is None:
        raise FileNotFoundError(
            f"MONAI VISTA-3D bundle downloaded into {bundle_dir}, but no model.pt "
            "checkpoint was found. Pass `--vista3d-bundle-dir` pointing to your bundle."
        )
    bundle_root = ckpt.parent.parent if ckpt.parent.name == "models" else ckpt.parent
    return bundle_root, ckpt


def _resolve_vista3d_class_ids(bundle_root: Path) -> Dict[str, int]:
    """
    Reads `configs/metadata.json` (if present) inside the VISTA-3D bundle to
    verify class indices by label name, falling back to `VISTA3D_ROI_CLASS_IDS`.
    """
    class_ids = dict(VISTA3D_ROI_CLASS_IDS)
    meta_candidates = [
        bundle_root / "configs" / "metadata.json",
        bundle_root / "metadata.json",
    ]
    for meta_path in meta_candidates:
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            label_dict: Dict[str, Any] = {}
            if isinstance(meta.get("network_data_format"), dict):
                outputs = meta["network_data_format"].get("outputs", {})
                if isinstance(outputs, dict) and isinstance(outputs.get("pred"), dict):
                    label_dict = outputs["pred"].get("channel_def", {}) or {}
            if not label_dict and isinstance(meta.get("label_dict"), dict):
                label_dict = meta["label_dict"]

            name_to_id = {
                str(v).strip().lower(): int(k)
                for k, v in label_dict.items()
                if str(k).isdigit()
            }
            if name_to_id:
                for roi, expected_name in VISTA3D_ROI_LABEL_NAMES.items():
                    if expected_name.lower() in name_to_id:
                        class_ids[roi] = name_to_id[expected_name.lower()]
                LOGGER.info("Verified VISTA-3D class IDs from %s: %s", meta_path.name, class_ids)
                break
        except Exception as exc:
            LOGGER.warning("Could not parse VISTA-3D metadata.json (%s); using default class IDs.", exc)
    return class_ids


def _get_cached_vista3d_model(checkpoint_path: Path, torch_device_str: str) -> Any:
    """Instantiates and caches `monai.networks.nets.vista3d132` with pretrained weights."""
    cache_key = (str(checkpoint_path), torch_device_str)
    if cache_key in _VISTA3D_MODEL_CACHE:
        return _VISTA3D_MODEL_CACHE[cache_key]

    import torch
    from monai.networks.nets import vista3d132

    LOGGER.info("Loading VISTA-3D (`vista3d132`) weights from %s onto `%s` ...", checkpoint_path, torch_device_str)
    model = vista3d132(encoder_embed_dim=48, in_channels=1)

    try:
        state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    except Exception:
        state = torch.load(str(checkpoint_path), map_location="cpu")

    if isinstance(state, dict):
        if "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        elif "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        # Strip optional wrapper prefixes such as 'network.' or 'module.'
        cleaned_state = {}
        for k, v in state.items():
            new_k = k
            for prefix in ("module.", "network."):
                if new_k.startswith(prefix):
                    new_k = new_k[len(prefix):]
            cleaned_state[new_k] = v
        state = cleaned_state

    model.load_state_dict(state, strict=True)
    model.to(torch.device(torch_device_str))
    model.eval()

    # Keep only the active device entry to avoid holding duplicate copies in RAM
    _VISTA3D_MODEL_CACHE.clear()
    _VISTA3D_MODEL_CACHE[cache_key] = model
    return model


def run_vista3d(
    input_nifti: Path,
    seg_output_dir: Path,
    device: str = "auto",
    bundle_dir: Optional[Path] = None,
    overlap: float = 0.25,
    roi_size: int = 128,
) -> Path:
    """
    Runs MONAI VISTA-3D (`vista3d132`) prompting ONLY the 6 MTS/DVT target
    classes (`iliac_vena_left`, `iliac_vena_right`, `iliac_artery_right`,
    `inferior_vena_cava`, `vertebrae_L5`, `vertebrae_L4`) and exports individual
    binary `.nii.gz` masks compatible with `load_and_resample_masks`.

    Key Mac & CTV Optimizations:
      - Prompts 6 classes instead of 117 (~20x lower output memory footprint).
      - Accumulates sliding-window logits on CPU RAM while executing patches on
        Apple Silicon Metal (`mps`) / CUDA / CPU (`sw_batch_size=1`).
      - Automatically falls back from `mps` to `cpu` if an unsupported 3D op or
        Unified Memory error occurs.
      - Resolves any overlapping LCIV/RCIA voxels at the arterial crossover by
        selecting the class with the higher raw VISTA-3D logit.
    """
    try:
        import torch
        from monai.inferers import sliding_window_inference
        from monai.transforms import (
            Compose,
            EnsureChannelFirstd,
            LoadImaged,
            Orientationd,
            ScaleIntensityRanged,
            Spacingd,
        )
    except ImportError as exc:
        raise ImportError(
            "MONAI >= 1.4.0 is required for `--backend vista3d`. Install with:\n"
            "  pip install 'monai>=1.4.0' huggingface_hub"
        ) from exc

    resolved_device = resolve_compute_device(device)
    torch_device_str = "cuda:0" if resolved_device == "gpu" else resolved_device

    bundle_root, ckpt_path = _ensure_vista3d_bundle(
        bundle_dir or DEFAULT_VISTA3D_BUNDLE_DIR
    )
    class_id_map = _resolve_vista3d_class_ids(bundle_root)
    ordered_rois = list(TARGET_ROIS)
    prompt_ids = [class_id_map[roi] for roi in ordered_rois]

    seg_output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info(
        "Running MONAI VISTA-3D (device=%s, roi_size=%d, overlap=%.2f, classes=%s) on %s ...",
        torch_device_str,
        roi_size,
        overlap,
        prompt_ids,
        input_nifti.name,
    )

    # Exact preprocessing matching official MONAI VISTA-3D / nvidia/NV-Segment-CT
    pre_transforms = Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=(1.5, 1.5, 1.5), mode="bilinear"),
            ScaleIntensityRanged(
                keys=["image"],
                a_min=-963.8247715525971,
                a_max=1053.678477684517,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
        ]
    )

    data = pre_transforms({"image": str(input_nifti)})
    img_meta = data["image"]
    affine = (
        np.asarray(img_meta.affine.cpu(), dtype=np.float64)
        if hasattr(img_meta, "affine")
        else np.eye(4, dtype=np.float64)
    )
    img_tensor = img_meta.as_tensor().unsqueeze(0).float()  # (1, 1, X, Y, Z)
    LOGGER.info(
        "VISTA-3D resampled input shape (1.5 mm RAS): %s",
        tuple(img_tensor.shape[2:]),
    )

    stop_hb, _ = _start_heartbeat(f"VISTA-3D ({input_nifti.name})", interval_sec=30)
    logits_cpu: Optional[torch.Tensor] = None
    try:
        while True:
            try:
                model = _get_cached_vista3d_model(ckpt_path, torch_device_str)
                sw_dev = torch.device(torch_device_str)
                class_vector = torch.tensor(prompt_ids, dtype=torch.long, device=sw_dev)

                def _predictor(patch: torch.Tensor) -> torch.Tensor:
                    out = model(
                        input_images=patch,
                        class_vector=class_vector,
                        transpose=True,
                    )
                    # Ensure output shape is (B=1, num_classes, H, W, D)
                    if out.ndim == 5 and out.shape[0] == len(prompt_ids) and out.shape[1] == 1:
                        out = out.transpose(0, 1)
                    return out

                with torch.no_grad():
                    use_cuda_amp = torch_device_str.startswith("cuda")
                    if use_cuda_amp:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            logits_cpu = sliding_window_inference(
                                inputs=img_tensor,
                                roi_size=(roi_size, roi_size, roi_size),
                                sw_batch_size=1,
                                predictor=_predictor,
                                overlap=overlap,
                                mode="gaussian",
                                sw_device=sw_dev,
                                device=torch.device("cpu"),
                                progress=False,
                            )
                    else:
                        logits_cpu = sliding_window_inference(
                            inputs=img_tensor,
                            roi_size=(roi_size, roi_size, roi_size),
                            sw_batch_size=1,
                            predictor=_predictor,
                            overlap=overlap,
                            mode="gaussian",
                            sw_device=sw_dev,
                            device=torch.device("cpu"),
                            progress=False,
                        )
                break
            except Exception as exc:
                if torch_device_str == "mps":
                    LOGGER.warning(
                        "VISTA-3D failed on Apple MPS (%s); retrying on `cpu` ...",
                        exc,
                    )
                    _VISTA3D_MODEL_CACHE.clear()
                    _release_accelerator_memory("mps")
                    torch_device_str = "cpu"
                    continue
                raise RuntimeError(
                    f"MONAI VISTA-3D inference failed on `{torch_device_str}` for {input_nifti}: {exc}"
                ) from exc
    finally:
        stop_hb.set()
        _release_accelerator_memory(resolved_device)

    assert logits_cpu is not None
    logits_np = logits_cpu[0].float().cpu().numpy()  # (C, X, Y, Z)
    del logits_cpu, img_tensor

    # VISTA-3D uses independent binary logits per class prompt (sigmoid > 0.5 <=> logit > 0.0)
    roi_idx = {roi: idx for idx, roi in enumerate(ordered_rois)}
    binary_masks: Dict[str, np.ndarray] = {
        roi: (logits_np[idx] > 0.0) for idx, roi in enumerate(ordered_rois)
    }

    # Resolve any tight crossover overlap between LCIV and RCIA by higher logit
    lciv_key, rcia_key = "iliac_vena_left", "iliac_artery_right"
    overlap_mask = binary_masks[lciv_key] & binary_masks[rcia_key]
    if np.any(overlap_mask):
        lciv_wins = logits_np[roi_idx[lciv_key]] >= logits_np[roi_idx[rcia_key]]
        binary_masks[lciv_key] = binary_masks[lciv_key] & (~overlap_mask | lciv_wins)
        binary_masks[rcia_key] = binary_masks[rcia_key] & (~overlap_mask | ~lciv_wins)
        LOGGER.info(
            "Resolved %d contested LCIV/RCIA crossover voxels using VISTA-3D logits.",
            int(np.sum(overlap_mask)),
        )

    for roi, mask_bool in binary_masks.items():
        out_path = seg_output_dir / f"{roi}.nii.gz"
        nib.save(nib.Nifti1Image(mask_bool.astype(np.uint8), affine), str(out_path))
        LOGGER.info("VISTA-3D saved %-20s | voxels (1.5mm): %d", roi, int(np.sum(mask_bool)))

    LOGGER.info("MONAI VISTA-3D finished. Masks saved in: %s", seg_output_dir)
    return seg_output_dir


def load_and_resample_masks(
    seg_dir: Path,
    ref_ct_sitk: sitk.Image,
    clean_vessels: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Loads all target TotalSegmentator binary masks, canonicalizes to RAS+,
    resamples onto the isotropic CT grid, and cleans vessel masks.
    """
    masks: Dict[str, np.ndarray] = {}
    voxel_counts: Dict[str, int] = {}

    for roi in TARGET_ROIS:
        mask_path = seg_dir / f"{roi}.nii.gz"
        if not mask_path.exists():
            # Also check uncompressed .nii fallback
            alt_path = seg_dir / f"{roi}.nii"
            if alt_path.exists():
                mask_path = alt_path
            else:
                if roi in REQUIRED_ROIS:
                    raise FileNotFoundError(
                        f"Required segmentation mask '{roi}.nii.gz' not found in {seg_dir}."
                    )
                LOGGER.warning("Optional ROI '%s' not found; skipping.", roi)
                continue

        nib_mask = load_and_canonicalize_nifti(mask_path)
        sitk_mask = nibabel_to_sitk(nib_mask, is_label=True)
        resampled_mask = resample_sitk_isotropic(
            sitk_mask, is_label=True, reference_img=ref_ct_sitk
        )

        if clean_vessels and roi != "vertebrae_L4" and roi != "vertebrae_L5":
            resampled_mask = keep_largest_connected_component(resampled_mask)

        arr = sitk_to_ras_numpy(resampled_mask) > 0
        voxel_count = int(np.sum(arr))
        voxel_counts[roi] = voxel_count
        LOGGER.info("Loaded ROI %-20s | voxels: %d", roi, voxel_count)
        masks[roi] = arr

    # Validate required ROIs after inspecting all masks so errors distinguish
    # wrong FOV/series from isolated complete LCIV occlusion (DVT)
    empty_required = [roi for roi in REQUIRED_ROIS if voxel_counts.get(roi, 0) == 0]
    if empty_required:
        summary = ", ".join(f"{k}={v}" for k, v in voxel_counts.items())
        if (
            empty_required == ["iliac_vena_left"]
            and voxel_counts.get("vertebrae_L5", 0) > 0
            and voxel_counts.get("iliac_artery_right", 0) > 0
        ):
            raise ValueError(
                "Required ROI 'iliac_vena_left' is empty while pelvic anatomy "
                f"(L5/RCIA) was segmented ({summary}). Strongly suggestive of "
                "complete occlusive LCIV DVT, obliterative MTS, or non-venous phase."
            )
        raise ValueError(
            f"Required ROI(s) {empty_required} empty after resampling ({summary}). "
            "Check CT pelvic FOV, axial orientation, and venous-phase contrast timing."
        )

    return masks


def crop_to_roi_bounding_box(
    ct_iso: np.ndarray,
    masks: Dict[str, np.ndarray],
    iso_origin: Tuple[float, float, float],
    spacing_mm: float,
    margin_mm: float = 50.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Tuple[float, float, float]]:
    """
    Crops the isotropic CT and masks to a padded 3D bounding box around the
    segmented pelvic structures. Dramatically reduces RAM and runtime on long
    full-limb runoff CTV scans (e.g., >2,000 slices) while preserving exact
    physical RAS world coordinates.
    """
    union_mask = np.zeros(ct_iso.shape, dtype=bool)
    for arr in masks.values():
        union_mask |= arr

    coords = np.argwhere(union_mask)
    if coords.size == 0:
        return ct_iso, masks, iso_origin

    pad = int(round(margin_mm / spacing_mm))
    mins = np.maximum(coords.min(axis=0) - pad, 0)
    maxs = np.minimum(coords.max(axis=0) + pad + 1, ct_iso.shape)

    x0, y0, z0 = int(mins[0]), int(mins[1]), int(mins[2])
    x1, y1, z1 = int(maxs[0]), int(maxs[1]), int(maxs[2])

    cropped_ct = ct_iso[x0:x1, y0:y1, z0:z1].copy()
    cropped_masks = {k: v[x0:x1, y0:y1, z0:z1].copy() for k, v in masks.items()}
    new_origin = (
        float(iso_origin[0] + x0 * spacing_mm),
        float(iso_origin[1] + y0 * spacing_mm),
        float(iso_origin[2] + z0 * spacing_mm),
    )
    LOGGER.info(
        "Cropped isotropic volume from %s to pelvic ROI box %s for fast morphometry.",
        ct_iso.shape,
        cropped_ct.shape,
    )
    return cropped_ct, cropped_masks, new_origin


# =============================================================================
# Step 3: Branch-Tracked 3D Centerline & True Perpendicular Cross-Sections
# =============================================================================


def extract_primary_vessel_centerline(
    vessel_mask: np.ndarray,
    spacing_mm: float,
    smooth_sigma_mm: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts a smooth 3D centerline along the primary iliac vein lumen from
    superior (confluence) to inferior (external iliac continuation).

    Tracking slice-by-slice from superior to inferior avoids the common pitfall
    of averaging the internal and external iliac vein branches into empty space
    caudal to the iliac bifurcation.

    Returns:
        points_vox: (N, 3) float array of smoothed centerline coordinates in
                    isotropic voxel coordinates (x, y, z).
        tangents:   (N, 3) float array of unit tangent vectors oriented
                    superior -> inferior.
    """
    z_indices = np.where(np.any(vessel_mask, axis=(0, 1)))[0]
    if len(z_indices) < 5:
        raise ValueError(
            "Vessel mask spans fewer than 5 slices; cannot construct centerline."
        )

    # Walk superior -> inferior so tracking begins on the unified common iliac vein
    z_top, z_bot = int(z_indices[-1]), int(z_indices[0])
    raw_points: List[np.ndarray] = []
    prev_xy: Optional[np.ndarray] = None

    for z in range(z_top, z_bot - 1, -1):
        slc = vessel_mask[:, :, z]
        if not np.any(slc):
            continue

        labeled, num_cc = ndimage.label(slc)
        if num_cc == 1:
            cy, cx = ndimage.center_of_mass(slc)
            # Note: slc is indexed (x, y), so center_of_mass returns (mean_x, mean_y)
            curr_xy = np.array([cy, cx], dtype=np.float64)
        else:
            # Multiple components (e.g., bifurcation into internal/external iliac vein).
            # Select the component nearest to previous slice centroid (weighted by area).
            best_score = float("inf")
            curr_xy = None
            for comp_id in range(1, num_cc + 1):
                comp = labeled == comp_id
                area = float(np.sum(comp))
                if area < 3:
                    continue
                centroid = np.array(ndimage.center_of_mass(comp), dtype=np.float64)
                if prev_xy is None:
                    # Near superior start, pick largest component
                    score = -area
                else:
                    dist = float(np.linalg.norm(centroid - prev_xy))
                    # Slight preference for larger vessel when equidistant
                    score = dist - 0.05 * np.sqrt(area)
                if score < best_score:
                    best_score = score
                    curr_xy = centroid
            if curr_xy is None:
                continue

        prev_xy = curr_xy
        raw_points.append(np.array([curr_xy[0], curr_xy[1], float(z)], dtype=np.float64))

    if len(raw_points) < 5:
        raise ValueError("Insufficient continuous centerline slices extracted.")

    pts = np.vstack(raw_points)

    # Gaussian smoothing along the centerline to suppress staircase discretization
    sigma_pts = max(1.0, smooth_sigma_mm / spacing_mm)
    smooth_pts = np.column_stack(
        [ndimage.gaussian_filter1d(pts[:, d], sigma=sigma_pts, mode="nearest") for d in range(3)]
    )

    # Compute unit tangent vectors via central differences
    grads = np.gradient(smooth_pts, axis=0)
    norms = np.linalg.norm(grads, axis=1, keepdims=True)
    norms = np.where(norms < 1e-6, 1.0, norms)
    tangents = grads / norms

    return smooth_pts, tangents


def measure_perpendicular_cross_section(
    vessel_mask: np.ndarray,
    center_vox: np.ndarray,
    tangent: np.ndarray,
    spacing_mm: float,
    plane_half_width_mm: float = 20.0,
    grid_res_mm: float = 0.5,
) -> Tuple[float, float, float, float, np.ndarray]:
    """
    Reslices the 3D binary vessel mask onto a true 2D plane perpendicular to
    the vessel centerline tangent and computes luminal morphometrics.

    Why 2D Maximum Inscribed Diameter?
        In May-Thurner syndrome, the LCIV is often deformed into a thin crescent
        or flat ribbon draped over the anterior vertebral body. Naive bounding-box
        widths or ellipse fits can overestimate thickness on curved crescents,
        whereas `2 * max(2D Euclidean Distance Transform)` accurately captures
        the largest circular lumen caliber that fits through the compressed slit.

    Returns:
        inscribed_diam_mm: 2 * max(2D EDT) in mm.
        minor_axis_mm:     Caliper width along the minor principal axis through
                           the maximum-inscribed-circle center (mm).
        major_axis_mm:     Caliper width along the major principal axis (mm).
        area_mm2:          Cross-sectional luminal area (mm^2).
        lumen_2d:          The extracted 2D binary cross-section mask (for QC).
    """
    # Build an orthonormal frame (u, v) in the plane orthogonal to `tangent`.
    # Align `u` as closely as possible to the Anterior-Posterior (Y) axis.
    ap_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = ap_ref - np.dot(ap_ref, tangent) * tangent
    if np.linalg.norm(u) < 1e-3:
        lr_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u = lr_ref - np.dot(lr_ref, tangent) * tangent
    u /= np.linalg.norm(u)
    v = np.cross(tangent, u)
    v /= np.linalg.norm(v)

    # Create a 2D sampling grid in millimeter offsets, then map to voxel coords
    n_half = int(round(plane_half_width_mm / grid_res_mm))
    offsets_mm = np.arange(-n_half, n_half + 1, dtype=np.float64) * grid_res_mm
    uu, vv = np.meshgrid(offsets_mm, offsets_mm, indexing="ij")  # shape (G, G)

    # Convert physical mm offsets to isotropic voxel offsets
    uu_vox = uu / spacing_mm
    vv_vox = vv / spacing_mm

    coords_x = center_vox[0] + uu_vox * u[0] + vv_vox * v[0]
    coords_y = center_vox[1] + uu_vox * u[1] + vv_vox * v[1]
    coords_z = center_vox[2] + uu_vox * u[2] + vv_vox * v[2]

    sampled = ndimage.map_coordinates(
        vessel_mask.astype(np.uint8),
        [coords_x, coords_y, coords_z],
        order=0,
        mode="constant",
        cval=0,
    )
    lumen_raw = sampled > 0
    grid_center = (n_half, n_half)

    if not np.any(lumen_raw):
        return 0.0, 0.0, 0.0, 0.0, lumen_raw

    # Keep only the 2D connected component corresponding to the tracked lumen
    labeled, num_cc = ndimage.label(lumen_raw)
    center_label = int(labeled[grid_center])
    if center_label > 0:
        lumen_2d = labeled == center_label
    else:
        # Centerline point may sit slightly outside a thin crescent; pick the
        # closest component within 4 mm of the plane origin.
        best_label = 0
        best_dist = float("inf")
        max_search_px = 4.0 / grid_res_mm
        for cid in range(1, num_cc + 1):
            ys, xs = np.where(labeled == cid)
            dists = np.hypot(ys - grid_center[0], xs - grid_center[1])
            dmin = float(np.min(dists))
            if dmin < best_dist and dmin <= max_search_px:
                best_dist = dmin
                best_label = cid
        if best_label == 0:
            return 0.0, 0.0, 0.0, 0.0, np.zeros_like(lumen_raw)
        lumen_2d = labeled == best_label

    # 1. Cross-sectional area
    pixel_count = int(np.sum(lumen_2d))
    area_mm2 = float(pixel_count) * (grid_res_mm ** 2)

    # 2. Maximum 2D inscribed diameter via Euclidean Distance Transform
    edt_mm = ndimage.distance_transform_edt(lumen_2d) * grid_res_mm
    max_radius_mm = float(np.max(edt_mm))
    inscribed_diam_mm = 2.0 * max_radius_mm

    # 3. Principal-axis caliper diameters (minor and major axes)
    coords_2d = np.column_stack(np.where(lumen_2d)).astype(np.float64) * grid_res_mm
    if len(coords_2d) >= 4:
        centered = coords_2d - np.mean(coords_2d, axis=0)
        cov = np.cov(centered, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # eigvals sorted ascending -> eigvecs[:, 0] is minor axis, [:, 1] is major axis
        minor_vec = eigvecs[:, 0]
        major_vec = eigvecs[:, 1]
        proj_minor = centered @ minor_vec
        proj_major = centered @ major_vec
        minor_axis_mm = float(np.max(proj_minor) - np.min(proj_minor)) + grid_res_mm
        major_axis_mm = float(np.max(proj_major) - np.min(proj_major)) + grid_res_mm
    else:
        minor_axis_mm = inscribed_diam_mm
        major_axis_mm = inscribed_diam_mm

    return inscribed_diam_mm, minor_axis_mm, major_axis_mm, area_mm2, lumen_2d


# =============================================================================
# Step 4: May-Thurner Crossover Localization & Compression Ratio Calculation
# =============================================================================


def compute_mts_metrics(
    ct_iso: np.ndarray,
    masks: Dict[str, np.ndarray],
    iso_origin: Tuple[float, float, float],
    spacing_mm: float,
    input_source: str,
) -> Tuple[MTSReport, List[CrossSectionSample], np.ndarray, np.ndarray]:
    """
    Performs the core May-Thurner geometric analysis and DVT HU screening.

    Returns:
        report:       Structured `MTSReport` dataclass.
        profile:      List of `CrossSectionSample` objects along the LCIV.
        peak_xsec_2d: 2D binary cross-section at peak compression (for QC plot).
        ref_xsec_2d:  2D binary cross-section at the reference segment (for QC plot).
    """
    lciv_mask = masks["iliac_vena_left"]
    rcia_mask = masks["iliac_artery_right"]

    # Combine L5 and L4 (if available) as the posterior bony compression plane
    spine_mask = masks["vertebrae_L5"].copy()
    if "vertebrae_L4" in masks and np.any(masks["vertebrae_L4"]):
        spine_mask = spine_mask | masks["vertebrae_L4"]

    LOGGER.info("Computing 3D Euclidean distance maps to RCIA and L4/L5 spine ...")
    # Distance transform on inverted binary masks gives distance (mm) to nearest ROI voxel
    dist_to_rcia_mm = ndimage.distance_transform_edt(~rcia_mask) * spacing_mm
    dist_to_spine_mm = ndimage.distance_transform_edt(~spine_mask) * spacing_mm

    # Determine craniocaudal Z span of the L4/L5 vertebral region (padded by +/- 12 mm)
    spine_z = np.where(np.any(spine_mask, axis=(0, 1)))[0]
    pad_vox = int(round(12.0 / spacing_mm))
    spine_z_min = int(spine_z[0]) - pad_vox
    spine_z_max = int(spine_z[-1]) + pad_vox

    LOGGER.info("Extracting primary LCIV 3D centerline and perpendicular cross-sections ...")
    centerline_vox, tangents = extract_primary_vessel_centerline(lciv_mask, spacing_mm)

    # Compute cumulative arc length (mm) starting from superior LCIV origin
    step_dists_mm = np.linalg.norm(np.diff(centerline_vox, axis=0), axis=1) * spacing_mm
    arc_lengths_mm = np.concatenate([[0.0], np.cumsum(step_dists_mm)])

    profile: List[CrossSectionSample] = []
    cross_sections_2d: List[np.ndarray] = []

    shape = ct_iso.shape
    for idx, (pt_vox, tan) in enumerate(zip(centerline_vox, tangents)):
        inscribed_d, minor_d, major_d, area_mm2, lumen_2d = (
            measure_perpendicular_cross_section(
                lciv_mask, pt_vox, tan, spacing_mm
            )
        )

        # Sample distance maps at nearest valid voxel index
        ix = int(np.clip(round(pt_vox[0]), 0, shape[0] - 1))
        iy = int(np.clip(round(pt_vox[1]), 0, shape[1] - 1))
        iz = int(np.clip(round(pt_vox[2]), 0, shape[2] - 1))

        d_rcia = float(dist_to_rcia_mm[ix, iy, iz])
        d_spine = float(dist_to_spine_mm[ix, iy, iz])

        # Anatomical crossover criteria:
        #   - Within craniocaudal window of L4/L5 vertebral bodies
        #   - Close proximity to RCIA anteriorly (<= 10 mm from LCIV centerline)
        #   - Close proximity to vertebral body posteriorly (<= 22 mm from LCIV centerline)
        in_crossover = (
            (spine_z_min <= iz <= spine_z_max)
            and (d_rcia <= 10.0)
            and (d_spine <= 22.0)
            and (inscribed_d > 0.0)
        )

        world_ras = (
            float(iso_origin[0] + pt_vox[0] * spacing_mm),
            float(iso_origin[1] + pt_vox[1] * spacing_mm),
            float(iso_origin[2] + pt_vox[2] * spacing_mm),
        )

        profile.append(
            CrossSectionSample(
                index=idx,
                arc_length_mm=float(arc_lengths_mm[idx]),
                world_coord_ras=world_ras,
                voxel_coord_iso=(float(pt_vox[0]), float(pt_vox[1]), float(pt_vox[2])),
                inscribed_diameter_mm=inscribed_d,
                minor_axis_mm=minor_d,
                major_axis_mm=major_d,
                area_mm2=area_mm2,
                dist_to_rcia_mm=d_rcia,
                dist_to_spine_mm=d_spine,
                in_crossover_zone=in_crossover,
            )
        )
        cross_sections_2d.append(lumen_2d)

    # -------------------------------------------------------------------------
    # Locate Peak Compression Site inside the Anatomical Crossover Zone
    # -------------------------------------------------------------------------
    crossover_candidates = [s for s in profile if s.in_crossover_zone]

    if not crossover_candidates:
        # Adaptive fallback: if artery/spine gap is slightly wider (e.g., severe
        # retroperitoneal fat or variant anatomy), pick the 15 mm segment closest
        # to the RCIA + spine sum within the L4/L5 span.
        LOGGER.warning(
            "Strict crossover threshold yielded 0 points; falling back to minimum "
            "(dist_to_rcia + dist_to_spine) proximity window."
        )
        valid_pts = [s for s in profile if s.inscribed_diameter_mm > 0.0]
        if not valid_pts:
            raise RuntimeError("No valid LCIV cross-sections could be measured.")
        closest_anchor = min(
            valid_pts, key=lambda s: s.dist_to_rcia_mm + s.dist_to_spine_mm
        )
        crossover_candidates = [
            s
            for s in valid_pts
            if abs(s.arc_length_mm - closest_anchor.arc_length_mm) <= 10.0
        ]
        for s in crossover_candidates:
            s.in_crossover_zone = True

    # Point of maximum luminal narrowing within the crossover zone
    peak_sample = min(crossover_candidates, key=lambda s: s.inscribed_diameter_mm)
    peak_xsec_2d = cross_sections_2d[peak_sample.index]

    # -------------------------------------------------------------------------
    # Identify Normal Uncompressed Reference Segment (Caudal LCIV)
    # -------------------------------------------------------------------------
    # Clinical standard: sample the normal distal/caudal LCIV 12–32 mm inferior
    # to the maximum compression site, outside the arterial crossover pinch.
    caudal_ref_samples = [
        s
        for s in profile
        if (not s.in_crossover_zone)
        and (12.0 <= (s.arc_length_mm - peak_sample.arc_length_mm) <= 32.0)
        and (s.inscribed_diameter_mm > 0.0)
    ]

    if len(caudal_ref_samples) >= 3:
        ref_note = (
            f"Ipsilateral caudal LCIV reference (12-32 mm distal to peak compression, "
            f"n={len(caudal_ref_samples)} cross-sections)."
        )
        ref_samples = caudal_ref_samples
    else:
        # Fallback to any uncompressed LCIV segment >= 10 mm away from peak
        fallback_ref = [
            s
            for s in profile
            if (not s.in_crossover_zone)
            and (abs(s.arc_length_mm - peak_sample.arc_length_mm) >= 10.0)
            and (s.inscribed_diameter_mm > 0.0)
        ]
        if not fallback_ref:
            fallback_ref = [s for s in profile if s.inscribed_diameter_mm > 0.0]
        ref_note = (
            f"Fallback ipsilateral LCIV reference (outside crossover pinch, "
            f"n={len(fallback_ref)} cross-sections)."
        )
        ref_samples = fallback_ref

    ref_inscribed_d = float(np.median([s.inscribed_diameter_mm for s in ref_samples]))
    ref_minor_d = float(np.median([s.minor_axis_mm for s in ref_samples]))
    ref_area = float(np.median([s.area_mm2 for s in ref_samples]))

    # Pick representative reference cross-section closest to the median diameter for QC plot
    rep_ref_sample = min(
        ref_samples, key=lambda s: abs(s.inscribed_diameter_mm - ref_inscribed_d)
    )
    ref_xsec_2d = cross_sections_2d[rep_ref_sample.index]

    # -------------------------------------------------------------------------
    # Secondary Reference: Contralateral Right Common Iliac Vein (RCIV)
    # -------------------------------------------------------------------------
    rciv_median_d: Optional[float] = None
    comp_vs_rciv_pct: Optional[float] = None
    if "iliac_vena_right" in masks and np.sum(masks["iliac_vena_right"]) > 50:
        try:
            rciv_pts, rciv_tans = extract_primary_vessel_centerline(
                masks["iliac_vena_right"], spacing_mm
            )
            rciv_diams: List[float] = []
            # Sample middle 60% of RCIV to avoid confluence and distal bifurcation
            n_r = len(rciv_pts)
            for idx in range(int(0.2 * n_r), max(int(0.8 * n_r), int(0.2 * n_r) + 1)):
                d_ins, _, _, _, _ = measure_perpendicular_cross_section(
                    masks["iliac_vena_right"], rciv_pts[idx], rciv_tans[idx], spacing_mm
                )
                if d_ins > 0.0:
                    rciv_diams.append(d_ins)
            if rciv_diams:
                rciv_median_d = float(np.median(rciv_diams))
                comp_vs_rciv_pct = max(
                    0.0, (1.0 - peak_sample.inscribed_diameter_mm / rciv_median_d) * 100.0
                )
        except Exception as exc:
            LOGGER.warning("Contralateral RCIV measurement skipped: %s", exc)

    # -------------------------------------------------------------------------
    # Compute Compression Ratios & Clinical Severity Grade
    # -------------------------------------------------------------------------
    diam_comp_pct = (
        max(0.0, (1.0 - peak_sample.inscribed_diameter_mm / ref_inscribed_d) * 100.0)
        if ref_inscribed_d > 0
        else 0.0
    )
    minor_comp_pct = (
        max(0.0, (1.0 - peak_sample.minor_axis_mm / ref_minor_d) * 100.0)
        if ref_minor_d > 0
        else 0.0
    )
    area_stenosis_pct = (
        max(0.0, (1.0 - peak_sample.area_mm2 / ref_area) * 100.0)
        if ref_area > 0
        else 0.0
    )

    if diam_comp_pct >= 70.0:
        severity = (
            "Severe May-Thurner Compression (>=70% luminal narrowing; high DVT risk)"
        )
    elif diam_comp_pct >= 50.0:
        severity = (
            "Significant May-Thurner Compression (50-69% luminal narrowing; meets "
            "classic >=50% hemodynamic criterion)"
        )
    elif diam_comp_pct >= 25.0:
        severity = "Mild Anatomical Compression (25-49%; often incidental)"
    else:
        severity = "No Significant Iliac Vein Compression (<25%)"

    # -------------------------------------------------------------------------
    # Step 5: Intraluminal HU Attenuation Screening for Iliofemoral DVT
    # -------------------------------------------------------------------------
    dvt_metrics = screen_intraluminal_dvt(ct_iso, masks)

    report = MTSReport(
        input_source=input_source,
        isotropic_spacing_mm=spacing_mm,
        compression_diameter_ratio_pct=round(diam_comp_pct, 2),
        compression_minor_axis_ratio_pct=round(minor_comp_pct, 2),
        area_stenosis_pct=round(area_stenosis_pct, 2),
        min_inscribed_diameter_mm=round(peak_sample.inscribed_diameter_mm, 2),
        reference_inscribed_diameter_mm=round(ref_inscribed_d, 2),
        min_minor_axis_mm=round(peak_sample.minor_axis_mm, 2),
        reference_minor_axis_mm=round(ref_minor_d, 2),
        min_area_mm2=round(peak_sample.area_mm2, 2),
        reference_area_mm2=round(ref_area, 2),
        contralateral_rciv_median_diameter_mm=(
            round(rciv_median_d, 2) if rciv_median_d is not None else None
        ),
        compression_ratio_vs_rciv_pct=(
            round(comp_vs_rciv_pct, 2) if comp_vs_rciv_pct is not None else None
        ),
        peak_compression_voxel_iso=tuple(
            round(v, 2) for v in peak_sample.voxel_coord_iso
        ),
        peak_compression_world_ras=tuple(
            round(v, 2) for v in peak_sample.world_coord_ras
        ),
        peak_dist_to_rcia_mm=round(peak_sample.dist_to_rcia_mm, 2),
        peak_dist_to_spine_mm=round(peak_sample.dist_to_spine_mm, 2),
        reference_segment_note=ref_note,
        clinical_severity_grade=severity,
        dvt_screening=dvt_metrics,
    )

    return report, profile, peak_xsec_2d, ref_xsec_2d


def screen_intraluminal_dvt(
    ct_iso: np.ndarray, masks: Dict[str, np.ndarray]
) -> ThrombusScreeningMetrics:
    """
    Performs an automated Hounsfield Unit (HU) attenuation check inside the
    eroded left iliac vein mask to flag potential intraluminal filling defects
    (deep vein thrombosis).

    Rationale:
        On properly timed CT venography (~150-180 s delay), patent iliac veins
        typically opacify to ~110-180 HU, whereas acute/subacute venous thrombus
        manifests as an intraluminal filling defect (~20-75 HU). Eroding the
        vessel mask by 1 voxel reduces partial-volume averaging with the vessel
        wall and adjacent perivascular fat.
    """

    def _eroded_hu_values(mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if mask is None or not np.any(mask):
            return None
        eroded = ndimage.binary_erosion(mask, iterations=1)
        target = eroded if np.sum(eroded) >= 20 else mask
        vals = ct_iso[target]
        return vals if vals.size > 0 else None

    lciv_hu = _eroded_hu_values(masks.get("iliac_vena_left"))
    rciv_hu = _eroded_hu_values(masks.get("iliac_vena_right"))
    ivc_hu = _eroded_hu_values(masks.get("inferior_vena_cava"))

    lciv_med = float(np.median(lciv_hu)) if lciv_hu is not None else None
    lciv_p10 = float(np.percentile(lciv_hu, 10)) if lciv_hu is not None else None
    rciv_med = float(np.median(rciv_hu)) if rciv_hu is not None else None
    ivc_med = float(np.median(ivc_hu)) if ivc_hu is not None else None

    # Fraction of LCIV lumen voxels falling in the typical thrombus HU window (15-75 HU)
    thrombus_frac: Optional[float] = None
    if lciv_hu is not None:
        thrombus_frac = float(np.mean((lciv_hu >= 15.0) & (lciv_hu <= 75.0)))

    # Establish venous contrast reference from IVC and/or contralateral RCIV
    ref_candidates = [v for v in (ivc_med, rciv_med) if v is not None]
    ref_venous_hu = float(np.max(ref_candidates)) if ref_candidates else None

    hu_ratio: Optional[float] = None
    if lciv_med is not None and ref_venous_hu is not None and ref_venous_hu > 20.0:
        hu_ratio = lciv_med / ref_venous_hu

    # Flag suspected filling defect if venous contrast is adequate (>= 100 HU in
    # reference vein) AND LCIV shows substantial hypoattenuation
    suspected = False
    if ref_venous_hu is not None and ref_venous_hu < 90.0:
        note = (
            f"Suboptimal venous opacification detected (reference vein {ref_venous_hu:.1f} HU "
            "< 90 HU); HU-based DVT screening unreliable (may be non-contrast or arterial phase)."
        )
    elif lciv_med is not None and thrombus_frac is not None:
        if (thrombus_frac >= 0.25) or (
            hu_ratio is not None and hu_ratio < 0.65 and lciv_med < 95.0
        ):
            suspected = True
            note = (
                f"ALERT: Hypoattenuating intraluminal filling defect suspected in LCIV "
                f"({thrombus_frac * 100:.1f}% of lumen within 15-75 HU; LCIV median "
                f"{lciv_med:.1f} HU vs reference {ref_venous_hu or 0:.1f} HU). "
                "Verify directly on CTV for iliofemoral DVT vs. flow-mixing artifact."
            )
        else:
            note = (
                f"No gross LCIV intraluminal filling defect flagged (LCIV median "
                f"{lciv_med:.1f} HU; {thrombus_frac * 100:.1f}% voxels in 15-75 HU window)."
            )
    else:
        note = "Insufficient luminal voxels for HU screening."

    return ThrombusScreeningMetrics(
        lciv_median_hu=round(lciv_med, 1) if lciv_med is not None else None,
        lciv_p10_hu=round(lciv_p10, 1) if lciv_p10 is not None else None,
        lciv_thrombus_window_fraction=(
            round(thrombus_frac, 3) if thrombus_frac is not None else None
        ),
        rciv_median_hu=round(rciv_med, 1) if rciv_med is not None else None,
        ivc_median_hu=round(ivc_med, 1) if ivc_med is not None else None,
        reference_venous_hu=(
            round(ref_venous_hu, 1) if ref_venous_hu is not None else None
        ),
        lciv_to_ref_hu_ratio=round(hu_ratio, 3) if hu_ratio is not None else None,
        suspected_dvt_flag=suspected,
        screening_note=note,
    )


# =============================================================================
# Step 6: Quality-Control Diagnostic Figure
# =============================================================================


def generate_qc_visualization(
    ct_iso: np.ndarray,
    masks: Dict[str, np.ndarray],
    report: MTSReport,
    profile: List[CrossSectionSample],
    peak_xsec_2d: np.ndarray,
    ref_xsec_2d: np.ndarray,
    output_png: Path,
) -> None:
    """
    Renders a 3-panel quality-control PNG for visual verification:
      1. Axial CT slice at peak May-Thurner compression (soft-tissue window
         W:400, L:50) with anatomical overlays and crosshair.
      2. Side-by-side true perpendicular cross-sections (Compressed vs Reference).
      3. Longitudinal craniocaudal profile of LCIV inscribed diameter and area.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        LOGGER.warning("matplotlib not installed; skipping QC figure generation.")
        return

    peak_x, peak_y, peak_z = report.peak_compression_voxel_iso
    iz = int(np.clip(round(peak_z), 0, ct_iso.shape[2] - 1))

    fig = plt.figure(figsize=(16, 5.5), dpi=150, facecolor="#0f172a")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 0.9, 1.3], wspace=0.28)

    # -------------------------------------------------------------------------
    # Panel 1: Axial CT Slice at Peak Compression (Radiological View)
    # -------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    # Transpose (X, Y) -> (Y, X) so X is horizontal; flip X so patient Right is on Left
    ct_slice = np.fliplr(ct_iso[:, :, iz].T)
    ax1.imshow(ct_slice, cmap="gray", vmin=-150, vmax=250, origin="lower")

    overlay_specs = [
        ("vertebrae_L5", (1.0, 0.85, 0.2, 0.35), "L5 Vertebra"),
        ("vertebrae_L4", (1.0, 0.65, 0.1, 0.25), "L4 Vertebra"),
        ("iliac_vena_right", (0.1, 0.85, 0.95, 0.45), "Right Iliac Vein"),
        ("iliac_vena_left", (0.2, 0.45, 1.0, 0.60), "Left Iliac Vein (LCIV)"),
        ("iliac_artery_right", (0.95, 0.2, 0.25, 0.60), "Right Iliac Artery (RCIA)"),
    ]
    legend_handles = []
    for name, rgba, label in overlay_specs:
        if name in masks and np.any(masks[name][:, :, iz]):
            m_slc = np.fliplr(masks[name][:, :, iz].T)
            rgba_img = np.zeros((*m_slc.shape, 4), dtype=np.float32)
            rgba_img[m_slc] = rgba
            ax1.imshow(rgba_img, origin="lower")
            legend_handles.append(Patch(facecolor=rgba[:3], alpha=0.8, label=label))

    # Plot peak compression crosshair (adjusted for radiological L-R flip)
    flipped_x = (ct_iso.shape[0] - 1) - peak_x
    ax1.scatter(
        [flipped_x],
        [peak_y],
        marker="+",
        s=140,
        linewidths=2.0,
        color="#fde047",
        zorder=10,
    )
    # Zoom into pelvic vascular core around peak compression (+/- 45 mm)
    pad = int(round(45.0 / report.isotropic_spacing_mm))
    ax1.set_xlim(max(0, flipped_x - pad), min(ct_iso.shape[0] - 1, flipped_x + pad))
    ax1.set_ylim(max(0, peak_y - pad), min(ct_iso.shape[1] - 1, peak_y + pad))
    ax1.set_title(
        f"Peak Compression Axial Slice (z={iz})\n"
        f"Compression: {report.compression_diameter_ratio_pct:.1f}%",
        color="white",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=7.5,
        facecolor="#1e293b",
        edgecolor="#475569",
        labelcolor="white",
    )
    ax1.axis("off")

    # -------------------------------------------------------------------------
    # Panel 2: True Perpendicular Cross-Sections (Peak vs Reference)
    # -------------------------------------------------------------------------
    sub_gs = gs[0, 1].subgridspec(2, 1, hspace=0.35)
    ax2_top = fig.add_subplot(sub_gs[0, 0])
    ax2_bot = fig.add_subplot(sub_gs[1, 0])

    for ax_sub, mask_2d, title, accent in [
        (
            ax2_top,
            peak_xsec_2d,
            f"Compressed LCIV Cross-Section\n"
            f"D_ins={report.min_inscribed_diameter_mm:.1f} mm | "
            f"Area={report.min_area_mm2:.1f} mm²",
            "#f87171",
        ),
        (
            ax2_bot,
            ref_xsec_2d,
            f"Reference LCIV Cross-Section\n"
            f"D_ins={report.reference_inscribed_diameter_mm:.1f} mm | "
            f"Area={report.reference_area_mm2:.1f} mm²",
            "#38bdf8",
        ),
    ]:
        ax_sub.set_facecolor("#1e293b")
        ax_sub.imshow(mask_2d, cmap="Blues", origin="lower", vmin=0, vmax=1.2)
        ax_sub.set_title(title, color=accent, fontsize=9.5, fontweight="bold")
        ax_sub.set_xticks([])
        ax_sub.set_yticks([])
        for spine in ax_sub.spines.values():
            spine.set_edgecolor(accent)
            spine.set_linewidth(1.5)

    # -------------------------------------------------------------------------
    # Panel 3: Longitudinal Luminal Caliber Profile along LCIV
    # -------------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#1e293b")

    arc = np.array([s.arc_length_mm for s in profile])
    diams = np.array([s.inscribed_diameter_mm for s in profile])
    in_zone = np.array([s.in_crossover_zone for s in profile])

    ax3.plot(arc, diams, color="#38bdf8", linewidth=2.2, label="LCIV Inscribed Diameter")
    if np.any(in_zone):
        z_arcs = arc[in_zone]
        ax3.axvspan(
            float(np.min(z_arcs)),
            float(np.max(z_arcs)),
            color="#ef4444",
            alpha=0.20,
            label="RCIA / Spine Crossover Zone",
        )

    ax3.axhline(
        report.reference_inscribed_diameter_mm,
        color="#4ade80",
        linestyle="--",
        linewidth=1.5,
        label=f"Ref Diameter ({report.reference_inscribed_diameter_mm:.1f} mm)",
    )

    peak_sample = min(
        [s for s in profile if s.in_crossover_zone],
        key=lambda s: s.inscribed_diameter_mm,
    )
    ax3.scatter(
        [peak_sample.arc_length_mm],
        [peak_sample.inscribed_diameter_mm],
        color="#fde047",
        s=90,
        zorder=8,
        label=f"Min Caliber ({peak_sample.inscribed_diameter_mm:.1f} mm)",
    )

    ax3.set_xlabel("Distance along LCIV from Confluence (mm)", color="#cbd5e1", fontsize=9.5)
    ax3.set_ylabel("Inscribed Luminal Diameter (mm)", color="#cbd5e1", fontsize=9.5)
    ax3.set_title(
        f"LCIV Craniocaudal Caliber Profile\n"
        f"DVT HU Alert: {'YES' if report.dvt_screening.suspected_dvt_flag else 'No'} "
        f"(LCIV Med: {report.dvt_screening.lciv_median_hu} HU)",
        color="white",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax3.tick_params(colors="#cbd5e1")
    ax3.grid(True, linestyle=":", alpha=0.25, color="#94a3b8")
    ax3.legend(
        loc="lower right",
        fontsize=8,
        facecolor="#0f172a",
        edgecolor="#475569",
        labelcolor="white",
    )
    for spine in ax3.spines.values():
        spine.set_edgecolor("#475569")

    fig.suptitle(
        f"May-Thurner Syndrome CTV Quantification — {report.clinical_severity_grade}",
        color="white",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    LOGGER.info("Saved QC diagnostic figure to: %s", output_png)


# =============================================================================
# Step 6B: DICOM Export (Color RGB Overlay Series & Standards-Compliant SEG)
# =============================================================================

# Display color (RGB 0..255), blend alpha, and SNOMED CT anatomical metadata
# for each target structure exported into DICOM Overlay / DICOM-SEG objects.
DICOM_ROI_SPECS: List[Tuple[str, str, Tuple[int, int, int], float, str, str]] = [
    ("vertebrae_L5", "L5 Vertebra", (255, 217, 51), 0.30, "37285002", "Lumbar vertebra"),
    ("vertebrae_L4", "L4 Vertebra", (255, 166, 26), 0.25, "37285002", "Lumbar vertebra"),
    ("inferior_vena_cava", "Inferior Vena Cava", (192, 132, 252), 0.35, "64131007", "Inferior vena cava"),
    ("iliac_vena_right", "Right Iliac Vein", (26, 217, 242), 0.45, "244411005", "Iliac vein"),
    ("iliac_vena_left", "Left Iliac Vein (LCIV)", (51, 115, 255), 0.55, "244411005", "Iliac vein"),
    ("iliac_artery_right", "Right Iliac Artery (RCIA)", (242, 51, 64), 0.55, "73634005", "Common iliac artery"),
]


def _rgb_to_dicom_cielab(rgb: Tuple[int, int, int]) -> List[int]:
    """
    Converts an 8-bit sRGB tuple (0..255) to DICOM 16-bit unsigned CIELab
    coordinates [L*, a*, b*] per DICOM PS3.3 C.10.7.1.1 for DICOM-SEG viewers.
    """
    srgb = np.array(rgb, dtype=np.float64) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    # sRGB -> CIE XYZ (D65)
    x = 0.4124564 * lin[0] + 0.3575761 * lin[1] + 0.1804375 * lin[2]
    y = 0.2126729 * lin[0] + 0.7151522 * lin[1] + 0.0721750 * lin[2]
    z = 0.0193339 * lin[0] + 0.1191920 * lin[1] + 0.9503041 * lin[2]

    xyz_ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    t = np.array([x, y, z], dtype=np.float64) / xyz_ref
    delta = 6.0 / 29.0
    f = np.where(t > delta ** 3, np.cbrt(t), t / (3.0 * delta ** 2) + 4.0 / 29.0)

    l_star = 116.0 * f[1] - 16.0
    a_star = 500.0 * (f[0] - f[1])
    b_star = 200.0 * (f[1] - f[2])

    l_u16 = int(np.clip(round(l_star * 65535.0 / 100.0), 0, 65535))
    a_u16 = int(np.clip(round((a_star + 128.0) * 65535.0 / 255.0), 0, 65535))
    b_u16 = int(np.clip(round((b_star + 128.0) * 65535.0 / 255.0), 0, 65535))
    return [l_u16, a_u16, b_u16]


def _align_masks_to_source_dicom(
    seg_dir: Path, dicom_files: List[str]
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Loads the original CT DICOM series via SimpleITK and resamples every NIfTI
    segmentation mask in `seg_dir` onto the exact original DICOM slice grid in
    ITK's native LPS physical space.

    Returns:
        ct_hu_zyx:         (N_slices, Rows, Cols) float32 CT volume in HU.
        aligned_masks_zyx: Dict mapping ROI name -> (N_slices, Rows, Cols) bool
                           mask aligned 1-to-1 with `dicom_files`.
    """
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(dicom_files)
    orig_ct_sitk = reader.Execute()
    ct_hu_zyx = sitk.GetArrayFromImage(orig_ct_sitk).astype(np.float32)

    aligned_masks: Dict[str, np.ndarray] = {}
    for roi, *_ in DICOM_ROI_SPECS:
        mask_path = seg_dir / f"{roi}.nii.gz"
        if not mask_path.exists():
            alt = seg_dir / f"{roi}.nii"
            if alt.exists():
                mask_path = alt
            else:
                continue

        # Reading both DICOM and NIfTI natively with SimpleITK guarantees exact
        # physical LPS alignment (even for 1.5 mm VISTA-3D or oblique CTs).
        raw_mask_sitk = sitk.ReadImage(str(mask_path))
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(orig_ct_sitk)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
        resampler.SetOutputPixelType(sitk.sitkUInt8)
        aligned_sitk = resampler.Execute(raw_mask_sitk)
        arr_zyx = sitk.GetArrayFromImage(aligned_sitk) > 0
        if np.any(arr_zyx):
            aligned_masks[roi] = arr_zyx

    return ct_hu_zyx, aligned_masks


def _save_pydicom_dataset(ds: Any, out_path: Path) -> None:
    """Saves a pydicom Dataset compatibly across both pydicom 2.x and 3.x."""
    save_params = inspect.signature(ds.save_as).parameters
    if "enforce_file_format" in save_params:
        ds.save_as(str(out_path), enforce_file_format=True)
    else:
        ds.save_as(str(out_path), write_like_original=False)


def export_dicom_rgb_overlay_series(
    dicom_files: List[str],
    seg_dir: Path,
    output_series_dir: Path,
    backend_label: str = "AI",
    window_center: float = 50.0,
    window_width: float = 400.0,
    all_slices: bool = False,
    pad_slices: int = 20,
    aligned_cache: Optional[Tuple[np.ndarray, Dict[str, np.ndarray]]] = None,
) -> Path:
    """
    Exports a color-blended RGB Secondary Capture DICOM series preserving the
    source patient's StudyInstanceUID, FrameOfReferenceUID, and exact 3D slice
    coordinates (`ImagePositionPatient`, `ImageOrientationPatient`,
    `PixelSpacing`) so it opens natively in Horos, OsiriX, RadiAnt, 3D Slicer,
    or hospital PACS alongside the original CT with synchronized scrolling.
    """
    try:
        import pydicom
        from pydicom.dataset import FileMetaDataset
        from pydicom.uid import (
            ExplicitVRLittleEndian,
            SecondaryCaptureImageStorage,
            generate_uid,
        )
    except ImportError as exc:
        raise ImportError(
            "`pydicom` is required for `--export-dicom-overlay`. Install with:\n"
            "  pip install pydicom"
        ) from exc

    ct_hu_zyx, aligned_masks = (
        aligned_cache
        if aligned_cache is not None
        else _align_masks_to_source_dicom(seg_dir, dicom_files)
    )
    if not aligned_masks:
        raise ValueError(f"No non-empty ROI masks found in {seg_dir} to export as DICOM.")

    n_slices = len(dicom_files)
    if all_slices:
        z_start, z_end = 0, n_slices - 1
    else:
        union_z = np.zeros(n_slices, dtype=bool)
        for arr in aligned_masks.values():
            union_z |= np.any(arr, axis=(1, 2))
        active_z = np.where(union_z)[0]
        z_start = max(0, int(active_z[0]) - pad_slices)
        z_end = min(n_slices - 1, int(active_z[-1]) + pad_slices)

    output_series_dir.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()
    hu_min = window_center - window_width / 2.0
    hu_max = window_center + window_width / 2.0

    # Grayscale CT tags that must be removed when converting to 8-bit RGB
    tags_to_remove = (
        "RescaleIntercept",
        "RescaleSlope",
        "RescaleType",
        "WindowCenter",
        "WindowWidth",
        "WindowCenterWidthExplanation",
        "PixelPaddingValue",
        "SmallestImagePixelValue",
        "LargestImagePixelValue",
        "PixelData",
    )

    LOGGER.info(
        "Exporting color RGB DICOM overlay series (slices %d..%d of %d) to %s ...",
        z_start,
        z_end,
        n_slices,
        output_series_dir,
    )

    for out_idx, z in enumerate(range(z_start, z_end + 1), start=1):
        # Soft-tissue windowing -> 8-bit RGB base image
        gray = np.clip((ct_hu_zyx[z] - hu_min) / (hu_max - hu_min), 0.0, 1.0) * 255.0
        rgb_f = np.repeat(gray[:, :, np.newaxis], 3, axis=2)

        # Alpha-blend masks + crisp 1-px contour outlines in anatomical draw order
        for roi, _, color_rgb, alpha, _, _ in DICOM_ROI_SPECS:
            mask_vol = aligned_masks.get(roi)
            if mask_vol is None:
                continue
            m2d = mask_vol[z]
            if not np.any(m2d):
                continue
            col = np.array(color_rgb, dtype=np.float32)
            rgb_f[m2d] = (1.0 - alpha) * rgb_f[m2d] + alpha * col
            outline = m2d ^ ndimage.binary_erosion(m2d, iterations=1)
            rgb_f[outline] = col

        rgb_u8 = np.clip(rgb_f, 0, 255).astype(np.uint8)

        # Clone source DICOM header without decoding compressed pixel data
        ds = pydicom.dcmread(dicom_files[z], stop_before_pixels=True)
        for tag_name in tags_to_remove:
            if tag_name in ds:
                delattr(ds, tag_name)

        orig_desc = str(getattr(ds, "SeriesDescription", "CTV")).strip()
        new_sop_uid = generate_uid()

        ds.SOPClassUID = SecondaryCaptureImageStorage
        ds.SOPInstanceUID = new_sop_uid
        ds.SeriesInstanceUID = series_uid
        ds.SeriesNumber = 950
        ds.SeriesDescription = f"MTS Overlay ({backend_label}) {orig_desc}"[:64]
        ds.InstanceNumber = out_idx
        ds.ImageType = ["DERIVED", "SECONDARY", "OTHER"]

        ds.Rows, ds.Columns = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
        ds.SamplesPerPixel = 3
        ds.PhotometricInterpretation = "RGB"
        ds.PlanarConfiguration = 0
        ds.BitsAllocated = 8
        ds.BitsStored = 8
        ds.HighBit = 7
        ds.PixelRepresentation = 0
        ds.PixelData = rgb_u8.tobytes()

        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        file_meta.MediaStorageSOPInstanceUID = new_sop_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID
        ds.file_meta = file_meta

        _save_pydicom_dataset(ds, output_series_dir / f"overlay_{out_idx:04d}.dcm")

    LOGGER.info(
        "Saved %d color RGB overlay DICOM slices to: %s",
        z_end - z_start + 1,
        output_series_dir,
    )
    return output_series_dir


def export_dicom_seg(
    dicom_files: List[str],
    seg_dir: Path,
    output_seg_path: Path,
    backend_label: str = "AI",
    aligned_cache: Optional[Tuple[np.ndarray, Dict[str, np.ndarray]]] = None,
) -> Path:
    """
    Exports all segmented MTS/DVT anatomical masks into a single standards-
    compliant DICOM-SEG object (`mts_segmentation_seg.dcm`) referencing the
    original CT DICOM series (for 3D Slicer, OHIF, and DICOM-SEG PACS viewers).
    """
    try:
        import highdicom as hd
        import pydicom
        from pydicom.sr.codedict import codes
    except ImportError as exc:
        raise ImportError(
            "`highdicom` and `pydicom` are required for `--export-dicom-seg`. "
            "Install with:\n  pip install pydicom highdicom"
        ) from exc

    _, aligned_masks = (
        aligned_cache
        if aligned_cache is not None
        else _align_masks_to_source_dicom(seg_dir, dicom_files)
    )
    if not aligned_masks:
        raise ValueError(f"No non-empty ROI masks found in {seg_dir} for DICOM-SEG.")

    LOGGER.info(
        "Encoding DICOM-SEG (%d ROIs across %d source slices) to %s ...",
        len(aligned_masks),
        len(dicom_files),
        output_seg_path,
    )

    source_datasets = [
        pydicom.dcmread(f, stop_before_pixels=True) for f in dicom_files
    ]

    try:
        ai_family = codes.cid7162.ArtificialIntelligence
    except Exception:
        ai_family = hd.sr.CodedConcept("123110", "DCM", "Artificial Intelligence")

    algo_id = hd.AlgorithmIdentificationSequence(
        name=f"MTSPipeline-{backend_label}",
        version="1.0",
        family=ai_family,
    )
    anat_category = hd.sr.CodedConcept(
        value="123037004",
        scheme_designator="SCT",
        meaning="Anatomical Structure",
    )

    segment_descriptions = []
    seg_channels: List[np.ndarray] = []
    seg_num = 1
    for roi, label_text, color_rgb, _, sct_code, sct_meaning in DICOM_ROI_SPECS:
        arr = aligned_masks.get(roi)
        if arr is None or not np.any(arr):
            continue
        seg_desc = hd.seg.SegmentDescription(
            segment_number=seg_num,
            segment_label=label_text,
            segmented_property_category=anat_category,
            segmented_property_type=hd.sr.CodedConcept(
                value=sct_code,
                scheme_designator="SCT",
                meaning=sct_meaning,
            ),
            algorithm_type=hd.seg.SegmentAlgorithmTypeValues.AUTOMATIC,
            algorithm_identification=algo_id,
            tracking_id=f"mts_{roi}",
            tracking_uid=hd.UID(),
        )
        # Attach recommended DICOM CIELab display color for viewers like 3D Slicer / OHIF
        try:
            seg_desc.RecommendedDisplayCIELabValue = _rgb_to_dicom_cielab(color_rgb)
        except Exception:
            pass
        segment_descriptions.append(seg_desc)
        seg_channels.append(arr.astype(bool))
        seg_num += 1

    pixel_array = (
        seg_channels[0]
        if len(seg_channels) == 1
        else np.stack(seg_channels, axis=-1)
    )

    seg_kwargs: Dict[str, Any] = {
        "source_images": source_datasets,
        "pixel_array": pixel_array,
        "segmentation_type": hd.seg.SegmentationTypeValues.BINARY,
        "segment_descriptions": segment_descriptions,
        "series_instance_uid": hd.UID(),
        "series_number": 951,
        "sop_instance_uid": hd.UID(),
        "instance_number": 1,
        "manufacturer": "MTSPipeline",
        "manufacturer_model_name": backend_label,
        "software_versions": "1.0",
        "device_serial_number": "0001",
        "series_description": f"MTS AI SEG ({backend_label})"[:64],
    }
    if "omit_empty_frames" in inspect.signature(hd.seg.Segmentation.__init__).parameters:
        seg_kwargs["omit_empty_frames"] = True

    seg_ds = hd.seg.Segmentation(**seg_kwargs)
    output_seg_path.parent.mkdir(parents=True, exist_ok=True)
    seg_ds.save_as(str(output_seg_path))
    LOGGER.info("Saved DICOM-SEG object to: %s", output_seg_path)
    return output_seg_path


def _run_dicom_exports_if_requested(
    dicom_files: Optional[List[str]],
    seg_dir: Path,
    output_dir: Path,
    backend_label: str,
    export_overlay: bool,
    export_seg: bool,
    overlay_all_slices: bool = False,
) -> None:
    """Runs requested DICOM-Overlay and/or DICOM-SEG exports sharing one alignment pass."""
    if not (export_overlay or export_seg):
        return
    if not dicom_files:
        LOGGER.warning(
            "DICOM export requested, but source input is not a DICOM series; skipping DICOM export."
        )
        return

    # Align NIfTI masks to original CT DICOM grid once and share across both exporters
    aligned_cache = _align_masks_to_source_dicom(seg_dir, dicom_files)
    if export_overlay:
        export_dicom_rgb_overlay_series(
            dicom_files=dicom_files,
            seg_dir=seg_dir,
            output_series_dir=output_dir / "dicom_overlay_series",
            backend_label=backend_label,
            all_slices=overlay_all_slices,
            aligned_cache=aligned_cache,
        )
    if export_seg:
        export_dicom_seg(
            dicom_files=dicom_files,
            seg_dir=seg_dir,
            output_seg_path=output_dir / "mts_segmentation_seg.dcm",
            backend_label=backend_label,
            aligned_cache=aligned_cache,
        )


# =============================================================================
# Synthetic Phantom Generator (For End-to-End Verification without GPU/DICOMs)
# =============================================================================


def create_synthetic_mts_phantom(
    demo_dir: Path,
    target_compression_pct: float = 68.0,
    include_thrombus: bool = True,
) -> Tuple[Path, Path]:
    """
    Generates an anatomically plausible 3D synthetic CT venography NIfTI volume
    and matching TotalSegmentator-format masks exhibiting May-Thurner Syndrome
    (LCIV compressed between RCIA and L5) plus optional distal LCIV thrombus.

    This allows immediate end-to-end validation of all resampling, centerline,
    cross-sectional geometry, DVT HU screening, and QC visualization code.
    """
    LOGGER.info(
        "Generating synthetic 3D May-Thurner CTV phantom (target compression ~%.0f%%) ...",
        target_compression_pct,
    )
    demo_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = demo_dir / "synthetic_segmentations"
    seg_dir.mkdir(parents=True, exist_ok=True)

    # Isotropic 1.0 mm grid (X: Left->Right, Y: Post->Ant, Z: Inf->Sup)
    shape = (160, 160, 140)
    rng = np.random.default_rng(42)
    ct = rng.normal(loc=42.0, scale=10.0, size=shape).astype(np.float32)

    xx, yy, zz = np.indices(shape, dtype=np.float32)

    # 1. Vertebrae L5 (z: 55..94) and L4 (z: 97..132)
    l5_mask = (((xx - 80.0) / 21.0) ** 2 + ((yy - 60.0) / 17.0) ** 2 <= 1.0) & (
        (zz >= 55) & (zz <= 94)
    )
    l4_mask = (((xx - 80.0) / 20.0) ** 2 + ((yy - 60.0) / 16.5) ** 2 <= 1.0) & (
        (zz >= 97) & (zz <= 132)
    )

    # 2. IVC (superior confluence right of midline: x=89, y=85, z: 92..135)
    ivc_mask = (((xx - 89.0) ** 2 + (yy - 85.0) ** 2) <= 10.5 ** 2) & (
        (zz >= 92) & (zz <= 135)
    )

    # 3. Right Common Iliac Vein (RCIV): courses from (89, 85, 94) -> (116, 80, 15)
    t_r = np.clip((94.0 - zz) / (94.0 - 15.0), 0.0, 1.0)
    rciv_cx = 89.0 + 27.0 * t_r
    rciv_cy = 85.0 - 5.0 * t_r
    rciv_mask = (((xx - rciv_cx) ** 2 + (yy - rciv_cy) ** 2) <= 6.8 ** 2) & (
        (zz >= 15) & (zz <= 94)
    )

    # 4. Left Common Iliac Vein (LCIV): courses from (89, 85, 94) -> (46, 78, 15)
    #    Passes directly anterior to L5 around z=78..85 where RCIA compresses it.
    t_l = np.clip((94.0 - zz) / (94.0 - 15.0), 0.0, 1.0)
    lciv_cx = 89.0 - 43.0 * t_l
    lciv_cy = 85.0 - 7.0 * t_l

    # Apply realistic Gaussian anteroposterior flattening at z_pinch = 80
    z_pinch = 80.0
    pinch_profile = np.exp(-0.5 * ((zz - z_pinch) / 5.5) ** 2)
    base_r = 7.0
    min_ap_r = base_r * (1.0 - target_compression_pct / 100.0)
    ap_r = base_r - (base_r - min_ap_r) * pinch_profile
    # Ribbon-like lateral widening during compression
    lat_r = base_r + 2.5 * pinch_profile
    # Posterior displacement toward the L5 anterior cortex at pinch site
    lciv_cy_pinched = lciv_cy - 3.5 * pinch_profile

    lciv_mask = (
        (((xx - lciv_cx) / lat_r) ** 2 + ((yy - lciv_cy_pinched) / ap_r) ** 2) <= 1.0
    ) & ((zz >= 15) & (zz <= 94))

    # 5. Right Common Iliac Artery (RCIA): originates at aorta (x=76, y=91, z=102),
    #    crosses tightly anterior to LCIV at z=80 (x~81, y~88), descends to (112, 87, 15)
    t_a = np.clip((102.0 - zz) / (102.0 - 15.0), 0.0, 1.0)
    rcia_cx = 76.0 + 36.0 * t_a
    rcia_cy = 91.0 - 4.0 * t_a
    rcia_mask = (((xx - rcia_cx) ** 2 + (yy - rcia_cy) ** 2) <= 5.2 ** 2) & (
        (zz >= 15) & (zz <= 102)
    )
    # Ensure non-overlapping masks (artery indents vein anteriorly)
    lciv_mask = lciv_mask & (~rcia_mask) & (~l5_mask)

    # Assign realistic CTV Hounsfield Units (HU)
    ct[l5_mask | l4_mask] = rng.normal(420.0, 35.0, size=int(np.sum(l5_mask | l4_mask)))
    ct[ivc_mask] = rng.normal(165.0, 12.0, size=int(np.sum(ivc_mask)))
    ct[rciv_mask] = rng.normal(160.0, 12.0, size=int(np.sum(rciv_mask)))
    ct[lciv_mask] = rng.normal(158.0, 12.0, size=int(np.sum(lciv_mask)))
    ct[rcia_mask] = rng.normal(245.0, 15.0, size=int(np.sum(rcia_mask)))

    # Optional acute iliofemoral thrombus (hypoattenuating ~45 HU) caudal to compression
    if include_thrombus:
        thrombus_zone = lciv_mask & (zz >= 35) & (zz <= 72)
        ct[thrombus_zone] = rng.normal(48.0, 9.0, size=int(np.sum(thrombus_zone)))

    # Save canonical RAS+ NIfTI volume and individual mask files
    affine = np.eye(4, dtype=np.float64)
    affine[:3, 3] = [-80.0, -80.0, -70.0]

    ct_path = demo_dir / "synthetic_ctv.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), str(ct_path))

    roi_arrays = {
        "iliac_vena_left": lciv_mask,
        "iliac_vena_right": rciv_mask,
        "iliac_artery_right": rcia_mask,
        "inferior_vena_cava": ivc_mask,
        "vertebrae_L5": l5_mask,
        "vertebrae_L4": l4_mask,
    }
    for name, arr in roi_arrays.items():
        nib.save(
            nib.Nifti1Image(arr.astype(np.uint8), affine),
            str(seg_dir / f"{name}.nii.gz"),
        )

    LOGGER.info("Synthetic CTV written to: %s", ct_path)
    return ct_path, seg_dir


def create_synthetic_batch_cohort(
    demo_root: Path, n_patients: int = 3
) -> Tuple[Path, Path]:
    """
    Creates a synthetic multi-patient folder structure (`patients/Patient_XXX`
    and `segmentations/Patient_XXX`) with varying May-Thurner severities and
    thrombus states to verify end-to-end batch processing and CSV aggregation.
    """
    patients_root = demo_root / "patients"
    segs_root = demo_root / "segmentations"
    patients_root.mkdir(parents=True, exist_ok=True)
    segs_root.mkdir(parents=True, exist_ok=True)

    # Cycle through clinically representative MTS & DVT phenotypes
    scenarios = [
        (22.0, False),  # Mild / normal variant, patent LCIV
        (58.0, False),  # Significant MTS (>=50%), patent LCIV
        (74.0, True),   # Severe MTS (>=70%) + acute iliofemoral DVT
        (40.0, False),  # Moderate incidental narrowing
        (68.0, True),   # Significant MTS + DVT
    ]

    for idx in range(1, n_patients + 1):
        pid = f"Patient_{idx:03d}"
        comp_pct, has_dvt = scenarios[(idx - 1) % len(scenarios)]
        tmp_dir = demo_root / "_tmp" / pid
        ct_src, seg_src = create_synthetic_mts_phantom(
            tmp_dir, target_compression_pct=comp_pct, include_thrombus=has_dvt
        )

        # Place CT in a nested study folder to simulate a full patient scan folder
        pt_scan_dir = patients_root / pid / "CT_Venogram_Pelvis"
        pt_scan_dir.mkdir(parents=True, exist_ok=True)
        ct_dst = pt_scan_dir / f"{pid}_CTV.nii.gz"
        ct_src.replace(ct_dst)

        pt_seg_dir = segs_root / pid
        pt_seg_dir.mkdir(parents=True, exist_ok=True)
        for mask_file in seg_src.glob("*.nii.gz"):
            mask_file.replace(pt_seg_dir / mask_file.name)

    LOGGER.info(
        "Created synthetic batch cohort of %d patients under %s",
        n_patients,
        patients_root,
    )
    return patients_root, segs_root


# =============================================================================
# Step 7: Multi-Patient Batch Processing & Cohort CSV Aggregation
# =============================================================================

BATCH_CSV_COLUMNS: List[str] = [
    "patient_id",
    "status",
    "segmentation_backend",
    "input_path",
    "series_description",
    "num_slices",
    "slice_thickness_mm",
    "clinical_severity_grade",
    "compression_diameter_ratio_pct",
    "compression_minor_axis_ratio_pct",
    "area_stenosis_pct",
    "min_inscribed_diameter_mm",
    "reference_inscribed_diameter_mm",
    "min_minor_axis_mm",
    "reference_minor_axis_mm",
    "min_area_mm2",
    "reference_area_mm2",
    "contralateral_rciv_median_diameter_mm",
    "compression_ratio_vs_rciv_pct",
    "peak_dist_to_rcia_mm",
    "peak_dist_to_spine_mm",
    "peak_world_ras_x",
    "peak_world_ras_y",
    "peak_world_ras_z",
    "suspected_dvt_flag",
    "lciv_median_hu",
    "lciv_p10_hu",
    "lciv_thrombus_window_fraction",
    "rciv_median_hu",
    "ivc_median_hu",
    "reference_venous_hu",
    "lciv_to_ref_hu_ratio",
    "dvt_screening_note",
    "processing_time_sec",
    "report_json_path",
    "qc_plot_path",
    "error_message",
]


def flatten_report_to_csv_row(
    patient_id: str,
    status: str,
    input_path: str,
    report_dict: Optional[Dict[str, Any]] = None,
    processing_time_sec: float = 0.0,
    report_json_path: Optional[Path] = None,
    qc_plot_path: Optional[Path] = None,
    error_message: str = "",
) -> Dict[str, Any]:
    """Flattens a nested `MTSReport` dictionary into a single analysis-ready CSV row."""
    row: Dict[str, Any] = {col: "" for col in BATCH_CSV_COLUMNS}
    row.update(
        {
            "patient_id": patient_id,
            "status": status,
            "input_path": input_path,
            "processing_time_sec": round(processing_time_sec, 2),
            "report_json_path": str(report_json_path) if report_json_path else "",
            "qc_plot_path": (
                str(qc_plot_path)
                if qc_plot_path is not None and qc_plot_path.exists()
                else ""
            ),
            "error_message": error_message,
        }
    )

    if report_dict is None:
        return row

    dvt = report_dict.get("dvt_screening") or {}
    world = report_dict.get("peak_compression_world_ras") or [None, None, None]

    row.update(
        {
            "segmentation_backend": report_dict.get("segmentation_backend") or "",
            "series_description": report_dict.get("series_description") or "",
            "num_slices": (
                ""
                if report_dict.get("num_slices") is None
                else report_dict.get("num_slices")
            ),
            "slice_thickness_mm": report_dict.get("slice_thickness_mm") or "",
            "clinical_severity_grade": report_dict.get("clinical_severity_grade", ""),
            "compression_diameter_ratio_pct": report_dict.get(
                "compression_diameter_ratio_pct", ""
            ),
            "compression_minor_axis_ratio_pct": report_dict.get(
                "compression_minor_axis_ratio_pct", ""
            ),
            "area_stenosis_pct": report_dict.get("area_stenosis_pct", ""),
            "min_inscribed_diameter_mm": report_dict.get(
                "min_inscribed_diameter_mm", ""
            ),
            "reference_inscribed_diameter_mm": report_dict.get(
                "reference_inscribed_diameter_mm", ""
            ),
            "min_minor_axis_mm": report_dict.get("min_minor_axis_mm", ""),
            "reference_minor_axis_mm": report_dict.get("reference_minor_axis_mm", ""),
            "min_area_mm2": report_dict.get("min_area_mm2", ""),
            "reference_area_mm2": report_dict.get("reference_area_mm2", ""),
            "contralateral_rciv_median_diameter_mm": (
                ""
                if report_dict.get("contralateral_rciv_median_diameter_mm") is None
                else report_dict.get("contralateral_rciv_median_diameter_mm")
            ),
            "compression_ratio_vs_rciv_pct": (
                ""
                if report_dict.get("compression_ratio_vs_rciv_pct") is None
                else report_dict.get("compression_ratio_vs_rciv_pct")
            ),
            "peak_dist_to_rcia_mm": report_dict.get("peak_dist_to_rcia_mm", ""),
            "peak_dist_to_spine_mm": report_dict.get("peak_dist_to_spine_mm", ""),
            "peak_world_ras_x": world[0] if len(world) == 3 and world[0] is not None else "",
            "peak_world_ras_y": world[1] if len(world) == 3 and world[1] is not None else "",
            "peak_world_ras_z": world[2] if len(world) == 3 and world[2] is not None else "",
            "suspected_dvt_flag": dvt.get("suspected_dvt_flag", ""),
            "lciv_median_hu": "" if dvt.get("lciv_median_hu") is None else dvt.get("lciv_median_hu"),
            "lciv_p10_hu": "" if dvt.get("lciv_p10_hu") is None else dvt.get("lciv_p10_hu"),
            "lciv_thrombus_window_fraction": (
                ""
                if dvt.get("lciv_thrombus_window_fraction") is None
                else dvt.get("lciv_thrombus_window_fraction")
            ),
            "rciv_median_hu": "" if dvt.get("rciv_median_hu") is None else dvt.get("rciv_median_hu"),
            "ivc_median_hu": "" if dvt.get("ivc_median_hu") is None else dvt.get("ivc_median_hu"),
            "reference_venous_hu": (
                "" if dvt.get("reference_venous_hu") is None else dvt.get("reference_venous_hu")
            ),
            "lciv_to_ref_hu_ratio": (
                "" if dvt.get("lciv_to_ref_hu_ratio") is None else dvt.get("lciv_to_ref_hu_ratio")
            ),
            "dvt_screening_note": dvt.get("screening_note", ""),
        }
    )
    return row


def write_batch_outputs(
    rows: List[Dict[str, Any]], output_dir: Path
) -> Tuple[Path, Path]:
    """Writes/checkpoints cohort results to both CSV and JSON files."""
    sorted_rows = sorted(rows, key=lambda r: r["patient_id"])
    csv_path = output_dir / "cohort_mts_summary.csv"
    json_path = output_dir / "cohort_mts_summary.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=BATCH_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(sorted_rows)

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(sorted_rows, fh, indent=2)

    return csv_path, json_path


def discover_patient_cases(
    batch_dir: Path, output_dir: Path
) -> List[Tuple[str, Path]]:
    """
    Discovers all patient scan folders or top-level NIfTI volumes inside
    `batch_dir`, skipping hidden entries and `output_dir`.
    """
    batch_dir = batch_dir.expanduser().resolve()
    output_resolved = output_dir.expanduser().resolve()
    if not batch_dir.is_dir():
        raise NotADirectoryError(f"Batch directory does not exist: {batch_dir}")

    cases: List[Tuple[str, Path]] = []
    for entry in sorted(batch_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith(".") or entry.name == "__MACOSX":
            continue
        if entry.resolve() == output_resolved:
            continue

        if entry.is_dir():
            cases.append((entry.name, entry))
        elif entry.is_file() and (
            entry.name.endswith(".nii.gz") or entry.name.endswith(".nii")
        ):
            pid = (
                entry.name[:-7]
                if entry.name.endswith(".nii.gz")
                else entry.name[:-4]
            )
            cases.append((pid, entry))

    if not cases:
        raise FileNotFoundError(
            f"No patient folders or NIfTI files found in batch directory: {batch_dir}"
        )
    return cases


def _process_single_patient_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    Top-level worker function (pickle-safe for multiprocessing) that executes
    one patient end-to-end with resume support and full exception isolation.
    """
    patient_id: str = task["patient_id"]
    patient_input = Path(task["input_path"])
    patient_out = Path(task["patient_output_dir"])
    seg_dir = Path(task["seg_dir"]) if task["seg_dir"] else None
    overwrite: bool = task["overwrite"]

    report_json = patient_out / "mts_report.json"
    qc_png = patient_out / "mts_qc_report.png"

    # Resume shortcut: reuse existing completed report unless --overwrite is set
    if report_json.exists() and not overwrite:
        try:
            with open(report_json, "r", encoding="utf-8") as fh:
                existing_dict = json.load(fh)
            LOGGER.info(
                "[%s] Resumed existing report from %s", patient_id, report_json
            )

            # Fast post-export: if DICOM exports were requested on an already-
            # completed scan, generate them from existing NIfTI masks without
            # re-running TotalSegmentator or VISTA-3D.
            need_overlay = bool(task.get("export_dicom_overlay")) and not (
                (patient_out / "dicom_overlay_series").is_dir()
                and any((patient_out / "dicom_overlay_series").glob("*.dcm"))
            )
            need_seg = bool(task.get("export_dicom_seg")) and not (
                patient_out / "mts_segmentation_seg.dcm"
            ).exists()
            if (need_overlay or need_seg) and patient_input.is_dir():
                existing_seg_dir = seg_dir
                if existing_seg_dir is None:
                    preferred = (
                        patient_out / "segmentations_vista3d"
                        if task["backend"] == "vista3d"
                        else patient_out / "segmentations"
                    )
                    fallback = (
                        patient_out / "segmentations"
                        if task["backend"] == "vista3d"
                        else patient_out / "segmentations_vista3d"
                    )
                    existing_seg_dir = preferred if preferred.is_dir() else (
                        fallback if fallback.is_dir() else None
                    )
                if existing_seg_dir is not None:
                    best_dcm = find_best_dicom_series_recursive(
                        patient_input,
                        series_filter=task["series_filter"],
                        min_slices=task["min_slices"],
                        strict_series_filter=task["strict_series_filter"],
                        allow_non_pelvic=task["allow_non_pelvic"],
                    )
                    if best_dcm is not None:
                        _run_dicom_exports_if_requested(
                            dicom_files=list(best_dcm["files"]),
                            seg_dir=existing_seg_dir,
                            output_dir=patient_out,
                            backend_label=str(
                                existing_dict.get("segmentation_backend") or task["backend"]
                            ),
                            export_overlay=need_overlay,
                            export_seg=need_seg,
                            overlay_all_slices=bool(task.get("dicom_overlay_all_slices")),
                        )

            return flatten_report_to_csv_row(
                patient_id=patient_id,
                status="RESUMED",
                input_path=str(patient_input),
                report_dict=existing_dict,
                processing_time_sec=0.0,
                report_json_path=report_json,
                qc_plot_path=qc_png,
            )
        except Exception as exc:
            LOGGER.warning(
                "[%s] Existing report unreadable (%s); re-processing.",
                patient_id,
                exc,
            )

    t0 = time.perf_counter()
    scan_meta_capture: Dict[str, Any] = {}
    try:
        report = run_pipeline(
            input_path=patient_input,
            output_dir=patient_out,
            seg_dir=seg_dir,
            iso_spacing_mm=task["iso_spacing_mm"],
            fast_mode=task["fast_mode"],
            device=task["device"],
            backend=task["backend"],
            vista3d_bundle_dir=Path(task["vista3d_bundle_dir"]) if task["vista3d_bundle_dir"] else None,
            vista3d_overlap=task["vista3d_overlap"],
            vista3d_roi_size=task["vista3d_roi_size"],
            skip_qc_plot=task["skip_qc_plot"],
            demo_synthetic=False,
            patient_id=patient_id,
            series_filter=task["series_filter"],
            min_slices=task["min_slices"],
            strict_series_filter=task["strict_series_filter"],
            allow_non_pelvic=task["allow_non_pelvic"],
            cleanup_converted=task["cleanup_converted"],
            export_dicom_overlay=bool(task.get("export_dicom_overlay")),
            export_dicom_seg=bool(task.get("export_dicom_seg")),
            dicom_overlay_all_slices=bool(task.get("dicom_overlay_all_slices")),
            quiet_summary=True,
            scan_meta_out=scan_meta_capture,
        )
        elapsed = time.perf_counter() - t0
        return flatten_report_to_csv_row(
            patient_id=patient_id,
            status="SUCCESS",
            input_path=str(patient_input),
            report_dict=asdict(report),
            processing_time_sec=elapsed,
            report_json_path=report_json,
            qc_plot_path=qc_png,
        )
    except NonPelvicStudyError as exc:
        elapsed = time.perf_counter() - t0
        LOGGER.warning("[%s] SKIPPED (non-pelvic study) in %.1fs: %s", patient_id, elapsed, exc)
        return flatten_report_to_csv_row(
            patient_id=patient_id,
            status="SKIPPED_NON_PELVIC",
            input_path=str(patient_input),
            report_dict=None,
            processing_time_sec=elapsed,
            error_message=str(exc),
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        err_msg = f"{type(exc).__name__}: {exc}"
        LOGGER.error("[%s] FAILED after %.1fs: %s", patient_id, elapsed, err_msg)
        failed_row = flatten_report_to_csv_row(
            patient_id=patient_id,
            status="FAILED",
            input_path=str(patient_input),
            report_dict=None,
            processing_time_sec=elapsed,
            error_message=err_msg,
        )
        failed_row["series_description"] = scan_meta_capture.get("series_description") or ""
        failed_row["num_slices"] = (
            ""
            if scan_meta_capture.get("num_slices") is None
            else scan_meta_capture.get("num_slices")
        )
        failed_row["slice_thickness_mm"] = scan_meta_capture.get("slice_thickness_mm") or ""
        return failed_row


def run_batch_pipeline(
    batch_dir: Path,
    output_dir: Path,
    seg_root: Optional[Path] = None,
    iso_spacing_mm: float = 1.0,
    fast_mode: bool = False,
    device: str = "auto",
    backend: str = "totalsegmentator",
    vista3d_bundle_dir: Optional[Path] = None,
    vista3d_overlap: float = 0.25,
    vista3d_roi_size: int = 128,
    skip_qc_plot: bool = False,
    series_filter: Optional[str] = None,
    min_slices: int = 20,
    strict_series_filter: bool = False,
    allow_non_pelvic: bool = False,
    workers: int = 1,
    overwrite: bool = False,
    cleanup_converted: bool = False,
    export_dicom_overlay: bool = False,
    export_dicom_seg: bool = False,
    dicom_overlay_all_slices: bool = False,
) -> Path:
    """
    Runs the May-Thurner CT venography pipeline across all patient scan folders
    in `batch_dir`, checkpointing `cohort_mts_summary.csv` after each case.
    """
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    seg_root_resolved = seg_root.expanduser().resolve() if seg_root else None
    effective_device = resolve_compute_device(device)

    cases = discover_patient_cases(batch_dir, output_dir)
    total = len(cases)
    LOGGER.info(
        "Batch mode initialized: found %d patient cases in %s (backend=%s, device=%s)",
        total,
        batch_dir,
        backend,
        effective_device,
    )

    if workers > 1 and effective_device in {"gpu", "mps"} and seg_root_resolved is None:
        LOGGER.warning(
            "Running %d parallel workers on `%s` with TotalSegmentator may cause "
            "GPU/Unified-Memory out-of-memory errors. Use `--workers 1` for "
            "single-GPU or Mac MPS runs.",
            workers,
            effective_device,
        )

    tasks: List[Dict[str, Any]] = []
    for pid, pt_path in cases:
        pt_seg_dir: Optional[Path] = None
        if seg_root_resolved is not None:
            candidate_seg = seg_root_resolved / pid
            if candidate_seg.is_dir():
                pt_seg_dir = candidate_seg
            else:
                LOGGER.warning(
                    "[%s] No matching folder in --seg-root (%s); will run TotalSegmentator.",
                    pid,
                    candidate_seg,
                )

        tasks.append(
            {
                "patient_id": pid,
                "input_path": str(pt_path),
                "patient_output_dir": str(output_dir / pid),
                "seg_dir": str(pt_seg_dir) if pt_seg_dir else None,
                "iso_spacing_mm": iso_spacing_mm,
                "fast_mode": fast_mode,
                "device": effective_device,
                "backend": backend,
                "vista3d_bundle_dir": str(vista3d_bundle_dir) if vista3d_bundle_dir else None,
                "vista3d_overlap": vista3d_overlap,
                "vista3d_roi_size": vista3d_roi_size,
                "skip_qc_plot": skip_qc_plot,
                "series_filter": series_filter,
                "min_slices": min_slices,
                "strict_series_filter": strict_series_filter,
                "allow_non_pelvic": allow_non_pelvic,
                "overwrite": overwrite,
                "cleanup_converted": cleanup_converted,
                "export_dicom_overlay": export_dicom_overlay,
                "export_dicom_seg": export_dicom_seg,
                "dicom_overlay_all_slices": dicom_overlay_all_slices,
            }
        )

    rows: List[Dict[str, Any]] = []
    batch_start = time.perf_counter()

    if workers <= 1:
        # Sequential execution (recommended for single-GPU TotalSegmentator)
        for idx, task in enumerate(tasks, start=1):
            LOGGER.info(
                "=== Processing patient %d/%d: %s ===", idx, total, task["patient_id"]
            )
            row = _process_single_patient_worker(task)
            rows.append(row)
            csv_path, _ = write_batch_outputs(rows, output_dir)
    else:
        # Parallel execution (useful for CPU clusters or pre-segmented cohorts)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(_process_single_patient_worker, t): t["patient_id"]
                for t in tasks
            }
            done_count = 0
            for future in as_completed(future_map):
                done_count += 1
                pid = future_map[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = flatten_report_to_csv_row(
                        patient_id=pid,
                        status="FAILED",
                        input_path="",
                        error_message=f"Worker crash: {exc}",
                    )
                rows.append(row)
                csv_path, _ = write_batch_outputs(rows, output_dir)
                LOGGER.info(
                    "Completed %d/%d | %s -> %s", done_count, total, pid, row["status"]
                )

    csv_path, json_path = write_batch_outputs(rows, output_dir)
    total_elapsed = time.perf_counter() - batch_start

    # Compute cohort-level summary statistics
    ok_rows = [r for r in rows if r["status"] in {"SUCCESS", "RESUMED"}]
    skipped_rows = [r for r in rows if r["status"] == "SKIPPED_NON_PELVIC"]
    failed_rows = [r for r in rows if r["status"] == "FAILED"]
    sig_mts = [
        r
        for r in ok_rows
        if r["compression_diameter_ratio_pct"] != ""
        and float(r["compression_diameter_ratio_pct"]) >= 50.0
    ]
    sev_mts = [
        r
        for r in ok_rows
        if r["compression_diameter_ratio_pct"] != ""
        and float(r["compression_diameter_ratio_pct"]) >= 70.0
    ]
    dvt_alerts = [r for r in ok_rows if r["suspected_dvt_flag"] is True]

    print("\n" + "=" * 76)
    print("BATCH MAY-THURNER SYNDROME (MTS) COHORT PROCESSING SUMMARY")
    print("=" * 76)
    print(f"Batch Input Root          : {batch_dir}")
    print(f"Total Patients Discovered : {total}")
    print(
        f"Succeeded / Resumed       : {len(ok_rows)} "
        f"({sum(r['status'] == 'SUCCESS' for r in rows)} new, "
        f"{sum(r['status'] == 'RESUMED' for r in rows)} resumed)"
    )
    print(f"Skipped (Non-Pelvic/Chest): {len(skipped_rows)}")
    print(f"Failed                    : {len(failed_rows)}")
    if ok_rows:
        print("-" * 76)
        print(
            f"Significant MTS (>=50%)   : {len(sig_mts)}/{len(ok_rows)} "
            f"({100.0 * len(sig_mts) / len(ok_rows):.1f}%)"
        )
        print(
            f"Severe MTS (>=70%)        : {len(sev_mts)}/{len(ok_rows)} "
            f"({100.0 * len(sev_mts) / len(ok_rows):.1f}%)"
        )
        print(
            f"DVT HU Alerts Flagged     : {len(dvt_alerts)}/{len(ok_rows)} "
            f"({100.0 * len(dvt_alerts) / len(ok_rows):.1f}%)"
        )
    print("-" * 76)
    print(f"Elapsed Wall Time         : {total_elapsed:.1f} s")
    print(f"Cohort CSV Table          : {csv_path}")
    print(f"Cohort JSON Summary       : {json_path}")
    print("=" * 76 + "\n")

    return csv_path


# =============================================================================
# Main Orchestrator & CLI
# =============================================================================


def run_pipeline(
    input_path: Optional[Path],
    output_dir: Path,
    seg_dir: Optional[Path] = None,
    iso_spacing_mm: float = 1.0,
    fast_mode: bool = False,
    device: str = "auto",
    backend: str = "totalsegmentator",
    vista3d_bundle_dir: Optional[Path] = None,
    vista3d_overlap: float = 0.25,
    vista3d_roi_size: int = 128,
    skip_qc_plot: bool = False,
    demo_synthetic: bool = False,
    patient_id: Optional[str] = None,
    series_filter: Optional[str] = None,
    min_slices: int = 20,
    strict_series_filter: bool = False,
    allow_non_pelvic: bool = False,
    cleanup_converted: bool = False,
    export_dicom_overlay: bool = False,
    export_dicom_seg: bool = False,
    dicom_overlay_all_slices: bool = False,
    quiet_summary: bool = False,
    scan_meta_out: Optional[Dict[str, Any]] = None,
) -> MTSReport:
    """Executes the end-to-end May-Thurner CT venography pipeline for one patient."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scan_meta: Dict[str, Any] = {}
    created_temp_nifti = False
    used_backend = "synthetic" if demo_synthetic else ("precomputed" if seg_dir is not None else backend)

    # 1. Resolve Input (Synthetic Demo vs. Full Scan Folder vs. NIfTI File)
    if demo_synthetic:
        nifti_path, seg_dir = create_synthetic_mts_phantom(output_dir / "demo_data")
        input_label = "synthetic_mts_ctv_phantom"
        patient_id = patient_id or "synthetic_demo"
        scan_meta["series_description"] = "synthetic_ctv"
    else:
        if input_path is None:
            raise ValueError(
                "Provide `--input <path>`, `--batch-dir <dir>`, `--demo-synthetic`, "
                "or `--demo-batch <N>`."
            )
        input_path = input_path.expanduser().resolve()
        input_label = str(input_path)
        patient_id = patient_id or input_path.stem.replace(".nii", "")
        nifti_path, scan_meta, created_temp_nifti = resolve_patient_input(
            input_path=input_path,
            output_dir=output_dir,
            series_filter=series_filter,
            min_slices=min_slices,
            strict_series_filter=strict_series_filter,
            allow_non_pelvic=allow_non_pelvic,
        )
    if scan_meta_out is not None:
        scan_meta_out.update(scan_meta)

    try:
        # 2. Obtain Anatomical Segmentations
        if seg_dir is None:
            if backend == "vista3d":
                seg_dir = run_vista3d(
                    input_nifti=nifti_path,
                    seg_output_dir=output_dir / "segmentations_vista3d",
                    device=device,
                    bundle_dir=vista3d_bundle_dir,
                    overlap=vista3d_overlap,
                    roi_size=vista3d_roi_size,
                )
            else:
                seg_dir = run_totalsegmentator(
                    input_nifti=nifti_path,
                    seg_output_dir=output_dir / "segmentations",
                    fast_mode=fast_mode,
                    device=device,
                )
        else:
            seg_dir = seg_dir.expanduser().resolve()
            LOGGER.info("Using pre-computed segmentation masks from: %s", seg_dir)

        # 3. Canonicalize CT to RAS+ and Resample to Isotropic Spacing
        LOGGER.info(
            "Canonicalizing CT to RAS+ and resampling to %.2f mm isotropic ...",
            iso_spacing_mm,
        )
        ct_nib = load_and_canonicalize_nifti(nifti_path)
        ct_sitk = nibabel_to_sitk(ct_nib, is_label=False)
        ct_iso_sitk = resample_sitk_isotropic(
            ct_sitk, target_spacing_mm=iso_spacing_mm, is_label=False
        )
        ct_iso_np = sitk_to_ras_numpy(ct_iso_sitk)
        iso_origin = tuple(float(o) for o in ct_iso_sitk.GetOrigin())

        # 4. Load & Align All Target Anatomical Masks
        masks = load_and_resample_masks(seg_dir, ct_iso_sitk, clean_vessels=True)

        # Crop long runoff volumes to the pelvic ROI box before 3D EDT & QC rendering
        ct_iso_np, masks, iso_origin = crop_to_roi_bounding_box(
            ct_iso_np, masks, iso_origin, spacing_mm=iso_spacing_mm, margin_mm=50.0
        )

        # 5. Compute May-Thurner Compression Ratio & DVT HU Screening
        report, profile, peak_xsec_2d, ref_xsec_2d = compute_mts_metrics(
            ct_iso=ct_iso_np,
            masks=masks,
            iso_origin=iso_origin,
            spacing_mm=iso_spacing_mm,
            input_source=input_label,
        )
        report.patient_id = patient_id
        report.segmentation_backend = used_backend
        report.series_description = scan_meta.get("series_description")
        report.num_slices = scan_meta.get("num_slices")
        report.slice_thickness_mm = scan_meta.get("slice_thickness_mm")

        # 6. Export JSON Report
        report_path = output_dir / "mts_report.json"
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(asdict(report), fh, indent=2)
        LOGGER.info("Saved structured JSON report to: %s", report_path)

        # 7. Export Multi-Panel QC Figure
        if not skip_qc_plot:
            qc_path = output_dir / "mts_qc_report.png"
            generate_qc_visualization(
                ct_iso=ct_iso_np,
                masks=masks,
                report=report,
                profile=profile,
                peak_xsec_2d=peak_xsec_2d,
                ref_xsec_2d=ref_xsec_2d,
                output_png=qc_path,
            )

        # 8. Optional DICOM Export (Color RGB Overlay Series &/or DICOM-SEG)
        _run_dicom_exports_if_requested(
            dicom_files=scan_meta.get("dicom_files"),
            seg_dir=seg_dir,
            output_dir=output_dir,
            backend_label=used_backend,
            export_overlay=export_dicom_overlay,
            export_seg=export_dicom_seg,
            overlay_all_slices=dicom_overlay_all_slices,
        )
    finally:
        # Clean up temporary converted DICOM-to-NIfTI file only if requested
        if cleanup_converted and created_temp_nifti and nifti_path.exists():
            try:
                nifti_path.unlink()
                LOGGER.info("Removed temporary converted volume: %s", nifti_path)
            except OSError as exc:
                LOGGER.warning("Could not delete temporary file %s: %s", nifti_path, exc)

    # Print executive summary to stdout (suppressed in batch mode to keep logs tidy)
    if not quiet_summary:
        print("\n" + "=" * 72)
        print("MAY-THURNER SYNDROME (MTS) CT VENOGRAPHY QUANTIFICATION SUMMARY")
        print("=" * 72)
        print(f"Patient ID                : {report.patient_id}")
        print(f"Input Source              : {report.input_source}")
        if report.series_description:
            print(f"Selected Series           : {report.series_description}")
        print(f"Clinical Severity Grade   : {report.clinical_severity_grade}")
        print("-" * 72)
        print(
            f"Inscribed Diam. Ratio     : {report.compression_diameter_ratio_pct:6.2f}%  "
            f"(Min: {report.min_inscribed_diameter_mm:.2f} mm vs Ref: {report.reference_inscribed_diameter_mm:.2f} mm)"
        )
        print(
            f"Minor-Axis Caliper Ratio  : {report.compression_minor_axis_ratio_pct:6.2f}%  "
            f"(Min: {report.min_minor_axis_mm:.2f} mm vs Ref: {report.reference_minor_axis_mm:.2f} mm)"
        )
        print(
            f"Cross-Sectional Stenosis  : {report.area_stenosis_pct:6.2f}%  "
            f"(Min: {report.min_area_mm2:.2f} mm^2 vs Ref: {report.reference_area_mm2:.2f} mm^2)"
        )
        if report.contralateral_rciv_median_diameter_mm is not None:
            print(
                f"Vs. Contralateral RCIV    : {report.compression_ratio_vs_rciv_pct:6.2f}%  "
                f"(RCIV Med: {report.contralateral_rciv_median_diameter_mm:.2f} mm)"
            )
        print(
            f"Peak Site (RAS World mm)  : {report.peak_compression_world_ras} "
            f"[RCIA dist: {report.peak_dist_to_rcia_mm:.1f} mm, Spine dist: {report.peak_dist_to_spine_mm:.1f} mm]"
        )
        print("-" * 72)
        print(
            f"DVT HU Screening Flag     : "
            f"{'SUSPECTED FILLING DEFECT' if report.dvt_screening.suspected_dvt_flag else 'No alert'}"
        )
        print(f"DVT Screening Note        : {report.dvt_screening.screening_note}")
        print("=" * 72 + "\n")

    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments for both single-scan and batch modes."""
    parser = argparse.ArgumentParser(
        description=(
            "Segment iliac veins, right common iliac artery, and L4/L5 vertebrae "
            "on CT venography with TotalSegmentator and quantify the May-Thurner "
            "luminal compression ratio (single scan or multi-patient batch)."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Single-patient mode: path to a CTV NIfTI (.nii/.nii.gz) or full "
            "patient scan folder containing DICOM series."
        ),
    )
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=None,
        help=(
            "Batch mode: root directory containing multiple full patient scan "
            "folders (e.g., Patient_001/, Patient_002/, ...) or NIfTI files."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./mts_output"),
        help=(
            "Output directory for per-patient results, QC figures, and "
            "cohort_mts_summary.csv (in batch mode)."
        ),
    )
    parser.add_argument(
        "--seg-dir",
        type=Path,
        default=None,
        help="Single-patient mode: optional directory with pre-computed TotalSegmentator masks.",
    )
    parser.add_argument(
        "--seg-root",
        type=Path,
        default=None,
        help=(
            "Batch mode: optional root directory containing per-patient "
            "pre-computed masks (<seg-root>/<patient_id>/)."
        ),
    )
    parser.add_argument(
        "--series-filter",
        type=str,
        default=None,
        help=(
            "Optional case-insensitive regex to prefer specific DICOM series inside "
            "full scan folders (e.g., 'ven|ctv|portal|pelv')."
        ),
    )
    parser.add_argument(
        "--strict-series-filter",
        action="store_true",
        help="Fail a patient if no DICOM series matches --series-filter (no fallback).",
    )
    parser.add_argument(
        "--allow-non-pelvic",
        action="store_true",
        help="Do not skip folders whose DICOM headers indicate only Chest/CTPA/Head scans.",
    )
    parser.add_argument(
        "--min-slices",
        type=int,
        default=20,
        help="Minimum DICOM slices required to consider a series a 3D CT volume (default: 20).",
    )
    parser.add_argument(
        "--iso-spacing",
        type=float,
        default=1.0,
        help="Isotropic resampling spacing in mm (default: 1.0; use 0.75 for thin-slice CTV).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run TotalSegmentator in 3 mm fast mode (faster on CPU, lower vascular precision).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="totalsegmentator",
        choices=["totalsegmentator", "vista3d"],
        help=(
            "Segmentation engine to use (default: totalsegmentator). "
            "Use `vista3d` for MONAI VISTA-3D (trained on 11,454 CTs)."
        ),
    )
    parser.add_argument(
        "--vista3d-bundle-dir",
        type=Path,
        default=None,
        help=(
            "Optional cache directory for the downloaded MONAI VISTA-3D bundle "
            "(default: ~/.cache/mts_pipeline/vista3d)."
        ),
    )
    parser.add_argument(
        "--vista3d-overlap",
        type=float,
        default=0.25,
        help="Sliding-window overlap fraction for VISTA-3D (default: 0.25; use 0.5 for higher precision).",
    )
    parser.add_argument(
        "--vista3d-roi-size",
        type=int,
        default=128,
        help="Cubic sliding-window patch size for VISTA-3D (default: 128; reduce to 96 if low RAM).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "mps", "cpu", "gpu"],
        help=(
            "Inference device for TotalSegmentator (default: auto; picks `mps` "
            "on Apple Silicon Macs, `gpu` on CUDA systems, or `cpu`)."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Batch mode parallel workers (default: 1; keep 1 for Mac MPS or "
            "single-GPU TotalSegmentator, increase for CPU/pre-segmented cohorts)."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Batch mode: re-process patients even if mts_report.json already exists.",
    )
    parser.add_argument(
        "--cleanup-converted",
        action="store_true",
        help="Delete temporary converted_ctv.nii.gz after each patient completes.",
    )
    parser.add_argument(
        "--export-dicom-overlay",
        action="store_true",
        help=(
            "Export a color-blended RGB DICOM series (`dicom_overlay_series/`) "
            "viewable directly in Horos, OsiriX, RadiAnt, 3D Slicer, or PACS."
        ),
    )
    parser.add_argument(
        "--export-dicom-seg",
        action="store_true",
        help=(
            "Export a standards-compliant DICOM-SEG object (`mts_segmentation_seg.dcm`) "
            "referencing the source CT series (requires `pydicom` and `highdicom`)."
        ),
    )
    parser.add_argument(
        "--dicom-overlay-all-slices",
        action="store_true",
        help=(
            "With --export-dicom-overlay, export all slices of the CT scan instead "
            "of cropping to the pelvic ROI (+/- 20 slices)."
        ),
    )
    parser.add_argument(
        "--skip-qc-plot",
        action="store_true",
        help="Skip generating the matplotlib QC figure.",
    )
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Run end-to-end on a single generated 3D synthetic May-Thurner phantom.",
    )
    parser.add_argument(
        "--demo-batch",
        type=int,
        default=0,
        help="Generate N synthetic patient folders and run the full batch pipeline (e.g., --demo-batch 3).",
    )
    return parser.parse_args(argv)


def main() -> int:
    """CLI entry point supporting single-patient and multi-patient batch modes."""
    args = parse_args()
    try:
        if args.demo_batch > 0:
            demo_root = args.output_dir / "_synthetic_cohort_input"
            patients_dir, segs_dir = create_synthetic_batch_cohort(
                demo_root, n_patients=args.demo_batch
            )
            run_batch_pipeline(
                batch_dir=patients_dir,
                output_dir=args.output_dir,
                seg_root=segs_dir,
                iso_spacing_mm=args.iso_spacing,
                fast_mode=args.fast,
                device=args.device,
                backend=args.backend,
                vista3d_bundle_dir=args.vista3d_bundle_dir,
                vista3d_overlap=args.vista3d_overlap,
                vista3d_roi_size=args.vista3d_roi_size,
                skip_qc_plot=args.skip_qc_plot,
                series_filter=args.series_filter,
                min_slices=args.min_slices,
                strict_series_filter=args.strict_series_filter,
                allow_non_pelvic=args.allow_non_pelvic,
                workers=args.workers,
                overwrite=args.overwrite,
                cleanup_converted=args.cleanup_converted,
                export_dicom_overlay=args.export_dicom_overlay,
                export_dicom_seg=args.export_dicom_seg,
                dicom_overlay_all_slices=args.dicom_overlay_all_slices,
            )
            return 0

        if args.batch_dir is not None:
            run_batch_pipeline(
                batch_dir=args.batch_dir,
                output_dir=args.output_dir,
                seg_root=args.seg_root,
                iso_spacing_mm=args.iso_spacing,
                fast_mode=args.fast,
                device=args.device,
                backend=args.backend,
                vista3d_bundle_dir=args.vista3d_bundle_dir,
                vista3d_overlap=args.vista3d_overlap,
                vista3d_roi_size=args.vista3d_roi_size,
                skip_qc_plot=args.skip_qc_plot,
                series_filter=args.series_filter,
                min_slices=args.min_slices,
                strict_series_filter=args.strict_series_filter,
                allow_non_pelvic=args.allow_non_pelvic,
                workers=args.workers,
                overwrite=args.overwrite,
                cleanup_converted=args.cleanup_converted,
                export_dicom_overlay=args.export_dicom_overlay,
                export_dicom_seg=args.export_dicom_seg,
                dicom_overlay_all_slices=args.dicom_overlay_all_slices,
            )
            return 0

        run_pipeline(
            input_path=args.input,
            output_dir=args.output_dir,
            seg_dir=args.seg_dir,
            iso_spacing_mm=args.iso_spacing,
            fast_mode=args.fast,
            device=args.device,
            backend=args.backend,
            vista3d_bundle_dir=args.vista3d_bundle_dir,
            vista3d_overlap=args.vista3d_overlap,
            vista3d_roi_size=args.vista3d_roi_size,
            skip_qc_plot=args.skip_qc_plot,
            demo_synthetic=args.demo_synthetic,
            series_filter=args.series_filter,
            min_slices=args.min_slices,
            strict_series_filter=args.strict_series_filter,
            allow_non_pelvic=args.allow_non_pelvic,
            cleanup_converted=args.cleanup_converted,
            export_dicom_overlay=args.export_dicom_overlay,
            export_dicom_seg=args.export_dicom_seg,
            dicom_overlay_all_slices=args.dicom_overlay_all_slices,
        )
        return 0
    except Exception as exc:
        LOGGER.error("Pipeline terminated with error: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())