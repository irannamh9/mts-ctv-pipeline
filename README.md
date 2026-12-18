# May-Thurner Syndrome (MTS) & Iliofemoral DVT CT Venography Pipeline

An automated, open-source 3D CT venography (CTV) pipeline for anatomical segmentation, **May-Thurner iliac vein compression quantification**, **intraluminal DVT Hounsfield Unit (HU) screening**, and **clinical DICOM / 3D Slicer export**.

Designed to run out-of-the-box on **macOS (Apple Silicon Metal `mps` & Intel)** as well as **Linux/Windows CUDA GPUs** and CPU workstations—supporting both single-patient scans and fault-tolerant multi-patient PACS batch cohorts.

> **Research & Educational Disclaimer:** This software is intended strictly for research and educational use. It is not a certified medical device (FDA/CE/CDSCO). All automated compression ratios, segmentations, and thrombus alerts must be verified by a qualified radiologist or vascular specialist.

---

## Key Features

* **Dual AI Segmentation Backends:**
  * **TotalSegmentator v2** (`--backend totalsegmentator`, default): 1.5 mm standard or 3 mm `--fast` mode with automatic Z-splitting (`force_split`) for >1,000-slice runoff CTs.
  * **MONAI VISTA-3D** (`--backend vista3d`): Foundation model trained on 11,454 CTs, prompting only the 6 target anatomical classes (`iliac_vena_left`, `iliac_vena_right`, `iliac_artery_right`, `inferior_vena_cava`, `vertebrae_L5`, `vertebrae_L4`) with logit-based LCIV/RCIA crossover disambiguation.
* **True 3D Perpendicular Morphometry:**
  * Reorients volumes to canonical **RAS+** space and resamples to uniform isotropic spacing (`1.0 mm` default, `0.75 mm` optional).
  * Tracks the primary left common iliac vein (LCIV) centerline craniocaudally to avoid distal bifurcation artifacts.
  * Reslices **perpendicular 2D cross-sections** along the centerline and measures **2D maximum inscribed diameter** (robust to flattened/crescentic lumens), minor/major caliper axes, and luminal area stenosis ($\text{mm}^2$).
  * Compares peak arterial-crossover narrowing against both the uncompressed caudal ipsilateral LCIV reference segment and the contralateral right common iliac vein (RCIV).
* **Automated Iliofemoral DVT HU Screening:**
  * Evaluates eroded intraluminal Hounsfield Units in the LCIV against venous reference attenuation (IVC/RCIV) to flag suspected hypoattenuating filling defects (15–75 HU window) while warning on poorly opacified/arterial-phase scans.
* **Full-Scan PACS Batch Engine:**
  * Recursively scans nested PACS Study/Series folders, excludes scouts/localizers/MIP/coronal/sagittal reformats, and automatically skips chest/CTPA-only folders (`SKIPPED_NON_PELVIC`) using DICOM `ProtocolName` and `BodyPartExamined` tags.
  * Checkpoints `cohort_mts_summary.csv` and `cohort_mts_summary.json` after every patient with automatic resume on restart.
* **Clinical Viewer & 3D Slicer Export:**
  * `--export-dicom-seg`: Standards-compliant **DICOM-SEG** (`mts_segmentation_seg.dcm`) with SNOMED CT codes and CIELab colors for **3D Slicer** and OHIF.
  * `--export-dicom-overlay`: Color-blended **RGB DICOM series** (`dicom_overlay_series/`) preserving `StudyInstanceUID` and 3D slice coordinates for **Horos**, **OsiriX**, **RadiAnt**, or PACS.
  * 3-panel high-resolution **QC diagnostic PNG** (`mts_qc_report.png`) for rapid visual audit.
* **Built-In Synthetic Phantoms:** Verify single-scan (`--demo-synthetic`) and multi-patient batch (`--demo-batch 3`) workflows in seconds without needing DICOMs or model downloads.

---

## Repository Structure

```text
.
├── mts_compression_pipeline.py        # End-to-end single & batch CTV pipeline
├── monai_ctv_datasets_and_models.md   # Reference guide on MTS/DVT datasets, MONAI VISTA-3D & CADS
├── requirements.txt                   # Core and optional Python dependencies
├── .gitignore                         # Blocks PHI, DICOMs, NIfTIs, venvs, and output folders
├── LICENSE                            # MIT License
└── README.md                          # Project documentation
```

---

## Installation

> **Important Python Version Note:** Use **Python 3.10–3.12**. Medical imaging wheels (`python-gdcm`, `SimpleITK`, `PyTorch`) do not yet provide pre-built macOS binaries for Python 3.15+.

### macOS (Apple Silicon M1/M2/M3/M4)

```bash
# 1. Install Python 3.12 via Homebrew (if not already installed)
brew install python@3.12

# 2. Create and activate a dedicated virtual environment
/opt/homebrew/opt/python@3.12/bin/python3.12 -m venv mts_venv
source mts_venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / Windows (CUDA GPU or CPU)

```bash
python3.12 -m venv mts_venv
source mts_venv/bin/activate   # Windows: mts_venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Quick Start

### 1. Verify Installation Immediately (Synthetic 3D Cohort Demo)
Runs end-to-end on 3 generated synthetic May-Thurner + DVT phantoms with no GPU or DICOMs required:

```bash
python mts_compression_pipeline.py --demo-batch 3 --output-dir ./demo_out
```

### 2. Single-Patient CT Venography Scan (DICOM Folder or NIfTI)

```bash
python mts_compression_pipeline.py \
  --input /path/to/patient_ctv_folder \
  --output-dir ./results/patient_01 \
  --backend totalsegmentator \
  --series-filter "ven|ctv|pelv|delay"
```

### 3. Multi-Patient PACS Batch Processing

#### Using TotalSegmentator (Default)
```bash
python mts_compression_pipeline.py \
  --batch-dir /path/to/PACS_CTV_Cohort \
  --output-dir ./mts_results \
  --backend totalsegmentator \
  --series-filter "ven|ctv|pelv|delay|abdo|lower|limb" \
  --workers 1 \
  --cleanup-converted
```

#### Using MONAI VISTA-3D
```bash
python mts_compression_pipeline.py \
  --batch-dir /path/to/PACS_CTV_Cohort \
  --output-dir ./mts_results_vista3d \
  --backend vista3d \
  --vista3d-overlap 0.5 \
  --series-filter "ven|ctv|pelv|delay|abdo|lower|limb" \
  --workers 1 \
  --cleanup-converted
```

> **Apple Silicon Memory Tip:** Always keep `--workers 1` during AI segmentation on Macs so processes do not compete for Unified Memory/GPU. On 24 GB+ Macs, the default `--vista3d-roi-size 128` works cleanly; on 8–16 GB Macs, pass `--vista3d-roi-size 96` (for VISTA-3D) or `--fast` (for TotalSegmentator).

### 4. Export Segmentations to 3D Slicer / DICOM Viewers
Add `--export-dicom-seg` and/or `--export-dicom-overlay`. If patients have already finished segmenting, re-running your batch command resumes completed scans and performs the DICOM export in seconds **without re-running AI inference**:

```bash
python mts_compression_pipeline.py \
  --batch-dir /path/to/PACS_CTV_Cohort \
  --output-dir ./mts_results_vista3d \
  --backend vista3d \
  --series-filter "ven|ctv|pelv|delay|abdo|lower|limb" \
  --export-dicom-seg \
  --export-dicom-overlay \
  --workers 1
```

#### Opening in 3D Slicer
1. Install the **`QuantitativeReporting`** extension via *View → Extension Manager* and restart 3D Slicer.
2. Open the **DICOM** module and import both the patient's original CT DICOM folder and `mts_segmentation_seg.dcm`.
3. Load the study to inspect all 6 color-coded structures in 2D/3D (or drag the raw `.nii.gz` masks from `segmentations/` / `segmentations_vista3d/` directly into Slicer as `Segmentation`).

---

## Output Layout

```text
mts_results/
├── cohort_mts_summary.csv             # Analysis-ready table across all patients
├── cohort_mts_summary.json            # Full JSON cohort aggregation
└── <Patient_ID>/
    ├── mts_report.json                # Complete geometric & HU metrics
    ├── mts_qc_report.png              # 3-panel QC figure (axial overlay, cross-sections, profile)
    ├── segmentations/                 # (or segmentations_vista3d/) binary NIfTI masks per ROI
    ├── mts_segmentation_seg.dcm       # (Optional) DICOM-SEG for 3D Slicer / OHIF
    └── dicom_overlay_series/          # (Optional) Color RGB DICOM series for Horos / OsiriX / PACS
```

---

## Key CLI Arguments

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input` | `None` | Single patient NIfTI file or nested DICOM scan folder |
| `--batch-dir` | `None` | Root directory containing multiple patient scan folders |
| `--output-dir` | `./mts_output` | Output folder for per-patient results & cohort CSV/JSON |
| `--backend` | `totalsegmentator` | AI segmentation engine: `totalsegmentator` or `vista3d` |
| `--device` | `auto` | Compute device: `auto` (`gpu` → `mps` → `cpu`), `mps`, `gpu`, `cpu` |
| `--iso-spacing` | `1.0` | Isotropic resampling resolution in mm (`0.75` for thin-slice CTV) |
| `--series-filter` | `None` | Regex to prefer specific DICOM series (e.g., `"ven\|ctv\|pelv\|delay"`) |
| `--allow-non-pelvic` | `False` | Process chest/CTPA-only folders instead of marking `SKIPPED_NON_PELVIC` |
| `--vista3d-overlap` | `0.25` | Sliding-window overlap for VISTA-3D (`0.5` for sharper boundaries) |
| `--vista3d-roi-size` | `128` | Patch size for VISTA-3D (`96` on low-RAM machines) |
| `--export-dicom-seg` | `False` | Export standards-compliant `mts_segmentation_seg.dcm` |
| `--export-dicom-overlay` | `False` | Export color RGB Secondary Capture DICOM series |
| `--cleanup-converted` | `False` | Remove temporary `converted_ctv.nii.gz` after each scan |
| `--overwrite` | `False` | Re-run patients even if `mts_report.json` already exists |
| `--workers` | `1` | Parallel batch workers (use `1` for GPU/MPS; `>1` for pre-segmented CPU) |

---

## Datasets & Further Reading

See [`monai_ctv_datasets_and_models.md`](./monai_ctv_datasets_and_models.md) for a curated review of public vascular CT datasets (**TotalSegmentator**, **CADS**, **ColonVessels**), **MONAI VISTA-3D**, **vesselFM-CT**, and human-in-the-loop fine-tuning strategies with **3D Slicer + MONAI Label** for occlusive iliofemoral DVT.

---

## Data Privacy & PHI Safety

**Never commit real patient DICOM files, NIfTI scans, QC screenshots, or `cohort_mts_summary.csv` containing patient names/MRNs to GitHub.** The included `.gitignore` automatically ignores `.dcm`, `.nii`, `.nii.gz`, `mts_results*`, and common scan folder names—always run `git status` before pushing.

---

## Acknowledgments

This pipeline builds directly upon the work of the open-source medical imaging and deep learning communities:

### AI Segmentation Models & Deep Learning Frameworks
* **[TotalSegmentator](https://github.com/wasserth/TotalSegmentator)** — Wasserthal, J., Breit, H.-C., Meyer, M. T., et al. *"TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images."* *Radiology: Artificial Intelligence*, 2023; 5(5): e230024. (`https://doi.org/10.1148/ryai.230024`).
* **[nnU-Net](https://github.com/MIC-DKFZ/nnUNet)** — Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. *"nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation."* *Nature Methods*, 2021; 18: 203–211 (underlying backbone of TotalSegmentator).
* **[MONAI](https://monai.io/) & [VISTA-3D](https://huggingface.co/MONAI/vista3d)** — Cardoso, M. J., et al. (Project MONAI) and He, Y., Guo, P., Tang, Y., et al. *"VISTA3D: A Unified Segmentation Foundation Model For 3D Medical Imaging."* *CVPR*, 2025 (pretrained weights hosted via MONAI Model Zoo / Hugging Face).
* **[PyTorch](https://pytorch.org/)** — Deep learning runtime enabling CUDA, Apple Silicon Metal (`mps`), and CPU inference.

### Medical Imaging, DICOM & Scientific Computing
* **[SimpleITK](https://simpleitk.org/)** — Yaniv, Z., Lowekamp, B. C., Johnson, H. J., & Beare, R. *"SimpleITK Image-Analysis Notebooks: a Collaborative Environment for Education and Reproducible Research."* *Journal of Digital Imaging*, 2018; 31(3): 290–303.
* **[NiBabel](https://nipy.org/nibabel/)** — Canonical RAS+ orientation handling and NIfTI I/O.
* **[pydicom](https://pydicom.github.io/)** & **[highdicom](https://highdicom.readthedocs.io/)** — Bridge, C. P., Gorman, C., Pieper, S., et al. *"Highdicom: a Python Library for Standardized Encoding of Image Annotations and Machine Learning Model Outputs in Pathology and Radiology."* *Journal of Digital Imaging*, 2022; 35: 1719–1737.
* **[NumPy](https://numpy.org/)**, **[SciPy](https://scipy.org/)**, and **[Matplotlib](https://matplotlib.org/)** — Core 3D Euclidean distance transforms, perpendicular reslicing, and QC figure rendering.

### Clinical Visualization & Interoperability Standards
* **[3D Slicer](https://www.slicer.org/)** & the **`QuantitativeReporting`** extension — Fedorov, A., Beichel, R., Kalpathy-Cramer, J., et al. *"3D Slicer as an image computing platform for the Quantitative Imaging Network."* *Magnetic Resonance Imaging*, 2012; 30(9): 1323–1341.
* **DICOM & SNOMED CT Standards** — Used for standardized anatomical coding and CIELab color encoding in exported DICOM-SEG objects.

### Clinical & Institutional Credits *(Customize Before Publishing)*
* **Clinical Guidance & Domain Expertise:** Department of Interventional Radiology, Jawaharlal Nehru Medical College, Belagavi — for clinical workflow validation, CT venography protocol insights, and May-Thurner / DVT evaluation criteria.
* **Development Assistance:** Built by Dr Iranna M Hittalamani, Assistant Professor of Interventional Radiology with open-source tooling and AI-assisted software engineering.
