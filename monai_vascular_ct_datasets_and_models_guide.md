# Alternatives to TotalSegmentator: MONAI Models, Datasets & Vascular CT Benchmarks for MTS/DVT

## 1. Why TotalSegmentator Struggles on Local CTV / DVT Scans
Before switching tools, it helps to know *why* TotalSegmentator v2 often underperforms on clinical CT venography (CTV):
* **Fixed 1.5 mm isotropic inference:** TotalSegmentator resamples every scan to 1.5 mm before segmentation. A severely compressed May-Thurner left common iliac vein (often 1–3 mm thick) can flatten down to 1–2 voxels and disappear or break into islands.
* **Thrombus contrast shift:** TotalSegmentator was trained primarily on routine scans with *patent* vessels. Acute or subacute iliofemoral DVT appears as a hypoattenuating filling defect (30–65 HU) that closely mimics adjacent psoas muscle or retroperitoneal soft tissue, causing the mask to truncate right where the clot starts.
* **Artery-vein bleed-through:** At the tight RCIA/LCIV crossover, low-contrast delayed venous scans often cause the vein and artery masks to merge or swap voxels.

---

## 2. What Is Actually in MONAI? (Datasets vs. Model Zoo)

An important distinction: **MONAI is primarily a deep-learning framework and Model Zoo, not a public dataset repository.**

### A. Public CT Datasets Commonly Used in MONAI
None of the standard public CT datasets bundled or referenced in MONAI tutorials contain labeled **iliac veins** or **DVT**:

| Dataset (via MONAI / Public) | Size | Relevant Vascular Labels | Useful for MTS / DVT? |
| :--- | :--- | :--- | :--- |
| **BTCV / Synapse** | 30–50 CTs | Aorta, IVC only | **No** (no iliac veins or pelvis) |
| **Medical Segmentation Decathlon (MSD)** | 10 tasks | Hepatic vessels only | **No** |
| **AMOS22 / WORD / AbdomenCT-1K** | 150–1,000 CTs | Aorta, IVC, pelvic organs/bones | **No** (no iliac vein masks) |
| **TotalSegmentator (used by MONAI `wholeBody_ct_segmentation`)** | 1,228 CTs | Iliac veins, iliac arteries, IVC, L4–L5 | **Same training data** as TotalSegmentator |

> **Takeaway:** Switching to MONAI's standard `wholeBody_ct_segmentation` bundle (SegResNet, 104 classes) will **not** give you new training data—it is trained on the exact same TotalSegmentator dataset.

---

### B. MONAI Models & Tools That *Do* Improve Over TotalSegmentator

#### 1. MONAI VISTA-3D (`MONAI/vista3d` / Hugging Face `nvidia/NV-Segment-CT`) — **Best Direct Drop-In**
* **Training Scale:** Trained on **11,454 3D CT volumes** across 14 datasets (nearly 10x the scanner and contrast diversity of TotalSegmentator).
* **Exact MTS Classes Supported Out-of-the-Box** (verified from `MONAI/vista3d` `metadata.json`):
  * `7`: `inferior vena cava`
  * `33`: `vertebrae L5`
  * `34`: `vertebrae L4`
  * `58`: `left iliac artery`
  * `59`: `right iliac artery`
  * `60`: `left iliac vena`
  * `61`: `right iliac vena`
* **Why it helps for DVT/MTS:**
  1. **Interactive 3D Point Prompts:** When a vein is thrombosed or flattened and automatic segmentation misses it, VISTA-3D lets you pass a few positive/negative 3D click coordinates inside the occluded lumen to cleanly recover the mask without retraining.
  2. **Strong Few-Shot Fine-Tuning:** Specifically benchmarked to adapt to new hospital protocols with very few manually corrected scans (e.g., 10–20 cases).
* **Mac Note:** VISTA-3D uses a `128 x 128 x 128` sliding-window SegResNet backbone. On a Mac, crop your 2,000+ slice runoff CT to the pelvic/L3–femoral head slab *before* running inference so it fits comfortably in Unified Memory.

#### 2. MONAI Label + 3D Slicer + Auto3DSeg — **Best Path for True DVT Accuracy**
Because **no open dataset in MONAI or elsewhere contains voxel-labeled iliofemoral DVT on CTV**, the highest-accuracy approach for a local clinical dataset is a human-in-the-loop workflow:
1. Run **MONAI Label** (connected to **3D Slicer** on your Mac) backed by **VISTA-3D**.
2. Rapidly refine the LCIV, RCIV, RCIA, and thrombus masks on **15–25 of your real CTV scans** using click-prompts.
3. Train a dedicated high-resolution (**0.75 mm** isotropic) pelvic model with **MONAI Auto3DSeg** (`SegResNet` or `SwinUNETR`), which automatically configures patch sizes and preprocessing for thin-slice CTV.

---

## 3. Better Open-Access Datasets & Pretrained Models Outside MONAI

If you want larger or more vessel-focused open datasets and pretrained weights right now:

| Resource | Scale & Scope | Iliac / Vascular Coverage | Why Consider It |
| :--- | :--- | :--- | :--- |
| **CADS** *(Comprehensive Anatomical Dataset & Segmentation)* | **22,022 CT volumes**, 167 structures across 40 public archives (`SlicerCADSWholeBodyCTSeg`) | Explicit `iliac_vena_left/right`, `iliac_artery_left/right`, IVC, L4–L5 (~5,700+ annotated iliac vein volumes) | Much broader multi-center diversity than TotalSegmentator; frequently outperforms TotalSegmentator on external hospital scans. |
| **vesselFM / vesselFM-CT** *(2025–2026)* | Universal 3D blood vessel foundation model fine-tuned specifically for CT vasculature | All blood vessels in CT (unified foreground vessel mask) | Built specifically for tubular vascular geometry; captures thin, flattened, or lower-contrast vessels much better than whole-body organ models. Pair with CADS or VISTA-3D to assign iliac vein vs. artery labels. |
| **ColonVessels 2026** *(Zenodo `10.5281/zenodo.17407158`)* | Open abdominal CT dataset (*Scientific Data*, 2026) | Separate expert-labeled abdominal **arteries** and **veins** | Useful open dataset for pre-training artery-vs-vein separation on contrast CT (though focused primarily on abdominal/mesenteric vessels rather than distal pelvic DVT). |

---

## 4. Recommended Next Steps for Your Pipeline

1. **Quickest Test (Zero Annotation):** Try **MONAI VISTA-3D (`nvidia/NV-Segment-CT`)** or **CADS** as the segmentation backend on your 2 completed CTV scans (`ABDULMUNAF` and `AMINSA`) and compare the `mts_qc_report.png` overlays directly against TotalSegmentator.
2. **If Compression / Thrombus Is Still Under-Segmented:**
   * Keep the pipeline's TotalSegmentator/VISTA-3D masks for **L4, L5, and RCIA** (bones and arteries are usually very reliable).
   * Use **3D Slicer + MONAI Label (VISTA-3D)** to fix just the **LCIV/RCIV** on 10–20 local scans, then fine-tune a dedicated pelvic venous model with **MONAI Auto3DSeg** at `0.75 mm` resolution.