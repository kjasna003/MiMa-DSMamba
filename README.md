# MiMa-DSMamba: Shortcut-Aware Weakly Supervised Volume-Level Lesion Classification in Simulated DBT

The framework classifies simulated digital breast tomosynthesis (DBT) volumes from the VICTRE collection as
lesion-present or lesion-absent from volume-level labels; lesions are not localized.

## Data

VICTRE (The Cancer Imaging Archive, DOI [10.7937/TCIA.2019.HO23NXAW](https://doi.org/10.7937/TCIA.2019.HO23NXAW),
CC BY 3.0) is streamed automatically from the NCI Imaging Data Commons with `idc-index`.
Class labels are taken from the IDC series descriptions (`mcgpu_image_pcl_*` = lesion present). DICOM header
fields that encode lesion status were read only to audit label consistency and are never used as model input,
for patch extraction or for splitting. Of the 2,761 DBT volumes, one (PatientID 208084664, 5 slices) cannot be
divided into eight slabs and is excluded, leaving 2,760 volumes.

## Repository contents

| File | Content | Output |
|---|---|---|
| `01_preprocessing.ipynb` | Download and preprocessing | 8 slab MIPs + breast mask per volume |
| `02_patch_index.ipynb` | Interior patch index and patch-level leakage checks | `patch_index.csv` |
| `03_feature_extraction.ipynb` | Frozen DINOv3 and ConvNeXt V2-Atto features | `macro.npy`, `micro.npy`, `glob.npy` |
| `victre_split.csv` | Volume identifiers of the training, validation and test subsets | – |

The split (70 : 15 : 15, seed 42, stratified by class and density) is the one used in the study:

| Subset | Lesion present | Lesion absent | Total |
|---|---|---|---|
| Training | 1,246 | 685 | 1,931 |
| Validation | 268 | 147 | 415 |
| Test | 267 | 147 | 414 |

## Pipeline summary

**Preprocessing:** slice ordering by instance number; Otsu breast mask with bounding-box crop (16-pixel margin);
chest wall on the left; clipping to the 0.5–99.9 percentiles inside the breast; per-volume min–max scaling
to [0, 1]; eight slab maximum-intensity projections stored in 16-bit form.

**Interior patches:** 128 × 128 pixels (10.9 mm at 0.085 mm/pixel), stride 64, lying entirely more than 15 mm
from the skin line; the chest-wall side is not treated as skin.

**Features:** frozen DINOv3 ViT-B/16 (macro branch, 1,536-D per slab, 2.5D input) and ConvNeXt V2-Atto with a
top-hat fourth channel (micro branch, 400-D per slab), plus a whole-breast DINOv3 descriptor (768-D). Training
patches have four views (original, geometric, affine, photometric); validation and test patches have the
original view only.

## Usage

```bash
pip install -r requirements.txt
export HF_TOKEN=...      # DINOv3 weights are gated: accept the licence on Hugging Face first
jupyter notebook
```

Run the notebooks in numerical order. All paths and settings are in the first code cell of each notebook.
Notebooks 01 and 03 can be run in parallel parts (`SHARD_ID`/`N_SHARDS`, `PART`/`N_PARTS`). All random
operations use seed 42. Feature extraction requires a GPU.

The notebooks are provided without saved outputs to keep the repository lightweight, because the input
volumes (about 700 GB) are streamed series by series from the Imaging Data Commons during preprocessing.
Running them in order reproduces the split, the interior patches and the stored features. The preprocessed
slabs and masks take about 40 GB, and the extracted features about 17 GB.

