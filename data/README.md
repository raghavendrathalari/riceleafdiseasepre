# Dataset folder

## Expanded field-study dataset

The expanded seven-class training set is prepared locally under `data/field_study/`:

```text
data/field_study/train/<class>/
data/field_study/validation/<class>/
data/field_study/test/<class>/
```

The supported labels are `bacterial_leaf_blight`, `blast`, `brown_spot`, `healthy`, `leaf_smut`,
`sheath_blight`, and `tungro`. The field dataset supplies Healthy, Blast, Brown Spot, Leaf Smut,
Sheath Blight, and Tungro examples. Bacterial Leaf Blight and additional Blast, Brown Spot, and
Tungro examples are supplemented from the India dataset below. Exact duplicate images are removed across
sources, and near-duplicate photos are grouped before splitting.

### Sources and licenses

* [RiceLeafDiseaseBD dataset (Kaggle)](https://www.kaggle.com/datasets/shahiismyname/riceleafdiseasebd-dataset),
  version 1, CC BY 4.0, also published as Mendeley Data
  [DOI 10.17632/86s4jzj2m4.2](https://data.mendeley.com/datasets/86s4jzj2m4/2). It contains 9,769 original
  smartphone images captured in Bangladeshi rice fields. Training uses the unmarked photos in `Original images/`
  and excludes the duplicate visualization images and YOLO annotation files. Original-image class counts are:
  Blast 1,326; Brown Spot 2,178; Healthy 1,575; Leaf Smut 724; Rice Tungro 2,244; Sheath Blight 1,722.
  The Kaggle description reports 74,836 bounding boxes, while the archive README reports 76,150; those annotations
  are not used as classification examples. Original authors: Mohammad Mehedi Hasan Munna, Toriqul Islam,
  Smita Saha, Iqbal Hossain Safy, Saiful Bari, Jasmin Akter, Md Momtajur Rahman, Riya Akter, Nahid Hossain Antu,
  Acramul Haque Kabir, Reefka Fabliha Tulona, Ashraful Islam, and M. Ashraful Amin (2026). The Kaggle page is
  a re-upload; attribution is to the original authors and source.
* [Rice Leaf Disease Classification India (Project-AgML on Hugging Face)](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_india),
  CC BY 4.0, 5,932 images across Bacterialblight, Blast, Brownspot, and Tungro. The reformatted dataset cites
  Prabira Kumar Sethy, Nalini Kanta Barpanda, Amiya Kumar Rath, and Santi Kumari Behera (2020),
  “Deep feature based rice leaf disease identification using support vector machine,” *Computers and Electronics
  in Agriculture*, 175, 105527. The source images are cited as Sethy, Prabira Kumar (2024), “Rice Leaf Disease
  Image Samples,” Mendeley Data, version 2, [DOI 10.17632/fwcj7stb8r.2](https://data.mendeley.com/datasets/fwcj7stb8r/2).

Labels are normalized to the seven class-folder names above. The Bacterialblight label is mapped to
`bacterial_leaf_blight`. The India data are retained for all four labels, not only Bacterial Leaf Blight,
to reduce (but not eliminate) dataset-source confounding. This import produced 15,701 source images; 1,177 exact
duplicates were removed (all duplicate labels agreed), no images were corrupt, and 14,524 images were retained.
With seed 42, the prepared train/validation/test splits contain 10,158 / 2,182 / 2,184 images. Per-source and
per-class counts, duplicate paths, and split details are recorded in the ignored local
`data/field_study/import_report.json` and `data/field_study/dataset_report.json`.

## Limitations and reproducibility

The larger dataset improves coverage but does not establish readiness for farm decisions. The supplemental
Bacterial Leaf Blight examples come from a different dataset and country than the Bangladesh field images.
Metrics from a random held-out split are not independent field validation, and the classifier is closed-set:
it always ranks one of its trained classes and cannot reliably reject non-rice or unsupported images. Have
predictions confirmed by a local agricultural expert before taking crop-protection action.

## Rice-leaf image verifier negatives

The separate upload verifier uses rice-leaf examples from the prepared field-study train/validation/test splits and
[COCO 2017 validation images](https://cocodataset.org/#download) as `not_rice_leaf` examples. COCO is used under its
terms of use; image attribution requirements are CC BY 4.0. Cite T.-Y. Lin et al., “Microsoft COCO: Common Objects in
Context,” ECCV 2014. The negative examples cover general objects and scenes, not every non-rice image or field condition.
Held-out metrics are a screening check, not proof of general open-set rejection. The manifest and verifier metrics are
local under ignored `data/non_rice_gate/` and `backend/outputs/rice_gate/` folders.

Install the ML dependencies with `pip install -r ml/requirements.txt`; `pyarrow` reads the supplemental
Parquet image archive. After downloading both sources, prepare them with
`python -m ml.prepare_field_dataset --field-zip <path-to-field.zip> --india-parquet <path-to-india.parquet>`.
Train against the prepared set with
`python -m ml.train_transfer_learning --model mobilenetv3 --data-dir data/field_study`.
Downloaded sources, prepared images, and generated splits are local and excluded from git.

Put your rice leaf images here. Two layouts are supported (auto-detected):

**A. Class folders (the project splits them for you, leakage-safe)**
```
data/raw/bacterial_leaf_blight/*.jpg
data/raw/blast/*.jpg
data/raw/brown_spot/*.jpg
data/raw/sheath_blight/*.jpg
data/raw/tungro/*.jpg
```
Then run `python -m ml.dataset prepare --force` (or just start training - it prepares automatically).

**B. Already split**
```
data/train/<class>/*.jpg    data/validation/<class>/*.jpg    data/test/<class>/*.jpg
```
Folder names are normalised (`Brown Spot` = `brown_spot`). For a custom dataset, add a
`healthy` folder ONLY if you have real, labelled healthy-leaf images.

## Legacy five-class dataset source

The original five-class image set was obtained from the
[Philippines Rice Diseases dataset on Kaggle](https://www.kaggle.com/datasets/shrupyag001/philippines-rice-diseases),
version 6, published by Shruti Agarwal for the Omdena Local Chapter project. The source is licensed under
**GNU AGPL-3.0**. Only the primary `resized_raw_images` images for the five project classes are used; other
diseases are excluded. Source labels `rice_blast` and `tungro_virus` are normalized to `blast` and `tungro`.

The downloaded dataset and generated train/validation/test splits are local data and are excluded from git by
the repository's `.gitignore`. The Kaggle dataset page contains the source description and license.
