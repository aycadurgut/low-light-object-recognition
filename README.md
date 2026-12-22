# Evaluating the Impact of Low-Light Image Enhancement on Object Recognition

**Istanbul Technical University · Advanced Topics in Image Analysis**

Ayça Durgut and Efe Kahraman

Does making a dark photograph easier to see also make its objects easier to recognize? We study this question on [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) by comparing the same objects before and after four image enhancement methods.

The project has two stages. The first prepares the data and selects one setting per enhancement method. The second will evaluate object recognition with a fixed classifier.

## Experimental design

ExDark contains 7,363 low-light images across 12 object classes and 10 lighting conditions. We start from the official training, validation and test splits. We check for duplicates, resize each image without changing its aspect ratio and adjust the annotated object boxes to match.

The default maximum image dimension is 640 pixels. Both sides of an object box must be at least 16 pixels after resizing. The notebook also measures the effect of using 960 and 1,280 pixels on small objects.

| Enhancement method | What changes | Configurations |
| --- | --- | ---: |
| Histogram equalization (HE) | Redistributes brightness across the image | 22 |
| Contrast limited adaptive histogram equalization (CLAHE) | Adjusts contrast within small regions | 84 |
| Gamma correction | Applies fixed or adaptive brightness curves | 40 |
| Retinex-based enhancement | Estimates illumination to reveal dark regions | 82 |
| **Total** | | **228** |

We screen all configurations on training images, then select one per method on validation images. Selection balances visibility, natural appearance and preservation of the original scene. Test images are reserved for evaluation. Each method processes the same resized original independently.

## Repository layout

| Path | Contents |
| --- | --- |
| `data/raw/` | Local ExDark images, annotations and official split list |
| `notebooks/` | Preprocessing, enhancement and subsequent classification work |
| `results/figures/` | Selected figures for the report |
| `results/tables/` | Selected tables for the report |
| `reports/` | Proposal, report and presentation |
| `ExDark_sonuclar/` | Local experiment outputs and checkpoints |

Git ignores the dataset and full experiment outputs. Copy only the figures and tables needed for the report into `results/`.

## Run the preprocessing notebook

Use Python 3.12 or 3.11. On macOS, open a terminal in the repository root and create a dedicated environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you use Python 3.11, replace `python3.12` with `python3.11` in the first command.

1. Place `01_ExDark_Preprocessing_LLE_Final.ipynb` in `notebooks/`. The shorter name `01_preprocessing_lle.ipynb` also works.
2. Open the repository folder in VS Code with the Python and Jupyter extensions installed. Open the notebook and choose `.venv` under **Select Kernel**.
3. Leave `PROJE = None` for automatic path detection. With `INDIR = True`, the notebook downloads missing ExDark files. The first run also needs internet access for the image quality models.
4. Set `PROVA = True` for a small trial or leave the default `PROVA = False` for the full experiment. Select **Run All**.

Both modes start by checking the full raw dataset. The trial uses a small sample for enhancement and writes to `ExDark_sonuclar/prova/`. A full run can take several hours. Plan for approximately 25 GB of free space. Rerunning with the same settings reuses verified intermediate results.

If automatic dataset download is unavailable, place `ExDark.zip`, `ExDark_Annno.zip` and `imageclasslist.txt` in `data/raw/`. The official [image archive](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset/tree/master/Dataset) and [annotations and split list](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset/tree/master/Groundtruth) are maintained by the dataset authors.

## Outputs and classification handoff

The notebook displays the comparisons inline and prints the final output directory. For classification, use the completed `FINAL_*` directory under `ExDark_sonuclar/tam/` that contains `HAZIR.json`.

| File | Purpose |
| --- | --- |
| `final_methods.json` | Selected settings and experiment metadata |
| `images.csv` | One row per image with paths to all five PNG versions |
| `objects.csv` | Object IDs, labels, splits, box coordinates and image paths |
| `test_metrics.csv` and `object_metrics.csv` | Quality measurements for full scenes and object crops |
| `summary.csv` and `pairwise.csv` | Quality changes, processing times and paired comparisons |

The planned classification stage will train on original low-light object crops and keep the trained model fixed. Each test object will be evaluated in all five versions using the same `object_id` and box coordinates. The target class comes from `label` in `objects.csv`.

We will report accuracy, macro F1, per-class precision and recall, and confusion matrices. We will also examine whether changes in image quality scores such as NIQE and BRISQUE predict changes in recognition performance.
