# Tomato Disease Classifier (150x150 px)

Lightweight binary image classifier (`Healthy` vs `Diseased`) built with **MobileNetV3-Small** for real-time CPU inference on tightly cropped `150x150` px tomato images. The trained PyTorch checkpoint is exported to **ONNX** and **OpenVINO IR** (`3.12 MB`) for low-latency CPU deployment.

## Project structure

```text
configs/
    config.yaml                          all paths, dataset, training, inference, and MLflow settings
data/
    dataset_150x150/                     150x150 train/val/test splits (created by src/pipeline.py)
models/
    mobilenetv3_tomato_150x150.pth       final PyTorch checkpoint (freeze_8, created by src/train.py)
    mobilenetv3_tomato_150x150.onnx      exported ONNX model (created by src/export.py)
    mobilenetv3_tomato_150x150.xml       exported OpenVINO IR graph (created by src/export.py)
    mobilenetv3_tomato_150x150.bin       exported OpenVINO IR weights (created by src/export.py)
src/
    __init__.py                          package marker
    pipeline.py                          downloads, deduplicates, splits, augments (training set  only), and resizes the dataset to 150x150
    train.py                             runs two-stage MobileNetV3-Small training, evaluation, and MLflow logging
    export.py                            exports the PyTorch checkpoint to ONNX and OpenVINO IR
    inference.py                         runs OpenVINO CPU single-image inference and benchmarks latency/throughput
    utils.py                             config loading and project-root path resolution
mlflow.db                                MLflow SQLite tracking database
mlruns/                                  MLflow run artifacts (plots, reports, checkpoints)
Technical_Report.docx                    technical write-up covering dataset curation, training, and failure analysis
requirements.txt
README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## How to run

Run the commands from the project root folder, in this order:

```bash
python -m src.pipeline
python -m src.train
python -m src.export
python -m src.inference
```

| Step | What it does | What it creates |
|---|---|---|
| `src.pipeline` | Downloads `nexuswho/tomatofruits`, removes exact duplicates and label conflicts, splits the data using 70/15/15 split, augments training set only, and resizes all images to `150x150` | `data/dataset_150x150/` |
| `src.train` | Trains MobileNetV3-Small in two stages (head warm-up + partial fine-tuning with `freeze_until=8`), evaluates on test, and logs metrics/plots to MLflow | `models/mobilenetv3_tomato_150x150.pth`, `mlflow.db`, `mlruns/` |
| `src.export` | Converts the trained PyTorch checkpoint to **ONNX** and then to **OpenVINO IR** | `models/mobilenetv3_tomato_150x150.onnx`, `.xml`, `.bin` |
| `src.inference` | Compiles the **OpenVINO IR** model for CPU (`LATENCY` mode) and reports test metrics, inference latency/image, theoretical max throughput, and model size | Console evaluation & benchmark summary |

The trained and exported models are already included in `models/`.

## Experiments

Two training runs are logged to MLflow along with their confusion matrices and metrics:
- **`freeze_8`** *(selected model)*: Keeps the first 8 MobileNetV3-Small backbone blocks (`features[0..7]`) frozen during Stage 2 fine-tuning and trains only the deeper blocks (`features[8..12]`) plus the classifier head.
- **`unfreeze_all`**: Unfreezes all 13 backbone blocks (`features[0..12]`) plus the classifier head during Stage 2 fine-tuning.

To inspect the experiments:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open `http://127.0.0.1:5000` in a browser.

## Results

Evaluated on **232 held-out test images** (`99` Diseased, `133` Healthy) from the MD5-deduplicated `nexuswho/tomatofruits` dataset (`1,556` unique images total; `3,276` augmented training images, `232` validation images):

### Model & Deployment Format Comparison

| Run / Format | Accuracy | Diseased Precision | Diseased Recall | Diseased F1 | Misclassified | Size on Disk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`unfreeze_all`** (PyTorch `.pth`) | 78.45% | 71.68% | **81.82%** | 76.42% | 50 / 232 | 5.93 MB |
| **`freeze_8`** *(Selected, PyTorch `.pth`)* | 81.90% | 78.79% | 78.79% | 78.79% | 42 / 232 | 5.93 MB |
| **`freeze_8`** (**OpenVINO IR** FP16 `.xml`+`.bin`) | **82.33%** | **79.59%** | 78.79% | **79.19%** | — | **3.12 MB** |

*(Exported **ONNX** model size: `5.81 MB` -> **OpenVINO IR** FP16: **`3.12 MB`**, a ~47% size reduction from PyTorch `.pth`.)*

### Edge CPU Benchmark (**OpenVINO** `LATENCY` Mode)

- **Hardware:** Intel Core i5-10300H @ 2.50 GHz (4 cores / 8 threads)
- **Average Inference Latency:** **`1.540 ms / image`** (`1.37–1.69 ms` across runs)
- **Theoretical Max Throughput:** **`649.4 images/sec`**
