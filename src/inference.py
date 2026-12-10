import cv2
import time
import argparse
import numpy as np
import openvino as ov

from pathlib import Path
from src.utils import load_config, resolve_path

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# Parses optional command-line overrides for the OpenVINO model and test directory.
def parse_args(config: dict):
    paths_cfg = config["paths"]
    parser = argparse.ArgumentParser(description="OpenVINO CPU Inference & Benchmark on 150x150 Test Set")
    parser.add_argument("--model", type=str, default=str(resolve_path(paths_cfg["openvino_model"])))
    parser.add_argument("--test-dir", type=str, default=str(resolve_path(paths_cfg["test_dir"])))
    return parser.parse_args()

# Loads an image, resizes it to img_dim if needed, and normalizes it into an NCHW float32 tensor.
def preprocess_image(image_path: Path, img_dim: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    image_bgr = cv2.imread(str(image_path))
    if (image_bgr.shape[1], image_bgr.shape[0]) != (img_dim, img_dim):
        image_bgr = cv2.resize(image_bgr, (img_dim, img_dim), interpolation=cv2.INTER_AREA)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor_chw = (image_rgb.transpose(2, 0, 1) - mean) / std
    return np.expand_dims(tensor_chw, axis=0)

# Scans the test directory and returns sorted (image_path, class_index) pairs with class names.
def load_test_samples(test_dir: Path):
    class_names = sorted(directory.name for directory in test_dir.iterdir() if directory.is_dir())
    samples = [
        (image_path, label_idx)
        for label_idx, class_name in enumerate(class_names)
        for image_path in sorted((test_dir / class_name).iterdir())
        if image_path.suffix.lower() in VALID_EXTENSIONS
    ]
    return samples, class_names

# Computes accuracy, precision, recall, and F1-score for the positive class from a confusion matrix.
def compute_classification_metrics(conf_matrix: np.ndarray, positive_idx: int):
    tp = conf_matrix[positive_idx, positive_idx]
    fp = conf_matrix[:, positive_idx].sum() - tp
    fn = conf_matrix[positive_idx, :].sum() - tp

    accuracy = np.trace(conf_matrix) / conf_matrix.sum() * 100.0
    precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1_score

# Runs OpenVINO CPU inference across the test set and reports classification metrics, latency, and model size.
def main():
    config = load_config()
    args = parse_args(config)

    xml_path = Path(args.model)
    bin_path = xml_path.with_suffix(".bin")
    img_dim = config["dataset"]["img_size"]
    positive_class = config["dataset"]["positive_class"]
    warmup_runs = config["inference"]["warmup_runs"]

    mean = np.array(config["inference"]["imagenet_mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.array(config["inference"]["imagenet_std"], dtype=np.float32).reshape(3, 1, 1)

    samples, class_names = load_test_samples(Path(args.test_dir))
    positive_idx = class_names.index(positive_class)

    # Compile with LATENCY hint so OpenVINO automatically adapts threads and streams to the host CPU.
    core = ov.Core()
    compiled_model = core.compile_model(
        str(xml_path),
        "CPU",
        {ov.properties.hint.performance_mode(): ov.properties.hint.PerformanceMode.LATENCY},
    )
    infer_request = compiled_model.create_infer_request()

    dummy_input = np.zeros((1, 3, img_dim, img_dim), dtype=np.float32)
    for _ in range(warmup_runs):
        infer_request.infer([dummy_input])

    conf_matrix = np.zeros((len(class_names), len(class_names)), dtype=int)
    total_infer_seconds = 0.0

    for image_path, target_idx in samples:
        input_tensor = preprocess_image(image_path, img_dim, mean, std)
        start_time = time.perf_counter()
        infer_request.infer([input_tensor])
        predicted_idx = int(np.argmax(infer_request.get_output_tensor(0).data[0]))
        total_infer_seconds += time.perf_counter() - start_time
        conf_matrix[target_idx, predicted_idx] += 1

    accuracy, precision, recall, f1_score = compute_classification_metrics(conf_matrix, positive_idx)
    avg_latency_ms = (total_infer_seconds / len(samples)) * 1000.0
    max_throughput = 1000.0 / avg_latency_ms
    model_size_mb = (xml_path.stat().st_size + bin_path.stat().st_size) / (1024 * 1024)

    print(f"Accuracy:                   {accuracy:.2f}%")
    print(f"Precision ({positive_class}):       {precision:.2f}%")
    print(f"Recall ({positive_class}):          {recall:.2f}%")
    print(f"F1-Score ({positive_class}):        {f1_score:.2f}%")
    print(f"Confusion Matrix {class_names}:\n{conf_matrix}")
    print(f"Inference Time / Image:     {avg_latency_ms:.3f} ms (CPU)")
    print(f"Theoretical Max Throughput: {max_throughput:.1f} images/sec")
    print(f"Model Size on Disk:         {model_size_mb:.2f} MB")

if __name__ == "__main__":
    main()
