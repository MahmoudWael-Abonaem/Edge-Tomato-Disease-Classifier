import cv2
import hashlib
import argparse
import kagglehub
import numpy as np

from tqdm import tqdm
from pathlib import Path
from scipy.sparse import csr_matrix
from collections import defaultdict
from scipy.spatial.distance import cdist
from src.utils import load_config, resolve_path
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TRAIN_AUGMENTATIONS = {
    "rot90_bright_up": lambda img: cv2.convertScaleAbs(np.rot90(img, 1), alpha=1.3),
    "rot180_bright_down": lambda img: cv2.convertScaleAbs(np.rot90(img, 2), alpha=0.7),
}

# Parses optional command-line overrides using defaults from config.yaml.
def parse_args(config: dict):
    dataset_cfg = config["dataset"]
    parser = argparse.ArgumentParser(description="Build deduplicated 150x150 tomato train/val/test dataset")
    parser.add_argument("--kaggle-dataset", type=str, default=dataset_cfg["kaggle_slug"])
    parser.add_argument("--data-dir", type=str, default=str(resolve_path(config["paths"]["data_dir"])))
    parser.add_argument("--near-dup-threshold", type=float, default=dataset_cfg["near_dup_threshold"])
    parser.add_argument("--seed", type=int, default=dataset_cfg["seed"])
    return parser.parse_args()

# Collects unique images by MD5 hash and removes exact duplicates and conflicting labels.
def collect_unique_images(raw_root: Path, class_map: dict):
    hash_groups = defaultdict(list)
    for class_dir in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        if class_dir.name not in class_map:
            raise RuntimeError(f"Unexpected class folder '{class_dir.name}', expected one of {list(class_map)}")
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() not in VALID_EXTENSIONS:
                continue
            md5_hash = hashlib.md5(image_path.read_bytes()).hexdigest()
            hash_groups[md5_hash].append((image_path, class_map[class_dir.name]))

    total_images = sum(len(group) for group in hash_groups.values())
    unique_samples, redundant_copies, conflict_groups, conflict_files = [], 0, 0, 0

    for md5_hash, group in hash_groups.items():
        # Drop images that appear under multiple classes to prevent label noise.
        if len({label for _, label in group}) > 1:
            conflict_groups += 1
            conflict_files += len(group)
            continue
        redundant_copies += len(group) - 1
        unique_samples.append((group[0][0], group[0][1], md5_hash))

    class_summary = ", ".join(
        f"{cls}={sum(sample[1] == cls for sample in unique_samples)}"
        for cls in sorted({sample[1] for sample in unique_samples})
    )
    print(f"Images found:                   {total_images}")
    print(f"Redundant exact copies removed: {redundant_copies}")
    print(f"Label-conflict groups dropped:  {conflict_groups} ({conflict_files} files)")
    print(f"Unique images kept:             {len(unique_samples)} ({class_summary})")
    return unique_samples

# Loads one image and resizes it to the target resolution using area or linear interpolation.
def resize_image(image_path: Path, target_size: tuple) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None or image.size == 0:
        raise ValueError(f"Cannot read image: {image_path}")

    height, width = image.shape[:2]
    interpolation = cv2.INTER_AREA if (height > target_size[1] or width > target_size[0]) else cv2.INTER_LINEAR
    return cv2.resize(image, target_size, interpolation=interpolation)

# Clusters visually near-identical images so related samples stay inside the same split.
def cluster_near_duplicates(unique_samples: list, threshold: float) -> np.ndarray:
    if threshold <= 0:
        return np.arange(len(unique_samples))

    thumbnails = np.array(
        [cv2.resize(cv2.imread(str(sample[0])), (16, 16), interpolation=cv2.INTER_AREA).ravel() for sample in unique_samples],
        dtype=np.float32,
    )
    distances = cdist(thumbnails, thumbnails, "cityblock") / thumbnails.shape[1]
    np.fill_diagonal(distances, np.inf)
    _, group_ids = connected_components(csr_matrix(distances < threshold), directed=False)
    return group_ids

# Assigns samples into stratified 70/15/15 train/val/test splits without splitting near-duplicate groups.
def assign_dataset_splits(unique_samples: list, group_ids: np.ndarray, seed: int) -> list:
    labels = np.array([sample[1] for sample in unique_samples])
    splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)

    split_names = [None] * len(unique_samples)
    for fold_idx, (_, indices) in enumerate(splitter.split(np.zeros(len(labels)), labels, group_ids)):
        split_name = "train" if fold_idx < 14 else "val" if fold_idx < 17 else "test"
        for sample_idx in indices:
            split_names[sample_idx] = split_name
    return split_names

# Resizes and saves images to their split folders while augmenting only the training split.
def save_split_images(unique_samples: list, split_names: list, output_dir: Path, target_size: tuple):
    saved_counts = defaultdict(int)

    for idx, ((source_path, label, _), split_name) in enumerate(
        tqdm(list(zip(unique_samples, split_names)), desc=f"Saving ({target_size[0]}x{target_size[1]})")
    ):
        resized_image = resize_image(source_path, target_size)
        split_class_dir = output_dir / split_name / label
        split_class_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(split_class_dir / f"{idx:05d}.png"), resized_image)
        saved_counts[(split_name, label)] += 1

        # Augment only the training split so validation and test sets remain untouched.
        if split_name == "train":
            for suffix, augment_fn in TRAIN_AUGMENTATIONS.items():
                augmented_image = np.ascontiguousarray(augment_fn(resized_image))
                cv2.imwrite(str(split_class_dir / f"{idx:05d}_{suffix}.png"), augmented_image)
                saved_counts[(split_name, label)] += 1

    return saved_counts

# Runs the full dataset preparation pipeline: download, deduplicate, split, augment, resize, and save.
def main():
    config = load_config()
    args = parse_args(config)
    dataset_cfg = config["dataset"]

    target_size = (dataset_cfg["img_size"], dataset_cfg["img_size"])
    output_dir = Path(args.data_dir)
    if output_dir.exists():
        raise RuntimeError(f"'{output_dir}' already exists. Delete it or choose another --data-dir.")

    print(f"Downloading '{args.kaggle_dataset}' via kagglehub...")
    raw_root = Path(kagglehub.dataset_download(args.kaggle_dataset)) / dataset_cfg["source_subdir"]
    if not raw_root.exists():
        raise RuntimeError(f"Raw folder not found: {raw_root}")

    unique_samples = collect_unique_images(raw_root, dataset_cfg["class_map"])
    group_ids = cluster_near_duplicates(unique_samples, args.near_dup_threshold)
    split_names = assign_dataset_splits(unique_samples, group_ids, args.seed)

    saved_counts = save_split_images(unique_samples, split_names, output_dir, target_size)

    class_names = sorted({sample[1] for sample in unique_samples})
    print(f"\n{'split':6s} " + " ".join(f"{cls:>8s}" for cls in class_names))
    for split_name in ["train", "val", "test"]:
        print(f"{split_name:6s} " + " ".join(f"{saved_counts[(split_name, cls)]:8d}" for cls in class_names))
    print(f"\nDone -> {output_dir}")

if __name__ == "__main__":
    main()
