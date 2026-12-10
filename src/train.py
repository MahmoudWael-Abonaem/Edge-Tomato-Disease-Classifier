import copy
import json
import torch
import mlflow
import argparse
import tempfile
import matplotlib
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader
from src.utils import load_config, resolve_path
from torchvision import datasets, models, transforms
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

matplotlib.use("Agg")

# Parses optional command-line overrides using defaults from config.yaml.
def parse_args(config: dict):
    train_cfg = config["training"]
    mlflow_cfg = config["mlflow"]
    paths_cfg = config["paths"]

    parser = argparse.ArgumentParser(description="Train MobileNetV3-Small Tomato Disease Classifier")
    parser.add_argument("--experiment-name", type=str, default=mlflow_cfg["experiment_name"])
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--enable-system-metrics", action="store_true")
    parser.add_argument("--data-dir", type=str, default=str(resolve_path(paths_cfg["data_dir"])))
    parser.add_argument("--output-dir", type=str, default=str(resolve_path(paths_cfg["models_dir"])))
    parser.add_argument("--batch-size", type=int, default=train_cfg["batch_size"])
    parser.add_argument("--epochs-s1", type=int, default=train_cfg["epochs_stage1"])
    parser.add_argument("--epochs-s2", type=int, default=train_cfg["epochs_stage2"])
    parser.add_argument("--freeze-until", type=int, default=train_cfg["freeze_until"])
    parser.add_argument("--lr-s1", type=float, default=train_cfg["lr_stage1"])
    parser.add_argument("--lr-backbone", type=float, default=train_cfg["lr_backbone"])
    parser.add_argument("--lr-head", type=float, default=train_cfg["lr_head"])
    parser.add_argument("--weight-decay", type=float, default=train_cfg["weight_decay"])
    parser.add_argument("--dropout", type=float, default=train_cfg["dropout"])
    parser.add_argument("--seed", type=int, default=train_cfg["seed"])
    return parser.parse_args()

# Fixes NumPy and PyTorch random seeds for reproducible training runs.
def set_random_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

# Builds MobileNetV3-Small with ImageNet pretrained weights and a custom classification head.
def build_mobilenet_v3_small(num_classes: int = 2, dropout: float = 0.2) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[2] = nn.Dropout(p=dropout, inplace=True)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model

# Configures trainable layers for Stage 1 (head only) or Stage 2 (partial unfreeze) and returns parameter counts.
def configure_trainable_layers(model: nn.Module, stage: int, freeze_until: int = 8):
    if stage == 1:
        for param in model.features.parameters():
            param.requires_grad = False
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif stage == 2:
        for block_idx, block in enumerate(model.features):
            is_trainable = block_idx >= freeze_until
            for param in block.parameters():
                param.requires_grad = is_trainable
        for param in model.classifier.parameters():
            param.requires_grad = True

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total_params, trainable_params

# Renders and saves the test confusion matrix as a PNG image.
def save_confusion_matrix_plot(conf_matrix: np.ndarray, class_names: list, output_path: Path):
    ConfusionMatrixDisplay(conf_matrix, display_labels=class_names).plot(cmap="Blues", values_format="d")
    plt.title("Test Set Confusion Matrix")
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()

# Executes one training or validation epoch while keeping frozen backbone blocks in eval mode.
def run_epoch(model, loader, loss_fn, optimizer, device, is_train: bool, freeze_until: int = 0):
    if is_train:
        model.train()
        # Keep frozen blocks in eval mode so their BatchNorm running statistics do not drift.
        for block in model.features[:freeze_until]:
            block.eval()
    else:
        model.eval()

    cumulative_loss, correct_count, sample_count = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = loss_fn(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            cumulative_loss += loss.item() * images.size(0)
            _, predictions = logits.max(1)
            sample_count += targets.size(0)
            correct_count += predictions.eq(targets).sum().item()

    return cumulative_loss / sample_count, 100.0 * correct_count / sample_count

# Runs one training stage, logs epoch metrics to MLflow, and saves the lowest validation-loss weights.
def run_training_stage(stage: int, epochs: int, model, loaders: tuple, loss_fn, optimizer, scheduler, freeze_until: int, device, state: dict):
    train_loader, val_loader = loaders
    for epoch_idx in range(epochs):
        state["global_epoch"] += 1
        global_epoch = state["global_epoch"]

        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer, device, is_train=True, freeze_until=freeze_until)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, None, device, is_train=False)

        lr_backbone = optimizer.param_groups[0]["lr"] if len(optimizer.param_groups) > 1 else 0.0
        lr_head = optimizer.param_groups[-1]["lr"]
        if scheduler is not None:
            scheduler.step()

        mlflow.log_metrics(
            {
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "lr_head": lr_head,
                "lr_backbone": lr_backbone,
                "stage": stage,
            },
            step=global_epoch,
        )

        if val_loss < state["best_val_loss"]:
            state["best_val_loss"] = val_loss
            state["best_val_acc"] = val_acc
            state["best_epoch"] = global_epoch
            state["best_weights"] = copy.deepcopy(model.state_dict())

        print(
                f"Epoch {global_epoch:02d} (S{stage} {epoch_idx + 1:02d}/{epochs:02d}) | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%"
             )

# Computes softmax class probabilities and ground-truth labels for all samples in a DataLoader.
def predict_probabilities(model, loader, device):
    model.eval()
    probabilities, targets = [], []
    with torch.no_grad():
        for images, labels in loader:
            batch_probs = torch.softmax(model(images.to(device)), dim=1).cpu().numpy()
            probabilities.extend(batch_probs)
            targets.extend(labels.numpy())
    return np.array(probabilities), np.array(targets)

# Orchestrates two-stage training, test evaluation, artifact generation, and MLflow logging.
def main():
    config = load_config()
    args = parse_args(config)
    set_random_seeds(args.seed)

    img_dim = config["dataset"]["img_size"]
    img_size = (img_dim, img_dim)
    positive_class = config["dataset"]["positive_class"]
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ["train", "val", "test"]:
        if not (data_dir / split_name).exists():
            raise RuntimeError(f"'{data_dir / split_name}' not found. Run 'python -m src.pipeline' first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=config["inference"]["imagenet_mean"], std=config["inference"]["imagenet_std"],),
        ]
    )

    train_dataset = datasets.ImageFolder(data_dir / "train", transform=eval_transform)
    val_dataset = datasets.ImageFolder(data_dir / "val", transform=eval_transform)
    test_dataset = datasets.ImageFolder(data_dir / "test", transform=eval_transform)
    class_names = train_dataset.classes

    for dataset in [train_dataset, val_dataset, test_dataset]:
        if tuple(dataset[0][0].shape[-2:]) != img_size:
            raise RuntimeError(f"Images must be {img_dim}x{img_dim}, found {tuple(dataset[0][0].shape[-2:])}.")

    # Apply inverse class-frequency weighting to handle class imbalance during training.
    class_counts = np.bincount(train_dataset.targets)
    class_weights = torch.tensor(
        len(train_dataset.targets) / (len(class_counts) * class_counts),
        dtype=torch.float32,
        device=device,
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    pin_memory = device.type == "cuda"
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=pin_memory, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=pin_memory)

    mlflow.set_tracking_uri(f"sqlite:///{resolve_path(config['mlflow']['db_path'])}")
    if args.enable_system_metrics:
        mlflow.enable_system_metrics_logging()
    mlflow.set_experiment(args.experiment_name)

    run_name = args.run_name or f"mbv3_s1-{args.epochs_s1}_s2-{args.epochs_s2}_frz{args.freeze_until}_lr{args.lr_backbone}"

    with mlflow.start_run(run_name=run_name) as run:
        model = build_mobilenet_v3_small(num_classes=len(class_names), dropout=args.dropout).to(device)
        total_params, stage1_trainable = configure_trainable_layers(model, stage=1)
        num_backbone_blocks = len(model.features)

        mlflow.log_params(
            {
                "architecture": "mobilenet_v3_small",
                "data_dir": str(data_dir),
                "augmentation": "offline in src/pipeline.py (train split only)",
                "img_size": f"{img_dim}x{img_dim}",
                "batch_size": args.batch_size,
                "epochs_stage1": args.epochs_s1,
                "epochs_stage2": args.epochs_s2,
                "total_epochs": args.epochs_s1 + args.epochs_s2,
                "freeze_until_block": args.freeze_until,
                "lr_stage1_head": args.lr_s1,
                "lr_stage2_backbone": args.lr_backbone,
                "lr_stage2_head": args.lr_head,
                "weight_decay": args.weight_decay,
                "dropout": args.dropout,
                "seed": args.seed,
                "device": str(device),
                "total_params": total_params,
                "stage1_trainable_params": stage1_trainable,
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
                "test_samples": len(test_dataset),
                "positive_class": positive_class,
                "class_mapping": json.dumps(train_dataset.class_to_idx),
            }
        )

        train_state = {
            "global_epoch": 0,
            "best_epoch": 0,
            "best_val_loss": float("inf"),
            "best_val_acc": 0.0,
            "best_weights": copy.deepcopy(model.state_dict()),
        }

        print(f"\n--- Stage 1: Head Warm-up ({args.epochs_s1} epochs) ---")
        stage1_optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.lr_s1, weight_decay=args.weight_decay)
        run_training_stage(1, args.epochs_s1, model, (train_loader, val_loader), loss_fn, stage1_optimizer, None, num_backbone_blocks, device, train_state)

        print(f"\n--- Stage 2: Fine-Tuning Blocks {args.freeze_until}..{num_backbone_blocks - 1} + Head ({args.epochs_s2} epochs) ---")
        _, stage2_trainable = configure_trainable_layers(model, stage=2, freeze_until=args.freeze_until)
        mlflow.log_param("stage2_trainable_params", stage2_trainable)

        backbone_params = [param for param in model.features.parameters() if param.requires_grad]
        param_groups = [{"params": model.classifier.parameters(), "lr": args.lr_head}]
        if backbone_params:
            param_groups.insert(0, {"params": backbone_params, "lr": args.lr_backbone})

        stage2_optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(stage2_optimizer, T_max=max(1, args.epochs_s2), eta_min=1e-6)
        run_training_stage(2, args.epochs_s2, model, (train_loader, val_loader), loss_fn, stage2_optimizer, scheduler, args.freeze_until, device, train_state)

        model.load_state_dict(train_state["best_weights"])
        test_probs, test_targets = predict_probabilities(model, test_loader, device)
        test_preds = np.argmax(test_probs, axis=1)

        report_dict = classification_report(test_targets, test_preds, target_names=class_names, digits=4, output_dict=True)
        pos_metrics = report_dict[positive_class]
        macro_metrics = report_dict["macro avg"]
        test_accuracy = report_dict["accuracy"] * 100.0
        conf_matrix = confusion_matrix(test_targets, test_preds)

        checkpoint_path = output_dir / "mobilenetv3_tomato_150x150.pth"
        torch.save(
            {
                "model_state_dict": model.cpu().state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
                "img_size": img_size,
                "best_epoch": train_state["best_epoch"],
                "test_accuracy": test_accuracy,
            },
            checkpoint_path,
        )
        model_size_mb = checkpoint_path.stat().st_size / (1024 * 1024)

        mlflow.log_metrics(
            {
                "best_val_loss": train_state["best_val_loss"],
                "best_val_accuracy": train_state["best_val_acc"],
                "best_epoch": train_state["best_epoch"],
                "test_accuracy": test_accuracy,
                "test_precision_diseased": pos_metrics["precision"] * 100.0,
                "test_recall_diseased": pos_metrics["recall"] * 100.0,
                "test_f1_diseased": pos_metrics["f1-score"] * 100.0,
                "test_precision_macro": macro_metrics["precision"] * 100.0,
                "test_recall_macro": macro_metrics["recall"] * 100.0,
                "test_f1_macro": macro_metrics["f1-score"] * 100.0,
                "model_size_mb": model_size_mb,
                "misclassified_count": int(np.sum(test_preds != test_targets)),
            }
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            cm_path = Path(tmp_dir) / "confusion_matrix.png"
            save_confusion_matrix_plot(conf_matrix, class_names, cm_path)
            mlflow.log_artifact(str(cm_path), artifact_path="plots")

        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoint")

        print(f"\nBest Val Loss:  {train_state['best_val_loss']:.4f} (Epoch {train_state['best_epoch']})")
        print(f"Test Accuracy:  {test_accuracy:.2f}%")
        print(f"Model Size:     {model_size_mb:.2f} MB")
        print(f"MLflow Run ID:  {run.info.run_id}")

if __name__ == "__main__":
    main()
