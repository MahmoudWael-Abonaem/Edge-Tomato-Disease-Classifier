import torch
import argparse
import openvino as ov
import torch.nn as nn

from pathlib import Path
from torchvision import models
from src.utils import load_config, resolve_path

# Parses optional command-line overrides for model export paths.
def parse_args(config: dict):
    paths_cfg = config["paths"]
    parser = argparse.ArgumentParser(description="Export PyTorch checkpoint to ONNX and OpenVINO IR")
    parser.add_argument("--weights", type=str, default=str(resolve_path(paths_cfg["pytorch_model"])))
    parser.add_argument("--onnx-out", type=str, default=str(resolve_path(paths_cfg["onnx_model"])))
    parser.add_argument("--openvino-out", type=str, default=str(resolve_path(paths_cfg["openvino_model"])))
    return parser.parse_args()

# Reconstructs the trained MobileNetV3-Small model from a PyTorch checkpoint.
def load_pytorch_model(checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    num_classes = len(checkpoint["class_to_idx"])
    img_size = checkpoint.get("img_size", (150, 150))

    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, img_size

# Exports the PyTorch model to ONNX format and then converts it to OpenVINO IR (.xml + .bin).
def main():
    config = load_config()
    args = parse_args(config)

    checkpoint_path = Path(args.weights)
    onnx_path = Path(args.onnx_out)
    openvino_path = Path(args.openvino_out)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    openvino_path.parent.mkdir(parents=True, exist_ok=True)

    model, (height, width) = load_pytorch_model(checkpoint_path)
    dummy_input = torch.randn(1, 3, height, width)

    # Use legacy TorchScript ONNX exporter to avoid requiring onnxscript.
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    print(f"ONNX model saved to:     {onnx_path}")

    openvino_model = ov.convert_model(onnx_path)
    ov.save_model(openvino_model, openvino_path)
    print(f"OpenVINO model saved to: {openvino_path}")

if __name__ == "__main__":
    main()
