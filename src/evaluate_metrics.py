import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.dataloader.czech_slr_dataset import CzechSLRDataset
from src.models.ExplainabTransformer import ExplainabTransformerwQuery

CHECKPOINT_PATH = Path("out-checkpoints/WLASL100_SiLT_baseline/checkpoint_v_15.pth")
TEST_DIR = Path("inputs/WLASL100/MediaPipe_data/x-y")
TEST_DATA_PATHS = {
    "Normal": "WLASL100_test.csv",
    "Masked_10": "masked_test/WLASL100_test_masked_10.csv",
    "Masked_20": "masked_test/WLASL100_test_masked_20.csv",
    "Masked_30": "masked_test/WLASL100_test_masked_30.csv",
}

NUM_CLASSES = 100
HIDDEN_DIM = 150
N_HEADS = 10
NUM_LANDMARKS = 75

def load_model(checkpoint_path, device):
    model = ExplainabTransformerwQuery(
        num_classes=NUM_CLASSES,
        hidden_dim=HIDDEN_DIM,
        n_heads=N_HEADS
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint.state_dict())

    model.to(device)
    model.eval()

    return model

def load_test_data(test_data_path):
    test_dataset = CzechSLRDataset(
        test_data_path,
        mediapipe=True,
        n_landmarks=NUM_LANDMARKS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False
    )

    return test_loader

def get_predictions(model, test_loader, device):
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.squeeze(0).to(device)

            outputs = model(inputs)
            prediction = torch.argmax(outputs, dim=-1).item()
            actual_label = labels.item()

            all_predictions.append(prediction)
            all_labels.append(actual_label)

    return all_predictions, all_labels


def calculate_metrics(all_labels, all_predictions):
    macro_options = {"average": "macro", "zero_division": 0}
    return {
        "accuracy": accuracy_score(all_labels, all_predictions),
        "macro_precision": precision_score(all_labels, all_predictions, **macro_options),
        "macro_recall": recall_score(all_labels, all_predictions, **macro_options),
        "macro_f1": f1_score(all_labels, all_predictions, **macro_options),
    }


def save_confusion_matrix(matrix, condition, model_name, output_dir):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(20, 18))
    plt.imshow(matrix, cmap="Blues", interpolation="nearest")

    plt.title(f"WLASL100 Confusion Matrix - {model_name} ({condition})")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.colorbar()

    output_path = output_dir / f"confusion_matrix_{condition}.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate SiLT on the four WLASL100 test sets")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH,
                        help="Checkpoint to evaluate (defaults to the original baseline)")
    parser.add_argument("--baseline-checkpoint", type=Path,
                        help="Evaluate a baseline checkpoint on the same test sets for comparison")
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR,
                        help="Directory containing WLASL100_test.csv and masked_test/")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                        help="Directory for metrics.csv and confusion matrices")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    checkpoints = {args.checkpoint.parent.name or args.checkpoint.stem: args.checkpoint}
    if args.baseline_checkpoint is not None:
        checkpoints = {"baseline": args.baseline_checkpoint, "mask_trained": args.checkpoint}
    models = {name: load_model(path, device) for name, path in checkpoints.items()}

    results = []
    for condition, relative_path in TEST_DATA_PATHS.items():
        test_loader = load_test_data(args.test_dir / relative_path)
        for name, model in models.items():
            print(f"\nEvaluating {name} on {condition}")
            predictions, labels = get_predictions(model, test_loader, device)
            metrics = calculate_metrics(labels, predictions)
            for metric, value in metrics.items():
                print(f"{metric:16} {value:.4f}")
            results.append({"model": name, "checkpoint": str(checkpoints[name]),
                            "condition": condition, "samples": len(labels), **metrics})

            matrix = confusion_matrix(labels, predictions, labels=np.arange(NUM_CLASSES))
            matrix_dir = args.output_dir / name if len(models) > 1 else args.output_dir
            matrix_dir.mkdir(parents=True, exist_ok=True)
            save_confusion_matrix(matrix, condition, name, matrix_dir)

        if args.baseline_checkpoint is not None:
            baseline, mask_trained = results[-2:]
            print("\nChange from baseline (percentage points)")
            for metric in metrics:
                change = 100 * (mask_trained[metric] - baseline[metric])
                print(f"{metric:16} {change:+.2f}")

    metrics_path = args.output_dir / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nMetrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
