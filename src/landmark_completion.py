"""Fit a 2D landmark completion model and measure its effect on saved SiLT classifiers."""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.create_masked_test import MASKING_PERCENTAGES, masked_landmark_indices
from src.dataloader.czech_slr_dataset import CzechSLRDataset
from src.evaluate_metrics import (
    CHECKPOINT_PATH,
    NUM_LANDMARKS,
    TEST_DATA_PATHS,
    TEST_DIR,
    calculate_metrics,
    load_model,
)


MASKED_CHECKPOINT = Path("out-checkpoints/WLASL100_SiLT_masked20/WLASL100_SiLT_masked20_best.pth")
MISSING_COORDINATE = -0.5  # Original CSV pairs (0, 0) after centering.
MASK_COUNTS = tuple(int(NUM_LANDMARKS * rate / 100 + 0.5) for rate in MASKING_PERCENTAGES)


def originally_observed(clip):
    return ~(clip == MISSING_COORDINATE).all(dim=-1)


class LandmarkCompletion(nn.Module):
    """Estimate coordinates and detection status for hidden landmarks in each frame."""

    def __init__(self):
        super().__init__()
        features = 3 * NUM_LANDMARKS
        self.network = nn.Sequential(
            nn.Linear(features, 192),
            nn.GELU(),
            nn.Linear(192, 192),
            nn.GELU(),
            nn.Linear(192, features),
        )

    def forward(self, clip, masked):
        visible = originally_observed(clip) & ~masked
        coordinates = clip.masked_fill(~visible.unsqueeze(-1), 0)
        features = torch.cat((coordinates.flatten(start_dim=1), visible.float()), dim=1)
        output = self.network(features).reshape(-1, NUM_LANDMARKS, 3)
        return output[..., :2], output[..., 2]

    def complete(self, clip, masked):
        coordinates, detection_logits = self(clip, masked)
        estimates = coordinates.masked_fill(detection_logits.unsqueeze(-1) < 0, MISSING_COORDINATE)
        return torch.where(masked.unsqueeze(-1), estimates, clip)


def load_clips(path):
    dataset = CzechSLRDataset(path, mediapipe=True, n_landmarks=NUM_LANDMARKS)
    clips = [dataset[index][0].float() for index in range(len(dataset))]
    return clips, dataset.labels


def training_batch(clips, generator, device):
    masks = []
    for clip in clips:
        rate_index = torch.randint(len(MASK_COUNTS), (), generator=generator).item()
        indices = torch.randperm(NUM_LANDMARKS, generator=generator)[:MASK_COUNTS[rate_index]]
        mask = torch.zeros(NUM_LANDMARKS, dtype=torch.bool)
        mask[indices] = True
        masks.append(mask.expand(len(clip), -1))

    return torch.cat(clips).to(device), torch.cat(masks).to(device)


def reconstruction_loss(completion, clips, masks):
    observed = originally_observed(clips)
    coordinates, detection_logits = completion(clips, masks)
    targets = observed & masks
    position_loss = F.smooth_l1_loss(
        coordinates[targets], clips[targets], beta=0.05, reduction="sum"
    ) / max(2 * int(targets.sum()), 1)
    detection_loss = F.binary_cross_entropy_with_logits(
        detection_logits[masks], observed[masks].float()
    )
    return position_loss + 0.1 * detection_loss


def fit_completion(completion, data_dir, checkpoint, epochs, seed, device):
    print("Loading training and validation clips", flush=True)
    training_clips, _ = load_clips(data_dir / "WLASL100_train.csv")
    validation_clips, _ = load_clips(data_dir / "WLASL100_val.csv")
    loader_generator = torch.Generator().manual_seed(seed)
    mask_generator = torch.Generator().manual_seed(seed + 1)
    train_loader = DataLoader(
        training_clips, batch_size=24, shuffle=True, generator=loader_generator, collate_fn=list
    )
    val_loader = DataLoader(validation_clips, batch_size=24, collate_fn=list)
    optimizer = torch.optim.AdamW(completion.parameters(), lr=0.001)
    best_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        completion.train()
        total_train_loss = 0.0
        for clips in train_loader:
            inputs, masks = training_batch(clips, mask_generator, device)
            optimizer.zero_grad()
            loss = reconstruction_loss(completion, inputs, masks)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        completion.eval()
        validation_generator = torch.Generator().manual_seed(2026)
        with torch.inference_mode():
            val_loss = sum(
                reconstruction_loss(completion, *training_batch(clips, validation_generator, device)).item()
                for clips in val_loader
            ) / len(val_loader)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            torch.save(completion.state_dict(), checkpoint)
        print(f"Epoch {epoch:02d}  train {total_train_loss / len(train_loader):.5f}  "
              f"validation {val_loss:.5f}", flush=True)
    print(f"Best validation loss {best_loss:.5f} at epoch {best_epoch}", flush=True)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def compare(completion, classifiers, data_dir, output_dir, device):
    clean_clips, clean_labels = load_clips(data_dir / TEST_DATA_PATHS["Normal"])
    results = []
    reconstruction = []

    for condition, rate in zip(TEST_DATA_PATHS, (0, *MASKING_PERCENTAGES)):
        print(f"Evaluating {condition}", flush=True)
        if rate:
            clips, labels = load_clips(data_dir / TEST_DATA_PATHS[condition])
            indices = masked_landmark_indices(len(clips), rate)
            if labels != clean_labels:
                raise ValueError(f"{condition} labels do not match the clean test split")
        else:
            clips, labels = clean_clips, clean_labels
            indices = (() for _ in clips)

        predictions = {(model, variant): [] for model in classifiers for variant in ("direct", "completed")}
        direct_error = completed_error = 0.0
        target_coordinates = 0
        for clip, reference, selected in zip(clips, clean_clips, indices):
            clip, reference = clip.to(device), reference.to(device)
            mask = torch.zeros_like(clip[..., 0], dtype=torch.bool)
            mask[:, list(selected)] = True
            if rate and (torch.count_nonzero(clip[mask]) or not torch.equal(clip[~mask], reference[~mask])):
                raise ValueError(f"{condition} data does not match the expected test mask")
            # The model finds hidden landmarks from the input itself (zero in every frame).
            # The known test mask above is used only to check the data and score errors.
            detected = (clip == 0).all(dim=-1).all(dim=0).expand_as(mask)
            completed = completion.complete(clip, detected) if rate else clip

            if rate:
                targets = mask & originally_observed(reference)
                observed_reference = reference[targets]
                direct_error += (clip[targets] - observed_reference).abs().sum().item()
                completed_error += (completed[targets] - observed_reference).abs().sum().item()
                target_coordinates += observed_reference.numel()

            for name, model in classifiers.items():
                direct = model(clip).argmax(dim=-1).item()
                restored = model(completed).argmax(dim=-1).item() if rate else direct
                predictions[name, "direct"].append(direct)
                predictions[name, "completed"].append(restored)

        for (model, variant), guesses in predictions.items():
            metrics = calculate_metrics(labels, guesses)
            results.append({"condition": condition, "model": model, "input": variant,
                            "samples": len(labels), **metrics})
            print(f"  {model:12} {variant:10} accuracy {metrics['accuracy']:.2%}", flush=True)
        if rate:
            reconstruction.append({
                "condition": condition,
                "target_coordinates": target_coordinates,
                "direct_mae": direct_error / target_coordinates,
                "completed_mae": completed_error / target_coordinates,
            })

    write_rows(output_dir / "classification_metrics.csv", results)
    write_rows(output_dir / "reconstruction_metrics.csv", reconstruction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("out-img/WLASL100_landmark_completion"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("out-checkpoints/WLASL100_landmark_completion"))
    parser.add_argument("--baseline-checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--masked-checkpoint", type=Path, default=MASKED_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=379)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint_dir / "landmark_completion.pth"
    completion = LandmarkCompletion().to(device)
    fit_completion(completion, args.data_dir, checkpoint, args.epochs, args.seed, device)
    completion.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    completion.eval()
    classifiers = {
        "baseline": load_model(args.baseline_checkpoint, device),
        "mask_trained": load_model(args.masked_checkpoint, device),
    }
    compare(completion, classifiers, args.data_dir, args.output_dir, device)
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
