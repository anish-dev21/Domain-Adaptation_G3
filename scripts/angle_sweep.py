"""Evaluate the source-only checkpoint on rotated source-validation digits."""

import json
from time import perf_counter

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import rotate

from src.data import training_sets
from src.evaluate import predict
from src.models import SmallCNN
from src.training import DEVICE, RUN


def main():
    start = perf_counter()

    _, validation, _ = training_sets("source")
    images, labels = validation.tensors
    targets = labels.numpy()
    n_images = len(targets)

    model = SmallCNN().to(DEVICE)
    weights = torch.load(
        RUN / "source_only.pt",
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(weights)
    model.eval()

    source = json.loads((RUN / "source_only.json").read_text())
    expected_correct = round(source["selected"]["validation"] * n_images)
    results = []

    for angle in (0, 15, 30, 45, 60, 75, 90):
        inputs = images
        if angle != 0:
            inputs = rotate(
                images,
                angle,
                interpolation=InterpolationMode.NEAREST,
                fill=0,
            )

        predictions = predict(model, inputs)
        correct = int((predictions == targets).sum())
        accuracy = correct / n_images
        print(f"{angle:2d} degrees: {correct}/{n_images} = {accuracy:.2%}", flush=True)

        if angle == 0 and correct != expected_correct:
            raise ValueError(
                f"Upright check failed: expected {expected_correct} correct "
                f"predictions, got {correct}."
            )

        results.append({"angle": angle, "correct": correct, "accuracy": accuracy})

    report = {
        "model": "source_only",
        "split": "source_validation",
        "n_images": n_images,
        "results": results,
        "elapsed_seconds": round(perf_counter() - start, 2),
    }
    output = RUN / "angle_sweep.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()