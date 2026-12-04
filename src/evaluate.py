"""Final evaluation on the official paired test images."""

import csv
import json

import numpy as np
import torch

from .data import dataset, images
from .models import SmallCNN
from .training import DEVICE, RUN


@torch.no_grad()
def predict(model, x):
    return torch.cat([model(batch.to(DEVICE)).argmax(1).cpu()
                      for batch in x.split(512)]).numpy()


# Models to evaluate (file name without .pt).
# coral = the selected CORAL model; coral_lambda_0 = the control (same training, no CORAL loss);
# the other coral_lambda_* files show how the result depends on lambda (sensitivity).
NAMES = ["source_only", "coral_lambda_0", "coral", "supervised_reference",
         "coral_lambda_0.01", "coral_lambda_0.1", "coral_lambda_1", "coral_lambda_10"]

# Paired comparisons on the rotated test set: (model a, model b) -> accuracy(a) - accuracy(b)
COMPARISONS = [("coral", "source_only"),
               # CORAL's own effect, beyond extra training
               ("coral", "coral_lambda_0"),
               # effect of extra training alone
               ("coral_lambda_0", "source_only"),
               ("supervised_reference", "source_only")]


def main():
    models = {}
    for name in NAMES:
        model = SmallCNN().to(DEVICE)
        model.load_state_dict(torch.load(RUN / f"{name}.pt", map_location=DEVICE,
                                         weights_only=True))
        models[name] = model.eval()
    test = dataset(train=False)
    y = test.targets.numpy()
    upright, rotated = images(test.data), images(test.data, rotated=True)
    records = {"id": np.arange(len(y)), "label": y}
    scores, target_correct = {}, {}
    for name, model in models.items():
        src, tgt = predict(model, upright), predict(model, rotated)
        records[f"{name}_upright"], records[f"{name}_rotated"] = src, tgt
        target_correct[name] = (tgt == y).astype(int)
        cm = np.bincount(10 * y + tgt, minlength=100).reshape(10, 10)
        scores[name] = dict(source_accuracy=float((src == y).mean()),
                            target_accuracy=float((tgt == y).mean()),
                            per_class=(cm.diagonal() /
                                       cm.sum(axis=1)).tolist(),
                            confusion_true_rows=cm.tolist())

    # Paired bootstrap: the same 5000 resamples of the test images for every comparison.
    differences = np.column_stack(
        [target_correct[a] - target_correct[b] for a, b in COMPARISONS])
    rng = np.random.default_rng(0)
    draws = np.empty((5000, len(COMPARISONS)))
    for start in range(0, len(draws), 50):
        ids = rng.integers(len(y), size=(50, len(y)))
        draws[start:start+50] = differences[ids].mean(axis=1)
    comparisons = {}
    for i, (a, b) in enumerate(COMPARISONS):
        d = differences[:, i]
        comparisons[f"{a} - {b}"] = dict(
            gain=float(d.mean()), ci95=np.quantile(draws[:, i], [.025, .975]).tolist(),
            fixes=int((d == 1).sum()), regressions=int((d == -1).sum()),
            changed=int((records[f"{a}_rotated"] != records[f"{b}_rotated"]).sum()))

    with (RUN / "predictions.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(records)
        writer.writerows(zip(*records.values()))
    report = json.dumps(
        dict(models=scores, paired_rotated=comparisons), indent=2)
    (RUN / "evaluation.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
