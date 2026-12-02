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


def main():
    names = ["source_only", "coral", "supervised_reference"]
    models = {}
    for name in names:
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
                            per_class=(cm.diagonal() / cm.sum(axis=1)).tolist(),
                            confusion_true_rows=cm.tolist())
    differences = np.column_stack([target_correct[n] - target_correct["source_only"]
                                   for n in names[1:]])
    rng = np.random.default_rng(0)
    draws = np.empty((5000, 2))
    for start in range(0, len(draws), 50):
        ids = rng.integers(len(y), size=(50, len(y)))
        draws[start:start+50] = differences[ids].mean(axis=1)
    for i, name in enumerate(names[1:]):
        d = differences[:, i]
        scores[name]["paired_vs_source_only"] = dict(
            gain=float(d.mean()), ci95=np.quantile(draws[:, i], [.025, .975]).tolist(),
            fixes=int((d == 1).sum()), regressions=int((d == -1).sum()),
            changed=int((records[f"{name}_rotated"] != records["source_only_rotated"]).sum()))
    with (RUN / "predictions.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(records)
        writer.writerows(zip(*records.values()))
    report = json.dumps(scores, indent=2)
    (RUN / "evaluation.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
