import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .coral import coral_loss
from .data import ANGLE, SPLIT_SEED, loader, training_sets
from .models import SmallCNN

RUN = Path(os.environ.get("RUN_DIR", "runs"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def accuracy(model, batches):
    model.eval()
    correct = 0
    for x, y in batches:
        correct += (model(x.to(DEVICE)).argmax(1).cpu() == y).sum().item()
    return correct / len(batches.dataset)


def fit(method, lr, weight, epochs, datasets):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = SmallCNN().to(DEVICE)
    if method != "source":
        model.load_state_dict(torch.load(RUN / "source_only.pt", map_location=DEVICE,
                                         weights_only=True))
    train, val, target = datasets
    batches = loader(train, 64, shuffle=True)
    validation = loader(val, 512)
    targets = loader(target, 64, shuffle=True,
                     seed=1) if target is not None else None
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best = -1
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        if targets is not None:
            target_iter = iter(targets)
        for x, y in batches:
            logits = model(x.to(DEVICE))
            loss = cross_entropy(logits, y.to(DEVICE))
            if weight:
                try:
                    xt, = next(target_iter)
                except StopIteration:
                    target_iter = iter(targets)
                    xt, = next(target_iter)
                loss = loss + weight * coral_loss(logits, model(xt.to(DEVICE)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = accuracy(model, validation)
        print(
            f"{method} lr={lr} lambda={weight} epoch={epoch} val={score:.4f}", flush=True)
        history.append(score)
        # CHANGED: CORAL keeps the last epoch (fixed 5 epochs)
        if method == "coral" or score > best:
            best, best_epoch = score, epoch
            state = {k: v.detach().cpu().clone()
                     for k, v in model.state_dict().items()}
    report = dict(lr=lr, weight=weight, epoch=best_epoch, validation=best,
                  validation_history=history, seconds=time.monotonic() - started)
    return state, report


def run(method):
    # Fixed grids. Earliest epoch, then first grid entry, wins a tie.
    # CORAL: lambda = 0 is a control (same training, no CORAL loss); it is saved but never selected.
    configs = {"source": [(0.001, 0), (0.0003, 0)],
               "reference": [(0.0001, 0)],
               # CHANGED: grid + control
               "coral": [(0.0001, w) for w in (0, 0.01, 0.1, 1, 10)]}
    names = {"source": "source_only",
             "reference": "supervised_reference", "coral": "coral"}
    RUN.mkdir(parents=True, exist_ok=True)
    data = training_sets(method)
    trials = []
    best = -1
    for lr, weight in configs[method]:
        state, report = fit(method, lr, weight,
                            10 if method == "source" else 5, data)
        trials.append(report)
        if method == "coral":
            torch.save(state, RUN / f"coral_lambda_{weight}.pt")
        if method == "coral" and weight == 0:          # ADDED: the control is never selected
            continue
        if report["validation"] > best:
            best, selected, winner = report["validation"], report, state
    name = names[method]
    torch.save(winner, RUN / f"{name}.pt")
    device = torch.cuda.get_device_name() if DEVICE.type == "cuda" else platform.machine()
    summary = dict(selected=selected, trials=trials, hardware=device, torch=str(torch.__version__),
                   seed=0, split_seed=SPLIT_SEED, batch_size=64, angle=ANGLE)
    (RUN / f"{name}.json").write_text(json.dumps(summary, indent=2))
