import datetime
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

torch.backends.cudnn.deterministic = True      # reproducible GPU results
torch.backends.cudnn.benchmark = False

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
    # training seed (default 0 = main run)
    seed = int(os.environ.get("SEED", "0"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = SmallCNN().to(DEVICE)
    if method != "source":
        model.load_state_dict(torch.load(RUN / "source_only.pt", map_location=DEVICE,
                                         weights_only=True))
    train, val, target = datasets
    batches = loader(train, 64, shuffle=True, seed=seed)
    validation = loader(val, 512)
    targets = loader(target, 64, shuffle=True, seed=seed +
                     1) if target is not None else None
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    epoch_log = []                                       # LOG: one entry per epoch
    best = -1
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_started = time.monotonic()                 # LOG
        sum_cls, sum_coral, steps = 0.0, 0.0, 0          # LOG
        if targets is not None:
            target_iter = iter(targets)
        for x, y in batches:
            logits = model(x.to(DEVICE))
            cls_loss = cross_entropy(logits, y.to(DEVICE))
            loss = cls_loss
            if weight:
                try:
                    xt, = next(target_iter)
                except StopIteration:
                    target_iter = iter(targets)
                    xt, = next(target_iter)
                c_loss = coral_loss(logits, model(xt.to(DEVICE)))
                loss = loss + weight * c_loss
                sum_coral += c_loss.item()               # LOG
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sum_cls += cls_loss.item()                   # LOG
            steps += 1                                   # LOG
        score = accuracy(model, validation)
        print(
            f"{method} lr={lr} lambda={weight} epoch={epoch} val={score:.4f}", flush=True)
        history.append(score)
        epoch_log.append(dict(                           # LOG
            epoch=epoch, val_accuracy=score, cls_loss=sum_cls / steps,
            coral_loss=(sum_coral / steps) if weight else None,
            seconds=time.monotonic() - epoch_started))
        # CORAL keeps the last epoch (fixed 5 epochs)
        if method == "coral" or score > best:
            best, best_epoch = score, epoch
            state = {k: v.detach().cpu().clone()
                     for k, v in model.state_dict().items()}
    report = dict(lr=lr, weight=weight, epoch=best_epoch, validation=best,
                  validation_history=history, epochs=epoch_log,      # LOG: epochs
                  seconds=time.monotonic() - started)
    return state, report


def run(method):
    # Fixed grids. Earliest epoch, then first grid entry, wins a tie.
    # CORAL: lambda = 0 is a control (same training, no CORAL loss); it is saved but never selected.
    configs = {"source": [(0.001, 0), (0.0003, 0)],
               "reference": [(0.0001, 0)],
               "coral": [(0.0001, w) for w in (0, 0.01, 0.1, 1, 10)]}
    names = {"source": "source_only",
             "reference": "supervised_reference", "coral": "coral"}
    started_utc = datetime.datetime.now(
        datetime.timezone.utc).isoformat()   # LOG
    started = time.monotonic()                                               # LOG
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
        if method == "coral" and weight == 0:          # the control is never selected
            continue
        if report["validation"] > best:
            best, selected, winner = report["validation"], report, state
    name = names[method]
    torch.save(winner, RUN / f"{name}.pt")
    device = torch.cuda.get_device_name() if DEVICE.type == "cuda" else platform.machine()
    summary = dict(method=method, selected=selected, trials=trials,
                   hardware=device, torch=str(torch.__version__),
                   seed=int(os.environ.get("SEED", "0")), split_seed=SPLIT_SEED, batch_size=64, angle=ANGLE,
                   job_id=os.environ.get(
                       "SLURM_JOB_ID"),                     # LOG
                   git_commit=os.environ.get(
                       "GIT_COMMIT"),                   # LOG
                   started_utc=started_utc,                                   # LOG
                   finished_utc=datetime.datetime.now(
                       datetime.timezone.utc).isoformat(),
                   total_seconds=time.monotonic() - started)                  # LOG
    (RUN / f"{name}.json").write_text(json.dumps(summary, indent=2))
