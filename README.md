# Domain-Adaptation_G3

Trustworthy AI seminar project (TU Braunschweig, WiSe 2026/27), group 3, P4. We test whether unlabelled rotated MNIST images improve digit classification compared with a source-only CNN, using Deep CORAL, with supervised fine-tuning as a reference.

## Project

- **Source domain:** MNIST, upright (the original images)
- **Target domain:** MNIST rotated by 45 degrees (counterclockwise, nearest-neighbour interpolation, black fill)
- **Model:** small CNN trained from scratch
- **Adaptation method:** Deep CORAL, applied to the logits as in the paper

| Model | Uses |
|---|---|
| Source-only | source images with labels |
| Control (lambda = 0) | source-only trained 5 more epochs, without CORAL and without rotated images |
| Deep CORAL | source images with labels + rotated images without labels |
| Supervised reference | starts from source-only, fine-tuned on rotated images with labels (reference only, not unsupervised) |

Settings are chosen on **source validation** only (no target labels), except for the supervised reference, which uses labelled target validation by design.
The control is never selected; it separates the effect of CORAL from the effect of extra training.

## Results

All results, plots and explanations are in **`domain_adaptation_MNIST.ipynb`**. It only loads the saved results from `runs/`, so it runs on a laptop CPU in seconds.

## How to run

### 1. View the results on a laptop (CPU only)

From the repository root:

```
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell
source .venv/bin/activate       # Linux or macOS (instead of the line above)
pip install -r requirements.txt
python scripts/get_mnist.py --data-dir data/mnist
jupyter notebook domain_adaptation_MNIST.ipynb
```

The notebook sets `MNIST_ROOT` to `data/mnist` itself.

### 2. Retrain on the IAI cluster

Everything goes into one folder, `~/p4`:

```
~/p4/
  Domain-Adaptation_G3/     this repository
  data/mnist/               MNIST
  envs/                     Python environment, built by prepare_env.sh
```

The job scripts look for these folders there. To use a different folder than `~/p4`, set it before submitting jobs, e.g. `export STUDENT_ROOT=~/myfolder`.

On the login node, once:

```bash
mkdir -p ~/p4 && cd ~/p4
git clone https://github.com/anish-dev21/Domain-Adaptation_G3.git
python3 Domain-Adaptation_G3/scripts/get_mnist.py --data-dir ~/p4/data/mnist
cd Domain-Adaptation_G3
setup=$(sbatch --parsable jobs/prepare_env.sh)
sbatch --dependency=afterok:$setup jobs/p4_job.sh unittest tests.test_coral
```

Train and evaluate (each job waits for the previous one):

```bash
a=$(sbatch --parsable jobs/p4_job.sh scripts.train_source)
b=$(sbatch --parsable --dependency=afterok:$a jobs/p4_job.sh scripts.train_coral)
c=$(sbatch --parsable --dependency=afterok:$b jobs/p4_job.sh scripts.train_reference)
sbatch --dependency=afterok:$c jobs/p4_job.sh src.evaluate
```

`p4_job.sh` sets `MNIST_ROOT` and passes `SEED` and `RUN_DIR` into the container. For the five seeds, the same chain runs once per seed with
`export SEED=$k RUN_DIR=$PWD/runs/seeds/seed_$k` before submitting.
Check jobs with `squeue -u $USER` and `sacct -j <job id>`.

## Repository structure

```
src/                           shared code (definitions)
  data.py                      data split, rotation, data loaders
  models.py                    small CNN
  coral.py                     CORAL loss
  training.py                  training loop, selection, run summaries
  evaluate.py                  test accuracy, per-class accuracy, confusion matrix, paired bootstrap
scripts/                       runnable entry points
  get_mnist.py                 download MNIST (adapted from the course material)
  train_source.py              train the source-only model
  train_coral.py               train the CORAL grid and the control
  train_reference.py           train the supervised reference
tests/
  test_coral.py                hand-worked checks of the CORAL loss
jobs/
  prepare_env.sh               build the Python environment on the cluster (adapted from the course PrepareVenv.sh)
  p4_job.sh                    run one module as a cluster job (adapted from the course StudentBatch.sh)
  run.sh                       older stage runner (not used by the cluster jobs above)
runs/                          saved results
  *.json, *.pt                 main run (seed 0): run summaries and model weights
  evaluation.json              test metrics and paired bootstrap comparisons
  predictions.csv              per-image test predictions of every model
  seeds/seed_0 ... seed_4/     the same pipeline with seeds 0 to 4 (no model weights)
domain_adaptation_MNIST.ipynb  results notebook
domain_adaptation.ipynb        first launcher notebook (runs training directly)
requirements.txt               packages for running the notebook locally
```

## Conventions

- Scripts are run from the repository root as modules, e.g. `python -m scripts.train_source`.
- Code uses the GPU when available and falls back to the CPU otherwise.
- Training is deterministic: fixed seeds and deterministic cuDNN. `SEED` (default 0) sets the training seed;
  the data split always uses seed 0.
- Outputs go to `runs/` (override with `RUN_DIR`). Each run summary records the hardware,
  torch version, seed, git commit, Slurm job ID and timings.
- MNIST is read from `MNIST_ROOT`. It is not stored in the repository; see How to run.

## References

- Sun and Saenko, *Deep CORAL: Correlation Alignment for Deep Domain Adaptation*, ECCV Workshops 2016
- Gulrajani and Lopez-Paz, *In Search of Lost Domain Generalization*, ICLR 2021