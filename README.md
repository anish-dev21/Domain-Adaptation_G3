# Domain-Adaptation_G3

Trustworthy AI seminar project, TU Braunschweig, WiSe 2026/27, Group 3, Project 4.

Can unlabelled target images help a model recover accuracy when its inputs change? We train a small CNN on upright MNIST digits, evaluate it on rotated digits, and use Deep CORAL to adapt it with unlabelled rotated images. Supervised fine-tuning provides a reference for how well the same architecture can perform when target labels are available.

## Project

- **Source domain:** upright MNIST digits.
- **Target domain:** MNIST digits rotated 45° counterclockwise using nearest-neighbour interpolation and black fill. We fixed this angle before running the experiments.
- **Model:** a small CNN trained from scratch on the source domain.
- **Adaptation method:** Deep CORAL applied to the model’s ten output logits.

| Model | Training data and procedure | Model selection |
|---|---|---|
| Source-only | Train from scratch on labelled upright digits | Source validation |
| Control (λ = 0) | Continue training the source-only checkpoint for five epochs on labelled upright digits | Source validation for checkpoint selection; excluded from CORAL λ selection |
| Deep CORAL | Start from the source-only checkpoint and train with labelled upright digits and unlabelled rotated digits | Source validation |
| Supervised reference | Start from the source-only checkpoint and fine-tune on labelled rotated digits | Target validation |

The control measures how much accuracy changes from five additional epochs of source training alone.

The 60,000 MNIST training images are split into four disjoint sets: 30,000 for source training, 5,000 for source validation, 20,000 for target adaptation, and 5,000 for target validation. Only the supervised reference uses target labels during training and validation. Final evaluation uses the same 10,000 official test images in upright and rotated form.

## Results

The plots, tables, and analysis are in [`domain_adaptation_MNIST.ipynb`](domain_adaptation_MNIST.ipynb). The notebook loads saved experiment results from `runs/` and uses local MNIST data to display example digits. It runs on a laptop CPU without retraining the models.

### Section 3: Rotation angle sweep

We evaluated the saved source-only CNN on the same **5,000 source-validation images** at seven counterclockwise rotation angles from 0° to 90°. Accuracy fell from **99.0% at 0°** to **51.8% at 45°**, a drop of **47.2 percentage points**, and reached **13.12% at 90°**.

The sweep illustrates the baseline’s sensitivity to rotation. The target angle for the model comparison was already fixed at 45°. Section 3 reads the sweep results from [`runs/angle_sweep.json`](runs/angle_sweep.json).

### Final model comparison

The main run (seed 0) produced the following accuracies on the **10,000 official test images**:

| Model | Upright test accuracy | 45° test accuracy |
|---|---:|---:|
| Source-only | 98.80% | 49.79% |
| Control (λ = 0) | 99.01% | 51.72% |
| Deep CORAL | 99.12% | 58.07% |
| Supervised reference | 82.96% | 97.69% |

Deep CORAL gained **6.35 percentage points** over the extra-training control on rotated test digits, with a paired bootstrap 95% interval of **5.74 to 6.97 points**. The notebook also reports per-class accuracy, confusion matrices, individual prediction changes, and variation across five training seeds.

## How to run

### 1. View the notebook on a laptop

From the repository root, create a Python environment:

```bash
python -m venv .venv
```

Activate it on **macOS or Linux**:

```bash
source .venv/bin/activate
```

Or activate it in **Windows PowerShell**:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies, download MNIST, and open the notebook:

```bash
python -m pip install -r requirements.txt notebook
python scripts/get_mnist.py --data-dir data/mnist
python -m notebook domain_adaptation_MNIST.ipynb
```

The notebook sets `MNIST_ROOT` to `data/mnist`. Run the cells from top to bottom.

### 2. Prepare the IAI cluster environment

The default cluster layout is:

```text
~/p4/
  Domain-Adaptation_G3/     this repository
  data/mnist/               MNIST data
  envs/                     Python environment built by prepare_env.sh
```

On the login node, run once:

```bash
export STUDENT_ROOT="$HOME/p4"
mkdir -p "$STUDENT_ROOT"
cd "$STUDENT_ROOT"
git clone https://github.com/anish-dev21/Domain-Adaptation_G3.git
cd Domain-Adaptation_G3
python3 scripts/get_mnist.py --data-dir "$STUDENT_ROOT/data/mnist"

setup=$(sbatch --parsable jobs/prepare_env.sh)
sbatch --dependency=afterok:$setup jobs/p4_job.sh unittest tests.test_coral
```

If your repository, MNIST data, and environment are already under `~/cluster-course`, use `export STUDENT_ROOT="$HOME/cluster-course"` in your SSH session before submitting jobs. Run the following commands from the repository root after setup succeeds.

### 3. Reproduce the angle sweep

The repository includes the trained source-only checkpoint and its run summary. To reproduce Section 3 using those files:

```bash
sbatch jobs/p4_job.sh scripts.angle_sweep
```

With the default run directory, the script reads `runs/source_only.pt` and `runs/source_only.json`. It checks that upright accuracy matches the recorded source-validation result, then writes the seven angle results and elapsed time to `runs/angle_sweep.json`.

### 4. Retrain and evaluate the models

To reproduce the training pipeline, submit the jobs in order using Slurm dependencies:

```bash
a=$(sbatch --parsable jobs/p4_job.sh scripts.train_source)
b=$(sbatch --parsable --dependency=afterok:$a jobs/p4_job.sh scripts.train_coral)
c=$(sbatch --parsable --dependency=afterok:$b jobs/p4_job.sh scripts.train_reference)
sbatch --dependency=afterok:$c jobs/p4_job.sh src.evaluate
```

For the five-seed experiment, repeat the chain for seeds 0 through 4. Before submitting each chain, set `SEED` and `RUN_DIR` for that run, for example:

```bash
export SEED=0
export RUN_DIR="$PWD/runs/seeds/seed_$SEED"
```

To return to the default main run directory and seed in the same shell:

```bash
unset RUN_DIR SEED
```

Check queued or running jobs with `squeue -u "$USER"`. Use `sacct -j <job-id>` to see the final state and exit code.

## Repository structure

```text
src/
  data.py                      MNIST splits, rotation, and data loaders
  models.py                    Small CNN architecture
  coral.py                     CORAL loss
  training.py                  Training loop, model selection, and run summaries
  evaluate.py                  Test metrics, confusion matrices, and paired bootstrap

scripts/
  get_mnist.py                 Download MNIST
  train_source.py              Train the source-only model
  angle_sweep.py               Evaluate source-only accuracy on rotated validation digits
  train_coral.py               Train the CORAL grid and extra-training control
  train_reference.py           Train the supervised reference

tests/
  test_coral.py                Check the CORAL loss against a hand-worked example

jobs/
  prepare_env.sh               Build and verify the cluster Python environment
  p4_job.sh                    Run a Python module as a Slurm job
  run.sh                       Earlier stage runner

runs/
  *.pt                         Main-run model checkpoints
  source_only.json             Source-only training and selection summary
  coral.json                   CORAL grid and selection summary
  supervised_reference.json    Supervised-reference training and selection summary
  angle_sweep.json             Source-validation accuracy at seven rotation angles
  evaluation.json              Final test metrics and paired bootstrap comparisons
  predictions.csv              Per-image test predictions
  seeds/seed_0 ... seed_4/     Five-seed results, stored without model weights

domain_adaptation_MNIST.ipynb   Results notebook and compute report
domain_adaptation.ipynb         Original training launcher notebook
requirements.txt                Python dependencies
```

## Reproducibility

- Run experiment modules from the repository root, for example `python -m scripts.angle_sweep`.
- `SEED` sets the training seed and defaults to `0`. The data split always uses seed `0`, so the same images retain their roles across runs.
- Training uses fixed seeds and deterministic cuDNN settings. The training summaries record the hardware, PyTorch version, seed, Git commit, Slurm job ID, and timings.
- `RUN_DIR` selects the output directory and defaults to `runs/`. `MNIST_ROOT` points to the local MNIST data. The cluster job wrapper sets these paths inside the container.
- Section 12 of the results notebook reports the compute used for the main training run and the five-seed experiment.

## References

- Sun and Saenko. *Deep CORAL: Correlation Alignment for Deep Domain Adaptation*. ECCV Workshops, 2016.
- Gulrajani and Lopez-Paz. *In Search of Lost Domain Generalization*. ICLR, 2021.