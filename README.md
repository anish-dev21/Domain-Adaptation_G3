# Domain-Adaptation_G3

Trustworthy AI seminar project testing whether unlabelled rotated MNIST images improve digit classification compared with a source-only CNN, with supervised fine-tuning as a reference.

> This structure and these conventions are a first proposal and may change as the project develops.

## Project

- **Source domain:** MNIST
- **Target domain:** rotated MNIST (angle to be decided)
- **Model:** small CNN trained from scratch
- **Adaptation method:** Deep CORAL

Three models are compared:

| Model | Uses |
|---|---|
| Source-only | source images with labels |
| Deep CORAL | source images with labels + target images without labels |
| Supervised reference | target images with labels (reference only, not unsupervised adaptation) |

## Repository structure

```
src/                       shared code: defines functions and the model
  data.py                  data split, rotation, paired test sets, data loaders
  models.py                small CNN
  coral.py                 CORAL loss
  evaluate.py              accuracy, per-class accuracy, confusion matrix, bootstrap
scripts/                   runnable scripts
  get_mnist.py             download MNIST (adapted from the course material)
  train_source.py          train the source-only model
  angle_sweep.py           source-only accuracy at several rotation angles
  train_coral.py           train the Deep CORAL model
  train_reference.py       train the supervised reference
tests/
  test_coral.py            hand-worked check of the CORAL loss
jobs/
  run.sh                   cluster job script (adapted from the course's StudentBatch.sh)
domain_adaptation.ipynb    main notebook: results, tables, figures
runs_log.md                log of cluster runs, for the compute report
```

## Conventions (proposed)

- Each script keeps its work in functions, with a small `if __name__ == "__main__":` block at the end, so the notebook can import and reuse the same functions.
- Scripts are run from the repository root as modules, e.g. `python -m scripts.train_source`.
- Code uses the GPU when available and falls back to the CPU otherwise.
- Seeds are fixed and recorded.
- Outputs (checkpoints, summaries) go to `results/`. This folder and the MNIST data are not committed.

## Data

MNIST is not committed. Download it once per machine:

- Laptop (from the repository root): `python scripts/get_mnist.py --data-dir data`
- Cluster login node: `python3 scripts/get_mnist.py --data-dir ~/cluster-course/data/mnist`

## How to run

To be completed.

## References

- Gulrajani & Lopez-Paz, *In Search of Lost Domain Generalization*, ICLR 2021
- Sun & Saenko, *Deep CORAL: Correlation Alignment for Deep Domain Adaptation*, 2016