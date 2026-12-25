# Robot learning labs

One codebase for all labs. You write the files in `ml/`. All other code is provided.

| Folder | Contents | Who writes it |
|---|---|---|
| `ml/` | Models, training, inference and your pre-lab predictions | You |
| `common/` | Data, plots, logs, checkpoints and measurements | Provided |
| `labs/` | Scripts that call your code and print the report tables | Provided |
| `reports/` | Fillable PDF lab reports | You fill in the fields |
| `tests/` | The checks from the lab reports | Provided |

## Setup

1. Install PyTorch with GPU support from <https://pytorch.org/get-started/locally/>.
2. Install the rest: `pip install numpy matplotlib pymupdf pytest`.
3. Check the GPU: `python -c "import torch; print(torch.cuda.is_available())"`.

Run all commands from this folder.

## Lab 1

Each function in `ml/` has its inputs, outputs and shapes in the docstring. The method is for you to find in the papers.

| Part | You write | Check | Get results |
|---|---|---|---|
| A | `ml/kernel.py` | `pytest -k part_a` | `python -m labs.lab1.run_a` |
| B | `ml/tokenizer.py` | `pytest -k part_b` | `python -m labs.lab1.run_b` |
| C | `ml/attention.py`, `ml/transformer.py`, `ml/train.py`, `ml/generate.py` without the cache | `pytest -k part_c` | `python -m labs.lab1.run_c --name baseline --steps N --batch N --lr X` |
| D | The cache in your model and in `ml/generate.py` | `pytest -k part_d` | `python -m labs.lab1.run_d --name baseline` |

Also complete `ml/predictions.py`. It holds your pre-lab answers as code, and the checks compare your model with them.

A check that needs code you have not written yet shows as skipped.

Part C options: `--no-positions`, `--heads`, `--layers`, `--width`, `--context`, `--vocab`, `--seed`. Plots, logs and checkpoints go to `runs/`. The scripts print Markdown rows for the report.

## Reports

1. Open the PDF in `reports/` and type in the fields. Save it under the same name.
2. Run `python -m common.report 1` to make a copy with your plots from `runs/`.

Labs 2 to 11 have reports now. Their provided code is added before you start each lab, because it must match the interfaces that you choose in earlier labs.
