# NumPy Pandas PyTorch Lab

`numpy-pandas-pytorch-lab` is a self-paced ML engineering practice repository. It teaches
NumPy, Pandas, Matplotlib, Scikit-Learn, and PyTorch through small explanations, runnable
starter code, tests, answer keys, debugging drills, mini-projects, and one capstone pipeline.

The emphasis is practical: load data, inspect shapes, clean messy tables, convert between
DataFrames, arrays, and tensors, train small models, evaluate them, and debug the kinds of
failures that show up in real ML/backend projects.

## Who This Is For

Use this repo if you already know Python basics and want stronger fluency with scientific
computing and ML project workflows. It is also designed for ML engineering and backend SWE
interview prep: the prompts repeatedly ask you to reason about data contracts, shape bugs,
preprocessing boundaries, leakage, training loops, and tests.

## Setup

```bash
cd numpy-pandas-pytorch-lab
python3 -m venv .venv
source .venv/bin/activate
make install
```

If you do not want a virtual environment, install directly with:

```bash
python3 -m pip install -r requirements.txt
```

## Running Tests

The repo supports two testing modes:

```bash
make test
```

This validates the included `solutions.py` and `solution.py` files.

```bash
make test-exercises
```

This runs tests against unfinished starter files, which is useful while practicing and will
usually fail until you complete the TODOs.

Run focused tests with:

```bash
make test-numpy
make test-pandas
make test-pytorch
LAB_TEST_TARGET=exercises python3 -m pytest lessons/01_numpy_basics
```

## How To Use A Lesson

1. Read the lesson `README.md`.
2. Open `exercises.py`.
3. Fill in one TODO at a time.
4. Run that lesson's tests with `LAB_TEST_TARGET=exercises python3 -m pytest <lesson-folder>`.
5. Inspect failures, print shapes/dtypes/columns, and iterate.
6. Check `solutions.py` only after you have made a real attempt.

## Recommended Study Path

The primary path is cumulative and should be visible again in `docs/roadmap.md`:

1. NumPy basics
2. NumPy broadcasting and vectorization
3. Pandas data cleaning
4. Pandas grouping and merging
5. Pandas to NumPy conversion
6. Scikit-Learn baseline model
7. PyTorch tensors
8. PyTorch Dataset and DataLoader
9. PyTorch model and training loop
10. Pandas-to-PyTorch mini-project

Recommended first three lessons:

1. `lessons/00_virtual_environments`
2. `lessons/00_python_project_setup`
3. `lessons/01_numpy_basics`

Recommended first mini-project: `mini_projects/01_numpy_image_filters`.

## Estimated Timeline

For a multi-week pace, spend 45-90 minutes per lesson and 2-4 hours per mini-project.
NumPy, Pandas, and PyTorch are Priority 1. Scikit-Learn is Priority 2 because it ties
Pandas preprocessing to model baselines. Matplotlib is Priority 3 but still valuable for
diagnosing data and model behavior.

## How Answers Work

Every lesson and mini-project has an answer key:

- Lessons: `lessons/*/solutions.py`
- Mini-projects: `mini_projects/*/solution.py`
- Capstone: `capstone/solution/solution.py`

Do not look too early. The learning loop is failure, inspection, correction, then answer
comparison. The answer keys are intentionally nearby because hiding answers too deeply
usually creates friction instead of discipline.

## PyTorch Source Notes

The PyTorch lessons adapt ideas from official PyTorch tutorials, including the required
Colab resources and their matching official documentation pages:

- Quickstart: https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html
- Tensors: https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html
- Datasets and DataLoaders: https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
- Transforms: https://docs.pytorch.org/tutorials/beginner/basics/transforms_tutorial.html
- Build Model: https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
- Autograd: https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html
- Optimization: https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
- Save/Load/Run: https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html

See `docs/pytorch_sources.md` for the exact required source URLs and where each one is used.

The lesson exercises are original and project-style: tabular datasets, shape assertions,
CSV-backed custom datasets, training-loop helpers, and Pandas-to-PyTorch conversion.

## Mini-Projects And Capstone

Mini-projects combine skills across lessons. Use them after completing related modules.
The capstone asks you to build a mini ML experimentation pipeline:

- load messy tabular data with Pandas
- validate and clean it
- explore with Matplotlib
- engineer features with Pandas/NumPy
- train a Scikit-Learn baseline
- train a small PyTorch model
- compare metrics
- save outputs and reflect

## Working With Codex Or Another AI Assistant

Read `AGENTS.md` before asking an assistant for help. The assistant should tutor you
progressively: ask what you tried, give hints, ask shape/dtype questions, and reveal the
answer key only when you explicitly ask.
