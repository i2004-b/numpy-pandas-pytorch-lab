# 00 Virtual Environments

## Concept Overview

A virtual environment is an isolated Python workspace for one project. It has its own
Python executable and package installation directory, so installing `numpy`, `pandas`,
`torch`, or `pytest` for this repo does not change every other Python project on your
machine.

Think of it as a project-local toolbox:

- system Python: the Python installed globally on your machine
- virtual environment: a folder that points to a Python interpreter and stores packages for
  one project
- activated environment: your shell is currently using that project-local Python and pip

## Why This Matters In Real ML/Backend Projects

ML projects often depend on specific versions of NumPy, Pandas, PyTorch, Scikit-Learn, and
other libraries. Without a virtual environment, one project can accidentally break another
by upgrading or downgrading shared packages.

Backend and ML engineering teams use environments to make projects reproducible:

- local development uses a project environment
- CI installs from a dependency file
- production jobs install pinned or managed dependencies
- teammates can recreate the same setup

## Key Vocabulary

- interpreter: the Python executable that runs your code
- dependency: a package your project needs
- virtual environment: isolated project-specific Python environment
- `venv`: Python's built-in virtual environment module
- activation: shell setup that puts the virtual environment first on your `PATH`
- `pip`: Python package installer
- `requirements.txt`: dependency list commonly installed by pip

## Step-By-Step Walkthrough

From the repo root:

```bash
python3 -m venv .venv
```

This creates a `.venv/` directory. The dot keeps it visually tucked away, and `.gitignore`
prevents committing it.

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Your prompt may change. Now these commands should point inside `.venv`:

```bash
which python
which pip
python -m pip --version
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run tests:

```bash
python -m pytest
```

Leave the environment:

```bash
deactivate
```

## Why Use `python -m pip`?

`python -m pip install ...` means "use pip from this exact Python interpreter." That avoids
confusion when your machine has several Python and pip commands.

## What Does Activation Actually Do?

Activation changes shell environment variables so `.venv/bin` appears early on your `PATH`.
When you type `python`, your shell finds `.venv/bin/python` before the system Python.

You can also run the virtual environment Python without activating:

```bash
.venv/bin/python -m pytest
```

That is useful in scripts, Makefiles, and CI jobs.

## Common Mistakes

- Creating the environment outside the project and forgetting where it lives.
- Installing packages before activation, then wondering why imports still fail.
- Running `pip` from one Python and `python` from another.
- Committing `.venv/` to git.
- Deleting `.venv/` and forgetting to reinstall dependencies.

## Exercises List

- Identify whether code is running inside a virtual environment.
- Build a platform-aware path to the virtual environment Python executable.
- Explain which command installs dependencies safely.
- Read environment metadata as a debugging habit.

## Expected Learning Outcomes

- You can explain what a virtual environment is.
- You can create, activate, use, and deactivate a virtual environment.
- You can verify which Python interpreter is running.
- You understand why project dependencies should be isolated.

## Recommended Follow-Up Mini-Project

No mini-project yet. Continue to `lessons/00_python_project_setup`, then start NumPy.

