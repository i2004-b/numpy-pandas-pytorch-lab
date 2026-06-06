from pathlib import Path


def is_virtualenv_active(sys_prefix, sys_base_prefix):
    """
    TODO:
    Return True when sys_prefix differs from sys_base_prefix.

    In a real script you would call this with:
        import sys
        is_virtualenv_active(sys.prefix, sys.base_prefix)
    """
    raise NotImplementedError


def venv_python_path(project_root, platform="posix"):
    """
    TODO:
    Return the expected Python executable path inside .venv.

    For platform="posix", return project_root/.venv/bin/python.
    For platform="windows", return project_root/.venv/Scripts/python.exe.
    """
    raise NotImplementedError


def safe_install_command(requirements_file="requirements.txt"):
    """
    TODO:
    Return the recommended command as a list of tokens:
    ["python", "-m", "pip", "install", "-r", requirements_file]
    """
    raise NotImplementedError


def environment_report(python_executable, sys_prefix, sys_base_prefix):
    """
    TODO:
    Return a dictionary with:
    - python_executable
    - sys_prefix
    - sys_base_prefix
    - in_virtualenv
    """
    raise NotImplementedError

