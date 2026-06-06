from pathlib import Path


def is_virtualenv_active(sys_prefix, sys_base_prefix):
    """A venv changes sys.prefix while sys.base_prefix points at the base install."""
    return Path(sys_prefix) != Path(sys_base_prefix)


def venv_python_path(project_root, platform="posix"):
    """Build the expected path to the venv Python executable."""
    root = Path(project_root)
    if platform == "windows":
        return root / ".venv" / "Scripts" / "python.exe"
    if platform == "posix":
        return root / ".venv" / "bin" / "python"
    raise ValueError("platform must be 'posix' or 'windows'")


def safe_install_command(requirements_file="requirements.txt"):
    """Use python -m pip so pip belongs to the Python interpreter you are using."""
    return ["python", "-m", "pip", "install", "-r", requirements_file]


def environment_report(python_executable, sys_prefix, sys_base_prefix):
    """Return the basic metadata to inspect when dependency imports are confusing."""
    return {
        "python_executable": str(python_executable),
        "sys_prefix": str(sys_prefix),
        "sys_base_prefix": str(sys_base_prefix),
        "in_virtualenv": is_virtualenv_active(sys_prefix, sys_base_prefix),
    }

