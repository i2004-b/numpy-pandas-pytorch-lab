from pathlib import Path # Instead of treating paths as plain text strings, it turns paths into smart objects


def is_virtualenv_active(sys_prefix, sys_base_prefix):
    """
    TODO:
    Return True when sys_prefix differs from sys_base_prefix.

    In a real script you would call this with:
        import sys
        is_virtualenv_active(sys.prefix, sys.base_prefix)
    """
    # raise NotImplementedError 
    return Path(sys_prefix) != Path(sys_base_prefix)


def venv_python_path(project_root, platform="posix"):
    """
    TODO:
    Return the expected Python executable path inside .venv.

    For platform="posix", return project_root/.venv/bin/python.
    For platform="windows", return project_root/.venv/Scripts/python.exe.
    """
    # Get the root object
    root = Path(project_root)

    # raise NotImplementedError
    if platform == "windows":
        return root / ".venv" / "Scripts" / "python.exe"
    if platform == "posix":
        return root / ".venv" / "bin" / "python"
    
    raise ValueError("Platform must be windows or posix")


def safe_install_command(requirements_file="requirements.txt"):
    """
    TODO:
    Return the recommended command as a list of tokens:
    ["python", "-m", "pip", "install", "-r", requirements_file]
    """
    # raise NotImplementedError
    return ["python", "-m", "pip", "install", "-r", requirements_file]




def environment_report(python_executable, sys_prefix, sys_base_prefix):
    """
    TODO:
    Return a dictionary with:
    - python_executable
    - sys_prefix
    - sys_base_prefix
    - in_virtualenv
    """
    # Return metadata
    return {
        "python_executable": str(python_executable),
        "sys_prefix": str(sys_prefix),
        "sys_base_prefix": str(sys_base_prefix),
        "in_virtualenv": is_virtualenv_active(sys_prefix, sys_base_prefix)
    }
    

