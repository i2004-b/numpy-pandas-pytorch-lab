import importlib.util
import os
from pathlib import Path

import pytest


def load_module():
    target = os.environ.get("LAB_TEST_TARGET", "exercises")
    path = Path(__file__).resolve().parents[1] / f"{target}.py"
    spec = importlib.util.spec_from_file_location(f"virtual_envs_{target}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_detects_virtual_environment():
    m = load_module()
    assert m.is_virtualenv_active("/project/.venv", "/usr/local/python") is True
    assert m.is_virtualenv_active("/usr/local/python", "/usr/local/python") is False


def test_builds_platform_specific_python_paths():
    m = load_module()
    assert m.venv_python_path("/repo", platform="posix") == Path("/repo/.venv/bin/python")
    assert m.venv_python_path("/repo", platform="windows") == Path("/repo/.venv/Scripts/python.exe")
    with pytest.raises(ValueError):
        m.venv_python_path("/repo", platform="other")


def test_safe_install_command_and_report():
    m = load_module()
    assert m.safe_install_command("requirements-dev.txt") == [
        "python",
        "-m",
        "pip",
        "install",
        "-r",
        "requirements-dev.txt",
    ]
    report = m.environment_report("/repo/.venv/bin/python", "/repo/.venv", "/usr/local/python")
    assert report["in_virtualenv"] is True
    assert report["python_executable"] == "/repo/.venv/bin/python"

