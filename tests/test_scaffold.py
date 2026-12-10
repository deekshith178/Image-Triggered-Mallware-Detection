import os
import importlib
import pytest

def test_package_imports():
    """Verify that all core modules can be imported without error."""
    packages = [
        "app",
        "app.classical",
        "app.spatial_dl",
        "app.jpeg_dl",
        "app.ensemble",
        "app.explain",
    ]
    for pkg in packages:
        mod = importlib.import_module(pkg)
        assert mod is not None

def test_directory_structure():
    """Verify that required workspace directories exist."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    required_dirs = ["app", "models", "data", "tests"]
    for dir_name in required_dirs:
        path = os.path.join(base_dir, dir_name)
        assert os.path.isdir(path), f"Required directory missing: {dir_name}"

def test_requirements_file_exists():
    """Verify that requirements.txt exists and is non-empty."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    req_path = os.path.join(base_dir, "requirements.txt")
    assert os.path.isfile(req_path), "requirements.txt does not exist"
    assert os.path.getsize(req_path) > 0, "requirements.txt is empty"
