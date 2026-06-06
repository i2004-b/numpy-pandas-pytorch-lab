from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_required_top_level_files_exist():
    for relative in [
        "README.md",
        "AGENTS.md",
        "pyproject.toml",
        "requirements.txt",
        "Makefile",
        "docs/roadmap.md",
        "docs/shape_reasoning_guide.md",
        "docs/debugging_guide.md",
    ]:
        assert (ROOT / relative).exists(), relative


def test_required_learning_path_is_documented():
    readme = (ROOT / "README.md").read_text()
    roadmap = (ROOT / "docs/roadmap.md").read_text()
    for phrase in [
        "NumPy basics",
        "NumPy broadcasting and vectorization",
        "Pandas data cleaning",
        "Pandas grouping and merging",
        "Pandas to NumPy conversion",
        "Scikit-Learn baseline model",
        "PyTorch tensors",
        "PyTorch Dataset and DataLoader",
        "PyTorch model and training loop",
        "Pandas-to-PyTorch mini-project",
    ]:
        assert phrase in readme
        assert phrase in roadmap


def test_all_lesson_answer_keys_exist():
    lesson_dirs = sorted(path for path in (ROOT / "lessons").iterdir() if path.is_dir())
    assert len(lesson_dirs) == 21
    for lesson in lesson_dirs:
        if lesson.name.startswith(("18_", "19_")):
            assert (lesson / "solution.py").exists()
            assert (lesson / "starter.py").exists()
        else:
            assert (lesson / "solutions.py").exists()
            assert (lesson / "exercises.py").exists()


def test_pytorch_lessons_reference_official_tutorials():
    for lesson in [
        "10_pytorch_tensors",
        "11_pytorch_datasets_dataloaders",
        "12_pytorch_transforms",
        "13_pytorch_autograd",
        "14_pytorch_building_models",
        "15_pytorch_training_loop",
        "16_pytorch_save_load_inference",
        "19_integration_pandas_pytorch",
    ]:
        text = (ROOT / "lessons" / lesson / "README.md").read_text()
        assert "Official PyTorch Tutorial Support" in text
        assert "pytorch.org/tutorials" in text or "colab.research.google.com" in text
