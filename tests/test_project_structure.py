from pathlib import Path


def test_required_folders_exist():
    root = Path(__file__).resolve().parents[1]
    for folder in ["data", "notebooks", "src", "models", "api", "app", "reports", "tests"]:
        assert (root / folder).is_dir()
