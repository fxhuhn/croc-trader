from pathlib import Path

import yaml

from app.config import settings


def test_ranking_yaml_config_loads_valid_rules() -> None:
    """Verifies that ranking_yaml exists and parses into non-empty rule entries."""
    ranking_path = settings.get_path("ranking_yaml")
    assert ranking_path.exists(), f"Missing ranking_yaml file: {ranking_path}"

    data = yaml.safe_load(ranking_path.read_text(encoding="utf-8"))
    assert isinstance(data, list | dict)

    rules = data.get("ranking_2026", []) if isinstance(data, dict) else data
    assert isinstance(rules, list)
    assert len(rules) > 0
    for rule in rules:
        assert isinstance(rule, dict)
        assert "Signal" in rule
        assert "Exit" in rule


def test_no_scratch_or_db_files_in_root() -> None:
    """Governance Guard: Ensures no .db, .db-wal, or .db-shm files exist in repository root."""
    root_dir = Path(__file__).resolve().parent.parent.parent.parent
    db_files = list(root_dir.glob("*.db*"))
    invalid_root_files = [f.name for f in db_files if f.name != "trading.db"]
    assert not invalid_root_files, (
        f"Forbidden database/WAL files found in repository root: {invalid_root_files}. "
        "Databases must be stored in data/ or temporary test directories."
    )
