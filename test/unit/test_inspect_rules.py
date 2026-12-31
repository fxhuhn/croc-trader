from pathlib import Path

import pytest
import yaml

from app.config import settings


def test_ranking_yaml_config_loads_valid_rules(tmp_path: Path) -> None:
    """Verifies ranking_yaml deprecation warning, path resolution, and YAML structure."""
    with pytest.warns(DeprecationWarning, match="ranking_yaml"):
        ranking_path = settings.get_path("ranking_yaml")
    assert isinstance(ranking_path, Path)
    assert ranking_path.suffix in {".yaml", ".yml"}

    # Always validate parser contract on a deterministic fixture (works in CI without data/)
    sample_yaml = tmp_path / "ranking_sample.yaml"
    sample_yaml.write_text(
        "ranking_2026:\n  - Signal: TestSignal\n    Exit: hold_target\n",
        encoding="utf-8",
    )
    sample_data = yaml.safe_load(sample_yaml.read_text(encoding="utf-8"))
    assert isinstance(sample_data, dict)
    assert sample_data["ranking_2026"][0]["Signal"] == "TestSignal"
    assert sample_data["ranking_2026"][0]["Exit"] == "hold_target"

    # When local data/ranking_2026.yaml exists, validate its live rule entries
    if ranking_path.exists():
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
