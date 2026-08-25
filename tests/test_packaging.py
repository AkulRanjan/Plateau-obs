"""Packaging contract.

These tests exist because the failure they guard against is invisible from a
source checkout and only appears once someone installs the wheel -- which is the
one situation nothing else in this suite exercises.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from plateau_breaker import __version__
from plateau_breaker.encoder import (
    PINNED_REVISION,
    _source_checkout_root,
    default_models_dir,
    pinned_revision,
    resolved_revision,
)

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"


def _pyproject_value(key: str) -> str:
    text = PYPROJECT.read_text(encoding="utf-8")
    match = re.search(rf'^{key}\s*=\s*"([^"]*)"', text, flags=re.MULTILINE)
    assert match is not None, f"{key} not found in pyproject.toml"
    return match.group(1)


def test_pinned_revision_constant_mirrors_pyproject():
    """The wheel ships the constant; pyproject is the maintainer-facing copy.

    scripts/pin_encoder.py --repin writes pyproject. If it ever forgets the
    constant, an installed Plateau would load a different revision than every
    published number was measured against, silently.
    """
    assert PINNED_REVISION == _pyproject_value("encoder_revision")


def test_version_is_single_sourced():
    """pyproject reads the version from the package, so there is one source."""
    text = PYPROJECT.read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in text
    assert 'version = { attr = "plateau_breaker.__version__" }' in text
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)


def test_encoder_model_id_mirrors_pyproject():
    from plateau_breaker.encoder import MODEL_ID

    assert MODEL_ID == _pyproject_value("encoder_model_id")


def test_source_checkout_is_detected_here():
    """This test runs from a checkout, so the repo root must be found."""
    assert _source_checkout_root() == ROOT


def test_models_dir_is_the_repo_models_dir_in_a_checkout(monkeypatch):
    monkeypatch.delenv("PLATEAU_MODELS_DIR", raising=False)
    assert default_models_dir() == ROOT / "models"


def test_env_override_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("PLATEAU_MODELS_DIR", str(tmp_path))
    assert default_models_dir() == tmp_path


def test_installed_layout_falls_back_to_user_cache(monkeypatch, tmp_path):
    """The bug this whole task existed to fix.

    With no pyproject above the package -- i.e. site-packages -- the old code
    resolved to ``site-packages/models``. It must resolve into a user cache.
    """
    monkeypatch.delenv("PLATEAU_MODELS_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(
        "plateau_breaker.encoder._source_checkout_root", lambda: None
    )
    resolved = default_models_dir()
    assert resolved == tmp_path / "plateau-breaker" / "models"
    assert "site-packages" not in str(resolved)


def test_resolved_revision_falls_back_to_the_constant(monkeypatch):
    """From a wheel the snapshot file never exists, so the fallback is the
    only thing that makes the encoder loadable at all."""
    monkeypatch.setattr("plateau_breaker.encoder.pinned_revision", lambda: None)
    assert resolved_revision() == PINNED_REVISION


def test_pinned_revision_still_reports_disk_truth():
    """check_env.py's drift detection depends on this NOT falling back."""
    on_disk = pinned_revision()
    assert on_disk is None or re.fullmatch(r"[0-9a-f]{40}", on_disk)


def test_py_typed_ships():
    import plateau_breaker

    marker = Path(plateau_breaker.__file__).parent / "py.typed"
    assert marker.exists(), "py.typed missing; downstream type checkers see nothing"


def test_license_file_exists():
    """pyproject declares Apache-2.0; the text has to actually be there."""
    license_file = ROOT / "LICENSE"
    assert license_file.exists()
    assert "Apache License" in license_file.read_text(encoding="utf-8")


def test_cli_entry_point_is_importable():
    from plateau_breaker.__main__ import main

    assert callable(main)


def test_cli_status_runs(capsys):
    from plateau_breaker.__main__ import main

    code = main(["status"])
    out = capsys.readouterr().out
    assert "models dir" in out
    assert "build pins" in out
    assert code in (0, 1)  # 1 when no snapshot is present, which is legitimate


def test_cli_with_no_command_prints_help(capsys):
    from plateau_breaker.__main__ import main

    assert main([]) == 1
    assert "usage" in capsys.readouterr().out.lower()


def test_download_module_does_not_import_network_at_module_scope():
    """huggingface_hub must stay a function-local import.

    Importing plateau_breaker.download must never be the thing that pulls the
    hub client into a decision path.
    """
    source = (
        Path(__file__).resolve().parent.parent
        / "plateau_breaker"
        / "download.py"
    ).read_text(encoding="utf-8")
    module_level = [
        line
        for line in source.splitlines()
        if line.startswith("import ") or line.startswith("from ")
    ]
    assert not any("huggingface_hub" in line for line in module_level)
