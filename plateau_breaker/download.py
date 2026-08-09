"""One-time weight fetch for an installed Plateau.

This is the only module in the package permitted to touch the network, and it is
never on the decision path -- ``plateau_breaker.encoder`` runs with
``HF_HUB_OFFLINE=1`` and will refuse to fetch anything itself.

It is the installed-user counterpart to ``scripts/pin_encoder.py``. The script
additionally *re-pins* the project (rewriting pyproject.toml and invalidating
metrics.json), which is a maintainer action and deliberately has no equivalent
here: this module can only ever fetch the revision the build already commits to.

    plateau-breaker download
"""

from __future__ import annotations

from pathlib import Path

from plateau_breaker.encoder import (
    MODEL_ID,
    default_models_dir,
    resolved_revision,
)

#: Duplicate weight formats sentence-transformers never loads. Without this the
#: cache is ~400 MB for a 90 MB model.
IGNORE_PATTERNS = ["*.onnx", "*.ot", "*openvino*", "*.msgpack", "*.h5"]


def download(
    model_id: str = MODEL_ID,
    revision: str | None = None,
    models_dir: Path | None = None,
) -> Path:
    """Fetch the pinned snapshot into the local cache. Returns the snapshot path.

    Idempotent: an already-complete snapshot is a no-op beyond a metadata check.
    """
    from huggingface_hub import snapshot_download

    target = Path(models_dir) if models_dir else default_models_dir()
    target.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=model_id,
        revision=revision or resolved_revision(),
        cache_dir=str(target),
        ignore_patterns=IGNORE_PATTERNS,
    )
    return Path(path)


def write_revision_file(revision: str, models_dir: Path | None = None) -> Path:
    """Record the fetched revision next to the snapshot.

    ``encoder.pinned_revision()`` reads this, and ``scripts/check_env.py``
    compares it against pyproject to surface determinism drift.
    """
    target = Path(models_dir) if models_dir else default_models_dir()
    target.mkdir(parents=True, exist_ok=True)
    path = target / "encoder_revision.txt"
    path.write_text(revision + "\n", encoding="utf-8")
    return path
