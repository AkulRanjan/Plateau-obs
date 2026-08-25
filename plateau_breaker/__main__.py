"""The ``plateau-breaker`` command.

Deliberately small. Plateau is a library; the CLI exists because an installed
wheel has no other way to obtain the weight snapshot, and because "why did it
not trip" is easier to answer with a status command than with a traceback.
"""

from __future__ import annotations

import argparse
import sys

from plateau_breaker import __version__
from plateau_breaker.encoder import (
    ENCODER_DIM,
    MODEL_ID,
    PINNED_REVISION,
    default_models_dir,
    pinned_revision,
    resolved_revision,
)


def cmd_download(args: argparse.Namespace) -> int:
    from plateau_breaker.download import download, write_revision_file

    revision = resolved_revision()
    target = default_models_dir()
    print(f"model     {MODEL_ID}")
    print(f"revision  {revision}")
    print(f"into      {target}")
    try:
        path = download(revision=revision, models_dir=target)
    except Exception as exc:  # noqa: BLE001 - surfaced verbatim to the user
        print(f"\ndownload failed: {exc}", file=sys.stderr)
        return 1
    write_revision_file(revision, models_dir=target)
    print(f"\nsnapshot  {path}")
    print("ok -- the encoder can now run offline.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    target = default_models_dir()
    on_disk = pinned_revision()
    print(f"version        {__version__}")
    print(f"model          {MODEL_ID}  (dim {ENCODER_DIM})")
    print(f"models dir     {target}")
    print(f"exists         {target.exists()}")
    print(f"build pins     {PINNED_REVISION}")
    print(f"on disk        {on_disk or 'MISSING'}")

    if on_disk is None:
        print("\nno snapshot recorded -- run: plateau-breaker download")
        return 1
    if on_disk != PINNED_REVISION:
        # Not fatal: a maintainer may have re-pinned deliberately. But every
        # published number was measured against PINNED_REVISION, so say so.
        print(
            "\nWARNING: the snapshot on disk is not the revision this build "
            "pins.\nThe published metrics were measured against the pinned "
            "revision; results may differ."
        )
        return 1
    print("\nok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="plateau-breaker",
        description="Semantic circuit breaker for autonomous AI agents.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_dl = sub.add_parser("download", help="fetch the pinned encoder weights (one time)")
    p_dl.set_defaults(func=cmd_download)

    p_st = sub.add_parser("status", help="show model, paths and revision state")
    p_st.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
