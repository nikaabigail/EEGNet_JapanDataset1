"""
Thin wrapper around uhd_eeg.trainers.trainer that patches around a
Python 3.14 + hydra-core 1.3.2 incompatibility.

Python 3.14's argparse.ArgumentParser._check_help calls `'%' in help_string`,
which blows up on hydra's LazyCompletionHelp object (not a str, not iterable).
We just relax that internal check — it's only validating '%s' formatting in
help strings, which we don't rely on.

CLI args are passed through to hydra unchanged.
"""
from __future__ import annotations

import argparse
import runpy
import sys


def _patch_argparse_check_help() -> None:
    """Make argparse._check_help tolerant of non-str help values."""
    orig = getattr(argparse.ArgumentParser, "_check_help", None)
    if orig is None:
        return

    def _safe_check_help(self, action):  # type: ignore[no-untyped-def]
        try:
            orig(self, action)
        except (TypeError, ValueError):
            # Help string isn't a plain str — skip the strict check.
            pass

    argparse.ArgumentParser._check_help = _safe_check_help  # type: ignore[assignment]


def main() -> None:
    _patch_argparse_check_help()
    # hydra reads sys.argv directly; leave it alone.
    runpy.run_module("uhd_eeg.trainers.trainer", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
