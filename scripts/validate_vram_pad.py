#!/usr/bin/env python3
"""Standalone validation entrypoint for the VRAM thermal pad replacement benchmark.

Runs multi-seed dual-arm FR3 oracle rollouts directly in Newton, verifies exact
SHA-256 deterministic replay, and executes all 5 physics failure-mode rollouts.
"""

from __future__ import annotations

import sys

from faultbench.cli import main_validate

if __name__ == "__main__":
    sys.exit(main_validate(sys.argv[1:]))
