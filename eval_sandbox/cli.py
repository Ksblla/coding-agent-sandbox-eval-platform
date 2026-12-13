"""Unified CLI dispatcher providing `mine-golden` and `evolve-prompt` commands.

Usage:
    uv run python cli.py mine-golden --dry-run --k 3
    uv run python cli.py evolve-prompt --dry-run --max-generations 2
"""

from __future__ import annotations

import sys
from typing import Sequence

from golden_miner.cli import main as mine_golden_main
from prompt_evolver.cli import main as evolve_prompt_main


def _print_usage() -> None:
    print(
        "Usage: cli.py <command> [options]\n\n"
        "Available commands:\n"
        "  mine-golden     Golden Case automated mining, Pass^k verification & 3-tier dataset flywheel\n"
        "  evolve-prompt   PROSE single-variable Policy Prompt self-evolution & holdout gate\n\n"
        "Run `cli.py <command> --help` for command-specific options."
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        _print_usage()
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "mine-golden":
        return mine_golden_main(rest)
    if cmd == "evolve-prompt":
        return evolve_prompt_main(rest)
    print(f"未知子命令: {cmd}\n", file=sys.stderr)
    _print_usage()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
