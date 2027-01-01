"""Run the benchmark on two git branches (or commits) and compare them.

Each branch is checked out into its own temporary folder (git worktree), so your
own folder is never touched. If a branch is older than the benchmark, this
benchmark's code is copied into its temporary folder for the run; the planner
and everything else is the branch's own.

    uv run mr147-bench branches main claude/snooker-escapes --suite quick --workers 4
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def repo_root() -> Path:
    out = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=HERE, capture_output=True, text=True,
                         check=True)
    return Path(out.stdout.strip())


def safe_name(ref: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", ref).strip("-") or "ref"


def run_on_ref(ref: str, out: Path, run_args: list[str], keep_worktree: bool = False,
               command: str = "run") -> Path:
    """Run `mr147-bench run` (or `pool`) on `ref` in a temporary worktree. Returns the results file."""
    root = repo_root()
    folder = Path(tempfile.mkdtemp(prefix=f"mr147-bench-{safe_name(ref)}-"))
    worktree = folder / "repo"
    subprocess.run(["git", "worktree", "add", "--detach", str(worktree), ref], cwd=root, check=True,
                   capture_output=True, text=True)
    try:
        package = worktree / "src" / "mr147" / "benchmark"
        if command == "pool" and not (package / "pool_suite.py").exists():
            raise SystemExit(f"{ref} is older than the pool test: merge the pool test into it first")
        if not package.exists():
            print(f"[{ref}] has no benchmark yet: using this one's benchmark code with {ref}'s planner")
            shutil.copytree(HERE, package, ignore=shutil.ignore_patterns("__pycache__"))
        env = {**_environ(), "PYTHONPATH": str(worktree / "src")}
        cmd = [sys.executable, "-m", "mr147.benchmark", command, "--label", ref, "--out", str(out.resolve()),
               *run_args]
        print(f"[{ref}] {' '.join(cmd[1:])}")
        subprocess.run(cmd, cwd=worktree, env=env, check=True)
    finally:
        if not keep_worktree:
            subprocess.run(["git", "worktree", "remove", "--force", str(worktree)], cwd=root, capture_output=True)
            shutil.rmtree(folder, ignore_errors=True)
    return out


def _environ() -> dict:
    import os

    return dict(os.environ)
