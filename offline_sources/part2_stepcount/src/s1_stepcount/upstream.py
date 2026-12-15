"""定位、核对并导入官方 StepCountJITAI 源码。不修改上游的任何文件。"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

PART2_ROOT = Path(__file__).resolve().parents[2]


def sha256_of_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_upstream(upstream_cfg: dict) -> dict:
    """核对固定提交、工作区未改动、文件校验值。返回核对结果（不抛异常，由调用方决定）。"""
    root = PART2_ROOT / upstream_cfg["path"]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=False).stdout.strip()  # noqa: E731
    head, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain")
    actual = {name: (sha256_of_file(root / name) if (root / name).is_file() else None) for name in upstream_cfg["sha256"]}
    return {"root": str(root), "head": head, "commit_matches": head == upstream_cfg["commit"], "worktree_clean": dirty == "",
            "sha256": actual, "sha256_matches": actual == upstream_cfg["sha256"]}


def import_env_class(upstream_cfg: dict):
    """把上游目录加入 sys.path 并返回 StepCountJITAI 类（原样，不打补丁）。"""
    root = str(PART2_ROOT / upstream_cfg["path"])
    if root not in sys.path:
        sys.path.insert(0, root)
    from StepCountJITAI.envs import StepCountJITAI  # noqa: PLC0415

    return StepCountJITAI
