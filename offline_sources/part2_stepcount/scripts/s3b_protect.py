"""S3B 的保护检查：记录或核对项目中已有文件的校验值（只读，不修改任何文件）。

    python3 part2_stepcount/scripts/s3b_protect.py snapshot <输出.json>
    python3 part2_stepcount/scripts/s3b_protect.py verify <基线.json> [<结果.json>]

verify 时允许的变化：README.md、docs/STATUS.md、part2_stepcount/README.md 的追加，以及 S3B 自己的新文件。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {".git", ".venv", ".venv_m2", "__pycache__", ".pytest_cache", ".pytest_tmp", ".cache", ".idea", ".scratch"}
MAY_CHANGE = {"README.md", "docs/STATUS.md", "part2_stepcount/README.md"}
S2_PREFIXES = ("part2_stepcount/docs/S3B_", "part2_stepcount/configs/s3b", "part2_stepcount/src/s3b_stepcount/", "part2_stepcount/scripts/s3b_", "part2_stepcount/tests_s3b/",
               "part2_stepcount/outputs/s3b/")  # 这里列的是 S3B 自己的路径；其余（含 S1、S2、S3A 的全部文件）都受保护


def manifest() -> dict:
    out = {}
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and not (set(path.relative_to(ROOT).parts) & SKIP_DIRS):
            name = str(path.relative_to(ROOT))
            if not name.startswith(S2_PREFIXES) and not name.endswith(".DS_Store"):
                out[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def run(*cmd, cwd=ROOT) -> str:
    return subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True, check=False).stdout


def snapshot() -> dict:
    upstream = ROOT / "part2_stepcount" / "upstream" / "StepCountJITAI"
    return {"taken_at": datetime.now().astimezone().isoformat(timespec="seconds"), "git_status_short": run("git", "status", "--short"), "git_head": run("git", "rev-parse", "--verify", "-q", "HEAD").strip() or None,
            "upstream_head": run("git", "-C", str(upstream), "rev-parse", "HEAD").strip(), "upstream_status": run("git", "-C", str(upstream), "status", "--porcelain"),
            "git_index": run("git", "ls-files", "-s"), "git_staged": run("git", "diff", "--cached", "--name-status"),
            "pip_freeze": {"part1 .venv": run(str(ROOT / ".venv/bin/python"), "-m", "pip", "freeze"), "s1 part2_stepcount/.venv": run(str(ROOT / "part2_stepcount/.venv/bin/python"), "-m", "pip", "freeze"),
                           "s2 part2_stepcount/s2_env/.venv": run(str(ROOT / "part2_stepcount/s2_env/.venv/bin/python"), "-m", "pip", "freeze"),
                           "m2 .venv_m2": run(str(ROOT / ".venv_m2/bin/python"), "-m", "pip", "freeze")},
            "files": manifest()}


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "snapshot":
        Path(sys.argv[2]).write_text(json.dumps(snapshot(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("snapshot saved:", sys.argv[2])
        return 0
    if len(sys.argv) >= 3 and sys.argv[1] == "verify":
        base, now = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), snapshot()
        changed = sorted(n for n, h in base["files"].items() if n in now["files"] and now["files"][n] != h)
        result = {"baseline": sys.argv[2], "checked_at": now["taken_at"], "n_baseline_files": len(base["files"]),
                  "missing": sorted(n for n in base["files"] if n not in now["files"]),
                  "changed_not_allowed": [n for n in changed if n not in MAY_CHANGE], "changed_allowed": [n for n in changed if n in MAY_CHANGE],
                  "new_outside_s3b": sorted(n for n in now["files"] if n not in base["files"]),
                  "git_status_same": base["git_status_short"] == now["git_status_short"], "git_status_now": now["git_status_short"],
                  "git_index_same": base["git_index"] == now["git_index"] and base["git_staged"] == now["git_staged"],
                  "upstream_same": base["upstream_head"] == now["upstream_head"] and now["upstream_status"] == "",
                  "venvs_same": base["pip_freeze"] == now["pip_freeze"]}
        result["ok"] = not result["missing"] and not result["changed_not_allowed"] and not result["new_outside_s3b"] and result["upstream_same"] and result["venvs_same"] and result["git_index_same"]
        text = json.dumps(result, ensure_ascii=False, indent=1)
        if len(sys.argv) >= 4:
            Path(sys.argv[3]).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if result["ok"] else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
