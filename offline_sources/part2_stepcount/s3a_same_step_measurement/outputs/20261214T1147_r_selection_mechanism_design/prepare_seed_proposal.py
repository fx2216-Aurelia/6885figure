#!/usr/bin/env python3
"""Materialize/audit proposed design-only seeds; does not instantiate policies or environments."""
import csv
import gzip
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
RUN_ID = OUT.name
PAT = re.compile(rb"(?<!\d)\d{9,10}(?!\d)")
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", "site-packages", "checkpoints", "models"}
TEXT_SUFFIXES = {".json", ".csv", ".md", ".py", ".yaml", ".yml", ".txt", ".jsonl"}
MAX_SCAN_BYTES = 5_000_000
UINT32_MAX = 2**32 - 1


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def historical_values():
    values, files, errors = set(), [], []
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in names:
            p = Path(base) / name
            if OUT in p.parents or p == OUT:
                continue
            suffix = ".csv.gz" if name.endswith(".csv.gz") else p.suffix.lower()
            if suffix not in TEXT_SUFFIXES and suffix != ".csv.gz":
                continue
            try:
                if p.stat().st_size > MAX_SCAN_BYTES:
                    continue
                raw = gzip.decompress(p.read_bytes()) if suffix == ".csv.gz" else p.read_bytes()
                found = {int(x) for x in PAT.findall(raw)}
                if found:
                    values.update(found)
                    files.append(str(p.relative_to(ROOT)))
            except Exception as exc:
                errors.append({"path": str(p.relative_to(ROOT)), "error": type(exc).__name__})
    return values, sorted(set(files)), errors


def rows_to_reserve():
    rows = []

    def add(phase, stream, repeat, pool="", episode="", target_t="", slot="", future="", share_key="", note=""):
        key = "/".join(map(str, [RUN_ID, phase, stream, repeat, pool, episode, target_t, slot, future]))
        rows.append({"phase": phase, "stream": stream, "repeat": repeat, "pool": pool, "episode": episode,
                     "assigned_t": target_t, "snapshot_slot": slot, "future_index": future,
                     "seed_key": key, "sharing_key": share_key, "seed": "", "note": note})

    # Smoke reservation: one snapshot per checkpoint at each fixed target t, then 2 paired futures.
    for rep in range(5):
        for t in (10, 25, 40):
            add("smoke", "reference_environment", rep, pool=0, episode=f"target_{t}", target_t=t,
                share_key=f"smoke_ref_r{rep}_t{t}", note="one no-measure reference episode; smoke only")
        for method in ("A_random_order", "B_random_custom_order"):
            add("smoke", "selection_order", rep, pool=0, episode=method,
                share_key=f"smoke_selector_r{rep}_{method}", note="selection smoke only")
        # Smoke replay uses two paired futures for one test snapshot at each target time.
        for t in (10, 25, 40):
            for j in range(2):
                for stream in ("replay_future_environment", "replay_measurement_innovation"):
                    add("smoke", stream, rep, pool=0, episode=f"target_{t}", target_t=t, slot=0, future=j,
                        share_key=f"smoke_pair_r{rep}_t{t}_j{j}",
                        note="branch omitted from key; both measure/skip branches share this future")

    # Full candidate pools: 5 models x 5 pools x 30 assigned episodes.
    for rep in range(5):
        for pool in range(5):
            for episode in range(30):
                t = (10, 25, 40)[episode // 10]
                add("candidate_pool", "reference_environment", rep, pool=pool, episode=episode, target_t=t,
                    share_key=f"ref_r{rep}_pool{pool}_ep{episode}", note="no extra measurement; one fixed target per episode")
            for method in ("A_random_order", "B_random_custom_order"):
                add("selection", "selection_order", rep, pool=pool, episode=method,
                    share_key=f"select_r{rep}_pool{pool}_{method}", note="independent pre-registered random permutation")
            # At most 9 unique selected snapshots per pool (3 per group); map sorted union to slots 0..8.
            for slot in range(9):
                for future in range(20):
                    for stream in ("replay_future_environment", "replay_measurement_innovation"):
                        add("paired_replay", stream, rep, pool=pool, slot=slot, future=future,
                            share_key=f"replay_r{rep}_pool{pool}_slot{slot}_future{future}",
                            note="slot is stable snapshot-ID order in selected union; branch/group omitted")
    return rows


def main():
    preexisting = [p.name for p in OUT.iterdir() if p.name != Path(__file__).name] if OUT.exists() else []
    if preexisting:
        raise FileExistsError(f"design output directory has pre-existing files: {preexisting}")
    OUT.mkdir(parents=True, exist_ok=True)
    old, source_files, scan_errors = historical_values()
    rows = rows_to_reserve()
    used = set(old)
    proposed = set()
    for row in rows:
        nonce = 0
        while True:
            payload = f"{row['seed_key']}|candidate:{nonce}".encode("utf-8")
            value = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") % UINT32_MAX + 1
            if value not in used and value not in proposed:
                row["seed"] = value
                proposed.add(value)
                break
            nonce += 1
    manifest = OUT / "seed_manifest_proposed.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    audit = {
        "status": "passed" if not (proposed & old) and len(proposed) == len(rows) and not scan_errors else "failed",
        "purpose": "design-only prospective seed collision check; no simulation or policy execution",
        "run_id": RUN_ID,
        "method": "deterministic BLAKE2b derivation from run/phase/stream/model/pool/episode/time/slot/future key; reject collisions",
        "historical_text_scan": {"distinct_numeric_values": len(old), "source_file_count": len(source_files),
                                 "source_files_sha256": sha_bytes("\n".join(source_files).encode()),
                                 "unreadable_files": scan_errors, "scope": "repository text/config/log and CSV/CSV.GZ <=5MB, excluding VCS, venv, model/checkpoint binaries"},
        "proposed_seed_count": len(rows), "proposed_unique_seed_count": len(proposed),
        "historical_overlap_count": len(proposed & old), "historical_overlap_examples": sorted(proposed & old)[:20],
        "all_uint32_nonzero": all(0 < int(r["seed"]) <= UINT32_MAX for r in rows),
        "manifest_sha256": sha_file(manifest), "manifest_rows": len(rows),
        "planned_sharing": "paired measure/skip branches and all group reuses of a snapshot share replay future/measurement seed keys; no branch or method field appears in seed keys",
    }
    (OUT / "SEED_AUDIT_PROPOSED.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staged = subprocess.check_output(["git", "diff", "--cached", "--binary"], cwd=ROOT)
    status = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)
    git = {"head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True).stdout.strip() or None,
           "index_sha256": sha_file(ROOT / ".git/index"), "staged_patch_sha256": sha_bytes(staged),
           "staged_status": subprocess.check_output(["git", "diff", "--cached", "--stat"], cwd=ROOT, text=True),
           "status_short_after_design_files": status}
    (OUT / "GIT_DESIGN_AUDIT.json").write_text(json.dumps(git, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"seed_audit": audit, "git": git}, ensure_ascii=False, indent=2))
    if audit["status"] != "passed":
        raise SystemExit("seed proposal audit failed")


if __name__ == "__main__":
    main()
