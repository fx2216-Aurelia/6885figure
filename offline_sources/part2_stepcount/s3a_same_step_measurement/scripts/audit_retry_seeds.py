#!/usr/bin/env python3
"""Audit the fresh R1 retry seed block against seed-bearing repository history."""
import csv, gzip, json, re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
TASK=Path(__file__).resolve().parents[1]
DESIGN=TASK/"outputs/20261212T2248_same_step_measurement_design"
PROPOSED={1400000018,1400000019,1400000020}
PROPOSED.update(1510000000+30*r+e for r in range(5) for e in range(30))
PROPOSED.update(1520000000+600*r+20*e+f for r in range(5) for e in range(30) for f in range(20))
PROPOSED.update(1530000000+600*r+20*e+f for r in range(5) for e in range(30) for f in range(20))
PAT=re.compile(rb"(?<!\d)\d{9,10}(?!\d)")
SKIP={".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", ".next", "dist", "build"}
historical=set(); sources=[]; unreadable=[]
for p in ROOT.rglob("*"):
    if not p.is_file() or TASK in p.parents or any(part in SKIP for part in p.parts):
        continue
    if p.suffix.lower() not in {".json", ".csv", ".jsonl", ".md", ".py", ".yaml", ".yml", ".txt"}:
        continue
    try:
        if p.stat().st_size>5_000_000: continue
        data=p.read_bytes()
        vals={int(m) for m in PAT.findall(data)}
        if vals:
            historical.update(vals); sources.append(str(p.relative_to(ROOT)))
    except (OSError, UnicodeError, EOFError) as exc:
        unreadable.append({"path":str(p.relative_to(ROOT)),"error":type(exc).__name__})
overlap=sorted(PROPOSED & historical)
manifest=[]
for r in range(5):
    for e in range(30): manifest.append({"seed":1510000000+30*r+e,"purpose":"reference_environment","repeat":r,"episode":e})
for r in range(5):
    for e in range(30):
        for f in range(20): manifest.append({"seed":1520000000+600*r+20*e+f,"purpose":"future_environment_rng","repeat":r,"episode":e,"future":f})
for r in range(5):
    for e in range(30):
        for f in range(20): manifest.append({"seed":1530000000+600*r+20*e+f,"purpose":"extra_read_rng","repeat":r,"episode":e,"future":f})
manifest += [{"seed":1400000018,"purpose":"smoke_environment"},{"seed":1400000019,"purpose":"smoke_future_environment_rng"},{"seed":1400000020,"purpose":"smoke_extra_read_rng"}]
status="passed" if len(PROPOSED)==6153 and not overlap and not unreadable else "failed"
audit={"status":status,"proposed_count":len(PROPOSED),"proposed_unique":len(PROPOSED),"historical_distinct_seed_values":len(historical),"historical_source_files":len(sources),"overlap":overlap,"unreadable_or_invalid_sources":unreadable,"method":"scan 9-10 digit numeric candidates in repository JSON, CSV, JSONL, Markdown, Python, YAML, and text files up to 5 MB; exclude this experiment directory and tool/venv caches"}
DESIGN.mkdir(parents=True,exist_ok=True)
with (DESIGN/"seed_manifest_round1_retry4.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in manifest for k in row)));w.writeheader();w.writerows(manifest)
(DESIGN/"seed_history_audit_retry4.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
print(json.dumps(audit,indent=2))
