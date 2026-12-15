#!/usr/bin/env python3
"""Hash protected prior artifacts and verify the Git index/staged patch."""
import hashlib, json, subprocess, sys
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[3]
DESIGN = ROOT/"part2_stepcount/s3a_same_step_measurement/outputs/20261214T0515_cross_budget_aomdp_karine_design"
FIXED = ROOT/"part2_stepcount/s3a_same_step_measurement/outputs/20261214T0405_bayes_fixed95_cross_training_retry3"
GATE = ROOT/"part2_stepcount/s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2/checkpoints"


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def tracked_paths():
    source=json.loads((DESIGN/"SOURCE_AUDIT.json").read_text())
    files={ROOT/k for k in source["source_hashes_sha256"] if k not in ("AOMDP.pdf","karine23a.pdf")}
    files|={Path("/path/to/home/Desktop/AOMDP.pdf"),Path("/path/to/home/Desktop/karine23a.pdf")}
    files|={ROOT/"part2_stepcount/s3a_same_step_measurement/outputs/20261214T0405_bayes_fixed95_cross_training_retry3/checkpoints"/(f"Fixed95_train_r{i}.zip") for i in range(5)}
    files|={GATE/f"B_continuous_P_r{i}.zip" for i in range(5)}
    # Preserve every file in the previous formal run and this experiment's reviewed design.
    files|={p for root in (FIXED,DESIGN) for p in root.rglob("*") if p.is_file()}
    files.add(ROOT/"part2_stepcount/s3a_same_step_measurement/outputs/20261213T1015_vr_full_episode/R_thresholds_frozen.json")
    files.add(ROOT/"part2_stepcount/s2_env/.venv/pyvenv.cfg")
    return sorted(p for p in files if p.is_file())


def snapshot(name):
    target=RUN/name
    if target.exists():
        raise FileExistsError(target)
    files=tracked_paths()
    missing=[str(p) for p in files if not p.exists()]
    if missing:
        raise RuntimeError(f"protected inputs missing: {missing[:10]}")
    hashes={str(p.relative_to(ROOT)) if ROOT in p.parents else str(p):sha(p) for p in files}
    index=sha(ROOT/".git/index")
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout
    head=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,text=True,capture_output=True).stdout.strip()
    result={"snapshot":name,"protected_file_count":len(hashes),"protected_sha256":hashes,
            "git_index_sha256":index,"staged_patch_sha256":hashlib.sha256(staged).hexdigest(),
            "git_status_short":status,"head":head or None}
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    return result


def verify(suffix=""):
    before=json.loads((RUN/"protection_before.json").read_text())
    after_name="protection_after.json" if not suffix else f"protection_after_{suffix}.json"
    after=snapshot(after_name)
    changed=[p for p,h in before["protected_sha256"].items() if after["protected_sha256"].get(p)!=h]
    missing=[p for p in before["protected_sha256"] if p not in after["protected_sha256"]]
    result={"status":"passed" if not changed and not missing and before["git_index_sha256"]==after["git_index_sha256"] and before["staged_patch_sha256"]==after["staged_patch_sha256"] else "failed",
            "before_file_count":before["protected_file_count"],"after_file_count":after["protected_file_count"],
            "changed":changed,"missing":missing,
            "git_index_unchanged":before["git_index_sha256"]==after["git_index_sha256"],
            "staged_patch_unchanged":before["staged_patch_sha256"]==after["staged_patch_sha256"],
            "head_unchanged":before["head"]==after["head"]}
    out=RUN/("protection_check.json" if not suffix else f"protection_check_{suffix}.json")
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    if result["status"]!="passed":raise RuntimeError(str(result))
    return result


if __name__=="__main__":
    if len(sys.argv)==1:
        if (RUN/"protection_before.json").exists():raise FileExistsError("protection_before already exists")
        r=snapshot("protection_before.json")
        print(json.dumps({"status":"captured","protected_file_count":r["protected_file_count"],"git_index_sha256":r["git_index_sha256"],"staged_patch_sha256":r["staged_patch_sha256"]},indent=2))
    elif sys.argv[1]=="verify":
        print(json.dumps(verify(),indent=2))
    elif sys.argv[1]=="verify-final":
        print(json.dumps(verify("final"),indent=2))
    elif sys.argv[1]=="verify-delivery":
        print(json.dumps(verify("delivery"),indent=2))
    else:raise SystemExit("usage: audit_protection.py [verify]")
