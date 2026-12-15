#!/usr/bin/env python3
"""Focused post-run parity checks for vector planner math and action dynamics."""
import json,sys
from pathlib import Path
import numpy as np
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN))
import experiment as x

posterior=[]
for p in (.001,.05,.2,.5,.8,.95,.999):
    x1,_=x.fusion.prior.recover_x1(p)
    for second in (-.8,-.1,.3,.7,1.2,1.8):
        scalar=x.fusion.prior.posterior_fixed(p,x1,second,x.RHO_FIXED)["p"]
        vector=float(x.posterior_fixed_vec(np.asarray([p]),np.asarray([second]))[0])
        posterior.append(abs(scalar-vector))
posterior_max=max(posterior)

# Compare the vector rollout transition with an independent literal rule for every action and C.
transition_mismatches=[]
for c in (0,1):
    for a in range(4):
        h=.37;d=.61;t=18
        hn=(.9*h if a==0 else min(1.,h+.05))
        dn=(d if a==0 else (.9*d if a==1 or a==2+c else min(1.,d+.4)))
        reward=.1
        if a==1:reward+=(1-hn)*50
        elif a==2+c:reward+=(1-hn)*200
        expected_done=dn>=.99 or t>=50
        expected_reward=0. if expected_done else reward
        ah,ad,ar,done=x.transition_vector(np.asarray([c]),np.asarray([h]),np.asarray([d]),np.asarray([a]),t)
        if abs(float(ah[0])-hn)>1e-12 or abs(float(ad[0])-dn)>1e-12 or abs(float(ar[0])-expected_reward)>1e-12 or bool(done[0])!=expected_done:
            transition_mismatches.append({"C":c,"action":a})

training=[]
for r in range(x.NREP):
    d=json.loads((RUN/"checkpoints_formal"/f"karine_training_r{r}.json").read_text())
    expected_env=x.karine_train_env_seed(r,0)
    model_hash=x.sha(RUN/"checkpoints_formal"/f"Karine_style_PHD_r{r}.zip")
    training.append({"repeat":r,"steps":d["timesteps"],"updates":d["updates"],"sb3_seed":d["init_seed"],
        "first_upstream_seed":d["first_reset"]["actual_upstream_seed"],"expected_environment_seed":expected_env,
        "seed_match":d["first_reset"]["actual_upstream_seed"]==expected_env,
        "zero_measurements":d["zero_measurements"],"checkpoint_sha256_match":model_hash==d["checkpoint_sha256"]})

checks={"posterior_vector_matches_scalar_fixed95":posterior_max<1e-7,"transition_all_actions_and_contexts":not transition_mismatches,
        "all_five_training_runs_10k_and_2250_updates":all(r["steps"]==10000 and r["updates"]==2250 for r in training),
        "all_first_reset_seeds_match_and_checkpoints_hash":all(r["seed_match"] and r["zero_measurements"] and r["checkpoint_sha256_match"] for r in training)}
out={"status":"passed" if all(checks.values()) else "failed","checks":checks,"fixed95_scalar_vector_max_abs_difference":posterior_max,
     "transition_mismatches":transition_mismatches,"training_models":training}
p=RUN/"mechanism_audit.json"
if p.exists():raise FileExistsError(p)
p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(out,ensure_ascii=False,indent=2))
if not all(checks.values()):raise SystemExit(1)
