#!/usr/bin/env python3
"""Independent post-hoc recomputation from frozen replay CSVs; no simulator/model imports."""
import csv,gzip,json,math,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats
RUN=Path(__file__).resolve().parent

def readcsv(p):
 with open(p,newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def ci(vals):
 x=np.asarray(vals,float);m=float(x.mean());n=len(x);h=float(stats.t.ppf(.975,n-1)*x.std(ddof=1)/math.sqrt(n))
 return {'n_models':n,'mean':m,'sd':float(x.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sel=json.load(open(RUN/'selection_lists_frozen.json',encoding='utf-8'))['selection_lists']
snaps=readcsv(RUN/'snapshot_incremental_returns.csv')
branches=readcsv(RUN/'branch_results.csv')
summary=json.load(open(RUN/'summary.json',encoding='utf-8'))
gains={(int(x['repeat']),int(x['pool']),x['snapshot_id']):float(x['measure_minus_skip_mean_return']) for x in snaps}
pool_recalc=[]
for x in sel:
 r=int(x['repeat']);p=int(x['pool']);k=int(x['k']);vals={g:(float(np.mean([gains[(r,p,s)] for s in x[g]])) if x[g] else 0.) for g in ('A_any_snapshot_random','B_custom_random','C_custom_risk_ranked')}
 pool_recalc.append({'repeat':r,'pool':p,'k':k,'C_minus_B':vals['C_custom_risk_ranked']-vals['B_custom_random'],'B_minus_A':vals['B_custom_random']-vals['A_any_snapshot_random'],'C_minus_A':vals['C_custom_risk_ranked']-vals['A_any_snapshot_random']})
models=[]
for r in range(5):
 q=[x for x in pool_recalc if x['repeat']==r]
 models.append({key:float(np.mean([x[key] for x in q])) for key in ('C_minus_B','B_minus_A','C_minus_A')})
# Re-sum every branch from the step-level compressed source.
step_sums=defaultdict(float);step_counts=defaultdict(int)
with gzip.open(RUN/'branch_steps.csv.gz','rt',newline='',encoding='utf-8') as f:
 for x in csv.DictReader(f):
  k=(int(x['repeat']),int(x['pool']),x['snapshot_id'],int(x['future_index']),x['branch']);step_sums[k]+=float(x['reward_raw']);step_counts[k]+=1
result_rows={(int(x['repeat']),int(x['pool']),x['snapshot_id'],int(x['future_index']),x['branch']):x for x in branches}
branch_match=(set(step_sums)==set(result_rows) and all(abs(step_sums[k]-float(v['return_raw_from_t']))<1e-9 and step_counts[k]==int(v['steps_from_t']) for k,v in result_rows.items()))
main=ci([x['C_minus_B'] for x in models]);ba=ci([x['B_minus_A'] for x in models]);ca=ci([x['C_minus_A'] for x in models])
checks={'25_pool_lists':len(sel)==25,'all_group_sizes_match_k':all(len(x[g])==int(x['k']) for x in sel for g in ('A_any_snapshot_random','B_custom_random','C_custom_risk_ranked')),'selected_unique_snapshot_count_matches':len(snaps)==len({(x['repeat'],x['pool'],s) for x in sel for g in ('A_any_snapshot_random','B_custom_random','C_custom_risk_ranked') for s in x[g]}),'branch_episode_rows_match':len(branches)==2*20*len(snaps),'step_level_rewards_sum_to_each_branch':branch_match,'independent_main_matches_report':abs(main['mean']-summary['C_minus_B_pool_average_selection_gain']['ci95']['mean'])<1e-10 and abs(main['ci95_low']-summary['C_minus_B_pool_average_selection_gain']['ci95']['ci95_low'])<1e-10,'independent_BA_matches_report':abs(ba['mean']-summary['B_minus_A_pool_average_selection_gain']['ci95']['mean'])<1e-10,'independent_CA_matches_report':abs(ca['mean']-summary['C_minus_A_pool_average_selection_gain']['ci95']['mean'])<1e-10,'smoke_passed':json.load(open(RUN/'smoke_report.json'))['status']=='passed','protected_files_and_git_stage_passed':(lambda x:x['unchanged_count']==x['protected_count'] and x['git_index_unchanged'] and x['staged_patch_unchanged'])(json.load(open(RUN/'protection_after.json')))}
out={'status':'passed' if all(checks.values()) else 'failed','checks':checks,'source_rows':{'snapshots':len(snaps),'branch_episodes':len(branches),'branch_step_returns':len(step_sums),'selection_pools':len(sel)},'independent_stats':{'C_minus_B':main,'B_minus_A':ba,'C_minus_A':ca,'per_model':models},'k_zero_pools':sum(int(x['k'])==0 for x in sel),'per_group_selected_counts':{g:sum(len(x[g]) for x in sel) for g in ('A_any_snapshot_random','B_custom_random','C_custom_risk_ranked')},'selection_lists_sha256':sha(RUN/'selection_lists_frozen.json'),'branch_steps_sha256':sha(RUN/'branch_steps.csv.gz'),'branch_results_sha256':sha(RUN/'branch_results.csv')}
path=RUN/'independent_posthoc_recompute.json'
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
if out['status']!='passed':raise SystemExit(1)
