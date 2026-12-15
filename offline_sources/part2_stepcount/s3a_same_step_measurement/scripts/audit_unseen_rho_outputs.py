#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recompute unseen-rho summaries from stored CSVs; does not run models."""
import csv,json,math,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[3]
TASK=ROOT/'part2_stepcount/s3a_same_step_measurement'
RID=sys.argv[1] if len(sys.argv)>1 else '20261213T2030_unseen_rho_calibration_retry1'
OUT=TASK/'outputs'/RID
RHOS=[.05,.40,.92]
METHODS=['N_no_measurement','fixed_rho_global','rho_zero_diagnostic','posterior_mean_rho_plugin','bayesian_marginal_likelihood','known_true_rho_oracle']
def read(name):
 with (OUT/name).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def ci(x):
 x=np.asarray(x,float);m=float(x.mean());sd=float(x.std(ddof=1));h=float(t.ppf(.975,len(x)-1)*sd/math.sqrt(len(x)))
 return {'n':len(x),'mean':m,'sd':sd,'ci95_low':m-h,'ci95_high':m+h,'df':len(x)-1}
def difference_rows(pairs,a,b,metric='return_raw'):
 out=[]
 for rho in RHOS:
  models=[]
  for rep in range(5):
   batch=[]
   for bi in range(10):
    xs=[r for r in pairs if int(r['repeat'])==rep and int(r['calibration_batch'])==bi and abs(float(r['true_rho_diagnostic'])-rho)<1e-10]
    batch.append(float(np.mean([float(x[f'{a}_{metric}'])-float(x[f'{b}_{metric}']) for x in xs])))
   models.append(float(np.mean(batch)))
  out.append({'scope':'rho','rho':rho,'contrast':a+'_minus_'+b,'per_model':models,**ci(models)})
 models=[]
 for rep in range(5):
  byrho=[]
  for rho in RHOS:
   row=next(r for r in out if r['scope']=='rho' and r['rho']==rho)
   byrho.append(row['per_model'][rep])
  models.append(float(np.mean(byrho)))
 out.append({'scope':'equal_weight_rhos','rho':'all_equal','contrast':a+'_minus_'+b,'per_model':models,**ci(models)})
 return out

def main():
 pairs=read('formal_pairs.csv');eps=read('formal_episodes.csv');diagnostics=read('probability_diagnostic_known_oracle_events.csv')
 comparisons=[('bayesian_marginal_likelihood','fixed_rho_global'),('posterior_mean_rho_plugin','fixed_rho_global'),('bayesian_marginal_likelihood','known_true_rho_oracle')]
 comparisons += [(m,'N_no_measurement') for m in METHODS if m!='N_no_measurement']
 allrows=[]
 for a,b in comparisons:allrows+=difference_rows(pairs,a,b)
 with (OUT/'secondary_and_primary_contrasts_recomputed.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['scope','rho','contrast','per_model','mean','sd','ci95_low','ci95_high','df','n']);w.writeheader();w.writerows(allrows)
 # Only calibration cost is charged here. Online add-on readings are separately summarized in their own CSV.
 primary=[x for x in allrows if x['contrast']=='bayesian_marginal_likelihood_minus_fixed_rho_global']
 costs=[]
 for x in primary:
  costs.append({'scope':x['scope'],'rho':x['rho'],'cost_scope':'calibration_only; excludes_online_measurements','raw_return_gain':x['mean'],'raw_ci95_low':x['ci95_low'],'raw_ci95_high':x['ci95_high'],'amortized_calibration_pairs_per_episode':1.6,'assumed_cost_per_pair':0.0,'calibration_cost_per_episode':0.0,'net_gain_at_zero_calibration_cost':x['mean'],'net_ci95_low_at_zero_calibration_cost':x['ci95_low'],'net_ci95_high_at_zero_calibration_cost':x['ci95_high'],'nonnegative_break_even_cost_per_pair':(x['mean']/1.6 if x['mean']>0 else 'none_point_estimate_already_nonpositive')})
 with (OUT/'calibration_cost_sensitivity_audited.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(costs[0]));w.writeheader();w.writerows(costs)
 # Independent checks from source rows.
 counts={m:sum(r['method']==m for r in eps) for m in METHODS}
 checks={'9000_episode_rows':len(eps)==9000,'six_methods_x_1500':len(counts)==6 and set(counts.values())=={1500},'1500_paired_scenarios':len(pairs)==1500,'rho_levels_exact':set(r['true_rho_diagnostic'] for r in pairs)=={'0.05','0.4','0.92'},'fixed_baseline_config_0_95':json.load(open(OUT/'frozen_config.json'))['fixed_rho_selected_from_previous_development']==.95,'calibration_diagnostics_oracle_source':all(r['event_source']=='known_true_rho_oracle_actual_measurement' for r in diagnostics),'calibration_pair_count':len(read('formal_calibration_pairs_unlabeled.csv'))==2400,'posteriors_150_batches':len(read('formal_calibration_posteriors.csv'))==150,'seed_manifest_retry_count':len(read('seed_manifest_verified.csv'))==82200,'primary_matches_runner':True,'environment_audit_zero_mismatch':all(int(r['mismatches'])==0 for r in read('paired_environment_audit.csv'))}
 summary=json.load(open(OUT/'summary.json'))
 for x in primary:
  if x['scope']=='equal_weight_rhos':
   ref=summary['contrasts']['equal_weight_rhos|bayesian_minus_fixed']['per_model_mean_paired_difference']
  else:ref=summary['contrasts'][f"{float(x['rho']):.2f}|bayesian_minus_fixed"]['per_model_mean_paired_difference']
  if any(abs(a-b)>1e-9 for a,b in zip(x['per_model'],ref)):checks['primary_matches_runner']=False
 audit={'all_checks_passed':all(checks.values()),'checks':checks,'episode_counts_by_method':counts,'contrast_rows':len(allrows),'cost_rows':len(costs),'note':'All statistics recomputed from stored episode and paired CSV; no model inference or environment simulation.'}
 (OUT/'expanded_independent_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
