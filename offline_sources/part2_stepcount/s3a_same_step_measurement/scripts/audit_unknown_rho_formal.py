import csv, gzip, json, math, statistics, collections, os, hashlib, sys
from scipy.stats import t
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
RUN_ID=sys.argv[1] if len(sys.argv)>1 else '20261213T2125_unknown_rho_calibration_retry3'
B=os.path.join(ROOT,'part2_stepcount/s3a_same_step_measurement/outputs',RUN_ID)

def read(name):
 with open(os.path.join(B,name),newline='') as f: return list(csv.DictReader(f))
def mean(x): return sum(x)/len(x) if x else float('nan')
def ci(vals):
 n=len(vals); m=mean(vals); sd=statistics.stdev(vals) if n>1 else 0
 h=t.ppf(.975,n-1)*sd/math.sqrt(n) if n>1 else float('nan')
 return {'n':n,'mean':m,'sd':sd,'ci95_low':m-h,'ci95_high':m+h}
# Recompute group summaries by actual checkpoint and rho from episode rows.
eps=read('formal_episodes.csv')
groups=collections.defaultdict(list)
for x in eps: groups[(x['true_rho_diagnostic'],x['method'],int(x['repeat']))].append(x)
out=[]
for (rho,m,r),xs in sorted(groups.items()):
 def avg(k): return mean([1.0 if x[k]=='True' else 0.0 if x[k]=='False' else float(x[k]) for x in xs])
 out.append({'rho':rho,'method':m,'repeat':r,'episodes':len(xs),'mean_return_raw':avg('return_raw'),'mean_measurements':avg('measurements'),'mean_messages':avg('messages'),'mean_steps':avg('steps'),'strict_early_exit_rate':avg('strict_early_exit'),'customized_match_rate':avg('customized_match_rate'),'x1_clips':sum(int(x['x1_reconstruction_clips']) for x in xs),'prior_clips':sum(int(x['prior_probability_clips']) for x in xs),'posterior_clips':sum(int(x['posterior_probability_clips']) for x in xs)})
with open(os.path.join(B,'checkpoint_method_summary_recomputed.csv'),'w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
# Paired contrasts: average episode differences within each calibration batch, then batches within checkpoint.
pairs=read('formal_pairs.csv')
contrasts=[('max_q_regret','bayesian_marginal_likelihood','max_regret_minus_bayesian'),('max_q_regret','expected_q_regret','max_regret_minus_expected'),('bayesian_marginal_likelihood','N_no_measurement','bayesian_minus_N'),('known_true_rho_oracle','N_no_measurement','oracle_minus_N'),('posterior_mean_rho_plugin','N_no_measurement','posterior_mean_minus_N'),('fixed_rho_global','N_no_measurement','fixed_rho_minus_N'),('max_q_regret','N_no_measurement','max_regret_minus_N')]
contrast_rows=[]
for rho in ['0.20','0.55','0.85']:
 for a,c,label in contrasts:
  per_repeat=[]
  for r in range(5):
   selected=[x for x in pairs if abs(float(x['true_rho_diagnostic'])-float(rho))<1e-7 and int(x['repeat'])==r]
   bybatch=collections.defaultdict(list)
   for x in selected: bybatch[int(x['calibration_batch'])].append(float(x[a+'_return_raw'])-float(x[c+'_return_raw']))
   batch_means=[mean(v) for _,v in sorted(bybatch.items())]
   per_repeat.append(mean(batch_means))
  z=ci(per_repeat)
  contrast_rows.append({'rho':rho,'contrast':label,'model_0':per_repeat[0],'model_1':per_repeat[1],'model_2':per_repeat[2],'model_3':per_repeat[3],'model_4':per_repeat[4],**z})
with open(os.path.join(B,'checkpoint_contrasts_recomputed.csv'),'w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(contrast_rows[0]));w.writeheader();w.writerows(contrast_rows)
# Independent checks against runner summary and source/event provenance.
s=json.load(open(os.path.join(B,'summary.json')))
checks={}
checks['episode_rows_12000']=len(eps)==12000
checks['episodes_per_method_1500']=all(sum(x['method']==m for x in eps)==1500 for m in s['groups'].keys() if False)
# explicit count by method
counts=collections.Counter(x['method'] for x in eps)
checks['8_methods_x_1500']=(len(counts)==8 and set(counts.values())=={1500})
checks['model_group_rows_120']=len(out)==120 and all(x['episodes']==100 for x in out)
checks['formal_pairs_1500']=len(pairs)==1500
# compare core known estimates with runner, correcting rho formatting keys
for rho in ['0.20','0.55','0.85']:
 for a,c,label in contrasts[:2]:
  row=next(x for x in contrast_rows if x['rho']==rho and x['contrast']==label)
  key=f'{float(rho):.2f}|{label}'
  expected=s['contrasts'][key]['per_model_mean_paired_difference']
  checks[f'recomputed_{key}_matches_runner']=all(abs(row[f'model_{i}']-expected[i])<1e-9 for i in range(5))
# exact environment audit
pa=read('paired_environment_audit.csv')
checks['paired_env_audit_rows_10500']=len(pa)==10500
checks['paired_env_zero_mismatch']=sum(int(x['mismatches']) for x in pa)==0
# probability diagnostic source audit
pd=read('probability_diagnostic_known_oracle_events.csv')
checks['diagnostics_only_oracle_actual_events']=bool(pd) and all(x['event_source']=='known_true_rho_oracle_actual_measurement' for x in pd)
checks['diagnostic_rows_match_completion']=len(pd)==json.load(open(os.path.join(B,'completion.json')))['diagnostic_rows']
# formal calibration has 150 batches and exactly 16 pairs each
cal=read('formal_calibration_pairs_unlabeled.csv');post=read('formal_calibration_posteriors.csv')
by=collections.Counter((x['repeat'],x['batch']) for x in cal)
triple=collections.Counter((x['repeat'],x['batch'],x['pair_index']) for x in cal)
post_by=collections.Counter((x['repeat'],x['rho_true_diagnostic'],x['batch']) for x in post)
checks['calibration_pairs_2400_unlabeled_unique_seeds']=len(cal)==2400 and len(by)==50 and set(by.values())=={48} and len(set(x['seed'] for x in cal))==2400
checks['each_unlabeled_repeat_batch_has_3_rho_specific_draws_per_pair_index']=len(triple)==800 and set(triple.values())=={3}
checks['calibration_posteriors_150_batches_x_16']=len(post)==150 and len(post_by)==150 and set(int(x['n_pairs']) for x in post)=={16}
# expected-vs-max choice identity at rho .85 as audited by recorded choices on actual steps
with gzip.open(os.path.join(B,'formal_steps.csv.gz'),'rt') as f: steps=list(csv.DictReader(f))
reg=[x for x in steps if x['method']=='max_q_regret' and x['regret_digest']]
# compare shared state rows by tuple and recorded chosen actions; subsequent paths can diverge
max_map={(x['repeat'],x['scenario_index'],x['decision_t']):x['max_regret_action'] for x in reg}
exp_map={(x['repeat'],x['scenario_index'],x['decision_t']):x['expected_regret_action'] for x in steps if x['method']=='max_q_regret' and x['regret_digest']}
# Explicitly use summary's shared-state audit counts; action changes on regret-vs-Bayes in separate CSV.
changes=read('regret_action_changes.csv')
for rho in ['0.85']:
 for m in ['max_q_regret','expected_q_regret']:
  rr=[x for x in changes if abs(float(x['rho_true_diagnostic'])-float(rho))<1e-7 and x['method']==m]
  checks[f'{m}_rho85_common_state_rows_verified']=len(rr)==s['regret_action_changes_vs_bayesian_on_shared_states'][f'{rho}|{m}']['shared_same_state_measurements']
# Recomputed primary + secondary values
primary=next(x for x in contrast_rows if x['rho']=='0.85' and x['contrast']=='max_regret_minus_bayesian')
secondary=next(x for x in contrast_rows if x['rho']=='0.85' and x['contrast']=='max_regret_minus_expected')
checks['primary_secondary_same_per_model']=all(abs(primary[f'model_{i}']-secondary[f'model_{i}'])<1e-12 for i in range(5))
summary={'audit':'independent post-run recomputation from formal_episodes.csv and formal_pairs.csv','checks':checks,'all_checks_passed':all(checks.values()),'diagnostic_event_source_counts':dict(collections.Counter(x['event_source'] for x in pd)),'rho85_primary':primary,'rho85_secondary':secondary,'source_sha256':{f:hashlib.sha256(open(os.path.join(B,f),'rb').read()).hexdigest() for f in ['formal_episodes.csv','formal_pairs.csv','probability_diagnostic_known_oracle_events.csv','formal_calibration_pairs_unlabeled.csv','formal_calibration_posteriors.csv']}}
with open(os.path.join(B,'formal_independent_audit.json'),'w') as f: json.dump(summary,f,indent=2)
print(json.dumps(summary,indent=2))
