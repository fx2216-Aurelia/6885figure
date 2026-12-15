#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent CSV/hash audit for the completed Round 3 replay (no model loading)."""
import argparse,csv,hashlib,json,math,statistics
from pathlib import Path
from scipy import stats
ROOT=Path(__file__).resolve().parents[3]
TASK=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(path):
 with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def ci(v):
 n=len(v);m=sum(v)/n;h=stats.t.ppf(.975,n-1)*statistics.stdev(v)/math.sqrt(n)
 return {'n':n,'mean':m,'low':m-h,'high':m+h,'df':n-1}
def truth(x):return str(x).lower() in ('true','1','yes')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True);a=ap.parse_args();out=TASK/'outputs'/a.run_id
 manifest=rows(out/'seed_manifest.csv'); audit=json.loads((out/'seed_history_audit_prerun.json').read_text()); seedvals={int(x['seed']) for x in manifest}
 scores=rows(out/'candidate_scores.csv'); selected=json.loads((out/'selection_frozen.json').read_text()); pairs=rows(out/'paired_futures.csv'); snaps=rows(out/'snapshot_summary.csv'); batches=rows(out/'batch_summary.csv'); cps=rows(out/'checkpoint_summary.csv'); before=json.loads((out/'protection_before.json').read_text())
 checks={};checks['seed_manifest_unique_and_preflight_passed']=len(manifest)==31504==len(seedvals) and audit['status']=='passed' and not audit['overlap']
 checks['25_pool_lists_frozen_before_actual_read']=len(selected['pools'])==25 and selected['status']=='frozen_before_any_formal_actual_reads_or_outcome_replays'
 # Recreate both rosters independently from the frozen candidate score table.
 roster_ok=True
 for k,pool in selected['pools'].items():
  r=int(pool['repeat']);b=int(pool['batch']);cand=[x for x in scores if int(x['repeat'])==r and int(x['batch'])==b];n=len(cand);budget=min(5,n)
  u=[int(x['candidate_id']) for x in sorted(cand,key=lambda x:(float(x['u_distance']),x['candidate_key']))[:budget]]
  v=[int(x['candidate_id']) for x in sorted(cand,key=lambda x:(-float(x['V_expected_Q_gain']),x['candidate_key']))[:budget]]
  if u!=pool['U_candidate_ids'] or v!=pool['V_candidate_ids'] or pool['k']!=budget:roster_ok=False
 checks['U_V_rosters_recomputed_from_scores']=roster_ok and sha(out/'selection_frozen.json')==(out/'selection_frozen.sha256').read_text().split()[0]
 union={int(cid) for x in selected['pools'].values() for key in ('U_candidate_ids','V_candidate_ids') for cid in x[key]}
 checks['paired_future_rows_match_selected_union_x20']=len(union)==202 and len(pairs)==len(union)*20
 counts={}
 for label in ('U','V'):
  sub=[x for x in pairs if truth(x[label+'_selected'])];wrong=[x for x in sub if truth(x['A_baseline_wrong_custom'])];correct=[x for x in sub if truth(x['A_baseline_correct_custom'])]
  values={'selected_snapshot_future_pairs':len(sub),'fix_wrong_to_correct':sum(x['custom_transition']=='wrong_custom_to_correct_custom' for x in sub),'wrong_baseline_den':len(wrong),'wrong_to_wait':sum(x['custom_transition']=='wrong_custom_to_wait' for x in sub),'correct_to_wrong':sum(x['custom_transition']=='correct_custom_to_wrong_custom' for x in sub),'correct_baseline_den':len(correct)}
  values['fix_per_100_pairs']=100*values['fix_wrong_to_correct']/len(sub);counts[label]=values
 summary=json.loads((out/'summary.json').read_text());stored=summary['correction_diagnostics'];corr_ok=True
 for label in ('U','V'):
  x=counts[label];y=stored[label]
  corr_ok &= (x['selected_snapshot_future_pairs']==y['selected_snapshot_future_pairs'] and x['fix_wrong_to_correct']==y['wrong_custom_to_correct_custom']['count'] and x['wrong_baseline_den']==y['wrong_custom_to_correct_custom']['denominator_baseline_wrong_custom'] and x['wrong_to_wait']==y['wrong_custom_to_wait']['count'] and x['correct_to_wrong']==y['correct_custom_to_wrong_custom']['count'] and x['correct_baseline_den']==y['correct_custom_to_wrong_custom']['denominator_baseline_correct_custom'])
 checks['custom_transition_counts_recomputed_from_raw_pairs']=bool(corr_ok)
 # Recompute checkpoint-level primary and U/V-vs-no-read CIs.
 vals={k:[float(x[k]) for x in cps] for k in ('mean_V_minus_U','mean_U_B_minus_A','mean_V_B_minus_A')}
 ciout={k:ci(v) for k,v in vals.items()};expected=summary['checkpoint_level_ci95'];ci_ok=True
 for k,x in ciout.items():
  yy=expected[k];ci_ok &= abs(x['mean']-yy['mean'])<1e-9 and abs(x['low']-yy['ci95_low'])<1e-9 and abs(x['high']-yy['ci95_high'])<1e-9
 checks['checkpoint_level_t_intervals_recomputed']=bool(ci_ok)
 protected=before['protected_sha256'];changed=[p for p,h in protected.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
 intentional='part2_stepcount/s3a_same_step_measurement/outputs/20261212T2335_same_budget_replication_design/PLAN.md'
 allowed=(changed==[intentional] and not json.loads((out/'protection_after.json').read_text())['missing'])
 checks['protected_inventory_24_files_and_documented_plan_correction']=len(protected)==24 and allowed
 checks['protected_code_checkpoints_and_prior_results_unchanged']=not [p for p in changed if 'checkpoints/' in p or '/scripts/' in p or '20261212T2025_same_budget_selection_r2' in p]
 checks['smoke_passed']=json.loads((out/'smoke_checks.json').read_text())['status']=='passed'
 checks['training_updates_zero']=json.loads((out/'runtime_manifest.json').read_text())['training_steps']==0 and json.loads((out/'runtime_manifest.json').read_text())['model_updates']==0
 result={'status':'passed' if all(checks.values()) else 'failed','checks':checks,'observed':{'candidate_count':len(scores),'unique_selected_snapshots':len(union),'paired_futures':len(pairs),'batch_rows':len(batches),'checkpoint_rows':len(cps),'protected_file_count':len(protected),'unchanged_protected_file_count':len(protected)-len(changed),'intentional_documentation_change':changed,'correction_counts':counts,'recomputed_checkpoint_CIs':ciout}}
 (out/'audit_recomputed.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 if not all(checks.values()):raise SystemExit(json.dumps(result,ensure_ascii=False,indent=2))
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
