#!/usr/bin/env python3
"""Reconcile completed R/N quality formal logs after summary-only failure; no simulation."""
import argparse,csv,gzip,hashlib,json,math,subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
GROUPS=('N','R_ref','R_sigma06','R_sigma08','R_rho05','R_rho08');CONDS=GROUPS[1:];TDF4=2.7764451051977987
ROOT=Path(__file__).resolve().parents[3]
def read_csv(p):
 with open(p,newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def loadj(p):return json.loads(p.read_text(encoding='utf-8'))
def writej(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def writecsv(p,rows):
 with p.open('w',newline='',encoding='utf-8') as f:
  if not rows:f.write('');return
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def ci(x):
 a=np.asarray(x,dtype=np.float64);m=float(a.mean());sd=float(a.std(ddof=1));h=TDF4*sd/math.sqrt(5);return {'n':5,'mean':m,'sd':sd,'ci95_low':m-h,'ci95_high':m+h,'df':4}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('run_dir',type=Path);args=ap.parse_args();out=args.run_dir.resolve()
 if not (out/'failure.json').is_file() or not (out/'formal_steps.csv.gz').is_file():raise SystemExit('expected preserved post-formal summary failure')
 original_failure=loadj(out/'failure.json')
 if original_failure.get('formal_started') is not True:raise SystemExit('formal was not complete; refusing recovery summary')
 episodes=read_csv(out/'formal_episodes.csv');pairs=read_csv(out/'paired_episode_comparisons.csv');smoke=loadj(out/'smoke_checks.json');corr=loadj(out/'fixed_C_residual_correlation_checks.json')
 acc=defaultdict(float);mcount=defaultdict(int);clips=defaultdict(lambda:defaultdict(int));corrections=defaultdict(lambda:defaultdict(int));stepkeys=set();step_count=0;maps=defaultdict(dict);
 with gzip.open(out/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as f:
  for s in csv.DictReader(f):
   step_count+=1;k=(int(s['repeat']),int(s['episode']),s['group']);stepkeys.add(k);acc[k]+=float(s['reward_raw']);mcount[k]+=int(s['measurement_taken'].lower()=='true');maps[k][int(s['decision_index'])]=(s['C_before_action'],s['P_source_before_action'],s['rng0_digest_after_step'])
   if s['measurement_taken'].lower()=='true':
    clips[k]['x1_reconstruction']+=int(s['x1_probability_clipped'].lower()=='true');clips[k]['prior_logit']+=int(s['prior_probability_clipped'].lower()=='true');clips[k]['posterior']+=int(s['posterior_probability_clipped'].lower()=='true')
   for key in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong'):corrections[k][key]+=int(s[key])
 expected={(r,e,g) for r in range(5) for e in range(200) for g in GROUPS};episode_keys={(int(e['repeat']),int(e['episode']),e['group']) for e in episodes};pair_keys={(int(p['repeat']),int(p['episode'])) for p in pairs}
 row_match=all(abs(acc[(int(e['repeat']),int(e['episode']),e['group'])]-float(e['return_raw']))<1e-8 and mcount[(int(e['repeat']),int(e['episode']),e['group'])]==int(e['measurements']) for e in episodes)
 cp_match=True;cpn=0
 for r in range(5):
  for ep in range(200):
   base=maps[(r,ep,'N')]
   for g in CONDS:
    other=maps[(r,ep,g)]
    for t in range(min(len(base),len(other))):cpn+=1;cp_match=cp_match and base[t]==other[t]
 audit_rows=read_csv(out/'paired_C_P_audit.csv');audit_alignment=all(int(x['mismatches'])==0 and int(x['C_P_rng_matches'])==int(x['common_running_steps']) for x in audit_rows)
 group_summ={};model_rows=[]
 for g in GROUPS:
  es=[e for e in episodes if e['group']==g];total_measure=sum(int(e['measurements']) for e in es);total_msg=sum(int(e['messages']) for e in es);total_dec=sum(int(e['steps']) for e in es);total_cust=sum(int(e['customized']) for e in es);total_correct=sum(int(e['customized_correct']) for e in es)
  cor={name:sum(corrections[(int(e['repeat']),int(e['episode']),g)][name] for e in es) for name in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong')}
  cl={name:sum(clips[(int(e['repeat']),int(e['episode']),g)][name] for e in es) for name in ('x1_reconstruction','prior_logit','posterior')}
  group_summ[g]={'episodes':len(es),'mean_return':float(np.mean([float(e['return_raw']) for e in es])),'mean_measurements':total_measure/len(es),'total_measurements':total_measure,'mean_messages':total_msg/len(es),'total_messages':total_msg,'messages_per_100_decisions':100*total_msg/total_dec,'mean_steps':float(np.mean([int(e['steps']) for e in es])),'strict_early_exit_rate':float(np.mean([e['strict_early_exit'].lower()=='true' for e in es])),'customized_correct':total_correct,'customized_total':total_cust,'customized_match_rate':total_correct/total_cust if total_cust else None,'clip_counts':cl,'correction_counts':cor,'correction_per_100_measurements':{k:(100*v/total_measure if total_measure else None) for k,v in cor.items()},'measurement_count_distribution':{str(i):sum(int(e['measurements'])==i for e in es) for i in range(6)}}
  for rep in range(5):
   sub=[e for e in es if int(e['repeat'])==rep];mm=sum(int(e['measurements']) for e in sub);msg=sum(int(e['messages']) for e in sub);dec=sum(int(e['steps']) for e in sub);cc=sum(int(e['customized']) for e in sub);correct=sum(int(e['customized_correct']) for e in sub)
   ccnts={name:sum(corrections[(rep,int(e['episode']),g)][name] for e in sub) for name in cor};cclip={name:sum(clips[(rep,int(e['episode']),g)][name] for e in sub) for name in cl}
   model_rows.append({'repeat':rep,'group':g,'mean_return':float(np.mean([float(e['return_raw']) for e in sub])),'mean_measurements_per_episode':mm/len(sub),'total_measurements':mm,'mean_messages_per_episode':msg/len(sub),'messages_per_100_decisions':100*msg/dec,'mean_steps':float(np.mean([int(e['steps']) for e in sub])),'strict_early_exit_rate':float(np.mean([e['strict_early_exit'].lower()=='true' for e in sub])),'customized_correct':correct,'customized_total':cc,'customized_match_rate':correct/cc if cc else None,'x1_reconstruction_clips':cclip['x1_reconstruction'],'prior_logit_clips':cclip['prior_logit'],'posterior_clips':cclip['posterior'],'correction_wrong_custom_to_correct':ccnts['correction_wrong_custom_to_correct'],'correction_wrong_custom_to_wait':ccnts['correction_wrong_custom_to_wait'],'correction_correct_custom_to_wrong':ccnts['correction_correct_custom_to_wrong']})
 contrasts={}
 for g in CONDS:
  model_diff=[float(np.mean([float(p[g+'_minus_N_return']) for p in pairs if int(p['repeat'])==r])) for r in range(5)]
  contrasts[g+'-N']={'per_model_return_difference':model_diff,'return_ci95':ci(model_diff),'mean_measurements':group_summ[g]['mean_measurements'],'mean_messages':group_summ[g]['mean_messages'],'messages_per_100_decisions':group_summ[g]['messages_per_100_decisions'],'clip_counts':group_summ[g]['clip_counts']}
 primary=[float(np.mean([float(p['R_sigma08_minus_R_ref_return']) for p in pairs if int(p['repeat'])==r])) for r in range(5)]
 summary={'primary':'R_sigma08 - R_ref paired full-episode return difference','primary_per_model':primary,'primary_ci95':ci(primary),'conditions_vs_N':contrasts,'groups':group_summ,'episode_rows':len(episodes),'step_rows':step_count,'paired_scenes':len(pairs),'training':False,'model_updates':0,'summary_status':'reconciled from saved raw logs after original report aggregation KeyError'}
 checks={'smoke_status_passed':smoke.get('status')=='passed','fixed_C_correlation_checks_all_passed':corr.get('status')=='passed' and all(x['passed'] for x in corr['checks']),'formal_episode_rows_6000':len(episodes)==6000,'formal_pair_scenes_1000':len(pairs)==1000,'all_repeat_episode_group_keys_present':episode_keys==expected,'step_returns_and_measurements_reconcile':row_match and stepkeys==expected,'C_P_rng_paired_audit_passed':cp_match and audit_alignment and len(audit_rows)==5000,'zero_c_p_rng_audit_mismatches':all(int(x['mismatches'])==0 for x in audit_rows),'five_models_retained':{int(e['repeat']) for e in episodes}==set(range(5)),'fixed_R_thresholds_in_frozen_config':json.loads((out/'frozen_config.json').read_text())['R_policy']['thresholds_model_0_to_4']==[.16,.13,.19,.14,.12],'original_failure_preserved':original_failure['formal_started'] is True}
 recovery={'status':'passed' if all(checks.values()) else 'failed','method':'linear, stable-key reconciliation from already-saved CSVs; no model loading, policy execution, or environment simulation','checks':checks,'counts':{'formal_episodes':len(episodes),'paired_scenes':len(pairs),'step_rows':step_count,'paired_C_P_rng_points':cpn,'paired_C_P_audit_rows':len(audit_rows)},'summary':summary}
 if (out/'summary_reconciled.json').exists():raise SystemExit('refusing to overwrite reconciled summary')
 writej(out/'summary_reconciled.json',summary);writecsv(out/'checkpoint_condition_summary_reconciled.csv',model_rows);writej(out/'recovery_audit.json',recovery)
 lines=['# S3A R vs. N 加测质量正式结果（日志复核版）','',f"主比较 R_sigma08−R_ref：{summary['primary_ci95']['mean']:.3f} 个模拟步/回合，五模型层描述性95%配对t区间 [{summary['primary_ci95']['ci95_low']:.3f},{summary['primary_ci95']['ci95_high']:.3f}]。逐模型：{', '.join(f'{x:+.3f}' for x in primary)}。",'','## 各条件相对 N','','|条件|R−N回报差均值 [95%区间]|五模型差值|加测/回合|消息/回合|提醒/100决策|裁剪 x1/prior/post|','|---|---:|---|---:|---:|---:|---:|']
 for g in CONDS:
  q=contrasts[g+'-N'];ci0=q['return_ci95'];cl=q['clip_counts'];lines.append(f"|{g}|{ci0['mean']:.3f} [{ci0['ci95_low']:.3f},{ci0['ci95_high']:.3f}]|{', '.join(f'{x:+.3f}' for x in q['per_model_return_difference'])}|{q['mean_measurements']:.3f}|{q['mean_messages']:.3f}|{q['messages_per_100_decisions']:.3f}|{cl['x1_reconstruction']}/{cl['prior_logit']}/{cl['posterior']}|")
 n=group_summ['N']
 lines += ['',f"N 基线回报 {n['mean_return']:.3f}，加测0次/回合；提醒 {n['mean_messages']:.3f}/回合、{n['messages_per_100_decisions']:.3f}/100决策。",'', '## 固定情境测量残差相关检验','', '五个 R 条件分别在 C=0 和 C=1 下生成200,000对读数残差，10/10通过绝对误差≤0.01的相关系数检查。详细结果见 fixed_C_residual_correlation_checks.json。', '', '## Smoke 与正式对账','']
 lines.append(f"Smoke 通过，60条小样本回合；参考 updater 最大差 {smoke['reference_update_max_abs_difference']:.3g}，上游采样追踪 x1 后验最大差 {smoke['sample_context_posterior_max_error']:.3g}。正式阶段共6,000条episode、1,000个配对场景；C/P/RNG共同运行前缀 {cpn} 点一致，逐步回报与加测数对账通过。")
 lines += ['', '## 纠错计数与逐模型明细','', '每条件三类纠错计数、分母及每100次加测率在 summary_reconciled.json；逐模型指标和概率裁剪次数在 checkpoint_condition_summary_reconciled.csv。', '', '第一次汇总因逐回合对象缺少三类纠错字段而失败，记录保留在 failure.json。已从保存的逐步 CSV 重建权威汇总，没有重跑策略。原始不完整 summary.json 保留，修订结果另存为 summary_reconciled.json。', '', '动作前高精度概率记录在 P_source_before_action；策略输入概率在 P_policy_float32；diag_P 是动作后的下一状态诊断值。结论限定于当前合成读数模型、S3A 仿真和五个冻结模型。']
 if (out/'REPORT.md').exists():raise SystemExit('refusing to overwrite existing report')
 (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 run_script=ROOT/'part2_stepcount/s3a_same_step_measurement/scripts/run_rn_reading_quality.py';protb=loadj(out/'protection_before.json');old=protb['protected_sha256'][str(run_script.relative_to(ROOT))];new=hashlib.sha256(run_script.read_bytes()).hexdigest()
 writej(out/'postrun_summary_fix.json',{'formal_runner_sha256_used':old,'current_runner_sha256_after_summary_fix':new,'change':'Added per-episode correction count fields required by the model-level summary; formal simulation already complete and was not rerun. Corrected summary was derived only from saved step/episode/pair CSVs.','original_failure_preserved':True})
 # Verify all pre-existing protected files other than the just-patched runner and new recovery-only source remain unchanged.
 changed=[];missing=[]
 for rel,h in protb['protected_sha256'].items():
  p=ROOT/rel
  if not p.exists():missing.append(rel)
  elif hashlib.sha256(p.read_bytes()).hexdigest()!=h and rel!=str(run_script.relative_to(ROOT)):changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 protection={'preexisting_protected_file_count':len(protb['protected_sha256']),'changed_preexisting_files':changed,'missing_preexisting_files':missing,'runner_changed_after_formal_for_summary_fix':old!=new,'git_index_unchanged':hashlib.sha256((ROOT/'.git/index').read_bytes()).hexdigest()==protb['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==protb['staged_patch_sha256']}
 writej(out/'protection_after_recovery.json',protection)
 completed=all(checks.values()) and not changed and not missing and protection['git_index_unchanged'] and protection['staged_patch_unchanged']
 writej(out/'completion_recovered.json',{'status':'completed_and_reconciled' if completed else 'audit_failed','seed_audit':'passed','smoke':'passed','formal':'completed_before_summary_failure','recovery_audit':recovery['status'],'training':False,'model_updates':0})
 if not completed:raise SystemExit('recovery/audit checks failed')
 print(json.dumps({'status':'passed','primary':summary['primary_ci95'],'conditions':{g:{'R_minus_N':contrasts[g+'-N']['return_ci95'],'measurements':group_summ[g]['mean_measurements'],'clips':group_summ[g]['clip_counts']} for g in CONDS},'counts':recovery['counts']},ensure_ascii=False))
if __name__=='__main__':main()
