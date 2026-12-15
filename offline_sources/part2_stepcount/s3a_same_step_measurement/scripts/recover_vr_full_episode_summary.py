#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild V/R summaries from fully persisted episode/step logs; never runs policies."""
import argparse,csv,gzip,hashlib,json,math,platform,subprocess
from pathlib import Path
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve();TASK=HERE.parents[1];ROOT=TASK.parent.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def writecsv(p,rows):
 if not rows:Path(p).write_text('',encoding='utf-8');return
 with Path(p).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def ci(x):
 a=np.asarray(x,dtype=np.float64);n=len(a);m=float(a.mean())
 if n<2:return {'n':n,'mean':m,'ci95_low':None,'ci95_high':None,'df':max(0,n-1)}
 h=float(stats.t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n))
 return {'n':n,'mean':m,'sd':float(a.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}
def b(v):return str(v).strip().lower() in ('true','1','yes')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True);args=ap.parse_args();out=TASK/'outputs'/args.run_id
 if not out.is_dir():raise FileNotFoundError(out)
 for f in ('summary.json','checkpoint_summary.csv','REPORT.md','recovery.json','completion.json'):
  if (out/f).exists():raise FileExistsError(f'refuse to overwrite existing {out/f}')
 failure=readj(out/'failure.json')
 if failure.get('error')!="'V_minus_R_return'" or not failure.get('formal_started'):raise RuntimeError('unexpected failure signature; recovery not applicable')
 episodes=list(csv.DictReader((out/'formal_episodes.csv').open(newline='',encoding='utf-8')))
 paired=list(csv.DictReader((out/'paired_episode_comparisons.csv').open(newline='',encoding='utf-8')))
 with gzip.open(out/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as f:steps=list(csv.DictReader(f))
 if len(episodes)!=2000 or len(paired)!=1000 or not steps:raise RuntimeError(f'incomplete raw files episodes={len(episodes)} paired={len(paired)} steps={len(steps)}')
 key=lambda x:(int(x['repeat']),int(x['episode']))
 epmap={(int(x['repeat']),int(x['episode']),x['group']):x for x in episodes}
 if len(epmap)!=len(episodes):raise RuntimeError('duplicate episode key')
 if set(x['group'] for x in episodes)!={'V','R'}:raise RuntimeError('unexpected groups')
 pmap={key(x):x for x in paired}
 if len(pmap)!=1000:raise RuntimeError('paired stable keys are incomplete or duplicated')
 for rep in range(5):
  for ep in range(200):
   k=(rep,ep);v=epmap[(*k,'V')];r=epmap[(*k,'R')];p=pmap[k]
   d=float(v['return_raw'])-float(r['return_raw'])
   if abs(d-float(p['V_minus_R_return_raw']))>1e-8:raise RuntimeError(f'paired return mismatch {k}')
 # Read frozen thresholds and source checkpoint fingerprints.
 frozen=readj(out/'R_thresholds_frozen.json');ck=readj(out/'checkpoint_manifest.json')['checkpoints']
 model_rows=[];summary_rows=[];deltas=[]
 for rep in range(5):
  gs={}
  for group in ('V','R'):
   er=[x for x in episodes if int(x['repeat'])==rep and x['group']==group]
   sr=[x for x in steps if int(x['repeat'])==rep and x['group']==group]
   if len(er)!=200:raise RuntimeError(f'missing episode rows rep={rep}, group={group}')
   measurements=[int(x['measurements']) for x in er];m_total=sum(measurements)
   custom_total=sum(int(x['customized']) for x in er);custom_correct=sum(int(x['customized_correct']) for x in er)
   corr={name:sum(int(x[name]) for x in er) for name in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong')}
   action_dist={str(a):sum(1 for x in sr if b(x['measurement_taken']) and int(x['pre_measurement_raw_action'])==a) for a in range(4)}
   qcalls=sum(1 for x in sr if int(float(x.get('hypothetical_draws') or 0))==32)
   threshold=float(frozen['thresholds_by_checkpoint'][str(rep)]['V_threshold'] if group=='V' else frozen['thresholds_by_checkpoint'][str(rep)]['R_threshold'])
   z={'mean_return':float(np.mean([float(x['return_raw']) for x in er])),'mean_measurements':float(np.mean(measurements)),
    'mean_messages':float(np.mean([int(x['messages']) for x in er])),'mean_steps':float(np.mean([int(x['steps']) for x in er])),
    'strict_early_exit_rate':float(np.mean([b(x['strict_early_exit']) for x in er])),
    'disengaged_at_step_51_rate':float(np.mean([b(x['disengaged_at_step_51']) for x in er])),
    'customized_correct':custom_correct,'customized_total':custom_total,'customized_match_rate':custom_correct/custom_total if custom_total else None,
    'actual_measurement_total':m_total,'measurement_count_distribution':{str(i):sum(n==i for n in measurements) for i in range(6)},
    'pre_measurement_raw_action_distribution_at_actual_measurement':action_dist,'q_score_calls':qcalls,
    'correction_counts':corr,'correction_per_100_actual_measurements':{name:100*count/m_total if m_total else None for name,count in corr.items()},'threshold':threshold}
   gs[group]=z
   row={'repeat':rep,'group':group,'checkpoint_sha256':ck[rep]['sha256'],'threshold':threshold}
   row.update({k:v for k,v in z.items() if k not in ('measurement_count_distribution','pre_measurement_raw_action_distribution_at_actual_measurement','correction_counts','correction_per_100_actual_measurements')})
   for a in range(4):row[f'measurement_action_{a}_count']=action_dist[str(a)]
   for name,count in corr.items():row[name+'_count']=count;row[name+'_per_100_measurements']=z['correction_per_100_actual_measurements'][name]
   for i,n in z['measurement_count_distribution'].items():row[f'episodes_with_{i}_measurements']=n
   summary_rows.append(row)
  gap=gs['V']['mean_measurements']-gs['R']['mean_measurements'];diff=gs['V']['mean_return']-gs['R']['mean_return'];deltas.append(float(np.mean([float(pmap[(rep,e)]['V_minus_R_return_raw']) for e in range(200)])))
  model_rows.append({'repeat':rep,'checkpoint_sha256':ck[rep]['sha256'],'groups':gs,'V_minus_R_return':diff,'V_minus_R_measurements_per_episode':gap,'usage_match_within_0_25':abs(gap)<=.25,'V_threshold':gs['V']['threshold'],'R_threshold':gs['R']['threshold']})
 for x in model_rows:
  if abs(x['V_minus_R_return']-deltas[x['repeat']])>1e-8:raise RuntimeError(f'model mean mismatch {x["repeat"]}')
 retci=ci(deltas);use_diff=float(np.mean([x['V_minus_R_measurements_per_episode'] for x in model_rows]));msg_diff=float(np.mean([x['groups']['V']['mean_messages']-x['groups']['R']['mean_messages'] for x in model_rows]))
 summary={'primary':'V-R paired full-episode raw cumulative simulated step reward','contrasts':{'V-R':{'per_model_return_difference':deltas,'return_ci95':retci,'mean_measurement_difference':use_diff,'mean_message_difference':msg_diff}},
  'checkpoint_results':model_rows,'usage_match_threshold_per_checkpoint':.25,'models_within_usage_threshold':sum(x['usage_match_within_0_25'] for x in model_rows),
  'formal_episode_rows':len(episodes),'formal_step_rows':len(steps),'training':False,'model_updates':0,'statistical_unit':'5 frozen DQN checkpoints; average 200 paired episodes within each checkpoint'}
 writej(out/'summary.json',summary);writecsv(out/'checkpoint_summary.csv',summary_rows)
 rng=readj(out/'protection_before.json');files=[];changed=[];missing=[]
 for rel,h in rng['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 gs=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 protection={'protected_file_count':len(rng['protected_sha256']),'changed':changed,'missing':missing,'git_index_unchanged':sha(ROOT/'.git/index')==rng['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==rng['staged_patch_sha256'],'git_status_short_after_recovery':gs}
 writej(out/'protection_after_recovery.json',protection)
 if changed or missing or not protection['git_index_unchanged'] or not protection['staged_patch_unchanged']:raise RuntimeError(f'protection integrity failure {protection}')
 freeze_hash=sha(out/'R_thresholds_frozen.json');expected=(out/'R_thresholds_frozen.sha256').read_text().split()[0]
 if freeze_hash!=expected:raise RuntimeError('frozen R threshold checksum mismatch')
 run_hash=rng['protected_sha256'][str((TASK/'scripts/run_vr_full_episode.py').relative_to(ROOT))]
 writej(out/'runtime_manifest.json',{'runtime_elapsed_seconds':None,'runtime_elapsed_note':'original runner raised a post-processing KeyError after saving all formal trajectories; elapsed time was not persisted','python':platform.python_version(),'numpy':np.__version__,'runner_sha256_at_execution':run_hash,'recovery_tool_sha256':sha(HERE),'R_threshold_freeze_sha256':freeze_hash,'checkpoint_hashes':[x['sha256'] for x in ck],'training_steps':0,'model_updates':0})
 # Human-readable report with action-intent counts and all correction numerators/denominators.
 lines=['# S3A 完整回合 V vs. R 正式结果（从已保存轨迹恢复汇总）','',f"V−R 主比较：{retci['mean']:.3f}，描述性95%配对 t 区间 [{retci['ci95_low']:.3f}, {retci['ci95_high']:.3f}]（五个冻结模型为统计单位，df=4）。",f"逐模型实际加测量标准达标：{summary['models_within_usage_threshold']}/5。原始回合与逐步轨迹完整；原 runner 在汇总阶段字段名错误，失败记录保留，汇总由恢复脚本仅根据落盘 CSV 重建。",'', '## 逐模型指标','','|模型|组|阈值|回报/回合|加测/回合|提醒/回合|提前退出|加测时原动作 0/1/2/3|错定制→正确/100次（次数/加测总数）|错定制→等待/100次（次数/加测总数）|正定制→错/100次（次数/加测总数）|V−R用量差|达标|','|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|']
 for x in model_rows:
  for g in ('V','R'):
   z=x['groups'][g];dist=z['pre_measurement_raw_action_distribution_at_actual_measurement'];den=z['actual_measurement_total'];corr=[]
   for name in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong'):
    n=z['correction_counts'][name];rate=z['correction_per_100_actual_measurements'][name];corr.append('N/A' if rate is None else f'{rate:.2f} ({n}/{den})')
   lines.append(f"|{x['repeat']}|{g}|{z['threshold']:.4f}|{z['mean_return']:.3f}|{z['mean_measurements']:.3f}|{z['mean_messages']:.3f}|{z['strict_early_exit_rate']:.3f}|{dist['0']}/{dist['1']}/{dist['2']}/{dist['3']}|{corr[0]}|{corr[1]}|{corr[2]}|{x['V_minus_R_measurements_per_episode']:+.3f}|{x['usage_match_within_0_25']}|")
 lines+=['','## 开发阈值与计算量','','|模型|V冻结阈值|V开发加测/回合|R冻结阈值|R开发加测/回合|开发差 R−V|','|---:|---:|---:|---:|---:|---:|']
 fr=readj(out/'R_thresholds_frozen.json')['thresholds_by_checkpoint']
 for i in range(5):
  z=fr[str(i)];lines.append(f"|{i}|{z['V_threshold']:.4f}|{z['V_dev_mean_measurements']:.3f}|{z['R_threshold']:.4f}|{z['R_dev_mean_measurements']:.3f}|{z['development_use_gap_R_minus_V']:+.3f}|")
 lines+=['',f"V−R 平均回报差 {retci['mean']:.3f} [{retci['ci95_low']:.3f}, {retci['ci95_high']:.3f}]；平均加测差 {use_diff:+.3f}/回合；平均提醒差 {msg_diff:+.3f}/回合。V 每回合 Q 评分调用次数见逐模型 summary；调用按符合时点和额度的 score(o) 计算。",'', '正式阈值只按开发集实际加测数选择，测试前冻结。训练和权重更新均未发生。完整逐回合 `formal_episodes.csv`、逐步 `formal_steps.csv.gz`、配对 `paired_episode_comparisons.csv`、逐模型 `checkpoint_summary.csv` 和所有阈值候选均保留。结论只适用于 S3A P_medium_noise、指定读数假设和五个冻结模型。','', '## 失败与恢复审计','',"原 `failure.json` 保留：正式回放完成并写出三份原始轨迹后，汇总代码引用了不存在的 `V_minus_R_return` 字段；实际配对列名为 `V_minus_R_return_raw`。恢复脚本没有调用模型或环境，只按稳定键重算配对均值并校验逐回合回报差。","",'复现原回放命令（已完成；首次运行在后处理阶段报错）：','```bash','MPLCONFIGDIR=/tmp/neurosync_nfuv_mpl PYTHONPYCACHEPREFIX=/tmp/neurosync_vr_pyc part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/run_vr_full_episode.py --run-id 20261213T1015_vr_full_episode','```','从已保存日志恢复汇总（本轮执行）：','```bash','MPLCONFIGDIR=/tmp/neurosync_nfuv_mpl part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/recover_vr_full_episode_summary.py --run-id 20261213T1015_vr_full_episode','```','']
 (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
 checks={'seed_audit_passed':readj(out/'seed_history_audit.json')['status']=='passed','smoke_passed':readj(out/'smoke_checks.json')['status']=='passed','R_thresholds_frozen_before_formal':frozen['formal_data_used'] is False,'all_2000_episode_rows_retained':len(episodes)==2000,'all_1000_paired_rows_retained':len(paired)==1000,'all_steps_within_51':all(0<int(x['steps'])<=51 for x in episodes),'pair_return_differences_recomputed':True,'protection_unchanged':not changed and not missing and protection['git_index_unchanged'] and protection['staged_patch_unchanged'],'no_model_updates':True}
 writej(out/'final_audit.json',{'status':'passed' if all(checks.values()) else 'failed','checks':checks,'primary_V_minus_R':retci,'per_model_measurement_gap':[x['V_minus_R_measurements_per_episode'] for x in model_rows],'models_within_0_25':summary['models_within_usage_threshold']})
 writej(out/'recovery.json',{'status':'raw_formal_trajectories_complete_summary_recovered','source_failure':failure,'source_rows':{'formal_episodes':len(episodes),'paired_episode_comparisons':len(paired),'formal_steps':len(steps)},'no_model_loading_or_environment_replay':True,'paired_key':'repeat,episode','difference_field':'V_minus_R_return_raw'})
 writej(out/'completion.json',{'status':'completed_with_summary_recovery','formal_trajectories':'complete','summary':'recomputed from persisted logs','training':False,'model_updates':0,'source_failure_preserved':True})
 print(json.dumps({'primary_V_minus_R':retci,'models_within_0_25':summary['models_within_usage_threshold'],'per_model_use_gap':[x['V_minus_R_measurements_per_episode'] for x in model_rows],'formal_rows':len(episodes),'step_rows':len(steps)},ensure_ascii=False))
if __name__=='__main__':main()
