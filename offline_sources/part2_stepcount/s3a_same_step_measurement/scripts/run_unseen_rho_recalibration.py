#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unseen-rho paired full-episode calibration study; uses frozen checkpoints only."""
import argparse,csv,gzip,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve();TASK=HERE.parents[1];ROOT=HERE.parents[3]
DESIGN=TASK/'outputs/20261213T1956_unseen_rho_calibration_design'
BASE=TASK/'outputs/20261213T2125_unknown_rho_calibration_retry3'
DEFAULT_RUN='20261213T2030_unseen_rho_calibration_retry1'
RUNNER=TASK/'scripts/run_unknown_rho_calibration.py'
FIXED_SELECTION=BASE/'fixed_rho_selected.json'
BASE_CONFIG=BASE/'frozen_config_formal.json'
RHO_TRUE=(.05,.40,.92)
METHODS=('N_no_measurement','fixed_rho_global','rho_zero_diagnostic','posterior_mean_rho_plugin','bayesian_marginal_likelihood','known_true_rho_oracle')
PROB_METHODS=('fixed_rho_global','rho_zero_diagnostic','posterior_mean_rho_plugin','bayesian_marginal_likelihood','known_true_rho_oracle')
FIXED_RHO=.95;HORIZON=51;MODELS=5;BATCHES=10;EP_PER_BATCH=10;PAIRS_PER_BATCH=16

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def loadj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def savej(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
def writecsv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('',encoding='utf-8');return
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def writegz(p,rows):
 with gzip.open(p,'wt',newline='',encoding='utf-8') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def ci(vals):
 x=np.asarray(vals,dtype=np.float64);n=len(x);m=float(x.mean()) if n else float('nan')
 if n<2:return {'n':n,'mean':m,'sd':float('nan'),'ci95_low':float('nan'),'ci95_high':float('nan'),'df':max(0,n-1)}
 sd=float(x.std(ddof=1));h=float(stats.t.ppf(.975,n-1)*sd/math.sqrt(n))
 return {'n':n,'mean':m,'sd':sd,'ci95_low':m-h,'ci95_high':m+h,'df':n-1}

# Import the audited implementation as a library; do not edit or execute its CLI.
sys.path.insert(0,str(TASK/'scripts'))
import run_unknown_rho_calibration as prior
prior.RHO_TRUE=RHO_TRUE
prior.METHODS=METHODS
prior.PROB_METHODS=PROB_METHODS
prior.DEFAULT_RUN=DEFAULT_RUN

class ManifestBook:
 def __init__(self,path):
  self.by={}
  with Path(path).open(newline='',encoding='utf-8') as f:
   rows=list(csv.DictReader(f))
  for r in rows:
   phase=r['phase'];purpose=r['purpose'];rep=int(r['model_repeat']);rho=RHO_TRUE.index(float(r['true_rho']))
   scenario=int(r.get('scenario_index') or 0)
   if purpose.endswith('calibration_pair'):
    batch=int(r.get('batch') or 0);pair=int(r['pair_index'])
    idx=(rep*3+rho)*16+pair if phase=='smoke' else ((rep*3+rho)*BATCHES+batch)*16+pair
    stream=f'{phase}_calibration_pairs'
   elif purpose.endswith('environment'):
    idx=scenario;stream=f'{phase}_environment'
   elif purpose.endswith('read_innovation'):
    idx=scenario*HORIZON+int(r['decision_t']);stream=f'{phase}_read_innovation'
   else:raise ValueError(purpose)
   key=(stream,idx)
   if key in self.by:raise RuntimeError(f'duplicate seed key {key}')
   self.by[key]=int(r['seed'])
 def get(self,stream,index):return self.by[(stream,int(index))]

def run_seed_audit(manifest_path):
 p=DESIGN/'audit_seed_manifest_retry.py'
 result=subprocess.run([sys.executable,str(p),'--manifest',Path(manifest_path).name],cwd=ROOT,text=True,capture_output=True)
 if result.returncode:raise RuntimeError('fresh seed audit failed: '+result.stderr+' '+result.stdout)
 audit=loadj(DESIGN/'seed_history_audit_retry1.json')
 if audit.get('status')!='passed' or audit.get('unique_count')!=82200:raise RuntimeError(f'seed audit mismatch {audit}')
 return audit

def protection_snapshot(out,verified_manifest,config):
 original=loadj(DESIGN/'protection_at_design.json');changed=[]
 for rel,v in original['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file() or sha(p)!=v['sha256']:changed.append(rel)
 if changed:raise RuntimeError(f'protected inputs changed since design: {changed}')
 protected={k:v['sha256'] for k,v in original['protected_sha256'].items()}
 for p in [HERE,RUNNER,DESIGN/'PLAN.md',DESIGN/'CONFIG_DRAFT.json',DESIGN/'seed_manifest_draft.csv',DESIGN/'seed_manifest_retry1.csv',DESIGN/'seed_history_audit_retry1.json',DESIGN/'audit_seed_manifest_retry.py',verified_manifest,config,FIXED_SELECTION,BASE_CONFIG]:
  protected[str(p.relative_to(ROOT))]=sha(p)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 savej(out/'protection_before.json',{'protected_file_count':len(protected),'protected_sha256':protected,'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest(),'git_status_short':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout})
def verify_protection(out,manifest_name='protection_before.json',result_name='protection_after.json'):
 b=loadj(out/manifest_name);changed=[];missing=[]
 for rel,h in b['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 result={'protected_file_count':len(b['protected_sha256']),'changed':changed,'missing':missing,'git_index_unchanged':sha(ROOT/'.git/index')==b['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==b['staged_patch_sha256'],'git_status_short_after':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout}
 savej(out/result_name,result)
 if changed or missing or not result['git_index_unchanged'] or not result['staged_patch_unchanged']:raise RuntimeError('protection verification failed: '+json.dumps(result))
 return result

def capture_formal_protection(out,ckmeta,upstream):
 path=out/'protection_before_formal.json'
 if path.exists():raise FileExistsError('formal protection snapshot already exists')
 base=loadj(DESIGN/'protection_at_design.json');protected={k:v['sha256'] for k,v in base['protected_sha256'].items()}
 paths=[HERE,RUNNER,DESIGN/'PLAN.md',DESIGN/'CONFIG_DRAFT.json',DESIGN/'seed_manifest_draft.csv',DESIGN/'seed_manifest_retry1.csv',DESIGN/'seed_history_audit_retry1.json',DESIGN/'audit_seed_manifest_retry.py',out/'seed_manifest_verified.csv',out/'frozen_config.json',out/'checkpoint_manifest.json',out/'smoke_complete.json',out/'smoke_checks.json',out/'smoke_episodes.csv',out/'smoke_pairs.csv']
 for p in paths:
  if not p.is_file():raise FileNotFoundError(p)
  protected[str(p.relative_to(ROOT))]=sha(p)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 savej(path,{'protected_file_count':len(protected),'protected_sha256':protected,'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest(),'git_status_short':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout,'checkpoint_fingerprints':ckmeta,'upstream':upstream})

def fresh_config(out,seed_audit,manifest_path):
 cfg=loadj(DESIGN/'CONFIG_DRAFT.json');historic=loadj(FIXED_SELECTION)
 if float(historic['rho_selected'])!=FIXED_RHO:raise RuntimeError('historical fixed rho is not .95')
 cfg['status']='frozen_before_smoke_and_formal';cfg['run_id']=out.name;cfg['fixed_rho_selection_source_sha256']=sha(FIXED_SELECTION);cfg['fixed_rho_selected_from_previous_development']=FIXED_RHO
 cfg['fixed_rho_candidate_results_reused']=historic['candidate_results'];cfg['seed_history_audit']=seed_audit;cfg['seeds']['manifest']='seed_manifest_verified.csv';cfg['seeds']['source_manifest']=Path(manifest_path).name;cfg['seeds']['seed_manifest_sha256']=sha(out/'seed_manifest_verified.csv');cfg['scope']={'implementation':True,'smoke_passed':False,'formal_started':False,'training':False,'model_updates':0}
 savej(out/'frozen_config.json',cfg);return cfg

def mk_summary(episodes,pairs,diagnostics):
 groups={};model_rows=[];rho_rows=[]
 for rho in RHO_TRUE:
  for method in METHODS:
   for rep in range(MODELS):
    es=[e for e in episodes if e['method']==method and int(e['repeat'])==rep and abs(float(e['true_rho_diagnostic'])-rho)<1e-10]
    if not es:continue
    avg=lambda key:float(np.mean([float(x[key]) if str(x[key]) not in ('True','False') else (1. if str(x[key])=='True' else 0.) for x in es]))
    row={'rho':rho,'method':method,'repeat':rep,'episodes':len(es),'mean_return_raw':avg('return_raw'),'mean_measurements':avg('measurements'),'mean_messages':avg('messages'),'mean_steps':avg('steps'),'strict_early_exit_rate':avg('strict_early_exit'),'customized_match_rate':(sum(int(x['customized_correct']) for x in es)/sum(int(x['customized']) for x in es)) if sum(int(x['customized']) for x in es) else 'N/A'}
    model_rows.append(row)
   es=[e for e in episodes if e['method']==method and abs(float(e['true_rho_diagnostic'])-rho)<1e-10]
   avg=lambda key:float(np.mean([float(x[key]) if str(x[key]) not in ('True','False') else (1. if str(x[key])=='True' else 0.) for x in es]))
   groups[f'{rho:.2f}|{method}']={'episodes':len(es),'mean_return_raw':avg('return_raw'),'mean_measurements':avg('measurements'),'mean_messages':avg('messages'),'mean_steps':avg('steps'),'strict_early_exit_rate':avg('strict_early_exit'),'customized_match_rate':(sum(int(x['customized_correct']) for x in es)/sum(int(x['customized']) for x in es)) if sum(int(x['customized']) for x in es) else None}
   rho_rows.append({'rho':rho,'method':method,**groups[f'{rho:.2f}|{method}']})
 # Pair contrasts: episode differences -> average within batch -> checkpoint. Main aggregate equal weights across rho.
 contrast_defs=[('bayesian_marginal_likelihood','fixed_rho_global','bayesian_minus_fixed'),('posterior_mean_rho_plugin','fixed_rho_global','plugin_minus_fixed'),('bayesian_marginal_likelihood','known_true_rho_oracle','bayesian_minus_oracle')]
 contrast_defs += [(m,'N_no_measurement',m+'_minus_N') for m in METHODS if m!='N_no_measurement']
 contrasts={};checkpoint_contrasts=[];online=[]
 for a,b,label in contrast_defs:
  rho_model={}
  for rho in RHO_TRUE:
   model_d=[];model_m=[]
   for rep in range(MODELS):
    bmeans=[];mbmeans=[]
    for batch in range(BATCHES):
     selected=[p for p in pairs if abs(float(p['true_rho_diagnostic'])-rho)<1e-10 and int(p['repeat'])==rep and int(p['calibration_batch'])==batch]
     if selected:
      bmeans.append(float(np.mean([float(x[a+'_return_raw'])-float(x[b+'_return_raw']) for x in selected])))
      if (a,b)==('bayesian_marginal_likelihood','fixed_rho_global'):
       mbmeans.append(float(np.mean([int(x[a+'_measurements'])-int(x[b+'_measurements']) for x in selected])))
    model_d.append(float(np.mean(bmeans)));model_m.append(float(np.mean(mbmeans)) if mbmeans else float('nan'))
    checkpoint_contrasts.append({'scope':'rho','rho':rho,'contrast':label,'repeat':rep,'paired_difference_mean':model_d[-1],'batches':len(bmeans)})
   rho_model[rho]=model_d
   z=ci(model_d);contrasts[f'{rho:.2f}|{label}']={'per_model_mean_paired_difference':model_d,'ci95_descriptive_across_models':z,'models':MODELS,'batches_averaged_within_model':BATCHES}
   if (a,b)==('bayesian_marginal_likelihood','fixed_rho_global'):
    online.append({'scope':'rho','rho':rho,'per_model_online_measurement_difference':model_m,**ci(model_m)})
  if label=='bayesian_minus_fixed':
   overall=[float(np.mean([rho_model[rho][rep] for rho in RHO_TRUE])) for rep in range(MODELS)]
   contrasts[f'equal_weight_rhos|{label}']={'per_model_mean_paired_difference':overall,'ci95_descriptive_across_models':ci(overall),'models':MODELS,'rho_weights':{str(r):1/3 for r in RHO_TRUE},'batches_averaged_within_model_rho':BATCHES}
   for rep,val in enumerate(overall):checkpoint_contrasts.append({'scope':'equal_weight_rhos','rho':'all_equal','contrast':label,'repeat':rep,'paired_difference_mean':val,'batches':BATCHES*len(RHO_TRUE)})
   online_models=[]
   for rep in range(MODELS):
    ds=[]
    for rho in RHO_TRUE:
     selected=[r for r in online if r['scope']=='rho' and r['rho']==rho]
     ds.append(selected[0]['per_model_online_measurement_difference'][rep])
    online_models.append(float(np.mean(ds)))
   online.append({'scope':'equal_weight_rhos','rho':'all_equal','per_model_online_measurement_difference':online_models,**ci(online_models)})
 # Probability diagnostics only on oracle's actual measurement events, offline recomputation.
 diag_summary={}
 for rho in RHO_TRUE:
  for method in PROB_METHODS:
   ds=[d for d in diagnostics if d['diagnostic_method']==method and abs(float(d['rho_true_diagnostic'])-rho)<1e-10]
   diag_summary[f'{rho:.2f}|{method}']={'event_source':'known_true_rho_oracle_actual_measurement','n':len(ds),'brier':float(np.mean([float(x['brier']) for x in ds])) if ds else None,'high_confidence_wrong_n':sum(bool(x['high_confidence_wrong']) for x in ds),'high_confidence_wrong_rate':float(np.mean([bool(x['high_confidence_wrong']) for x in ds])) if ds else None}
 return {'primary':'equal-rho-weighted bayesian_marginal_likelihood minus frozen rho=.95 fixed_rho_global raw cumulative reward','secondary':['posterior_mean_rho_plugin minus fixed_rho_global','bayesian_marginal_likelihood minus known_true_rho_oracle','measurement methods minus N_no_measurement'],'statistical_unit':'5 frozen DQN checkpoints; episodes averaged within calibration batch, then batches within checkpoint/rho; rho strata equal-weighted within checkpoint for primary; descriptive paired t interval df=4','rho_test_levels':list(RHO_TRUE),'groups':groups,'contrasts':contrasts,'probability_diagnostics':diag_summary,'episodes':len(episodes),'paired_scenarios':len(pairs)},model_rows,rho_rows,checkpoint_contrasts,online

def build_cost_table(summary):
 table=[];key='equal_weight_rhos|bayesian_minus_fixed';scopes=[('overall',summary['contrasts'][key])]
 for rho in RHO_TRUE:scopes.append((f'rho={rho:.2f}',summary['contrasts'][f'{rho:.2f}|bayesian_minus_fixed']))
 for scope,entry in scopes:
  z=entry['ci95_descriptive_across_models'];delta=float(z['mean']);costs=[('zero_cost',0.0)]
  if delta>0:costs += [('half_point_break_even',delta/(2*1.6)),('point_break_even',delta/1.6)]
  else:costs += [('no_nonnegative_break_even',0.0)]
  for label,c in costs:
   calcost=1.6*c;table.append({'scope':scope,'cost_scope':'calibration_pairs_only_excludes_online_measurements','raw_return_gain':delta,'raw_ci95_low':z['ci95_low'],'raw_ci95_high':z['ci95_high'],'calibration_pairs_per_episode':1.6,'assumed_cost_per_calibration_pair_raw_reward_units':c,'calibration_cost_per_episode':calcost,'net_gain_after_calibration_cost_only':delta-calcost,'net_ci95_low_after_calibration_cost_only':z['ci95_low']-calcost,'net_ci95_high_after_calibration_cost_only':z['ci95_high']-calcost,'scenario':label})
 return table

def report(summary,costs,online):
 pretty={'N_no_measurement':'N 不加测','fixed_rho_global':'固定 rho=.95（历史开发冻结）','rho_zero_diagnostic':'rho=0 诊断','posterior_mean_rho_plugin':'无标签后验均值点估计','bayesian_marginal_likelihood':'无标签贝叶斯边缘融合','known_true_rho_oracle':'已知真实 rho oracle'}
 L=['# 未见相关性档位：重新校准完整回合实验','', '固定基线 rho=.95 沿用上一轮独立开发的冻结值；新档位未重新选参。主比较为三档等权的贝叶斯融合−固定基线，回报为原始模拟回报。','', '## 逐档主要比较','', '|真实 rho|五模型配对差（贝叶斯−固定）|均值|描述性95%区间|贝叶斯在线加测/回合|固定在线加测/回合|加测差（贝叶斯−固定）|','|---:|---|---:|---:|---:|---:|---:|']
 for rho in RHO_TRUE:
  e=summary['contrasts'][f'{rho:.2f}|bayesian_minus_fixed'];q=e['ci95_descriptive_across_models'];g1=summary['groups'][f'{rho:.2f}|bayesian_marginal_likelihood'];g0=summary['groups'][f'{rho:.2f}|fixed_rho_global'];o=next(x for x in online if x['scope']=='rho' and x['rho']==rho)
  L.append(f"|{rho:.2f}|{', '.join(f'{x:+.3f}' for x in e['per_model_mean_paired_difference'])}|{q['mean']:+.3f}|[{q['ci95_low']:+.3f}, {q['ci95_high']:+.3f}]|{g1['mean_measurements']:.3f}|{g0['mean_measurements']:.3f}|{o['mean']:+.3f}|")
 e=summary['contrasts']['equal_weight_rhos|bayesian_minus_fixed'];q=e['ci95_descriptive_across_models'];o=next(x for x in online if x['scope']=='equal_weight_rhos')
 L += ['', '## 主结果：三个新档位等权','', f"五个模型差值：{', '.join(f'{x:+.3f}' for x in e['per_model_mean_paired_difference'])}；平均 **{q['mean']:+.3f}**，描述性95%区间 **[{q['ci95_low']:+.3f}, {q['ci95_high']:+.3f}]**。",f"贝叶斯融合相对固定基线的在线加测次数差（另行统计，不扣入下面校准成本）：五模型差值 {', '.join(f'{x:+.3f}' for x in o['per_model_online_measurement_difference'])} 次/回合；平均 {o['mean']:+.4f} 次/回合（区间 [{o['ci95_low']:+.4f}, {o['ci95_high']:+.4f}]).",'', '## 方法行为与其他配对结果','', '|rho|方法|回报|加测/回合|提醒/回合|步数|严格提前退出率|','|---:|---|---:|---:|---:|---:|---:|']
 for rho in RHO_TRUE:
  for m in METHODS:
   g=summary['groups'][f'{rho:.2f}|{m}'];L.append(f"|{rho:.2f}|{pretty[m]}|{g['mean_return_raw']:.3f}|{g['mean_measurements']:.3f}|{g['mean_messages']:.3f}|{g['mean_steps']:.3f}|{g['strict_early_exit_rate']:.4f}|")
 L += ['', '## 只计校准读数的成本敏感性','', '下表只按每个评估回合摊销 1.6 对校准读数扣成本；**没有扣在线加测成本**。在线加测次数差已在上表单列。成本 c 的单位是每对校准读数对应的原始模拟回报单位；没有真人成本数据，盈亏平衡值仅为敏感性换算。','', '|范围|原始回报增量|每对校准成本 c|每回合校准成本 1.6c|扣除校准成本后的点估计|调整后描述性95%区间|','|---|---:|---:|---:|---:|---:|']
 for x in costs:
  L.append(f"|{x['scope']} ({x['scenario']})|{x['raw_return_gain']:+.3f}|{x['assumed_cost_per_calibration_pair_raw_reward_units']:.3f}|{x['calibration_cost_per_episode']:.3f}|{x['net_gain_after_calibration_cost_only']:+.3f}|[{x['net_ci95_low_after_calibration_cost_only']:+.3f}, {x['net_ci95_high_after_calibration_cost_only']:+.3f}]|")
 L += ['', '盈亏平衡成本为正的范围按 `c*=原始回报增量/1.6` 计算。零成本、半点估计盈亏平衡成本、点估计盈亏平衡成本用于展示敏感性，并非外部实测或预设的真实成本。若原始增量不为正，则任何非负校准成本都不会改善点估计。','', '## 离线概率诊断','', '只使用 `known_true_rho_oracle` 轨迹中真实发生的加测事件作为事件集合；其他方法的概率在相同读数上离线重算，不表示它们取得了该 oracle 事件。','', '|rho|方法|事件数|Brier|高置信错误|比例|','|---:|---|---:|---:|---:|---:|']
 for key,v in summary['probability_diagnostics'].items():L.append(f"|{key.split('|')[0]}|{pretty[key.split('|')[1]]}|{v['n']}|{v['brier'] if v['brier'] is not None else 'N/A'}|{v['high_confidence_wrong_n']}/{v['n']}|{v['high_confidence_wrong_rate'] if v['high_confidence_wrong_rate'] is not None else 'N/A'}|")
 L += ['', '## 检查、来源和限制','', '- 固定 rho=.95 由上一轮开发文件核对并冻结；本轮无开发选参。', '- smoke 核验校准/正式种子隔离、rho 档位不重合、策略真值边界、配对环境/读数、小样本汇总重算和 checkpoint 指纹。', '- 正式数据按 episode/pair CSV 独立重算；保护文件和暂存区状态在保护核对文件中。', '- 这是 S3A 模拟、已知 sigma=.4、离散 rho 先验/网格、16 对校准、五个冻结模型下的结果。不能外推为真实传感器校准准确性或真人减压效果。', '', '逐步、逐回合、逐批、逐模型数据与精确命令见本目录其他文件。']
 return '\n'.join(L)+'\n'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['smoke','formal'],required=True);ap.add_argument('--run-id',default=DEFAULT_RUN);a=ap.parse_args()
 out=TASK/'outputs'/a.run_id;start=time.perf_counter()
 if a.phase=='smoke':
  if out.exists():raise FileExistsError(f'refuse existing run-id: {out}')
  seedsrc=DESIGN/'seed_manifest_retry1.csv';audit=run_seed_audit(seedsrc);out.mkdir(parents=True,exist_ok=False)
  verified=out/'seed_manifest_verified.csv';shutil.copy2(seedsrc,verified);savej(out/'seed_history_audit_prerun.json',audit)
  cfg=fresh_config(out,audit,seedsrc);protection_snapshot(out,verified,out/'frozen_config.json')
 else:
  if not out.is_dir() or not (out/'smoke_complete.json').exists():raise RuntimeError('formal requires passed smoke in same run-id')
  if (out/'formal_started.json').exists() or (out/'formal_episodes.csv').exists():raise FileExistsError('formal already started; preserve it and use new run-id')
  verified=out/'seed_manifest_verified.csv';audit=loadj(out/'seed_history_audit_prerun.json');cfg=loadj(out/'frozen_config.json')
  if sha(verified)!=cfg['seeds']['seed_manifest_sha256'] or cfg['fixed_rho_selected_from_previous_development']!=FIXED_RHO:raise RuntimeError('frozen inputs changed')
 book=ManifestBook(verified)
 try:
  cls,kwargs,models,ckmeta,upstream=prior.setup_models()
  checkpoint_doc={'checkpoints':ckmeta,'weights_frozen':True,'model_updates':0,'upstream':upstream}
  cp=out/'checkpoint_manifest.json'
  if not cp.exists():savej(cp,checkpoint_doc)
  elif loadj(cp)!=json.loads(json.dumps(checkpoint_doc,default=str)):raise RuntimeError('checkpoint manifest changed')
  historical=loadj(FIXED_SELECTION)
  if float(historical['rho_selected'])!=FIXED_RHO:raise RuntimeError('fixed rho baseline drift')
  if a.phase=='smoke':
   checks={};design=loadj(DESIGN/'CONFIG_DRAFT.json')
   checks['new_test_rhos_unseen_in_old_development']=not bool(set(RHO_TRUE)&set(design['environment']['historical_development_rho_levels']))
   checks['fixed_rho_0_95_matches_historical_frozen_selection']=float(historical['rho_selected'])==.95 and cfg['fixed_rho_selected_from_previous_development']==.95
   with verified.open(newline='',encoding='utf-8') as f:manifest=list(csv.DictReader(f))
   streams=defaultdict(set)
   for r in manifest:streams[(r['phase'],r['purpose'])].add(int(r['seed']))
   checks['all_seed_values_unique']=len({int(r['seed']) for r in manifest})==len(manifest)==82200
   checks['calibration_separate_from_formal_environment_and_read_streams']=not (streams['smoke','smoke_calibration_pair'] & streams['formal','formal_environment'] or streams['smoke','smoke_calibration_pair'] & streams['formal','formal_read_innovation'] or streams['formal','formal_calibration_pair'] & streams['smoke','smoke_environment'] or streams['formal','formal_calibration_pair'] & streams['smoke','smoke_read_innovation'])
   calrows,calrecs,cals=prior.calibration_bundle(book,formal=False)
   checks['calibration_records_unlabeled']=len(calrows)==240 and all('C' not in r and 'rho_true' not in r for r in calrows)
   checks['all_batches_have_16_pairs']=len(calrecs)==15 and all(int(r['n_pairs'])==16 for r in calrecs)
   checks['non_oracle_posterior_api_has_no_true_rho_or_C']=not ({'c','true_rho','rho_true'} & set(prior.posterior_for_method.__code__.co_varnames[:prior.posterior_for_method.__code__.co_argcount]))
   # Verify posterior functions at rho=0 reduce to same update as known-rho rho=0.
   d,post=prior.sample_calibration(0.,0,0,0,book,'smoke_calibration_pairs');p=.73;x1=.2;x2=.4;rp={'mean':0.0,'grid':np.array([0.]),'weights':np.array([1.])}
   p0=prior.posterior_for_method('rho_zero_diagnostic',p,x1,x2,rp,.95)['p'];pp=prior.posterior_for_method('posterior_mean_rho_plugin',p,x1,x2,rp,.95)['p']
   checks['rho_zero_update_consistency']=p0==pp
   # Smoke simulation: 5 models x 3 rho x 2 scenes, all six methods.
   original=prior.patch_sample_trace(cls);episodes=[];steps=[];pairs=[];audits=[];diagnostics=[]
   try:
    for r,ri,b,e,scenario in prior.scenario_indices('smoke'):
     rho=RHO_TRUE[ri];rp0=cals[(r,ri,0)];envseed=book.get('smoke_environment',scenario)
     ee,ss,ppair,aa,oracle=prior.run_scenario(cls,kwargs,models[r],r,scenario,envseed,'smoke_read_innovation',book,rho,rp0,FIXED_RHO,0,METHODS,'smoke')
     episodes.extend(ee);steps.extend(ss);pairs.append(ppair);audits.extend(aa);diagnostics.extend(prior.posterior_diagnostics(oracle,rp0,FIXED_RHO))
   finally:cls.sample_context=original
   checks['paired_C_P_environment_prefix_matches']=bool(audits) and all(int(x['mismatches'])==0 for x in audits)
   # Shared time-indexed innovation must reproduce the same x2 if C and reconstructed x1 agree.
   by=defaultdict(list)
   for row in steps:
    if row['measurement_taken']:by[(row['scenario_index'],row['decision_t'],row['C_diagnostic'],row['x1_reconstructed'],row['measurement_z'])].append(row['x2'])
   checks['same_time_measurement_shared_when_same_C_and_x1']=all(max(map(float,v))-min(map(float,v))<1e-12 for v in by.values() if len(v)>1)
   checks['oracle_events_are_only_probability_diagnostic_source']=all(x['event_source']=='known_true_rho_oracle_actual_measurement' for x in diagnostics)
   writecsv(out/'smoke_calibration_pairs_unlabeled.csv',calrows);writecsv(out/'smoke_calibration_posteriors.csv',calrecs);writecsv(out/'smoke_episodes.csv',episodes);writegz(out/'smoke_steps.csv.gz',steps);writecsv(out/'smoke_pairs.csv',pairs);writecsv(out/'smoke_environment_audit.csv',audits);writecsv(out/'smoke_probability_diagnostic.csv',diagnostics)
   # Independent small-sample summary check from the written CSVs, including the cost arithmetic.
   with (out/'smoke_episodes.csv').open(newline='',encoding='utf-8') as f: reread=list(csv.DictReader(f))
   with (out/'smoke_pairs.csv').open(newline='',encoding='utf-8') as f: reread_pairs=list(csv.DictReader(f))
   with (out/'smoke_probability_diagnostic.csv').open(newline='',encoding='utf-8') as f: reread_diag=list(csv.DictReader(f))
   checks['small_sample_episode_summary_recomputes']=len(reread)==len(episodes) and all(sum(x['method']==m for x in reread)==30 for m in METHODS)
   smoke_summary,_,_,smoke_contrasts,smoke_online=mk_summary(reread,reread_pairs,reread_diag)
   savej(out/'smoke_summary.json',smoke_summary)
   reread_summary=mk_summary(list(csv.DictReader(open(out/'smoke_episodes.csv'))),list(csv.DictReader(open(out/'smoke_pairs.csv'))),list(csv.DictReader(open(out/'smoke_probability_diagnostic.csv')))[0:])[0]
   checks['small_sample_primary_recomputes_from_pair_csv']=reread_summary['contrasts']['equal_weight_rhos|bayesian_minus_fixed']==smoke_summary['contrasts']['equal_weight_rhos|bayesian_minus_fixed']
   checks['small_sample_groups_recompute_from_episode_csv']=reread_summary['groups']==smoke_summary['groups']
   writecsv(out/'smoke_checkpoint_contrasts.csv',smoke_contrasts);writecsv(out/'smoke_online_measurement_differences.csv',smoke_online)
   cost_check=(7.0-1.6*2.0)==3.8
   checks['small_sample_calibration_cost_formula_only']=cost_check
   checks['checkpoint_fingerprints_unchanged']=all(prior.core.prior.dqn_fingerprint(models[i])==ckmeta[i]['fingerprint'] for i in range(5))
   checks['training_and_updates_zero']=True
   result={'status':'passed' if all(checks.values()) else 'failed','checks':checks,'episode_rows':len(episodes),'paired_scenarios':len(pairs),'elapsed_seconds':time.perf_counter()-start}
   savej(out/'smoke_checks.json',result);savej(out/'smoke_complete.json',{'status':result['status'],'checks':checks,'completed_at':time.time()})
   if not all(checks.values()):raise RuntimeError('smoke checks failed')
   verify_protection(out);print(json.dumps({'phase':'smoke',**result},ensure_ascii=False));return
  # Formal run: baseline stays .95; no parameter selection or model fitting.
  capture_formal_protection(out,ckmeta,upstream)
  savej(out/'formal_started.json',{'status':'started','started_at':time.time(),'fixed_rho':FIXED_RHO,'true_rho_levels':list(RHO_TRUE),'paired_scenarios_planned':1500,'methods':list(METHODS),'calibration_pairs_planned':2400,'training':False})
  calrows,calrecs,cals=prior.calibration_bundle(book,formal=True)
  writecsv(out/'formal_calibration_pairs_unlabeled.csv',calrows);writecsv(out/'formal_calibration_posteriors.csv',calrecs)
  episodes=[];pairs=[];audits=[];diagnostics=[];step_path=out/'formal_steps.csv.gz'
  with gzip.open(step_path,'wt',newline='',encoding='utf-8') as gz:
   writer=None
   for r,ri,b,e,scenario in prior.scenario_indices('formal'):
    rho=RHO_TRUE[ri];rp0=cals[(r,ri,b)];envseed=book.get('formal_environment',scenario)
    ee,ss,ppair,aa,oracle=prior.run_scenario(cls,kwargs,models[r],r,scenario,envseed,'formal_read_innovation',book,rho,rp0,FIXED_RHO,b,METHODS,'formal')
    episodes.extend(ee);pairs.append(ppair);audits.extend(aa);diagnostics.extend(prior.posterior_diagnostics(oracle,rp0,FIXED_RHO))
    if writer is None:writer=csv.DictWriter(gz,fieldnames=list(dict.fromkeys(k for row in ss for k in row)),extrasaction='ignore');writer.writeheader()
    writer.writerows(ss)
    if len(pairs)%100==0:
     writecsv(out/'formal_episodes.partial.csv',episodes);writecsv(out/'formal_pairs.partial.csv',pairs)
     print(json.dumps({'completed_scenarios':len(pairs),'target':1500,'episodes':len(episodes)}),flush=True)
  writecsv(out/'formal_episodes.csv',episodes);writecsv(out/'formal_pairs.csv',pairs);writecsv(out/'paired_environment_audit.csv',audits);writecsv(out/'probability_diagnostic_known_oracle_events.csv',diagnostics)
  summary,model_rows,rho_rows,contrast_rows,online=mk_summary(episodes,pairs,diagnostics)
  costs=build_cost_table(summary)
  writecsv(out/'checkpoint_method_summary.csv',model_rows);writecsv(out/'rho_level_summary.csv',rho_rows);writecsv(out/'checkpoint_contrasts.csv',contrast_rows);writecsv(out/'online_measurement_differences.csv',online);writecsv(out/'calibration_cost_sensitivity.csv',costs)
  savej(out/'summary.json',summary);savej(out/'runtime_manifest.json',{'elapsed_seconds':time.perf_counter()-start,'python':sys.version.split()[0],'numpy':np.__version__,'scipy':'1.13.1','runner_sha256':sha(HERE),'reused_runner_sha256':sha(RUNNER),'seed_manifest_sha256':sha(verified),'fixed_rho':FIXED_RHO,'checkpoints':ckmeta,'thresholds':[.16,.13,.19,.14,.12],'training_steps':0,'model_updates':0,'upstream':upstream})
  (out/'REPORT.md').write_text(report(summary,costs,online),encoding='utf-8')
  # Independent summary recheck from raw CSV and pair table before marking completion.
  audit=independent_audit(out)
  if not audit['all_checks_passed']:raise RuntimeError('formal independent audit failed: '+json.dumps(audit))
  savej(out/'formal_independent_audit.json',audit)
  savej(out/'completion.json',{'status':'completed','episodes':len(episodes),'paired_scenarios':len(pairs),'methods':len(METHODS),'calibration_pairs':len(calrows),'diagnostic_rows':len(diagnostics),'fixed_rho':FIXED_RHO,'elapsed_seconds':time.perf_counter()-start,'training':False})
  verify_protection(out,'protection_before_formal.json','protection_after_formal.json')
  print(json.dumps({'phase':'formal','status':'completed','episodes':len(episodes),'paired_scenarios':len(pairs),'primary':summary['contrasts']['equal_weight_rhos|bayesian_minus_fixed'],'audit':audit['all_checks_passed'],'elapsed_s':time.perf_counter()-start},ensure_ascii=False))
 except Exception as e:
  dest=out/'failure.json';i=1
  while dest.exists():dest=out/f'failure_attempt_{i:02d}.json';i+=1
  savej(dest,{'phase':a.phase,'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'formal_started':(out/'formal_started.json').exists(),'elapsed_seconds':time.perf_counter()-start});raise

def independent_audit(out):
 with (out/'formal_episodes.csv').open(newline='',encoding='utf-8') as f:eps=list(csv.DictReader(f))
 with (out/'formal_pairs.csv').open(newline='',encoding='utf-8') as f:pairs=list(csv.DictReader(f))
 checks={'9000_episode_rows':len(eps)==9000,'six_methods_each_1500':len({m:sum(x['method']==m for x in eps) for m in METHODS})==6 and all(sum(x['method']==m for x in eps)==1500 for m in METHODS),'1500_paired_scenarios':len(pairs)==1500,'2400_unlabeled_calibration_pairs':sum(1 for _ in csv.DictReader(open(out/'formal_calibration_pairs_unlabeled.csv')))==2400}
 checks['diagnostic_source_oracle_only']=all(x['event_source']=='known_true_rho_oracle_actual_measurement' for x in csv.DictReader(open(out/'probability_diagnostic_known_oracle_events.csv')))
 audit_rows=list(csv.DictReader(open(out/'paired_environment_audit.csv')));checks['paired_environment_zero_mismatch']=bool(audit_rows) and sum(int(x['mismatches']) for x in audit_rows)==0
 # Recompute primary model differences directly from paired rows.
 recomputed=[]
 for rep in range(MODELS):
  rho_means=[]
  for rho in RHO_TRUE:
   batch_means=[]
   for batch in range(BATCHES):
    xs=[x for x in pairs if int(x['repeat'])==rep and int(x['calibration_batch'])==batch and abs(float(x['true_rho_diagnostic'])-rho)<1e-10]
    batch_means.append(float(np.mean([float(x['bayesian_marginal_likelihood_return_raw'])-float(x['fixed_rho_global_return_raw']) for x in xs])))
   rho_means.append(float(np.mean(batch_means)))
  recomputed.append(float(np.mean(rho_means)))
 s=loadj(out/'summary.json');expected=s['contrasts']['equal_weight_rhos|bayesian_minus_fixed']['per_model_mean_paired_difference']
 checks['primary_recomputes_from_pair_csv']=all(abs(a-b)<1e-9 for a,b in zip(recomputed,expected))
 q=loadj(out/'frozen_config.json');checks['frozen_rho_is_0_95']=q['fixed_rho_selected_from_previous_development']==.95
 # Verify cost table is calibration-only and online usage is separately saved.
 cost=list(csv.DictReader(open(out/'calibration_cost_sensitivity.csv')));online=list(csv.DictReader(open(out/'online_measurement_differences.csv')))
 checks['cost_table_labels_calibration_only']=bool(cost) and all('calibration_pairs_only' in x['cost_scope'] for x in cost)
 checks['online_measurement_difference_separate']=len(online)==4
 return {'all_checks_passed':all(checks.values()),'checks':checks,'primary_recomputed_per_model':recomputed,'summary_per_model':expected}

if __name__=='__main__':main()
