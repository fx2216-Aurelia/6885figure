#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-delta_h Bayes+Veto robustness experiment; frozen DQNs, no training."""
import argparse,csv,gzip,hashlib,json,math,os,re,shutil,subprocess,sys,time,unicodedata
from pathlib import Path
from collections import defaultdict
import numpy as np

HERE=Path(__file__).resolve();TASK=HERE.parents[1];ROOT=HERE.parents[3]
DESIGN=TASK/'outputs/20261214T0112_bayes_veto_robustness_design'
PREVIOUS=TASK/'outputs/20261213T2333_bayes_veto_formal'
RUN_DEFAULT='20261214T0124_bayes_veto_robustness'
DELTAS=(.05,.10,.20);RHO=(.05,.40,.92);METHODS=('Bayes','BayesVeto','Fixed95')
NREP=5;NBATCH=10;NEP=10;NPAIR=16;H=51;CAP=5
SMOKE_ENV_BASE=5_300_000_000;SMOKE_CAL_BASE=5_300_010_000;SMOKE_READ_BASE=5_300_020_000
FORMAL_MANIFEST=DESIGN/'seed_manifest_proposed.csv.gz'
OWN_FAILED_ATTEMPTS={TASK/'outputs/20261214T0124_bayes_veto_robustness',TASK/'outputs/20261214T0135_bayes_veto_robustness_retry1',TASK/'outputs/20261214T0141_bayes_veto_robustness_retry2',TASK/'outputs/20261214T0148_bayes_veto_robustness_retry3',TASK/'outputs/20261214T0155_bayes_veto_robustness_retry4',TASK/'outputs/20261214T0204_bayes_veto_robustness_retry5',TASK/'outputs/20261214T0220_bayes_veto_robustness_retry6',TASK/'outputs/20261214T0300_bayes_veto_robustness_retry7'}
sys.path.insert(0,str(TASK/'scripts'))
import run_bayes_veto as base
prior=base.prior;core=base.core
ORIG_MAKE_ENV=None;CURRENT_DELTA=None

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=core.r2.json_default)+'\n',encoding='utf-8')
def writecsv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('',encoding='utf-8');return
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def write_gz_rows(p,rows):
 with gzip.open(p,'wt',newline='',encoding='utf-8') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def ci(values):return base.ci(values)
def scenario_index(rep,rhoi,batch,episode):return ((rep*3+rhoi)*NBATCH+batch)*NEP+episode

class SeedBook:
 def __init__(self,path):
  self.seeds={}
  with gzip.open(path,'rt',newline='',encoding='utf-8') as f:
   for r in csv.DictReader(f):
    seed=int(r['seed']);phase=r['phase'];stream=r['stream']
    if phase=='smoke':
     if stream=='smoke_environment':key=('smoke_environment',int(r['scenario_index']))
     elif stream=='smoke_calibration_pair':key=('smoke_calibration_pairs',(int(r['repeat'])*3+int(r['rho_index']))*NPAIR+int(r['pair_index']))
     elif stream=='smoke_measurement_innovation':key=('smoke_read_innovation',int(r['scenario_index'])*H+int(r['decision_t']))
     else:continue
    else:
     if stream=='formal_environment':key=('formal_environment',int(r['scenario_index']))
     elif stream=='formal_calibration_pair':key=('formal_calibration_pairs',((int(r['repeat'])*3+int(r['rho_index']))*NBATCH+int(r['batch']))*NPAIR+int(r['pair_index']))
     elif stream=='formal_measurement_innovation':key=('formal_read_innovation',int(r['scenario_index'])*H+int(r['decision_t']))
     else:continue
    if key in self.seeds:raise ValueError(f'duplicate seed stream key {key}')
    self.seeds[key]=seed
 def get(self,stream,index):return self.seeds[(stream,int(index))]

def generate_and_audit_manifest(out):
 # Copy the exact user-designated formal manifest; never regenerate those seeds.
 with gzip.open(FORMAL_MANIFEST,'rt',newline='',encoding='utf-8') as f:formal_rows=list(csv.DictReader(f))
 if len(formal_rows)!=80400 or len({int(r['seed']) for r in formal_rows})!=80400:raise RuntimeError('user-designated formal manifest count/uniqueness mismatch')
 rows=list(formal_rows)
 for rep in range(NREP):
  for rhoi,rho in enumerate(RHO):
   for pair in range(NPAIR):rows.append({'phase':'smoke','stream':'smoke_calibration_pair','seed':SMOKE_CAL_BASE+(rep*3+rhoi)*NPAIR+pair,'repeat':rep,'rho_index':rhoi,'rho':rho,'batch':0,'pair_index':pair,'delta_h_scope':'all_three'})
 for scene in range(NREP*3*2):
  rep=scene//6;rhoi=(scene%6)//2;episode=scene%2
  rows.append({'phase':'smoke','stream':'smoke_environment','seed':SMOKE_ENV_BASE+scene,'repeat':rep,'rho_index':rhoi,'rho':RHO[rhoi],'batch':0,'episode':episode,'scenario_index':scene,'delta_h_scope':'all_three'})
  for t in range(H):rows.append({'phase':'smoke','stream':'smoke_measurement_innovation','seed':SMOKE_READ_BASE+scene*H+t,'repeat':rep,'rho_index':rhoi,'rho':RHO[rhoi],'batch':0,'episode':episode,'scenario_index':scene,'decision_t':t,'delta_h_scope':'all_three'})
 p=out/'seed_manifest_frozen.csv.gz';write_gz_rows(p,rows)
 smoke={int(r['seed']) for r in rows if r['phase']=='smoke'};formal={int(r['seed']) for r in rows if r['phase']=='formal'}
 if smoke&formal:raise RuntimeError('new smoke seed overlaps formal seed')
 # Scan historical text and actual seed manifests. Exclude only the approved design
 # directory (which contains the reserved formal proposal) and this run's own manifest.
 pat=re.compile(rb'(?<!\d)\d{9,10}(?!\d)');skip={'.git','.venv','venv','__pycache__','.pytest_cache','node_modules','.next','dist','build','s2_env'}
 hist=set();sources=set();unread=[]
 for dp,dn,fn in os.walk(ROOT):
  dn[:]=[d for d in dn if d not in skip and not d.startswith('.venv') and d!='venv_m2']
  pd=Path(dp)
  if DESIGN in pd.parents or pd==DESIGN or out in pd.parents or pd==out or any(q in pd.parents or pd==q for q in OWN_FAILED_ATTEMPTS):continue
  for name in fn:
   p=pd/name
   if p.suffix.lower() not in {'.json','.csv','.jsonl','.md','.py','.yaml','.yml','.txt','.gz'}:continue
   try:
    if p.stat().st_size<=5_000_000:
     found={int(x) for x in pat.findall(p.read_bytes())}
     if found:hist.update(found);sources.add(str(p.relative_to(ROOT)))
    if 'seed_manifest' in p.name and p.name.endswith('.csv.gz'):
     with gzip.open(p,'rt',newline='',encoding='utf-8') as f:
      for r in csv.DictReader(f):
       try:hist.add(int(r['seed']))
       except (KeyError,ValueError):pass
   except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
 overlap_smoke=sorted(smoke&hist);overlap_formal=sorted(formal&hist)
 if overlap_smoke or overlap_formal or unread:raise RuntimeError(f'seed audit failed smoke={overlap_smoke[:5]} formal={overlap_formal[:5]} unread={unread[:3]}')
 audit={'status':'passed','formal_seed_count':len(formal),'formal_unique':len(formal),'new_smoke_seed_count':len(smoke),'new_smoke_unique':len(smoke),'combined_seed_count':len(smoke|formal),'historical_seed_candidates':len(hist),'historical_source_files':len(sources),'new_smoke_history_overlap':len(overlap_smoke),'formal_history_overlap':len(overlap_formal),'smoke_formal_overlap':len(smoke&formal),'unreadable_sources':unread,'seed_manifest_sha256':sha(p),'smoke_blocks':{'environment':[SMOKE_ENV_BASE,SMOKE_ENV_BASE+29],'calibration':[SMOKE_CAL_BASE,SMOKE_CAL_BASE+239],'read_innovation':[SMOKE_READ_BASE,SMOKE_READ_BASE+30*H-1]},'formal_source':'exact user-provided design manifest; reserved proposal excluded from historical scan, but compared row-for-row and re-audited against other history','audit_excluded_design_dir':str(DESIGN.relative_to(ROOT)),'audit_excluded_own_failed_seed_audit_attempts':[str(q.relative_to(ROOT)) for q in sorted(OWN_FAILED_ATTEMPTS)],'legacy_replay':'historical seeds intentionally reused only in named compatibility replay; not in new formal/smoke seed manifest'}
 writej(out/'seed_audit_prerun.json',audit)
 return rows,audit

def protect_before(out,ckmeta,upstream):
 design_prot=readj(DESIGN/'protection_at_design.json')['sha256'];protected={k:v['sha256'] for k,v in design_prot.items()}
 for p in [HERE,DESIGN/'PLAN.md',DESIGN/'CONFIG_DRAFT.json',DESIGN/'seed_manifest_proposed.csv.gz',DESIGN/'seed_audit_proposed.json',out/'seed_manifest_frozen.csv.gz']:
  protected[str(p.relative_to(ROOT))]=sha(p)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 writej(out/'protection_before.json',{'protected_file_count':len(protected),'protected_sha256':protected,'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest(),'git_status_short':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True).stdout,'checkpoint_manifest':ckmeta,'upstream':upstream})
def protect_after(out):
 old=readj(out/'protection_before.json');changed=[];missing=[]
 for rel,h in old['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 now={'protected_file_count':len(old['protected_sha256']),'changed':changed,'missing':missing,'git_index_unchanged':sha(ROOT/'.git/index')==old['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==old['staged_patch_sha256'],'git_status_short_after':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True).stdout}
 writej(out/'protection_after.json',now)
 if changed or missing or not now['git_index_unchanged'] or not now['staged_patch_unchanged']:raise RuntimeError('protected input/staging changed: '+json.dumps(now))
 return now

def install_delta_env():
 global ORIG_MAKE_ENV
 base_module=base.core.prior.base
 ORIG_MAKE_ENV=base_module.make_env
 def make_env_with_delta(upstream_cls,env_kwargs,*args,**kwargs):
  q=dict(env_kwargs);q['δh']=float(CURRENT_DELTA)
  return ORIG_MAKE_ENV(upstream_cls,q,*args,**kwargs)
 base_module.make_env=make_env_with_delta
def restore_delta_env():
 if ORIG_MAKE_ENV is not None:base.core.prior.base.make_env=ORIG_MAKE_ENV

def transition_smoke(cls,base_kwargs):
 rows=[]
 for action in (0,1):
  for delta in DELTAS:
   # The S3 adapter normalizes the micro sign in `µs` to Greek mu `μs`
   # before constructing the upstream class. Mirror that exact boundary here.
   kw={unicodedata.normalize('NFKC',k):v for k,v in base_kwargs.items()};kw['δh']=delta;env=cls(**kw)
   probs=[.4,.6];env.current_state=env.create_obs_array(0,probs,1,.60,.10,0,1,.10);env.current_t=0
   result=env.step(action);h_next=float(env.get_H());reward=float(result[1]);rows.append({'action':action,'delta_h':delta,'H_before':.60,'H_after':h_next,'reward':reward,'terminated':bool(result[2]),'truncated':bool(result[3])})
   env.close()
 expected={.05:.57,.10:.54,.20:.48};waits={r['delta_h']:r['H_after'] for r in rows if r['action']==0}
 sends=[r for r in rows if r['action']==1]
 checks={'wait_H_matches_hand_calculation':all(abs(waits[d]-v)<1e-12 for d,v in expected.items()),'same_send_H_is_0_65':all(abs(r['H_after']-.65)<1e-12 for r in sends),'same_send_reward_across_delta_h':len({round(r['reward'],12) for r in sends})==1,'send_not_terminal':all(not r['terminated'] and not r['truncated'] for r in sends),'wait_not_terminal':all(not r['terminated'] and not r['truncated'] for r in rows if r['action']==0)}
 if not all(checks.values()):raise RuntimeError('delta transition smoke failed '+str(checks))
 return {'checks':checks,'transition_rows':rows}

def patch_env_delta(delta):
 global CURRENT_DELTA
 CURRENT_DELTA=float(delta)

def load_rp_from_archived_pairs():
 path=PREVIOUS/'formal_calibration_pairs_unlabeled.csv';dmap=defaultdict(list)
 with path.open(newline='',encoding='utf-8') as f:
  for row in csv.DictReader(f):
   if int(row['batch'])==0:dmap[(int(row['repeat']),int(row['rho_index']))].append(float(row['difference_d']))
 out={}
 for rep in range(5):
  for ri in range(3):out[(rep,ri)]=prior.posterior_rho(dmap[(rep,ri)])
 return out

def archived_replay(cls,kwargs,models,oldbook,rpmap):
 # 30 archived base scenarios: two batch-0 episodes per model*rho. Historical only.
 selected_scenes={((rep*3+ri)*20)*10+ep for rep in range(NREP) for ri in range(3) for ep in range(2)}
 source_steps={};source_episodes={}
 with gzip.open(PREVIOUS/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as f:
  for row in csv.DictReader(f):
   if int(row['calibration_batch'])==0 and int(row['scenario_index']) in selected_scenes:
    source_steps[(row['method'],int(row['repeat']),int(row['scenario_index']),int(row['decision_t']))]=row
 with (PREVIOUS/'formal_episodes.csv').open(newline='',encoding='utf-8') as f:
  for row in csv.DictReader(f):
   if int(row['calibration_batch'])==0 and int(row['scenario_index']) in selected_scenes:source_episodes[(row['method'],int(row['repeat']),int(row['scenario_index']))]=row
 usage=[];episodes=[];checks=[];all_steps=[]
 for rep in range(5):
  for ri,rho in enumerate(RHO):
   for epnum in range(2):
    scene=((rep*3+ri)*20)*10+epnum;envseed=oldbook.get('formal_environment',scene)
    usage.append({'source_run':PREVIOUS.name,'repeat':rep,'rho_index':ri,'batch':0,'episode':epnum,'scenario_index':scene,'purpose':'historical_environment','seed':envseed})
    for t in range(H):usage.append({'source_run':PREVIOUS.name,'repeat':rep,'rho_index':ri,'batch':0,'episode':epnum,'scenario_index':scene,'decision_t':t,'purpose':'historical_read_innovation','seed':oldbook.get('formal_read_innovation',scene*H+t)})
    for pidx in range(NPAIR):usage.append({'source_run':PREVIOUS.name,'repeat':rep,'rho_index':ri,'batch':0,'pair_index':pidx,'purpose':'historical_calibration_pair','seed':oldbook.get('formal_calibration_pairs',((rep*3+ri)*20)*NPAIR+pidx)})
    for delta in (0.10,):
     patch_env_delta(delta)
     ee,ss,pp,aa=base.run_triplet(cls,kwargs,models,rep,ri,0,epnum,scene,envseed,oldbook,rpmap[(rep,ri)],'formal')
     episodes.extend([{**x,'delta_h':delta,'replay_kind':'archived_compatibility'} for x in ee]);all_steps.extend([{**x,'delta_h':delta,'replay_kind':'archived_compatibility'} for x in ss])
     check={'repeat':rep,'rho_index':ri,'episode':epnum,'scenario_index':scene,'delta_h':delta,'methods':{},'mismatches':0}
     for method in METHODS:
      new=[x for x in ss if x['method']==method];old=[v for (m,r,s,t),v in source_steps.items() if m==method and r==rep and s==scene];old.sort(key=lambda x:int(x['decision_t']));new.sort(key=lambda x:int(x['decision_t']))
      if len(new)!=len(old):check['mismatches']+=abs(len(new)-len(old))
      fieldmap={'C_diagnostic':'C_diagnostic','P_source_before_action':'P_source_before_action','obs_H':'obs_H','next_H':'next_H','raw_dqn_action':'raw_dqn_action','executed_action':'executed_action','reward_raw':'reward_raw','termination_reasons':'termination_reasons','measurement_taken':'measurement_taken','measurement_z':'measurement_z','veto_applied':'veto_applied'}
      nbad=0
      for a,b in zip(new,old):
       for nf,of in fieldmap.items():
        av=a.get(nf,'');bv=b.get(of,'')
        if nf in ('C_diagnostic','raw_dqn_action','executed_action','measurement_taken','veto_applied','termination_reasons','measurement_z'):
         same=str(av)==str(bv)
        else:
         try:same=abs(float(av)-float(bv))<=1e-9
         except (ValueError,TypeError):same=str(av)==str(bv)
        if not same:nbad+=1
      check['mismatches']+=nbad;check['methods'][method]={'new_steps':len(new),'old_steps':len(old),'field_mismatches':nbad}
      oldep=source_episodes[(method,rep,scene)];newep=next(x for x in ee if x['method']==method)
      if abs(float(newep['return_raw'])-float(oldep['return_raw']))>1e-8:check['mismatches']+=1
     checks.append(check)
 if any(int(x['mismatches']) for x in checks):raise RuntimeError('historical delta_h=.10 compatibility replay mismatch '+json.dumps([x for x in checks if x['mismatches']][:2]))
 return episodes,all_steps,checks,usage

def run_crossdelta_scenario(cls,kwargs,models,rep,ri,batch,episode,scene,envseed,book,rp,phase):
 all_ep=[];all_steps=[];pairs={};audits=[];by_delta={}
 for delta in DELTAS:
  patch_env_delta(delta)
  ee,ss,pp,aa=base.run_triplet(cls,kwargs,models,rep,ri,batch,episode,scene,envseed,book,rp,phase)
  for x in ee:x['delta_h']=delta
  for x in ss:x['delta_h']=delta
  pp['delta_h']=delta
  for x in aa:x['delta_h']=delta
  all_ep.extend(ee);all_steps.extend(ss);pairs[delta]=pp;audits.extend(aa);by_delta[delta]={m:[x for x in ss if x['method']==m] for m in METHODS}
  hbad=[];eps=float(kwargs.get('εh',.05))
  for x in ss:
   h0=float(x['obs_H']);h1=float(x['next_H']);a=int(x['executed_action'])
   expected=(1.0-delta)*h0 if a==0 else min(1.0,h0+eps)
   if abs(h1-expected)>1e-7:hbad.append(int(x['decision_t']))
  audits.append({'audit_type':'delta_h_H_transition','repeat':rep,'rho_index':ri,'calibration_batch':batch,'scenario_index':scene,'delta_h':delta,'common_steps':len(ss),'transition_mismatches':len(hbad),'first_bad_steps':json.dumps(hbad[:5])})
  if hbad:raise RuntimeError(f'delta_h H-transition mismatch delta={delta} scene={scene} steps={hbad[:5]}')
 base_rows=by_delta[.10]
 for delta in (.05,.20):
  for method in METHODS:
   a=base_rows[method];b=by_delta[delta][method];common=min(len(a),len(b));bad=[];fields=[]
   for x,y in zip(a[:common],b[:common]):
    if int(x['C_diagnostic'])!=int(y['C_diagnostic']) or abs(float(x['P_source_before_action'])-float(y['P_source_before_action']))>1e-12:bad.append(int(x['decision_t']))
    if x['rng_state_digest']!=y['rng_state_digest']:fields.append(int(x['decision_t']))
    if x['measurement_taken'] and y['measurement_taken'] and x['measurement_z']!=y['measurement_z']:fields.append(int(x['decision_t']))
   audits.append({'audit_type':'cross_delta_exogenous_alignment','repeat':rep,'rho_index':ri,'calibration_batch':batch,'scenario_index':scene,'base_delta_h':.10,'delta_h':delta,'method':method,'common_steps':common,'C_or_raw_P_mismatches':len(bad),'rng_or_z_mismatches':len(fields),'first_bad_steps':json.dumps((bad+fields)[:5])})
   if bad or fields:raise RuntimeError(f'cross-delta alignment mismatch delta={delta}, method={method}, scene={scene}, C/P={bad[:3]}, rng/z={fields[:3]}')
 p=[]
 for delta in DELTAS:p.append(pairs[delta])
 return all_ep,all_steps,p,audits

def aggregate_delta(episodes,pairs,delta):
 ee=[x for x in episodes if abs(float(x['delta_h'])-delta)<1e-12];pp=[x for x in pairs if abs(float(x['delta_h'])-delta)<1e-12]
 summary,model_rows,rho_rows,contrast_rows=base.aggregate(ee,pp)
 for r in model_rows:r['delta_h']=delta
 for r in rho_rows:r['delta_h']=delta
 for r in contrast_rows:r['delta_h']=delta
 return summary,model_rows,rho_rows,contrast_rows

def make_summary(episodes,pairs):
 details={};model_rows=[];rho_rows=[];contrast_rows=[]
 for delta in DELTAS:
  s,mr,rr,cr=aggregate_delta(episodes,pairs,delta);details[str(delta)]=s;model_rows+=mr;rho_rows+=rr;contrast_rows+=cr
 primary=[];slow=[];fast=[]
 for rep in range(5):
  dslow=details['0.05']['contrasts']['BayesVeto_minus_Bayes']['per_model_equal_rho_paired_difference'][rep]
  dorig=details['0.1']['contrasts']['BayesVeto_minus_Bayes']['per_model_equal_rho_paired_difference'][rep]
  dfast=details['0.2']['contrasts']['BayesVeto_minus_Bayes']['per_model_equal_rho_paired_difference'][rep]
  slow.append(dslow);fast.append(dfast);primary.append((dslow+dfast)/2)
 fastslow=[f-s for f,s in zip(fast,slow)]
 summary={'status':'formal_result','scenario_count_per_delta':1500,'scenario_condition_pairs':4500,'episodes_per_method':4500,'total_method_episodes':13500,'unique_calibration_pairs':2400,
  'primary':'equal-weight average of delta_h=.05 and .20 BayesVeto−Bayes, with each delta first rho-equal-weighted within checkpoint','primary_per_checkpoint':primary,'primary_ci95_across_five_checkpoints':ci(primary),
  'contrasts':{'BayesVeto_minus_Bayes_by_delta':{str(d):details[str(d)]['contrasts']['BayesVeto_minus_Bayes'] for d in DELTAS},'BayesVeto_minus_Fixed95_by_delta':{str(d):details[str(d)]['contrasts']['BayesVeto_minus_Fixed95'] for d in DELTAS},'Bayes_minus_Fixed95_by_delta':{str(d):details[str(d)]['contrasts']['Bayes_minus_Fixed95'] for d in DELTAS},'fast_minus_slow_veto_gain':{'per_checkpoint':fastslow,'ci95_across_five_checkpoints':ci(fastslow)}},
  'delta_h_summaries':details,'statistical_unit':'5 frozen DQN checkpoints; paired episode differences averaged within batch, then batches within model*rho*delta, rho equal-weighted within model*delta; descriptive paired t intervals df=4',
  'rho_levels':list(RHO),'delta_h_levels':list(DELTAS),'metrics_grouped_by_delta':{str(d):details[str(d)]['groups'] for d in DELTAS},'all_episodes':len(episodes),'all_condition_pairs':len(pairs)}
 return summary,model_rows,rho_rows,contrast_rows

def scenario_contrasts(pairs):
 rows=[]
 for p in pairs:
  raw=float(p['BayesVeto_return_raw'])-float(p['Fixed95_return_raw'])
  rows.append({**p,'BayesVeto_minus_Fixed95_raw':raw,'standalone_calibration_pairs_per_episode':1.6,'standalone_cost_adjusted_formula':'raw_difference - 1.6*c','standalone_break_even_c_per_pair':raw/1.6 if raw>0 else 'N/A',
   'shared_three_delta_calibration_pairs_per_condition_episode':16/30,'shared_matrix_cost_adjusted_formula':'raw_difference - (16/30)*c','shared_matrix_break_even_c_per_pair':raw/(16/30) if raw>0 else 'N/A','online_measurement_difference_BayesVeto_minus_Fixed95':int(p['BayesVeto_measurements'])-int(p['Fixed95_measurements'])})
 return rows

def independent_audit(out,episodes,pairs,env_audit,cross_audit):
 checks={'4500_condition_pairs':len(pairs)==4500,'13500_method_episodes':len(episodes)==13500,'4500_episodes_per_method':all(sum(x['method']==m for x in episodes)==4500 for m in METHODS),
  '1500_pairs_per_delta':all(sum(abs(float(p['delta_h'])-d)<1e-12 for p in pairs)==1500 for d in DELTAS),
  '1500_episodes_per_method_per_delta':all(sum(x['method']==m and abs(float(x['delta_h'])-d)<1e-12 for x in episodes)==1500 for m in METHODS for d in DELTAS),
  'within_delta_C_P_pairing_zero_mismatch':bool(env_audit) and sum(int(x.get('mismatches',0)) for x in env_audit if x.get('audit_type')!='cross_delta_exogenous_alignment')==0,
  'cross_delta_C_P_rng_read_alignment_zero_mismatch':bool(cross_audit) and sum(int(x['C_or_raw_P_mismatches'])+int(x['rng_or_z_mismatches']) for x in cross_audit if x.get('audit_type')=='cross_delta_exogenous_alignment')==0,
  'delta_h_H_transition_correct':any(x.get('audit_type')=='delta_h_H_transition' for x in env_audit) and sum(int(x.get('transition_mismatches',0)) for x in env_audit if x.get('audit_type')=='delta_h_H_transition')==0}
 with (out/'formal_pairs.csv').open(newline='',encoding='utf-8') as f:rawpairs=list(csv.DictReader(f))
 summary=readj(out/'summary.json');recomp={}
 for delta in DELTAS:
  for label,a,b in [('BayesVeto_minus_Bayes','BayesVeto','Bayes'),('BayesVeto_minus_Fixed95','BayesVeto','Fixed95')]:
   model=[]
   for rep in range(5):
    rho_means=[]
    for ri in range(3):
     batch_means=[]
     for batch in range(NBATCH):
      q=[p for p in rawpairs if int(p['repeat'])==rep and int(p['rho_index'])==ri and int(p['calibration_batch'])==batch and abs(float(p['delta_h'])-delta)<1e-12]
      batch_means.append(float(np.mean([float(x[a+'_return_raw'])-float(x[b+'_return_raw']) for x in q])))
     rho_means.append(float(np.mean(batch_means)))
    model.append(float(np.mean(rho_means)))
   recomp[f'{delta}|{label}']=model
   expect=summary['delta_h_summaries'][str(delta)]['contrasts'][label]['per_model_equal_rho_paired_difference']
   checks[f'{delta}_{label}_independently_recomputed']=all(abs(x-y)<1e-9 for x,y in zip(model,expect))
 # Recompute the main equal-new-delta effect and interaction using only the saved pair CSV.
 slow=recomp['0.05|BayesVeto_minus_Bayes'];fast=recomp['0.2|BayesVeto_minus_Bayes'];primary=[(a+b)/2 for a,b in zip(slow,fast)];inter=[b-a for a,b in zip(slow,fast)]
 checks['primary_equal_new_delta_recomputed']=all(abs(x-y)<1e-9 for x,y in zip(primary,summary['primary_per_checkpoint']))
 checks['fast_minus_slow_recomputed']=all(abs(x-y)<1e-9 for x,y in zip(inter,summary['contrasts']['fast_minus_slow_veto_gain']['per_checkpoint']))
 with gzip.open(out/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as f:step_count=sum(1 for _ in f)-1
 checks['step_log_readable_nonempty']=step_count>0
 return {'status':'passed' if all(checks.values()) else 'failed','checks':checks,'independent_per_checkpoint':recomp,'primary_per_checkpoint':primary,'fast_minus_slow_per_checkpoint':inter,'step_log_rows':step_count}

def render_report(out,summary,model_rows,rho_rows,cost_rows):
 con=summary['contrasts'];prim=summary['primary_ci95_across_five_checkpoints'];fs=con['fast_minus_slow_veto_gain']['ci95_across_five_checkpoints']
 lines=['# Bayes+Veto 多场景稳健性实验结果','','## 主要结论', '',f"慢恢复与快恢复等权的 Bayes+Veto−Bayes 为 **{prim['mean']:+.3f}**，五模型描述性 95% 区间 [{prim['ci95_low']:+.3f}, {prim['ci95_high']:+.3f}]。逐模型：{', '.join(f'{x:+.3f}' for x in summary['primary_per_checkpoint'])}。", '',f"快恢复撤回收益减慢恢复撤回收益为 **{fs['mean']:+.3f}**，95% 区间 [{fs['ci95_low']:+.3f}, {fs['ci95_high']:+.3f}]；逐模型：{', '.join(f'{x:+.3f}' for x in con['fast_minus_slow_veto_gain']['per_checkpoint'])}。",'','## 各恢复速度的 Bayes+Veto−Bayes','','|δh|五模型配对差|均值|描述性95%区间|','|---:|---|---:|---:|']
 for d in DELTAS:
  q=con['BayesVeto_minus_Bayes_by_delta'][str(d)]['descriptive_95_ci_across_five_models']
  vals=con['BayesVeto_minus_Bayes_by_delta'][str(d)]['per_model_equal_rho_paired_difference']
  lines.append(f"|{d:.2f}|{', '.join(f'{x:+.3f}' for x in vals)}|{q['mean']:+.3f}|[{q['ci95_low']:+.3f}, {q['ci95_high']:+.3f}]|")
 lines+=['','## 与 Fixed95 比较：原始收益和校准成本敏感性','','以下 raw gain 不扣校准成本。单个恢复率层单独部署时，每 episode 摊销 1.6 对；同一校准批次服务三种恢复率的情形另以 0.533 对/条件 episode 列示。在线加测数量差另见 CSV，不折算。c 是每对校准读数的假设成本，净差分别为 `raw−1.6c` 与 `raw−0.533c`。','','|δh|Bayes+Veto−Fixed95逐模型 raw 差|均值和95%区间|单层盈亏平衡 c*|三层共享盈亏平衡 c*|Bayes+Veto−Fixed95在线加测/回合|','|---:|---|---:|---:|---:|---:|']
 for d in DELTAS:
  item=next(x for x in cost_rows if abs(float(x['delta_h'])-d)<1e-12);q=con['BayesVeto_minus_Fixed95_by_delta'][str(d)]['descriptive_95_ci_across_five_models']
  mvals=con['BayesVeto_minus_Fixed95_by_delta'][str(d)]['per_model_equal_rho_paired_difference'];a='N/A' if item['standalone_break_even_c_per_pair']=='N/A' else f"{float(item['standalone_break_even_c_per_pair']):.4f}";b='N/A' if item['shared_matrix_break_even_c_per_pair']=='N/A' else f"{float(item['shared_matrix_break_even_c_per_pair']):.4f}"
  lines.append(f"|{d:.2f}|{', '.join(f'{x:+.3f}' for x in mvals)}|{q['mean']:+.3f} [{q['ci95_low']:+.3f}, {q['ci95_high']:+.3f}]|{a}|{b}|{item['online_measurement_difference_per_episode']:+.3f}|")
 lines+=['','## 运行与解释边界','','- 正式样本为 1,500 个基础场景，每场景跑 3 个 δh × 3 方法；共 4,500 条件配对、13,500 条策略回合。','- 五个 DQN 冻结；三档 rho、门槛、奖励、发送后 H 增量与退出条件不变。','- Smoke 的 30 个新场景、以及另行保存的 30 个历史兼容场景都未进入正式统计。','- 配对差先按模型×rho×delta×校准批次汇总，再对 rho 等权，最后以五个 checkpoint 为统计单位；所有 95% 区间为描述性 t 区间，df=4。','- δh 改变的是模拟等待恢复速度；这里的回报和消息行为不代表真人或设备效果。','', '逐回合、逐步、逐场景、种子审计及复现命令见本目录。']
 (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def legacy_calibration_rp():
 ds=defaultdict(list)
 with (PREVIOUS/'formal_calibration_pairs_unlabeled.csv').open(newline='',encoding='utf-8') as f:
  for r in csv.DictReader(f):
   if int(r['batch'])==0:ds[(int(r['repeat']),int(r['rho_index']))].append(float(r['difference_d']))
 return {(r,ri):prior.posterior_rho(ds[(r,ri)]) for r in range(5) for ri in range(3)}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['smoke','formal'],required=True);ap.add_argument('--run-id',default=RUN_DEFAULT);args=ap.parse_args();out=TASK/'outputs'/args.run_id;started=time.perf_counter()
 if args.phase=='smoke':
  if out.exists():raise FileExistsError(f'refuse existing run-id: {out}')
  out.mkdir(parents=True,exist_ok=False)
 else:
  if not out.is_dir() or not (out/'smoke_complete.json').exists() or readj(out/'smoke_complete.json').get('status')!='passed':raise RuntimeError('formal requires passed smoke in this run-id')
  if (out/'formal_started.json').exists():raise FileExistsError('formal already started; preserve and choose a new run-id')
 try:
  if args.phase=='smoke':
   manifest_rows,seed_audit=generate_and_audit_manifest(out)
   if seed_audit['status']!='passed':raise RuntimeError('seed audit failed')
   # Snapshot every protected file and original Git staging before model loading.
   cls,kwargs,models,ckmeta,upstream=prior.setup_models();install_delta_env()
   frozen=readj(DESIGN/'CONFIG_DRAFT.json');frozen['status']='frozen_after_confirmation_before_smoke_and_formal';frozen['run_id']=args.run_id;frozen['formal_manifest_sha256']=sha(FORMAL_MANIFEST);frozen['combined_manifest_sha256']=sha(out/'seed_manifest_frozen.csv.gz');frozen['combined_manifest_rows']=len(manifest_rows);frozen['new_smoke_seeds']={'environment':30,'calibration_pairs':240,'measurement_innovations':1530,'all_history_and_formal_disjoint':True};frozen['legacy_compatibility_replay']={'source_run':PREVIOUS.name,'scenarios':30,'seed_source':'archived previous formal seed manifest','included_in_formal_statistics':False}
   writej(out/'frozen_config.json',frozen);protect_before(out,ckmeta,upstream)
   transition=transition_smoke(cls,kwargs);writej(out/'delta_transition_smoke.json',transition)
   original_sample=prior.patch_sample_trace(cls)
   try:
    # Historical compatibility replay at the original delta_h=.10; archival seeds/data only.
    oldbook=base.SeedBook(PREVIOUS/'seed_manifest_proposed.csv.gz');oldrp=legacy_calibration_rp()
    legacy_eps,legacy_steps,legacy_checks,legacy_usage=archived_replay(cls,kwargs,models,oldbook,oldrp)
    writecsv(out/'legacy_compatibility_episodes.csv',legacy_eps);write_gz_rows(out/'legacy_compatibility_steps.csv.gz',legacy_steps);writecsv(out/'legacy_compatibility_checks.csv',legacy_checks);writecsv(out/'legacy_replay_seed_usage.csv',legacy_usage)
    if any(int(x['mismatches']) for x in legacy_checks):raise RuntimeError('archived delta_h=.10 compatibility replay failed')
    # New smoke data: 30 independent base scenarios, 3 delta_h and 3 methods.
    book=SeedBook(out/'seed_manifest_frozen.csv.gz');smoke_cal=[];rpmap={}
    for rep in range(5):
     for ri,rho in enumerate(RHO):
      rows,rp=base.calibration(rho,rep,ri,0,book,formal=False);smoke_cal.extend(rows);rpmap[(rep,ri)]=rp
    smoke_eps=[];smoke_pairs=[];smoke_steps=[];within=[];cross=[]
    for rep in range(5):
     for ri,rho in enumerate(RHO):
      for episode in range(2):
       scene=rep*6+ri*2+episode;seed=book.get('smoke_environment',scene)
       ee,ss,pp,aa=run_crossdelta_scenario(cls,kwargs,models,rep,ri,0,episode,scene,seed,book,rpmap[(rep,ri)],'smoke')
       smoke_eps.extend(ee);smoke_steps.extend(ss);smoke_pairs.extend(pp)
       within.extend([{**x,'audit_type':x.get('audit_type','within_delta_strategy_pairing')} for x in aa if x.get('audit_type')!='cross_delta_exogenous_alignment']);cross.extend([x for x in aa if x.get('audit_type')=='cross_delta_exogenous_alignment'])
    writecsv(out/'smoke_calibration_pairs_unlabeled.csv',smoke_cal);writecsv(out/'smoke_episodes.csv',smoke_eps);writecsv(out/'smoke_pairs.csv',smoke_pairs);writecsv(out/'smoke_environment_audit.csv',within);writecsv(out/'smoke_cross_delta_audit.csv',cross);write_gz_rows(out/'smoke_steps.csv.gz',smoke_steps)
    checks={'formal_seed_manifest_is_exact_design_list':len([r for r in manifest_rows if r['phase']=='formal'])==80400,'smoke_seeds_disjoint_from_formal_and_history':seed_audit['new_smoke_history_overlap']==0 and seed_audit['smoke_formal_overlap']==0,'transition_smoke_passed':all(transition['checks'].values()),'legacy_delta_0_10_replay_all_rows_match':len(legacy_checks)==30 and all(int(x['mismatches'])==0 for x in legacy_checks),'legacy_replay_separate_from_new_smoke_formal':all(x['replay_kind']=='archived_compatibility' for x in legacy_eps),'new_smoke_scenarios_30':len(smoke_pairs)==90 and all(sum(abs(float(x['delta_h'])-d)<1e-12 for x in smoke_pairs)==30 for d in DELTAS),'new_smoke_270_strategy_episodes':len(smoke_eps)==270 and all(sum(x['method']==m for x in smoke_eps)==90 for m in METHODS),'new_smoke_shared_C_P_rng_and_read_z':all(int(x.get('mismatches',0))==0 for x in within if x.get('audit_type')=='within_delta_strategy_pairing') and all(int(x['C_or_raw_P_mismatches'])==0 and int(x['rng_or_z_mismatches'])==0 for x in cross),'new_smoke_H_transition_uses_each_delta':bool(within) and any(x.get('audit_type')=='delta_h_H_transition' for x in within) and all(int(x.get('transition_mismatches',0))==0 for x in within if x.get('audit_type')=='delta_h_H_transition'),'new_smoke_measurement_cap':all(int(x['measurements'])<=CAP for x in smoke_eps),'checkpoint_fingerprints_unchanged':len(ckmeta)==5 and all(core.prior.dqn_fingerprint(models[i])==ckmeta[i]['fingerprint'] for i in range(5))}
    # Independent small-sample reconciliation from saved episode/pair CSVs.
    with (out/'smoke_pairs.csv').open(newline='',encoding='utf-8') as f:rpairs=list(csv.DictReader(f))
    with (out/'smoke_episodes.csv').open(newline='',encoding='utf-8') as f:reps=list(csv.DictReader(f))
    recomputed={}
    for d in DELTAS:
     drows=[x for x in rpairs if abs(float(x['delta_h'])-d)<1e-12]
     recomputed[str(d)]={}
     for label,a,b in [('BayesVeto_minus_Bayes','BayesVeto','Bayes'),('BayesVeto_minus_Fixed95','BayesVeto','Fixed95')]:
      vals=[]
      for r in range(5):
       per_rho=[]
       for ri in range(3):
        q=[x for x in drows if int(x['repeat'])==r and int(x['rho_index'])==ri]
        per_rho.append(float(np.mean([float(x[a+'_return_raw'])-float(x[b+'_return_raw']) for x in q])))
       vals.append(float(np.mean(per_rho)))
      recomputed[str(d)][label]=vals
    checks['small_sample_episode_pair_rows_reconcile']=len(reps)==270 and len(rpairs)==90 and all(len([x for x in reps if abs(float(x['delta_h'])-d)<1e-12])==90 for d in DELTAS)
    checks['small_sample_checkpoint_contrasts_recompute']=all(len(v)==5 and np.isfinite(v).all() for by_delta in recomputed.values() for v in by_delta.values())
    writej(out/'smoke_independent_recalculation.json',{'status':'passed' if checks['small_sample_episode_pair_rows_reconcile'] and checks['small_sample_checkpoint_contrasts_recompute'] else 'failed','checks':{k:v for k,v in checks.items() if k.startswith('small_sample')},'recomputed_checkpoint_values':recomputed})
   finally:cls.sample_context=original_sample
   writej(out/'checkpoint_manifest.json',{'checkpoints':ckmeta,'upstream':upstream,'frozen_inference':True,'training_steps':0,'model_updates':0})
   result={'status':'passed' if all(checks.values()) else 'failed','checks':checks,'new_smoke_scenarios':30,'legacy_compatibility_scenarios':30,'elapsed_seconds':time.perf_counter()-started};writej(out/'smoke_checks.json',result)
   if not all(checks.values()):raise RuntimeError('smoke failed: '+json.dumps(checks))
   protect_after(out);writej(out/'smoke_complete.json',{'status':'passed','completed_at':time.time()});print(json.dumps({'phase':'smoke',**result},ensure_ascii=False));return
  # Formal phase: use only the frozen, user-designated 80,400-seed formal list.
  book=SeedBook(out/'seed_manifest_frozen.csv.gz');writej(out/'formal_started.json',{'status':'started','started_at':time.time(),'base_scenarios':1500,'condition_pairs':4500,'method_episodes':13500,'calibration_pairs':2400})
  formal_run(out,book,started)
  print(json.dumps({'phase':'formal','status':'completed','elapsed_seconds':time.perf_counter()-started},ensure_ascii=False))
 except Exception as e:
  dest=out/'failure.json';i=1
  while dest.exists():dest=out/f'failure_attempt_{i:02}.json';i+=1
  writej(dest,{'phase':args.phase,'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'elapsed_seconds':time.perf_counter()-started});raise

def formal_run(out,book,started):
 cls,kwargs,models,ckmeta,upstream=prior.setup_models();install_delta_env();original_sample=prior.patch_sample_trace(cls)
 try:
  # The reused runner was frozen at 20 calibration batches; this experiment uses
  # the approved 10. Its helper functions read that module-level constant.
  base.NBATCH=NBATCH
  # One calibration posterior per model*rho*batch, reused across all three deltas.
  crows=[];rpmap={}
  for rep in range(5):
   for ri,rho in enumerate(RHO):
    for batch in range(NBATCH):
     rows,rp=base.calibration(rho,rep,ri,batch,book,formal=True);crows.extend(rows);rpmap[(rep,ri,batch)]=rp
  writecsv(out/'formal_calibration_pairs_unlabeled.csv',crows)
  cal_records=[]
  for (rep,ri,batch),rp in sorted(rpmap.items()):cal_records.append({'repeat':rep,'rho':RHO[ri],'rho_index':ri,'batch':batch,'n_pairs':NPAIR,'posterior_mean':rp['mean'],'posterior_q05':rp['q05'],'posterior_q95':rp['q95'],'weights_json':json.dumps(rp['weights'].tolist(),separators=(',',':'))})
  writecsv(out/'formal_calibration_posteriors.csv',cal_records)
  episodes=[];pairs=[];within=[];cross=[];step_path=out/'formal_steps.csv.gz';writer=None
  with gzip.open(step_path,'wt',newline='',encoding='utf-8') as gz:
   for rep in range(5):
    for ri,rho in enumerate(RHO):
     for batch in range(NBATCH):
      rp=rpmap[(rep,ri,batch)]
      for episode in range(NEP):
       scene=scenario_index(rep,ri,batch,episode);envseed=book.get('formal_environment',scene)
       ee,ss,pp,aa=run_crossdelta_scenario(cls,kwargs,models,rep,ri,batch,episode,scene,envseed,book,rp,'formal')
       episodes.extend(ee);pairs.extend(pp)
       within.extend([{**x,'audit_type':x.get('audit_type','within_delta_strategy_pairing')} for x in aa if x.get('audit_type')!='cross_delta_exogenous_alignment']);cross.extend([x for x in aa if x.get('audit_type')=='cross_delta_exogenous_alignment'])
       if writer is None:writer=csv.DictWriter(gz,fieldnames=list(dict.fromkeys(k for x in ss for k in x)),extrasaction='ignore');writer.writeheader()
       writer.writerows(ss)
       if len(pairs)%100==0:
        writecsv(out/'formal_episodes.partial.csv',episodes);writecsv(out/'formal_pairs.partial.csv',pairs)
        print(json.dumps({'completed_condition_pairs':len(pairs),'target':4500,'method_episode_rows':len(episodes)}),flush=True)
  writecsv(out/'formal_episodes.csv',episodes);writecsv(out/'formal_pairs.csv',pairs);writecsv(out/'paired_environment_audit.csv',within);writecsv(out/'cross_delta_alignment_audit.csv',cross)
  summary,model_rows,rho_rows,contrast_rows=make_summary(episodes,pairs)
  writej(out/'summary.json',summary);writecsv(out/'checkpoint_method_summary.csv',model_rows);writecsv(out/'delta_rho_method_summary.csv',rho_rows);writecsv(out/'checkpoint_contrasts.csv',contrast_rows)
  costrows=[]
  for d in DELTAS:
   per=summary['contrasts']['BayesVeto_minus_Fixed95_by_delta'][str(d)];z=per['descriptive_95_ci_across_five_models'];m=z['mean']
   costrows.append({'delta_h':d,'contrast':'BayesVeto_minus_Fixed95','per_checkpoint_raw_difference':json.dumps(per['per_model_equal_rho_paired_difference']),'raw_mean':m,'raw_ci95_low':z['ci95_low'],'raw_ci95_high':z['ci95_high'],'standalone_calibration_pairs_per_episode':1.6,'standalone_break_even_c_per_pair':m/1.6 if m>0 else 'N/A','shared_three_delta_pairs_per_episode':16/30,'shared_matrix_break_even_c_per_pair':m/(16/30) if m>0 else 'N/A','cost_scope':'calibration-only; online measurements excluded'})
  writecsv(out/'fixed95_cost_sensitivity_by_delta.csv',costrows)
  scene_rows=scenario_contrasts(pairs);writecsv(out/'scenario_contrasts.csv',scene_rows)
  audit=independent_audit(out,episodes,pairs,within,cross);writej(out/'formal_independent_audit.json',audit)
  if audit['status']!='passed':raise RuntimeError('formal independent audit failed: '+json.dumps(audit))
  render_report(out,summary,model_rows,rho_rows,costrows)
  # The new run report records immutable implementation and data fingerprints.
  writej(out/'runtime_manifest.json',{'run_id':out.name,'elapsed_seconds':time.perf_counter()-started,'python':sys.version.split()[0],'numpy':np.__version__,'scipy':__import__('scipy').__version__,'runner_sha256':sha(HERE),'base_runner_sha256':sha(TASK/'scripts/run_bayes_veto.py'),'seed_manifest_sha256':sha(out/'seed_manifest_frozen.csv.gz'),'checkpoints':ckmeta,'upstream':upstream,'delta_h_values':list(DELTAS),'training':False,'updates':0})
  (out/'README_REPRO.md').write_text(f"# 复现\n\n项目根目录依次运行：\n\n```bash\npart2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/run_bayes_veto_robustness.py --phase smoke --run-id {out.name}\npart2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/run_bayes_veto_robustness.py --phase formal --run-id {out.name}\n```\n\nSmoke 首先冻结并审核新种子，检查 δh 手算、复现旧 δh=.10 样本及 30 个新 smoke 场景。历史回放与新 smoke 均不进入正式统计。正式阶段只读冻结种子清单，执行 1,500 基础场景×3 delta×3 方法。\n",encoding='utf-8')
  writej(out/'completion.json',{'status':'completed','base_scenarios':1500,'condition_pairs':4500,'method_episode_rows':13500,'calibration_pairs':2400,'legacy_smoke_scenarios':30,'new_smoke_scenarios':30,'training':False,'elapsed_seconds':time.perf_counter()-started})
  protect_after(out)
 finally:
  cls.sample_context=original_sample;restore_delta_env()

if __name__=='__main__':main()
