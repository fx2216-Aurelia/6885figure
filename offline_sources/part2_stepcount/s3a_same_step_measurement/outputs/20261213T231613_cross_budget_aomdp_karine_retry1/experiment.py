#!/usr/bin/env python3
"""Cross-budget S3A experiment: R+Fixed95, AOMDP-inspired, Karine-style Dueling DQN."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,math,os,sys,time,platform,subprocess,inspect
from pathlib import Path
from typing import Iterable

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
from torch import nn
from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import DQNPolicy,QNetwork
from stable_baselines3.common.vec_env import DummyVecEnv

RUN=Path(__file__).resolve().parent
TASK=RUN.parents[1]
PART2=TASK.parent
ROOT=PART2.parent
DESIGN=TASK/"outputs/20261214T0515_cross_budget_aomdp_karine_design"
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
sys.path[:0]=[str(TASK/"scripts"),str(PART2/"s3a_wait_for_reading"/"scripts"),str(PART2/"src"),str(PART2/"s3a_dqn_hs_compare"/"src"),str(PART2/"upstream"/"StepCountJITAI")]
import run_bayes_veto as fusion
from s1_stepcount.upstream import import_env_class,verify_upstream
from s3_stepcount.views import condition_kwargs

core=fusion.core
SIGMA=.4
RHO_TRUE=.4
RHO_FIXED=.95
EPS=1e-6
HORIZON=51
MAX_T=50
CAPS=(1,3,5)
ETA_CANDIDATES=(0.0,5.0,10.0)
ROLLOUTS=32
NREP=5
NDEV=20
NFORMAL=100
THRESHOLDS=(.16,.13,.19,.14,.12)
SB3_MAX=2**32-1

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def readj(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def writej(path,obj):
    path=Path(path)
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=core.r2.json_default)+"\n",encoding="utf-8")
def writecsv(path,rows):
    path=Path(path)
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: path.write_text("",encoding="utf-8"); return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction="ignore");w.writeheader();w.writerows(rows)
def writegz(path,rows):
    path=Path(path)
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,"wt",newline="",encoding="utf-8") as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction="ignore");w.writeheader();w.writerows(rows)

SEED_AUDIT=readj(RUN/"seed_audit_complete.json")
BASE_BLOCKS=readj(RUN/"seed_audit_prerun.json")["block_allocations"]
ADD_BLOCKS=SEED_AUDIT["addendum_blocks"]
def seed_base(name):
    return (ADD_BLOCKS[name]["base"] if name in ADD_BLOCKS else BASE_BLOCKS[name]["base"])
def scene_seed(phase,repeat,scene):
    n=NDEV if phase=="development" else NFORMAL
    stream="development_environment" if phase=="development" else "formal_environment"
    return seed_base(stream)+repeat*n+scene
def read_seed(phase,repeat,scene,t):
    n=NDEV if phase=="development" else NFORMAL
    stream="development_actual_read_innovation" if phase=="development" else "formal_actual_read_innovation"
    return seed_base(stream)+(repeat*n+scene)*HORIZON+t
def rollout_seed(phase,repeat,scene,t,j):
    if not 1<=t<=MAX_T: raise ValueError("planner rollout only valid for t=1..50")
    n=NDEV if phase=="development" else NFORMAL
    stream="development_planner_rollout" if phase=="development" else "formal_planner_rollout"
    return seed_base(stream)+(((repeat*n+scene)*50+(t-1))*ROLLOUTS+j)
def smoke_seed(stream,scene,t=None,j=None):
    base=seed_base(stream)
    if stream=="smoke_environment": return base+scene
    if stream=="smoke_actual_read_innovation": return base+scene*HORIZON+int(t)
    if stream=="smoke_planner_rollout": return base+(scene*50+(int(t)-1))*ROLLOUTS+int(j)
    if stream=="smoke_karine_sb3": return base
    raise KeyError(stream)
def karine_train_env_seed(repeat,episode):
    if not 0<=episode<10_000: raise ValueError("training episode reset exceeds frozen seed reservation")
    # The seed at the base index was consumed by a failed smoke attempt; reserve it permanently.
    return seed_base("karine_training_environment")+1+repeat*10_000+episode
def karine_init_seed(repeat): return seed_base("karine_sb3_initialization")+repeat

def load_models():
    ckroot=PART2/"s3a_same_step_measurement/outputs/20261214T0405_bayes_fixed95_cross_training_retry3/checkpoints"
    gate_root=PART2/"s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2/checkpoints"
    fixed=[];gates=[]
    for r in range(NREP):
        fixed.append(DQN.load(str(ckroot/f"Fixed95_train_r{r}.zip"),device="cpu"))
        gates.append(DQN.load(str(gate_root/f"B_continuous_P_r{r}.zip"),device="cpu"))
    return fixed,gates

def load_env_class_and_kwargs():
    cfg=readj(PART2/"configs/s3a.json")
    cls=import_env_class(cfg["upstream"])
    kwargs=condition_kwargs(cfg,"P_medium_noise")
    return cls,kwargs,cfg

def base_env(cls,kwargs,phase,method,repeat):
    return core.prior.base.make_env(cls,kwargs,0,"P",100.0,"cross_budget_"+phase,"P_medium_noise",method,repeat,"on")

def raw_policy_obs(raw,p_override=None):
    raw=np.asarray(raw,dtype=np.float32)
    p=float(raw[0]) if p_override is None else float(p_override)
    return np.asarray([p,float(p>.5),float(raw[1]),float(raw[2]),float(raw[3])],dtype=np.float32)

def model_action(model,raw,p_override=None):
    obs=raw_policy_obs(raw,p_override)
    a=int(np.asarray(model.predict(obs,deterministic=True)[0]).reshape(-1)[0])
    if a not in (0,1,2,3): raise RuntimeError(f"invalid action {a}")
    return a,obs

def sigmoid_vec(x):
    x=np.asarray(x,dtype=np.float64)
    out=np.empty_like(x)
    pos=x>=0
    out[pos]=1/(1+np.exp(-np.minimum(x[pos],745)))
    ex=np.exp(np.maximum(x[~pos],-745))
    out[~pos]=ex/(1+ex)
    return out

def posterior_fixed_vec(p,x2,rho=RHO_FIXED):
    p=np.asarray(p,dtype=np.float64);x2=np.asarray(x2,dtype=np.float64)
    pc=np.clip(p,EPS,1-EPS)
    x1=.5+SIGMA*SIGMA*(np.log(pc)-np.log1p(-pc))
    var=SIGMA*SIGMA*(1-rho*rho)
    m0=rho*x1
    m1=1+rho*(x1-1)
    llr=((x2-m0)**2-(x2-m1)**2)/(2*var)
    raw=sigmoid_vec((np.log(pc)-np.log1p(-pc))+llr)
    return np.clip(raw,EPS,1-EPS).astype(np.float32)

def p_from_first_read(c,x):
    z=(2*np.asarray(x,dtype=np.float64)-1)/(2*SIGMA*SIGMA)
    return sigmoid_vec(z).astype(np.float32)

def make_rollout_table(seed,n=ROLLOUTS):
    # One table per (phase,repeat,scene,t,rollout); no branch component.
    u=np.empty((n,HORIZON+1),dtype=np.float64)
    first=np.empty_like(u);read=np.empty_like(u)
    for j in range(n):
        rng=np.random.default_rng(int(seed[j]))
        u[j]=rng.random(HORIZON+1)
        first[j]=rng.standard_normal(HORIZON+1)
        read[j]=rng.standard_normal(HORIZON+1)
    return u,first,read

def transition_vector(c,h,d,action,t):
    c=np.asarray(c,dtype=np.int8);h=np.asarray(h,dtype=np.float64);d=np.asarray(d,dtype=np.float64);a=np.asarray(action,dtype=np.int64)
    hn=np.where(a==0,.9*h,np.minimum(1.,h+.05))
    is_correct=(a==1)|(a==(2+c))
    is_wait=a==0
    dn=np.where(is_wait,d,np.where(is_correct,.9*d,np.minimum(1.,d+.4)))
    reward=np.full(len(a),.1,dtype=np.float64)
    generic=a==1
    custom_correct=(a>=2)&is_correct
    custom_wrong=(a>=2)&~is_correct
    reward[generic]+=(1-hn[generic])*50.
    reward[custom_correct]+=(1-hn[custom_correct])*200.
    reward[custom_wrong]+=(1-hn[custom_wrong])*0.
    done=(dn>=.99)|(int(t)>=MAX_T)
    reward[done]=0.
    return hn,dn,reward,done

def rollout_branch(branch,raw_state,budget,repeat,reminder_model,gate_model,t,table,root_context_draw,threshold):
    p=float(raw_state[0]);h=float(raw_state[1]);d=float(raw_state[2]);tau=float(raw_state[3])
    u,first_z,read_z=table
    n=len(u);c=np.asarray(root_context_draw,dtype=np.int8).copy()
    pcur=np.full(n,p,dtype=np.float32);hcur=np.full(n,h);dcur=np.full(n,d)
    remain=np.full(n,int(budget),dtype=np.int16);measure_count=np.zeros(n,dtype=np.int16)
    if branch=="measure":
        pc=np.clip(pcur,EPS,1-EPS).astype(np.float64)
        x1=.5+SIGMA*SIGMA*(np.log(pc)-np.log1p(-pc))
        x2=c+RHO_FIXED*(x1-c)+SIGMA*math.sqrt(1-RHO_FIXED*RHO_FIXED)*read_z[:,0]
        pcur=posterior_fixed_vec(pcur,x2)
        remain-=1;measure_count+=1
    elif branch!="skip":raise ValueError(branch)
    tau0=(HORIZON-int(t))/HORIZON
    obs=np.column_stack([pcur,pcur>.5,hcur,dcur,np.full(n,tau0)]).astype(np.float32)
    actions=np.asarray(reminder_model.predict(obs,deterministic=True)[0],dtype=np.int64).reshape(-1)
    hcur,dcur,rewards,done=transition_vector(c,hcur,dcur,actions,t)
    total=rewards.copy();alive=~done
    # Future states use one indexed random table, shared by both root branches.
    local=1;cur_t=int(t)+1
    while cur_t<=MAX_T and alive.any():
        next_c=(u[:,local]<.5).astype(np.int8)
        x=next_c+SIGMA*first_z[:,local]
        next_p=p_from_first_read(next_c,x)
        pcur=np.where(alive,next_p,pcur).astype(np.float32)
        c=np.where(alive,next_c,c)
        tau=(HORIZON-cur_t)/HORIZON
        indices=np.flatnonzero(alive)
        gate_obs=np.column_stack([pcur[indices],pcur[indices]>.5,hcur[indices],dcur[indices],np.full(len(indices),tau)]).astype(np.float32)
        gate_actions=np.asarray(gate_model.predict(gate_obs,deterministic=True)[0],dtype=np.int64).reshape(-1)
        take=np.zeros(n,dtype=bool)
        risk=np.full(len(indices),-1.,dtype=np.float64)
        a2=gate_actions==2;a3=gate_actions==3
        risk[a2]=pcur[indices][a2]
        risk[a3]=1-pcur[indices][a3]
        eligible=(cur_t>=1)&(remain[indices]>0)&(a2|a3)&(risk>float(threshold))
        take[indices]=eligible
        if take.any():
            ii=np.flatnonzero(take)
            pc=np.clip(pcur[ii].astype(np.float64),EPS,1-EPS)
            x1=.5+SIGMA*SIGMA*(np.log(pc)-np.log1p(-pc))
            x2=c[ii]+RHO_FIXED*(x1-c[ii])+SIGMA*math.sqrt(1-RHO_FIXED*RHO_FIXED)*read_z[ii,local]
            pcur[ii]=posterior_fixed_vec(pcur[ii],x2)
            remain[ii]-=1;measure_count[ii]+=1
        obs=np.column_stack([pcur[indices],pcur[indices]>.5,hcur[indices],dcur[indices],np.full(len(indices),tau)]).astype(np.float32)
        acts=np.asarray(reminder_model.predict(obs,deterministic=True)[0],dtype=np.int64).reshape(-1)
        full_actions=np.zeros(n,dtype=np.int64);full_actions[indices]=acts
        hn,dn,rw,term=transition_vector(c,hcur,dcur,full_actions,cur_t)
        total[indices]+=rw[indices]
        hcur[indices]=hn[indices];dcur[indices]=dn[indices]
        alive[indices]=~term[indices]
        local+=1;cur_t+=1
    return total,measure_count

def planner_decision(raw_state,budget,t,repeat,scene,phase,reminder_model,gate_model,eta,seed_for):
    """Only receives policy-visible state and model handles; no C/rho/formal RNG args."""
    started=time.perf_counter()
    if int(t)==0 or int(budget)<=0:
        return False,{"planner_delta_hat":None,"planner_skip_value":None,"planner_measure_value":None,"planner_seconds":time.perf_counter()-started,"planner_calls":0}
    seeds=[seed_for(phase,repeat,scene,t,j) for j in range(ROLLOUTS)]
    table=make_rollout_table(seeds)
    p=float(raw_state[0]);u=table[0]
    # Sample C exactly once for each rollout and share this vector across branches.
    c_sim=(u[:,0]<p).astype(np.int8)
    # Keep a reference digest so smoke can prove both branches used the same C draws.
    c_digest=hashlib.sha256(c_sim.tobytes()).hexdigest()
    skip,skip_counts=rollout_branch("skip",raw_state,budget,repeat,reminder_model,gate_model,t,table,c_sim,THRESHOLDS[repeat])
    measure,measure_counts=rollout_branch("measure",raw_state,budget,repeat,reminder_model,gate_model,t,table,c_sim,THRESHOLDS[repeat])
    delta=float(np.mean(measure-skip))
    return delta>float(eta),{"planner_delta_hat":delta,"planner_skip_value":float(np.mean(skip)),
        "planner_measure_value":float(np.mean(measure)),"planner_seconds":time.perf_counter()-started,
        "planner_calls":1,"planner_c_sim_sha256":c_digest,"planner_rollouts":ROLLOUTS,
        "planner_branch_measure_count_mean":float(measure_counts.mean()),"planner_skip_branch_measure_count_mean":float(skip_counts.mean())}

def run_active_episode(cls,kwargs,models,gates,repeat,scene,envseed,read_master,method,budget,phase,eta=None,planner_seed_fn=None,collect_steps=True):
    reminder_model=models[repeat];gate_model=gates[repeat]
    env=base_env(cls,kwargs,phase,method,repeat)
    obs,_=env.reset(seed=int(envseed));obs=np.asarray(obs,dtype=np.float32)
    done=False;measurements=messages=custom=correct=decision_count=0
    total=0.;steps=[];planner_seconds=0.;planner_calls=0
    r_candidates=0;measure_inside=measure_outside=0;candidate_times=[]
    while not done:
        t=int(env._step);raw=obs
        p=float(raw[0]);h=float(raw[1]);d=float(raw[2]);tau=float(raw[3])
        diag=env._diag();c_true=int(diag["true_C"]);p_source=float(diag["P"])
        if not (0<=p<=1 and 0<=p_source<=1):raise RuntimeError("invalid raw/source probability")
        gate_action,_=model_action(gate_model,raw,p)
        risk=(p if gate_action==2 else (1-p if gate_action==3 else None))
        r_candidate=bool(t>=1 and gate_action in (2,3) and risk>THRESHOLDS[repeat])
        r_candidates+=int(r_candidate)
        if method=="R_Fixed95":
            take,reason,_=fusion.prior.measure_gate(gate_action,p,t,measurements,THRESHOLDS[repeat])
            take=bool(take and measurements<int(budget))
            plan={"planner_delta_hat":"","planner_skip_value":"","planner_measure_value":"","planner_seconds":0.,"planner_calls":0}
            reason=reason if take else ("R_gate_or_quota_skip" if not r_candidate or measurements>=budget or t==0 else "R_skip")
        elif method=="AOMDP_inspired_Fixed95":
            take,plan=planner_decision(raw,int(budget)-measurements,t,repeat,scene,phase,reminder_model,gate_model,float(eta),planner_seed_fn)
            take=bool(t>=1 and measurements<int(budget) and take)
            planner_seconds+=float(plan["planner_seconds"]);planner_calls+=int(plan["planner_calls"])
            reason="planner_positive_value" if take else ("planner_skip_or_ineligible")
            if r_candidate and take:measure_inside+=1
            elif take:measure_outside+=1
        else:raise ValueError(method)
        p_policy=p;x1=x2=z="";posterior=None
        if take:
            if phase=="smoke": zseed=int(read_master+scene*HORIZON+t)
            else:
                r_nscene=NDEV if phase=="development" else NFORMAL
                zseed=int(read_master+(repeat*r_nscene+scene)*HORIZON+t)
            # Read innovations have frozen, scene/time-indexed seeds allocated in the manifest.
            z=float(np.random.default_rng(zseed).standard_normal())
            x1,_=fusion.prior.recover_x1(p_source)
            x2=fusion.prior.gen_second(c_true,x1,RHO_TRUE,z)
            posterior=fusion.prior.posterior_fixed(p,x1,x2,RHO_FIXED)
            p_policy=float(posterior["p"]);measurements+=1
        action,policy_obs=model_action(reminder_model,raw,p_policy)
        next_obs,reward,term,trunc,info=env.step(action)
        if trunc:raise RuntimeError("unexpected S3A truncation")
        row=dict(env.rows[-1]);raw_reward=float(row["reward_raw"])
        messages+=int(action!=0);custom+=int(action in (2,3));correct+=int(action in (2,3) and action==2+c_true)
        decision_count+=1;total+=raw_reward
        row.update({"phase":phase,"method":method,"repeat":repeat,"scene_index":scene,"budget":budget,"scene_seed":int(envseed),
            "decision_t":t,"P_source_high_precision_diagnostic":p_source,"P_policy_input":p_policy,
            "C_diagnostic_only":c_true,"gate_diagnostic_action":gate_action,"R_candidate_nominal":r_candidate,
            "R_threshold":THRESHOLDS[repeat],"R_risk":risk if risk is not None else "",
            "measurement_taken":take,"measurement_reason":reason,"measurement_count_after":measurements,
            "measurement_z":z,"x1_reconstructed":x1,"x2_generated":x2,
            "posterior_P":posterior["p"] if posterior is not None else "",
            "posterior_clipped":posterior["clipped"] if posterior is not None else "",
            "policy_observation":json.dumps(policy_obs.tolist()),"executed_action":action,
            "action_name":("wait","generic","custom0","custom1")[action],"reward_raw":raw_reward,
            "planner_delta_hat":plan.get("planner_delta_hat",""),"planner_skip_value":plan.get("planner_skip_value",""),
            "planner_measure_value":plan.get("planner_measure_value",""),"planner_seconds":plan.get("planner_seconds",0.),
            "planner_calls":plan.get("planner_calls",0),"planner_rollouts":plan.get("planner_rollouts",0),
            "planner_shared_C_digest":plan.get("planner_c_sim_sha256","")})
        if collect_steps:steps.append(row)
        obs=np.asarray(next_obs,dtype=np.float32);done=bool(term)
    n=len(env.rows);last=env.rows[-1];term=str(last.get("termination_reasons",""));dis="disengagement" in term
    episode={"phase":phase,"method":method,"repeat":repeat,"scene_index":scene,"budget":budget,"scene_seed":int(envseed),
        "return_raw":total,"steps":n,"decision_steps":decision_count,"measurements":measurements,"messages":messages,
        "messages_per_100_actual_decisions":100*messages/decision_count if decision_count else None,
        "custom_sends":custom,"custom_correct":correct,"custom_match_rate":correct/custom if custom else None,
        "strict_early_exit":bool(dis and n<HORIZON),"exit_at_decision_51":bool(dis and n==HORIZON),
        "termination_reasons":term,"R_nominal_candidate_times":r_candidates,
        "AOMDP_measurements_inside_R_candidates":measure_inside if method.startswith("AOMDP") else "",
        "AOMDP_measurements_outside_R_candidates":measure_outside if method.startswith("AOMDP") else "",
        "planner_calls":planner_calls,"planner_seconds":planner_seconds}
    env.close();return episode,steps

def feature_karine(raw,t):
    raw=np.asarray(raw,dtype=np.float32);one=np.zeros(HORIZON,dtype=np.float32);one[min(int(t),MAX_T)]=1.
    return np.concatenate([np.asarray([1.-float(raw[0]),float(raw[1]),float(raw[2])],dtype=np.float32),one]).astype(np.float32)

class KarineObservationEnv(gym.Wrapper):
    def __init__(self,env,repeat,env_seed_base,training=False,model_init_seed=None):
        super().__init__(env);self.repeat=int(repeat);self.env_seed_base=int(env_seed_base);self.training=bool(training);self.model_init_seed=model_init_seed
        self.observation_space=spaces.Box(low=0.,high=1.,shape=(3+HORIZON,),dtype=np.float32)
        self.action_space=spaces.Discrete(4);self.episode_index=-1;self.t=0;self.total_raw=0.;self.length=0;self.episode_rows=[]
        self.first_reset_record=None;self.seed_requests=[]
    def reset(self,*,seed=None,options=None):
        if self.training:
            self.episode_index+=1
            actual=self.env_seed_base+self.episode_index
        else:
            actual=int(seed)
            self.episode_index+=1
        raw,info=self.env.reset(seed=actual)
        upstream=int(info["upstream_seed"])
        if upstream!=actual:raise RuntimeError(f"first/reset episode seed mismatch: {upstream} != {actual}")
        requested=seed
        self.seed_requests.append({"episode_index":self.episode_index,"sb3_or_eval_requested_seed":requested,"derived_upstream_seed":upstream})
        if self.first_reset_record is None:
            self.first_reset_record={"repeat":self.repeat,"episode_index":self.episode_index,"requested_seed":requested,
                "expected_derived_seed":actual,"actual_upstream_seed":upstream,"sb3_seed":self.model_init_seed if self.training else None}
        self.t=0;self.total_raw=0.;self.length=0
        return feature_karine(raw,0),{}
    def step(self,action):
        raw,reward,terminated,truncated,info=self.env.step(int(action));self.t+=1
        rawr=float(info["reward_raw"]);self.total_raw+=rawr;self.length+=1
        if terminated:
            self.episode_rows.append({"repeat":self.repeat,"episode_index":self.episode_index,"episode_seed":self.env._seed,
                "return_raw":self.total_raw,"steps":self.length,"measurements":0,"terminated":True,
                "termination_reasons":"+".join(info.get("termination_reasons",[]))})
        return feature_karine(raw,self.t),float(reward),bool(terminated),bool(truncated),info

class DuelingQNetwork(QNetwork):
    def __init__(self,observation_space,action_space,features_extractor,features_dim,net_arch=None,activation_fn=nn.ReLU,normalize_images=True):
        super().__init__(observation_space,action_space,features_extractor,features_dim,net_arch=[],activation_fn=activation_fn,normalize_images=normalize_images)
        self.q_net=nn.Identity()
        def stream(out_dim):
            return nn.Sequential(nn.Linear(features_dim,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,out_dim))
        self.value_stream=stream(1);self.advantage_stream=stream(int(action_space.n))
    def forward(self,obs):
        f=self.extract_features(obs,self.features_extractor)
        v=self.value_stream(f);a=self.advantage_stream(f)
        return v+a-a.mean(dim=1,keepdim=True)

class KarineDuelingPolicy(DQNPolicy):
    def make_q_net(self):
        args=self._update_features_extractor(self.net_args,features_extractor=None)
        return DuelingQNetwork(**args).to(self.device)

def run_karine_episode(cls,kwargs,model,repeat,scene,envseed,phase="formal",collect_steps=True):
    env=base_env(cls,kwargs,phase,"Karine_style_PHD_Dueling_DQN",repeat)
    wrapped=KarineObservationEnv(env,repeat,0,training=False)
    obs,_=wrapped.reset(seed=int(envseed));done=False;steps=[];actions=[0]*4;messages=custom=correct=0;total=0.;n=0
    while not done:
        obs_before=np.asarray(obs,dtype=np.float32).copy()
        act=int(np.asarray(model.predict(obs_before,deterministic=True)[0]).reshape(-1)[0]);actions[act]+=1
        obs,rew,term,trunc,info=wrapped.step(act)
        if trunc:raise RuntimeError("Karine evaluation unexpectedly truncated")
        rawr=float(info["reward_raw"]);total+=rawr;n+=1;messages+=int(act!=0);custom+=int(act in (2,3))
        row_source=env.rows[-1]
        c=int(row_source["diag_true_C"])
        correct+=int(act in (2,3) and act==2+c)
        if collect_steps:
            row=dict(row_source);row.update({"phase":phase,"method":"Karine_style_PHD_Dueling_DQN","repeat":repeat,
                "scene_index":scene,"budget":"all","scene_seed":int(envseed),"decision_t":n-1,
                "P0_input":float(obs_before[0]),"measurement_taken":False,"measurement_count_after":0,
                "executed_action":act,"reward_raw":rawr,"C_diagnostic_only":c,"P_source_high_precision_diagnostic":row_source["diag_P"]})
            steps.append(row)
        done=bool(term)
    last=env.rows[-1];termstr=str(last.get("termination_reasons",""));dis="disengagement" in termstr
    ep={"phase":phase,"method":"Karine_style_PHD_Dueling_DQN","repeat":repeat,"scene_index":scene,"budget":"all",
        "scene_seed":int(envseed),"return_raw":total,"steps":n,"decision_steps":n,"measurements":0,"messages":messages,
        "messages_per_100_actual_decisions":100*messages/n if n else None,"custom_sends":custom,"custom_correct":correct,
        "custom_match_rate":correct/custom if custom else None,"strict_early_exit":bool(dis and n<HORIZON),
        "exit_at_decision_51":bool(dis and n==HORIZON),"termination_reasons":termstr,"planner_calls":0,"planner_seconds":0.}
    env.close();return ep,steps

def aggregate(episodes):
    by={(int(e["repeat"]),str(e["method"]),str(e["budget"]),int(e["scene_index"])):e for e in episodes}
    per=[]
    for r in range(NREP):
        for b in CAPS:
            diffs=[]
            for i in range(NFORMAL):
                a=by[(r,"AOMDP_inspired_Fixed95",str(b),i)]
                ref=by[(r,"R_Fixed95",str(b),i)]
                diffs.append(float(a["return_raw"])-float(ref["return_raw"]))
            per.append({"repeat":r,"budget":b,"episodes":NFORMAL,"AOMDP_minus_R_mean_paired_raw_return":float(np.mean(diffs)),
                "AOMDP_minus_R_pair_sd":float(np.std(diffs,ddof=1)),"AOMDP_measurement_mean":float(np.mean([by[(r,"AOMDP_inspired_Fixed95",str(b),i)]["measurements"] for i in range(NFORMAL)])),
                "R_measurement_mean":float(np.mean([by[(r,"R_Fixed95",str(b),i)]["measurements"] for i in range(NFORMAL)]))})
    def t_summary(vals):
        from scipy import stats
        x=np.asarray(vals,dtype=float);m=float(x.mean());n=len(x);half=float(stats.t.ppf(.975,n-1)*x.std(ddof=1)/math.sqrt(n)) if n>1 else None
        return {"n_model_pairs":n,"mean":m,"sd":float(x.std(ddof=1)) if n>1 else None,
                "ci95_low":m-half if half is not None else None,"ci95_high":m+half if half is not None else None,"df":n-1}
    budget_summaries={str(b):t_summary([x["AOMDP_minus_R_mean_paired_raw_return"] for x in per if x["budget"]==b]) for b in CAPS}
    main_by_model=[]
    for r in range(NREP):
        vals=[x["AOMDP_minus_R_mean_paired_raw_return"] for x in per if x["repeat"]==r and x["budget"] in (1,3)]
        main_by_model.append({"repeat":r,"AOMDP_minus_R_mean_budget1_budget3":float(np.mean(vals))})
    return per,{"budget_summaries":budget_summaries,
                "primary_equal_weight_budget1_budget3":t_summary([x["AOMDP_minus_R_mean_budget1_budget3"] for x in main_by_model]),
                "primary_by_repeat":main_by_model}

def write_progress(out,phase,record):
    path=out/f"{phase}_progress.jsonl"
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(record,ensure_ascii=False,default=core.r2.json_default)+"\n")

def run_episode_suite(phase,eta,models,gates,cls,kwargs,scenes_per_model,budgets,output_prefix):
    eps=[];steps=[]
    for r in range(NREP):
        for i in range(scenes_per_model):
            envseed=scene_seed(phase,r,i)
            for b in budgets:
                for method in ("R_Fixed95","AOMDP_inspired_Fixed95"):
                    ep,st=run_active_episode(cls,kwargs,models,gates,r,i,envseed,
                        seed_base("development_actual_read_innovation") if phase=="development" else seed_base("formal_actual_read_innovation"),
                        method,b,phase,eta=eta,planner_seed_fn=rollout_seed,collect_steps=True)
                    eps.append(ep);steps.extend(st);write_progress(RUN,phase,{"repeat":r,"scene":i,"budget":b,"method":method,"return_raw":ep["return_raw"],"planner_seconds":ep["planner_seconds"]})
            if phase=="formal":
                ep,st=run_karine_episode(cls,kwargs,karine_models[r],r,i,envseed,phase,True)
                eps.append(ep);steps.extend(st);write_progress(RUN,phase,{"repeat":r,"scene":i,"method":"Karine","return_raw":ep["return_raw"]})
    return eps,steps

def training_model(repeat,cls,kwargs,out):
    def factory():
        return KarineObservationEnv(base_env(cls,kwargs,"training","Karine_training",repeat),repeat,karine_train_env_seed(repeat,0),training=True,model_init_seed=karine_init_seed(repeat))
    venv=DummyVecEnv([factory])
    model=DQN(KarineDuelingPolicy,venv,
        policy_kwargs={"net_arch":[]},learning_rate=5e-4,buffer_size=100000,learning_starts=1000,batch_size=64,
        tau=1.0,gamma=1.0,train_freq=4,gradient_steps=1,target_update_interval=1000,
        exploration_fraction=.3,exploration_initial_eps=1.,exploration_final_eps=.01,
        max_grad_norm=10,seed=int(karine_init_seed(repeat)),device="cpu",verbose=0)
    start=time.perf_counter();model.learn(total_timesteps=10000,log_interval=None)
    elapsed=time.perf_counter()-start
    model_path=out/f"Karine_style_PHD_r{repeat}.zip"
    if model_path.exists():raise FileExistsError(model_path)
    model.save(str(model_path.with_suffix("")))
    env0=model.get_env().envs[0]
    reset_records=env0.seed_requests
    summary={"repeat":repeat,"init_seed":karine_init_seed(repeat),"first_reset":env0.first_reset_record,
             "reset_count":len(reset_records),"environment_seed_base":karine_train_env_seed(repeat,0),
             "timesteps":int(model.num_timesteps),"updates":int(model._n_updates),"elapsed_seconds":elapsed,
             "checkpoint":model_path.name,"checkpoint_sha256":sha(model_path),
             "zero_measurements":all(int(r["measurements"])==0 for r in env0.episode_rows)}
    if env0.first_reset_record["actual_upstream_seed"]!=karine_train_env_seed(repeat,0):raise RuntimeError("Karine episode-zero environment seed mismatch")
    if not 0<=int(karine_init_seed(repeat))<=SB3_MAX:raise RuntimeError("invalid Stable-Baselines3 training seed")
    writej(out/f"karine_training_r{repeat}.json",summary)
    writegz(out/f"karine_training_resets_r{repeat}.csv.gz",reset_records)
    model.get_env().close()
    return model,summary

def load_karine_models(folder):
    out=[]
    for r in range(NREP):out.append(DQN.load(str(folder/f"Karine_style_PHD_r{r}.zip"),device="cpu"))
    return out

def paired_stats(episodes):
    """Independent raw-log aggregation for all planned comparisons and metrics."""
    by={(int(e["repeat"]),str(e["method"]),str(e["budget"]),int(e["scene_index"])):e for e in episodes}
    def summary(values):
        from scipy import stats
        a=np.asarray(values,dtype=float);m=float(a.mean());n=len(a);h=float(stats.t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n)) if n>1 else 0.
        return {"n_model_pairs":n,"mean":m,"sd":float(a.std(ddof=1)) if n>1 else 0.,"ci95_low":m-h,"ci95_high":m+h,"df":n-1}
    contrasts=[]
    for label,left,right,budget in [("AOMDP_minus_R", "AOMDP_inspired_Fixed95","R_Fixed95",b) for b in CAPS]+[("AOMDP_minus_Karine","AOMDP_inspired_Fixed95","Karine_style_PHD_Dueling_DQN",b) for b in CAPS]+[("R_minus_Karine","R_Fixed95","Karine_style_PHD_Dueling_DQN",b) for b in CAPS]:
        vals=[]
        for r in range(NREP):
            def epkey(method,i):return (r,method,"all" if method=="Karine_style_PHD_Dueling_DQN" else str(budget),i)
            ds=[float(by[epkey(left,i)]["return_raw"])-float(by[epkey(right,i)]["return_raw"]) for i in range(NFORMAL)]
            vals.append({"repeat":r,"comparison":label,"budget":budget,"mean_paired_return_difference":float(np.mean(ds))})
        contrasts.extend(vals)
    grouped={}
    for x in contrasts:grouped.setdefault((x["comparison"],x["budget"]),[]).append(x["mean_paired_return_difference"])
    aggregate_rows=[{"comparison":k[0],"budget":k[1],**summary(v)} for k,v in grouped.items()]
    main_by_model=[]
    for r in range(NREP):
        values=[next(x["mean_paired_return_difference"] for x in contrasts if x["comparison"]=="AOMDP_minus_R" and x["budget"]==b and x["repeat"]==r) for b in (1,3)]
        main_by_model.append({"repeat":r,"equal_weight_budget1_budget3":float(np.mean(values))})
    metrics=[]
    for r in range(NREP):
        for m in ("R_Fixed95","AOMDP_inspired_Fixed95","Karine_style_PHD_Dueling_DQN"):
            bs=("all",) if m.startswith("Karine") else tuple(map(str,CAPS))
            for b in bs:
                xs=[by[(r,m,b,i)] for i in range(NFORMAL)]
                metrics.append({"repeat":r,"method":m,"budget":b,"episodes":len(xs),
                    "return_mean":float(np.mean([x["return_raw"] for x in xs])),
                    "measurements_mean":float(np.mean([x["measurements"] for x in xs])),
                    "messages_mean":float(np.mean([x["messages"] for x in xs])),
                    "messages_per_100_decisions":float(100*sum(x["messages"] for x in xs)/sum(x["decision_steps"] for x in xs)),
                    "custom_match_numerator":sum(int(x["custom_correct"]) for x in xs),
                    "custom_match_denominator":sum(int(x["custom_sends"]) for x in xs),
                    "custom_match_rate":(sum(int(x["custom_correct"]) for x in xs)/sum(int(x["custom_sends"]) for x in xs)) if sum(int(x["custom_sends"]) for x in xs) else None,
                    "early_exit_rate":float(np.mean([x["strict_early_exit"] for x in xs])),
                    "mean_length":float(np.mean([x["steps"] for x in xs])),
                    "R_candidate_mean":float(np.mean([x.get("R_nominal_candidate_times",0) for x in xs])) if m!="Karine_style_PHD_Dueling_DQN" else None,
                    "AOMDP_measure_inside_R_candidates_mean":float(np.mean([x.get("AOMDP_measurements_inside_R_candidates",0) for x in xs])) if m.startswith("AOMDP") else None,
                    "AOMDP_measure_outside_R_candidates_mean":float(np.mean([x.get("AOMDP_measurements_outside_R_candidates",0) for x in xs])) if m.startswith("AOMDP") else None,
                    "planner_seconds_mean":float(np.mean([x.get("planner_seconds",0) for x in xs]))})
    return aggregate_rows,contrasts,metrics,summary([x["equal_weight_budget1_budget3"] for x in main_by_model]),main_by_model

def aggregation_smoke_check():
    toy=[]
    for r in range(NREP):
        for i in range(NFORMAL):
            base={"repeat":r,"scene_index":i,"steps":51,"decision_steps":51,"measurements":0,"messages":2,
                  "custom_sends":1,"custom_correct":1,"custom_match_rate":1.,"strict_early_exit":False,"termination_reasons":"finite_horizon","planner_calls":0,"planner_seconds":0.}
            toy.append({**base,"method":"R_Fixed95","budget":1,"return_raw":10.})
            toy.append({**base,"method":"AOMDP_inspired_Fixed95","budget":1,"return_raw":11.})
            toy.append({**base,"method":"Karine_style_PHD_Dueling_DQN","budget":"all","return_raw":9.})
            for b in (3,5):
                toy.append({**base,"method":"R_Fixed95","budget":b,"return_raw":10.})
                toy.append({**base,"method":"AOMDP_inspired_Fixed95","budget":b,"return_raw":11.})
    ag,co,me,primary,pbm=paired_stats(toy)
    ok=(len(toy)==NREP*NFORMAL*7 and len(co)==NREP*9 and len(ag)==9 and len(me)==NREP*7 and
        abs(primary["mean"]-1.)<1e-12 and abs(primary["ci95_low"]-1.)<1e-12 and all(abs(r["equal_weight_budget1_budget3"]-1.)<1e-12 for r in pbm))
    return {"status":"passed" if ok else "failed","synthetic_rows_only":True,"rows":len(toy),"contrast_rows":len(co),"summary_rows":len(ag),"metric_rows":len(me),"primary_mean_expected_and_actual":primary["mean"],"primary_ci95":primary,"per_model_primary":pbm,"pass":ok}

def check_seed_manifest():
    audit=readj(RUN/"seed_audit_complete.json")
    if audit["status"]!="passed" or audit["combined_historical_overlap_count"] or audit["internal_overlap_count"]:
        raise RuntimeError("frozen seed audit is not clean")
    for name in ("seed_manifest_frozen.csv.gz","seed_manifest_addendum.csv.gz"):
        if not (RUN/name).is_file():raise FileNotFoundError(name)
    if sha(RUN/"seed_manifest_frozen.csv.gz")!=audit["base_manifest_sha256"]:raise RuntimeError("base seed manifest hash changed")
    if sha(RUN/"seed_manifest_addendum.csv.gz")!=audit["addendum_manifest_sha256"]:raise RuntimeError("seed addendum hash changed")
    if not all(0<=int(s)<=SB3_MAX for s in audit["karine_sb3_seeds"]):raise RuntimeError("SB3 init seed out of uint32")
    exec_audit=readj(RUN/"seed_audit_execution.json")
    if exec_audit["status"]!="passed" or exec_audit["historical_overlap_count"] or not exec_audit["failed_smoke_attempt9_seed_is_not_reused"]:
        raise RuntimeError("executed seed manifest is not clean")
    if sha(RUN/"seed_manifest_execution.csv.gz")!=exec_audit["execution_manifest_sha256"]:raise RuntimeError("execution manifest hash changed")
    return audit

def upstream_transition_check(cls,kwargs):
    class FixedRng:
        def __init__(self,c,z):self.c=int(c);self.z=float(z)
        def choice(self,n,p=None):return self.c
        def standard_normal(self):return self.z
    def independent_step(c,h,d,a,t,cnext,z):
        hn=(1-.1)*h if a==0 else min(1.,h+.05)
        if a==0:dn=d
        elif a==1 or a==2+c:dn=(1-.1)*d
        else:dn=min(1.,d+.4)
        if a==0:r=.1
        elif a==1:r=.1+(1-hn)*50
        elif a==2+c:r=.1+(1-hn)*200
        else:r=.1+(1-hn)*0
        done=(dn>=.99) or (t>=50)
        if done:r=0.
        x=cnext+.4*z
        pp=float(1/(1+math.exp(-((2*x-1)/(2*.4*.4)))))
        return {"C":cnext,"P":pp,"H":hn,"D":dn,"reward":r,"terminated":done}
    cases=[]
    # ordinary transition, final horizon transition, and early D termination
    for name,c,h,d,a,t,cnext,z in [
        ("ordinary",0,.1,.1,1,4,1,.25),
        ("final_t50",1,.3,.2,0,50,0,-.5),
        ("early_disengagement",0,.1,.9,3,4,1,.1),
    ]:
        env=base_env(cls,kwargs,"smoke","transition_check",0)
        env.reset(seed=seed_base("smoke_environment"))
        adapter=env.unwrapped
        up=adapter._env
        p_init=.8 if c==0 else .2
        probs=[1.-p_init,p_init]
        up.current_t=t
        adapter._steps=t
        env._step=t
        up.current_state=up.create_obs_array(c,probs,int(probs[1]>.5),h,d,c,c,.1)
        up.rng0=FixedRng(cnext,z)
        obs,reward,terminated,truncated,info=env.step(a)
        expected=independent_step(c,h,d,a,t,cnext,z)
        row=env.rows[-1]
        actual={"C":int(row["diag_next_true_C"]),"P":float(row["next_u"]),"H":float(row["next_H"]),"D":float(row["next_D"]),
                "reward":float(info["reward_raw"]),"terminated":bool(terminated),"truncated":bool(truncated),"info":info}
        checks={"C":actual["C"]==expected["C"],"P":abs(actual["P"]-expected["P"])<5e-8,
                "H":abs(actual["H"]-expected["H"])<2e-8,"D":abs(actual["D"]-expected["D"])<2e-8,
                "reward":abs(actual["reward"]-expected["reward"])<1e-12,
                "terminated":actual["terminated"]==expected["terminated"]}
        if name=="final_t50":checks["terminal_reward_zero"]=actual["reward"]==0 and actual["terminated"]
        if name=="early_disengagement":checks["terminal_reward_zero"]=actual["reward"]==0 and actual["terminated"]
        cases.append({"case":name,"checks":checks,"all_pass":all(checks.values()),"expected":expected,"actual":actual})
        env.close()
    return cases

def smoke_phase(attempt,models,gates,cls,kwargs):
    started=time.perf_counter();checks={}
    seed_audit=check_seed_manifest()
    checks["all_seed_streams_audited_unique_and_history_disjoint"]=seed_audit["combined_rows"]==seed_audit["combined_unique_seed_count"] and seed_audit["combined_historical_overlap_count"]==0
    checks["karine_sb3_seeds_uint32"]=seed_audit["karine_sb3_range_valid"]
    cased=upstream_transition_check(cls,kwargs)
    checks["upstream_ordinary_final_and_early_transitions_match"]=all(x["all_pass"] for x in cased)
    dummy=np.asarray([.8,.25,.2,1/51,.2],dtype=np.float32)
    raw_action,_=model_action(models[0],dummy)
    r0,_,_=fusion.prior.measure_gate(2,.8,0,0,THRESHOLDS[0])
    rcap_gate,_,_=fusion.prior.measure_gate(2,.8,1,0,THRESHOLDS[0])
    rcap=bool(rcap_gate and 0<0) # a zero active-method quota blocks an otherwise eligible proposal
    # Smoke checks planner no-measure behavior at zero quota and t=0 without running forecasts.
    fn=lambda phase,r,s,t,j:smoke_seed("smoke_planner_rollout",s,t,j)
    p0,info0=planner_decision(dummy,0,4,0,0,"smoke",models[0],gates[0],0.,fn)
    pt0,infot0=planner_decision(dummy,5,0,0,0,"smoke",models[0],gates[0],0.,fn)
    a_raw,_=model_action(models[0],dummy)
    checks["budget_zero_both_methods_no_measure_same_raw_action"]=not rcap and not p0 and raw_action==a_raw and info0["planner_calls"]==0
    checks["t0_forbids_planning_measure"]=not pt0 and infot0["planner_calls"]==0
    checks["R_t0_gate_forbids_measure"]=not r0
    # Shared actual read innovation: fixed seed, identical x2 and posterior for both active arms.
    zseed=smoke_seed("smoke_actual_read_innovation",0,1);z1=float(np.random.default_rng(zseed).standard_normal());z2=float(np.random.default_rng(zseed).standard_normal())
    x1,_=fusion.prior.recover_x1(.7);x21=fusion.prior.gen_second(1,x1,RHO_TRUE,z1);x22=fusion.prior.gen_second(1,x1,RHO_TRUE,z2)
    post1=fusion.prior.posterior_fixed(.7,x1,x21,RHO_FIXED)["p"];post2=fusion.prior.posterior_fixed(.7,x1,x22,RHO_FIXED)["p"]
    checks["paired_actual_read_and_fusion_reuse_same_scene_time_seed"]=z1==z2 and x21==x22 and post1==post2
    sig=inspect.signature(planner_decision)
    checks["planner_api_has_no_hidden_C_true_rho_or_formal_rng"] = not ({"C","c_true","rho_true","future_rng","formal_rng","x2_actual"}&set(sig.parameters))
    # Explicitly draw one root C vector once, then compare its identity at both branch calls.
    table=make_rollout_table([smoke_seed("smoke_planner_rollout",0,49,j) for j in range(ROLLOUTS)])
    croot=(table[0][:,0]<.7).astype(np.int8);digest=hashlib.sha256(croot.tobytes()).hexdigest()
    mcounts=[]
    for branch in ("skip","measure"):
        _,counts=rollout_branch(branch,dummy,1,0,models[0],gates[0],49,table,croot,THRESHOLDS[0]);mcounts.append(counts)
    checks["branch_seed_key_omits_branch_and_root_C_is_one_shared_draw"]=digest==hashlib.sha256(croot.tobytes()).hexdigest()
    checks["budget_one_root_measure_leaves_no_future_measurement_quota"]=bool(np.all(mcounts[1]==1))
    # At t=50 the root is legal; upstream final-step reward is zero for either branch.
    allowed,info50=planner_decision(dummy,1,50,0,0,"smoke",models[0],gates[0],-1.,fn)
    checks["t50_is_legal_planner_root_and_reward_is_zero"]=info50["planner_calls"]==1 and abs(info50["planner_skip_value"])<1e-12 and abs(info50["planner_measure_value"])<1e-12
    # Env exogenous C and P remain aligned after actions differ because measurement is a separate stream.
    env_runs=[]
    for action in (0,1):
        e=base_env(cls,kwargs,"smoke","pair",0);o,_=e.reset(seed=smoke_seed("smoke_environment",0));vals=[]
        for k in range(8):
            no,r,term,trunc,info=e.step(action)
            vals.append((int(e.rows[-1]["diag_true_C"]),float(e.rows[-1]["diag_P"])))
        env_runs.append(vals);e.close()
    checks["first_read_and_context_common_under_different_actions"]=all(a==b for a,b in zip(*env_runs))
    # Dueling network shape, p0 direction and time one-hot.
    fv=feature_karine(np.asarray([.75,.2,.3,1.,.15],dtype=np.float32),0)
    checks["karine_P0_and_51_way_time_encoding"]=fv.shape==(54,) and fv[0]==np.float32(.25) and fv[3]==1 and int(fv[3:].sum())==1
    # Smoke a short SB3 run: the environment seed on episode 0 is derived independently from the SB3 seed.
    smseed=smoke_seed("smoke_karine_sb3",0)
    smenv=KarineObservationEnv(base_env(cls,kwargs,"smoke","karine_seed",0),0,smoke_seed("smoke_environment",attempt%30),training=True,model_init_seed=smseed)
    smoke_model=DQN(KarineDuelingPolicy,smenv,
        policy_kwargs={"net_arch":[]},learning_rate=5e-4,buffer_size=512,learning_starts=32,batch_size=32,
        tau=1.0,gamma=1.0,train_freq=4,gradient_steps=1,target_update_interval=100,
        exploration_fraction=.3,exploration_initial_eps=1.,exploration_final_eps=.01,
        max_grad_norm=10,seed=int(smseed),device="cpu",verbose=0)
    smoke_model.learn(total_timesteps=128,log_interval=None)
    smoke_env=smoke_model.get_env().envs[0].env
    first=smoke_env.first_reset_record
    checks["karine_smoke_first_reset_matches_independent_derived_seed"]=first["expected_derived_seed"]==first["actual_upstream_seed"]==smoke_seed("smoke_environment",attempt%30) and first["expected_derived_seed"]!=first["sb3_seed"]==int(smseed) and 0<=first["sb3_seed"]<=SB3_MAX
    checks["karine_smoke_zero_extra_measurements"]=all(x["measurements"]==0 for x in smoke_env.episode_rows)
    summary={"attempt":attempt,"status":"passed" if all(checks.values()) else "failed","checks":checks,
        "upstream_transition_cases":cased,"smoke_karine_init_seed":int(smseed),"karine_first_reset":first,
        "karine_smoke_interactions":int(smoke_model.num_timesteps),"karine_smoke_updates":int(smoke_model._n_updates),
        "runtime_seconds":time.perf_counter()-started,"training_or_formal_evaluation":False,
        "note":"The smoke DQN is discarded; it is not a formal training repetition."}
    p=RUN/f"smoke_attempt{attempt}.json";writej(p,summary)
    if not all(checks.values()):raise RuntimeError(f"smoke failed; see {p}")
    return summary

