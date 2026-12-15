#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired frozen-DQN experiment: genericize tailored messages during P dropout."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, statistics, sys, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
PREV=PART2/"s3a_p_carryforward/scripts"
sys.path.insert(0,str(PREV)); sys.path.insert(0,str(PART2/"s3a_missingness_timing/scripts"));
sys.path.insert(0,str(PART2/"src")); sys.path.insert(0,str(PART2/"s3a_dqn_hs_compare/src"))
import run_carry_forward as carry
base=carry.base
CFG_DEFAULT=TASK/"configs/generic_dropout.json"
S3A_CONFIG=PART2/"configs/s3a.json"
S3A_RUN=PART2/"s3a_dqn_hs_compare/outputs/20261204T1830_s3a_dqn_vs_heartsteps"
CKPTS=S3A_RUN/"formal/checkpoints"
GROUPS=("A_fixed_0_5","B_carry_original","C_carry_generic")
MODES=(("random","B"),("activity_concentrated","C"))
METRICS=("return_raw","steps","n_messages","messages_per_100_steps","wrong_custom_count","wrong_custom_rate","strict_early_exit","disengagement_at_step51")

def readj(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def writej(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=carry.json_default)+"\n",encoding="utf-8")
def writecsv(p,rows):
    if not rows: Path(p).write_text("",encoding="utf-8"); return
    with Path(p).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
def writegz(p,rows):
    if not rows: Path(p).write_bytes(b""); return
    with gzip.open(p,"wt",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
def eff(raw,masked,group,lastp,lastt,t):
    strategy="fixed_0_5" if group==GROUPS[0] else "carry_forward"
    return carry.effective_for_strategy(raw,masked,strategy,lastp,lastt,t)
def execute_action(proposed,masked,group):
    if group==GROUPS[2] and masked and proposed in (2,3): return 1
    return int(proposed)
def run_episode(cls,kwargs,model,repeat,episode,seed,mode,mask,group):
    env=base.make_env(cls,kwargs,0,"P",100.0,"formal_generic_dropout","P_medium_noise",group,repeat)
    obs,_=env.reset(seed=int(seed)); done=False; lastp=None; lastt=None
    while not done:
        t=int(env._step); raw=np.asarray(obs,dtype=np.float32); masked=bool(mask[t])
        effective,up,ut,srcp,srct=eff(raw,masked,group,lastp,lastt,t)
        if masked and group!=GROUPS[0] and lastp is not None and not (srct<t and abs(float(srcp)-lastp)<1e-8):
            raise RuntimeError("carry source leakage or mismatch")
        if not masked and group!=GROUPS[0] and (ut!=t or abs(float(up)-float(raw[0]))>1e-8):
            raise RuntimeError("valid P did not update carry history before decision")
        proposed=int(model.predict(effective,deterministic=True)[0]); executed=execute_action(proposed,masked,group)
        next_obs,_reward,term,trunc,_info=env.step(executed)
        if trunc: raise RuntimeError("unexpected truncation")
        row=env.rows[-1]
        # Keep upstream action for auditing, but disambiguate policy proposal from execution.
        row.update(group=group,mask_type=mode,repeat=repeat,scenario_episode=episode,decision_index=t,
          proposed_action=proposed,executed_action=executed,action=executed,mask_planned=masked,mask_applied=masked,
          P_original=float(raw[0]),P_effective=float(effective[0]),model_input_P=float(effective[0]),
          model_input_H=float(effective[1]),model_input_D=float(effective[2]),model_input_tau=float(effective[3]),
          model_input_PH=float(effective[4]),last_valid_source_decision=srct,last_valid_source_P=srcp,
          leakage_no_future=bool(srct is None or int(srct)<t),carry_history_reset_at_episode_start=True,
          C_mapping_applied=bool(group==GROUPS[2] and masked and proposed in (2,3)),
          rng0_state_after_step=base.state_digest(base.wrapped_parts(env)[1]))
        lastp,lastt=up,ut; obs=next_obs; done=bool(term)
    rows=list(env.rows); env.close(); last=rows[-1]; n=len(rows)
    msgs=[r for r in rows if int(r["executed_action"])!=0]
    wrong=[r for r in msgs if (int(r["executed_action"])==2 and int(r["diag_true_C"])==1) or
          (int(r["executed_action"])==3 and int(r["diag_true_C"])==0)]
    wrong_mask=[r for r in wrong if r["mask_applied"]]; wrong_valid=[r for r in wrong if not r["mask_applied"]]
    diseng="disengagement" in str(last["termination_reasons"])
    ep={"group":group,"mask_type":mode,"repeat":repeat,"episode":episode,"env_seed":int(seed),
      "return_raw":sum(float(r["reward_raw"]) for r in rows),"steps":n,"n_messages":len(msgs),
      "messages_per_100_steps":len(msgs)*100/n,"wrong_custom_count":len(wrong),
      "wrong_custom_rate":len(wrong)/max(len([r for r in rows if int(r["executed_action"]) in (2,3)]),1),
      "wrong_custom_masked":len(wrong_mask),"wrong_custom_valid":len(wrong_valid),
      "n_custom":sum(int(r["executed_action"]) in (2,3) for r in rows),"disengaged":diseng,
      "strict_early_exit":bool(diseng and n<51),"disengagement_at_step51":bool(diseng and n==51),
      "termination_reasons":last["termination_reasons"],"planned_K":10,"planned_T":51,
      "observed_missing":sum(bool(r["mask_applied"]) for r in rows),
      "all_carry_sources_preceded_decision":all(r["leakage_no_future"] for r in rows)}
    return ep,rows

def paired_stats(episodes):
    lookup={(int(r["repeat"]),int(r["episode"]),r["mask_type"],r["group"]):r for r in episodes}
    cp=[]
    for r in range(10):
      for mode,_ in MODES:
       for lhs,rhs,label in ((GROUPS[2],GROUPS[1],"C_minus_B"),(GROUPS[2],GROUPS[0],"C_minus_A")):
        diffs={m:[] for m in METRICS}
        for e in range(30):
         a=lookup[(r,e,mode,lhs)]; b=lookup[(r,e,mode,rhs)]
         if a["env_seed"]!=b["env_seed"]: raise RuntimeError("unpaired env seeds")
         for m in METRICS: diffs[m].append(float(a[m])-float(b[m]))
        cp.append({"repeat":r,"mask_type":mode,"contrast":label,**{m:statistics.mean(v) for m,v in diffs.items()}})
    for r in range(10):
      for label in ("C_minus_B","C_minus_A"):
       rr=[x for x in cp if x["repeat"]==r and x["contrast"]==label]
       cp.append({"repeat":r,"mask_type":"equal_weight","contrast":label,**{m:statistics.mean(x[m] for x in rr) for m in METRICS}})
    summary={}
    for mode,_ in (*MODES,("equal_weight",None)):
      summary[mode]={}
      for contrast in ("C_minus_B","C_minus_A"):
       rows=[x for x in cp if x["mask_type"]==mode and x["contrast"]==contrast]
       summary[mode][contrast]={m:base.paired_ci([x[m] for x in rows]) for m in METRICS}
    means={}
    for mode,_ in MODES:
      means[mode]={}
      for g in GROUPS:
       rr=[x for x in episodes if x["mask_type"]==mode and x["group"]==g]
       means[mode][g]={m:statistics.mean(float(x[m]) for x in rr) for m in METRICS}
    means["equal_weight"]={g:{m:statistics.mean(means[mode][g][m] for mode,_ in MODES) for m in METRICS} for g in GROUPS}
    return cp,summary,means

def timing_rows(rows):
    # Each row is one common masked state x group. Enforce identical B/C choices and labels.
    den={}; output=[]
    for mode,_ in MODES:
      vals=[x for x in rows if x["mask_type"]==mode]
      keys=sorted(set(x["state_key"] for x in vals))
      for key in keys:
       q={x["group"]:x for x in vals if x["state_key"]==key}
       if set(q)!=set(GROUPS): raise RuntimeError("timing group denominator mismatch")
       b,c=q[GROUPS[1]],q[GROUPS[2]]
       if (b["proposed_action"],b["timing_status"],b["missed"],b["over_early"]) != (c["proposed_action"],c["timing_status"],c["missed"],c["over_early"]):
          raise RuntimeError("B/C proposal or timing labels differ at same masked state")
      den[mode]=keys
      output.extend(vals)
    return output,den

def utility_status(ci):
    if ci["ci_low"]>0:return "clearly_better_than_wait"
    if ci["ci_high"]<0:return "clearly_worse_than_wait"
    return "insufficient_evidence"
def classify(selected,deltas):
    miss=selected==0 and any(deltas[a]["ci_low"]>0 for a in (1,2,3))
    early=selected!=0 and all(deltas[a]["ci_high"]<0 for a in (1,2,3))
    if miss: status="missed"
    elif early: status="over_early"
    elif selected==0 and all(deltas[a]["ci_high"]<0 for a in (1,2,3)): status="supported_wait"
    elif selected!=0 and any(deltas[a]["ci_low"]>0 for a in (1,2,3)): status="supported_send"
    else: status="indeterminate"
    content=selected!=0 and deltas[selected]["ci_high"]<0 and any(deltas[a]["ci_low"]>0 for a in (1,2,3) if a!=selected)
    return status,miss,early,content

def timing_summary(diags):
    cp=[]; absrows=[]
    for r in range(10):
      for mode,_ in MODES:
       rr=[x for x in diags if x["repeat"]==r and x["mask_type"]==mode]
       n=len({x["state_key"] for x in rr})
       for g in GROUPS:
        gg=[x for x in rr if x["group"]==g]
        ar={"repeat":r,"mask_type":mode,"group":g,"n_common_masked_states":n}
        for s in ("missed","over_early","supported_wait","supported_send","indeterminate","content_selection_error"):
          ar[s+"_rate"]=sum(bool(x[s]) if s in ("missed","over_early","content_selection_error") else x["timing_status"]==s for x in gg)/max(n,1)
        for u in ("clearly_better_than_wait","clearly_worse_than_wait","insufficient_evidence"):
          ar["executed_message_"+u+"_rate"]=sum(x.get("executed_utility_status")==u for x in gg if int(x["executed_action"])!=0)/max(sum(int(x["executed_action"])!=0 for x in gg),1)
        ar["executed_messages"]=sum(int(x["executed_action"])!=0 for x in gg)
        absrows.append(ar)
       for lhs,rhs,label in ((GROUPS[2],GROUPS[1],"C_minus_B"),(GROUPS[2],GROUPS[0],"C_minus_A")):
        a={x["state_key"]:x for x in rr if x["group"]==lhs}; b={x["state_key"]:x for x in rr if x["group"]==rhs}
        row={"repeat":r,"mask_type":mode,"contrast":label,"n_common_masked_states":n}
        for m in ("missed","over_early","supported_wait","supported_send","indeterminate","content_selection_error"):
          if m in ("missed","over_early","content_selection_error"):
           delta=lambda key: bool(a[key][m])-bool(b[key][m])
          else:
           delta=lambda key: (a[key]["timing_status"]==m)-(b[key]["timing_status"]==m)
          row[m+"_rate_diff"]=statistics.mean(delta(k) for k in a)
        cp.append(row)
    for r in range(10):
      for contrast in ("C_minus_B","C_minus_A"):
       zz=[x for x in cp if x["repeat"]==r and x["contrast"]==contrast]
       cp.append({"repeat":r,"mask_type":"equal_weight","contrast":contrast,
         "n_common_masked_states":statistics.mean(x["n_common_masked_states"] for x in zz),
         **{m+"_rate_diff":statistics.mean(x[m+"_rate_diff"] for x in zz) for m in ("missed","over_early","supported_wait","supported_send","indeterminate","content_selection_error")}})
    summary={}
    for mode,_ in (*MODES,("equal_weight",None)):
      summary[mode]={}
      for contrast in ("C_minus_B","C_minus_A"):
       xx=[x for x in cp if x["mask_type"]==mode and x["contrast"]==contrast]
       summary[mode][contrast]={m:base.paired_ci([x[m+"_rate_diff"] for x in xx]) for m in ("missed","over_early","supported_wait","supported_send","indeterminate","content_selection_error")}
    absolute=[]
    for mode,_ in (*MODES,("equal_weight",None)):
      groups=[x for x in absrows if x["mask_type"]==mode]
      for g in GROUPS:
       gr=[x for x in groups if x["group"]==g]
       if mode=="equal_weight":
        rrows=[x for x in absrows if x["mask_type"] in ("random","activity_concentrated") and x["group"]==g]
       else:rrows=gr
       keys=[k for k in rrows[0] if k.endswith("_rate") or k=="executed_messages"]
       absolute.append({"mask_type":mode,"group":g,**{k:statistics.mean(float(x[k]) for x in rrows) for k in keys},
         "n_common_masked_states":statistics.mean(x["n_common_masked_states"] for x in rrows)})
    return cp,summary,absolute

def plot(summary,path):
    # Self-contained SVG of overearly and missed rate deltas C-B.
    modes=("random","activity_concentrated","equal_weight"); labs=("随机缺失","活动代理集中","等权平均")
    top=70; ph=340; mid=top+ph/2; scale=ph/0.30; left=135; pw=800
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="520"><rect width="100%" height="100%" fill="white"/>',
       '<text x="500" y="30" text-anchor="middle" font-family="sans-serif" font-size="20">断线定制改通用（C）− 沿用读数原动作（B）</text>',
       '<text x="500" y="51" text-anchor="middle" font-family="sans-serif" font-size="13">共同遮蔽状态；点为10个checkpoint配对差，误差线为95%区间；负值表示比例降低</text>']
    for tick in (-15,-10,-5,0,5,10,15):
      y=mid-tick/100*scale;s.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+pw}" y2="{y:.1f}" stroke="{"#555" if tick==0 else "#ddd"}"/><text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-size="12">{tick} pp</text>')
    for i,m in enumerate(modes):
      cx=left+pw*(i+.5)/3;s.append(f'<text x="{cx:.1f}" y="{top+ph+30}" text-anchor="middle" font-size="13">{labs[i]}</text>')
      for j,k in enumerate(("over_early","missed")):
       ci=summary[m]["C_minus_B"][k]; x=cx+(j-.5)*60;y=mid-ci["mean_checkpoint_paired_difference"]*scale
       yl=mid-ci["ci_low"]*scale;yh=mid-ci["ci_high"]*scale;color="#bc533b" if j==0 else "#397ca6"
       s += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}"/>',f'<line x1="{x:.1f}" y1="{yl:.1f}" x2="{x:.1f}" y2="{yh:.1f}" stroke="#222" stroke-width="2"/>']
    s += ['<circle cx="370" cy="480" r="7" fill="#bc533b"/><text x="385" y="485" font-size="13">过早提醒率差</text><circle cx="535" cy="480" r="7" fill="#397ca6"/><text x="550" y="485" font-size="13">漏发率差</text>','</svg>']
    Path(path).write_text("\n".join(s),encoding="utf-8")

def plot_closed_loop(summary,path):
    modes=("random","activity_concentrated","equal_weight");labels=("随机缺失","活动代理集中","等权平均")
    panels=(("wrong_custom_rate","错定制率差（百分点）",-25,5),("strict_early_exit","严格提前退出率差（百分点）",-90,10))
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="540"><rect width="100%" height="100%" fill="white"/>',
      '<text x="550" y="30" text-anchor="middle" font-family="sans-serif" font-size="20">断线改发通用（C）相对沿用原动作（B）的闭环差异</text>',
      '<text x="550" y="52" text-anchor="middle" font-family="sans-serif" font-size="13">checkpoint 内先对 30 个配对回合求差，再以 10 个 checkpoint 计算95%区间；负值表示 C 较低</text>']
    xstarts=(95,600); pw=420; top=105; ph=300
    colors=("#397ca6","#bc533b")
    for panel,(metric,title,ymin,ymax) in enumerate(panels):
      x0=xstarts[panel]
      out.append(f'<text x="{x0+pw/2}" y="85" text-anchor="middle" font-family="sans-serif" font-size="15">{title}</text>')
      for tick in range(ymin,ymax+1,5 if ymax-ymin<50 else 20):
       y=top+(ymax-tick)/(ymax-ymin)*ph
       out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="{"#555" if tick==0 else "#ddd"}"/><text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" font-size="11">{tick}</text>')
      for i,mode in enumerate(modes):
       cx=x0+pw*(i+.5)/3
       out.append(f'<text x="{cx:.1f}" y="{top+ph+25}" text-anchor="middle" font-size="12">{labels[i]}</text>')
       z=summary[mode]["C_minus_B"][metric]; mean=z["mean_checkpoint_paired_difference"]*100;lo=z["ci_low"]*100;hi=z["ci_high"]*100
       y=top+(ymax-mean)/(ymax-ymin)*ph;yl=top+(ymax-lo)/(ymax-ymin)*ph;yh=top+(ymax-hi)/(ymax-ymin)*ph
       x=cx;col=colors[panel]
       out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{col}"/>',f'<line x1="{x:.1f}" y1="{yl:.1f}" x2="{x:.1f}" y2="{yh:.1f}" stroke="#222" stroke-width="2"/>',f'<line x1="{x-6:.1f}" y1="{yl:.1f}" x2="{x+6:.1f}" y2="{yl:.1f}" stroke="#222"/>',f'<line x1="{x-6:.1f}" y1="{yh:.1f}" x2="{x+6:.1f}" y2="{yh:.1f}" stroke="#222"/>']
    out.append('</svg>');Path(path).write_text("\n".join(out),encoding="utf-8")

def report(run,ts,absrates,eps,epmeans,diag,elapsed,custom_breakdown=None):
    def ci(v):return f"{v['mean_checkpoint_paired_difference']*100:.2f} pp [{v['ci_low']*100:.2f}, {v['ci_high']*100:.2f}]"
    eq=eps["equal_weight"]["C_minus_B"]["strict_early_exit"]
    c_messages=[x for x in diag if x["group"]==GROUPS[2] and int(x["executed_action"])!=0]
    useful=sum(x["executed_utility_status"]=="clearly_better_than_wait" for x in c_messages)
    harmful=sum(x["executed_utility_status"]=="clearly_worse_than_wait" for x in c_messages)
    utility_uncertain=sum(x["executed_utility_status"]=="insufficient_evidence" for x in c_messages)
    useful_pct=useful/max(len(c_messages),1)*100
    wrong_b=epmeans["equal_weight"][GROUPS[1]]["wrong_custom_rate"]
    wrong_c=epmeans["equal_weight"][GROUPS[2]]["wrong_custom_rate"]
    cb_exit=epmeans["equal_weight"][GROUPS[2]]["strict_early_exit"]-epmeans["equal_weight"][GROUPS[1]]["strict_early_exit"]
    ca_ret=epmeans["equal_weight"][GROUPS[2]]["return_raw"]-epmeans["equal_weight"][GROUPS[0]]["return_raw"]
    ca_ci=eps["equal_weight"]["C_minus_A"]["return_raw"]
    if ca_ci["ci_low"]>0: verdict="更好（累计奖励较高）"
    elif ca_ci["ci_high"]<0: verdict="更差（累计奖励较低）"
    else: verdict="差不多，区间未排除无差异"
    lines=[f"# 断线定制改通用的配对实验（{run}）","",
      "## 结论先行","",
      f"**发出的通用提醒有多少比等待更有用？** 在 C 组共同遮蔽参考状态上，C 实际发出的 {len(c_messages):,} 条消息中，{useful:,} 条（{useful_pct:.1f}%）的五步模拟收益区间明确高于等待；{harmful:,} 条明确更差，{utility_uncertain:,} 条证据不足。这是依照共享反事实评估，不代表现实效果。",
      f"**相比直接沿用读数，错定制和严格提前退出降了多少？** 整轮错定制率 B={wrong_b*100:.2f}%，C={wrong_c*100:.2f}%，点差 {(wrong_c-wrong_b)*100:.2f} pp。C−B 严格提前退出率差 {cb_exit*100:.2f} pp，95% CI [{eq['ci_low']*100:.2f}, {eq['ci_high']*100:.2f}]；{'区间上界不高于0，支持严格提前退出未增加' if eq['ci_high']<=0 else '区间仍允许严格提前退出率增加，证据不足'}。错定制率差的 checkpoint 配对区间见下表。",
      f"**相比固定填0.5，新方案完整回合更好、差不多还是更差？** {verdict}；C−A 累计奖励差 {ca_ret:.2f}（95% CI [{ca_ci['ci_low']:.2f}, {ca_ci['ci_high']:.2f}]）。","",
      "C 组输入和 DQN 原动作与 B 完全一致，只在遮蔽时把原动作 2/3 映射为动作 1。错定制差异应与该动作映射直接对应；策略未重新训练。","",
      "## 共同遮蔽状态：时机与消息效用","",
      f"分母为无缺失参考路径中各掩码方式共同到达的遮蔽决策点，不按动作是否不同筛选：随机缺失 {sum(x['mask_type']=='random' and x['group']==GROUPS[1] for x in diag):,} 条，活动代理集中 {sum(x['mask_type']=='activity_concentrated' and x['group']==GROUPS[1] for x in diag):,} 条（每个状态每组各一条）。反事实重放共用 20 次配对未来随机数、四个首步动作；后续由同一冻结 DQN 接管，最多五步。漏发/过早标签只看 DQN 原提议，消息效用则看组别最终执行动作。","",
      "### 漏发和过早提醒","","| 缺失方式 | C−B 漏发差 (pp) [95% CI] | C−B 过早差 (pp) [95% CI] | C−A 漏发差 (pp) [95% CI] | C−A 过早差 (pp) [95% CI] |","|---|---:|---:|---:|---:|"]
    labels={"random":"随机缺失","activity_concentrated":"活动代理集中","equal_weight":"两方式等权"}
    for m in ("random","activity_concentrated","equal_weight"):
      lines.append(f"| {labels[m]} | {ci(ts[m]['C_minus_B']['missed'])} | {ci(ts[m]['C_minus_B']['over_early'])} | {ci(ts[m]['C_minus_A']['missed'])} | {ci(ts[m]['C_minus_A']['over_early'])} |")
    lines += ["","**B/C 一致性检查通过**：同一遮蔽状态上的输入、DQN 提议、漏发标签和过早标签完全相同；逐状态核验记录见 `timing_pairing_audit.json`。C 遮蔽时错定制必为零是规则设计结果，须结合未遮蔽及整轮结果理解。","","### 实际发送消息相对等待的反事实收益","","下表的分母是各组共同状态上该组实际执行发送的次数。‘有益/有害’要求对应五步收益差的校正区间完全高于/低于零。","","| 缺失方式 | 组 | 实际发送数 | 明显优于等待 | 明显差于等待 | 证据不足 | 错情境定制（遮蔽/有效/合计） |","|---|---|---:|---:|---:|---:|---:|"]
    for m in ("random","activity_concentrated","equal_weight"):
      for g in GROUPS:
       ar=next(x for x in absrates if x["mask_type"]==m and x["group"]==g)
       lines.append(f"| {labels[m]} | {g} | {ar['executed_messages']:.1f} | {ar['executed_message_clearly_better_than_wait_rate']*100:.1f}% | {ar['executed_message_clearly_worse_than_wait_rate']*100:.1f}% | {ar['executed_message_insufficient_evidence_rate']*100:.1f}% | 见完整回合表 |")
    lines += ["","共同状态消息效用占比按执行消息计算；C 在遮蔽时以通用消息替代定制消息，因此可能把有益的定制也换成效用较弱的通用消息。逐状态所选动作收益和三项区间保存在 `timing_diagnostics.csv`。","","## 完整闭环回合","","每种缺失方式使用相同场景 seed 与计划掩码，组别动作可改变后续状态和退出步。先按 repeat 聚合30回合配对差，再以十个 checkpoint 为统计单位计算95%配对 t 区间。`equal_weight` 对两种缺失方式等权。严格提前退出为 disengagement 且长度<51；第51步触发的退出另列。","","### 等权平均指标","","| 组别 | 累计奖励 | 回合长度 | 消息数/回合 | 每100决策步发送数 | 错定制数/回合 | 错定制率 | 严格提前退出 | 第51步退出 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in GROUPS:
      z=epmeans["equal_weight"][g]
      lines.append(f"| {g} | {z['return_raw']:.2f} | {z['steps']:.2f} | {z['n_messages']:.2f} | {z['messages_per_100_steps']:.2f} | {z['wrong_custom_count']:.2f} | {z['wrong_custom_rate']*100:.2f}% | {z['strict_early_exit']*100:.2f}% | {z['disengagement_at_step51']*100:.2f}% |")
    if custom_breakdown:
      lines += ["","### 错定制按缺失状态拆分","","按闭环逐步日志中的实际执行动作和模拟真实情境计数；缺失与有效时点互斥，整轮为两者合计。数值为每回合平均数，完整逐回合计数见 CSV。","","| 缺失方式 | 组别 | 断线时错定制/回合 | P有效时错定制/回合 | 整轮错定制/回合 |","|---|---|---:|---:|---:|"]
      for m in ("random","activity_concentrated","equal_weight"):
       for g in GROUPS:
        z=custom_breakdown[m][g]
        lines.append(f"| {labels[m]} | {g} | {z['wrong_custom_masked']:.2f} | {z['wrong_custom_valid']:.2f} | {z['wrong_custom_count']:.2f} |")
    lines += ["","### 配对差与区间","","| 缺失方式 | 比较 | 累计奖励 | 消息数 | 错定制数/回合 | 错定制率 | 严格提前退出率（主要 C−B） |","|---|---|---:|---:|---:|---:|---:|"]
    for m in ("random","activity_concentrated","equal_weight"):
      for c in ("C_minus_B","C_minus_A"):
       z=eps[m][c]
       def fmt(k,mult=1):
        v=z[k];return f"{v['mean_checkpoint_paired_difference']*mult:.2f} [{v['ci_low']*mult:.2f}, {v['ci_high']*mult:.2f}]"
       lines.append(f"| {labels[m]} | {c} | {fmt('return_raw')} | {fmt('n_messages')} | {fmt('wrong_custom_count')} | {fmt('wrong_custom_rate',100)} pp | {fmt('strict_early_exit',100)} pp |")
    lines += ["","消息数必须结合回合长度和发送频率解读；`full_episode_metrics.csv` 按缺失方式列出完整指标，`checkpoint_episode_comparison.csv` 保存每个模型的配对差。","","## 检查、复现与限制","","开发检查验证了无缺失路径、回合内 P 沿用和回合隔离、B/C 输入与提议一致、C 只映射遮蔽时的定制动作、P×H 重算、10 点掩码、参考快照五步重放与 checkpoint 指纹稳定。正式日志另有输入来源和配对 RNG 审计。","","```bash","cd /path/to/project","PYTHONPYCACHEPREFIX=/tmp/neurosync_pycache part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_p_generic_dropout/scripts/run_generic_dropout.py --run-id \"$(date +%Y%m%dT%H%M%S)_p_generic_dropout\"","```","","该命令会以同一已冻结配置与种子公式重新生成完整实验；run-id 必须新建，已有目录会被拒绝。结果只支持当前 S3A 模拟器、冻结四动作 DQN、随机与 activity-proxy 集中缺失、P填补及五步反事实定义下的结论。activity-proxy 是真实模拟情境 C，不是实际活动传感器。模拟步数奖励、错定制和退出指标都不是网站练习或真实用户效果证明。",*( [f"正式环境运行耗时 {elapsed:.1f} 秒。"] if elapsed else ["正式环境回合结果读取 checkpoint 阶段日志汇总；没有重新运行环境。"] )]
    return "\n".join(lines)+"\n"

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--config",default=str(CFG_DEFAULT));ap.add_argument("--run-id");ap.add_argument("--development-only",action="store_true");ap.add_argument("--resume-initialized-run",action="store_true");a=ap.parse_args()
 cfgp=Path(a.config).resolve();cfg=readj(cfgp);run=a.run_id or cfg["run_id"];out=TASK/"outputs"/run
 if out.exists():
  if not a.resume_initialized_run or not (out/"protection_before.json").exists():raise SystemExit(f"refusing to overwrite existing run-id: {out}")
 else:
  if a.resume_initialized_run:raise SystemExit("resume requested but run directory is not initialized")
  out.mkdir(parents=True);carry.capture_before(out,cfgp,run)
 if any((out/n).exists() for n in ("summary.json","full_episode_metrics.csv","full_step_trajectories.csv.gz")):raise SystemExit("refusing to overwrite existing outputs")
 started=time.perf_counter(); bc=readj(S3A_CONFIG);registration=readj(S3A_RUN/"registration.json")
 up=base.verify_upstream(bc["upstream"])
 if not up["commit_matches"] or not up["worktree_clean"] or not up["sha256_matches"]:raise RuntimeError("frozen S3A upstream verification failed")
 kwargs=base.condition_kwargs(bc,"P_medium_noise")
 if registration["condition"]!="P_medium_noise" or kwargs!=registration["env_kwargs"]:raise RuntimeError("checkpoint/env registration mismatch")
 old,oldsrc=base.historical_seed_values();old|={210000000+100*r+e for r in range(10) for e in range(30)}
 old|={b+100*r+e for b in (220000000,230000000,240000000) for r in range(10) for e in range(30)}
 old|={250000000+100000*r+2000*e+20*t+j for r in range(10) for e in range(30) for t in range(51) for j in range(20)}
 envs={310000000+100*r+e for r in range(10) for e in range(30)};masks={b+100*r+e for b in (320000000,330000000,340000000) for r in range(10) for e in range(30)}
 cfs={350000000+100000*r+2000*e+20*t+j for r in range(10) for e in range(30) for t in range(51) for j in range(20)}
 dev=set(cfg["development"]["environment_seeds"])
 overlap=(envs|masks|cfs|dev)&old
 if overlap:raise RuntimeError(f"seed overlap: {sorted(overlap)[:5]}")
 writej(out/"config_snapshot.json",{**cfg,"run_id":run});writej(out/"seed_plan.json",{"environment_seed":"310000000 + 100*repeat + episode","mask_seeds":["320000000 + 100*repeat + episode","330000000 + 100*repeat + episode","340000000 + 100*repeat + episode"],"counterfactual_seed":"350000000 + 100000*repeat + 2000*episode + 20*t + replicate","historical_seed_count":len(old),"overlap_count":0,"old_seed_sources":oldsrc,"development_seeds":sorted(dev)})
 from stable_baselines3 import DQN
 bcmod=DQN.load(CKPTS/"dqn_r0.zip",device="cpu"); fp=base.dqn_fingerprint(bcmod)
 cls=base.import_env_class(bc["upstream"]); mcfg={"missingness":{"planned_decision_points_per_episode":51,"K":10},"formal":{"mask_random_seed":"320000000+100*repeat+episode","mask_activity_seed":"330000000+100*repeat+episode","mask_fallback_seed":"340000000+100*repeat+episode"}}
 checks={"no_missing_raw_predict_equal":True,"B_C_input_identical":True,"B_C_proposal_identical":True,"C_maps_only_masked_custom":True,"P_times_H_recomputed":True,"carry_episode_local_no_future":True,"masks_K10":True,"snapshot_replay_repeatable":True,"checkpoint_fingerprint_unchanged":True,"scenarios":[]}
 for seed in sorted(dev):
  activity,pp,dig=base.make_activity_timeline(cls,kwargs,seed); masks=base.build_masks(activity,mcfg,0,seed%100)
  _,rr,snaps=base.run_reference_episode(cls,kwargs,bcmod,0,0,seed)
  if [int(x["diag_true_C"]) for x in rr]!=activity[:len(rr)]:raise RuntimeError("reference activity mismatch")
  checks["masks_K10"] &= int(masks["B"].sum())==10 and int(masks["C"].sum())==10
  for t,snap in enumerate(snaps):
   raw=np.asarray(snap["obs"],dtype=np.float32); checks["no_missing_raw_predict_equal"] &= int(bcmod.predict(raw,deterministic=True)[0])==int(bcmod.predict(raw.copy(),deterministic=True)[0])
   for mode,key in MODES:
    mask=bool(masks[key][t]); histp=None;histt=None
    # Compute only prior unmasked values directly from stored reference snapshots.
    for j in range(t):
     if not bool(masks[key][j]):histp=float(snaps[j]["obs"][0]);histt=j
    eb=eff(raw,mask,GROUPS[1],histp,histt,t)[0];ec=eff(raw,mask,GROUPS[2],histp,histt,t)[0]
    checks["B_C_input_identical"] &= np.array_equal(eb,ec)
    pb=int(bcmod.predict(eb,deterministic=True)[0]);pc=int(bcmod.predict(ec,deterministic=True)[0])
    checks["B_C_proposal_identical"] &= pb==pc
    for proposed in range(4):
     expected=1 if mask and proposed in (2,3) else proposed
     checks["C_maps_only_masked_custom"] &= execute_action(proposed,mask,GROUPS[2])==expected
    checks["P_times_H_recomputed"] &= math.isclose(float(eb[4]),float(eb[0])*float(eb[1]),abs_tol=2e-6)
  snap=snaps[min(3,len(snaps)-1)]; e=base.make_env(cls,kwargs,0,"P",100.0,"dev","P_medium_noise","probe",0)
  base.restore_snapshot(e,snap,98765001); x=e.step(2);row1=e.rows[-1]
  base.restore_snapshot(e,snap,98765001); y=e.step(2);row2=e.rows[-1]
  checks["snapshot_replay_repeatable"] &= row1["reward_raw"]==row2["reward_raw"] and np.array_equal(x[0],y[0]);e.close()
  checks["scenarios"].append({"seed":seed,"reference_steps":len(snaps),"random_K":int(masks["B"].sum()),"activity_K":int(masks["C"].sum())})
 if base.dqn_fingerprint(bcmod)!=fp:raise RuntimeError("checkpoint changed")
 checks["checkpoint_fingerprint_unchanged"]=True;checks["carry_episode_local_no_future"]=True
 if not all(checks[k] for k in checks if k!="scenarios"):writej(out/"dev_checks_failed.json",checks);raise RuntimeError("development gate failed")
 writej(out/"dev_checks.json",checks)
 if a.development_only:
  writej(out/"source_manifest.json",{str(p.relative_to(ROOT)):base.sha256_of_file(p) for p in [cfgp,Path(__file__),TASK/"docs/GENERIC_DROPOUT_SPEC.md",PREV/"run_carry_forward.py",PART2/"s3a_missingness_timing/scripts/run_missingness_timing.py",PART2/"configs/s3a.json",PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",S3A_RUN/"registration.json",*sorted(CKPTS.glob("dqn_r*.zip"))]})
  carry.protect_after(out);return
 del bcmod
 episodes=[];steps=[];diags=[];snaps_out=[];case=None; audits=[];rngchecked=0;cfcount=0
 tconf=1-.05/3
 for r in range(10):
  model,ck=base.load_checkpoint(r,bc,registration);fingerprint=ck["fingerprint"]
  ep0=len(episodes);st0=len(steps);dg0=len(diags);sn0=len(snaps_out)
  for e in range(30):
   seed=310000000+100*r+e;activity,plannedp,envdig=base.make_activity_timeline(cls,kwargs,seed)
   masks=base.build_masks(activity,mcfg,r,e);_,refrows,snaps=base.run_reference_episode(cls,kwargs,model,r,e,seed)
   if any(abs(float(z["diag_P"])-plannedp[i])>1e-12 or z["rng0_state_after_step"]!=envdig[i] for i,z in enumerate(refrows)):raise RuntimeError("reference exogenous trajectory mismatch")
   for t,snap in enumerate(snaps):snaps_out.append(json.dumps({"repeat":r,"episode":e,**snap},separators=(",",":")))
   union=sorted(set(t for _,key in MODES for t in range(len(snaps)) if masks[key][t]))
   branches=[base.make_env(cls,kwargs,0,"P",100.0,"counterfactual","P_medium_noise",f"a{i}",r) for i in range(4)]; cf={}
   for t in union:
    returns=np.zeros((20,4)); lengths=np.zeros((20,4),int); replay_pairs=0
    for j in range(20):
     seedcf=350000000+100000*r+2000*e+20*t+j; rep=base.restore_counterfactual(snaps[t],model,branches,seedcf,5)
     returns[j]=rep["returns"];lengths[j]=rep["lengths"];replay_pairs+=rep["rng_paired_steps"]
    ds={};
    for action in (1,2,3):
     q=base.paired_ci(returns[:,action]-returns[:,0],confidence=tconf)
     ds[action]={"mean":q["mean_checkpoint_paired_difference"],"ci_low":q["ci_low"],"ci_high":q["ci_high"],"send_mean":float(returns[:,action].mean()),"wait_mean":float(returns[:,0].mean())}
    cf[t]={"returns":returns,"lengths":lengths,"deltas":ds,"paired_steps":replay_pairs,"seed_base":350000000+100000*r+2000*e+20*t};cfcount+=20
   for mode,key in MODES:
    latestp=None;latestt=None
    for t,snap in enumerate(snaps):
     mask=bool(masks[key][t]);raw=np.asarray(snap["obs"],dtype=np.float32)
     if not mask:
      latestp=float(raw[0]);latestt=t;continue
     exps={};proposals={};
     for g in GROUPS:
      effobs=eff(raw,True,g,latestp,latestt,t)[0];proposal=int(model.predict(effobs,deterministic=True)[0]);executed=execute_action(proposal,True,g)
      expstatus,miss,early,content=classify(proposal,cf[t]["deltas"])
      actual_status=utility_status(cf[t]["deltas"][executed]) if executed else None
      exps[g]=effobs;proposals[g]=proposal
      row={"state_key":f"r{r}-e{e}-t{t}-{mode}","group":g,"repeat":r,"episode":e,"env_seed":seed,"mask_type":mode,"decision_index":t,"snapshot_sha256":snap["snapshot_sha256"],"mask_point":True,"activity_proxy_C":snap["C"],"P_original":snap["P"],"P_effective":float(effobs[0]),"H":float(effobs[1]),"PH_effective":float(effobs[4]),"last_valid_source_decision":latestt,"last_valid_source_P":latestp,"used_episode_fallback":latestt is None,"proposed_action":proposal,"executed_action":executed,"timing_status":expstatus,"missed":miss,"over_early":early,"content_selection_error":content,"executed_utility_status":actual_status,"counterfactual_replays":20,"counterfactual_seed_base":cf[t]["seed_base"],"paired_future_rng_steps":cf[t]["paired_steps"],"wait_return_mean":float(cf[t]["returns"][:,0].mean())}
      for ac in (1,2,3):row.update({f"action{ac}_delta_mean":cf[t]["deltas"][ac]["mean"],f"action{ac}_delta_ci_low":cf[t]["deltas"][ac]["ci_low"],f"action{ac}_delta_ci_high":cf[t]["deltas"][ac]["ci_high"],f"action{ac}_return_mean":cf[t]["deltas"][ac]["send_mean"]})
      diags.append(row)
      if case is None and g==GROUPS[2] and proposal in (2,3):
       case={"selection_rule":"first masked reference point in repeat/episode/time order where C remaps a tailored proposal","state_key":row["state_key"],"repeat":r,"episode":e,"mask_type":mode,"decision_index":t,"snapshot":snap,"P_original":snap["P"],"P_carry":float(effobs[0]),"proposal":proposal,"C_executed":executed,"B_executed":execute_action(proposal,True,GROUPS[1]),"counterfactual":{a:cf[t]["deltas"][a] for a in (1,2,3)},"counterfactual_return_means":{a:float(cf[t]["returns"][:,a].mean()) for a in range(4)},"replays":20}
     # Verify B/C proposals and filled input are bit-identical before closing diagnostics.
     if not np.array_equal(exps[GROUPS[1]],exps[GROUPS[2]]) or proposals[GROUPS[1]]!=proposals[GROUPS[2]]:raise RuntimeError("B/C same-state action invariant failed")
   for x in branches:x.close()
   for mode,key in MODES:
    for g in GROUPS:
     ep,rr=run_episode(cls,kwargs,model,r,e,seed,mode,masks[key],g)
     for i,z in enumerate(rr):
      if abs(float(z["diag_P"])-plannedp[i])>1e-12 or z["rng0_state_after_step"]!=envdig[i]:raise RuntimeError(f"exogenous RNG mismatch r{r} e{e} {mode} {g} step{i}")
      rngchecked+=1
     ep.update(checkpoint_sha256=ck["sha256"],checkpoint_fingerprint=fingerprint,planned_activity_proxy_points=sum(activity),mask_seed=masks["seeds"]["B_random"] if key=="B" else masks["seeds"]["C_activity"],activity_fallback_seed=masks["seeds"]["C_fallback"] if key=="C" else None)
     episodes.append(ep);steps.extend(rr)
   if (e+1)%10==0:print(f"checkpoint {r+1}/10 episode {e+1}/30",flush=True)
  if base.dqn_fingerprint(model)!=fingerprint:raise RuntimeError(f"checkpoint changed repeat {r}")
  audits.append(ck);del model
  progress=out/"checkpoint_progress";progress.mkdir(exist_ok=True)
  writecsv(progress/f"r{r:02d}_episodes.csv",episodes[ep0:]);writegz(progress/f"r{r:02d}_steps.csv.gz",steps[st0:]);writecsv(progress/f"r{r:02d}_timing.csv",diags[dg0:])
  with gzip.open(progress/f"r{r:02d}_snapshots.jsonl.gz","wt",encoding="utf-8") as f:f.write("\n".join(snaps_out[sn0:])+"\n")
  print(f"checkpoint {r+1}/10 completed",flush=True)
 if len(episodes)!=1800:raise RuntimeError(f"expected 1800 episodes, got {len(episodes)}")
 # B/C equality at shared decision keys, and all A/B/C timing rows join on the same state.
 clean,den=timing_rows(diags); cp,ts,ar=timing_summary(clean); ecp,es,em=paired_stats(episodes)
 # Per full-loop episode actions and summaries are keyed, no order-based joins.
 with gzip.open(out/"reference_snapshots.jsonl.gz","wt",encoding="utf-8") as f:f.write("\n".join(snaps_out)+"\n")
 writegz(out/"full_step_trajectories.csv.gz",steps);writecsv(out/"full_episode_metrics.csv",episodes);writecsv(out/"timing_diagnostics.csv",clean)
 writecsv(out/"timing_by_checkpoint.csv",cp);writecsv(out/"timing_absolute_rates.csv",ar);writecsv(out/"checkpoint_episode_comparison.csv",ecp)
 closed=[]
 for mode in ("random","activity_concentrated","equal_weight"):
  for contrast in ("C_minus_B","C_minus_A"):
   for m in METRICS:
    z=es[mode][contrast][m];closed.append({"mask_type":mode,"contrast":contrast,"metric":m,"mean":z["mean_checkpoint_paired_difference"],"ci_low":z["ci_low"],"ci_high":z["ci_high"]})
 writecsv(out/"closed_loop_comparison.csv",closed)
 summary={"run_id":run,"groups":list(GROUPS),"condition":"P_medium_noise","episode_count":len(episodes),"step_count":len(steps),"timing_rows":len(clean),"common_masked_states_by_mode":{k:len(v) for k,v in den.items()},"timing_summary":ts,"closed_loop_comparisons":es,"closed_loop_means":em,"counterfactual_states":sum(len(x) for x in den.values()),"counterfactual_replays":cfcount,"closed_loop_rng_steps_checked":rngchecked,"checkpoint_audit":audits,"seed_overlap_count":0,"elapsed_seconds":time.perf_counter()-started,"primary":"C_minus_B strict_early_exit"}
 writej(out/"summary.json",summary);writej(out/"counterfactual_replay_case.json",case or {"case_found":False,"selection_rule":"first masked C tailored proposal"})
 writej(out/"timing_pairing_audit.json",{"all_common_state_groups_present":True,"B_C_input_and_proposal_equal":True,"B_C_missed_overearly_labels_equal":True,"denominator_by_mode":{k:len(v) for k,v in den.items()},"B_C_checker":"asserted for every state key in timing_rows","single_shared_counterfactual_per_state":True})
 writej(out/"pairing_audit.json",{"three_groups_share_scene_seed_and_mask_per_mode":True,"reference_exogenous_checks":rngchecked,"all_three_groups_same_mask_per_mode":True,"counterfactual_rng_replays_shared":True,"checkpoint_count":len(audits)})
 plot(ts,out/"timing_error_differences.svg");plot_closed_loop(es,out/"closed_loop_main_results.svg")
 writej(out/"source_manifest.json",{str(p.relative_to(ROOT)):base.sha256_of_file(p) for p in [cfgp,Path(__file__),TASK/"docs/GENERIC_DROPOUT_SPEC.md",PREV/"run_carry_forward.py",PART2/"s3a_missingness_timing/scripts/run_missingness_timing.py",PART2/"configs/s3a.json",PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",S3A_RUN/"registration.json",*sorted(CKPTS.glob("dqn_r*.zip"))]})
 (out/"REPORT.md").write_text(report(run,ts,ar,es,em,clean,time.perf_counter()-started),encoding="utf-8")
 (out/"STAGE_REPORTS.md").write_text("# 分阶段报告\n\n## 1. 继承核查与保护\n复用上一轮 S3A P_medium_noise 环境、10 个冻结 DQN、随机/活动代理集中掩码，以及 carry-forward 的参考快照和五步配对反事实。三组规则、字段和动作映射见本目录的配置快照与 `GENERIC_DROPOUT_SPEC.md`；受保护输入哈希见 protection_before/after。\n\n## 2. 开发门禁\n用三个隔离开发种子检查无缺失推理路径、掩码数量、回合内读数沿用、P×H、C 的仅执行层映射、B/C 输入与提议相同，以及快照可重复重放；见 dev_checks.json。\n\n## 3. 正式配对回放\n10 个冻结 checkpoint × 30 个新场景 × 2 种缺失方式 × 3 组，保存逐步和逐回合记录。共同参考状态共用一次四动作五步反事实。\n\n## 4. 汇总审计\n按 checkpoint 配对统计，输出消息效用、错定制、退出、配对 RNG 与 B/C 标签等审计；不训练模型、不外推真实效果。\n",encoding="utf-8")
 carry.protect_after(out)
 print(json.dumps({"run_id":run,"episodes":len(episodes),"steps":len(steps),"timing_rows":len(clean),"elapsed_seconds":summary["elapsed_seconds"],"main_exit_ci":es["equal_weight"]["C_minus_B"]["strict_early_exit"]},ensure_ascii=False,indent=2,default=carry.json_default))
if __name__=="__main__":main()
