#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Continue the NFUV experiment from a frozen development-threshold artifact."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,math,platform,sys,time,re
from pathlib import Path
import numpy as np
from scipy import stats
HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
sys.path.insert(0,str(TASK/'scripts'))
import run_nfuv_full_episode as core
from s1_stepcount.upstream import import_env_class,verify_upstream,sha256_of_file

PRIOR=TASK/'outputs/20261213T0450_nfuv_full_episode'
NREP=5; NEP=100; GROUPS=('N','F','U','V')

def writej(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=core.r2.json_default)+'\n',encoding='utf-8')

def formal_seed_audit(out,rows):
    selected=[x for x in rows if x.get('split')=='formal_test']
    vals=[int(x['seed']) for x in selected]
    pat=re.compile(rb'(?<!\d)\d{9,10}(?!\d)');skip={'.git','.venv','venv','__pycache__','.pytest_cache','node_modules','.next','dist','build','s2_env'}
    hist=set();sources=[];unread=[]
    for p in ROOT.rglob('*'):
        if not p.is_file() or TASK in p.parents or any(q in skip for q in p.parts):continue
        if p.suffix.lower() not in {'.json','.csv','.jsonl','.md','.py','.yaml','.yml','.txt'}:continue
        try:
            if p.stat().st_size>5_000_000:continue
            hits={int(x) for x in pat.findall(p.read_bytes())}
            if hits:hist.update(hits);sources.append(str(p.relative_to(ROOT)))
        except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
    # All old task manifests are history except the failed attempt's reservation-only manifest.
    reservation=PRIOR/'seed_manifest.csv'
    for p in TASK.rglob('*seed*.csv'):
        if not p.is_file() or p.parent==PRIOR or p.parent==core.DESIGN:continue
        try:
            with p.open(newline='',encoding='utf-8') as f:
                for x in csv.DictReader(f):
                    try:hist.add(int(x['seed']))
                    except (KeyError,ValueError):pass
        except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
    overlap=sorted(set(vals)&hist)
    result={'status':'passed' if len(vals)==51500 and len(set(vals))==len(vals) and not overlap and not unread else 'failed',
      'formal_seed_count':len(vals),'formal_unique':len(set(vals)),'history_distinct_count':len(hist),'history_source_files':len(set(sources)),
      'overlap':overlap,'unreadable':unread,'excluded_reservation_manifest':str(reservation.relative_to(ROOT)),
      'exclusion_reason':'failed first attempt completed smoke/development but errored before launching formal episode 0; its manifest reserved, but no formal_test seed was consumed; formal subset alone is audited here'}
    writej(out/'formal_seed_recheck.json',result)
    if result['status']!='passed':raise RuntimeError(f'formal seed recheck failed: {result}')
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='20261213T0515_nfuv_formal_retry1');args=ap.parse_args()
    out=TASK/'outputs'/args.run_id
    if out.exists():raise FileExistsError(f'refuse to overwrite existing run directory {out}')
    out.mkdir(parents=True,exist_ok=False);t0=time.perf_counter()
    try:
        original_checks=core.readj(PRIOR/'smoke_checks.json');frozen=core.readj(PRIOR/'thresholds_frozen.json')
        if original_checks.get('status')!='passed' or frozen.get('status')!='frozen_before_formal_test':raise RuntimeError('prior smoke or frozen development threshold artifact is invalid')
        if frozen.get('formal_data_used') is not False:raise RuntimeError('threshold artifact indicates formal data access')
        original_hashes={name:core.sha(PRIOR/name) for name in ('thresholds_frozen.json','development_threshold_candidates.csv','development_steps.csv.gz','seed_manifest.csv','smoke_checks.json')}
        seeds=core.target_seed_rows();audit=formal_seed_audit(out,seeds)
        core.capture_protection(out)
        cfg=core.readj(PRIOR/'frozen_config.json');cfg['run_id']=args.run_id;cfg['status']='formal_test_resumed_with_frozen_development_thresholds'
        cfg['resumption']={'source_run':PRIOR.name,'reason':'first attempt failed on split label before formal episode 0; smoke and development completed and were retained','development_rerun':False}
        cfg['V_score']['notation']='score(o)'
        writej(out/'frozen_config.json',cfg);writej(out/'seed_history_audit.json',audit);writej(out/'reused_smoke_checks.json',original_checks)
        # Copy immutable dev provenance into this run so the final handoff is self-contained.
        for name in ('thresholds_frozen.json','development_threshold_candidates.csv','development_steps.csv.gz'):
            (out/name).write_bytes((PRIOR/name).read_bytes())
        core.writecsv(out/'seed_manifest.csv',seeds)
        s3=core.readj(core.S3);kwargs=core.condition_kwargs(s3,'P_medium_noise')
        upstream=verify_upstream(s3['upstream'])
        if not (upstream.get('commit_matches') and upstream.get('worktree_clean') and upstream.get('sha256_matches')):raise RuntimeError(f'upstream mismatch: {upstream}')
        cls=import_env_class(s3['upstream']);ckmeta,models=core.prior.checkpoint_manifest()
        if len(models)!=5:raise RuntimeError('expected five frozen checkpoints')
        writej(out/'checkpoint_manifest.json',{'checkpoints':ckmeta,'source_run':str(core.B_RUN.relative_to(ROOT)),'training':False})
        thresholds=frozen['thresholds'];eps=[];steps=[];per_model=[];pairrows=[]
        for rep,model in enumerate(models):
            fps=core.dqn_fingerprint(model);group_eps={g:[] for g in GROUPS};group_steps={g:[] for g in GROUPS}
            for e in range(NEP):
                envseed=core.seed_for(seeds,'formal_test','environment_episode',rep,e)
                rb=core.seed_for(seeds,'formal_test','actual_extra_read_noise',rep,e,t=0)
                hb=core.seed_for(seeds,'formal_test','V_hypothetical_read_stream',rep,e,t=0)
                for g in GROUPS:
                    threshold=thresholds.get(f'{rep}:{g}',{}).get('threshold')
                    ep,rr=core.run_episode(cls,kwargs,model,rep,e,envseed,rb,hb,g,threshold)
                    ep['threshold']=threshold;group_eps[g].append(ep);group_steps[g].extend(rr);eps.append(ep);steps.extend(rr)
                by={g:{int(r['decision_index']):r for r in group_steps[g] if int(r['episode'])==e} for g in GROUPS}
                common=min((len(by[g]) for g in GROUPS),default=0)
                for t in range(common):
                    signatures={(by[g][t]['diag_true_C'],by[g][t]['diag_P']) for g in GROUPS}
                    if len(signatures)!=1:raise RuntimeError(f'paired context/P mismatch rep={rep},ep={e},t={t}: {signatures}')
                for g in GROUPS:
                    gmap={int(r['decision_index']):r for r in group_steps[g] if int(r['episode'])==e}
                    for t in range(common):
                        if gmap[t]['measurement_taken']:
                            y=gmap[t]['measurement_read_y2']
                            for h in GROUPS:
                                if by[h][t]['measurement_taken'] and y!=by[h][t]['measurement_read_y2']:
                                    raise RuntimeError(f'shared actual reading mismatch rep={rep},ep={e},t={t},groups={g}/{h}')
                d={g:group_eps[g][-1] for g in GROUPS}; pr={'repeat':rep,'episode':e,'env_seed':envseed}
                for key in ('return_raw','measurements','messages','steps','strict_early_exit','customized_match_rate'):
                    for g in GROUPS:pr[f'{g}_{key}']=d[g][key]
                for g in ('F','U','V'):pr[f'{g}_threshold']=d[g]['threshold']
                for a,b in (('V','N'),('V','U'),('V','F'),('U','N'),('F','N')):
                    for metric in ('return_raw','measurements','messages'):
                        pr[f'{a}_minus_{b}_{metric}']=float(d[a][metric])-float(d[b][metric])
                pairrows.append(pr)
            if core.dqn_fingerprint(model)!=fps:raise RuntimeError(f'frozen checkpoint changed repeat={rep}')
            grow={}
            for g in GROUPS:
                rr=group_eps[g];customden=sum(int(x['customized']) for x in rr);customnum=sum(int(x['customized_correct']) for x in rr)
                grow[g]={'mean_return':float(np.mean([x['return_raw'] for x in rr])),'mean_measurements':float(np.mean([x['measurements'] for x in rr])),
                  'mean_messages':float(np.mean([x['messages'] for x in rr])),'mean_steps':float(np.mean([x['steps'] for x in rr])),
                  'strict_early_exit_rate':float(np.mean([x['strict_early_exit'] for x in rr])),'customized_correct':customnum,'customized_total':customden,
                  'customized_match_rate':customnum/customden if customden else None,
                  'correction_wrong_custom_to_correct':sum(x['correction_wrong_custom_to_correct'] for x in rr),
                  'correction_wrong_custom_to_wait':sum(x['correction_wrong_custom_to_wait'] for x in rr),
                  'correction_correct_custom_to_wrong':sum(x['correction_correct_custom_to_wrong'] for x in rr)}
            per_model.append({'repeat':rep,'checkpoint_sha256':ckmeta[rep]['sha256'],'groups':grow})
        core.writecsv(out/'formal_episodes.csv',eps);core.writegz(out/'formal_steps.csv.gz',steps);core.writecsv(out/'paired_episode_comparisons.csv',pairrows)
        cp_csv=[]
        for x in per_model:
            row={'repeat':x['repeat'],'checkpoint_sha256':x['checkpoint_sha256']}
            for g,z in x['groups'].items():
                for k,v in z.items():row[f'{g}_{k}']=v
                row[f'{g}_threshold']=thresholds.get(f"{x['repeat']}:{g}",{}).get('threshold','')
            cp_csv.append(row)
        core.writecsv(out/'checkpoint_summary.csv',cp_csv)
        contrasts={}
        for a,b in (('V','N'),('V','U'),('V','F'),('U','N'),('F','N')):
            model_diffs=[]
            for rep in range(NREP):
                rr=[x for x in pairrows if x['repeat']==rep]
                model_diffs.append({'repeat':rep,'return':float(np.mean([x[f'{a}_minus_{b}_return_raw'] for x in rr])),
                  'measurements':float(np.mean([x[f'{a}_minus_{b}_measurements'] for x in rr])),
                  'messages':float(np.mean([x[f'{a}_minus_{b}_messages'] for x in rr]))})
            contrasts[f'{a}-{b}']={'per_model':model_diffs,'return_ci95':core.ci([x['return'] for x in model_diffs]),
              'measurement_ci95':core.ci([x['measurements'] for x in model_diffs]),'message_ci95':core.ci([x['messages'] for x in model_diffs])}
        use=[x['groups']['V']['mean_measurements']-x['groups']['U']['mean_measurements'] for x in per_model]
        summary={'primary':'V-N full-episode raw cumulative S3A reward','contrasts':contrasts,'checkpoint_results':per_model,
          'V_minus_U_measurements_per_episode_by_model':use,'V_U_usage_close_threshold_per_model':.25,'V_U_all_models_within_usage_band':all(abs(x)<=.25 for x in use),
          'development_thresholds_reused_from':PRIOR.name,'formal_episode_count':len(eps),'formal_step_count':len(steps),'statistical_unit':'five frozen checkpoints; 100 paired episodes averaged within each'}
        writej(out/'summary.json',summary)
        clips={'epsilon':core.EPS,'formal_extra_reads':sum(int(x['measurements']) for x in eps),
          'prior_clip_count':sum(int(x['prior_probability_clipped']) for x in steps),'posterior_clip_count':sum(int(x['posterior_probability_clipped']) for x in steps),
          'hypothetical_clip_count':sum(int(x['hypothetical_prior_clips'])+int(x['hypothetical_posterior_clips']) for x in steps)}
        writej(out/'probability_clip_counts.json',clips)
        # Confirm the reused dev artifacts and original checkpoint files remained fixed.
        postdev={n:core.sha(PRIOR/n) for n in original_hashes}
        if postdev!=original_hashes:raise RuntimeError('reused development/smoke artifact changed while formal run executed')
        protection=core.verify_protection(out);elapsed=time.perf_counter()-t0
        runtime={'elapsed_seconds':elapsed,'python':platform.python_version(),'numpy':np.__version__,'torch':core.r2.torch.__version__,
          'runner_sha256':core.sha(HERE),'core_runner_sha256':core.sha(core.HERE),'checkpoint_sha256':[x['sha256'] for x in ckmeta],
          'upstream_verification':upstream,'training_steps':0,'model_updates':0,'thresholds_frozen_sha256':core.sha(out/'thresholds_frozen.json'),
          'reused_development_artifact_hashes':original_hashes}
        writej(out/'runtime_manifest.json',runtime)
        z=contrasts['V-N']['return_ci95'];usemean=float(np.mean(use))
        lines=['# S3A 完整回合 N/F/U/V 正式配对结果（恢复运行）','',
          f"主比较 V−N：{z['mean']:.3f}，描述性95%配对 t 区间 [{z['ci95_low']:.3f}, {z['ci95_high']:.3f}]（5个冻结模型，df=4）。",
          f"V−U 的实际加测用量差均值 {usemean:+.3f}/回合；逐模型为 {use}，预定接近范围是每个模型绝对差≤0.25；整体满足={summary['V_U_all_models_within_usage_band']}。若超范围，V−U按实际用量差解释。",'',
          '## 每个模型的回报、加测、提醒','','|模型|组|回报/回合|实际加测/回合|提醒/回合|提前退出率|回合步数|定制匹配正确/总数|阈值|','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
        for x in per_model:
            for g,zg in x['groups'].items():
                th=thresholds.get(f"{x['repeat']}:{g}",{}).get('threshold','—')
                lines.append(f"|{x['repeat']}|{g}|{zg['mean_return']:.3f}|{zg['mean_measurements']:.3f}|{zg['mean_messages']:.3f}|{zg['strict_early_exit_rate']:.3f}|{zg['mean_steps']:.2f}|{zg['customized_correct']}/{zg['customized_total']} ({zg['customized_match_rate']})|{th}|")
        lines += ['', '## 配对比较','','|比较|回报差均值 [95%区间]|加测差/回合|提醒差/回合|','|---|---:|---:|---:|']
        for k,v in contrasts.items():
            q=v['return_ci95'];lines.append(f"|{k}|{q['mean']:.3f} [{q['ci95_low']:.3f}, {q['ci95_high']:.3f}]|{v['measurement_ci95']['mean']:+.3f}|{v['message_ci95']['mean']:+.3f}|")
        lines += ['', '## Smoke、开发与失败重跑说明','',
          '重新核对的 72,104 个登记种子唯一；完整初始审计与 smoke 均通过。开发集使用 5×40 个场景、预登记阈值网格已冻结；正式阶段沿用该冻结文件，没有重做开发，也没有使用正式结果调整阈值。首次执行在正式 episode 0 前因 split 字段名映射错误而失败，保留在相邻的 `20261213T0450_nfuv_full_episode/`；无正式场景被消费。本恢复运行仅审计正式子集，排除该失败尝试的 reservation-only 清单。',
          f"V评分按 score(o) 记录，o 为完整可见观测 [P,L,H,D,τ]。EPS={core.EPS}；实际先验/后验裁剪 {clips['prior_clip_count']}/{clips['posterior_clip_count']}。保护清单 {protection['protected_file_count']} 个文件，变化 {len(protection['changed'])}、缺失 {len(protection['missing'])}；Git index 和暂存 patch 未变。耗时 {elapsed:.1f}秒。",'',
          '## 解释边界','', '结果只适用于 S3A P_medium_noise、五个冻结模型和模拟额外读数机制。每个模型内100个配对 episode 先平均，再以五个模型计算描述性区间。加测在当前模拟器中不推进时间、不扣奖励；不能据此推断真实测量或活动获益。','',
          '## 复现命令','','```bash',f"MPLCONFIGDIR=/tmp/neurosync_nfuv_mpl PYTHONPYCACHEPREFIX=/tmp/neurosync_nfuv_pyc part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/run_nfuv_formal_resume.py --run-id {args.run_id}",'```','',
          '逐回合 `formal_episodes.csv`；逐步 `formal_steps.csv.gz`；配对 `paired_episode_comparisons.csv`；逐模型 `checkpoint_summary.csv`；冻结阈值 `thresholds_frozen.json`。']
        (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        writej(out/'completion.json',{'status':'completed','formal_completed':True,'development_thresholds_frozen_before_formal':True,'reused_smoke_passed':True,'training':False,'previous_failure_preserved':True})
        print(json.dumps({'run_dir':str(out),'V_minus_N':contrasts['V-N']['return_ci95'],'V_U_use_difference':use,'elapsed_seconds':elapsed},ensure_ascii=False))
    except Exception as e:
        writej(out/'failure.json',{'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'formal_started':(out/'formal_episodes.csv').exists()})
        try:core.verify_protection(out)
        except Exception as pe:writej(out/'failure_protection_audit_error.json',{'error':str(pe)})
        raise

if __name__=='__main__':main()
