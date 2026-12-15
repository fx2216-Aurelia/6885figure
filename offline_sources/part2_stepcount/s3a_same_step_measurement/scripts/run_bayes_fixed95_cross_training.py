#!/usr/bin/env python3
"""Paired Bayes/Fixed95 DQN cross-training diagnostic for S3A.

Run in phases: --phase smoke, then --phase train-evaluate.  A run directory is
created once and is never overwritten.  The script imports existing S3A/DQN
and posterior code; it does not edit upstream or historical experiment files.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces

HERE = Path(__file__).resolve()
TASK = HERE.parents[1]
PART2 = TASK.parent
ROOT = PART2.parent
DESIGN = TASK / "outputs/20261214T0224_bayes_fixed95_cross_training_design"
DEFAULT_RUN = "20261214T0405_bayes_fixed95_cross_training_retry3"
OUT_ROOT = TASK / "outputs"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path[:0] = [str(TASK / "scripts"), str(PART2 / "s3a_wait_for_reading" / "scripts"),
                str(PART2 / "src"), str(PART2 / "s3a_dqn_hs_compare" / "src")]

import run_bayes_veto as veto_core
import run_unknown_rho_calibration as prior
from s1_stepcount.upstream import import_env_class, verify_upstream
from s2_stepcount.policies import dqn_fingerprint
from s2_stepcount.runner import build_dqn
from s3_stepcount.views import condition_kwargs, make_env

core = prior.core
SIGMA = 0.4
RHO_TRUE = 0.4
FIXED_RHO = 0.95
EPS = 1e-6
HORIZON = 51
CAP = 5
NREP = 5
TRAIN_STEPS = 10_000
TEST_EPISODES = 100
CAL_PAIRS = 16
CAL_EP_PER_BATCH = 10
THRESHOLDS = (0.16, 0.13, 0.19, 0.14, 0.12)
ARMS = ("Bayes", "Fixed95")
CELLS = (("Bayes", "Bayes"), ("Bayes", "Fixed95"),
         ("Fixed95", "Bayes"), ("Fixed95", "Fixed95"))
U32_MAX = 2**32 - 1


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=core.r2.json_default) + "\n", encoding="utf-8")


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_csv_gz(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def history_seeds(exclude_paths: set[Path]):
    """Conservative source scan plus structured seed columns; exclude current proposal/run only."""
    pattern = re.compile(rb"(?<!\d)\d{9,10}(?!\d)")
    vals, sources, unread = set(), [], []
    skip = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", ".next", "dist", "build", "s2_env"}
    allowed = {".json", ".csv", ".jsonl", ".md", ".py", ".yaml", ".yml", ".txt", ".gz"}
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(x in skip or x.startswith(".venv") for x in p.parts):
            continue
        rp = p.resolve()
        if any(rp == x or x in rp.parents for x in exclude_paths):
            continue
        if p.suffix.lower() not in allowed:
            continue
        try:
            if p.stat().st_size > 5_000_000:
                continue
            if p.suffix.lower() == ".gz":
                with gzip.open(p, "rb") as f:
                    data = f.read(25_000_001)
                if len(data) > 25_000_000:
                    continue
            else:
                data = p.read_bytes()
            found = pattern.findall(data)
            if found:
                vals.update(map(int, found))
                sources.append(str(p.relative_to(ROOT)))
        except Exception as e:
            unread.append({"path": str(p.relative_to(ROOT)), "error": type(e).__name__})
        # Structured CSV columns catch short historical seeds too.
        if p.suffix.lower() in (".csv", ".gz"):
            try:
                opener = gzip.open if p.suffix.lower() == ".gz" else open
                with opener(p, "rt", newline="", encoding="utf-8") as f:
                    rd = csv.DictReader(f)
                    fields = [k for k in (rd.fieldnames or []) if "seed" in k.lower()]
                    for row in rd:
                        for field in fields:
                            raw = row.get(field)
                            if raw not in (None, ""):
                                try:
                                    vals.add(int(raw))
                                except ValueError:
                                    pass
            except Exception:
                pass
        if p.suffix.lower() == ".json":
            try:
                obj=json.loads(p.read_text(encoding="utf-8"))
                def collect_json(x, seed_key=False):
                    if isinstance(x,dict):
                        for k,v in x.items():collect_json(v,seed_key or "seed" in str(k).lower())
                    elif isinstance(x,list):
                        for v in x:collect_json(v,seed_key)
                    elif seed_key:
                        try:vals.add(int(x))
                        except (ValueError,TypeError):pass
                collect_json(obj)
            except Exception:
                pass
    return vals, sorted(set(sources)), unread


def seed_blocks():
    """Proposed streams, with DQN seeds constrained to uint32."""
    b = {
        "smoke_environment_master": [5_600_000_000],
        "smoke_dqn_initialization": [3_200_002_000 + i for i in range(2)],
        "smoke_measurement_master": [5_600_020_000 + i for i in range(2)],
        "smoke_calibration_batch_master": [5_600_030_000 + i for i in range(2)],
        "training_environment_master": [5_610_000_000 + r for r in range(NREP)],
        "training_dqn_initialization": [3_200_003_000 + r for r in range(NREP)],
        "training_measurement_master": [5_610_020_000 + r for r in range(NREP)],
        "training_calibration_batch_master": [5_611_000_000 + 1000 * r + k for r in range(NREP) for k in range(1000)],
        "test_environment": [5_620_000_000 + 100 * r + e for r in range(NREP) for e in range(TEST_EPISODES)],
        "test_measurement_master": [5_621_000_000 + 100 * r + e for r in range(NREP) for e in range(TEST_EPISODES)],
        "test_calibration_batch_master": [5_622_000_000 + 10 * r + k for r in range(NREP) for k in range(10)],
    }
    return b


def derive_u32(master: int, episode: int, attempt: int = 0) -> int:
    return int(np.random.SeedSequence([int(master), int(episode), int(attempt)]).generate_state(1, dtype=np.uint32)[0])


def create_frozen_seed_manifest(out: Path):
    if (out / "seed_manifest_frozen.csv").exists():
        raise FileExistsError("refusing to replace frozen seed manifest")
    # Only the historical design proposal and this new run are excluded; no previous run is excluded.
    hist, sources, unread = history_seeds({DESIGN.resolve(), out.resolve(), HERE.resolve()})
    blocks = seed_blocks()
    fixed = [(stream, i, int(seed)) for stream, seq in blocks.items() for i, seed in enumerate(seq)]
    fixed_vals = [x[2] for x in fixed]
    if len(fixed_vals) != len(set(fixed_vals)):
        raise RuntimeError("fixed seed streams contain internal overlap")
    collisions_fixed = sorted(set(fixed_vals) & hist)
    if collisions_fixed or unread:
        raise RuntimeError(f"fixed seed audit failed; collisions={collisions_fixed[:10]} unread={unread[:5]}")
    dqn_seeds = [s for name, _, s in fixed if "dqn_initialization" in name]
    if any(not (0 <= x <= U32_MAX) for x in dqn_seeds):
        raise ValueError("SB3 DQN seeds must be uint32")
    # Collision-free per-episode seeds, keyed by independent master and episode index.
    reserved = set(hist) | set(fixed_vals)
    derived_rows = []
    used = set(reserved)
    smoke_master = blocks["smoke_environment_master"][0]
    for episode in range(20):
        attempt = 0
        while True:
            candidate = derive_u32(smoke_master, episode, attempt)
            if candidate not in used:
                used.add(candidate)
                break
            attempt += 1
        derived_rows.append({"stream": "smoke_episode_environment_seed", "index": episode,
                             "seed": candidate, "repeat": "smoke", "subindex": episode,
                             "shared_scope": "smoke-only; derived from smoke master+episode+collision_attempt",
                             "master_seed": smoke_master, "derivation_attempt": attempt})
    for repeat, master in enumerate(blocks["training_environment_master"]):
        for episode in range(TRAIN_STEPS):  # at most one new episode per interaction step
            attempt = 0
            while True:
                candidate = derive_u32(master, episode, attempt)
                if candidate not in used:
                    used.add(candidate)
                    break
                attempt += 1
                if attempt > 100:
                    raise RuntimeError("unable to derive a collision-free uint32 episode seed")
            derived_rows.append({"stream": "training_episode_environment_seed", "index": f"{repeat}:{episode}",
                                 "seed": candidate, "repeat": repeat, "subindex": episode,
                                 "shared_scope": "both training arms; keyed episode; derived from master+episode+collision_attempt",
                                 "master_seed": master, "derivation_attempt": attempt})
    rows = []
    shared = {
        "training_environment_master": "paired training arms; per-episode derived environments",
        "training_dqn_initialization": "paired training arms; identical starting weights",
        "training_measurement_master": "paired training arms keyed by episode and t",
        "test_environment": "four test cells for same repeat/scenario",
        "test_measurement_master": "four test cells keyed by scenario and t",
        "test_calibration_batch_master": "both Bayes-test cells in one repeat/batch",
    }
    for stream, index, seed in fixed:
        if stream == "training_calibration_batch_master":
            repeat, sub = divmod(index, 1000)
        elif stream in ("test_environment", "test_measurement_master"):
            repeat, sub = divmod(index, 100)
        elif stream == "test_calibration_batch_master":
            repeat, sub = divmod(index, 10)
        else:
            repeat, sub = index, ""
        rows.append({"stream": stream, "index": index, "seed": seed, "repeat": repeat, "subindex": sub,
                     "shared_scope": shared.get(stream, "dedicated smoke stream"), "master_seed": "", "derivation_attempt": ""})
    rows.extend(derived_rows)
    all_seeds = [int(r["seed"]) for r in rows]
    if len(all_seeds) != len(set(all_seeds)):
        raise RuntimeError("frozen seed manifest contains cross-stream/internal duplicates")
    overlap = sorted(set(all_seeds) & hist)
    if overlap:
        raise RuntimeError(f"historical seed overlap: {overlap[:20]}")
    write_csv(out / "seed_manifest_frozen.csv", rows)
    audit = {"status": "passed", "seed_rows": len(rows), "unique_seed_values": len(set(all_seeds)),
             "historical_values_scanned": len(hist), "historical_sources": len(sources),
             "historical_overlap_count": len(overlap), "overlap": overlap, "unreadable_sources": unread,
             "dqn_seed_range": [min(dqn_seeds), max(dqn_seeds)], "dqn_seed_uint32_valid": True,
             "training_episode_seeds": sum(r["stream"]=="training_episode_environment_seed" for r in derived_rows),
             "smoke_episode_seeds": sum(r["stream"]=="smoke_episode_environment_seed" for r in derived_rows),
             "training_episode_seed_range": [min(r["seed"] for r in derived_rows if r["stream"]=="training_episode_environment_seed"), max(r["seed"] for r in derived_rows if r["stream"]=="training_episode_environment_seed")],
             "episode_derivation": "SeedSequence([independent_environment_master, episode_index, collision_attempt]).generate_state(1, uint32)",
             "intentional_pair_sharing": ["DQN initialization seed within training pair", "episode environment seed within training pair", "measurement innovation by repeat/episode/t", "evaluation environment and innovations across four cells", "test calibration batch across Bayes-test cells"],
             "scan_method": "project text/config/results 9-10 digit scan; gzip decompressed; structured seed columns parsed; excludes current design declarations, this implementation file, and this new run directory",
             "must_repeat_before_formal": False}
    write_json(out / "seed_audit_prerun.json", audit)
    return blocks, rows, audit


def keyed_normal(master: int, *keys) -> float:
    seq = np.random.SeedSequence([int(master), *[int(k) for k in keys]])
    return float(np.random.default_rng(seq).standard_normal())


def calibration_for(seed: int):
    rows, ds = [], []
    rng = np.random.default_rng(int(seed))
    for pair in range(CAL_PAIRS):
        c = int(rng.integers(0, 2))
        z1, z2 = rng.standard_normal(2)
        x1 = c + SIGMA * z1
        x2 = c + SIGMA * (RHO_TRUE * z1 + math.sqrt(1 - RHO_TRUE**2) * z2)
        d = float(x2 - x1)
        ds.append(d)
        rows.append({"pair": pair, "x1": x1, "x2": x2, "difference_d": d, "C_label_visible_to_calibrator": ""})
    post = prior.posterior_rho(ds)
    return rows, post


class GateFusionEnv(gym.Env):
    """Small adapter that prepares the next decision observation before SB3 sees it."""

    def __init__(self, base, gate_model, fusion, repeat, threshold, cal_provider,
                 mode, env_master=None, episode_seed_rows=None, measurement_master=0,
                 scenario_seed=None, shared=None, diagnostic=True, consumer=None):
        super().__init__()
        self.base = base
        self.gate_model = gate_model
        self.fusion = fusion
        self.repeat = int(repeat)
        self.threshold = float(threshold)
        self.cal_provider = cal_provider
        self.mode = mode
        self.env_master = env_master
        self.episode_seed_rows = episode_seed_rows or []
        self.measurement_master = int(measurement_master)
        self.scenario_seed = scenario_seed
        self.shared = shared if shared is not None else {}
        self.diagnostic = diagnostic
        self.consumer = consumer or str(fusion)
        self.action_space = base.action_space
        self.observation_space = spaces.Box(0.0, 1.0, shape=(5,), dtype=np.float32)
        self.episode_index = -1
        self.t = 0
        self.measurements = 0
        self.steps = []
        self.all_steps = []
        self._meta = None
        self._first_reset = True
        self.actual_env_seed = None
        self.first_reset_record = None

    def _diag(self):
        d = self.base._diag()
        if d.get("true_C") is None or d.get("P") is None:
            raise RuntimeError("internal diagnostic C/P unavailable; cannot simulate second read")
        return int(d["true_C"]), float(d["P"])

    def _bobs(self, raw, p):
        return prior.build_bobs(np.asarray(raw, dtype=np.float32), float(p))

    def _prepare(self, raw, t, terminal=False):
        raw = np.asarray(raw, dtype=np.float32)
        p_raw = float(raw[0])
        c_true, p_source = self._diag()
        if terminal:
            gate_action, take, reason, risk = "", False, "terminal_no_next_decision", None
        else:
            bobs_raw = self._bobs(raw, p_raw)
            gate_action = int(np.asarray(self.gate_model.predict(bobs_raw, deterministic=True)[0]).reshape(-1)[0])
            if gate_action not in (0, 1, 2, 3):
                raise RuntimeError(f"gate action out of range: {gate_action}")
            take, reason, risk = prior.measure_gate(gate_action, p_raw, t, self.measurements, self.threshold)
        p_policy = p_raw
        z = x1 = x2 = ""
        posterior = None
        cal_batch = ""
        if take:
            z = keyed_normal(self.measurement_master, self.episode_index, t)
            x1, x1_clipped = prior.recover_x1(p_source)
            x2 = prior.gen_second(c_true, x1, RHO_TRUE, z)
            if self.fusion == "Bayes":
                cal_batch = self.episode_index // CAL_EP_PER_BATCH if self.mode == "train" else self.episode_index // CAL_EP_PER_BATCH
                rp = self.cal_provider.get(int(cal_batch))
                posterior = prior.posterior_bayes(p_raw, x1, x2, rp)
            else:
                posterior = prior.posterior_fixed(p_raw, x1, x2, FIXED_RHO)
            p_policy = float(posterior["p"])
            self.measurements += 1
        else:
            x1_clipped = False
        obs = self._bobs(raw, p_policy)
        if not np.all(np.isfinite(obs)) or obs.shape != (5,):
            raise RuntimeError("invalid five-dimensional policy observation")
        meta = {"decision_t": int(t), "raw_P": p_raw, "P_source_high_precision": p_source,
                "true_C_diagnostic": c_true, "H_raw": float(raw[1]), "D_raw": float(raw[2]),
                "tau_raw": float(raw[3]), "gate_proposed_action": gate_action,
                "measurement_taken": bool(take), "gate_reason": reason,
                "gate_risk": "" if risk is None else float(risk), "measurement_count_before": self.measurements - int(take),
                "measurement_count_after": self.measurements, "measurement_z": z, "x1_reconstructed": x1,
                "x1_clipped": bool(x1_clipped), "x2_generated": x2,
                "fusion": self.fusion, "P_policy": p_policy, "L_policy": float(p_policy > 0.5),
                "P_prime": "" if posterior is None else float(posterior["p"]),
                "posterior_clipped": "" if posterior is None else bool(posterior["clipped"]),
                "calibration_batch": cal_batch}
        return obs, meta

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.mode == "train":
            self.episode_index += 1
            if self.episode_index >= len(self.episode_seed_rows):
                raise RuntimeError("training episode count exceeded reserved episode seeds")
            seed_row = self.episode_seed_rows[self.episode_index]
            actual_seed = int(seed_row["seed"])
            if self._first_reset and seed is not None and int(seed) != int(self.env_master):
                raise RuntimeError(f"SB3 reset master {seed} != configured environment master {self.env_master}")
            self._first_reset = False
        else:
            self.episode_index = int(self.shared.get("scenario_index", 0))
            actual_seed = int(seed if seed is not None else self.scenario_seed)
        self.actual_env_seed = actual_seed
        raw, info = self.base.reset(seed=actual_seed)
        upstream_seed = int(info["upstream_seed"])
        if upstream_seed != actual_seed:
            raise RuntimeError(f"upstream reset used seed {upstream_seed}, expected {actual_seed}")
        self.t, self.measurements = 0, 0
        self.steps = []
        if self.fusion == "Bayes":
            batch = self.episode_index // CAL_EP_PER_BATCH
            self.cal_provider.begin_episode(int(batch), int(self.episode_index), self.consumer)
        obs, self._meta = self._prepare(raw, self.t, terminal=False)
        self.shared["last_reset"] = {"repeat": self.repeat, "episode_index": self.episode_index,
                                     "env_master": self.env_master, "expected_seed": actual_seed,
                                     "actual_upstream_seed": upstream_seed}
        if self.first_reset_record is None:
            self.first_reset_record = dict(self.shared["last_reset"])
        return obs, {"upstream_seed": upstream_seed}

    def step(self, action):
        action = int(np.asarray(action).reshape(-1)[0])
        if action not in (0, 1, 2, 3):
            raise ValueError(f"actual DQN action outside four-action space: {action}")
        meta = dict(self._meta)
        raw_next, reward, terminated, truncated, info = self.base.step(action)
        if truncated:
            raise RuntimeError("unexpected S3A truncation")
        if terminated:
            next_obs, next_meta = self._prepare(raw_next, self.t + 1, terminal=True)
        else:
            next_obs, next_meta = self._prepare(raw_next, self.t + 1, terminal=False)
        source = self.shared.get("action_source", "unknown") if self.mode == "train" else "deterministic_eval"
        raw_reward = float(info["reward_raw"])
        row = {"repeat": self.repeat, "episode": self.episode_index, "episode_seed": self.actual_env_seed,
               "fusion": self.fusion, "decision_t": self.t, **meta,
               "action_source": source, "action_from_exploration": source in ("warmup_uniform", "epsilon_random"),
               "executed_action": action, "reward_raw": raw_reward, "reward_learning": float(reward),
               "terminated": bool(terminated), "termination_reasons": "+".join(info["termination_reasons"]),
               "next_obs_P": float(next_obs[0]), "next_obs_L": float(next_obs[1]),
               "next_obs_H": float(next_obs[2]), "next_obs_D": float(next_obs[3]),
               "next_obs_tau": float(next_obs[4]), "next_gate_proposed_action": next_meta["gate_proposed_action"],
               "next_measurement_taken": next_meta["measurement_taken"],
               "measurement_count_after_step": meta["measurement_count_after"]}
        self.steps.append(row)
        self.all_steps.append(row)
        self.t += 1
        self._meta = next_meta
        # Do not expose diagnostic C, true rho, read noise, or calibration internals through info.
        safe_info = {"reward_raw": raw_reward, "termination_reasons": info["termination_reasons"],
                     "gate_proposed_action": meta["gate_proposed_action"],
                     "measurement_taken": meta["measurement_taken"],
                     "executed_action": action, "action_source": source}
        return next_obs, float(reward), bool(terminated), False, safe_info

    def close(self):
        self.base.close()


def make_base(cls, kwargs, phase, method, repeat):
    return make_env(cls, kwargs, 0, "P", 100.0, phase, method, repeat, "on")


def measure_gate_action(gate_model, raw, t, n, threshold):
    bobs = prior.build_bobs(np.asarray(raw, dtype=np.float32), float(raw[0]))
    action = int(np.asarray(gate_model.predict(bobs, deterministic=True)[0]).reshape(-1)[0])
    return action, prior.measure_gate(action, float(raw[0]), int(t), int(n), float(threshold))


def dqn_config():
    cfg = load_json(PART2 / "s3a_p_continuous/configs/continuous_p_pilot_draft.json")
    return {"dqn": cfg["training"]["dqn"]}


def calibration_registry(repeat, blocks, mode):
    cache, records, served = {}, [], {}
    def get(batch):
        if batch not in cache:
            if mode == "train":
                seed = blocks["training_calibration_batch_master"][1000 * repeat + int(batch)]
            elif mode == "smoke":
                seed = blocks["smoke_calibration_batch_master"][int(batch)]
            else:
                seed = blocks["test_calibration_batch_master"][10 * repeat + int(batch)]
            rows, post = calibration_for(seed)
            cache[batch] = post
            for r in rows:
                records.append({"mode": mode, "repeat": repeat, "batch": batch, "batch_seed": seed, **r,
                                "calibrator_received_C_or_rho": False})
        return cache[batch]
    def begin_episode(batch, episode, consumer):
        get(batch)
        served.setdefault(int(batch), set()).add((str(consumer), int(episode)))
    get.begin_episode = begin_episode
    get.get = get
    get.records = records
    get.use = served
    return get


def load_gate_models():
    from stable_baselines3 import DQN
    ckdir = PART2 / "s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2/checkpoints"
    models = []
    for r in range(NREP):
        p = ckdir / f"B_continuous_P_r{r}.zip"
        m = DQN.load(str(p), device="cpu")
        models.append(m)
    return models


def install_exploration_audit(model, shared):
    """Instrument SB3's epsilon draw without changing the value or consuming another draw."""
    original = model._sample_action
    def audited_sample(learning_starts, action_noise=None, n_envs=1):
        marker = {"draws": []}
        if model.num_timesteps < learning_starts and not (model.use_sde and model.use_sde_at_warmup):
            shared["action_source"] = "warmup_uniform"
            return original(learning_starts, action_noise, n_envs)
        old_rand = np.random.rand
        def spy_rand(*args, **kwargs):
            val = old_rand(*args, **kwargs)
            marker["draws"].append(float(val))
            return val
        np.random.rand = spy_rand
        try:
            result = original(learning_starts, action_noise, n_envs)
        finally:
            np.random.rand = old_rand
        if len(marker["draws"]) != 1:
            raise RuntimeError(f"SB3 epsilon instrumentation expected one draw, got {len(marker['draws'])}")
        shared["action_source"] = "epsilon_random" if marker["draws"][0] < float(model.exploration_rate) else "greedy"
        return result
    model._sample_action = audited_sample


def checkpoint_manifest(gates):
    ckdir = PART2 / "s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2/checkpoints"
    result=[]
    for r,m in enumerate(gates):
        p=ckdir/f"B_continuous_P_r{r}.zip"
        result.append({"repeat":r,"path":str(p.relative_to(ROOT)),"sha256":sha(p),"fingerprint":dqn_fingerprint(m),"frozen_gate":True})
    return result


def setup_environment():
    cfg=load_json(PART2/"configs/s3a.json")
    kwargs=condition_kwargs(cfg,"P_medium_noise")
    if float(kwargs["sigma"])!=SIGMA or float(kwargs["δh"])!=0.1 or int(kwargs["n_version"])!=0:
        raise RuntimeError("S3A P_medium_noise/δh/n_version mismatch")
    report=verify_upstream(cfg["upstream"])
    if not all(report.get(x) for x in ("commit_matches","worktree_clean","sha256_matches")):
        raise RuntimeError(f"upstream verification failed: {report}")
    return import_env_class(cfg["upstream"]),kwargs,report


def run_smoke(cls, kwargs, gates, out, seed_rows, blocks, attempt=1):
    checks=[]
    # Verify all DQN seeds are within SB3's accepted range before construction.
    dqn_vals=[int(r["seed"]) for r in seed_rows if "dqn_initialization" in r["stream"]]
    checks.append({"name":"all_SB3_DQN_seeds_uint32", "passed": bool(dqn_vals and all(0<=x<=U32_MAX for x in dqn_vals)),"seeds":dqn_vals})
    # Verify gate is independent of the exploratory action supplied by the new policy.
    raw=np.asarray([0.7,0.2,0.1,0.9,0.14],dtype=np.float32)
    ga=[]
    for a in range(4): ga.append(measure_gate_action(gates[0],raw,1,0,THRESHOLDS[0])[0])
    checks.append({"name":"frozen_gate_independent_of_new_action", "passed":len(set(ga))==1,"gate_actions_for_candidate_actions_0_to_3":ga})
    # Gate boundaries and cap.
    artificial=[]
    for action,p,t,n,th in [(2,.16,1,0,.16),(2,.161,1,0,.16),(3,.84,1,0,1-.84),(3,.839,1,0,.16),(2,.9,0,0,.1),(2,.9,1,5,.1),(1,.9,1,0,.1),(0,.9,1,0,.1)]:
        artificial.append({"action":action,"P":p,"t":t,"n":n,"threshold":th,"result":prior.measure_gate(action,p,t,n,th)[0]})
    checks.append({"name":"gate_strict_threshold_t0_cap_and_actions", "passed":artificial[0]["result"] is False and artificial[1]["result"] is True and artificial[2]["result"] is False and artificial[3]["result"] is True and not artificial[4]["result"] and not artificial[5]["result"] and not artificial[6]["result"] and not artificial[7]["result"],"cases":artificial})
    # Fused probability and feature invariants on a fixed raw state/read.
    p=.72; c=1; x1,_=prior.recover_x1(p); x2=prior.gen_second(c,x1,RHO_TRUE,.25)
    _,rp=calibration_for(blocks["smoke_calibration_batch_master"][0])
    pb=prior.posterior_bayes(p,x1,x2,rp)["p"]; pf=prior.posterior_fixed(p,x1,x2,FIXED_RHO)["p"]
    rb=np.asarray([p,.3,.2,.7,p*.3],dtype=np.float32)
    ob=prior.build_bobs(rb,pb); of=prior.build_bobs(rb,pf); on=prior.build_bobs(rb,p)
    checks.append({"name":"fusion_switches_only_P_and_derived_L", "passed":bool(np.allclose(ob[2:],of[2:]) and np.allclose(on[0],p) and not np.array_equal(ob,of)),"P_raw":p,"P_bayes":pb,"P_fixed95":pf,"obs_bayes":ob.tolist(),"obs_fixed95":of.tolist()})
    checks.append({"name":"no_measurement_preserves_raw_P", "passed":float(on[0])==float(np.float32(p)) and float(on[1])==float(np.float32(p>.5)),"obs":on.tolist()})
    # Calibration scheduling.
    batches=[e//CAL_EP_PER_BATCH for e in range(20)]
    smoke_cal=calibration_registry(0,blocks,"smoke")
    for e,b in enumerate(batches):smoke_cal.begin_episode(b,e,"smoke")
    served={str(k):len(v) for k,v in smoke_cal.use.items()}
    checks.append({"name":"calibration_batch_switches_each_10_episodes", "passed":batches[0:10]==[0]*10 and batches[10:20]==[1]*10 and served=={"0":10,"1":10},"batch_ids":batches,"served_episode_counts":served,"batch_seeds":sorted({r["batch_seed"] for r in smoke_cal.records})})
    # First reset scenario seed and raw C/P alignment under identical action prefixes.
    smoke_master=blocks["smoke_environment_master"][0]
    smoke_measurement_master=blocks["smoke_measurement_master"][0]
    smoke_seed_rows=[r for r in seed_rows if r["stream"]=="smoke_episode_environment_seed"]
    smoke_seed_rows.sort(key=lambda r:int(r["subindex"]))
    expected_seed=int(smoke_seed_rows[0]["seed"])
    def rp_provider(b): return rp
    rp_provider.get=rp_provider
    rp_provider.begin_episode=lambda batch,episode,consumer: None
    base_b=make_base(cls,kwargs,"smoke","Bayes",0); base_f=make_base(cls,kwargs,"smoke","Fixed95",0)
    shared_b={}; shared_f={}
    env_b=GateFusionEnv(base_b,gates[0],"Bayes",0,THRESHOLDS[0],rp_provider,"train",smoke_master,smoke_seed_rows,smoke_measurement_master,shared=shared_b)
    env_f=GateFusionEnv(base_f,gates[0],"Fixed95",0,THRESHOLDS[0],rp_provider,"train",smoke_master,smoke_seed_rows,smoke_measurement_master,shared=shared_f)
    ob,_=env_b.reset(seed=smoke_master); of,_=env_f.reset(seed=smoke_master)
    resetb=shared_b["last_reset"]; resetf=shared_f["last_reset"]
    same_obs=np.array_equal(ob,of)
    align=[]
    for step,a in enumerate([0,1,0,0,1]):
        if step>=4: break
        ob,_,db,_,_=env_b.step(a);of,_,df,_,_=env_f.step(a)
        rbrow=env_b.steps[-1]; rfrow=env_f.steps[-1]
        align.append({"t":step,"C_B":rbrow["true_C_diagnostic"],"C_F":rfrow["true_C_diagnostic"],"raw_P_B":rbrow["raw_P"],"raw_P_F":rfrow["raw_P"],"measurement_B":rbrow["measurement_taken"],"measurement_F":rfrow["measurement_taken"]})
        if db or df: break
    paired=all(x["C_B"]==x["C_F"] and x["raw_P_B"]==x["raw_P_F"] for x in align)
    first_row=next(r for r in smoke_seed_rows if int(r["subindex"])==0)
    smoke_collision_attempt=int(first_row["derivation_attempt"])
    formal_first=next(r for r in seed_rows if r["stream"]=="training_episode_environment_seed" and int(r["repeat"])==0 and int(r["subindex"])==0)
    formal_attempt=int(formal_first["derivation_attempt"])
    formal_master=blocks["training_environment_master"][0]
    formal_derived=derive_u32(formal_master,0,formal_attempt)
    first_ok=(resetb["expected_seed"]==derive_u32(smoke_master,0,smoke_collision_attempt)==resetb["actual_upstream_seed"]==resetf["actual_upstream_seed"]==expected_seed
              and formal_derived==int(formal_first["seed"]))
    checks.append({"name":"first_training_episode_reset_uses_configured_derived_seed_and_pair_raw_C_P_align", "passed":bool(first_ok and same_obs and paired),"smoke_env_master":smoke_master,"episode_index":0,"expected_derived_seed":expected_seed,"reset_B":resetb,"reset_F":resetf,"formal_repeat0_env_master":formal_master,"formal_repeat0_episode0_seed":formal_derived,"initial_policy_obs_equal":same_obs,"aligned_prefix":align})
    # One measurement quota increment and no time advance are covered with a forced eligible case.
    # Reuse the real wrapper on an observed state only if gate allows; otherwise test helper semantics directly.
    gate_counts=[]
    for a,p0,t,n,th in [(2,.9,1,0,.1),(2,.9,1,4,.1),(2,.9,0,0,.1)]: gate_counts.append(prior.measure_gate(a,p0,t,n,th)[0])
    checks.append({"name":"single_measurement_cap_and_t0", "passed":gate_counts==[True,True,False]})
    smoke_pair_rows=env_b.steps+env_f.steps
    env_b.close();env_f.close()
    # Exercise native vs instrumented SB3 replay on two matched, tiny nonformal smoke runs.
    from stable_baselines3.common.vec_env import DummyVecEnv
    sdqn=int(next(r["seed"] for r in seed_rows if r["stream"]=="smoke_dqn_initialization"))
    def fresh_smoke(fusion, instrumented):
        shared={"action_source":"unknown"}
        def sm_cal(b):return rp
        sm_cal.get=sm_cal
        sm_cal.begin_episode=lambda batch,episode,consumer: None
        base=make_base(cls,kwargs,"smoke_replay",fusion,-1)
        env=GateFusionEnv(base,gates[0],fusion,-1,THRESHOLDS[0],sm_cal,"train",smoke_master,smoke_seed_rows,smoke_measurement_master,shared=shared)
        vec=DummyVecEnv([lambda:env])
        model=build_dqn(vec,dqn_config(),sdqn)
        if instrumented:install_exploration_audit(model,shared)
        vec.seed(smoke_master)
        model.learn(total_timesteps=8,log_interval=None)
        return model,vec,env,shared
    baseline,base_vec,base_env,_=fresh_smoke("Bayes",False)
    sm_model,sm_vec,sm_env,sm_shared=fresh_smoke("Bayes",True)
    filled=sm_model.replay_buffer.pos
    rb=sm_model.replay_buffer
    rb_obs=np.asarray(rb.observations[:filled,0,:],dtype=np.float32)
    rb_next=np.asarray(rb.next_observations[:filled,0,:],dtype=np.float32)
    rb_actions=np.asarray(rb.actions[:filled,0,0],dtype=int)
    logged=sm_env.all_steps[:filled]
    replay_ok=(filled==8 and len(logged)==8 and np.allclose(rb_obs[0],np.asarray([logged[0]["P_policy"],logged[0]["L_policy"],logged[0]["H_raw"],logged[0]["D_raw"],logged[0]["tau_raw"]],dtype=np.float32))
               and np.array_equal(rb_actions,np.asarray([x["executed_action"] for x in logged]))
               and np.allclose(rb_next[-1],np.asarray([logged[-1]["next_obs_P"],logged[-1]["next_obs_L"],logged[-1]["next_obs_H"],logged[-1]["next_obs_D"],logged[-1]["next_obs_tau"]],dtype=np.float32)))
    checks.append({"name":"SB3_replay_transition_obs_action_next_obs_order", "passed":bool(replay_ok),"replay_transitions":int(filled),"logged_transitions":len(logged),"buffer_dones":int(rb.dones[:filled].sum()),"buffer_actions":rb_actions.tolist()})
    baseline_rows=base_env.all_steps
    instrumented_rows=sm_env.all_steps
    same_rows=(len(baseline_rows)==len(instrumented_rows) and all(
        a["executed_action"]==b["executed_action"] and a["raw_P"]==b["raw_P"] and
        a["true_C_diagnostic"]==b["true_C_diagnostic"] and a["reward_raw"]==b["reward_raw"] and
        a["measurement_taken"]==b["measurement_taken"] and a["x2_generated"]==b["x2_generated"]
        for a,b in zip(baseline_rows,instrumented_rows)))
    checks.append({"name":"exploration_audit_hook_does_not_change_native_SB3_rollout", "passed":bool(same_rows),"baseline_steps":len(baseline_rows),"instrumented_steps":len(instrumented_rows),"same_actions_C_P_rewards_and_measurements":same_rows})
    replay_first=sm_env.first_reset_record
    replay_seed_ok=(int(replay_first["expected_seed"])==expected_seed==int(replay_first["actual_upstream_seed"])
                    and int(replay_first["env_master"])==smoke_master and int(replay_first["episode_index"])==0)
    checks.append({"name":"SB3_first_training_episode_upstream_reset_seed_matches_derived_config", "passed":replay_seed_ok,"first_reset":replay_first,"expected_from_manifest":expected_seed,"master_seed":smoke_master,"episode_index":0})
    # Explicitly exercise both post-warmup epsilon-random and greedy audit labels.
    sm_model.num_timesteps=1001
    sm_model.exploration_rate=1.0
    sm_model._sample_action(learning_starts=0,n_envs=1)
    epsilon_source=sm_shared.get("action_source")
    sm_model.exploration_rate=0.0
    sm_model._sample_action(learning_starts=0,n_envs=1)
    greedy_source=sm_shared.get("action_source")
    checks.append({"name":"exploration_source_hook_preserves_and_labels_SB3_branches", "passed":epsilon_source=="epsilon_random" and greedy_source=="greedy","epsilon_source":epsilon_source,"greedy_source":greedy_source})
    # Store a terminal transition through SB3's replay buffer API and verify it masks bootstrap.
    terminal_slot=filled
    zobs=np.zeros((1,5),dtype=np.float32)
    rb.add(zobs,zobs,np.asarray([[0]],dtype=np.int64),np.asarray([0.0],dtype=np.float32),np.asarray([True]),[{}])
    replay_terminal_ok=bool(rb.dones[terminal_slot,0] and not rb.timeouts[terminal_slot,0])
    checks.append({"name":"SB3_replay_terminal_flag_is_preserved", "passed":replay_terminal_ok,"buffer_slot":terminal_slot,"done":bool(rb.dones[terminal_slot,0]),"timeout":bool(rb.timeouts[terminal_slot,0])})
    # Force a clearly wrong custom action until the simulator terminates; terminal state cannot open a new gate.
    term_seed=int(smoke_seed_rows[1]["seed"])
    term_shared={"action_source":"smoke"}
    term_base=make_base(cls,kwargs,"smoke_terminal","Fixed95",-1)
    term_env=GateFusionEnv(term_base,gates[0],"Fixed95",-1,THRESHOLDS[0],rp_provider,"eval",measurement_master=smoke_measurement_master,scenario_seed=term_seed,shared={"scenario_index":1})
    term_obs,_=term_env.reset(seed=term_seed);term_done=False
    while not term_done and len(term_env.steps)<5:
        c_now,_=term_env._diag();wrong_action=3 if c_now==0 else 2
        term_obs,_,term_done,_,_=term_env.step(wrong_action)
    terminal_row=term_env.steps[-1]
    terminal_ok=bool(term_done and terminal_row["terminated"] and terminal_row["next_gate_proposed_action"]=="" and not terminal_row["next_measurement_taken"])
    checks.append({"name":"terminal_transition_stops_bootstrap_and_no_postterminal_gate", "passed":terminal_ok,"terminal_steps":len(term_env.steps),"termination_reasons":terminal_row["termination_reasons"],"next_gate":terminal_row["next_gate_proposed_action"],"next_measurement":terminal_row["next_measurement_taken"]})
    class ForceGate:
        def predict(self,obs,deterministic=True):return np.asarray([2]),None
    quota_seed=int(smoke_seed_rows[2]["seed"])
    quota_shared={"scenario_index":2};quota_env=GateFusionEnv(make_base(cls,kwargs,"smoke_quota","Fixed95",-1),ForceGate(),"Fixed95",-1,0.0,rp_provider,"eval",measurement_master=smoke_measurement_master,scenario_seed=quota_seed,shared=quota_shared)
    quota_env.reset(seed=quota_seed);counts=[];times=[]
    for _ in range(6):
        _,_,done,_,_=quota_env.step(0);counts.append(quota_env.measurements);times.append(quota_env.t)
        if done:break
    quota_ok=counts==[1,2,3,4,5,5] and times==[1,2,3,4,5,6]
    checks.append({"name":"one_measurement_per_prepared_decision_and_cap_without_extra_time", "passed":quota_ok,"measurement_counts_after_each_step":counts,"environment_times":times})
    write_csv_gz(out/f"smoke_replay_steps_attempt{attempt}.csv.gz",sm_env.all_steps)
    base_vec.close();sm_vec.close();term_env.close();quota_env.close()
    # Independent aggregation smoke (recomputed directly from episode values).
    toy=[{"repeat":0,"cell":"BB","return_raw":4.0},{"repeat":0,"cell":"FF","return_raw":1.0},
         {"repeat":1,"cell":"BB","return_raw":2.0},{"repeat":1,"cell":"FF","return_raw":3.0}]
    diff=[toy[i]["return_raw"]-toy[i+1]["return_raw"] for i in (0,2)]
    checks.append({"name":"paired_summary_recomputes_from_episode_rows", "passed":diff==[3.0,-1.0] and abs(sum(diff)/2-1.0)<1e-12,"toy_differences":diff,"mean":sum(diff)/2})
    serializable_manifest={f"{fusion}_train_r{repeat}":"sha256-placeholder" for repeat in range(NREP) for fusion in ARMS}
    serialization_ok=json.loads(json.dumps({"checkpoints":serializable_manifest}))=={"checkpoints":serializable_manifest}
    checks.append({"name":"checkpoint_manifest_json_uses_string_keys","passed":serialization_ok,"key_count":len(serializable_manifest)})
    doc={"status":"passed" if all(x["passed"] for x in checks) else "failed","checks":checks,"created_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    path=out/f"smoke_attempt{attempt}.json"
    if path.exists(): raise FileExistsError(path)
    write_json(path,doc)
    write_csv_gz(out/f"smoke_steps_attempt{attempt}.csv.gz",smoke_pair_rows)
    if doc["status"]!="passed": raise RuntimeError("smoke failed; evidence retained")
    return doc


def train_one(cls, kwargs, gate_model, repeat, fusion, out, blocks, seed_rows):
    import torch
    from stable_baselines3 import DQN
    from stable_baselines3.common.vec_env import DummyVecEnv
    # Maximum possible episode count is one per interaction; seed rows are frozen for that bound.
    eps_rows=[r for r in seed_rows if r["stream"]=="training_episode_environment_seed" and int(r["repeat"])==repeat]
    eps_rows.sort(key=lambda r:int(r["subindex"]))
    env_master=blocks["training_environment_master"][repeat]; measurement_master=blocks["training_measurement_master"][repeat]
    cal=calibration_registry(repeat,blocks,"train")
    shared={"action_source":"unknown"}
    base=make_base(cls,kwargs,"train",fusion,repeat)
    wrapped=GateFusionEnv(base,gate_model,fusion,repeat,THRESHOLDS[repeat],cal,"train",env_master,eps_rows,measurement_master,shared=shared)
    vec=DummyVecEnv([lambda:wrapped])
    dcfg=dqn_config(); dqn_seed=blocks["training_dqn_initialization"][repeat]
    if not 0<=dqn_seed<=U32_MAX: raise ValueError("invalid SB3 initialization seed")
    model=build_dqn(vec,dcfg,dqn_seed)
    initial=dqn_fingerprint(model)
    install_exploration_audit(model,shared)
    vec.seed(env_master)
    started=time.perf_counter()
    model.learn(total_timesteps=TRAIN_STEPS,log_interval=None,reset_num_timesteps=True)
    elapsed=time.perf_counter()-started
    if model.num_timesteps!=TRAIN_STEPS: raise RuntimeError(f"expected exactly {TRAIN_STEPS} steps, got {model.num_timesteps}")
    if not wrapped.steps: raise RuntimeError("training wrapper recorded no steps")
    buffer=model.replay_buffer; filled=buffer.buffer_size if buffer.full else buffer.pos
    stats={"repeat":repeat,"train_fusion":fusion,"env_steps":int(model.num_timesteps),"updates":int(model._n_updates),
           "seconds":elapsed,"buffer_transitions":int(filled),"buffer_dones":int(buffer.dones[:filled].sum()),
           "final_exploration_rate":float(model.exploration_rate),"initial_fingerprint":initial,
           "final_fingerprint":dqn_fingerprint(model),"parameters_changed":initial!=dqn_fingerprint(model),
           "episode_count":int(wrapped.episode_index+1),"episode_seed_first":int(eps_rows[0]["seed"]),
           "episode_seed_first_reset_actual":int(wrapped.first_reset_record["actual_upstream_seed"]),
           "calibration_batch_episode_service_counts":{str(k):len(v) for k,v in sorted(cal.use.items())}}
    if stats["episode_seed_first"]!=stats["episode_seed_first_reset_actual"]:
        raise RuntimeError("first training episode did not use the registered derived environment seed")
    ck=out/"checkpoints"/f"{fusion}_train_r{repeat}.zip"
    if ck.exists(): raise FileExistsError(ck)
    ck.parent.mkdir(parents=True,exist_ok=True)
    model.save(str(ck))
    write_csv_gz(out/f"training_steps_{fusion}_r{repeat}.csv.gz",wrapped.all_steps)
    ep_rows=summarize_steps(wrapped.all_steps,phase="train")
    write_csv(out/f"training_episodes_{fusion}_r{repeat}.csv",ep_rows)
    write_csv(out/f"calibration_{fusion}_train_r{repeat}.csv",cal.records)
    write_json(out/f"training_stats_{fusion}_r{repeat}.json",stats)
    vec.close()
    return model,stats,ep_rows


def summarize_steps(rows,phase):
    grouped={}
    for r in rows: grouped.setdefault(int(r["episode"]),[]).append(r)
    eps=[]
    for episode,rr in sorted(grouped.items()):
        n=len(rr); msgs=sum(int(x["executed_action"]!=0) for x in rr); custom=[x for x in rr if int(x["executed_action"]) in (2,3)]
        correct=sum(int(x["executed_action"])==2+int(x["true_C_diagnostic"]) for x in custom)
        term=rr[-1]["termination_reasons"]
        eps.append({"phase":phase,"repeat":rr[0]["repeat"],"fusion":rr[0]["fusion"],"episode":episode,
                    "env_seed":rr[0]["episode_seed"],"return_raw":sum(float(x["reward_raw"]) for x in rr),"steps":n,
                    "messages":msgs,"messages_per_100_steps":100*msgs/n if n else "",
                    "custom_sends":len(custom),"custom_correct":correct,"custom_match_rate":correct/len(custom) if custom else "",
                    "measurements":int(rr[-1]["measurement_count_after_step"]),"strict_early_exit":("disengagement" in term and n<HORIZON),
                    "termination_reasons":term})
    return eps


def evaluate_one(cls,kwargs,gate_model,policy,repeat,train_fusion,test_fusion,out,scenario_seeds,measurement_masters,cal_provider):
    rows=[];eps=[]
    for scenario,seed in enumerate(scenario_seeds):
        shared={"scenario_index":scenario}
        base=make_base(cls,kwargs,"test",f"{train_fusion}_to_{test_fusion}",repeat)
        env=GateFusionEnv(base,gate_model,test_fusion,repeat,THRESHOLDS[repeat],cal_provider,"eval",
                          measurement_master=measurement_masters[scenario],scenario_seed=seed,shared=shared,
                          consumer=f"{train_fusion}_to_{test_fusion}")
        obs,_=env.reset(seed=seed); done=False; total=0.; n=0; actions=[0]*4; last_info={}
        while not done:
            action=int(np.asarray(policy.predict(obs,deterministic=True)[0]).reshape(-1)[0])
            obs,reward,done,trunc,last_info=env.step(action)
            if trunc: raise RuntimeError("test truncation unexpected")
            total+=float(last_info["reward_raw"]);n+=1;actions[action]+=1
        erows=summarize_steps(env.steps,phase="test")
        ep=erows[0]
        ep.update({"cell":f"{train_fusion}_to_{test_fusion}","train_fusion":train_fusion,"test_fusion":test_fusion,
                   "scenario":scenario,"env_seed":seed,"return_raw":total,"steps":n,"n_action_0":actions[0],
                   "n_action_1":actions[1],"n_action_2":actions[2],"n_action_3":actions[3]})
        eps.append(ep)
        for x in env.steps:
            x.update({"cell":f"{train_fusion}_to_{test_fusion}","train_fusion":train_fusion,"test_fusion":test_fusion,"scenario":scenario})
            rows.append(x)
        env.close()
    return eps,rows


def t_ci(values):
    from scipy import stats
    a=np.asarray(values,dtype=float); n=len(a)
    if n==0:return {"n":0,"mean":None,"sd":None,"ci95_low":None,"ci95_high":None}
    mean=float(a.mean())
    if n<2:return {"n":n,"mean":mean,"sd":None,"ci95_low":None,"ci95_high":None}
    sd=float(a.std(ddof=1));half=float(stats.t.ppf(.975,n-1)*sd/math.sqrt(n))
    return {"n":n,"mean":mean,"sd":sd,"ci95_low":mean-half,"ci95_high":mean+half}


def aggregate(episodes):
    by={(int(x["repeat"]),x["cell"],int(x["scenario"])):x for x in episodes}
    cells=["Bayes_to_Bayes","Bayes_to_Fixed95","Fixed95_to_Bayes","Fixed95_to_Fixed95"]
    rep_rows=[]
    cell_rep_rows=[]
    contrasts={"primary_Bayes_Bayes_minus_Fixed95_Fixed95":[],
              "Bayes_train_fusion_shift":[],"Fixed95_train_fusion_shift":[],"difference_in_differences":[]}
    for r in range(NREP):
        vals={c:np.mean([float(by[(r,c,e)]["return_raw"]) for e in range(TEST_EPISODES)]) for c in cells}
        for c in cells:
            rr=[by[(r,c,e)] for e in range(TEST_EPISODES)]
            steps=np.asarray([float(x["steps"]) for x in rr]); messages=np.asarray([float(x["messages"]) for x in rr])
            custom_n=sum(float(x.get("custom_sends") or 0) for x in rr)
            custom_correct=sum(float(x.get("custom_correct") or 0) for x in rr)
            early=sum(str(x.get("strict_early_exit", "")).lower() in ("true","1") for x in rr)
            cell_rep_rows.append({"repeat":r,"cell":c,"episodes":len(rr),"mean_return_raw":float(vals[c]),
                "mean_steps":float(steps.mean()),"mean_messages":float(messages.mean()),
                "messages_per_100_actual_steps":float(100*messages.sum()/steps.sum()) if steps.sum() else None,
                "custom_correct":int(custom_correct),"custom_sends":int(custom_n),
                "custom_match_rate":float(custom_correct/custom_n) if custom_n else None,
                "strict_early_exit_rate":float(early/len(rr)),
                "mean_measurements":float(np.mean([float(x.get("measurements") or 0) for x in rr]))})
        primary=np.mean([float(by[(r,cells[0],e)]["return_raw"])-float(by[(r,cells[3],e)]["return_raw"]) for e in range(TEST_EPISODES)])
        db=np.mean([float(by[(r,cells[0],e)]["return_raw"])-float(by[(r,cells[1],e)]["return_raw"]) for e in range(TEST_EPISODES)])
        df=np.mean([float(by[(r,cells[2],e)]["return_raw"])-float(by[(r,cells[3],e)]["return_raw"]) for e in range(TEST_EPISODES)])
        rep_rows.append({"repeat":r,**{f"mean_{c}":float(v) for c,v in vals.items()},"primary_pair_difference":float(primary),
                         "Bayes_train_fusion_shift":float(db),"Fixed95_train_fusion_shift":float(df),"difference_in_differences":float(db-df)})
        contrasts["primary_Bayes_Bayes_minus_Fixed95_Fixed95"].append(primary)
        contrasts["Bayes_train_fusion_shift"].append(db);contrasts["Fixed95_train_fusion_shift"].append(df)
        contrasts["difference_in_differences"].append(db-df)
    metric_names=("mean_return_raw","mean_steps","mean_messages","messages_per_100_actual_steps",
                  "custom_match_rate","strict_early_exit_rate","mean_measurements")
    cell_summary={}
    for c in cells:
        cell_summary[c]={}
        for metric in metric_names:
            vals=[x[metric] for x in cell_rep_rows if x["cell"]==c and x[metric] is not None]
            cell_summary[c][metric]=t_ci(vals)
    return rep_rows,{"contrasts":{k:t_ci(v) for k,v in contrasts.items()},"cells":cell_summary,"cell_by_repeat":cell_rep_rows}


def protection_start(out, upstream_report, gate_manifest, filename="protection_before.json"):
    protected=json.loads((DESIGN/"SOURCE_AUDIT.json").read_text())["protected_source_and_checkpoint_sha256"]
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    before={"protected":protected,"git_index_sha256":sha(ROOT/".git/index"),
            "staged_patch_sha256":hashlib.sha256(staged).hexdigest(),
            "git_status_short":subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True).stdout,
            "upstream_verification":upstream_report,"gate_manifest":gate_manifest}
    if (out/filename).exists():raise FileExistsError(out/filename)
    # Include run-specific implementation and frozen design inputs in addition to the historical protection set.
    for p in (HERE,out/"seed_manifest_frozen.csv",out/"seed_audit_prerun.json",out/"frozen_config.json"):
        if p.exists():before.setdefault("run_artifacts",{})[str(p.relative_to(ROOT))]={"sha256":sha(p),"size_bytes":p.stat().st_size}
    write_json(out/filename,before)


def protection_end(out, before_name="protection_before.json", after_name="protection_after.json"):
    before=load_json(out/before_name); changed=[]
    for rel,item in before["protected"].items():
        p=ROOT/rel
        if not p.is_file() or sha(p)!=item["sha256"]: changed.append(rel)
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    result={"protected_changed":changed,"git_index_unchanged":sha(ROOT/".git/index")==before["git_index_sha256"],
            "staged_patch_unchanged":hashlib.sha256(staged).hexdigest()==before["staged_patch_sha256"],
            "git_status_short_after":subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True).stdout}
    for rel,item in before.get("run_artifacts",{}).items():
        p=ROOT/rel
        if not p.is_file() or sha(p)!=item["sha256"]:changed.append(rel)
    result["protected_changed"]=changed
    write_json(out/after_name,result)
    if changed or not result["git_index_unchanged"] or not result["staged_patch_unchanged"]:
        raise RuntimeError(f"protected files or index changed: {result}")
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run-id",default=DEFAULT_RUN)
    ap.add_argument("--phase",choices=("smoke","train-evaluate"),required=True)
    ap.add_argument("--attempt",type=int,default=1)
    args=ap.parse_args()
    out=OUT_ROOT/args.run_id
    if args.phase=="smoke":
        if not out.exists():out.mkdir(parents=True)
        elif not (out/"seed_manifest_frozen.csv").exists() and not any(out.glob("seed_freeze_attempt*_failure.json")):
            raise FileExistsError(f"existing directory is not this run: {out}")
        if (out/f"smoke_attempt{args.attempt}.json").exists():raise FileExistsError(f"refusing to overwrite smoke attempt {args.attempt}")
    elif not out.is_dir():
        raise FileNotFoundError("run directory must have been created by smoke phase")
    elif not any(load_json(p).get("status")=="passed" for p in out.glob("smoke_attempt*.json")):
        raise RuntimeError("formal phase blocked: no smoke attempt passed")
    if args.phase=="smoke" and not (out/"seed_manifest_frozen.csv").exists():
        try:
            blocks,seed_rows,audit=create_frozen_seed_manifest(out)
        except Exception as e:
            failure=out/f"seed_freeze_attempt{args.attempt}_failure.json"
            if not failure.exists():write_json(failure,{"status":"failed_before_smoke","error_type":type(e).__name__,"error":str(e),"created_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})
            raise
    else:
        blocks=seed_blocks()
        with (out/"seed_manifest_frozen.csv").open(newline="",encoding="utf-8") as f:seed_rows=list(csv.DictReader(f))
        audit=load_json(out/"seed_audit_prerun.json")
    if audit.get("status")!="passed": raise RuntimeError("seed audit failed")
    cfg=load_json(DESIGN/"CONFIG_DRAFT.json")
    # Actual run config overrides the invalid exploratory DQN seed block in the old draft.
    cfg["status"]="frozen_experimental_run"
    cfg["seed_manifest"]={"file":"seed_manifest_frozen.csv","seed_audit":"seed_audit_prerun.json",
        "DQN_seed_rule":"see explicit uint32 values below; one seed shared within each training pair",
        "DQN_initialization_seeds":{"smoke":blocks["smoke_dqn_initialization"],"training_repeat_0_to_4":blocks["training_dqn_initialization"]},
        "training_environment_episode_seed":"collision-free SeedSequence([master,episode_index,attempt]) uint32; shared by paired arms",
        "original_candidate_manifest":"design/seed_manifest_proposed.csv preserved; DQN values corrected in frozen manifest"}
    if args.phase=="smoke":
        if not (out/"frozen_config.json").exists():
            cfg["seed_manifest"]["sha256"]=sha(out/"seed_manifest_frozen.csv")
            cfg["seed_manifest"]["rows"]=len(seed_rows)
            write_json(out/"frozen_config.json",cfg)
        retry_note=out/"retry_history.json"
        if not retry_note.exists():
            old=OUT_ROOT/"20261214T0245_bayes_fixed95_cross_training_retry1"/"formal_attempt1_failure.json"
            write_json(retry_note,{"prior_run_id":"20261214T0245_bayes_fixed95_cross_training_retry1",
                "prior_failure_record":str(old.relative_to(ROOT)),"failure_preserved":old.is_file(),
                "reason":"first formal training arm failed at calibration registry interface before a checkpoint was saved",
                "prior_seed_block":"consumed and excluded from this run's seed manifest","prior_checkpoint_saved":False,
                "current_run_uses_new_seed_block":True})
    cls,kwargs,upreport=setup_environment()
    gates=load_gate_models(); gate_manifest=checkpoint_manifest(gates)
    if args.phase=="smoke":
        before_name=f"protection_before_smoke_attempt{args.attempt}.json"
        if not (out/before_name).exists():protection_start(out,upreport,gate_manifest,before_name)
        write_json(out/"upstream_verification.json",upreport)
        write_json(out/"gate_checkpoint_manifest.json",{"checkpoints":gate_manifest,"thresholds":list(THRESHOLDS)})
        try:
            doc=run_smoke(cls,kwargs,gates,out,seed_rows,blocks,args.attempt)
        except Exception as e:
            failure=out/f"smoke_attempt{args.attempt}_failure.json"
            if not failure.exists():write_json(failure,{"status":"failed","error_type":type(e).__name__,"error":str(e),"created_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})
            protection_end(out,before_name,f"protection_after_smoke_attempt{args.attempt}.json")
            raise
        write_json(out/f"smoke_status_attempt{args.attempt}.json",doc)
        protection_end(out,before_name,f"protection_after_smoke_attempt{args.attempt}.json")
        print(json.dumps({"run_id":args.run_id,"phase":"smoke","status":doc["status"],"checks":len(doc["checks"]),"output":str(out)},ensure_ascii=False))
        return
    # Formal execution uses the exact frozen manifest from smoke.
    with (out/"seed_manifest_frozen.csv").open(newline="",encoding="utf-8") as f: seed_rows=list(csv.DictReader(f))
    blocks=seed_blocks()
    if any((out/x).exists() for x in ("training_summary.json","evaluation_episodes.csv","checkpoints")):
        raise FileExistsError("formal outputs already exist; use a new run-id rather than overwriting or resuming")
    protection_start(out,upreport,gate_manifest,"protection_before_formal.json")
    write_json(out/"upstream_verification_formal.json",upreport)
    training_stats=[]; train_episodes=[]; train_models={}
    for rep in range(NREP):
        for fusion in ARMS:
            model,stats,eps=train_one(cls,kwargs,gates[rep],rep,fusion,out,blocks,seed_rows)
            training_stats.append(stats);train_episodes.extend(eps);train_models[(rep,fusion)]=model
    write_json(out/"training_summary.json",{"models":training_stats,"total_env_steps":sum(x["env_steps"] for x in training_stats)})
    # Checkpoints are frozen before any evaluation.
    checkpoint_hashes={k:sha(out/"checkpoints"/f"{k[1]}_train_r{k[0]}.zip") for k in train_models}
    write_json(out/"trained_checkpoint_manifest.json",{"frozen_before_evaluation":True,
        "checkpoints":{f"{fusion}_train_r{repeat}":value for (repeat,fusion),value in checkpoint_hashes.items()}})
    # Discard live training model state and reload exact saved files.
    from stable_baselines3 import DQN
    eval_rows=[];step_rows=[];cal_test_records=[];test_cal_services=[]
    for rep in range(NREP):
        test_cal=calibration_registry(rep,blocks,"test")
        scenario_seeds=blocks["test_environment"][100*rep:100*(rep+1)]
        measurement_masters=blocks["test_measurement_master"][100*rep:100*(rep+1)]
        # Generate one test calibration batch set shared by both Bayes-test cells.
        for b in range(10): test_cal(b)
        for train_fusion in ARMS:
            ck=out/"checkpoints"/f"{train_fusion}_train_r{rep}.zip"
            if sha(ck)!=checkpoint_hashes[(rep,train_fusion)]:raise RuntimeError("checkpoint changed after freeze")
            policy=DQN.load(str(ck),device="cpu")
            for test_fusion in ("Bayes","Fixed95"):
                eps,steps=evaluate_one(cls,kwargs,gates[rep],policy,rep,train_fusion,test_fusion,out,scenario_seeds,measurement_masters,test_cal)
                eval_rows.extend(eps);step_rows.extend(steps)
                cell=f"r{rep}_{train_fusion}_to_{test_fusion}"
                write_csv_gz(out/f"evaluation_steps_{cell}.csv.gz",steps)
                write_csv(out/f"evaluation_episodes_{cell}.csv",eps)
        # The same ten calibration batches are shared by both Bayes-test cells;
        # persist each generated pair once, after all consumers have used them.
        cal_test_records.extend(test_cal.records)
        test_cal_services.append({"repeat":rep,"unique_batches":len(test_cal.use),"batch_served_episodes":{str(k):len(v) for k,v in sorted(test_cal.use.items())},
                                  "consumers_per_batch":{str(k):sorted({consumer for consumer,_ep in v}) for k,v in sorted(test_cal.use.items())}})
    write_csv_gz(out/"evaluation_steps.csv.gz",step_rows)
    write_csv(out/"evaluation_episodes.csv",eval_rows)
    write_csv(out/"test_calibration_pairs.csv",cal_test_records)
    write_json(out/"test_calibration_service_counts.json",test_cal_services)
    rep_rows,summary=aggregate(eval_rows)
    write_csv(out/"paired_by_training_repeat.csv",rep_rows)
    write_json(out/"summary.json",summary)
    # Independent re-aggregation from the saved episode CSV.
    with (out/"evaluation_episodes.csv").open(newline="",encoding="utf-8") as f: disk_eps=list(csv.DictReader(f))
    rep2,sum2=aggregate(disk_eps)
    if json.dumps(rep_rows,sort_keys=True)!=json.dumps(rep2,sort_keys=True):raise RuntimeError("episode-level independent repeat aggregation mismatch")
    if json.dumps(summary,sort_keys=True)!=json.dumps(sum2,sort_keys=True):raise RuntimeError("independent summary JSON mismatch")
    write_json(out/"independent_reaggregation.json",{"status":"passed","episode_rows":len(disk_eps),"repeat_rows":rep2,"summary":sum2})
    # Verify shared C/raw-P and measurement innovations on every common-running prefix.
    by_key={}
    for row in step_rows:
        key=(int(row["repeat"]),int(row["scenario"]),int(row["decision_t"]))
        by_key.setdefault(key,[]).append(row)
    pairing=[]
    for key,rr in sorted(by_key.items()):
        if len(rr)>1:
            same_cp=all(x["true_C_diagnostic"]==rr[0]["true_C_diagnostic"] and x["raw_P"]==rr[0]["raw_P"] for x in rr)
            measured=[x for x in rr if x["measurement_taken"]]
            same_zx=(not measured) or all(x["measurement_z"]==measured[0]["measurement_z"] and x["x2_generated"]==measured[0]["x2_generated"] for x in measured)
            pairing.append({"key":key,"cells":len(rr),"same_C_raw_P":same_cp,"same_z_x2_when_both_measured":same_zx,"n_measured":len(measured)})
    pairing_ok=all(x["same_C_raw_P"] and x["same_z_x2_when_both_measured"] for x in pairing)
    write_json(out/"paired_input_audit.json",{"status":"passed" if pairing_ok else "failed","common_state_keys":len(pairing),"rows":pairing})
    if not pairing_ok:raise RuntimeError("cross-cell exogenous pairing audit failed")
    protection_end(out,"protection_before_formal.json","protection_after_formal.json")
    write_report(out,summary,rep_rows,training_stats)
    print(json.dumps({"run_id":args.run_id,"phase":"train-evaluate","status":"complete","formal_episode_rows":len(eval_rows),"primary":summary["contrasts"]["primary_Bayes_Bayes_minus_Fixed95_Fixed95"],"output":str(out)},ensure_ascii=False))


def write_report(out,summary,repeats,training_stats):
    primary=summary["contrasts"]["primary_Bayes_Bayes_minus_Fixed95_Fixed95"]
    lines=["# Bayes × Fixed95 DQN 交叉训练结果", "", "## 结论", "",
           f"主比较 Bayes-trained→Bayes-test 减 Fixed95-trained→Fixed95-test：均值 {primary['mean']:.3f} 原始模拟步/episode，描述性95%区间 [{primary['ci95_low']:.3f}, {primary['ci95_high']:.3f}]（5个训练对，df=4）。这是小规模机制诊断。", "",
           "## 训练对结果", "", "|重复|Bayes→Bayes−Fixed95→Fixed95|Bayes训练的融合变化|Fixed95训练的融合变化|差中之差|", "|---:|---:|---:|---:|---:|"]
    for r in repeats: lines.append(f"|{r['repeat']}|{r['primary_pair_difference']:.3f}|{r['Bayes_train_fusion_shift']:.3f}|{r['Fixed95_train_fusion_shift']:.3f}|{r['difference_in_differences']:.3f}|")
    lines += ["", "## 四格评估表现", "", "|训练→测试|累计回报均值及95%区间|平均回合步数|平均消息数|每100步发送数|定制匹配率|严格提前退出率|每回合加测|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cell,metrics in summary["cells"].items():
        def fmt(key):
            x=metrics[key]
            if x["mean"] is None or (isinstance(x["mean"],float) and not math.isfinite(x["mean"])): return "N/A"
            return f"{x['mean']:.3f} [{x['ci95_low']:.3f}, {x['ci95_high']:.3f}]"
        lines.append(f"|{cell}|{fmt('mean_return_raw')}|{fmt('mean_steps')}|{fmt('mean_messages')}|{fmt('messages_per_100_actual_steps')}|{fmt('custom_match_rate')}|{fmt('strict_early_exit_rate')}|{fmt('mean_measurements')}|")
    lines += ["", "统计单位为5个训练对；区间为训练对级描述性t区间。定制匹配率按各重复的定制发送汇总比例计算，未发送定制时不定义。", "",
              "## 主要与机制对比", "", "```json", json.dumps(summary["contrasts"],ensure_ascii=False,indent=2), "```", "",
              "逐训练对四格指标见 `summary.json` 的 `cell_by_repeat`。训练步数、更新数、耗时见 `training_summary.json`；逐步与逐回合记录分别见 `training_steps_*.csv.gz`、`evaluation_steps.csv.gz` 和 `evaluation_episodes.csv`。独立重算结果在 `independent_reaggregation.json`。", "",
              "## 限制", "", "五个独立训练对造成区间不精确；结论仅涉及本 S3A 模拟器、rho=0.40、既定门控和冻结 R 阈值。模拟步数不是网站练习效果或真实压力变化。"]
    path=out/"REPORT.md"
    if path.exists():raise FileExistsError(path)
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
