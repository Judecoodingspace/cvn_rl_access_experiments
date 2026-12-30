#!/usr/bin/env python3
"""Table VII Panel B (N=15, M=10, 77-dim) Dyna-ESN 4-Arm Ablation & 77-dim CPU Timing Benchmark.

Strictly reuses:
  - Environment, frozen predictors, seeds, and evaluation accounting from ablation_runner.py
  - Registered readout_free Dyna-ESN hyperparameters from configs/r2c3_dyna_esn_table_v_vi_v1.json
    and configs/r2c3_dyna_esn_short_controls_v2.json
  - 77-dim Dyna-ESN architecture from mobility_v3/dyna.py (64 Q + 64 model reservoirs, 88 model outputs
    = 77 next_obs + 1 reward + 10 OL mask bits), adapted only for N=15 and Table VII Panel B's
    guidance-free mask (power_cap > 0.2, overlay_theta_min=None).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
R5C4_DIR = THIS_DIR.parent
EXP_REPO = THIS_DIR.parents[2]
for p in (str(EXP_REPO / "src"), str(R5C4_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ablation_runner as r5c4
from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.dyna_esn_v1.agent import (
    Adam,
    DynaESN,
    ObservationCodec,
    reservoir_matrix,
    spectral_project,
    target_max,
)
from cvn_rl.experiments.mobility_v3.dyna import MobilityCodec, MobilityDyna
from cvn_rl.experiments.r5c2_v2.environment import STATE
from cvn_rl.experiments.r5c2_v2.physics import generate
from cvn_rl.experiments.r5c2_v2.protocol import read_json
from cvn_rl.simulation.state_builder import feature_slices


def load_registered_dyna_settings() -> dict[str, Any]:
    base_cfg = read_json(EXP_REPO / "configs" / "r2c3_dyna_esn_table_v_vi_v1.json")
    ctrl_cfg = read_json(EXP_REPO / "configs" / "r2c3_dyna_esn_short_controls_v2.json")
    settings = dict(base_cfg["settings"])
    settings.update(ctrl_cfg["variants"]["readout_free"])
    assert settings["hidden_size"] == 64
    assert settings["project_readouts"] is False
    assert settings["observation_scaling"] == "sqrt_d"
    assert settings["semantic_guard"] is False
    return settings


class Ablation77Codec(MobilityCodec):
    """77-dim codec matching Table VII Panel B guidance-free mask (power_cap > 0.2, no OL theta gate)."""

    def __init__(self, underlay_power_cap_min: float = 0.2):
        super().__init__()
        self.underlay_power_cap_min = float(underlay_power_cap_min)

    def project_prediction(self, normalized, current_obs):
        u = np.clip(np.asarray(normalized) * self.root_dim, 0.0, 1.0)
        u[:, 40:42] = 0.0
        u[:, 42:43] = np.rint(u[:, 42:43] * 10.0) / 10.0
        u[:, 54:55] = self.units(current_obs)[:, 54:55]
        u[:, 55:56] = (u[:, 55:56] >= 0.5).astype(float)
        u[:, 56:57] = (u[:, 56:57] >= 0.5).astype(float)
        block = u[:, 30:40].copy()
        u[:, 30:40] = 0.0
        valid = block.max(axis=1) >= 0.5
        rows = np.flatnonzero(valid)
        u[rows, 30 + block[rows].argmax(axis=1)] = 1.0
        u[u[:, 42] == 0.0, 43] = 0.0
        return u / self.root_dim

    def masks_from_units(self, units, ol_bits):
        units = np.asarray(units)
        masks = np.ones((len(units), 21), dtype=bool)
        masks[:, 1::2] = np.asarray(ol_bits, dtype=bool)
        masks[:, 2::2] = units[:, 57:67] > self.underlay_power_cap_min
        masks[:, 1:] &= units[:, 42:43] > 0.0
        return masks


class Ablation77Dyna(MobilityDyna):
    """Exact readout_free 77-dim Dyna-ESN for N vehicles and M=10 channels."""

    name = "dyna_esn_77dim_ablation"

    def __init__(self, num_vehicles: int, seed: int, settings: dict[str, Any], underlay_power_cap_min: float = 0.2):
        self.m, self.n, self.seed, self.d, self.actions = 10, int(num_vehicles), int(seed), 77, 21
        self.settings = dict(settings)
        if settings["semantic_guard"] or settings["project_readouts"] or settings["observation_scaling"] != "sqrt_d":
            raise ValueError("unregistered Dyna B configuration")
        self.codec = Ablation77Codec(underlay_power_cap_min=underlay_power_cap_min)
        self.rng = np.random.default_rng(self.seed)
        h = int(settings["hidden_size"])
        self.win = reservoir_matrix(self.rng, h, 77, settings["q_input_norm"], True)
        self.wrec = reservoir_matrix(self.rng, h, h, settings["q_recurrent_norm"], True)
        self.ein = reservoir_matrix(self.rng, h, 98, settings["model_input_norm"])
        self.erec = reservoir_matrix(self.rng, h, h, settings["model_recurrent_norm"])
        self.wq = self.rng.normal(0.0, 0.01, (21, h))
        self.we = self.rng.normal(0.0, 0.01, (88, h))
        spectral_project(self.we, settings["model_output_norm"])
        self.target = self.wq.copy()
        self.q_optimizer, self.e_optimizer = Adam.zeros(self.wq), Adam.zeros(self.we)
        self.hq, self.he = np.zeros((self.n, h)), np.zeros((self.n, h))
        self.buffer, self.last = [], None
        self.eval_mode = False
        self.env_steps = self.blocks = self.unique_real_seen = 0
        self.generated = self.accepted = self.real_presentations = self.synthetic_presentations = 0
        self.model_seconds = self.q_seconds = 0.0
        self.last_block_diagnostics = None

    def set_eval_mode(self, flag: bool) -> None:
        self.eval_mode = bool(flag)

    def observe_batch(self, obs, actions, rewards, next_obs, done, infos, next_infos) -> None:
        self.observe(actions, rewards, next_obs, done, next_infos)

    def param_counts(self) -> dict[str, int]:
        inference_q = int(self.win.size + self.wrec.size + self.wq.size)
        trainable = int(self.wq.size + self.we.size)
        stored_training = int(
            self.win.size + self.wrec.size + self.wq.size + self.target.size
            + self.ein.size + self.erec.size + self.we.size
        )
        return {
            "obs_dim": self.d,
            "num_actions": self.actions,
            "inference_policy_params": inference_q,
            "trainable_params": trainable,
            "stored_training_params": stored_training,
            "q_readout_params": int(self.wq.size),
            "model_readout_params": int(self.we.size),
        }


def esn_ddqn_param_counts(agent) -> dict[str, int]:
    reservoir = int(agent.win.size + agent.wres.size) if getattr(agent, "esn", False) else 0
    q_params = sum(int(p.numel()) for p in agent.q_net.parameters())
    trainable = sum(int(p.numel()) for p in agent.q_net.parameters() if p.requires_grad)
    target_trainable = sum(int(p.numel()) for p in agent.target_net.parameters() if p.requires_grad)
    inference_q = reservoir + q_params
    stored_training = inference_q + target_trainable
    return {
        "obs_dim": int(agent.input_dim),
        "num_actions": int(agent.num_actions),
        "inference_policy_params": inference_q,
        "trainable_params": trainable,
        "stored_training_params": stored_training,
    }


def benchmark_77dim_cpu(entry: dict[str, Any], dqi_model, ref_mbps: float, dyna_settings: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    # Sanity check 66-dim theoretical formulas matching Section V-K
    assert (128 * 66 + 128 * 128 + (128 + 66 + 1) * 21) == 28927
    assert ((128 + 66 + 1) * 21) == 4095
    assert (64 * 66 + 64 * 64 + 64 * 21) == 9664
    assert (64 * 21 + 64 * 67) == 5632

    bench_out: dict[str, Any] = {
        "protocol": "single-thread CPU, 20 warm-up + 300 measured batches x 5 runs",
        "reference_66dim_verified": {
            "esn_ddqn": {"inference": 28927, "trainable": 4095, "stored": 33022},
            "dyna_esn": {"inference": 9664, "trainable": 5632, "stored": 24960},
        },
        "configs": {},
    }

    for n_vt in (15, 10):
        e = dict(entry)
        e["rl_num_vehicles"] = n_vt
        bundle = generate(e, 990100 + n_vt, 400, n_vt, "timing_77dim")
        trace, _, _ = r5c4.prepare_trace_for_bundle(bundle, e, dqi_model)
        env = r5c4.AblationPhysicalAccessEnv(trace, r5c4.make_env_config(e, "full", ref_mbps), bundle, "full")
        obs, infos = env.reset()
        assert obs.shape == (n_vt, 77), f"Expected ({n_vt}, 77), got {obs.shape}"

        esn = create_shared_agent("proposed_esn_ddqn", 10, n_vt, 1, r5c4.controller_settings("proposed_esn_ddqn"))
        esn.device = torch.device("cpu")
        esn._ensure_initialized(obs)
        esn.set_eval_mode(True)
        esn_counts = esn_ddqn_param_counts(esn)
        assert esn_counts["inference_policy_params"] == 30566, esn_counts
        assert esn_counts["trainable_params"] == 4326, esn_counts
        assert esn_counts["stored_training_params"] == 34892, esn_counts

        dyna = Ablation77Dyna(n_vt, 1, dyna_settings, underlay_power_cap_min=0.2)
        dyna.set_eval_mode(True)
        dyna_counts = dyna.param_counts()
        assert dyna_counts["inference_policy_params"] == 10368, dyna_counts
        assert dyna_counts["trainable_params"] == 6976, dyna_counts
        assert dyna_counts["stored_training_params"] == 27712, dyna_counts

        per_method = {}
        for mname, agent, counts in (
            ("proposed_esn_ddqn", esn, esn_counts),
            ("dyna_esn", dyna, dyna_counts),
        ):
            run_policy_means, run_local_means = [], []
            all_policy, all_local = [], []
            for _run in range(5):
                agent.reset_episode()
                pol_ms, loc_ms = [], []
                for idx in range(320):
                    t0 = time.perf_counter_ns()
                    o = env._observations()
                    inf = env.agent_infos()
                    t1 = time.perf_counter_ns()
                    agent.select_actions(o, inf)
                    t2 = time.perf_counter_ns()
                    if idx >= 20:
                        loc_ms.append((t2 - t0) / 1e6)
                        pol_ms.append((t2 - t1) / 1e6)
                run_policy_means.append(float(np.mean(pol_ms)))
                run_local_means.append(float(np.mean(loc_ms)))
                all_policy.extend(pol_ms)
                all_local.extend(loc_ms)
            per_method[mname] = {
                "params": counts,
                "policy_only_mean_ms": float(np.mean(run_policy_means)),
                "policy_only_sd_ms": float(np.std(run_policy_means, ddof=1)),
                "policy_only_p95_ms": float(np.quantile(all_policy, 0.95)),
                "local_decision_mean_ms": float(np.mean(run_local_means)),
                "local_decision_sd_ms": float(np.std(run_local_means, ddof=1)),
                "local_decision_p95_ms": float(np.quantile(all_local, 0.95)),
            }
        bench_out["configs"][f"N{n_vt}_M10_d77"] = per_method
        print(
            f"[TIMING N={n_vt}, M=10, d=77] "
            f"ESN-DDQN policy={per_method['proposed_esn_ddqn']['policy_only_mean_ms']:.6f} ms "
            f"(params inf={esn_counts['inference_policy_params']}, tr={esn_counts['trainable_params']}, st={esn_counts['stored_training_params']}) | "
            f"Dyna-ESN policy={per_method['dyna_esn']['policy_only_mean_ms']:.6f} ms "
            f"(params inf={dyna_counts['inference_policy_params']}, tr={dyna_counts['trainable_params']}, st={dyna_counts['stored_training_params']})",
            flush=True,
        )
    return bench_out


def verify_physical_hash_against_r5c4(seed: int, train_hash: str, eval_hashes: list[str]) -> str:
    ref_path = R5C4_DIR / "formal_outputs" / "runs" / f"proposed_esn_ddqn__full__s{seed}" / "result.json"
    if not ref_path.is_file():
        return "no_local_r5c4_formal_run_found"
    ref = read_json(ref_path)
    if ref.get("train_physical_hash") != train_hash:
        raise AssertionError(f"Train physical hash mismatch for seed {seed}")
    if ref.get("eval_physical_hashes") != eval_hashes:
        raise AssertionError(f"Eval physical hashes mismatch for seed {seed}")
    return "exact_match_with_r5c4_esn_ddqn"


def run_ablation(
    out_dir: Path,
    seeds: list[int],
    arms: list[str],
    train_slots: int,
    eval_slots: int,
    eval_episodes: int,
    resume: bool,
    mode: str,
    skip_timing: bool = False,
    skip_aggregate: bool = False,
) -> None:
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    dyna_settings = load_registered_dyna_settings()
    entry = r5c4.base_entry(
        num_vehicles=15,
        num_channels=10,
        arrival_probability=0.35,
        prediction_update_slots=1,
        dqi_update_slots=10,
    )
    dqi_model, ref_mbps, t00_info = r5c4.load_frozen_dqi(device="cpu")
    warmup = 250

    if not skip_timing:
        timing = benchmark_77dim_cpu(entry, dqi_model, ref_mbps, dyna_settings)
        r5c4.save_json(out_dir / "timing_77dim.json", timing)

        r5c4.save_json(
            out_dir / "protocol_meta.json",
            {
                "mode": mode,
                "controller": "dyna_esn",
                "obs_dim": 77,
                "num_vehicles": 15,
                "num_channels": 10,
                "arrival_probability": 0.35,
                "train_slots": train_slots,
                "eval_slots": eval_slots,
                "eval_episodes": eval_episodes,
                "warmup_slots": warmup,
                "dqi_model_sha256": t00_info["model_sha256"],
                "occ_model_sha256": r5c4.OCC_EXPECTED_SHA256,
                "dyna_settings": dyna_settings,
            },
        )

    for s in seeds:
        pending = [
            arm
            for arm in arms
            if not (resume and (out_dir / "runs" / f"dyna_esn__{arm}__s{s}" / "result.json").is_file())
        ]
        if not pending:
            print(f"[seed={s}] Already completed (resume=True), skipping.", flush=True)
            continue

        split_tr = "formal_train" if mode == "formal" else "pilot_train"
        split_ev = "formal_eval" if mode == "formal" else "pilot_eval"
        train_b = generate(entry, s, train_slots, 15, split_tr)
        train_tr, _, _ = r5c4.prepare_trace_for_bundle(train_b, entry, dqi_model)
        eval_bs = [
            generate(entry, 600000 + s * 100 + ep, warmup + eval_slots, 15, split_ev)
            for ep in range(eval_episodes)
        ]
        eval_trs = [r5c4.prepare_trace_for_bundle(b, entry, dqi_model)[0] for b in eval_bs]

        hash_check = (
            verify_physical_hash_against_r5c4(s, train_b.physical_hash(), [b.physical_hash() for b in eval_bs])
            if mode == "formal"
            else "pilot_mode"
        )

        for arm in pending:
            run_dir = out_dir / "runs" / f"dyna_esn__{arm}__s{s}"
            t0 = time.perf_counter()
            env = r5c4.AblationPhysicalAccessEnv(train_tr, r5c4.make_env_config(entry, arm, ref_mbps), train_b, arm)
            agent = Ablation77Dyna(15, s, dyna_settings, underlay_power_cap_min=0.2)
            obs, infos = env.reset()
            agent.set_eval_mode(False)
            agent.reset_episode()
            block_slots = int(dyna_settings["block_slots"])
            for step_idx in range(1, train_slots + 1):
                actions = agent.select_actions(obs, infos)
                nxt, reward, done, _ = env.step(actions)
                ni = env.agent_infos()
                agent.observe_batch(obs, actions, reward, nxt, done, infos, ni)
                if step_idx % block_slots == 0:
                    agent.train_block()
                obs, infos = nxt, ni
            expected_blocks = train_slots // block_slots
            assert agent.blocks == expected_blocks, f"Dyna-ESN expected {expected_blocks} blocks, got {agent.blocks}"
            train_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            ev = r5c4.evaluate_policy(agent, eval_bs, entry, dqi_model, ref_mbps, arm, warmup, eval_traces=eval_trs)
            eval_s = time.perf_counter() - t1

            # Zero-retrain frozen replay check on first eval episode
            result = {
                "controller": "dyna_esn",
                "arm": arm,
                "seed": s,
                "train_slots": train_slots,
                "eval_episodes": eval_episodes,
                "eval_slots": eval_slots,
                "train_seconds": train_s,
                "eval_seconds": eval_s,
                "train_physical_hash": train_b.physical_hash(),
                "eval_physical_hashes": [b.physical_hash() for b in eval_bs],
                "physical_hash_check": hash_check,
                "dyna_blocks": int(agent.blocks),
                "dyna_generated": int(agent.generated),
                "dyna_accepted": int(agent.accepted),
                "param_counts": agent.param_counts(),
                **ev,
            }
            r5c4.save_json(run_dir / "result.json", result)
            if not skip_aggregate:
                r5c4.aggregate_formal_results(out_dir)
            del env, agent
            gc.collect()
            print(
                f"  [{mode.upper()}] dyna_esn | {arm:15s} | s={s} | train={train_s:5.1f}s | eval={eval_s:4.1f}s | "
                f"G={result['per_vt_goodput_mbps']:.2f} Mbps | PLR={result['plr']*100:5.1f}% | "
                f"V_PU={result['pu_access_violation_rate']*100:5.2f}% | "
                f"PU_act={result['pu_active_interference_rate']*100:5.2f}% | "
                f"CL={result['contention_loss_rate']*100:4.1f}%",
                flush=True,
            )
        del train_b, train_tr, eval_bs, eval_trs
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "formal"], default="pilot")
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--arms", type=str, default=",".join(r5c4.ARMS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--skip-aggregate", action="store_true")
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if args.mode == "pilot":
        seeds = [int(x) for x in (args.seeds or "1,2").split(",")]
        out_dir = THIS_DIR / "pilot_outputs"
        run_ablation(out_dir, seeds, arms, 2000, 1000, 2, args.resume, "pilot", args.skip_timing, args.skip_aggregate)
    else:
        seeds = [int(x) for x in (args.seeds or "1,2,3,4,5").split(",")]
        out_dir = THIS_DIR / "formal_outputs"
        run_ablation(out_dir, seeds, arms, 30000, 5000, 5, args.resume, "formal", args.skip_timing, args.skip_aggregate)
    if not args.skip_aggregate:
        r5c4.aggregate_formal_results(out_dir)


if __name__ == "__main__":
    main()
