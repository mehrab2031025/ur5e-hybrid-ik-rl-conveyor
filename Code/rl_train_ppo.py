"""
rl_train_ppo.py  — final thesis version
═══════════════════════════════════════════════════════════════════════════════
PPO staged curriculum training for the conveyor-belt grasping thesis.

Curriculum stages (belt speed increases each stage):
  Stage 1 : 0.05 m/s
  Stage 2 : 0.10 m/s
  Stage 3 : 0.15 m/s
  Stage 4 : 0.20 m/s
  Stage 5 : 0.25 m/s

Each stage loads weights from the previous stage (curriculum learning).
Episodes have NO step-count timeout — they run until GRASP+PLACE or MISS.

Usage
─────
  python rl_train_ppo.py                        # all 5 stages headless
  python rl_train_ppo.py --render               # watch live
  python rl_train_ppo.py --stages 1             # only stage 1 (test run)
  python rl_train_ppo.py --stages 1 --steps 20000 --render   # quick test
  python rl_train_ppo.py --resume               # continue from checkpoints

Output
──────
  models/ppo/stage1_model.zip  …  stage5_model.zip
  models/ppo/best_model.zip            ← best eval checkpoint overall
  training_curves/ppo_episodes.csv     ← every episode row (for box plots)
  training_curves/ppo_stage{N}.csv     ← rolling reward per stage
  results/ppo_stage_summary.csv        ← per-stage metrics table
  results/ppo_jumps.csv                ← one row per Y-jump (recovery-envelope analysis)
  results/ppo_meta.json                ← full training metadata
  logs/ppo/stage{N}/                   ← TensorBoard
"""

import os
import argparse
import csv
import time
import json
import numpy as np
from collections import deque

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor   import Monitor
from stable_baselines3.common.vec_env   import DummyVecEnv
from stable_baselines3.common.utils import set_random_seed
from rl_grasp_env import ConveyorGraspEnv

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
XML_PATH        = os.path.join(os.path.dirname(__file__), "lab_env.xml")
MODELS_DIR      = os.path.join(os.path.dirname(__file__), "models", "ppo")
LOGS_DIR        = os.path.join(os.path.dirname(__file__), "logs",   "ppo")
CURVES_DIR      = os.path.join(os.path.dirname(__file__), "training_curves")
RESULTS_DIR     = os.path.join(os.path.dirname(__file__), "results")

BELT_STAGES     = [0.1, 0.15, 0.20, 0.25, 0.30]   # m/s — one per stage
STEPS_PER_STAGE = 100_000                            # default timesteps/stage
DELTA_CAPS = []   # 0.015 rad/step is about the UR5e's 3.14 rad/s limit
EVAL_FREQ       = 5_000                              # eval every N timesteps
N_EVAL_EPS      = 20                                 # episodes per eval
IK_CSV = None   # set from --ik-csv in the main block

# ══════════════════════════════════════════════════════════════════════════════
# EPISODE LOGGING CALLBACK
# ══════════════════════════════════════════════════════════════════════════════
class EpisodeLogCallback(BaseCallback):
    """
    Prints one line per episode to console.
    Writes every episode to ppo_episodes.csv (for box plots, distributions).
    Writes rolling stats to ppo_stage{N}.csv (for learning curves).
    """

    def __init__(self, stage: int, belt_speed: float,
                 episode_csv: str, stage_csv: str, jump_csv: str = None,
                 target_sr: float = None, window: int = 50, confirm_eps: int = 30):
        super().__init__(verbose=0)
        self.stage       = stage
        self.belt_speed  = belt_speed
        self.episode_csv = episode_csv
        self.stage_csv   = stage_csv
        self.jump_csv    = jump_csv
        self._ep         = 0
        self._rewards    = []
        self._lengths    = []
        self._successes  = 0
        self.target_sr = target_sr
        self._window = window
        self.confirm_eps = confirm_eps
        self._recent = deque(maxlen=window)
        self._next_check = 0
        self._stop = False
        self.reached = False
        self._start_ts = 0

        # Episode CSV — open in append mode so all stages go to one file
        ep_exists = os.path.exists(episode_csv) and os.path.getsize(episode_csv) > 0
        self._ef  = open(episode_csv, "a", newline="")
        self._ew  = csv.writer(self._ef)
        if not ep_exists:
            self._ew.writerow(["stage", "belt_speed", "episode", "timestep",
                                "reward", "ep_length", "outcome",
                                "dist", "object"])

        # Stage rolling CSV — fresh per stage
        self._sf = open(stage_csv, "w", newline="")
        self._sw = csv.writer(self._sf)
        self._sw.writerow(["stage", "belt_speed", "timestep", "episode",
                            "mean_reward_50ep", "success_rate_50ep"])

        # Jump CSV — append mode, one row per jump, for the recovery-envelope
        # analysis (jump magnitude vs. remaining distance to sensor vs. outcome)
        self._jf = None
        self._jw = None
        if self.jump_csv is not None:
            jp_exists = os.path.exists(jump_csv) and os.path.getsize(jump_csv) > 0
            self._jf  = open(jump_csv, "a", newline="")
            self._jw  = csv.writer(self._jf)
            if not jp_exists:
                self._jw.writerow(["stage", "belt_speed", "episode", "timestep",
                                    "jump_index", "magnitude", "remaining_x",
                                    "outcome", "object"])

    def _on_training_start(self):
        self._start_ts = self.num_timesteps

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            ep = info.get("episode")
            if ep is None:
                continue

            self._ep    += 1
            r            = ep["r"]
            l            = ep["l"]
            grasped      = info.get("grasped",  False)
            placed       = info.get("placed",   False)
            obj_x        = info.get("obj_x",    0.0)
            dist         = info.get("dist",     0.0)
            obj_name     = info.get("active_object", "?")
            jumps        = info.get("jumps",    [])

            if placed:
                outcome = "PLACE"
                sym     = "✓✓"
                self._successes += 1
            elif grasped:
                outcome = "GRAB"
                sym     = "✓ "
                self._successes += 1
            elif jumps and jumps[-1].get("outcome") == "stuck":
                outcome = "STUCK"
                sym     = "⏱ "
            else:
                outcome = "MISS"
                sym     = "✗ "

            self._rewards.append(r)
            self._lengths.append(l)

            self._recent.append(1 if outcome in ("PLACE", "GRAB") else 0)
            if (self.target_sr is not None and not self._stop
                    and len(self._recent) == self._window
                    and self._ep >= self._next_check
                    and 100.0 * sum(self._recent) / self._window >= self.target_sr):
                ev = evaluate(self.model, self.belt_speed, self.confirm_eps,
                              base_seed=50_000 + self._ep)
                print(f"  confirm check: {ev['success_rate']:.0f}% on "
                      f"{self.confirm_eps} fixed episodes")
                if ev["success_rate"] >= self.target_sr:
                    self._stop   = True
                    self.reached = True
                    print(f"  ★ Stage {self.stage}: {self.target_sr:.0f}% reached after "
                          f"{self.num_timesteps - self._start_ts:,} steps")
                else:
                    self._next_check = self._ep + 20    # don't re-check for 20 episodes

            # Write one row per jump this episode had, tagged with the final
            # episode outcome, for the recovery-envelope analysis
            if self._jw is not None:
                for i, j in enumerate(jumps):
                    self._jw.writerow([
                        self.stage, self.belt_speed, self._ep,
                        self.num_timesteps, i,
                        round(j.get("magnitude", 0.0), 4),
                        round(j.get("remaining_x", 0.0), 4),
                        j.get("outcome") or outcome.lower(),
                        obj_name,
                    ])
                self._jf.flush()

            sr = 100.0 * self._successes / self._ep
            print(
                f"  [PPO|S{self.stage}|{self.belt_speed}m/s|"
                f"ep{self._ep:04d}] {outcome} {sym}  "
                f"steps={l:>4}  dist={dist:.3f}m  "
                f"reward={r:>+7.3f}  SR={sr:5.1f}%  "
                f"obj={obj_name}"
            )

            # Write episode row
            self._ew.writerow([
                self.stage, self.belt_speed, self._ep,
                self.num_timesteps,
                round(r, 4), l, outcome,
                round(dist, 4), obj_name
            ])
            self._ef.flush()

            # Rolling stats every 10 episodes
            if self._ep % 10 == 0:
                recent   = self._rewards[-50:]
                mean_r   = round(float(np.mean(recent)), 4)
                sr50 = round(100.0 * sum(self._recent) / len(self._recent), 1)
                self._sw.writerow([
                    self.stage, self.belt_speed,
                    self.num_timesteps, self._ep,
                    mean_r, sr50
                ])
                self._sf.flush()

        return not self._stop

    def _on_training_end(self):
        self._ef.close()
        self._sf.close()
        if self._jf is not None:
            self._jf.close()

    def summary(self) -> dict:
        if not self._rewards:
            return {}
        return {
            "stage":        self.stage,
            "belt_speed":   self.belt_speed,
            "episodes":     self._ep,
            "success_rate": round(100.0 * self._successes / max(self._ep, 1), 1),
            "mean_reward":  round(float(np.mean(self._rewards)), 3),
            "std_reward":   round(float(np.std(self._rewards)),  3),
            "mean_steps":   round(float(np.mean(self._lengths)), 1),
            "min_reward":   round(float(np.min(self._rewards)),  3),
            "max_reward":   round(float(np.max(self._rewards)),  3),
        }


# ══════════════════════════════════════════════════════════════════════════════
# PPO MODEL FACTORY
# ══════════════════════════════════════════════════════════════════════════════
def make_ppo(env, log_dir: str) -> PPO:
    return PPO(
        policy          = "MlpPolicy",
        env             = env,
        learning_rate   = 3e-4,
        n_steps         = 256,
        batch_size      = 256,
        n_epochs        = 10,
        gamma           = 0.99,
        gae_lambda      = 0.95,
        clip_range      = 0.2,
        ent_coef        = 0.01,     # encourages exploration
        vf_coef         = 0.5,
        max_grad_norm   = 0.5,
        policy_kwargs   = dict(net_arch=[256, 256]),
        device          = "cpu",    # MLP is faster on CPU
        tensorboard_log = log_dir,
        verbose         = 0,        # our callback handles console output
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING FUNCTION
# ══════════════════════════════════════════════════════════════════════════════
def evaluate(model, belt_speed, n_eps, max_delta=None, base_seed=10_000):
    env = ConveyorGraspEnv(xml_path=XML_PATH, belt_speed=belt_speed,
                           render_mode=None, max_delta=max_delta, ik_csv=IK_CSV)
    ok = placed = coll = clean = 0
    for i in range(n_eps):
        obs, info = env.reset(seed=base_seed + i)   # same episodes for every condition
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            done = term or trunc
        ok     += int(info["placed"])
        placed += int(info["placed"])
        coll   += int(info["collided"])
        clean  += int(info["placed"] and not info["collided"])
    env.close()
    return {"n": n_eps, "success_rate": 100.0 * ok / n_eps, "place_rate": 100.0 * placed / n_eps,
            "collision_rate": 100.0 * coll / n_eps, "clean_rate": 100.0 * clean / n_eps}

def train(stage_indices, steps_per_stage, render, resume, seed=None, eval_episodes=50, target_sr=None):

    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(LOGS_DIR,    exist_ok=True)
    os.makedirs(CURVES_DIR,  exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    episode_csv = os.path.join(CURVES_DIR, "ppo_episodes.csv")
    jump_csv    = os.path.join(RESULTS_DIR, "ppo_jumps.csv")

    # Clear episode/jump CSVs only on fresh run (not resume)
    if not resume and os.path.exists(episode_csv):
        os.remove(episode_csv)
    if not resume and os.path.exists(jump_csv):
        os.remove(jump_csv)

    meta = {"algo": "PPO", "seed": seed,
            "stages": []}
    model    = None
    total_t0 = time.time()
    eval_rows = []
    for stage_num in stage_indices:
        belt_speed = BELT_STAGES[stage_num - 1]

        print(f"\n{'═'*70}")
        print(f"  PPO — Stage {stage_num}/{len(BELT_STAGES)}"
              f"  belt={belt_speed} m/s"
              f"  {steps_per_stage:,} steps")
        print(f"{'═'*70}")

        stage_csv = os.path.join(CURVES_DIR, f"ppo_stage{stage_num}.csv")
        log_dir   = os.path.join(LOGS_DIR, f"stage{stage_num}")
        os.makedirs(log_dir, exist_ok=True)

        # ── Environments ──────────────────────────────────────────────────────
        def make_train_env(spd=belt_speed, rmode="human" if render else None):
            e = ConveyorGraspEnv(
                xml_path    = XML_PATH,
                belt_speed  = spd,
                render_mode = rmode,
                noise_obs   = True, # observation noise for sim-to-real
            )
            return Monitor(e)

        def make_eval_env(spd=belt_speed):
            e = ConveyorGraspEnv(
                xml_path    = XML_PATH,
                belt_speed  = spd,
                render_mode = None,   # eval always headless
                noise_obs   = False,
                ik_csv=IK_CSV,
            )
            return Monitor(e)

        from stable_baselines3.common.vec_env import SubprocVecEnv

        def make_train_env_fn(spd=belt_speed, ik=IK_CSV):
            def _init():
                e = ConveyorGraspEnv(
                    xml_path=XML_PATH,
                    belt_speed=spd,
                    render_mode=None,
                    noise_obs=True,
                    ik_csv=ik,
                )
                return Monitor(e)

            return _init

        train_env = SubprocVecEnv([make_train_env_fn() for _ in range(8)])
        eval_env  = DummyVecEnv([make_eval_env])
        if seed is not None:
            set_random_seed(seed + stage_num)  # python, numpy, torch
            train_env.seed(seed + 1000 * stage_num)  # worker i gets this + i
            eval_env.seed(seed + 1000 * stage_num + 500)

        # ── Build / load / transfer model ─────────────────────────────────────
        stage_path = os.path.join(MODELS_DIR, f"stage{stage_num}_model.zip")
        prev_path  = os.path.join(MODELS_DIR, f"stage{stage_num-1}_model.zip")

        if resume and os.path.exists(stage_path):
            print(f"  Resuming stage {stage_num} from {stage_path}")
            model = PPO.load(stage_path, env=train_env, device="cpu")

        elif model is not None:
            # Transfer weights from previous stage (in-memory)
            print(f"  Transferring weights from stage {stage_num-1} (in-memory)")
            model.set_env(train_env)

        elif stage_num > 1 and os.path.exists(prev_path):
            # Load previous stage from disk
            print(f"  Loading stage {stage_num-1} weights from {prev_path}")
            model = PPO.load(prev_path, env=train_env, device="cpu")

        else:
            # Fresh model for stage 1
            print(f"  Creating fresh PPO model (stage 1)")
            model = make_ppo(train_env, LOGS_DIR)

        # ── Callbacks ─────────────────────────────────────────────────────────
        log_cb = EpisodeLogCallback(
            stage       = stage_num,
            belt_speed  = belt_speed,
            episode_csv = episode_csv,
            stage_csv   = stage_csv,
            jump_csv    = jump_csv,
            target_sr=target_sr,
        )

        eval_cb = EvalCallback(
            eval_env,
            best_model_save_path = MODELS_DIR,
            log_path             = os.path.join(log_dir, "eval"),
            eval_freq            = EVAL_FREQ,
            n_eval_episodes      = N_EVAL_EPS,
            deterministic        = True,
            render               = False,
            verbose              = 0,
        )

        # ── Train ─────────────────────────────────────────────────────────────
        stage_t0 = time.time()
        ts0 = model.num_timesteps
        model.learn(
            total_timesteps     = steps_per_stage,
            callback            = [log_cb, eval_cb],
            reset_num_timesteps = False,  # keep global counter across stages
            tb_log_name         = f"stage{stage_num}",
            progress_bar        = True,
        )
        stage_elapsed = time.time() - stage_t0

        # ── Save stage model ───────────────────────────────────────────────────
        model.save(stage_path.replace(".zip", ""))
        print(f"\n  ✓ Stage {stage_num} complete — {stage_elapsed/60:.1f} min")
        print(f"    Saved : {stage_path}")
        if eval_episodes > 0:
            ev = {"stage": stage_num, "belt_speed": belt_speed}
            ev["hybrid"]  = evaluate(model, belt_speed, eval_episodes)

            if stage_num == stage_indices[-1]:
                for d in DELTA_CAPS:
                    ev[f"cap_{d}"] = evaluate(model, belt_speed, eval_episodes, max_delta=d)
            eval_rows.append(ev)

        # Stage summary
        summary = log_cb.summary()
        summary["train_sec"] = round(stage_elapsed, 1)
        summary["steps_used"] = model.num_timesteps - ts0
        summary["reached"]    = log_cb.reached
        meta["stages"].append(summary)

        print(f"    Success rate : {summary.get('success_rate', '?')}%")
        print(f"    Mean reward  : {summary.get('mean_reward',  '?')}")
        print(f"    Mean steps   : {summary.get('mean_steps',   '?')}")
        print(f"    Steps used   : {summary['steps_used']:,}  (target reached: {log_cb.reached})")

        train_env.close()
        eval_env.close()

    # ── Save metadata and summary CSV ─────────────────────────────────────────
    total_elapsed = time.time() - total_t0
    meta["total_train_sec"] = round(total_elapsed, 1)
    meta["total_train_min"] = round(total_elapsed / 60, 2)

    meta_path = os.path.join(RESULTS_DIR, "ppo_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Write per-stage summary CSV for thesis plots
    summary_csv = os.path.join(RESULTS_DIR, "ppo_stage_summary.csv")
    with open(os.path.join(RESULTS_DIR, "ppo_eval.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "belt_speed", "condition", "n", "success_rate", "place_rate","collision_rate", "clean_rate"])
        for ev in eval_rows:
            for k, v in ev.items():
                if isinstance(v, dict):
                    w.writerow([ev["stage"], ev["belt_speed"], k, v["n"],
                                round(v["success_rate"], 1), round(v["place_rate"], 1),round(v["collision_rate"], 1), round(v["clean_rate"], 1)])
    fieldnames = ["stage", "belt_speed", "episodes", "success_rate",
                  "mean_reward", "std_reward", "mean_steps",
                  "min_reward", "max_reward", "train_sec",
                  "steps_used", "reached"]
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(meta["stages"])

    print(f"\n{'═'*70}")
    print(f"  PPO TRAINING COMPLETE — {total_elapsed/60:.1f} min total")
    print(f"  Best model   : {MODELS_DIR}/best_model.zip")
    print(f"  All episodes : {CURVES_DIR}/ppo_episodes.csv")
    print(f"  Stage summary: {summary_csv}")
    print(f"  Metadata     : {meta_path}")
    print(f"  TensorBoard  : tensorboard --logdir {LOGS_DIR}")
    print(f"{'═'*70}\n")


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="PPO staged curriculum training — conveyor grasping"
    )
    p.add_argument("--stages",  type=int, nargs="+",
                   default=list(range(1, len(BELT_STAGES) + 1)),
                   help="Which stages to run, e.g. --stages 1 2 3")
    p.add_argument("--steps", type=int, default=STEPS_PER_STAGE,
                   help="Max timesteps per stage (a cap when --target-sr is set)")
    p.add_argument("--render",  action="store_true",
                   help="Open MuJoCo viewer during training")
    p.add_argument("--resume",  action="store_true",
                   help="Resume from existing stage checkpoints")
    p.add_argument("--seeds", type=int, nargs="+", default=[None],
                   help="One or more seeds; each is a full training run")
    p.add_argument("--eval-episodes", type=int, default=50,
                   help="Fixed evaluation episodes per condition (0 disables)")
    p.add_argument("--target-sr", type=float, default=None,
                   help="Advance to the next stage once this success rate (%%) is reached")
    p.add_argument("--ik-csv", type=str, default=None,
                   help="IK table CSV to use (default: ik_table.csv)")
    p.add_argument("--tag", type=str, default=None,
                   help="Output folder name, e.g. 5_point_hybrid")
    args = p.parse_args()


    valid = [s for s in args.stages if 1 <= s <= len(BELT_STAGES)]
    if not valid:
        print(f"ERROR: stages must be between 1 and {len(BELT_STAGES)}")
        raise SystemExit(1)

    print(f"\n  PPO Curriculum Training")
    print(f"  Stages     : {valid}")
    print(f"  Speeds     : {[BELT_STAGES[s-1] for s in valid]} m/s")
    print(f"  Steps/stage: {args.steps:,}")
    print(f"  Render     : {args.render}")
    print(f"  Resume     : {args.resume}")
    print(f"  Device     : cpu (MLP policy)\n")

    if args.ik_csv:
        IK_CSV = os.path.abspath(args.ik_csv)
    if args.tag:
        ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.tag)
        MODELS_DIR = os.path.join(ROOT, "models", "ppo")
        LOGS_DIR = os.path.join(ROOT, "logs", "ppo")
        CURVES_DIR = os.path.join(ROOT, "training_curves")
        RESULTS_DIR = os.path.join(ROOT, "results")

    BASE = (MODELS_DIR, LOGS_DIR, CURVES_DIR, RESULTS_DIR)
    for s in args.seeds:
        if s is not None:
            MODELS_DIR, LOGS_DIR, CURVES_DIR, RESULTS_DIR = [
                os.path.join(d, f"seed{s}") for d in BASE]
        train(valid, args.steps, args.render, args.resume, s, args.eval_episodes, args.target_sr)

    if len(args.seeds) > 1:
        T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57,
               6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}
        rows = {}
        for s in args.seeds:
            path = os.path.join(BASE[3], f"seed{s}", "ppo_eval.csv")
            with open(path) as f:
                for r in csv.DictReader(f):
                    rows.setdefault((int(r["stage"]), r["condition"]), []).append(
                        float(r["success_rate"]))
        with open(os.path.join(BASE[3], "ppo_eval_all_seeds.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stage", "condition", "n_seeds", "mean", "std", "ci95"])
            for (st, cond), v in sorted(rows.items()):
                n  = len(v)
                sd = float(np.std(v, ddof=1))
                w.writerow([st, cond, n, round(float(np.mean(v)), 1), round(sd, 1),
                            round(T95[n - 1] * sd / np.sqrt(n), 1)])


