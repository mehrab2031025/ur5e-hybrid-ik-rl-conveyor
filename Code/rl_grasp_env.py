"""
rl_grasp_env.py  — final thesis version
═══════════════════════════════════════════════════════════════════════════════
Gymnasium environment for RL-based conveyor-belt grasping with UR5e.

PIPELINE PER EPISODE
────────────────────
  reset()  → arm returns to TRACKING pose (Y=-0.6, belt center), spawn active
             object at x=-0.85 with random Y in [-0.8,-0.4], IK snaps arm to
             nearest of 20 poses for spawn Y, plan 0-2 random Y-jumps for this
             episode (random target Y, random trigger X along the approach).

  step()   → RL agent applies delta corrections to shoulder_lift / elbow /
             wrist_1 while belt runs at training speed. Each planned jump
             fires when object X reaches its trigger X: if |dY| >= 0.05m,
             arm gets a fresh IK re-snap to the nearest pose at the new Y;
             if |dY| < 0.05m, no re-snap — RL keeps correcting from its
             current pose. Grasp becomes checkable once object X >= SENSOR_X
             (-0.11); grasp fires when X and Y are within GRASP_X_TOL / GRASP_Y_TOL → PLACE (direct,
             no LIFT/HOME) → episode ends. Object at/past MISS_X (0.02)
             without grasp → miss. Object stuck in the grasp window
             [SENSOR_X, MISS_X) for STUCK_TIMEOUT steps without grasping →
             truncated (distinct from miss).

RENDER
──────
  render_mode="human" opens MuJoCo passive viewer. Viewer syncs once per env
  step. Render skip scales with belt speed so motion always looks real-time.

IK TABLE
────────
  Loaded from ik_table.csv in same directory (2/5/10/20-pose tables are swapped in
  for the ablation). Falls back to the built-in 20-pose table if the CSV is missing.
  NOTE: _ik_lookup() linearly interpolates between table rows (np.interp).

OBSERVATION  (13-dim float32)
  [0:6]   arm joint angles (rad)
  [6:9]   grasp sensor world XYZ (m)
  [9:12]  active object world XYZ (m)
  [12]    active object x-velocity (m/s)

ACTION  (3-dim float32, ±MAX_DELTA rad)
  delta corrections for [shoulder_lift, elbow, wrist_1]

REWARD  (sparse, terminal-only; no per-step shaping)
  grasp     : +10   grasp fires (PLACE outcome does not matter)
  miss      : -3    object reached MISS_X without grasp (also glide-miss)
  collision : -6    arm/gripper touched the belt (episode ends)
  stuck     : -10   object sat in the grasp window STUCK_TIMEOUT steps
  timeout   : -10   MAX_EPISODE_STEPS reached
  joint     : -0.1  per RL joint within 0.05 rad of its limit
  Per-step reward is clipped to [-15, 15]. Exactly one terminal term fires per episode.
"""

import os
import csv
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


# ══════════════════════════════════════════════════════════════════════════════
# IK TABLE
# ══════════════════════════════════════════════════════════════════════════════

def _load_ik_csv(csv_path: str):
    if not os.path.exists(csv_path):
        return None
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((float(row["y"]),
                         float(row["shoulder_lift"]),
                         float(row["elbow"]),
                         float(row["wrist_1"])))
    if len(rows) < 2:
        return None
    arr = np.array(rows)
    arr = arr[np.argsort(arr[:, 0])]          # sort by Y ascending
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


# Built-in fallback — new locked 20-pose table (jump-based redesign)
_IK_Y_DEF = np.array([
    -0.8063, -0.7750, -0.7471, -0.7283, -0.7133, -0.6892, -0.6623, -0.6352, -0.6062, -0.5830,
    -0.5679, -0.5448, -0.5151, -0.4970, -0.4772, -0.4621, -0.4461, -0.4273, -0.4128, -0.3965,
], dtype=np.float64)

_IK_SL_DEF = np.array([
    -0.3900, -0.4700, -0.5300, -0.5600, -0.5850, -0.6250, -0.6600, -0.7000, -0.7400, -0.7800,
    -0.7950, -0.8200, -0.8550, -0.8700, -0.8850, -0.8950, -0.9150, -0.9250, -0.9450, -0.9600,
], dtype=np.float64)

_IK_EL_DEF = np.array([
    0.9000, 1.0650, 1.1900, 1.2650, 1.3300, 1.4250, 1.5200, 1.6150, 1.7100, 1.7850,
    1.8350, 1.9050, 1.9900, 2.0450, 2.1000, 2.1400, 2.1850, 2.2350, 2.2750, 2.3200,
], dtype=np.float64)

_IK_W1_DEF = np.array([
    -1.3000, -1.3900, -1.4450, -1.4750, -1.5300, -1.5950, -1.6450, -1.7050, -1.7550, -1.7900,
    -1.8400, -1.8850, -1.9200, -1.9750, -2.0100, -2.0300, -2.0550, -2.0900, -2.1100, -2.1450,
], dtype=np.float64)


# ══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENT
# ══════════════════════════════════════════════════════════════════════════════

class ConveyorGraspEnv(gym.Env):

    metadata = {"render_modes": ["human"], "render_fps": 60}

    # ── Physical constants ────────────────────────────────────────────────────
    BELT_Z        =  0.90
    BELT_Y_MIN    = -0.80
    BELT_Y_MAX    = -0.40
    BELT_X_SPAWN  = -0.85
    SENSOR_X      = -0.11      # grasp becomes checkable from here
    MISS_X        =  0.02      # object at/past this without grasp = miss
    GRASP_RADIUS  =  0.055     # legacy 3D radius, kept only as a hard outer cap
    GRASP_X_TOL   =  0.010     # object X must be within this of sensor X to grasp
    GRASP_Y_TOL   =  0.010     # object Y within this of sensor Y (physical ceiling 0.017: 0.042 half-gap - 0.025 half-width)
    SENSOR_MAX_Z  =  BELT_Z + 0.10
    STUCK_TIMEOUT =  750       # steps object may sit in [SENSOR_X, MISS_X) unGrasped
    BELT_Y_CENTER = -0.60      # TRACKING/idle pose Y
    JUMP_THRESH   =  0.05      # |dY| >= this triggers a fresh IK re-snap
    JUMP_X_MAX    = -0.45      # latest X at which a jump may happen
    MAX_EPISODE_STEPS = 25000
    # ── Action / joint settings ───────────────────────────────────────────────
    MAX_DELTA     = 0.05
    JOINT_NAMES   = ["shoulder_pan_joint","shoulder_lift_joint","elbow_joint",
                     "wrist_1_joint","wrist_2_joint","wrist_3_joint"]
    ACT_NAMES     = ["shoulder_pan","shoulder_lift","elbow",
                     "wrist_1","wrist_2","wrist_3"]
    RL_JOINT_IDX  = [1, 2, 3]   # shoulder_lift, elbow, wrist_1

    ALL_OBJECTS   = ["red_cube","blue_cube","red_cylinder","blue_cylinder"]

    # ── Post-grasp poses ─────────────────────────────────────────────────────
    BIN_POSES = {
        "red_cube":      np.array([-1.63, -1.19, 2.01, -1.76, 3.14, 3.02]),
        "blue_cube":     np.array([1.9, -1.19, 2.01, -1.76, 3.14, 3.02]),
        "red_cylinder":  np.array([-1.07, -1.19, 2.01, -1.76, 3.14, 3.02]),
        "blue_cylinder": np.array([ 1.4, -1.19, 2.01, -1.76, 3.14, 3.02]),
    }

    # ── Reward weights ────────────────────────────────────────────────────────
    W_JOINT_LIM = -0.1
    R_GRASP_SUCCESS = 10.0  # terminal reward: GRASP alone is enough
    R_MISS = -5.0  # mildest terminal penalty
    R_BELT_COLLISION = -10.0  # moderate terminal penalty (checked once at episode end)
    R_TIMEOUT_STUCK = -10.0  # harshest terminal penalty
    # No W_TIME — we want the agent to wait for the object, not rush

    # ── Post-grasp controller ─────────────────────────────────────────────────
    P_KP = 40.0
    P_MAX_DELTA = 1.0  # was 0.08 — faster convergence for the larger place-motion swing
    PLACE_TIMEOUT = 4000  # was 600 — enough steps for P_MAX_DELTA=0.15 to cover the full swing

    def __init__(
        self,
        xml_path:    str   = None,
        belt_speed:  float = 0.05,
        render_mode: str   = None,
        noise_obs:   bool  = False,
        ik_csv:      str   = None,
        max_delta: float = None,
    ):
        super().__init__()

        if xml_path is None:
            xml_path = os.path.join(os.path.dirname(__file__), "lab_env.xml")
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"lab_env.xml not found: {xml_path}")

        self.xml_path    = xml_path
        self.belt_speed  = belt_speed
        self.render_mode = render_mode
        self.noise_obs   = noise_obs
        if max_delta is not None:
            self.MAX_DELTA = float(max_delta)   # instance value overrides the class constant

        # ── IK table ──────────────────────────────────────────────────────────
        if ik_csv is None:
            ik_csv = os.path.join(os.path.dirname(xml_path), "ik_table.csv")
        result = _load_ik_csv(ik_csv)
        if result is not None:
            self._ik_y, self._ik_sl, self._ik_el, self._ik_w1 = result
            print(f"  [IK] Loaded {len(self._ik_y)}-pose table from {ik_csv}")
        else:
            self._ik_y  = _IK_Y_DEF
            self._ik_sl = _IK_SL_DEF
            self._ik_el = _IK_EL_DEF
            self._ik_w1 = _IK_W1_DEF
            print(f"  [IK] Using built-in 20-pose table (ik_table.csv not found)")

        # ── MuJoCo ────────────────────────────────────────────────────────────
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data  = mujoco.MjData(self.model)
        self._cache_ids()

        self._jnt_limits = np.array([
            self.model.jnt_range[self.model.joint(n).id]
            for n in self.JOINT_NAMES
        ])  # (6,2)

        # ── Spaces ────────────────────────────────────────────────────────────
        obs_high = np.array([2*np.pi]*6 + [2.0]*6 + [2.0], dtype=np.float32)
        self.observation_space = spaces.Box(-obs_high, obs_high, dtype=np.float32)
        self.action_space = spaces.Box(
            low  = np.full(3, -self.MAX_DELTA, dtype=np.float32),
            high = np.full(3,  self.MAX_DELTA, dtype=np.float32),
            dtype=np.float32,
        )

        # ── Render skip: scales with belt speed so motion looks real-time ─────
        # At 0.05 m/s sync every step; at 0.25 m/s sync every 5 steps
        self._render_every   = max(1, int(self.belt_speed / 0.05))
        self._render_counter = 0
        self._viewer         = None

        # ── Episode state ─────────────────────────────────────────────────────
        self._active_obj   = None
        self._prev_dist    = None

        self._grasped      = False
        self._placed       = False
        self._phase        = "RL"
        self._weld_eq_id   = None
        self._place_steps  = 0
        self._step_count   = 0
        self._jump_schedule = []   # list of (trigger_x, target_y), ascending trigger_x
        self._cur_y         = None
        self._stuck_steps   = 0
        self._collided      = False
        self._episode_jumps = []   # list of {"magnitude","remaining_x"} for this episode
        self._joint_low = None
        self._joint_high = None
        self._grasp_rel_pos = None  # object position in palm frame, captured at grasp
        self._grasp_rel_mat = None  # object orientation in palm frame, captured at grasp
    # ── ID cache ──────────────────────────────────────────────────────────────
    def _cache_ids(self):
        def jid(n): return self.model.joint(n).id
        def aid(n): return mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        def bid(n): return mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, n)
        def sid(n): return mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, n)

        self._arm_act_ids  = [aid(n) for n in self.ACT_NAMES]
        self._arm_jnt_adrs = [self.model.jnt_qposadr[jid(n)]
                               for n in self.JOINT_NAMES]
        self._obj_body_ids = {n: bid(n) for n in self.ALL_OBJECTS}
        self._obj_qposadr  = {
            n: self.model.jnt_qposadr[jid(f"{n}_joint")]
            for n in self.ALL_OBJECTS
        }
        self._obj_dofadr   = {
            n: self.model.jnt_dofadr[jid(f"{n}_joint")]
            for n in self.ALL_OBJECTS
        }

        arm_body_names = [
            "shoulder_link", "upper_arm_link", "forearm_link",
            "wrist_1_link", "wrist_2_link", "wrist_3_link",
            "gripper_palm", "left_finger", "right_finger",
        ]
        self._arm_geom_ids = set()
        for i in range(self.model.ngeom):
            body_id = self.model.geom_bodyid[i]
            if self.model.body(body_id).name in arm_body_names:
                self._arm_geom_ids.add(i)

        self._belt_geom_ids = set()
        for i in range(self.model.ngeom):
            body_id = self.model.geom_bodyid[i]
            if self.model.body(body_id).name == "belt":
                self._belt_geom_ids.add(i)

        # Belt velocity actuators
        self._belt_act_ids = {}
        for n in self.ALL_OBJECTS:
            a = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_vel")
            if a >= 0:
                self._belt_act_ids[n] = a

        self._sensor_site_id = sid("grasp_sensor_site")
        self._palm_body_id   = bid("gripper_palm")

    # ── IK lookup ─────────────────────────────────────────────────────────────
    def _ik_lookup(self, y: float) -> np.ndarray:
        y  = float(np.clip(y, self.BELT_Y_MIN, self.BELT_Y_MAX))
        sl = float(np.interp(y, self._ik_y, self._ik_sl))
        el = float(np.interp(y, self._ik_y, self._ik_el))
        w1 = float(np.interp(y, self._ik_y, self._ik_w1))
        return np.array([0.0, sl, el, w1, np.pi, 0.0], dtype=np.float64)

    def _ik_bracket(self, y: float):
        """Return (low, high) arrays — the elementwise min/max of the two
        IK-table rows immediately surrounding y — for [shoulder_lift, elbow, wrist_1].
        Used to hard-clip RL's joint range to the coarse-alignment neighborhood."""
        idx = np.searchsorted(self._ik_y, y)
        i_lo = max(0, min(idx - 1, len(self._ik_y) - 2))
        i_hi = i_lo + 1
        row_lo = np.array([self._ik_sl[i_lo], self._ik_el[i_lo], self._ik_w1[i_lo]])
        row_hi = np.array([self._ik_sl[i_hi], self._ik_el[i_hi], self._ik_w1[i_hi]])
        low = np.minimum(row_lo, row_hi)
        high = np.maximum(row_lo, row_hi)
        return low, high
    # ── Arm helpers ───────────────────────────────────────────────────────────
    def _arm_qpos(self) -> np.ndarray:
        return np.array([self.data.qpos[a] for a in self._arm_jnt_adrs])

    def _set_arm_instant(self, q: np.ndarray):
        """Teleport joints + set ctrl targets."""
        for i, adr in enumerate(self._arm_jnt_adrs):
            self.data.qpos[adr] = q[i]
        for i, aid in enumerate(self._arm_act_ids):
            self.data.ctrl[aid] = q[i]

    def _glide_to_ik_pose(self, target_q: np.ndarray, n_steps: int = 150) -> str:
        """Smoothly interpolate the arm's shoulder_lift/elbow/wrist_1 to a new
        IK pose over n_steps physics steps, instead of teleporting instantly.
        The belt keeps moving during the glide (object doesn't pause).
        Returns 'ok' if the glide completed normally, or 'miss' if the object
        crossed MISS_X partway through the glide (a real, intended failure
        mode — a slow re-snap combined with a late jump can genuinely lose
        the object before the arm finishes moving)."""
        start_q = self._arm_qpos().copy()
        for step in range(1, n_steps + 1):
            frac = step / n_steps
            q = start_q * (1 - frac) + target_q * frac
            self._set_arm_ctrl(q)
            self._physics_step()
            self._sync_viewer()
            obj_x = float(self._obj_pos(self._active_obj)[0])
            if obj_x >= self.MISS_X:
                return "miss"
        return "ok"
    def _set_arm_ctrl(self, q: np.ndarray):
        for i, aid in enumerate(self._arm_act_ids):
            self.data.ctrl[aid] = q[i]

    def _p_ctrl_step(self, target: np.ndarray, skip_pan: bool = True):
        q     = self._arm_qpos()
        err   = target - q
        if skip_pan:
            err[0] = 0.0
        delta = np.clip(self.P_KP * err * self.model.opt.timestep,
                        -self.P_MAX_DELTA, self.P_MAX_DELTA)
        self._set_arm_ctrl(q + delta)

    def _at_target(self, target: np.ndarray, thr: float = 0.015) -> bool:
        return bool(np.max(np.abs(target - self._arm_qpos())) < thr)

    # ── Object helpers ────────────────────────────────────────────────────────
    def _obj_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self._obj_body_ids[name]].copy()

    def _obj_vel_x(self, name: str) -> float:
        return float(self.data.qvel[self._obj_dofadr[name]])

    def _sensor_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._sensor_site_id].copy()

    def _park_objects(self):
        """Move all objects far off-scene."""
        for name in self.ALL_OBJECTS:
            adr = self._obj_qposadr[name]
            self.data.qpos[adr:adr+3]   = [10.0, 10.0, -5.0]
            self.data.qpos[adr+3:adr+7] = [1.0, 0.0, 0.0, 0.0]
            dof = self._obj_dofadr[name]
            self.data.qvel[dof:dof+6]   = 0.0

    def _spawn_object(self, name: str, y: float):
        """Place object at spawn X with given Y, perfectly upright."""
        adr = self._obj_qposadr[name]
        self.data.qpos[adr:adr+3]   = [self.BELT_X_SPAWN, y, self.BELT_Z]
        self.data.qpos[adr+3:adr+7] = [1.0, 0.0, 0.0, 0.0]  # upright
        dof = self._obj_dofadr[name]
        self.data.qvel[dof:dof+6]   = 0.0

    def _set_upright(self, name: str):
        """Force object back to upright quaternion (used during warmup)."""
        adr = self._obj_qposadr[name]
        self.data.qpos[adr+3:adr+7] = [1.0, 0.0, 0.0, 0.0]
        dof = self._obj_dofadr[name]
        self.data.qvel[dof+3:dof+6] = 0.0   # zero angular velocity

    def _drive_belt(self, speed: float = None):
        """Set belt ctrl for active object only."""
        if speed is None:
            speed = self.belt_speed
        for name, act_id in self._belt_act_ids.items():
            self.data.ctrl[act_id] = speed if name == self._active_obj else 0.0

    # ── Grasp ─────────────────────────────────────────────────────────────────
    def _try_grasp(self) -> bool:
        if self._grasped:
            return False
        sp = self._sensor_pos()
        op = self._obj_pos(self._active_obj)
        r = float(self.model.site_size[self._sensor_site_id][0])  # sphere radius from the XML
        gid = self.model.body_geomadr[self._obj_body_ids[self._active_obj]]
        size = self.model.geom_size[gid]
        d = np.abs(sp - op)
        if self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
            touching = d[0] <= size[0] + r and d[1] <= size[1] + r and d[2] <= size[2] + r
        else:  # cylinder: size = (radius, half-length)
            touching = np.hypot(d[0], d[1]) <= size[0] + r and d[2] <= size[1] + r
        if touching:
            # Record the object's pose in the palm frame at the exact moment of detection
            palm_pos = self.data.xpos[self._palm_body_id].copy()
            palm_xmat = self.data.xmat[self._palm_body_id].reshape(3, 3).copy()
            obj_id = self._obj_body_ids[self._active_obj]
            obj_pos = self.data.xpos[obj_id].copy()
            obj_xmat = self.data.xmat[obj_id].reshape(3, 3).copy()
            self._grasp_rel_pos = palm_xmat.T @ (obj_pos - palm_pos)
            self._grasp_rel_mat = palm_xmat.T @ obj_xmat

            self._grasped = True
            self._attach()
            return True
        return False

    def _attach(self):
        """Activate weld equality if defined in XML, else kinematic."""
        obj_id  = self._obj_body_ids[self._active_obj]
        palm_id = self._palm_body_id
        self._weld_eq_id = None
        for eq_id in range(self.model.neq):
            b1 = self.model.eq_obj1id[eq_id]
            b2 = self.model.eq_obj2id[eq_id]
            if self.model.eq_type[eq_id] == 1 and (
                    (b1 == palm_id and b2 == obj_id) or
                    (b1 == obj_id  and b2 == palm_id)):
                self.data.eq_active[eq_id] = 1
                self._weld_eq_id = eq_id
                return
        # No weld defined — use kinematic attach (updated every step)

    def _kinematic_attach(self):
        """Keep the object at the same pose relative to the palm as when it was grasped."""
        palm_pos = self.data.xpos[self._palm_body_id].copy()
        palm_xmat = self.data.xmat[self._palm_body_id].reshape(3, 3).copy()

        new_pos = palm_pos + palm_xmat @ self._grasp_rel_pos
        new_mat = palm_xmat @ self._grasp_rel_mat
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, new_mat.flatten())

        adr = self._obj_qposadr[self._active_obj]
        self.data.qpos[adr:adr + 3] = new_pos
        self.data.qpos[adr + 3:adr + 7] = quat
        dof = self._obj_dofadr[self._active_obj]
        self.data.qvel[dof:dof + 6] = 0.0

    def _release(self):
        if self._weld_eq_id is not None:
            self.data.eq_active[self._weld_eq_id] = 0
        self._grasped = False  # stop kinematic pinning too, so gravity/physics take over

    # ── Observation ───────────────────────────────────────────────────────────
    def _get_obs(self) -> np.ndarray:
        q   = self._arm_qpos().astype(np.float32)
        sp  = self._sensor_pos().astype(np.float32)
        op  = self._obj_pos(self._active_obj).astype(np.float32)
        vx  = np.float32(self._obj_vel_x(self._active_obj))
        obs = np.concatenate([q, sp, op, [vx]])
        if self.noise_obs:
            obs += self.np_random.normal(0, 0.002, obs.shape).astype(np.float32)
        return obs

    # ── Physics step ──────────────────────────────────────────────────────────
    def _physics_step(self, belt_speed: float = None):
        self._drive_belt(belt_speed)
        if self._grasped and self._weld_eq_id is None:
            self._kinematic_attach()
        mujoco.mj_step(self.model, self.data)

    # ── Viewer sync ───────────────────────────────────────────────────────────
    def _sync_viewer(self):
        if self.render_mode != "human":
            return
        if self._viewer is None:
            import mujoco.viewer
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        if not self._viewer.is_running():
            return
        self._render_counter += 1
        if self._render_counter % self._render_every == 0:
            self._viewer.sync()

    # ══════════════════════════════════════════════════════════════════════════
    # RESET
    # ══════════════════════════════════════════════════════════════════════════
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Full MuJoCo reset
        mujoco.mj_resetData(self.model, self.data)
        self.model.opt.timestep = 0.005
        self.data.eq_active[:] = 0

        # Episode state
        self._grasped      = False
        self._placed       = False
        self._phase        = "RL"
        self._weld_eq_id   = None
        self._place_steps  = 0
        self._step_count   = 0
        self._render_counter = 0
        self._stuck_steps  = 0
        self._collided     = False
        self._episode_jumps = []
        self._grasp_rel_pos = None
        self._grasp_rel_mat = None

        # ── Return arm to TRACKING pose first (simulates idling at belt center) ──
        tracking_q = self._ik_lookup(self.BELT_Y_CENTER)
        self._set_arm_instant(tracking_q)
        mujoco.mj_forward(self.model, self.data)

        # Pick random object and spawn Y (full belt range)
        self._active_obj = str(self.np_random.choice(self.ALL_OBJECTS))
        spawn_y = float(self.np_random.uniform(self.BELT_Y_MIN, self.BELT_Y_MAX))
        self._cur_y = spawn_y

        # Spawn: park all, then place active object
        self._park_objects()
        self._spawn_object(self._active_obj, spawn_y)

        # Snap arm from TRACKING to nearest IK pose for the spawn Y
        ik_q = self._ik_lookup(spawn_y)
        self._set_arm_instant(ik_q)
        self._joint_low, self._joint_high = self._ik_bracket(spawn_y)
        mujoco.mj_forward(self.model, self.data)

        # ── Plan this episode's Y-jump schedule (0-2 jumps) ───────────────────
        n_jumps = int(self.np_random.choice([0, 1, 2], p=[1 / 3, 1 / 3, 1 / 3]))
        self._jump_schedule = []
        prev_trigger_x = self.BELT_X_SPAWN
        for _ in range(n_jumps):
            low = prev_trigger_x + 0.02
            if low >= self.JUMP_X_MAX:
                break
            trigger_x = float(self.np_random.uniform(low, self.JUMP_X_MAX))
            target_y = float(self.np_random.uniform(self.BELT_Y_MIN, self.BELT_Y_MAX))
            self._jump_schedule.append((trigger_x, target_y))
            prev_trigger_x = trigger_x
        self._jump_schedule.sort(key=lambda t: t[0])

        sp = self._sensor_pos()
        op = self._obj_pos(self._active_obj)
        self._prev_dist = float(np.linalg.norm(sp - op))

        info = {
            "active_object":  self._active_obj,
            "spawn_y":        spawn_y,
            "trigger_dist":   self._prev_dist,
            "grasped":        False,
            "placed":         False,
            "dist":           self._prev_dist,
            "obj_x":          float(op[0]),
            "jump_schedule":  list(self._jump_schedule),
        }
        return self._get_obs(), info

    # ══════════════════════════════════════════════════════════════════════════
    # STEP
    # ══════════════════════════════════════════════════════════════════════════
    def step(self, action: np.ndarray):
        reward     = 0.0
        terminated = False
        truncated  = False

        # ── PHASE: RL — agent corrects joints to close distance ───────────────
        if self._phase == "RL":
            action = np.clip(action, -self.MAX_DELTA, self.MAX_DELTA)
            q      = self._arm_qpos()
            new_q  = q.copy()
            for i, j_idx in enumerate(self.RL_JOINT_IDX):
                lo = max(self._jnt_limits[j_idx, 0], self._joint_low[i])
                hi = min(self._jnt_limits[j_idx, 1], self._joint_high[i])
                new_q[j_idx] = np.clip(q[j_idx] + float(action[i]), lo, hi)
            new_q[0] = 0.0  # shoulder_pan — fixed
            new_q[4] = 3.14  # wrist_2 — fixed, never touched by RL or drift
            new_q[5] = 0.0  # wrist_3 — fixed
            self._set_arm_ctrl(new_q)
            self._physics_step()           # belt runs at self.belt_speed
            self._step_count += 1

            obj_x_pre = float(self._obj_pos(self._active_obj)[0])

            # ── Apply any pending Y-jump whose trigger_x has been reached ──────
            while self._jump_schedule and obj_x_pre >= self._jump_schedule[0][0]:
                trigger_x, target_y = self._jump_schedule.pop(0)
                old_y = self._cur_y
                dy    = target_y - old_y
                self._cur_y = target_y
                adr = self._obj_qposadr[self._active_obj]
                self.data.qpos[adr + 1] = target_y   # teleport object Y
                dof = self._obj_dofadr[self._active_obj]
                self.data.qvel[dof + 1] = 0.0
                remaining_dist = self.MISS_X - obj_x_pre
                jump_record = {
                    "magnitude":   abs(dy),
                    "remaining_x": remaining_dist,
                    "outcome":     None,   # filled in once episode outcome is known
                }
                self._episode_jumps.append(jump_record)
                if abs(dy) >= self.JUMP_THRESH:
                    # Big jump: smoothly glide to the new IK pose over several physics
                    # steps (linear interpolation), instead of an instant teleport —
                    # more physically realistic, though it costs real approach time
                    glide_result = self._glide_to_ik_pose(self._ik_lookup(target_y), n_steps=150)
                    if glide_result == "miss":
                        reward += self.R_MISS
                        terminated = True
                        for j in self._episode_jumps:
                            j["outcome"] = "miss"
                        print(f"  MISS  ✗  obj={self._active_obj}  "
                              f"(lost during glide re-snap)  step={self._step_count}")
                        break  # stop processing any further pending jumps
                    # Small jump: no re-snap — RL keeps correcting from current pose
                self._joint_low, self._joint_high = self._ik_bracket(target_y)
                mujoco.mj_forward(self.model, self.data)

            if terminated:
                self._sync_viewer()
                reward = float(np.clip(reward, -15.0, 15.0))
                return self._get_obs(), float(reward), terminated, truncated, {
                    "step": self._step_count, "phase": self._phase,
                    "dist": self._prev_dist, "obj_x": obj_x_pre,
                    "grasped": self._grasped, "placed": self._placed,
                    "active_object": self._active_obj,
                    "jumps": list(self._episode_jumps),
                    "collided": self._collided,
                }
            sp = self._sensor_pos()
            op = self._obj_pos(self._active_obj)
            dist = float(np.linalg.norm(sp - op))  # kept for grasp-check logic, not reward
            obj_x = float(op[0])



            q_now = self._arm_qpos()
            for j_idx in self.RL_JOINT_IDX:
                lo, hi = self._jnt_limits[j_idx]
                if q_now[j_idx] < lo + 0.05 or q_now[j_idx] > hi - 0.05:
                    reward += self.W_JOINT_LIM

            # Track time spent in the grasp-checkable window without a grasp
            if self.SENSOR_X <= obj_x < self.MISS_X and not self._grasped:
                self._stuck_steps += 1
            else:
                self._stuck_steps = 0

            # Belt contact: one-time penalty per episode, the episode keeps going
            if not self._collided:
                for c in range(self.data.ncon):
                    con = self.data.contact[c]
                    g1, g2 = con.geom1, con.geom2
                    if ((g1 in self._arm_geom_ids and g2 in self._belt_geom_ids) or
                            (g2 in self._arm_geom_ids and g1 in self._belt_geom_ids)):
                        self._collided = True
                        reward += self.R_BELT_COLLISION
                        print(f"  BELT COLLISION ⚠  obj={self._active_obj}  step={self._step_count}")
                        break

            # Grasp check (only checkable once object has reached SENSOR_X)
            if self._try_grasp():
                reward += self.R_GRASP_SUCCESS
                self._phase = "PLACE"
                for j in self._episode_jumps:
                    j["outcome"] = "grasp"
                print(f"  GRASP ✓  obj={self._active_obj}  "
                      f"dist={dist:.3f}m  step={self._step_count}")

            # Miss: object reached/passed MISS_X without grasp
            elif obj_x >= self.MISS_X:
                reward += self.R_MISS
                terminated = True
                for j in self._episode_jumps:
                    j["outcome"] = "miss"
                print(f"  MISS  ✗  obj={self._active_obj}  "
                      f"obj_x={obj_x:.3f}  step={self._step_count}")

            # Stuck/blocked: object sat in the grasp window too long without a grasp
            elif self._stuck_steps >= self.STUCK_TIMEOUT:
                reward += self.R_TIMEOUT_STUCK
                truncated = True
                for j in self._episode_jumps:
                    j["outcome"] = "stuck"
                print(f"  STUCK ⏱  obj={self._active_obj}  "
                      f"obj_x={obj_x:.3f}  step={self._step_count}")

            # Hard safety cap for anything else that stalls (e.g. wedged object)
            elif self._step_count >= self.MAX_EPISODE_STEPS:
                reward += self.R_TIMEOUT_STUCK
                truncated = True
                for j in self._episode_jumps:
                    j["outcome"] = "timeout"
                print(f"  TIMEOUT ⏹  obj={self._active_obj}  "
                      f"obj_x={obj_x:.3f}  step={self._step_count}")

        # ── PHASE: PLACE (direct from GRASP, no LIFT/HOME) ─────────────────────
        elif self._phase == "PLACE":
            bp = self.BIN_POSES[self._active_obj]
            self._p_ctrl_step(bp, skip_pan=False)
            self._physics_step(belt_speed=0.0)
            self._place_steps += 1
            self._step_count  += 1

            if self._at_target(bp, thr=0.1):
                self._release()
                # Let the object actually fall/settle for a bit before ending the
                # episode, so the drop is physically visible (esp. in the demo video)
                for _ in range(4500):
                    self._physics_step(belt_speed=0.0)
                    self._sync_viewer()
                self._placed = True
                terminated = True
                print(f"  PLACED ✓✓  {self._active_obj}")
            elif self._place_steps >= self.PLACE_TIMEOUT:
                # Failed to reach the bin pose in time — this is NOT a success
                self._release()
                self._placed = False
                truncated = True
                print(f"  PLACE TIMEOUT ⏹  {self._active_obj}  "
                      f"(never reached bin pose within {self.PLACE_TIMEOUT} steps)")

        # ── Render once per env step (skip-scaled for real-time appearance) ───
        self._sync_viewer()

        op   = self._obj_pos(self._active_obj)
        sp   = self._sensor_pos()
        dist = float(np.linalg.norm(sp - op))

        info = {
            "step":          self._step_count,
            "phase":         self._phase,
            "dist":          dist,
            "obj_x":         float(op[0]),
            "grasped":       self._grasped,
            "placed":        self._placed,
            "active_object": self._active_obj,
            "jumps":         list(self._episode_jumps),
            "collided": self._collided,
        }
        reward = float(np.clip(reward, -15.0, 15.0))
        return self._get_obs(), float(reward), terminated, truncated, info

    # ── Render / close ────────────────────────────────────────────────────────
    def render(self):
        self._sync_viewer()

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None


# ══════════════════════════════════════════════════════════════════════════════
# SANITY CHECK
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import time
    XML = os.path.join(os.path.dirname(__file__), "lab_env.xml")
    print("=" * 60)
    print("  ConveyorGraspEnv — sanity check")
    print("=" * 60)

    env = ConveyorGraspEnv(xml_path=XML, belt_speed=0.05, render_mode="human")
    print(f"  obs_space : {env.observation_space.shape}")
    print(f"  act_space : {env.action_space.shape}")

    obs, info = env.reset(seed=42)
    print(f"\n  reset OK  obj={info['active_object']}  "
          f"y={info['spawn_y']:.3f}  trigger_dist={info['trigger_dist']:.3f}m")

    t0 = time.time()
    total_r = 0.0
    for i in range(2000):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total_r += r
        if term or trunc:
            print(f"\n  Episode ended  step={i+1}  "
                  f"placed={info['placed']}  grasped={info['grasped']}  "
                  f"dist={info['dist']:.3f}m")
            break

    print(f"  Total reward : {total_r:.3f}")
    print(f"  Elapsed      : {time.time()-t0:.1f}s")
    print(f"\n  ✓ Ready for training.\n")
    env.close()
