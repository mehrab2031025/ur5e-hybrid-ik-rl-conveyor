import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


class ConveyorGraspEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    BELT_Z, BELT_Y_MIN, BELT_Y_MAX, BELT_X_SPAWN = 0.90, -0.80, -0.40, -0.85
    SENSOR_X, MISS_X      = -0.11, 0.02      # SENSOR_X only used for the stuck counter
    STUCK_TIMEOUT         = 750
    JUMP_X_MAX            = -0.45
    MAX_EPISODE_STEPS     = 25000
    MAX_DELTA             = 0.05             # rad per step per joint
    JOINT_NAMES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                   "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    ACT_NAMES   = ["shoulder_pan", "shoulder_lift", "elbow",
                   "wrist_1", "wrist_2", "wrist_3"]
    ALL_OBJECTS = ["red_cube", "blue_cube", "red_cylinder", "blue_cylinder"]

    # Fixed start pose (belt-centre pose). Paste the exact numbers from
    # ConveyorGraspEnv()._ik_lookup(-0.6) run in your hybrid folder.
    START_Q = np.array([0.0, -0.75, 1.73, -1.764, 3.14, 0.0])

    W_JOINT_LIM      = -0.1
    R_GRASP_SUCCESS  = 10.0
    R_MISS           = -5.0
    R_BELT_COLLISION = -10.0
    R_TIMEOUT_STUCK  = -10.0
    W_DIST           = 5.0     # distance shaping; set 0.0 for sparse-only

    def __init__(self, xml_path=None, belt_speed=0.05, render_mode=None,
                 noise_obs=False, max_delta=None):
        super().__init__()
        if xml_path is None:
            xml_path = os.path.join(os.path.dirname(__file__), "lab_env.xml")
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"lab_env.xml not found: {xml_path}")
        self.belt_speed  = belt_speed
        self.render_mode = render_mode
        self.noise_obs   = noise_obs
        if max_delta is not None:
            self.MAX_DELTA = float(max_delta)

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data  = mujoco.MjData(self.model)
        self._cache_ids()
        self._jnt_limits = np.array([
            self.model.jnt_range[self.model.joint(n).id] for n in self.JOINT_NAMES])

        obs_high = np.array([2*np.pi]*6 + [2.0]*6 + [2.0], dtype=np.float32)
        self.observation_space = spaces.Box(-obs_high, obs_high, dtype=np.float32)
        # 6-dim, normalised to [-1, 1]; scaled by MAX_DELTA inside step()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)

        self._render_every   = max(1, int(self.belt_speed / 0.05))
        self._render_counter = 0
        self._viewer         = None
        self._active_obj     = None
        self._grasped        = False
        self._step_count     = 0
        self._stuck_steps    = 0
        self._collided       = False
        self._jump_schedule  = []
        self._episode_jumps  = []
        self._cur_y          = None
        self._prev_dist      = None
        self._end_reason     = None
        self._q_target       = self.START_Q.copy()

    # ── ids ──────────────────────────────────────────────────────────────────
    def _cache_ids(self):
        m = self.model
        jid = lambda n: m.joint(n).id
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)

        self._arm_act_ids  = [aid(n) for n in self.ACT_NAMES]
        self._arm_jnt_adrs = [m.jnt_qposadr[jid(n)] for n in self.JOINT_NAMES]
        self._obj_body_ids = {n: bid(n) for n in self.ALL_OBJECTS}
        self._obj_qposadr  = {n: m.jnt_qposadr[jid(f"{n}_joint")] for n in self.ALL_OBJECTS}
        self._obj_dofadr   = {n: m.jnt_dofadr[jid(f"{n}_joint")] for n in self.ALL_OBJECTS}

        arm_bodies = ["shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link",
                      "wrist_2_link", "wrist_3_link", "gripper_palm",
                      "left_finger", "right_finger"]
        self._arm_geom_ids, self._belt_geom_ids = set(), set()
        for i in range(m.ngeom):
            name = m.body(m.geom_bodyid[i]).name
            if name in arm_bodies:
                self._arm_geom_ids.add(i)
            if name == "belt":
                self._belt_geom_ids.add(i)

        self._belt_act_ids = {}
        for n in self.ALL_OBJECTS:
            a = aid(f"{n}_vel")
            if a >= 0:
                self._belt_act_ids[n] = a
        self._sensor_site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_sensor_site")

    # ── helpers ──────────────────────────────────────────────────────────────
    def _arm_qpos(self):
        return np.array([self.data.qpos[a] for a in self._arm_jnt_adrs])

    def _set_arm_instant(self, q):
        for i, adr in enumerate(self._arm_jnt_adrs):
            self.data.qpos[adr] = q[i]
        self._set_arm_ctrl(q)

    def _set_arm_ctrl(self, q):
        for i, aid in enumerate(self._arm_act_ids):
            self.data.ctrl[aid] = q[i]

    def _obj_pos(self, name):
        return self.data.xpos[self._obj_body_ids[name]].copy()

    def _obj_vel_x(self, name):
        return float(self.data.qvel[self._obj_dofadr[name]])

    def _sensor_pos(self):
        return self.data.site_xpos[self._sensor_site_id].copy()

    def _park_objects(self):
        for name in self.ALL_OBJECTS:
            adr = self._obj_qposadr[name]
            self.data.qpos[adr:adr+3]   = [10.0, 10.0, -5.0]
            self.data.qpos[adr+3:adr+7] = [1.0, 0.0, 0.0, 0.0]
            dof = self._obj_dofadr[name]
            self.data.qvel[dof:dof+6] = 0.0

    def _spawn_object(self, name, y):
        adr = self._obj_qposadr[name]
        self.data.qpos[adr:adr+3]   = [self.BELT_X_SPAWN, y, self.BELT_Z]
        self.data.qpos[adr+3:adr+7] = [1.0, 0.0, 0.0, 0.0]
        dof = self._obj_dofadr[name]
        self.data.qvel[dof:dof+6] = 0.0

    def _drive_belt(self):
        for name, act_id in self._belt_act_ids.items():
            self.data.ctrl[act_id] = self.belt_speed if name == self._active_obj else 0.0

    def _try_grasp(self):
        sp = self._sensor_pos()
        op = self._obj_pos(self._active_obj)
        r   = float(self.model.site_size[self._sensor_site_id][0])
        gid = self.model.body_geomadr[self._obj_body_ids[self._active_obj]]
        size = self.model.geom_size[gid]
        d = np.abs(sp - op)
        if self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
            touching = d[0] <= size[0]+r and d[1] <= size[1]+r and d[2] <= size[2]+r
        else:
            touching = np.hypot(d[0], d[1]) <= size[0]+r and d[2] <= size[1]+r
        if touching:
            self._grasped = True
        return touching

    def _get_obs(self):
        q  = self._arm_qpos().astype(np.float32)
        sp = self._sensor_pos().astype(np.float32)
        op = self._obj_pos(self._active_obj).astype(np.float32)
        vx = np.float32(self._obj_vel_x(self._active_obj))
        obs = np.concatenate([q, sp, op, [vx]])
        if self.noise_obs:
            obs += self.np_random.normal(0, 0.002, obs.shape).astype(np.float32)
        return obs

    def _physics_step(self):
        self._drive_belt()
        mujoco.mj_step(self.model, self.data)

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

    def _end(self, reason):
        self._end_reason = reason
        for j in self._episode_jumps:
            j["outcome"] = reason

    def _info(self, dist, obj_x):
        return {"step": self._step_count, "phase": "RL", "dist": dist, "obj_x": obj_x,
                "grasped": self._grasped, "placed": False,
                "active_object": self._active_obj, "jumps": list(self._episode_jumps),
                "collided": self._collided, "end_reason": self._end_reason}

    # ── reset ────────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.model.opt.timestep = 0.005
        self.data.eq_active[:] = 0

        self._grasped = False
        self._step_count = 0
        self._render_counter = 0
        self._stuck_steps = 0
        self._collided = False
        self._episode_jumps = []
        self._end_reason = None

        self._q_target = self.START_Q.copy()
        self._set_arm_instant(self._q_target)
        mujoco.mj_forward(self.model, self.data)

        # RNG draw order is IDENTICAL to the hybrid env, so the same seed
        # gives the same object, spawn Y and jump schedule (paired evaluation)
        self._active_obj = str(self.np_random.choice(self.ALL_OBJECTS))
        spawn_y = float(self.np_random.uniform(self.BELT_Y_MIN, self.BELT_Y_MAX))
        self._cur_y = spawn_y
        self._park_objects()
        self._spawn_object(self._active_obj, spawn_y)
        mujoco.mj_forward(self.model, self.data)

        n_jumps = int(self.np_random.choice([0, 1, 2], p=[1/3, 1/3, 1/3]))
        self._jump_schedule = []
        prev_trigger_x = self.BELT_X_SPAWN
        for _ in range(n_jumps):
            low = prev_trigger_x + 0.02
            if low >= self.JUMP_X_MAX:
                break
            trigger_x = float(self.np_random.uniform(low, self.JUMP_X_MAX))
            target_y  = float(self.np_random.uniform(self.BELT_Y_MIN, self.BELT_Y_MAX))
            self._jump_schedule.append((trigger_x, target_y))
            prev_trigger_x = trigger_x
        self._jump_schedule.sort(key=lambda t: t[0])

        sp, op = self._sensor_pos(), self._obj_pos(self._active_obj)
        self._prev_dist = float(np.linalg.norm(sp - op))
        info = {"active_object": self._active_obj, "spawn_y": spawn_y,
                "dist": self._prev_dist, "obj_x": float(op[0]),
                "grasped": False, "placed": False,
                "jump_schedule": list(self._jump_schedule)}
        return self._get_obs(), info

    # ── step ─────────────────────────────────────────────────────────────────
    def step(self, action):
        reward, terminated, truncated = 0.0, False, False

        # all 6 joints: persistent target += scaled action, clipped to joint limits
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) * self.MAX_DELTA
        self._q_target = np.clip(self._q_target + action,
                                 self._jnt_limits[:, 0], self._jnt_limits[:, 1])
        self._set_arm_ctrl(self._q_target)
        self._physics_step()
        self._step_count += 1

        # Y-jump: teleport object, NO IK re-snap (agent must recover alone)
        obj_x = float(self._obj_pos(self._active_obj)[0])
        while self._jump_schedule and obj_x >= self._jump_schedule[0][0]:
            _, target_y = self._jump_schedule.pop(0)
            dy = target_y - self._cur_y
            self._cur_y = target_y
            self.data.qpos[self._obj_qposadr[self._active_obj] + 1] = target_y
            self.data.qvel[self._obj_dofadr[self._active_obj] + 1] = 0.0
            self._episode_jumps.append({"magnitude": abs(dy),
                                        "remaining_x": self.MISS_X - obj_x,
                                        "outcome": None})
            mujoco.mj_forward(self.model, self.data)

        sp, op = self._sensor_pos(), self._obj_pos(self._active_obj)
        dist  = float(np.linalg.norm(sp - op))
        obj_x = float(op[0])
        reward += self.W_DIST * (self._prev_dist - dist)
        self._prev_dist = dist

        # joint-limit penalty on all 6 joints
        q_now = self._arm_qpos()
        for j in range(6):
            lo, hi = self._jnt_limits[j]
            if q_now[j] < lo + 0.05 or q_now[j] > hi - 0.05:
                reward += self.W_JOINT_LIM

        if self.SENSOR_X <= obj_x < self.MISS_X:
            self._stuck_steps += 1
        else:
            self._stuck_steps = 0

        # belt collision: one-time penalty, episode continues (same as hybrid)
        if not self._collided:
            for c in range(self.data.ncon):
                g1, g2 = self.data.contact[c].geom1, self.data.contact[c].geom2
                if ((g1 in self._arm_geom_ids and g2 in self._belt_geom_ids) or
                        (g2 in self._arm_geom_ids and g1 in self._belt_geom_ids)):
                    self._collided = True
                    reward += self.R_BELT_COLLISION
                    break

        if self._try_grasp():
            reward += self.R_GRASP_SUCCESS
            terminated = True
            self._end("grasp")
        elif obj_x >= self.MISS_X:
            reward += self.R_MISS
            terminated = True
            self._end("miss")
        elif self._stuck_steps >= self.STUCK_TIMEOUT:
            reward += self.R_TIMEOUT_STUCK
            truncated = True
            self._end("stuck")
        elif self._step_count >= self.MAX_EPISODE_STEPS:
            reward += self.R_TIMEOUT_STUCK
            truncated = True
            self._end("timeout")

        self._sync_viewer()
        reward = float(np.clip(reward, -15.0, 15.0))
        return self._get_obs(), reward, terminated, truncated, self._info(dist, obj_x)

    def render(self):
        self._sync_viewer()

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None