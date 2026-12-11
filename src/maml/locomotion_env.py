"""Half-cheetah and ant locomotion tasks of Sec. 5.3, translated from rllab.

Translation, line by line, of cbfinn/maml_rl@9c8e2eb (paths relative to Repositorio Paper/maml_rl-master/):
- rllab/envs/mujoco/mujoco_env.py (reset_mujoco, forward_dynamics, init_qpos from the XML numeric);
- rllab/envs/mujoco/half_cheetah_env_rand{,_direc}.py, half_cheetah_env{,_direc}_oracle.py;
- rllab/envs/mujoco/ant_env_rand{,_direc}.py, ant_env{,_direc}_oracle.py;
- rllab/envs/normalized_env.py:78-86 (action scaling and clipping; no observation/reward normalization);
- rllab/mujoco_py/mjcore.py:46-81 (body_comvels: per-body mj_objectVelocity, mass-weighted subtree sum).

Simulator [DESVÍO]: the current `mujoco` library with the same XML files, read
unmodified from Repositorio Paper/. MuJoCo >= 2.0 does not fill cfrc_ext in mj_forward, so every forward
is followed by mj_rnePostConstraint (in step and in reset). rllab's data.com_subtree is data.subtree_com.

Two reward families: 'L1' = the paper (velocity term only; +1.0 bonus in the ant
goal velocity task, ant_env_rand.py:52) and 'L2' = the code (with control, contact and survival terms).
Both are computed from the same per-step quantities, so a trajectory can be scored with either.

The physics helpers (`reset_state`, `physics_step`, `observe_base`, `body_comvel`) are shared by the
reference environment (`LocomotionEnv`, one robot) and the batched simulator (maml.mjbatch.MjBatch).
"""

from dataclasses import dataclass
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[2] / "Repositorio Paper" / "maml_rl-master" / "vendor" / "mujoco_models"
HORIZON = 200  # [PAPER Sec. 5.3] "The horizon is H = 200"
FAMILIES = ("L1", "L2")


@dataclass(frozen=True)
class TaskSpec:
    """One of the four task families of Sec. 5.3."""
    code: str             # CV, CD, AV, AD
    robot: str            # cheetah or ant
    xml: str
    kind: str             # velocity or direction
    goal_high: float      # goals ~ U[0, goal_high] (sample_goals of each env)
    direction_split: float | None  # direction d = -1 if u < split else +1
    title: str            # panel title of icml/make_*_plots.py


TASKS = {
    "CV": TaskSpec("CV", "cheetah", "half_cheetah.xml", "velocity", 2.0, None, "half-cheetah, goal velocity"),
    "CD": TaskSpec("CD", "cheetah", "half_cheetah.xml", "direction", 2.0, 1.0, "half-cheetah, forward/backward"),
    "AV": TaskSpec("AV", "ant", "ant.xml", "velocity", 3.0, None, "ant, goal velocity"),
    "AD": TaskSpec("AD", "ant", "ant.xml", "direction", 3.0, 1.5, "ant, forward/backward"),
}
BASE_OBS_DIM = {"cheetah": 20, "ant": 125}
ACT_DIM = {"cheetah": 6, "ant": 8}


def obs_dim(task, oracle=False):
    return BASE_OBS_DIM[TASKS[task].robot] + (1 if oracle else 0)


def act_dim(task):
    return ACT_DIM[TASKS[task].robot]


def load_model(task):
    """MjModel from the unmodified XML of the official repository (no frame_skip numeric: frame_skip = 1)."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_DIR / TASKS[task].xml))
    names = [model.numeric(i).name for i in range(model.nnumeric)]
    assert "frame_skip" not in names, "frame_skip > 1 no está traducido (ninguno de los dos XML lo define)"
    return model


# ------------------------------------------------------------------------------------------- goals


def sample_goals(task, rng, size=None):
    """Raw goal value u ~ U[0, goal_high] (sample_goals / np.random.uniform in reset)."""
    return rng.uniform(0.0, TASKS[task].goal_high, size)


def direction(task, goal):
    """goal_direction = -1.0 if goal < split else 1.0 (half_cheetah_env_rand_direc.py:41, ant_env_rand_direc.py:39)."""
    split = TASKS[task].direction_split
    return np.where(np.asarray(goal) < split, -1.0, 1.0)


def oracle_value(task, goal):
    """What the oracle appends to the observation: goal velocity (CV, AV) or direction (CD, AD)."""
    return np.asarray(goal, dtype=np.float64) if TASKS[task].kind == "velocity" else direction(task, goal)


def evaluation_goals(task, num_goals=40, seed=None):
    """test_maml_*.py: np.random.seed(seed); np.random.uniform(0.0, high, size=(num_goals,)).

    Seeds: 1 in CV, CD and AV; 2 in AD (test_maml_ant_direc.py:31-33). The legacy global generator is
    reproduced with np.random.RandomState (same Mersenne Twister stream as np.random.seed).
    """
    if seed is None:
        seed = 2 if task == "AD" else 1
    return np.random.RandomState(seed).uniform(0.0, TASKS[task].goal_high, size=(num_goals,))


# ----------------------------------------------------------------------------------------- physics


class Physics:
    """Constants of one robot taken from its model, as MujocoEnv.__init__ does."""

    def __init__(self, model, comvel="literal"):
        """comvel: 'literal' = body_comvels of rllab (mjcore.py, per-body mj_objectVelocity);
        'subtree' = MuJoCo's mj_subtreeVel (the same quantity computed in C; equal to <= 1 ulp, test F2)."""
        if comvel not in ("literal", "subtree"):
            raise ValueError(comvel)
        self.comvel = comvel
        self.model = model
        self.robot = "ant" if model.nu == 8 else "cheetah"
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)  # MjModel.__init__ calls forward() (mjcore.py:44)
        self.init_qpos = data.qpos.copy()
        self.init_qvel = data.qvel.copy()
        self.init_qacc = data.qacc.copy()
        self.init_ctrl = data.ctrl.copy()
        for i in range(model.nnumeric):  # mujoco_env.py:78-83
            if model.numeric(i).name == "init_qpos":
                adr, size = model.numeric_adr[i], model.numeric_size[i]
                self.init_qpos = model.numeric_data[adr:adr + size].copy()
        self.lb = model.actuator_ctrlrange[:, 0].copy()
        self.ub = model.actuator_ctrlrange[:, 1].copy()
        self.torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.mass = model.body_mass.copy()
        self.parent = model.body_parentid.copy()
        # Subtree masses with the loop of mjcore.py:74-80 (they do not depend on the state).
        mass = self.mass.flatten()
        for i in range(model.nbody - 1, 0, -1):
            mass[self.parent[i]] += mass[i]
        self.subtree_mass = mass
        self._parents = [int(p) for p in self.parent]
        self._vels = np.zeros((model.nbody, 6))
        self._rows = [self._vels[i] for i in range(model.nbody)]

    def scale_action(self, action):
        """normalized_env.py:81-83: lb + (a + 1) * 0.5 * (ub - lb), clipped to [lb, ub]."""
        scaled = self.lb + (np.asarray(action, dtype=np.float64) + 1.) * 0.5 * (self.ub - self.lb)
        return np.clip(scaled, self.lb, self.ub)

    def body_comvel_literal(self, data):
        """mjcore.py:58-81, line by line: velocity of the center of mass of every body's subtree."""
        model, nbody = self.model, self.model.nbody
        body_vels = np.zeros((nbody, 6))
        for i in range(nbody):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, i, body_vels[i], 0)
        lin_moms = body_vels[:, 3:] * self.mass.reshape((-1, 1))
        mass = self.mass.copy()
        for i in range(nbody - 1, -1, -1):
            if i > 0:
                parent = self.parent[i]
                lin_moms[parent] += lin_moms[i]
                mass[parent] += mass[i]
        return lin_moms / mass.reshape((-1, 1))

    def body_comvel(self, data, body=None):
        """body_comvels[body] (torso by default): the same operations, in the same order, as
        body_comvel_literal, with Python floats instead of tiny numpy operations (3x faster; test F2
        checks they are bit-for-bit equal). With comvel='subtree': data.subtree_linvel after mj_subtreeVel."""
        model = self.model
        if self.comvel == "subtree":
            mujoco.mj_subtreeVel(model, data)
            return data.subtree_linvel[self.torso if body is None else body].copy()
        rows = self._rows
        for i in range(model.nbody):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, i, rows[i], 0)
        lin_moms = (self._vels[:, 3:] * self.mass.reshape((-1, 1))).tolist()
        parents = self._parents
        for i in range(model.nbody - 1, 0, -1):
            p, child = lin_moms[parents[i]], lin_moms[i]
            p[0] += child[0]
            p[1] += child[1]
            p[2] += child[2]
        b = self.torso if body is None else body
        return np.array(lin_moms[b]) / self.subtree_mass[b]

    def forward(self, data, rne=True):
        """model.forward() of rllab (mj_forward) + mj_rnePostConstraint so that cfrc_ext is filled."""
        mujoco.mj_forward(self.model, data)
        if rne:
            mujoco.mj_rnePostConstraint(self.model, data)

    def reset_state(self, data, rng, rne=True):
        """reset_mujoco (mujoco_env.py:108-115) + model.forward(). Draws qpos noise first, then qvel.

        mj_resetData first, so that nothing (warm start, time) carries over between episodes: the episode
        depends only on its own generator, whichever process simulates it.
        """
        mujoco.mj_resetData(self.model, data)
        data.qpos[:] = self.init_qpos + rng.normal(size=self.init_qpos.shape) * 0.01
        data.qvel[:] = self.init_qvel + rng.normal(size=self.init_qvel.shape) * 0.1
        data.qacc[:] = self.init_qacc
        data.ctrl[:] = self.init_ctrl
        self.forward(data, rne)

    def physics_step(self, data, scaled_action, rne=True):
        """forward_dynamics (mujoco_env.py:183-189): ctrl <- action, mj_step (frame_skip = 1), forward."""
        data.ctrl[:] = scaled_action
        mujoco.mj_step(self.model, data)
        self.forward(data, rne)

    def observe_base(self, data):
        """get_current_obs without the oracle value (half_cheetah_env_rand.py:41-47, ant_env_rand.py:21-28)."""
        if self.robot == "cheetah":
            return np.concatenate([data.qpos.flatten()[1:], data.qvel.flat, data.subtree_com[self.torso].flat])
        return np.concatenate([
            data.qpos.flat, data.qvel.flat, np.clip(data.cfrc_ext, -1, 1).flat,
            data.xmat[self.torso].flat, data.subtree_com[self.torso],
        ]).reshape(-1)


# ----------------------------------------------------------------------------------------- rewards


def ant_contact_sq(obs):
    """sum(clip(cfrc_ext, -1, 1)^2), read from the ant observation (entries 29:113 are clip(cfrc_ext))."""
    return np.sum(np.square(obs[..., 29:113]), -1)


def rewards(task, family, velocity, scaled_action, next_obs, goal):
    """Reward of one step (vectorized over leading dimensions).

    velocity: body_comvels[torso][0] after the step; scaled_action: the action after normalize (scaled and
    clipped); next_obs: the observation after the step (base part); goal: raw goal value u.
    """
    spec = TASKS[task]
    if spec.kind == "velocity":
        forward = -np.abs(velocity - goal)
    else:
        forward = direction(task, goal) * velocity
    if spec.robot == "ant" and spec.kind == "velocity":
        forward = forward + 1.0  # ant_env_rand.py:52 "make it happy, not suicidal" (L1 keeps it)
    if family == "L1":
        return forward
    a = np.asarray(scaled_action)
    if spec.robot == "cheetah":
        # half_cheetah_env_rand*.py: action = np.clip(action, *bounds); ctrl_cost = 1e-1 * 0.5 * sum(a^2)
        ctrl_cost = 1e-1 * 0.5 * np.sum(np.square(np.clip(a, -1.0, 1.0)), -1)
        return forward - ctrl_cost
    # ant_env_rand*.py:53-59: scaling = (ub - lb) * 0.5 = 150
    ctrl_cost = 0.5 * 1e-2 * np.sum(np.square(a / 150.0), -1)
    contact_cost = 0.5 * 1e-3 * ant_contact_sq(next_obs)
    return forward - ctrl_cost - contact_cost + 0.05


def ant_done(next_obs):
    """ant_env_rand.py:60-63 on _state = [qpos, qvel] (the first 29 observation entries)."""
    state = next_obs[..., :29]
    height = state[..., 2]
    notdone = np.isfinite(state).all(-1) & (height >= 0.2) & (height <= 1.0)
    return ~notdone


def done_of(task, next_obs):
    if TASKS[task].robot == "ant":
        return ant_done(next_obs)
    return np.zeros(np.shape(next_obs)[:-1], dtype=bool)  # half_cheetah_env_rand.py:65 done = False


# ------------------------------------------------------------------------------- reference environment


class LocomotionEnv(gymnasium.Env):
    """normalize(<rllab env>) for one robot: the reference translation.

    reset(options={"goal": u}) fixes the goal (reset_args). Without a goal: the *_rand* environments keep
    the goal they already had (and draw one only if they had none); the oracles draw a new one every
    reset. The goal is drawn at construction, as MujocoEnv.__init__ calls reset().
    The state noise comes from options["rng"] if given, else from the environment's own generator.
    info carries both families' rewards, the velocity and the scaled action.
    """

    metadata = {"render_modes": []}

    def __init__(self, task, family="L1", oracle=False, goal=None, seed=None, model=None, comvel="literal"):
        self.task, self.family, self.oracle = task, family, oracle
        self.physics = Physics(model if model is not None else load_model(task), comvel)
        self.data = mujoco.MjData(self.physics.model)
        self.np_random_goal = np.random.default_rng(seed)
        self.goal = goal
        self.steps = 0
        dim = obs_dim(task, oracle)
        self.observation_space = gymnasium.spaces.Box(-1e6, 1e6, (dim,), np.float64)
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (act_dim(task),), np.float64)
        self.reset(options={"rng": self.np_random_goal})

    def _observation(self):
        base = self.physics.observe_base(self.data)
        if self.oracle:
            return np.r_[base, np.array([float(oracle_value(self.task, self.goal))])]
        return base

    def reset(self, *, seed=None, options=None):
        options = options or {}
        if seed is not None:
            self.np_random_goal = np.random.default_rng(seed)
        goal = options.get("goal")
        if goal is not None:
            self.goal = float(goal)
        elif self.oracle or self.goal is None:
            self.goal = float(sample_goals(self.task, self.np_random_goal))
        self.physics.reset_state(self.data, options.get("rng", self.np_random_goal))
        self.steps = 0
        return self._observation(), {"goal": self.goal}

    def step(self, action):
        scaled = self.physics.scale_action(action)
        self.physics.physics_step(self.data, scaled)
        base = self.physics.observe_base(self.data)
        velocity = self.physics.body_comvel(self.data)[0]
        both = {f: float(rewards(self.task, f, velocity, scaled, base, self.goal)) for f in FAMILIES}
        self.steps += 1
        terminated = bool(done_of(self.task, base))
        truncated = self.steps >= HORIZON
        obs = np.r_[base, np.array([float(oracle_value(self.task, self.goal))])] if self.oracle else base
        info = {"velocity": velocity, "scaled_action": scaled, "rewards": both}
        return obs, both[self.family], terminated, truncated, info
