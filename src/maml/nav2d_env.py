"""2D navigation (point robot) of Sec. 5.3: Gymnasium class and a torch-vectorized copy.

Translation of maml_examples/point_env_randgoal.py (and its oracle version) plus the action scaling of
rllab/envs/normalized_env.py:77-86, from cbfinn/maml_rl@9c8e2eb.

- Observation: the 2D position (the oracle also sees the goal: (x, y, g_x, g_y)).
- Action given to the environment: a velocity, clipped to [-0.1, 0.1] per coordinate.
- The policy acts in [-1, 1]; NormalizedAction maps it with lb + (a + 1) * 0.5 * (ub - lb) and clips.
- Reward on the state after moving: "dist2" = -||s' - g||^2 (paper text, N1) or "dist" = -||s' - g||
  (official code, N2).
- Termination: "paper" = ||s' - g|| < 0.01 (Sec. 5.3) or "code" = |dx| < 0.01 and |dy| < 0.01
  (point_env_randgoal.py:43). Episodes are truncated at the horizon H = 100.
"""

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

REWARDS = ("dist2", "dist")
TERMINATIONS = ("paper", "code")


def reward_from_distance(distance, kind):
    """Reward from ||s' - g|| (numpy or torch)."""
    if kind == "dist2":
        return -distance ** 2
    if kind == "dist":
        return -distance
    raise ValueError(f"Recompensa desconocida: {kind}")


def terminated_from_delta(dx, dy, kind, radius):
    """Termination from s' - g (numpy or torch)."""
    if kind == "paper":
        return (dx ** 2 + dy ** 2) ** 0.5 < radius
    if kind == "code":
        return (abs(dx) < radius) & (abs(dy) < radius)
    raise ValueError(f"Terminación desconocida: {kind}")


def scale_action(action, bound):
    """normalized_env.py:80-83: lb + (a + 1) * 0.5 * (ub - lb), then clip (numpy or torch)."""
    lb, ub = -bound, bound
    scaled = lb + (action + 1.) * 0.5 * (ub - lb)
    if isinstance(scaled, torch.Tensor):
        return scaled.clamp(lb, ub)
    return np.clip(scaled, lb, ub)


class PointNav2DEnv(gym.Env):
    """point_env_randgoal.py (oracle=False) or point_env_randgoal_oracle.py (oracle=True)."""

    metadata = {"render_modes": []}

    def __init__(self, goal=None, reward="dist2", termination="paper", radius=0.01, action_bound=0.1,
                 goal_range=0.5, horizon=100, oracle=False):
        assert reward in REWARDS and termination in TERMINATIONS
        self.reward_kind, self.termination, self.radius = reward, termination, radius
        self.goal_range, self.horizon, self.oracle = goal_range, horizon, oracle
        self._goal = None if goal is None else np.asarray(goal, dtype=np.float64)
        self._fixed_goal = goal is not None
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(4 if oracle else 2,), dtype=np.float64)
        self.action_space = spaces.Box(-action_bound, action_bound, shape=(2,), dtype=np.float64)
        self._state = np.zeros(2)
        self._steps = 0

    def sample_goals(self, num_goals):
        return self.np_random.uniform(-self.goal_range, self.goal_range, size=(num_goals, 2))

    def _observation(self):
        state = np.copy(self._state)
        return np.r_[state, np.copy(self._goal)] if self.oracle else state

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        goal = (options or {}).get("goal")
        if goal is not None:
            self._goal = np.asarray(goal, dtype=np.float64)
        elif self._goal is None or (self.oracle and not self._fixed_goal):
            # point_env_randgoal.py:26-28; the oracle draws a new goal at every reset (oracle.py:31-32).
            self._goal = self.np_random.uniform(-self.goal_range, self.goal_range, size=(2,))
        self._state = np.zeros(2)
        self._steps = 0
        return self._observation(), {"goal": np.copy(self._goal)}

    def step(self, action):
        self._state = self._state + np.asarray(action, dtype=np.float64)
        self._steps += 1
        dx, dy = self._state - self._goal
        distance = (dx ** 2 + dy ** 2) ** 0.5
        reward = float(reward_from_distance(distance, self.reward_kind))
        terminated = bool(terminated_from_delta(dx, dy, self.termination, self.radius))
        truncated = not terminated and self._steps >= self.horizon
        return self._observation(), reward, terminated, truncated, {"goal": np.copy(self._goal),
                                                                     "distance": distance}


class NormalizedAction(gym.ActionWrapper):
    """rllab normalize(): the policy acts in [-1, 1]. Observations and rewards are not normalized."""

    def __init__(self, env):
        super().__init__(env)
        self.bound = float(env.action_space.high[0])
        self.action_space = spaces.Box(-1., 1., shape=env.action_space.shape, dtype=np.float64)

    def action(self, action):
        return scale_action(np.asarray(action, dtype=np.float64), self.bound)


def make_env(goal=None, oracle=False, **env_config):
    keys = ("reward", "termination", "radius", "action_bound", "goal_range", "horizon")
    return NormalizedAction(PointNav2DEnv(goal=goal, oracle=oracle,
                                          **{k: env_config[k] for k in keys if k in env_config}))


class VecPointNav2D:
    """Many copies of NormalizedAction(PointNav2DEnv) at once, in float64 torch.

    goals: (..., 2), one goal per copy. step() takes the raw policy action in [-1, 1] (unclipped) and
    returns (next_observation, reward, distance, terminated). The caller masks steps after termination.
    """

    def __init__(self, goals, reward="dist2", termination="paper", radius=0.01, action_bound=0.1,
                 oracle=False, **_):
        self.goals = goals.to(torch.float64)
        self.reward_kind, self.termination, self.radius = reward, termination, radius
        self.bound, self.oracle = action_bound, oracle
        self.state = torch.zeros_like(self.goals)

    def observation(self):
        return torch.cat([self.state, self.goals], -1) if self.oracle else self.state.clone()

    def reset(self):
        self.state = torch.zeros_like(self.goals)
        return self.observation()

    def step(self, action, alive=None):
        new_state = self.state + scale_action(action.to(torch.float64), self.bound)
        delta = new_state - self.goals
        distance = delta.square().sum(-1).sqrt()
        reward = reward_from_distance(distance, self.reward_kind)
        terminated = terminated_from_delta(delta[..., 0], delta[..., 1], self.termination, self.radius)
        self.state = new_state if alive is None else torch.where(alive[..., None], new_state, self.state)
        return self.observation(), reward, distance, terminated


def evaluation_goals(num_goals=40, seed=1, goal_range=0.5):
    """test_maml_point.py:26-28: np.random.seed(1); np.random.uniform(-0.5, 0.5, size=(40, 2))."""
    return np.random.RandomState(seed).uniform(-goal_range, goal_range, size=(num_goals, 2))
