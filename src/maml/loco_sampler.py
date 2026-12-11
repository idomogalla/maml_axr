"""Sampling for the locomotion tasks.

All robots of all groups (tasks) advance together in one MjBatch. A group g owns `slots` consecutive
robot slots. The policy is evaluated in one batch for every robot, with the parameters of its group
(shared parameters, or one copy per group after an inner step).

Two ways of counting samples:
- 'exact' (L1, the paper): N trajectories per group, one per slot; a robot that terminates stays still
  and its later steps are masked;
- 'budget' (L2, BatchSampler of the code, batch_sampler.py:54-63 and rllab/sampler/parallel_sampler.py):
  each group collects whole trajectories until it has at least `transitions` steps. Path k of a group is
  kept iff the paths before it have fewer than `transitions` steps in total, so the result does not
  depend on how many slots run at the same time. A slot that frees starts the next path only if it can
  still be needed (lower bound of the lengths before it < budget); the rest are dropped at the end.

Every path draws its start state and its action noise from its own generators, keyed by
(group key, path index): numpy default_rng([..., k, tag]). Results therefore do not depend on the number
of workers, on the slot that simulates a path or on the double buffer (tests F3-F5).

Double buffer [NUESTRO]: the slots of each group are split in two halves; while
the workers simulate one half, the policy computes the actions of the other. The arithmetic is the same
with or without overlap (the policy always runs per half), only the schedule changes (test F4).
"""

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from maml import baseline as bl
from maml import policy as pol
from maml.locomotion_env import FAMILIES, HORIZON, done_of, oracle_value, rewards, sample_goals
from maml.mjbatch import MjBatch

TAG_RESET, TAG_NOISE, TAG_GOAL = 0, 1, 2


@dataclass
class Group:
    """Whole paths of one group, back to back (no padding)."""
    obs: np.ndarray           # (M, D) observation before each action (oracle value included)
    actions: np.ndarray       # (M, A) unclipped policy actions (the log-prob uses these)
    rewards: dict             # family -> (M,)
    velocity: np.ndarray      # (M,) body_comvels[torso][0] after each step
    lengths: np.ndarray       # (P,) path lengths
    goals: np.ndarray         # (P,) raw goal of each path
    done: np.ndarray          # (P,) True if the path ended by termination (ant), not by the horizon

    def path_returns(self, family):
        """Undiscounted return of each path (rllab AverageReturn averages these)."""
        ends = np.cumsum(self.lengths)
        return np.add.reduceat(self.rewards[family], ends - self.lengths) if len(ends) else np.zeros(0)


@dataclass
class LocoBatch:
    groups: list
    family: str
    stats: dict = field(default_factory=dict)

    def average_return(self, family=None):
        """Mean over all paths of all groups (AverageReturn of the training logs)."""
        return float(np.mean(np.concatenate([g.path_returns(family or self.family) for g in self.groups])))

    def per_group_return(self, family=None):
        """Mean return of the paths of each group (test protocol: AverageReturn of each goal's run)."""
        return np.array([g.path_returns(family or self.family).mean() for g in self.groups])

    @property
    def transitions(self):
        return int(sum(g.lengths.sum() for g in self.groups))

    @property
    def paths(self):
        return int(sum(len(g.lengths) for g in self.groups))


def merge(batch):
    """All groups in one (plain TRPO processes the whole batch together: L2-PRE with 8 fixed goals)."""
    gs = batch.groups
    one = Group(np.concatenate([g.obs for g in gs]), np.concatenate([g.actions for g in gs]),
                {f: np.concatenate([g.rewards[f] for g in gs]) for f in FAMILIES},
                np.concatenate([g.velocity for g in gs]), np.concatenate([g.lengths for g in gs]),
                np.concatenate([g.goals for g in gs]), np.concatenate([g.done for g in gs]))
    return LocoBatch([one], batch.family, batch.stats)


class Sampler:
    """Owns the MjBatch of one task (capacity = the most robots any phase needs at once)."""

    def __init__(self, task, family, capacity, workers=None, comvel="literal", horizon=HORIZON,
                 device=torch.device("cpu"), nonlinearity="relu", overlap=True):
        self.task, self.family, self.horizon = task, family, horizon
        self.sim = MjBatch(task, capacity, workers=workers, comvel=comvel)
        self.physics = self.sim.physics
        self.capacity, self.device, self.nonlinearity, self.overlap = capacity, device, nonlinearity, overlap
        self.act_dim = self.sim.nu

    def close(self):
        self.sim.close()

    # --------------------------------------------------------------------------------------- policy

    def _actions(self, params, obs, slots_of_half, noise_now):
        """Policy on the robots of one half: obs (G, S_h, D) -> actions (G, S_h, A) float64."""
        # float32 in numpy: torch's CPU threads would compete with the physics processes for the cores
        start = time.perf_counter()
        x = torch.from_numpy(obs.astype(np.float32)).to(self.device)
        with torch.no_grad():
            mean, log_std = pol.forward(params, x, self.nonlinearity)
            std = torch.exp(log_std)
        mean, std = mean.cpu().numpy().astype(np.float64), std.cpu().numpy().astype(np.float64)
        self._timers["policy"] += time.perf_counter() - start
        return mean + std * noise_now

    # -------------------------------------------------------------------------------------- sampling

    def sample(self, *args, **kwargs):
        """See _sample. With the policy on the CPU, torch uses one thread while sampling: its threads would
        compete with the physics processes (the network is small), and a fixed thread count keeps the
        result independent of the number of processes (the matmul's last bits depend on the threads)."""
        if self.device.type != "cpu":
            return self._sample(*args, **kwargs)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return self._sample(*args, **kwargs)
        finally:
            torch.set_num_threads(threads)

    def _sample(self, params, keys, goals=None, mode="exact", trajectories=None, transitions=None,
                slots=None, oracle=False, path_goals=False):
        """Roll out one batch.

        params: shared dict or per-group (G, ...); keys: (G, k) int key of each group; goals: (G,) raw
        goal per group, or None with path_goals=True (a new goal per path, drawn from its own key).
        mode 'exact' uses `trajectories` slots per group; 'budget' uses `slots` per group (default: as
        many as whole paths fit in the budget) and keeps whole paths until `transitions` per group.
        """
        self._timers = {"policy": 0.0, "physics_wait": 0.0}
        started = time.perf_counter()
        keys = np.asarray(keys, dtype=np.int64)
        G, H, A = len(keys), self.horizon, self.act_dim
        if mode == "exact":
            S = int(trajectories)
            budget = None
        elif mode == "budget":
            budget = int(transitions)
            S = int(slots or -(-budget // H))
        else:
            raise ValueError(mode)
        n = G * S
        if n > self.capacity:
            raise ValueError(f"{n} robots > capacidad {self.capacity}")
        base_dim = self.sim.obs_dim
        D = base_dim + (1 if oracle else 0)
        slot_ids = np.arange(n)
        group_of = slot_ids // S
        local = slot_ids % S
        halves = [slot_ids[local < S // 2], slot_ids[local >= S // 2]] if S >= 2 else [slot_ids]
        overlap = self.overlap and len(halves) == 2  # with one half its own step would still be running

        obs_buf = np.zeros((n, H, D))
        act_buf = np.zeros((n, H, A))
        vel_buf = np.zeros((n, H))
        rew_buf = {f: np.zeros((n, H)) for f in FAMILIES}
        noise = np.zeros((n, H, A))
        t = np.zeros(n, dtype=np.int64)
        active = np.zeros(n, dtype=bool)
        path_of = np.full(n, -1, dtype=np.int64)
        goal_of_slot = np.zeros(n)
        current_obs = np.zeros((n, D))
        scaled = np.zeros((n, A))
        next_k = np.zeros(G, dtype=np.int64)
        finished = [dict() for _ in range(G)]   # k -> (length, done, arrays)
        running_len = [dict() for _ in range(G)]  # k -> current length lower bound
        idle = [[] for _ in range(G)]  # free slots of each group (budget mode)

        def goal_for(g, k):
            if path_goals:
                return float(sample_goals(self.task, np.random.default_rng([*keys[g], k, TAG_GOAL])))
            return float(goals[g])

        def launch(new_slots):
            if len(new_slots) == 0:
                return
            new_slots = np.asarray(new_slots, dtype=np.int64)
            reset_keys = []
            for s in new_slots:
                g = group_of[s]
                k = next_k[g]
                next_k[g] += 1
                path_of[s] = k
                goal_of_slot[s] = goal_for(g, k)
                noise[s] = np.random.default_rng([*keys[g], k, TAG_NOISE]).standard_normal((H, A))
                reset_keys.append([*keys[g], k, TAG_RESET])
                running_len[g][k] = 0
                t[s] = 0
                active[s] = True
            self.sim.reset(new_slots, reset_keys)
            self._observe(current_obs, new_slots, goal_of_slot, oracle)

        def wanted(g, extra):
            """Start one more path in group g now (`extra` = paths already decided in this round)?

            Never if it cannot be needed: the steps before it already reach the budget, counting running
            paths at their current length (a lower bound). Otherwise, if the group has paths running, only
            if the budget is not reached either when each running path lasts at least the mean length of
            the finished ones (this avoids simulating paths that would be dropped). Which paths are kept
            does not depend on this choice, only how many are simulated in vain.
            """
            k = next_k[g]
            done_lengths = [length for j, (length, *_) in finished[g].items() if j < k]
            running = [length for j, length in running_len[g].items() if j < k] + [0] * extra
            if sum(done_lengths) + sum(running) >= budget:
                return False
            if not running:
                return True
            guess = float(np.mean(done_lengths)) if done_lengths else float(H)
            return sum(done_lengths) + sum(max(length, guess) for length in running) < budget

        def schedule():
            relaunch = []
            for g in range(G):
                extra = 0
                while extra < len(idle[g]) and wanted(g, extra):
                    extra += 1
                relaunch += idle[g][:extra]
                del idle[g][:extra]
            launch(relaunch)

        launch(slot_ids)
        params_dev = pol.to(params, self.device)

        def act(half):
            live = half[active[half]]
            if len(live) == 0:
                return live
            obs = current_obs[half].reshape(G, -1, D)
            now = noise[half, np.minimum(t[half], H - 1)].reshape(G, -1, A)
            actions = self._actions(params_dev, obs, half, now).reshape(-1, A)
            sel = active[half]
            act_buf[live, t[live]] = actions[sel]
            obs_buf[live, t[live]] = current_obs[live]
            scaled[live] = self.physics.scale_action(actions[sel])
            return live

        def finish(live):
            base = self.sim.obs[live]
            vel = self.sim.vel[live].copy()
            steps = t[live]
            vel_buf[live, steps] = vel
            for f in FAMILIES:
                rew_buf[f][live, steps] = rewards(self.task, f, vel, scaled[live], base, goal_of_slot[live])
            done = done_of(self.task, base)
            t[live] += 1
            self._observe(current_obs, live, goal_of_slot, oracle)
            if budget is not None:
                for s in live:
                    running_len[group_of[s]][path_of[s]] = t[s]
            ended = live[done | (t[live] >= H)]
            ended_done = done[done | (t[live] >= H)]
            for s, d in zip(ended, ended_done):
                g, k, length = group_of[s], path_of[s], t[s]
                finished[g][k] = (length, bool(d), obs_buf[s, :length].copy(), act_buf[s, :length].copy(),
                                  vel_buf[s, :length].copy(), {f: rew_buf[f][s, :length].copy() for f in FAMILIES},
                                  goal_of_slot[s])
                running_len[g].pop(k, None)
                active[s] = False
                if budget is not None:
                    idle[g].append(s)
            if budget is not None:
                schedule()

        pending = None  # (live slots) whose step is running in the workers
        while active.any():
            for half in halves:
                live = act(half)
                if pending is not None:
                    self._wait()
                    finish(pending)
                    pending = None
                if len(live) == 0:
                    continue
                self.sim.ctrl[live] = scaled[live]
                self.sim.submit("step", live)
                if overlap:
                    pending = live
                else:
                    self._wait()
                    finish(live)
        if pending is not None:
            self._wait()
            finish(pending)
        batch = self._assemble(finished, budget)
        batch.stats.update(policy_seconds=self._timers["policy"], physics_wait_seconds=self._timers["physics_wait"],
                           seconds=time.perf_counter() - started)
        return batch

    def _wait(self):
        """Wait for the workers (P2: time the main process spends waiting for the physics)."""
        start = time.perf_counter()
        self.sim.wait()
        self._timers["physics_wait"] += time.perf_counter() - start

    def _observe(self, current_obs, slots, goal_of_slot, oracle):
        base = self.sim.obs[slots]
        if oracle:
            current_obs[slots] = np.concatenate([base, oracle_value(self.task, goal_of_slot[slots])[:, None]], 1)
        else:
            current_obs[slots] = base

    def _assemble(self, finished, budget):
        groups = []
        for paths in finished:
            keep, total = [], 0
            for k in sorted(paths):
                if budget is not None and total >= budget:
                    break
                keep.append(paths[k])
                total += paths[k][0]
            groups.append(Group(
                obs=np.concatenate([p[2] for p in keep]), actions=np.concatenate([p[3] for p in keep]),
                rewards={f: np.concatenate([p[5][f] for p in keep]) for f in FAMILIES},
                velocity=np.concatenate([p[4] for p in keep]),
                lengths=np.array([p[0] for p in keep], dtype=np.int64),
                goals=np.array([p[6] for p in keep]), done=np.array([p[1] for p in keep])))
        launched = sum(len(p) for p in finished)
        all_lengths = [[int(paths[k][0]) for k in sorted(paths)] for paths in finished]
        return LocoBatch(groups, self.family, {"launched_paths": launched, "launched_lengths": all_lengths})


# ------------------------------------------------------------------------------------- loss inputs


def to_data(batch, algo_cfg, device, family=None):
    """process_samples per group (in-sample baseline, normalized advantages) -> maml_rl.Data, padded."""
    from maml.maml_rl import Data

    family = family or batch.family
    processed = bl.process_paths(
        [{"obs": g.obs, "rewards": g.rewards[family], "lengths": g.lengths} for g in batch.groups],
        algo_cfg["discount"], algo_cfg.get("gae_lambda", 1.0), algo_cfg["baseline_reg"],
        algo_cfg["center_advantages"], device)
    G = len(batch.groups)
    M = max(len(g.obs) for g in batch.groups)
    D, A = batch.groups[0].obs.shape[1], batch.groups[0].actions.shape[1]
    obs = np.zeros((G, M, D), dtype=np.float32)
    actions = np.zeros((G, M, A), dtype=np.float32)
    adv = np.zeros((G, M), dtype=np.float32)
    mask = np.zeros((G, M), dtype=np.float32)
    for i, (g, p) in enumerate(zip(batch.groups, processed)):
        m = len(g.obs)
        obs[i, :m], actions[i, :m], adv[i, :m], mask[i, :m] = g.obs, g.actions, p["advantages"], 1.0
    t = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
    return Data(t(obs), t(actions), t(adv), t(mask))
