"""Choosing to pull the lever: TD(0) with a binary action at every time step.

At each time step the agent chooses one of two actions: pull the lever, or do
nothing. The cue appears at a random time on each trial. Only a pull at the
moment the cue appears (an immediate response to the cue) counts: the lever
registers, and the reward arrives a fixed delay after the cue (the original
cue -> reward interval, reward_time - cue_time). Any other choice leads to no
reward. Pulls at other times have no effect on the environment.

The value learner (critic) is the same TD(0) model as in run_experiment.py:
same complete-serial-compound stimulus, same update rule, same alpha and gamma.
The cue starts its delay line at its onset, and a registered pull starts the
"behavior" delay line on the next step, just as the scripted lever press did.

To choose actions, the agent adds the simplest learner the paper suggests:
"take actions correlated with increased dopamine activity". An actor holds a
probability of pulling at each time step, p(t) = sigmoid(theta . y(t)), where
y(t) is the cue's delay line plus a "no cue yet" indicator. After acting at time t, the TD
error delta(t+1) says whether things turned out better or worse than expected,
and the actor makes that action more or less likely:

    theta <- theta + beta * delta(t+1) * (a(t) - p(t)) * y(t)

Because the cue's onset varies, pulling at a fixed clock time earns nothing on
most trials; the agent has to respond to the cue itself.

Usage:  python run_lever_choice.py [--trials N] [--cue-min T] [--cue-max T]
                                   [--alpha A] [--beta B] [--seed S] [--show]
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from td_dopamine import TaskConfig, TDModel
from td_dopamine.task import delay_line

FIG_DIR = Path(__file__).parent / "figures"

INK = "#1f2933"
MUTED = "#7b8794"
PULL = "#2a78d6"
WAIT = "#eb6834"
REWARD = "#1baf7a"


class LeverTask:
    """One trial layout: cue at cue_time; a pull then registers and earns the reward
    reward_delay steps after the cue."""

    def __init__(self, cfg: TaskConfig, cue_time: int):
        self.cfg = cfg
        self.cue_time = cue_time
        self.response_time = cue_time
        self.reward_time = cue_time + (cfg.reward_time - cfg.cue_time)
        if self.reward_time >= cfg.n_steps:
            raise ValueError(f"Cue at {cue_time} puts the reward past the end of the trial.")
        self.cue = delay_line(cfg, "cue", cue_time)
        self.lever = delay_line(cfg, "behavior", self.response_time + 1)

    def features(self, t: int, registered: bool) -> np.ndarray:
        """Critic stimulus x(t): the cue's delay line, plus the lever's once a pull registers."""
        return self.cue[t] + self.lever[t] if registered else self.cue[t]

    def actor_features(self, t: int) -> np.ndarray:
        """Actor input y(t): time since the cue (cue delay line), or a "no cue yet" indicator.

        Exactly one feature is on at each step, so the choice at each moment is
        learned separately (a shared bias would spread a learned pull to every step).
        """
        return np.append(self.cue[t, :self.cfg.n_steps], float(t < self.cue_time))

    def reward(self, t: int, registered: bool) -> float:
        return self.cfg.reward_magnitude if registered and t == self.reward_time else 0.0


class Actor:
    def __init__(self, n_features: int, beta: float):
        self.beta = beta
        self.theta = np.zeros(n_features)  # p(pull) = 0.5 everywhere at the start

    def prob(self, y: np.ndarray) -> float:
        return float(1.0 / (1.0 + np.exp(-(y @ self.theta))))

    def update(self, y: np.ndarray, action: int, p: float, delta: float):
        self.theta += self.beta * delta * (action - p) * y


def run_trial(task, critic, actor, rng, learn=True, forced=None):
    """One trial. `forced` overrides the choice at the response time (1 pull, 0 wait).

    Returns delta(t), V(t), the actions taken, and whether the reward was earned.
    """
    n = task.cfg.n_steps
    delta, V, actions = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)
    x_prev, v_prev = np.zeros_like(critic.w), 0.0
    registered = False
    y_prev = a_prev = p_prev = None
    for t in range(n):
        x = task.features(t, registered)
        delta[t], V[t] = critic.step(x_prev, v_prev, x, task.reward(t, registered), learn)
        x_prev, v_prev = x, critic.value(x)
        if learn and y_prev is not None:
            actor.update(y_prev, a_prev, p_prev, delta[t])

        y = task.actor_features(t)
        p = actor.prob(y)
        a = int(rng.random() < p)
        if forced is not None and t == task.response_time:
            a = forced
        if a and t == task.response_time:
            registered = True
        actions[t] = a
        y_prev, a_prev, p_prev = y, a, p
    return delta, V, actions, registered


def policy(task, actor):
    return np.array([actor.prob(task.actor_features(t)) for t in range(task.cfg.n_steps)])


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def mark_events(ax, task, color=MUTED):
    ax.axvline(task.cue_time, color=color, lw=1, ls="-", label="Cue (pull counts here)", zorder=0)
    ax.axvline(task.reward_time, color=color, lw=1, ls=":", label="Reward time", zorder=0)


def plot(cfg, deltas, cue_times, p_cue, rewarded, policies, probe_task, probes, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    fig = plt.figure(figsize=(11, 8.5))
    grid = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.3)
    trials = np.arange(1, len(deltas) + 1)
    t = np.arange(cfg.n_steps)

    # Learning curve: probability of pulling at the cue, and how often reward is earned.
    ax = fig.add_subplot(grid[0, 0])
    window = 20
    rate = np.convolve(rewarded, np.ones(window) / window, mode="valid")
    ax.plot(trials, p_cue, color=PULL, lw=2, label="P(pull) at the cue")
    ax.plot(trials[window - 1:], rate, color=REWARD, lw=2, label=f"Rewarded trials ({window}-trial mean)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Trial", color=INK)
    ax.set_ylabel("Probability", color=INK)
    ax.set_title("Learning to pull at the cue", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axis(ax)

    # Trained policy within a trial, for two different cue times: the pull follows the cue.
    ax = fig.add_subplot(grid[0, 1])
    for (task, p), color in zip(policies, (PULL, WAIT)):
        ax.axvline(task.cue_time, color=color, lw=1, alpha=0.6, zorder=0)
        ax.plot(t, p, color=color, lw=2, label=f"Cue at t = {task.cue_time}")
    ax.axhline(0.5, color=MUTED, lw=1, ls="--", label="Trial 1 (all steps)", zorder=0)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("P(pull)", color=INK)
    ax.set_title(f"Policy after trial {len(deltas)}: P(pull) at each step", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style_axis(ax)

    # delta(t) on every trial, with each trial's cue onset marked.
    ax = fig.add_subplot(grid[1, 0])
    im = ax.imshow(deltas, aspect="auto", origin="lower", cmap="RdBu_r",
                   norm=TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0), interpolation="nearest",
                   extent=(-0.5, cfg.n_steps - 0.5, 0.5, len(deltas) + 0.5))
    ax.scatter(cue_times - 0.5, trials, marker="|", s=6, color=INK, linewidths=0.6, label="Cue onset")
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("Trial", color=INK)
    ax.set_title("δ(t) on every trial", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=True, fontsize=8, loc="upper right", markerscale=3)
    fig.colorbar(im, ax=ax, fraction=0.05)

    # After training: delta(t) when the agent pulls at the cue vs. when it does nothing.
    ax = fig.add_subplot(grid[1, 1])
    mark_events(ax, probe_task)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.plot(t, probes["pull"], color=PULL, lw=2, label="Pulls at the cue")
    ax.plot(t, probes["wait"], color=WAIT, lw=2, ls="--", label="Does nothing at the cue")
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("δ(t)", color=INK)
    ax.set_title(f"After training: δ(t) for each choice (cue at t = {probe_task.cue_time})",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axis(ax)

    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--cue-min", type=int, default=5, help="earliest cue onset")
    parser.add_argument("--cue-max", type=int, default=25, help="latest cue onset (reward must fit in the trial)")
    parser.add_argument("--alpha", type=float, default=0.3, help="critic (TD(0)) learning rate")
    parser.add_argument("--beta", type=float, default=0.5, help="actor learning rate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", action="store_true", help="open the figure window after saving")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = TaskConfig()
    tasks = {c: LeverTask(cfg, c) for c in range(args.cue_min, args.cue_max + 1)}
    critic = TDModel(cfg.n_features, alpha=args.alpha, gamma=1.0)
    actor = Actor(cfg.n_steps + 1, beta=args.beta)
    rng = np.random.default_rng(args.seed)

    deltas = np.zeros((args.trials, cfg.n_steps))
    cue_times = rng.integers(args.cue_min, args.cue_max + 1, size=args.trials)
    p_cue = np.zeros(args.trials)
    rewarded = np.zeros(args.trials)
    for i, c in enumerate(cue_times):
        task = tasks[c]
        p_cue[i] = actor.prob(task.actor_features(task.response_time))
        deltas[i], _, _, rewarded[i] = run_trial(task, critic, actor, rng)

    examples = (tasks[args.cue_min + 2], tasks[args.cue_max - 2])
    policies = [(task, policy(task, actor)) for task in examples]
    probe_task = tasks[(args.cue_min + args.cue_max) // 2]
    probes = {name: run_trial(probe_task, critic, actor, rng, learn=False, forced=a)[0]
              for name, a in (("pull", 1), ("wait", 0))}

    print(f"Cue onset drawn uniformly from t = [{args.cue_min}, {args.cue_max}] on each trial")
    print(f"P(pull) at the cue: trial 1 {p_cue[0]:.2f}, end {p_cue[-1]:.3f}")
    print(f"Rewarded trials: first 50 {rewarded[:50].mean():.0%}, last 50 {rewarded[-50:].mean():.0%}")
    for task, p in policies:
        others = np.delete(p, task.cue_time)
        print(f"  cue at t = {task.cue_time:>2}: P(pull) at cue {p[task.cue_time]:.3f}, "
              f"at t = 10 {p[10]:.3f}, mean elsewhere {others.mean():.2f}")
    c, r = probe_task.cue_time, probe_task.reward_time
    print(f"{f'after training, cue at t = {c}':<32}{'d@cue':>8}{'d@cue+1':>9}{'d@reward':>10}")
    for name, d in probes.items():
        print(f"{name:<32}{d[c]:>8.3f}{d[c + 1]:>9.3f}{d[r]:>10.3f}")

    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / "lever_choice.png"
    plot(cfg, deltas, cue_times, p_cue, rewarded, policies, probe_task, probes, path)
    print(f"Saved {path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
