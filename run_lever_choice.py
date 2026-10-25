"""Choosing to pull the lever: TD(0) with a binary action at every time step.

At each time step the agent chooses one of two actions: pull the lever, or do
nothing. Only a pull at the moment the cue appears (t = cue_time, i.e. as an
immediate response to the cue) counts: the lever registers, and the reward
arrives at reward_time. Any other choice leads to no reward. Pulls at other
times have no effect on the environment.

The value learner (critic) is the same TD(0) model as in run_experiment.py:
same complete-serial-compound stimulus, same update rule, same alpha and gamma.
The cue starts its delay line at cue_time, and a registered pull starts the
"behavior" delay line on the next step, just as the scripted lever press did.

To choose actions, the agent adds the simplest learner the paper suggests:
"take actions correlated with increased dopamine activity". An actor holds a
probability of pulling at each time step, p(t) = sigmoid(theta . y(t)), where
y(t) is the cue's delay line plus a "no cue yet" indicator. After acting at time t, the TD
error delta(t+1) says whether things turned out better or worse than expected,
and the actor makes that action more or less likely:

    theta <- theta + beta * delta(t+1) * (a(t) - p(t)) * y(t)

Usage:  python run_lever_choice.py [--trials N] [--alpha A] [--beta B] [--seed S] [--show]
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
    """Cue at cue_time; a pull at cue_time registers and earns the reward at reward_time."""

    def __init__(self, cfg: TaskConfig):
        self.cfg = cfg
        self.response_time = cfg.cue_time
        self.cue = delay_line(cfg, "cue", cfg.cue_time)
        self.lever = delay_line(cfg, "behavior", self.response_time + 1)

    def features(self, t: int, registered: bool) -> np.ndarray:
        """Critic stimulus x(t): the cue's delay line, plus the lever's once a pull registers."""
        return self.cue[t] + self.lever[t] if registered else self.cue[t]

    def actor_features(self, t: int) -> np.ndarray:
        """Actor input y(t): time since the cue (cue delay line), or a "no cue yet" indicator.

        Exactly one feature is on at each step, so the choice at each moment is
        learned separately (a shared bias would spread a learned pull to every step).
        """
        return np.append(self.cue[t, :self.cfg.n_steps], float(t < self.cfg.cue_time))

    def reward(self, t: int, registered: bool) -> float:
        return self.cfg.reward_magnitude if registered and t == self.cfg.reward_time else 0.0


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


def mark_events(ax, cfg, color=MUTED):
    ax.axvline(cfg.cue_time, color=color, lw=1, ls="-", label="Cue (pull counts here)", zorder=0)
    ax.axvline(cfg.reward_time, color=color, lw=1, ls=":", label="Reward time", zorder=0)


def plot(cfg, deltas, p_cue, rewarded, policy_start, policy_end, probes, path):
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

    # Policy within a trial, before and after training.
    ax = fig.add_subplot(grid[0, 1])
    mark_events(ax, cfg)
    ax.plot(t, policy_start, color=MUTED, lw=2, ls="--", label="Trial 1")
    ax.plot(t, policy_end, color=PULL, lw=2, label=f"After trial {len(deltas)}")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("P(pull)", color=INK)
    ax.set_title("Policy: probability of pulling at each step", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style_axis(ax)

    # delta(t) on every trial.
    ax = fig.add_subplot(grid[1, 0])
    im = ax.imshow(deltas, aspect="auto", origin="lower", cmap="RdBu_r",
                   norm=TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0), interpolation="nearest",
                   extent=(-0.5, cfg.n_steps - 0.5, 0.5, len(deltas) + 0.5))
    mark_events(ax, cfg, color=INK)
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("Trial", color=INK)
    ax.set_title("δ(t) on every trial", loc="left", fontsize=11, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.05)

    # After training: delta(t) when the agent pulls at the cue vs. when it does nothing.
    ax = fig.add_subplot(grid[1, 1])
    mark_events(ax, cfg)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.plot(t, probes["pull"], color=PULL, lw=2, label="Pulls at the cue")
    ax.plot(t, probes["wait"], color=WAIT, lw=2, ls="--", label="Does nothing at the cue")
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("δ(t)", color=INK)
    ax.set_title("After training: δ(t) for each choice", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axis(ax)

    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--alpha", type=float, default=0.3, help="critic (TD(0)) learning rate")
    parser.add_argument("--beta", type=float, default=0.5, help="actor learning rate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", action="store_true", help="open the figure window after saving")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = TaskConfig()
    task = LeverTask(cfg)
    critic = TDModel(cfg.n_features, alpha=args.alpha, gamma=1.0)
    actor = Actor(cfg.n_steps + 1, beta=args.beta)
    rng = np.random.default_rng(args.seed)

    policy_start = policy(task, actor)
    deltas = np.zeros((args.trials, cfg.n_steps))
    p_cue = np.zeros(args.trials)
    rewarded = np.zeros(args.trials)
    for i in range(args.trials):
        p_cue[i] = actor.prob(task.actor_features(task.response_time))
        deltas[i], _, _, rewarded[i] = run_trial(task, critic, actor, rng)
    policy_end = policy(task, actor)

    probes = {name: run_trial(task, critic, actor, rng, learn=False, forced=a)[0]
              for name, a in (("pull", 1), ("wait", 0))}

    c, r = cfg.cue_time, cfg.reward_time
    print(f"P(pull) at the cue: trial 1 {p_cue[0]:.2f}, end {policy_end[c]:.3f}")
    print(f"Rewarded trials: first 50 {rewarded[:50].mean():.0%}, last 50 {rewarded[-50:].mean():.0%}")
    print(f"{'after training':<28}{'d@cue':>8}{'d@cue+1':>9}{'d@reward':>10}")
    for name, d in probes.items():
        print(f"{name:<28}{d[c]:>8.3f}{d[c + 1]:>9.3f}{d[r]:>10.3f}")

    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / "lever_choice.png"
    plot(cfg, deltas, p_cue, rewarded, policy_start, policy_end, probes, path)
    print(f"Saved {path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
