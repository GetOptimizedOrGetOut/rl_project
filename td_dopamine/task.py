"""Cue -> behavior -> reward trial structure and stimulus representation.

Mirrors the instrumental task in Schultz, Dayan & Montague (1997): a sensory
cue (light) is followed by a behavioral response (lever press), which is
followed by a juice reward. Each event that can carry predictive information
(the cue and the behavior) is represented by a tapped delay line, i.e. a
complete serial compound: one binary feature for every time step elapsed
since the event's onset. Reward itself is not a predictor, only a target.

The delay from lever press to reward can optionally be randomized from trial
to trial: with reward_jitter = (lo, hi), each trial's reward arrives at
reward_time + k for k drawn uniformly from the integers lo..hi.
"""

from dataclasses import dataclass

import numpy as np

# Event names, in the order their delay lines are laid out in feature space.
# "added_cue" is a second sensory cue, used in the blocking (shown with "cue")
# and second-order conditioning (shown before "cue") demonstrations.
PREDICTORS = ("cue", "behavior", "added_cue")


@dataclass(frozen=True)
class TaskConfig:
    n_steps: int = 50          # time steps per trial (1 step ~ 50-100 ms)
    cue_time: int = 10         # onset of the conditioned stimulus (light)
    behavior_time: int = 20    # lever press, a fixed latency after the cue
    reward_time: int = 30      # juice delivery, a fixed delay after the press
    reward_magnitude: float = 1.0
    added_cue_time: int | None = None  # onset of "added_cue"; None means together with the cue
    reward_jitter: tuple[int, int] = (0, 0)  # (lo, hi) offsets of the reward from reward_time

    def __post_init__(self):
        if not 0 <= self.cue_time < self.behavior_time < self.reward_time < self.n_steps:
            raise ValueError("Require 0 <= cue < behavior < reward < n_steps.")
        if self.added_cue_time is not None and not 0 <= self.added_cue_time < self.behavior_time:
            raise ValueError("Require 0 <= added_cue_time < behavior.")
        lo, hi = self.reward_jitter
        if lo > hi:
            raise ValueError(f"reward_jitter must be (lo, hi) with lo <= hi, got {self.reward_jitter}.")
        if not self.behavior_time < self.reward_time + lo or not self.reward_time + hi < self.n_steps:
            raise ValueError(
                f"reward_jitter {self.reward_jitter} puts the reward at t = {self.reward_time + lo}.."
                f"{self.reward_time + hi}; it must stay after the lever press (t = {self.behavior_time}) "
                f"and inside the trial (t < {self.n_steps}).")

    @property
    def jittered(self) -> bool:
        return self.reward_jitter != (0, 0)

    @property
    def reward_window(self) -> tuple[int, int]:
        """Earliest and latest possible reward times."""
        lo, hi = self.reward_jitter
        return self.reward_time + lo, self.reward_time + hi

    def sample_reward_time(self, rng: np.random.Generator) -> int:
        """Draw one trial's reward time, uniform over the reward window."""
        first, last = self.reward_window
        return int(rng.integers(first, last + 1))

    def onset(self, cue: str) -> int:
        if cue == "added_cue" and self.added_cue_time is not None:
            return self.added_cue_time
        return self.cue_time

    @property
    def n_features(self) -> int:
        return len(PREDICTORS) * self.n_steps


@dataclass(frozen=True)
class Trial:
    kind: str
    X: np.ndarray   # (n_steps, n_features) stimulus representation x(t)
    r: np.ndarray   # (n_steps,) primary reward r(t)


def delay_line(cfg: TaskConfig, event: str, onset: int) -> np.ndarray:
    """Tapped delay line for one event: feature k is on exactly k steps after onset."""
    X = np.zeros((cfg.n_steps, cfg.n_features))
    offset = PREDICTORS.index(event) * cfg.n_steps
    t = np.arange(onset, cfg.n_steps)
    X[t, offset + (t - onset)] = 1.0
    return X


def make_trial(cfg: TaskConfig, kind: str = "rewarded", cues: tuple[str, ...] = ("cue",),
               reward_time: int | None = None) -> Trial:
    """Build one trial.

    kind:
      "rewarded"     cue -> behavior -> reward (the training trial)
      "omission"     cue -> behavior -> (reward withheld)
      "unpredicted"  reward alone, with no preceding cue or behavior

    cues: which sensory cues are shown ("cue", "added_cue", or both), each at cfg.onset(cue).

    reward_time: when the reward is delivered on this trial; defaults to cfg.reward_time.
      Pass cfg.sample_reward_time(rng) to randomize the press -> reward delay.
    """
    if kind not in ("rewarded", "omission", "unpredicted"):
        raise ValueError(f"Unknown trial kind: {kind!r}")
    if not set(cues) <= {"cue", "added_cue"}:
        raise ValueError(f"Unknown cue in {cues!r}")
    if reward_time is None:
        reward_time = cfg.reward_time
    if not cfg.behavior_time < reward_time < cfg.n_steps:
        raise ValueError(f"Require behavior < reward_time < n_steps, got reward_time = {reward_time}.")

    X = np.zeros((cfg.n_steps, cfg.n_features))
    r = np.zeros(cfg.n_steps)

    if kind in ("rewarded", "omission"):
        for cue in cues:
            X += delay_line(cfg, cue, cfg.onset(cue))
        X += delay_line(cfg, "behavior", cfg.behavior_time)
    if kind in ("rewarded", "unpredicted"):
        r[reward_time] = cfg.reward_magnitude

    return Trial(kind, X, r)
