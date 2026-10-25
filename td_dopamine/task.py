"""Cue -> behavior -> reward trial structure and stimulus representation.

Mirrors the instrumental task in Schultz, Dayan & Montague (1997): a sensory
cue (light) is followed by a behavioral response (lever press), which is
followed by a juice reward. Each event that can carry predictive information
(the cue and the behavior) is represented by a tapped delay line, i.e. a
complete serial compound: one binary feature for every time step elapsed
since the event's onset. Reward itself is not a predictor, only a target.
"""

from dataclasses import dataclass

import numpy as np

# Event names, in the order their delay lines are laid out in feature space.
# "added_cue" is a second sensory cue shown at the same time as "cue"; it is
# only used in the blocking demonstration.
PREDICTORS = ("cue", "behavior", "added_cue")


@dataclass(frozen=True)
class TaskConfig:
    n_steps: int = 50          # time steps per trial (1 step ~ 50-100 ms)
    cue_time: int = 10         # onset of the conditioned stimulus (light)
    behavior_time: int = 20    # lever press, a fixed latency after the cue
    reward_time: int = 30      # juice delivery, a fixed delay after the press
    reward_magnitude: float = 1.0

    def __post_init__(self):
        if not 0 <= self.cue_time < self.behavior_time < self.reward_time < self.n_steps:
            raise ValueError("Require 0 <= cue < behavior < reward < n_steps.")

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


def make_trial(cfg: TaskConfig, kind: str = "rewarded", cues: tuple[str, ...] = ("cue",)) -> Trial:
    """Build one trial.

    kind:
      "rewarded"     cue -> behavior -> reward (the training trial)
      "omission"     cue -> behavior -> (reward withheld)
      "unpredicted"  reward alone, with no preceding cue or behavior

    cues: which sensory cues are shown at cue_time ("cue", "added_cue", or both).
    """
    if kind not in ("rewarded", "omission", "unpredicted"):
        raise ValueError(f"Unknown trial kind: {kind!r}")
    if not set(cues) <= {"cue", "added_cue"}:
        raise ValueError(f"Unknown cue in {cues!r}")

    X = np.zeros((cfg.n_steps, cfg.n_features))
    r = np.zeros(cfg.n_steps)

    if kind in ("rewarded", "omission"):
        for cue in cues:
            X += delay_line(cfg, cue, cfg.cue_time)
        X += delay_line(cfg, "behavior", cfg.behavior_time)
    if kind in ("rewarded", "unpredicted"):
        r[cfg.reward_time] = cfg.reward_magnitude

    return Trial(kind, X, r)
