"""Linear TD(0) value learner (Montague, Dayan & Sejnowski 1996; Schultz et al. 1997).

    V(t)     = w . x(t)
    delta(t) = r(t) + gamma * V(t) - V(t-1)
    w       <- w + alpha * delta(t) * x(t-1)

delta(t) is the prediction error that the paper identifies with the phasic
firing of midbrain dopamine neurons. The time index is written so that
delta(t) is aligned with the event that causes it (cue, behavior or reward).
"""

import numpy as np

from .task import Trial


class TDModel:
    def __init__(self, n_features: int, alpha: float = 0.3, gamma: float = 1.0):
        self.alpha = alpha
        self.gamma = gamma
        self.w = np.zeros(n_features)

    def value(self, x: np.ndarray) -> float:
        return float(x @ self.w)

    def step(self, x_prev: np.ndarray, v_prev: float, x: np.ndarray, r: float,
             learn: bool = True) -> tuple[float, float]:
        """One TD(0) step: return (delta(t), V(t)) and update the weights of x(t-1)."""
        v = self.value(x)
        delta = r + self.gamma * v - v_prev
        if learn:
            self.w += self.alpha * delta * x_prev
        return delta, v

    def run_trial(self, trial: Trial, learn: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Step through one trial online; return (delta, V) per time step.

        Before the trial starts there is no stimulus, so V(-1) = 0 and x(-1) = 0.
        This is why an unpredictably timed cue can itself evoke a positive delta.
        """
        n_steps = len(trial.r)
        delta = np.zeros(n_steps)
        V = np.zeros(n_steps)

        x_prev = np.zeros_like(self.w)
        v_prev = 0.0
        for t in range(n_steps):
            x = trial.X[t]
            delta[t], V[t] = self.step(x_prev, v_prev, x, trial.r[t], learn)
            x_prev, v_prev = x, self.value(x)
        return delta, V
