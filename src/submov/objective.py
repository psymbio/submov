"""The cost function minimised by the decomposition, with its exact gradient.

For a recorded velocity ``v`` (one column per axis) and a candidate set of
submovements with summed velocity ``p``, the cost is the normalised squared
error

.. math::

    E = \\frac{\\sum_t \\left[ \\sum_k (p_k(t) - v_k(t))^2
            + (p_s(t) - |v(t)|)^2 \\right]}
             {\\sum_t \\left[ \\sum_k v_k(t)^2 + |v(t)|^2 \\right]}
        + \\text{penalty}

where ``k`` runs over the axes.  The second term in each bracket is only
present in 2D and 3D: ``|v|`` is the measured tangential speed and ``p_s`` is
the *sum of the submovements' individual speeds*.  In 1D the brackets contain
the single axis only.

Two properties of this cost are worth knowing (both are inherited from the
original implementation and are kept so results stay comparable):

* Because ``p_s`` adds speeds rather than taking the speed of the summed
  velocity, overlapping submovements that point in different directions do
  not give zero cost even at their true parameters.
* If a candidate submovement ends after the last sample, the time base is
  extended with zero-velocity samples up to the (rounded) end of that
  submovement, so movement the data do not support is penalised.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constraints import DEFAULT_PAIR_CANCELLATION_PENALTY

__all__ = ["MinimumJerkObjective"]

FloatArray = NDArray[np.float64]


class MinimumJerkObjective:
    """Normalised reconstruction error of a sum of minimum-jerk submovements.

    Parameters
    ----------
    time : array_like, shape (n_samples,)
        Sample times in seconds, increasing.  The first window sample does not
        have to be zero.
    vel : array_like, shape (n_samples,) or (n_samples, d)
        Measured velocity.  A 1D array (or a single column) selects the 1D
        model; two or three columns select the 2D or 3D model.
    timedelta : float, optional
        Sampling interval used when the time base has to be extended past the
        last sample.  Defaults to ``time[1] - time[0]`` (0.005 if there is a
        single sample).
    penalty : dict, optional
        Pair-cancellation penalty settings with keys ``weight``, ``t0Sigma``
        and ``dSigma`` as returned by
        :func:`submov.constraints.resolve_pair_cancellation_penalty`.

    Attributes
    ----------
    dimensions : int
        Number of spatial dimensions of the model.
    parameters_per_submovement : int
        ``dimensions + 2`` (onset, duration, one amplitude per axis).

    Notes
    -----
    Calling the object returns the cost only.  :meth:`value_and_gradient`
    returns the cost together with its exact derivative with respect to every
    parameter, which is what makes the fit fast: a finite-difference gradient
    needs one extra cost evaluation per parameter.

    Examples
    --------
    >>> import numpy as np
    >>> from submov.min_jerk import minimum_jerk_velocity_1d
    >>> t = np.arange(0.0, 1.0, 0.005)
    >>> v = minimum_jerk_velocity_1d(0.2, 0.5, 1.0, t)
    >>> objective = MinimumJerkObjective(t, v)
    >>> round(float(objective([0.2, 0.5, 1.0])), 12)
    0.0
    >>> round(float(objective([0.25, 0.5, 1.0])), 3)  # 50 ms late
    0.116
    """

    def __init__(
        self,
        time: ArrayLike,
        vel: ArrayLike,
        timedelta: float | None = None,
        penalty: Mapping[str, float] | None = None,
    ) -> None:
        time = np.asarray(time, dtype=float)
        vel = np.asarray(vel, dtype=float)
        if time.ndim != 1:
            raise ValueError("time must be 1D")
        if time.size == 0:
            raise ValueError("time must contain at least one sample")
        if vel.ndim == 1:
            vel = vel[:, None]
        if vel.ndim != 2 or vel.shape[1] not in (1, 2, 3):
            raise ValueError("vel must have shape (N,), (N, 1), (N, 2) or (N, 3)")
        if vel.shape[0] != time.size:
            raise ValueError("time and vel must have equal length")

        if timedelta is None:
            timedelta = float(time[1] - time[0]) if time.size > 1 else 0.005
        if not timedelta > 0:
            raise ValueError("time must be increasing (the sampling interval must be > 0)")

        self.dimensions: int = vel.shape[1]
        self.parameters_per_submovement: int = self.dimensions + 2
        self._dt = float(timedelta)
        self._n = time.size
        self._t_end = float(time[-1])

        settings = dict(DEFAULT_PAIR_CANCELLATION_PENALTY)
        if penalty is not None:
            settings.update(penalty)
        self._penalty_weight = float(settings["weight"])
        self._penalty_t0_sigma = float(settings["t0Sigma"])
        self._penalty_d_sigma = float(settings["dSigma"])

        # Working copies, stored as (d, n) and grown with zero velocity when a
        # candidate submovement runs past the last sample.
        self._time = time.copy()
        self._traj = np.ascontiguousarray(vel.T)
        self._speed = np.sqrt(np.sum(self._traj**2, axis=0)) if self.dimensions > 1 else None

        total = float(np.sum(self._traj**2))
        if self.dimensions > 1:
            total *= 2.0  # axes plus the tangential-speed term
        self._scale = total if total != 0 else 1.0

    # ------------------------------------------------------------------
    # evaluation grid
    # ------------------------------------------------------------------
    def _evaluation_length(self, last_end: float) -> int:
        """Number of samples to evaluate on, given the latest submovement end."""
        dt = self._dt
        last_time = np.round(last_end * (1 / dt)) / (1 / dt)
        if last_time <= self._t_end:
            return self._n
        extra = int(np.ceil((last_time + dt - self._t_end) / dt))
        needed = self._n - 1 + extra
        if needed > self._time.size:
            self._grow(needed)
        return needed

    def _grow(self, needed: int) -> None:
        capacity = max(needed, 2 * self._time.size)
        extra = capacity - (self._n - 1)
        # np.arange(start, stop, step)[i] depends only on start, step and i, so
        # this reproduces the sample times of any shorter extension exactly.
        tail = np.arange(self._t_end, self._t_end + (extra + 0.5) * self._dt, self._dt)[:extra]
        self._time = np.concatenate([self._time[: self._n - 1], tail])
        traj = np.zeros((self.dimensions, capacity))
        traj[:, : self._n] = self._traj[:, : self._n]
        self._traj = traj
        if self._speed is not None:
            speed = np.zeros(capacity)
            speed[: self._n] = self._speed[: self._n]
            self._speed = speed

    # ------------------------------------------------------------------
    # cost
    # ------------------------------------------------------------------
    def _evaluate(self, parameters: ArrayLike, need_gradient: bool, need_fit: bool = False):
        d = self.dimensions
        matrix = np.asarray(parameters, dtype=float).reshape(-1, d + 2)
        t0 = matrix[:, 0]
        duration = matrix[:, 1]
        amplitude = matrix[:, 2:]
        end = t0 + duration
        last_end = float(np.max(end))
        if not np.isfinite(last_end):
            raise ValueError("parameters must be finite")

        n_eval = self._evaluation_length(last_end)
        t = self._time[:n_eval]
        traj = self._traj[:, :n_eval]

        tau = (t - t0[:, None]) / duration[:, None]
        active = (t >= t0[:, None]) & (t <= end[:, None]) & (tau >= 0) & (tau <= 1)
        # Outside a submovement tau is set to 0, where the bell and its slope
        # are both exactly zero, so no further masking is needed below.
        tau = np.where(active, tau, 0.0)
        one_minus = 1.0 - tau
        bell = 30.0 * (tau * tau) * (one_minus * one_minus)
        unit = bell / duration[:, None]  # velocity of a unit-amplitude submovement

        predicted = amplitude.T @ unit  # (d, n_eval)
        residual = predicted - traj
        squared = float(np.einsum("ij,ij->", residual, residual))

        speed_residual = None
        norm = None
        if d > 1:
            norm = np.sqrt(np.sum(amplitude * amplitude, axis=1))
            speed_residual = norm @ unit - self._speed[:n_eval]
            squared += float(speed_residual @ speed_residual)

        value = squared / self._scale
        fit = None
        if need_fit:
            fit = predicted[0] if d == 1 else np.ascontiguousarray(predicted.T)

        gradient = None
        if need_gradient:
            gradient = np.empty_like(matrix)
            # d(cost)/d(amplitude)
            grad_amp = unit @ residual.T  # (n_sub, d)
            # weight[i, t] = sum_k A[i, k] * residual[k, t] (+ |A_i| * speed residual)
            weight = amplitude @ residual
            if d > 1:
                safe_norm = np.where(norm > 0, norm, 1.0)
                grad_amp += ((unit @ speed_residual) / safe_norm)[:, None] * amplitude
                weight += norm[:, None] * speed_residual
            slope = 60.0 * tau * one_minus * (1.0 - 2.0 * tau)  # d(bell)/d(tau)
            inv_d2 = 1.0 / (duration * duration)
            gradient[:, 0] = -np.einsum("ij,ij->i", weight, slope) * inv_d2
            gradient[:, 1] = -np.einsum("ij,ij->i", weight, bell + tau * slope) * inv_d2
            gradient[:, 2:] = grad_amp
            gradient *= 2.0 / self._scale

        if self._penalty_weight > 0:
            penalty, penalty_gradient = self._pair_cancellation(t0, duration, amplitude, need_gradient)
            value += penalty
            if need_gradient:
                gradient += penalty_gradient

        if need_gradient:
            gradient = gradient.ravel()
        return value, gradient, fit

    def _pair_cancellation(self, t0, duration, amplitude, need_gradient):
        dt0 = t0[:, None] - t0[None, :]
        dd = duration[:, None] - duration[None, :]
        da = amplitude[:, None, :] - amplitude[None, :, :]
        similarity = np.exp(-((dt0 / self._penalty_t0_sigma) ** 2 + (dd / self._penalty_d_sigma) ** 2))
        distance = np.sum(da * da, axis=2)
        weighted = self._penalty_weight * similarity * distance  # symmetric, zero diagonal
        penalty = 0.5 * float(np.sum(weighted))
        if not need_gradient:
            return penalty, None
        gradient = np.empty((t0.size, amplitude.shape[1] + 2))
        gradient[:, 0] = np.sum(weighted * (-2.0 * dt0 / self._penalty_t0_sigma**2), axis=1)
        gradient[:, 1] = np.sum(weighted * (-2.0 * dd / self._penalty_d_sigma**2), axis=1)
        gradient[:, 2:] = 2.0 * self._penalty_weight * np.einsum("ij,ijk->ik", similarity, da)
        return penalty, gradient

    def __call__(self, parameters: ArrayLike) -> float:
        """Cost of a parameter vector ``[t0, D, A_1..A_d, ...]``."""
        return self._evaluate(parameters, need_gradient=False)[0]

    def value_and_gradient(self, parameters: ArrayLike) -> tuple[float, FloatArray]:
        """Cost and its gradient with respect to every parameter.

        Parameters
        ----------
        parameters : array_like, shape (n_submovements * (d + 2),)
            Candidate parameters.

        Returns
        -------
        value : float
            The cost.
        gradient : ndarray, same length as ``parameters``
            Partial derivatives of the cost.

        Notes
        -----
        The cost is smooth except where a submovement's end crosses a sample
        of the extended time base or an amplitude vector is exactly zero; the
        gradient returned there is a valid one-sided value.
        """
        value, gradient, _ = self._evaluate(parameters, need_gradient=True)
        return value, gradient

    def reconstruct(self, parameters: ArrayLike) -> FloatArray:
        """Summed velocity of the submovements on the evaluation time base.

        Returns
        -------
        ndarray
            Shape ``(n,)`` in 1D and ``(n, d)`` otherwise.  ``n`` equals the
            number of input samples unless a submovement ends after the last
            sample, in which case the result also covers the extension.
        """
        return self._evaluate(parameters, need_gradient=False, need_fit=True)[2]

    def error_and_fit(self, parameters: ArrayLike) -> tuple[float, FloatArray]:
        """Cost and reconstructed velocity in one evaluation."""
        value, _, fit = self._evaluate(parameters, need_gradient=False, need_fit=True)
        return value, fit
