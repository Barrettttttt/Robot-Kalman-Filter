"""Custom Kalman filter, modeled on the filterpy KalmanFilter API."""
from collections import namedtuple
from time import perf_counter

import numpy as np

KFResult = namedtuple(
    "KFResult",
    ["times", "path", "estimates_at_gps", "runtime_s",
     "smoothed_path", "smoothed_estimates_at_gps", "smoother_runtime_s"],
    defaults=(None, None, None),
)


def Q_continuous_white_noise(dim, dt=1.0, spectral_density=1.0, block_size=1, order_by_dim=True):
    """
    Process noise Q for a continuous white noise model.

    Parameters
    ----------
    dim : int
        Derivatives per variable (only 2: position, velocity).
    dt : float
        Time step in seconds.
    spectral_density : float
        Noise strength. Larger means trust the IMU less.
    block_size : int
        Number of variables (east, north = 2).
    order_by_dim : bool
        True gives [x, vx, y, vy]. False gives [x, y, vx, vy].
    """
    if dim != 2:
        raise ValueError("only dim=2 is supported")
    block = np.array([[dt ** 3 / 3, dt ** 2 / 2],
                      [dt ** 2 / 2, dt]])
    if order_by_dim:
        return np.kron(np.eye(block_size), block) * spectral_density
    return np.kron(block, np.eye(block_size)) * spectral_density


class CustomKalmanFilter:
    """
    Linear Kalman filter: predict with IMU, update with GPS.

    Parameters
    ----------
    dim_x : int
        Number of state variables.
    dim_z : int
        Number of measurement variables.
    dim_u : int
        Number of control inputs.

    Attributes
    ----------
    x : ndarray (dim_x,)
        State estimate.
    P : ndarray (dim_x, dim_x)
        State covariance (uncertainty).
    z : ndarray (dim_z,)
        Last measurement used in update.
    R : ndarray (dim_z, dim_z)
        Measurement noise covariance.
    Q : ndarray (dim_x, dim_x)
        Process noise covariance.
    F : ndarray (dim_x, dim_x)
        State transition matrix.
    B : ndarray (dim_x, dim_u)
        Control input matrix.
    H : ndarray (dim_z, dim_x)
        Measurement matrix.
    y : ndarray (dim_z,)
        Residual: measurement minus prediction.
    S : ndarray (dim_z, dim_z)
        System uncertainty in measurement space.
    K : ndarray (dim_x, dim_z)
        Kalman gain.
    x_prior, P_prior : ndarray
        State and covariance after predict.
    x_post, P_post : ndarray
        State and covariance after update.
    """

    def __init__(self, dim_x, dim_z, dim_u=0):
        self.dim_x = dim_x
        self.dim_z = dim_z
        self.dim_u = dim_u

        self.x = np.zeros(dim_x)          # state
        self.P = np.eye(dim_x)            # uncertainty covariance
        self.Q = np.eye(dim_x)            # process uncertainty
        self.B = None                     # control transition matrix
        self.F = np.eye(dim_x)            # state transition matrix
        self.H = np.zeros((dim_z, dim_x)) # measurement function
        self.R = np.eye(dim_z)            # measurement uncertainty
        self.z = None

        self.K = np.zeros((dim_x, dim_z))  # Kalman gain
        self.y = np.zeros(dim_z)           # residual
        self.S = np.zeros((dim_z, dim_z))  # system uncertainty

        self._I = np.eye(dim_x)
        self.x_prior = self.x.copy()
        self.P_prior = self.P.copy()
        self.x_post = self.x.copy()
        self.P_post = self.P.copy()

    def predict(self, u=None, B=None, F=None, Q=None):
        """
        Predict next state (prior) using the IMU control input.

        Parameters
        ----------
        u : ndarray (dim_u,), optional
            Control input (IMU acceleration).
        B, F, Q : ndarray, optional
            Override self.B, self.F, self.Q for this step.
        """
        B = self.B if B is None else B
        F = self.F if F is None else F
        if Q is None:
            Q = self.Q
        elif np.isscalar(Q):
            Q = np.eye(self.dim_x) * Q

        # x = Fx + Bu
        if B is not None and u is not None:
            self.x = F @ self.x + B @ u
        else:
            self.x = F @ self.x

        # P = FPF' + Q
        self.P = F @ self.P @ F.T + Q

        self.x_prior = self.x.copy()
        self.P_prior = self.P.copy()

    def update(self, z, R=None, H=None):
        """
        Correct the state with a measurement (GPS position).

        Parameters
        ----------
        z : ndarray (dim_z,)
            Measurement. If None, skip the update (dropout).
        R : ndarray or float, optional
            Override self.R for this step.
        H : ndarray, optional
            Override self.H for this step.
        """
        if z is None:
            self.z = None
            self.x_post = self.x.copy()
            self.P_post = self.P.copy()
            return

        if R is None:
            R = self.R
        elif np.isscalar(R):
            R = np.eye(self.dim_z) * R
        H = self.H if H is None else H
        z = np.asarray(z, dtype=float)

        # y = z - Hx
        self.y = z - H @ self.x

        # S = HPH' + R
        PHT = self.P @ H.T
        self.S = H @ PHT + R

        # K = PH'inv(S), solved without an explicit inverse
        self.K = np.linalg.solve(self.S, PHT.T).T

        # x = x + Ky
        self.x = self.x + self.K @ self.y

        # P = (I-KH)P(I-KH)' + KRK'  (Joseph form)
        I_KH = self._I - self.K @ H
        self.P = I_KH @ self.P @ I_KH.T + self.K @ R @ self.K.T

        self.z = z.copy()
        self.x_post = self.x.copy()
        self.P_post = self.P.copy()

    def rts_smoother(self, Xs, Ps, Xs_prior, Ps_prior, Fs):
        """
        Smooth a filtered run using later measurements (backward pass).

        Parameters
        ----------
        Xs, Ps : ndarray (n, dim_x), (n, dim_x, dim_x)
            Filtered state and covariance (after update).
        Xs_prior, Ps_prior : ndarray
            State and covariance after predict, before update.
        Fs : ndarray (n, dim_x, dim_x)
            Transition matrices. Fs[k] maps step k-1 to step k.

        Returns
        -------
        x, P : ndarray
            Smoothed states and covariances.
        K : ndarray
            Smoother gains.
        """
        n = len(Xs)
        x, P = Xs.copy(), Ps.copy()
        K = np.zeros((n, self.dim_x, self.dim_x))
        for k in range(n - 2, -1, -1):
            # K = P F' inv(P_prior_next), solved without an inverse
            K[k] = np.linalg.solve(Ps_prior[k + 1], Fs[k + 1] @ Ps[k]).T
            # pull the estimate toward what later steps learned
            x[k] = Xs[k] + K[k] @ (x[k + 1] - Xs_prior[k + 1])
            P[k] = Ps[k] + K[k] @ (P[k + 1] - Ps_prior[k + 1]) @ K[k].T
        return x, P, K


def gradient_descent(f, x0, learning_rate=1.0, steps=15, h=0.01, bounds=None):
    """
    Minimize f(x) by repeatedly stepping downhill.

    Parameters
    ----------
    f : callable
        Function of one number to minimize.
    x0 : float
        Starting point.
    learning_rate : float
        Step size multiplier.
    steps : int
        Number of steps.
    h : float
        Nudge size for the slope estimate.
    bounds : tuple, optional
        (low, high) limits for x.

    Returns
    -------
    best_x : float
        Visited point with the lowest f.
    history : list of (x, f(x))
        Every point visited, in order.
    """
    x = float(x0)
    history = [(x, f(x))]
    for _ in range(steps):
        slope = (f(x + h) - f(x - h)) / (2 * h)   # central difference
        x = x - learning_rate * slope
        if bounds is not None:
            x = min(max(x, bounds[0]), bounds[1])
        history.append((x, f(x)))
    best_x = min(history, key=lambda point: point[1])[0]
    return best_x, history


def make_F(dt):
    """State transition: position += velocity * dt."""
    return np.array([[1.0, 0.0, dt, 0.0],
                     [0.0, 1.0, 0.0, dt],
                     [0.0, 0.0, 1.0, 0.0],
                     [0.0, 0.0, 0.0, 1.0]])


def make_B(dt):
    """Control matrix: acceleration held for dt seconds."""
    return np.array([[0.5 * dt ** 2, 0.0],
                     [0.0, 0.5 * dt ** 2],
                     [dt, 0.0],
                     [0.0, dt]])


def run_kf(imu_time, imu_accel, gps_time, gps_xy, q_acc, gps_std,
           initial_state=None, initial_covariance=None, gps_available=None, smooth=False):
    """
    Run the filter over a recording of IMU and GPS data.

    Parameters
    ----------
    imu_time : ndarray (n,)
        IMU timestamps in seconds.
    imu_accel : ndarray (n, 2)
        East and north acceleration.
    gps_time : ndarray (m,)
        GPS timestamps in seconds.
    gps_xy : ndarray (m, 2)
        East and north GPS positions.
    q_acc : float
        Process noise strength.
    gps_std : float
        GPS noise standard deviation in meters.
    initial_state, initial_covariance : ndarray, optional
        Default: first GPS point, zero velocity.
    gps_available : ndarray (m,) bool, optional
        False skips that GPS reading (dropout test).
    smooth : bool, optional
        Also run the offline backward pass (smoother).

    Returns
    -------
    KFResult
        times, path (every timestep), estimates_at_gps, runtime_s.
        With smooth: smoothed_path, smoothed_estimates_at_gps, smoother_runtime_s.
    """
    imu_time, imu_accel = np.asarray(imu_time), np.asarray(imu_accel)
    gps_time, gps_xy = np.asarray(gps_time), np.asarray(gps_xy)
    if gps_available is None:
        gps_available = np.ones(len(gps_time), dtype=bool)

    kf = CustomKalmanFilter(dim_x=4, dim_z=2, dim_u=2)
    kf.x = (np.array([gps_xy[0, 0], gps_xy[0, 1], 0.0, 0.0]) if initial_state is None
            else np.array(initial_state, dtype=float))
    kf.P = (np.diag([gps_std ** 2, gps_std ** 2, 4.0, 4.0]) if initial_covariance is None
            else np.array(initial_covariance, dtype=float))
    kf.H = np.array([[1.0, 0.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0, 0.0]])
    kf.R = np.eye(2) * gps_std ** 2

    # Merge IMU and GPS timestamps; interpolate acceleration.
    inside = (imu_time > gps_time[0]) & (imu_time < gps_time[-1])
    times = np.union1d(imu_time[inside], gps_time)
    accel = np.column_stack((np.interp(times, imu_time, imu_accel[:, 0]),
                             np.interp(times, imu_time, imu_accel[:, 1])))

    path = np.empty((len(times), 2))
    path[0] = kf.x[:2]
    estimates_at_gps = np.full((len(gps_time), 2), np.nan)
    estimates_at_gps[0] = kf.x[:2]
    j = 1

    if smooth:   # keep every step for the backward pass
        n = len(times)
        Xs_prior, Xs = np.empty((n, 4)), np.empty((n, 4))
        Ps_prior, Ps = np.empty((n, 4, 4)), np.empty((n, 4, 4))
        Fs = np.tile(np.eye(4), (n, 1, 1))
        Xs_prior[0], Xs[0] = kf.x, kf.x
        Ps_prior[0], Ps[0] = kf.P, kf.P

    start = perf_counter()
    for i in range(1, len(times)):
        dt = times[i] - times[i - 1]
        kf.F = make_F(dt)
        kf.B = make_B(dt)
        kf.Q = Q_continuous_white_noise(dim=2, dt=dt, spectral_density=q_acc,
                                        block_size=2, order_by_dim=False)
        kf.predict(u=(accel[i - 1] + accel[i]) / 2)   # average acceleration
        if smooth:
            Xs_prior[i], Ps_prior[i], Fs[i] = kf.x, kf.P, kf.F

        if j < len(gps_time) and times[i] == gps_time[j]:
            kf.update(gps_xy[j] if gps_available[j] else None)
            estimates_at_gps[j] = kf.x[:2]
            j += 1
        path[i] = kf.x[:2]
        if smooth:
            Xs[i], Ps[i] = kf.x, kf.P
    runtime_s = perf_counter() - start

    assert j == len(gps_time), "not all GPS measurements processed"

    smoothed_path = smoothed_estimates_at_gps = smoother_runtime_s = None
    if smooth:   # backward pass using later measurements
        start = perf_counter()
        xs, _, _ = kf.rts_smoother(Xs, Ps, Xs_prior, Ps_prior, Fs)
        smoother_runtime_s = perf_counter() - start
        smoothed_path = xs[:, :2]
        smoothed_estimates_at_gps = smoothed_path[np.searchsorted(times, gps_time)]
    return KFResult(times, path, estimates_at_gps, runtime_s,
                    smoothed_path, smoothed_estimates_at_gps, smoother_runtime_s)
