"""GPflow backend of the graph GOSPA GP."""

import gpflow
import numpy as np
import tensorflow as tf
from gpflow.utilities import positive

from .base import NOISE_FLOOR, GraphGOSPAGPBase

try:  # GPflow >= 2.6
    from gpflow.functions import Constant
except ImportError:  # pragma: no cover
    from gpflow.mean_functions import Constant


class GraphGOSPAKernel(gpflow.kernels.Kernel):
    """k(i, j) = variance * exp(-distances_pow[i, j] / lengthscale).

    Inputs are N x 1 arrays of indices into distances_pow, the matrix of
    graph GOSPA distances raised to the power p'.
    """

    def __init__(self, distances_pow, variance=1.0, lengthscale=1.0):
        super().__init__()
        self.distances_pow = tf.constant(distances_pow, dtype=tf.float64)
        self.variance = gpflow.Parameter(variance, transform=positive(), dtype=tf.float64)
        self.lengthscale = gpflow.Parameter(lengthscale, transform=positive(), dtype=tf.float64)

    @staticmethod
    def _index(X):
        return tf.cast(tf.round(tf.reshape(X, [-1])), tf.int32)

    def K(self, X, X2=None):
        i = self._index(X)
        j = i if X2 is None else self._index(X2)
        d = tf.gather(tf.gather(self.distances_pow, i, axis=0), j, axis=1)
        return self.variance * tf.exp(-d / self.lengthscale)

    def K_diag(self, X):
        return tf.fill(tf.shape(X)[:1], tf.convert_to_tensor(self.variance))


class GraphGOSPAGP(GraphGOSPAGPBase):
    __doc__ = GraphGOSPAGPBase.__doc__

    def _fit(self, idx, y_scaled, lengthscale):
        X = idx.astype(np.float64)[:, None]
        kernel = GraphGOSPAKernel(self.distances_pow, lengthscale=lengthscale)
        likelihood = gpflow.likelihoods.Gaussian(variance=1.0, variance_lower_bound=NOISE_FLOOR)
        self.model = gpflow.models.GPR((X, y_scaled[:, None]), kernel=kernel,
                                       mean_function=Constant(), likelihood=likelihood)
        if self.optimizer == "lbfgs":
            gpflow.optimizers.Scipy().minimize(self.model.training_loss,
                                               self.model.trainable_variables,
                                               options=dict(maxiter=1000))
        else:
            adam = tf.optimizers.Adam(self.lr)

            @tf.function
            def step():
                adam.minimize(self.model.training_loss, self.model.trainable_variables)

            for _ in range(self.steps):
                step()

    def _predict(self, idx):
        mean, var = self.model.predict_y(idx.astype(np.float64)[:, None])
        return mean.numpy().ravel(), var.numpy().ravel()

    def log_marginal_likelihood(self):
        return float(self.model.log_marginal_likelihood())

    def hyperparameters(self):
        m = self.model
        return {"variance": float(m.kernel.variance.numpy()),
                "lengthscale": float(m.kernel.lengthscale.numpy()),
                "noise": float(m.likelihood.variance.numpy()),
                "mean": float(m.mean_function.c.numpy().squeeze())}
