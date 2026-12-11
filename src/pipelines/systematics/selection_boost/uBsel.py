r"""Radial shape of the uBsel optical selection bias.

The selection bias of a halo of intrinsic richness :math:`\lambda` above the
richness threshold :math:`\lambda_{\rm cut}` multiplies its surface density
by :math:`1 + A(\lambda_{\rm cut}, \lambda, z)\,\mathcal{B}_{\rm sel}(R)`.
The amplitude :math:`A` is integrated over the intrinsic richness before
the lensing module, into the table :math:`b_\lambda(M, z)` of the
``b_lambda`` module. This class owns the radial part,

.. math::

   \mathcal{B}_{\rm sel}(R) = \frac{f(x)}{f(1)}, \qquad
   f(x) = 1 - \exp[-(x/x_0)^a], \qquad
   x = \frac{R}{R_\lambda(\lambda_{\rm ob})(1+z)},

which is one at the aperture radius. ``R`` uses the comoving ``h^-1 Mpc``
convention of the other selection-bias kernels.

The call returns the factor of a halo with unit amplitude,
``1 + B_sel(R)``, so that it fits the interface of the multiplicative
kernels (Costanzi26, Sunayama23). The stack of a richness bin is then

.. math::

   \sum_{k,q} \big[W - W^{b}\big]\,\mathcal{D}[1]
            + \sum_{k,q} W^{b}\,\mathcal{D}[1 + \mathcal{B}_{\rm sel}],

with :math:`W` the selection-function weights, :math:`W^{b}` the same
weights with :math:`b_\lambda` in place of :math:`S`, and
:math:`\mathcal{D}` the operator that applies a factor to :math:`\Sigma`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


SECTION = "boost_selection_ubsel"
PARAM_NAMES = ("a", "x0")


def _r_lambda(lob):
    return (np.asarray(lob, dtype=float) / 100.0) ** 0.2


@dataclass(frozen=True)
class uBsel:
    r"""Evaluate ``1 + B_sel(R)`` with ``B_sel = f(x) / f(1)``."""

    a: float
    x0: float

    def __post_init__(self):
        if not np.all(np.isfinite((self.a, self.x0))):
            raise ValueError("uBsel parameters must be finite")
        if self.a <= 0.0 or self.x0 <= 0.0:
            raise ValueError("uBsel a and x0 must be positive")

    @staticmethod
    def r0(lob, z):
        """Return ``R_lambda(lob) * (1 + z)`` in comoving Mpc/h."""
        lob, z = np.broadcast_arrays(np.asarray(lob, dtype=float),
                                     np.asarray(z, dtype=float))
        if (np.any(~np.isfinite(lob)) or np.any(~np.isfinite(z))
                or np.any(lob <= 0.0) or np.any(z <= -1.0)):
            raise ValueError("uBsel requires lob > 0 and z > -1")
        return _r_lambda(lob) * (1.0 + z)

    @property
    def _f1(self):
        return -np.expm1(-(1.0 / self.x0) ** self.a)

    def shape(self, R, lob, z):
        """Radial shape ``B_sel(R) = f(x) / f(1)``; zero at the centre."""
        R, lob, z = np.broadcast_arrays(np.asarray(R, dtype=float),
                                        np.asarray(lob, dtype=float),
                                        np.asarray(z, dtype=float))
        if np.any(~np.isfinite(R)) or np.any(R < 0.0):
            raise ValueError("uBsel requires R >= 0")
        x = R / self.r0(lob, z)
        return -np.expm1(-(x / self.x0) ** self.a) / self._f1

    def __call__(self, R, lob, z):
        """Factor of a halo with unit amplitude, ``1 + B_sel(R)``."""
        return 1.0 + self.shape(R, lob, z)

    def derivative(self, R, lob, z):
        """Analytic ``dB_sel/dR`` for ``R > 0``."""
        R, lob, z = np.broadcast_arrays(np.asarray(R, dtype=float),
                                        np.asarray(lob, dtype=float),
                                        np.asarray(z, dtype=float))
        if np.any(~np.isfinite(R)) or np.any(R <= 0.0):
            raise ValueError("uBsel.derivative requires R > 0")
        t = (R / self.r0(lob, z) / self.x0) ** self.a
        return self.a / R * t * np.exp(-t) / self._f1

    @classmethod
    def from_source(cls, source: Any, section: str = SECTION):
        def _get(name: str) -> float:
            if hasattr(source, "scalar"):
                return float(source.scalar(section, name))
            return float(source[section, name])

        return cls(**{name: _get(name) for name in PARAM_NAMES})
