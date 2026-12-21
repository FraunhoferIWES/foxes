from __future__ import annotations

import numpy as np

from foxes.core import AxialInductionModel


class BetzAxialInduction(AxialInductionModel):
    """
    The classic axial induction from 1D
    momentum theory
    """

    def __init__(self, ct_max: float = 0.99999) -> None:
        """
        Parameters
        ----------
        ct_max
            The maximal ct value
        """
        super().__init__()
        self.ct_max = ct_max

    def ct2a(self, ct: np.ndarray | float) -> np.ndarray | float:
        """
        Computes induction from ct

        Parameters
        ----------
        ct
            The ct values

        Returns
        -------
        ct
            The induction values

        """
        return 0.5 * (1 - np.sqrt(1 - np.minimum(ct, self.ct_max)))

    def ct2a_upper_bound(
        self, ct_max: np.ndarray | float = 1.0
    ) -> np.ndarray | float | None:
        """Bound the Betz induction factor with the configured saturation.

        Parameters
        ----------
        ct_max
            Nonnegative thrust limit for each range starting at zero.

        Returns
        -------
        induction
            Induction at each thrust limit, clipped by the model's thrust
            cap. Return ``None`` if the configured cap is outside (0, 1].
        """
        if not 0 < self.ct_max <= 1:
            return None
        return self.ct2a(ct_max)
