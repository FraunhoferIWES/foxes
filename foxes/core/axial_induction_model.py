from abc import abstractmethod
from typing import Any, cast

import numpy as np

from foxes.utils import new_instance
from .model import Model


class AxialInductionModel(Model):
    """
    Abstract base class for axial induction models
    """

    @abstractmethod
    def ct2a(self, ct: np.ndarray | float) -> np.ndarray | float:
        """
        Compute induction from the thrust coefficient.

        Parameters
        ----------
        ct
            The thrust coefficient values.

        Returns
        -------
        ct
            The induction values.

        """
        pass

    def ct2a_upper_bound(
        self, ct_max: np.ndarray | float = 1.0
    ) -> np.ndarray | float | None:
        """Bound the axial induction factor over a thrust range.

        Parameters
        ----------
        ct_max
            Nonnegative upper limit on the thrust coefficient. For an array,
            each entry specifies its own range from zero to that limit.

        Returns
        -------
        induction
            Upper bound on induction over each thrust range, in the same
            shape as ``ct_max``. Return ``None`` if this model does not
            certify a bound.
        """
        return None

    @classmethod
    def new(
        cls,
        induction_type: str,
        *args: Any,
        **kwargs: Any,
    ) -> "AxialInductionModel":
        """
        Create an axial induction model instance at runtime.

        Parameters
        ----------
        induction_type
            The selected derived class name.
        args
            Additional positional arguments for the constructor.
        kwargs
            Additional keyword arguments for the constructor.

        """
        return cast(
            AxialInductionModel, new_instance(cls, induction_type, *args, **kwargs)
        )
