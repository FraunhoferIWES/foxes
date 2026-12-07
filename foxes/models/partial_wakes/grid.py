"""Segregated wake averaging on a regular rotor grid."""

from __future__ import annotations

from typing import Any

from foxes.models.rotor_models.grid import GridRotor

from .segregated import PartialSegregated


class PartialGrid(PartialSegregated):
    """Partial wakes using the points and weights of a separate grid rotor.

    The embedded :class:`~foxes.models.rotor_models.grid.GridRotor` supports
    independent horizontal and vertical counts and can differ from the rotor
    used for ambient averaging.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        args
            Positional arguments for the grid rotor, starting with the
            horizontal count ``n`` and optional vertical count ``m``.
        kwargs
            Keyword arguments for the grid rotor. ``calc_vars`` is managed
            internally because only the grid points and weights are used.
        """
        super().__init__(GridRotor(*args, calc_vars=[], **kwargs))
