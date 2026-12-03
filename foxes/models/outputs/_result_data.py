"""Result-payload assembly, state selection and farm dataset serialization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from xarray import Dataset

import foxes.constants as FC
import foxes.variables as FV
from foxes.config import config
from foxes.utils import write_nc

from ._units import _set_units


class _Results(TypedDict):
    """Chunk coordinates, dimensioned field arrays and dataset attributes."""

    coords: dict[str, np.ndarray]
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]]
    attrs: dict[str, Any]


def _validate_chunk_pair(first: _Results, chunk: _Results, dimension: str) -> None:
    """Require matching schemas and identical fields outside the concatenated axis."""
    if chunk["data_vars"].keys() != first["data_vars"].keys():
        raise ValueError("Results: Variable selections differ between chunks")
    if chunk["coords"].keys() != first["coords"].keys():
        raise ValueError("Results: Coordinates differ between chunks")
    for coordinate, values in chunk["coords"].items():
        if coordinate != dimension and not np.array_equal(
            values,
            first["coords"][coordinate],
            equal_nan=values.dtype.kind in "fcMm",
        ):
            raise ValueError(
                f"Results: Coordinate '{coordinate}' differs between chunks"
            )
    for variable, (dims, values) in chunk["data_vars"].items():
        if dims != first["data_vars"][variable][0]:
            raise ValueError(
                f"Results: Dimensions differ between chunks for '{variable}'"
            )
        if dimension not in dims and not np.array_equal(
            values,
            first["data_vars"][variable][1],
            equal_nan=values.dtype.kind in "fcMm",
        ):
            raise ValueError(
                f"Results: Static field '{variable}' differs between chunks"
            )


def _combine_chunks(
    chunks: list[_Results],
    dimension: str = FC.STATE,
    variables: list[str] | None = None,
) -> _Results:
    """Join ordered result payloads without mutating source chunks.

    Parameters
    ----------
    chunks
        Nonempty ordered payloads with matching variable names and dimensions.
    dimension
        Retained axis to concatenate. Other coordinates and static fields must
        agree across chunks.
    variables
        List of variable names to include in the concatenation. If None,
        all variables are included.

    Returns
    -------
    payload
        Newly concatenated retained-axis coordinates and dependent arrays,
        with copied static coordinates and attributes.

    Raises
    ------
    ValueError
        If variable selections or dimensions differ between chunks.
    """
    # Validate schemas and static fields before joining the retained axis.
    first = chunks[0]
    for chunk in chunks[1:]:
        _validate_chunk_pair(first, chunk, dimension)

    # Preserve static coordinates and concatenate along the requested axis.
    coords = first["coords"].copy()
    coords[dimension] = np.concatenate([chunk["coords"][dimension] for chunk in chunks])
    data_vars = {
        variable: (
            dims,
            np.concatenate(
                [chunk["data_vars"][variable][1] for chunk in chunks],
                axis=dims.index(dimension),
            )
            if dimension in dims
            else values,
        )
        for variable, (dims, values) in first["data_vars"].items()
        if variables is None or variable in variables
    }
    return dict(coords=coords, data_vars=data_vars, attrs=first["attrs"].copy())


def _select_states(
    payload: _Results, start: int, stop: int, *, copy: bool = False
) -> _Results:
    """Select a half-open state interval from a result payload.

    Parameters
    ----------
    payload
        Result payload with dimensioned field arrays.
    start
        Inclusive state position.
    stop
        Exclusive state position.
    copy
        Give selected state arrays independent storage.

    Returns
    -------
    selected
        Payload with selected state arrays, shared static coordinates and a
        shallow copy of the attributes.
    """

    def select(values: np.ndarray, index: slice | tuple[slice, ...]) -> np.ndarray:
        selected = values[index]
        return selected.copy() if copy else selected

    return dict(
        coords={
            name: select(values, slice(start, stop)) if name == FC.STATE else values
            for name, values in payload["coords"].items()
        },
        data_vars={
            name: (
                dims,
                select(
                    values,
                    tuple(
                        slice(start, stop) if dim == FC.STATE else slice(None)
                        for dim in dims
                    ),
                )
                if FC.STATE in dims
                else values,
            )
            for name, (dims, values) in payload["data_vars"].items()
        },
        attrs=payload["attrs"].copy(),
    )


def _create_dataset(
    payload: _Results,
    turbine_names: Sequence[str] | None,
    wind_farm_list: Sequence[str | None] | None,
    cluster_list: Sequence[str | None] | None,
) -> Dataset:
    """Assemble farm fields, metadata and compact uniform state weights.

    Parameters
    ----------
    payload
        Farm coordinates, dimensioned fields and attributes to assemble.
    turbine_names
        Names in turbine order; ``None`` omits the metadata field.
    wind_farm_list
        Wind-farm memberships in turbine order; absent entries are allowed.
    cluster_list
        Cluster memberships in turbine order; absent entries are allowed.

    Returns
    -------
    farm_results
        Dataset with state/turbine dimensions and requested nonempty metadata.
        Turbine-uniform weights are reduced to ``(FC.STATE,)`` and turbine
        order uses the configured integer dtype. Input arrays may be shared.
    """
    # Create the dataset and attach only requested, populated metadata.
    dataset = Dataset(
        data_vars=payload["data_vars"],
        coords=payload["coords"],
        attrs=payload["attrs"],
    )
    for name, values in [
        (FC.TNAME, turbine_names),
        (FC.FARM, wind_farm_list),
        (FC.CLUSTER, cluster_list),
    ]:
        if (
            FC.TURBINE in dataset.dims
            and values is not None
            and any(value is not None for value in values)
        ):
            dataset[name] = ((FC.TURBINE,), values)

    # Compress weights only after all states for this dataset are available.
    if FV.WEIGHT in dataset and dataset[FV.WEIGHT].dims == (FC.STATE, FC.TURBINE):
        weights = dataset[FV.WEIGHT].to_numpy()
        if weights.shape[1] > 0 and np.all(weights == weights[:, :1]):
            dataset[FV.WEIGHT] = ((FC.STATE,), weights[:, 0].copy())
    if FV.ORDER in dataset:
        dataset[FV.ORDER] = dataset[FV.ORDER].astype(config.dtype_int)
    return _set_units(dataset)


def _data_to_nc(
    fpath: Path,
    payload: _Results,
    turbine_names: Sequence[str] | None,
    wind_farm_list: Sequence[str | None] | None,
    cluster_list: Sequence[str | None] | None,
    write_nc_pars: dict[str, Any],
) -> None:
    """Construct and write one farm dataset in the engine's worker context.

    Parameters
    ----------
    fpath
        NetCDF destination path.
    payload
        Dimensioned farm arrays and metadata to serialize.
    turbine_names
        Turbine names, or ``None`` to omit them.
    wind_farm_list
        Wind-farm memberships, or ``None`` to omit them.
    cluster_list
        Cluster memberships, or ``None`` to omit them.
    write_nc_pars
        Additional options forwarded to ``write_nc``.
    """
    # Use the same dataset construction for all writer variants.
    dataset = _create_dataset(payload, turbine_names, wind_farm_list, cluster_list)
    write_nc(ds=dataset, fpath=fpath, **write_nc_pars)
