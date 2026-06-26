# -*- coding: utf-8 -*-
# This software is open source software available under the BSD-3 license.
#
# Copyright (c) 2022 Triad National Security, LLC. All rights reserved.
# Copyright (c) 2022 Lawrence Livermore National Security, LLC. All rights
# reserved.
# Copyright (c) 2022 UT-Battelle, LLC. All rights reserved.
#
# Additional copyright and license information can be found in the LICENSE file
# distributed with this code, or at
# https://raw.githubusercontent.com/MPAS-Dev/MPAS-Analysis/main/LICENSE
"""Utilities for loading MOC transport observations from AMOCatlas."""

import numpy as np
import pandas as pd
import xarray as xr

from mpas_analysis.shared.constants.constants import m3ps_to_Sv


def load_moc_observation_from_amocatlas(source, logger):
    """
    Load an observed volume-transport-like MOC series from AMOCatlas.

    Parameters
    ----------
    source : {'osnap', 'rapid', 'samba'}
        Observation source to read.

    logger : logging.Logger
        Logger used for status and warning messages.

    Returns
    -------
    obs : dict or None
        Observation data with keys ``time`` (decimal year), ``transport`` (Sv),
        and ``label``. Returns ``None`` if AMOCatlas is unavailable, the source
        cannot be read, or no appropriate variable can be identified.
    """
    source = source.lower().strip()
    source_to_function = {
        'osnap': 'osnap',
        'rapid': 'rapid',
        'samba': 'samba',
    }

    if source not in source_to_function:
        logger.warning('  Unsupported MOC observation source: %s', source)
        return None

    try:
        from amocatlas import read as amoc_read
    except ImportError:
        logger.warning(
            '  AMOCatlas is not installed; plotting model-only MOC time series.')
        return None

    func_name = source_to_function[source]
    read_func = getattr(amoc_read, func_name, None)
    if read_func is None:
        logger.warning(
            '  AMOCatlas read.%s() is not available; skipping observations.',
            func_name)
        return None

    try:
        ds = read_func()
    except Exception as exc:
        logger.warning(
            '  Failed to load AMOCatlas source %s via read.%s(): %s',
            source, func_name, exc)
        return None

    if isinstance(ds, list):
        if len(ds) == 0:
            logger.warning('  AMOCatlas returned no datasets for %s.', source)
            return None
        ds = ds[0]

    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset(name=ds.name if ds.name is not None else 'data')

    if not isinstance(ds, xr.Dataset):
        logger.warning('  Unexpected AMOCatlas return type for %s: %s',
                       source, type(ds))
        return None

    time_name = _find_time_name(ds)
    if time_name is None:
        logger.warning('  No time coordinate found in AMOCatlas %s dataset.',
                       source)
        return None

    da = _select_transport_variable(ds, source, time_name)
    if da is None:
        logger.warning('  No MOC transport-like variable found in %s dataset.',
                       source)
        return None

    time = _to_decimal_year(ds[time_name].values)
    if np.all(np.isnan(time)):
        logger.warning('  Could not decode AMOCatlas time axis for %s.', source)
        return None

    transport = _convert_to_sv(da.values.astype(float),
                               da.attrs.get('units', ''), source, logger)
    if transport is None:
        return None

    valid = np.isfinite(time) & np.isfinite(transport)
    if np.count_nonzero(valid) == 0:
        logger.warning('  No valid AMOCatlas %s samples after filtering.',
                       source)
        return None

    time, transport = _monthly_mean_from_decimal_year(
        time[valid], transport[valid])
    valid = np.isfinite(time) & np.isfinite(transport)
    if np.count_nonzero(valid) == 0:
        logger.warning('  No valid monthly AMOCatlas %s samples after '
                       'aggregation.', source)
        return None

    return {
        'time': time[valid],
        'transport': transport[valid],
        'label': _source_label(source),
        'source': source,
        'variable': da.name,
        'units': 'Sv'
    }


def _find_time_name(ds):
    for name in ['time', 'Time', 'TIME', 'date', 'Date']:
        if name in ds.coords or name in ds.variables:
            return name
    for coord_name, coord in ds.coords.items():
        if np.issubdtype(coord.dtype, np.datetime64):
            return coord_name
    return None


def _select_transport_variable(ds, source, time_name):
    preferred = {
        'rapid': ['MOC'],
        'osnap': ['MOC_SIGMA0'],
        'samba': ['UPPER_TRANSPORT', 'ABYSSAL_TRANSPORT'],
    }

    for var_name in preferred.get(source, []):
        if var_name in ds.data_vars and time_name in ds[var_name].dims:
            da = ds[var_name]
            da = _reduce_to_time(da, time_name)
            da.name = var_name
            return da

    for var_name, da in ds.data_vars.items():
        if time_name not in da.dims:
            continue

        units = str(da.attrs.get('units', '')).lower()
        long_name = str(da.attrs.get('long_name', '')).lower()
        text = f'{var_name.lower()} {long_name}'

        if 'moc' not in text and 'transport' not in text:
            continue

        if 'err' in text or 'uncertainty' in text:
            continue

        if 'sv' in units or 'sverdrup' in units or 'm3/s' in units:
            da = _reduce_to_time(da, time_name)
            da.name = var_name
            return da

    return None


def _reduce_to_time(da, time_name):
    extra_dims = [dim for dim in da.dims if dim != time_name]
    if len(extra_dims) > 0:
        da = da.mean(dim=extra_dims, skipna=True)
    return da


def _to_decimal_year(time_values):
    if len(time_values) == 0:
        return np.empty(0, dtype=float)

    # Handle cftime objects directly from their .year / .month attributes.
    # pd.to_datetime can hang indefinitely or produce incorrect results for
    # cftime arrays (which appear when the raw time encoding overflows
    # numpy datetime64[ns], e.g. "seconds since 0001-01-01" for modern dates).
    sample = time_values[0]
    if (hasattr(sample, 'year') and hasattr(sample, 'month')
            and not isinstance(sample, np.datetime64)):
        try:
            return np.array(
                [v.year + (v.month - 0.5) / 12.0 for v in time_values],
                dtype=float)
        except Exception:
            return np.full(len(time_values), np.nan)

    try:
        time = pd.to_datetime(time_values)
    except Exception:
        return np.full(len(time_values), np.nan)

    out = np.full(time.shape[0], np.nan)
    valid = ~pd.isna(time)
    if np.count_nonzero(valid) == 0:
        return out

    year = time.year.values.astype(float)
    out[valid] = year[valid] + (time.month.values[valid] - 0.5) / 12.0
    return out


def _monthly_mean_from_decimal_year(time, values):
    """Bin a time series to calendar-month means.

    Converts sub-monthly (e.g. daily) obs to one value per month so that a
    12-point rolling average corresponds to a 12-month window.
    """
    month_index = np.floor(time * 12.0).astype(np.int64)
    unique_months, inverse = np.unique(month_index, return_inverse=True)

    monthly = np.full(unique_months.shape[0], np.nan)
    for idx in range(unique_months.shape[0]):
        monthly[idx] = np.nanmean(values[inverse == idx])

    month_time = (unique_months.astype(float) + 0.5) / 12.0
    return month_time, monthly


def _convert_to_sv(values, units, source, logger):
    units = str(units).strip().lower()

    if units in ['', '1']:
        logger.info('  AMOCatlas %s variable has no units; assuming Sv.',
                    source)
        return values

    if 'sv' in units or 'sverdrup' in units:
        return values

    if 'm3/s' in units or 'm^3/s' in units:
        return m3ps_to_Sv * values

    if 'pw' in units or units.endswith('w'):
        logger.warning('  AMOCatlas %s variable appears to be heat transport '
                       '(%s), not volume transport; skipping.', source, units)
        return None

    logger.info('  Unrecognized AMOCatlas units for %s (%s); assuming Sv.',
                source, units)
    return values


def _source_label(source):
    if source == 'rapid':
        return 'RAPID MOC (AMOCatlas)'
    if source == 'osnap':
        return 'OSNAP MOC (AMOCatlas)'
    if source == 'samba':
        return 'SAMBA Upper Transport (AMOCatlas)'
    return f'{source} (AMOCatlas)'
