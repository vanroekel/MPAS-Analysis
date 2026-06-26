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

"""Utilities for loading MHT observations from AMOCatlas."""

import numpy as np
import pandas as pd
import xarray as xr


def load_mht_observation_from_amocatlas(source, logger):
    """
    Load an observed MHT time series from AMOCatlas.

    Parameters
    ----------
    source : {'osnap', 'rapid_mocha', 'samba'}
        Observation source to read.

    logger : logging.Logger
        Logger used for status and warning messages.

    Returns
    -------
    obs : dict or None
        Observation data with keys ``'time'`` (decimal year), ``'mht'`` (PW),
        and ``'label'``. Returns ``None`` if AMOCatlas is unavailable, the
        source cannot be read, or no MHT-like variable can be identified.
    """
    source = source.lower().strip()
    source_to_function = {
        'osnap': 'osnap',
        'rapid_mocha': 'mocha',
        'samba': 'samba',
    }

    if source not in source_to_function:
        logger.warning('  Unsupported MHT observation source: %s', source)
        return None

    try:
        from amocatlas import read as amoc_read
    except ImportError:
        logger.warning(
            '  AMOCatlas is not installed; plotting model-only time series.')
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
        da = ds
        ds = da.to_dataset(name=da.name if da.name is not None else 'data')

    if not isinstance(ds, xr.Dataset):
        logger.warning(
            '  Unexpected AMOCatlas return type for %s: %s', source,
            type(ds))
        return None

    time_name = _find_time_name(ds)
    if time_name is None:
        logger.warning('  No time coordinate found in AMOCatlas %s dataset.',
                       source)
        return None

    var_name = _find_mht_variable(ds, source, time_name)
    if var_name is None:
        logger.warning(
            '  No MHT-like variable found in AMOCatlas %s dataset.', source)
        return None

    da = ds[var_name]
    if time_name not in da.dims:
        logger.warning(
            '  Selected variable %s in %s does not have time dimension %s.',
            var_name, source, time_name)
        return None

    # Reduce all non-time dimensions to produce a comparable 1D series.
    extra_dims = [dim for dim in da.dims if dim != time_name]
    if len(extra_dims) > 0:
        da = da.mean(dim=extra_dims, skipna=True)

    time = _to_decimal_year(ds[time_name].values)
    if np.all(np.isnan(time)):
        logger.warning('  Could not decode AMOCatlas time axis for %s.', source)
        return None

    mht = da.values.astype(float)
    mht = _convert_to_pw(mht, da.attrs.get('units', ''), source, logger)
    if mht is None:
        return None

    valid = np.isfinite(time) & np.isfinite(mht)
    if np.count_nonzero(valid) == 0:
        logger.warning('  No valid AMOCatlas %s samples after filtering.',
                       source)
        return None

    time, mht = _monthly_mean_from_decimal_year(time[valid], mht[valid])
    valid = np.isfinite(time) & np.isfinite(mht)
    if np.count_nonzero(valid) == 0:
        logger.warning('  No valid monthly AMOCatlas %s samples after '
                       'aggregation.', source)
        return None

    return {
        'time': time[valid],
        'mht': mht[valid],
        'label': _source_label(source),
        'source': source,
        'variable': var_name,
    }


def _find_time_name(ds):
    for name in ['time', 'Time', 'TIME', 'date', 'Date']:
        if name in ds.coords or name in ds.variables:
            return name
    for coord_name, coord in ds.coords.items():
        if np.issubdtype(coord.dtype, np.datetime64):
            return coord_name
    return None


def _find_mht_variable(ds, source, time_name):
    # Prefer canonical total-MHT variable names when present.
    explicit_candidates = {
        'rapid_mocha': ['MHT', 'mht'],
        'osnap': ['MHT', 'mht'],
        # SAMBA products available through AMOCatlas are volume transports,
        # so we do not provide a hard MHT candidate here.
        'samba': [],
    }

    for candidate in explicit_candidates.get(source, []):
        if candidate in ds.data_vars:
            da = ds[candidate]
            if time_name in da.dims:
                units = str(da.attrs.get('units', '')).lower()
                if 'sv' not in units:
                    return candidate

    score_by_var = {}

    if source == 'rapid_mocha':
        key_words = ['mht', 'heat', 'transport', 'mocha']
        preferred = ['mocha', 'mht']
    elif source == 'osnap':
        key_words = ['mht', 'heat', 'transport']
        preferred = ['mht', 'heat']
    else:
        key_words = ['mht', 'heat', 'transport']
        preferred = ['mht', 'heat']

    for var_name, da in ds.data_vars.items():
        if time_name not in da.dims:
            continue
        long_name = str(da.attrs.get('long_name', '')).lower()
        text = ' '.join([
            var_name.lower(),
            str(da.attrs.get('standard_name', '')).lower(),
            long_name,
        ])

        score = 0
        for word in key_words:
            if word in text:
                score += 1

        # Favor compact time series variables over high-dimensional fields.
        score -= max(0, len(da.dims) - 2)

        for i, pref in enumerate(preferred):
            if pref in text:
                score += len(preferred) - i

        units = str(da.attrs.get('units', '')).lower()
        if 'sv' in units:
            # avoid selecting AMOC volume transport for MHT plots
            score -= 3

        # Prefer total-MHT variable over components and uncertainties.
        var_lower = var_name.lower()
        if var_lower in ['mht', 'heat_transport']:
            score += 6
        if any(token in text for token in ['_err', 'error', 'uncertainty']):
            score -= 4
        if any(token in var_lower for token in ['eddy', 'ekman', 'gyre',
                                                'wedge', 'west', 'east',
                                                'component']):
            score -= 2
        if any(token in long_name for token in ['full osnap array', 'total']):
            score += 2

        score_by_var[var_name] = score

    if len(score_by_var) == 0:
        return None

    best_var = max(score_by_var, key=score_by_var.get)
    if score_by_var[best_var] < 1:
        return None
    return best_var


def _to_decimal_year(time_values):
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
    month_index = np.floor(time * 12.0).astype(np.int64)
    unique_months, inverse = np.unique(month_index, return_inverse=True)

    monthly = np.full(unique_months.shape[0], np.nan)
    for idx in range(unique_months.shape[0]):
        monthly[idx] = np.nanmean(values[inverse == idx])

    month_time = (unique_months.astype(float) + 0.5) / 12.0
    return month_time, monthly


def _convert_to_pw(values, units, source, logger):
    units = str(units).strip().lower()

    if units in ['', '1']:
        # Most AMOCatlas transport-like products are already in PW for MHT.
        logger.info(
            '  AMOCatlas %s variable has no explicit units; assuming PW.',
            source)
        return values

    if 'pw' in units:
        return values

    if 'tw' in units:
        return 1.0e-3 * values

    if 'w' in units:
        return 1.0e-15 * values

    if 'sv' in units:
        logger.warning(
            '  AMOCatlas %s variable appears to be volume transport (%s), not '
            'MHT; skipping.', source, units)
        return None

    logger.info(
        '  Unrecognized AMOCatlas units for %s (%s); assuming PW.',
        source, units)
    return values


def _source_label(source):
    if source == 'osnap':
        return 'OSNAP (AMOCatlas)'
    if source == 'rapid_mocha':
        return 'RAPID-MOCHA MHT (AMOCatlas)'
    if source == 'samba':
        return 'SAMBA (AMOCatlas)'
    return source
