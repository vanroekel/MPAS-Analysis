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

"""
Regional meridional heat transport (MHT) computed from MPAS monthly output.

The algorithm post-processes monthly history files on the native unstructured
mesh using the divergence form accumulated over basin cells plus a
southern-boundary transect correction, faithfully translating the approach
used in the original Fortran program ``regional_mht.f90``.

Four classes are defined:

RegionalMeridionalHeatTransport
    Top-level parent/coordinator task.

ComputeRegionalMHTSubtask
    Compute MHT for one region over one year of monthly files and write an
    intermediate NetCDF file.

CombineRegionalMHTSubtask
    Concatenate per-year intermediate files into a single time series.

PlotRegionalMHTSubtask
    Read the combined time series and produce a climatological 1-D latitude
    profile and a Hovmöller (time × latitude) plot.
"""

# Authors
# -------
# Xylar Asay-Davis, Philip Wolfram, Mark Petersen, Luke Van Roekel

import multiprocessing
import os
from multiprocessing.pool import ThreadPool

import dask
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from mpas_analysis.ocean.mht_observations import \
    load_mht_observation_from_amocatlas
from mpas_analysis.shared import AnalysisTask
from mpas_analysis.shared.html import write_image_xml
from mpas_analysis.shared.io import open_mpas_dataset, write_netcdf_with_fill
from mpas_analysis.shared.io.utility import (
    build_config_full_path,
    get_files_year_month,
    make_directories,
)
from mpas_analysis.shared.plot import plot_1D, savefig
from mpas_analysis.shared.time_series import compute_moving_avg


# ---------------------------------------------------------------------------
# Physical constants (match those used in the Fortran code)
# ---------------------------------------------------------------------------
_RHO_CP = 1022.0 * 3996.0   # kg m^-3 × J kg^-1 K^-1  (= 4,083,912 J m^-3 K^-1)
_W_TO_PW = 1.0e-15           # convert W → PW


class RegionalMeridionalHeatTransport(AnalysisTask):
    """
    Compute and plot regional meridional heat transport (MHT) as a function
    of latitude from MPAS monthly output using the divergence + southern
    transect method.

    Attributes
    ----------
    controlConfig : mpas_tools.config.MpasConfigParser
        Configuration options for a control run (if any).
    """

    # Authors
    # -------
    # Luke Van Roekel

    def __init__(self, config, controlConfig=None):
        """
        Construct the analysis task.

        Parameters
        ----------
        config : mpas_tools.config.MpasConfigParser
            Configuration options.

        controlConfig : mpas_tools.config.MpasConfigParser, optional
            Configuration options for a control run (if any).
        """
        # Authors
        # -------
        # Luke Van Roekel

        super().__init__(
            config=config,
            taskName='regionalMeridionalHeatTransport',
            componentName='ocean',
            tags=['timeSeries', 'climatology', 'mht'])

        self.controlConfig = controlConfig

        sectionName = self.taskName
        regions = config.getexpression(sectionName, 'regions')

        startYear = config.getint('timeSeries', 'startYear')
        endYear = config.getint('timeSeries', 'endYear')
        years = list(range(startYear, endYear + 1))

        for region in regions:
            # Sanitise region name for use in file/subtask names
            regionTag = region.replace(' ', '_')

            combineSubtask = CombineRegionalMHTSubtask(
                self, region=region, startYears=years, endYears=years)

            for year in years:
                computeSubtask = ComputeRegionalMHTSubtask(
                    self, region=region, startYear=year, endYear=year)
                self.add_subtask(computeSubtask)
                combineSubtask.run_after(computeSubtask)

            self.add_subtask(combineSubtask)

            plotSubtask = PlotRegionalMHTSubtask(
                self, region=region, controlConfig=controlConfig)
            plotSubtask.run_after(combineSubtask)
            self.add_subtask(plotSubtask)

            comparisonSubtask = PlotRegionalMHTLatitudeTimeSeriesSubtask(
                self, region=region)
            comparisonSubtask.run_after(combineSubtask)
            self.add_subtask(comparisonSubtask)

    def setup_and_check(self):
        """
        Check that the time-series stats monthly AM is enabled in the run.
        """
        # Authors
        # -------
        # Luke Van Roekel

        super().setup_and_check()

        self.check_analysis_enabled(
            analysisOptionName='config_am_timeseriesstatsmonthly_enable',
            raiseException=True)


# ---------------------------------------------------------------------------


class ComputeRegionalMHTSubtask(AnalysisTask):
    """
    Compute regional MHT for a single year.

    For each monthly file in the requested year the subtask:

    1. Computes the southern-boundary transect heat passage at the lowest
       latitude of the region.
    2. Accumulates the cell-divergence contribution to MHT in latitude bins
       northward of the transect.
    3. Integrates vertically, converts to PW, and stores monthly profiles.

    Attributes
    ----------
    region : str
        Name of the MOC basin (e.g. ``'Atlantic'``).

    startYear, endYear : int
        The single year processed by this subtask.

    restartFileName : str
        Path to an MPAS-O restart file used to read static mesh variables.
    """

    # Authors
    # -------
    # Luke Van Roekel

    def __init__(self, parentTask, region, startYear, endYear):
        """
        Construct the subtask.

        Parameters
        ----------
        parentTask : ``RegionalMeridionalHeatTransport``
            The parent task.

        region : str
            Name of the MOC basin.

        startYear, endYear : int
            The year to process (both values are the same for a per-year task).
        """
        # Authors
        # -------
        # Luke Van Roekel

        regionTag = region.replace(' ', '_')
        super().__init__(
            config=parentTask.config,
            taskName=parentTask.taskName,
            componentName=parentTask.componentName,
            tags=parentTask.tags,
            subtaskName='compute_{}_{:04d}-{:04d}'.format(
                regionTag, startYear, endYear))

        self.region = region
        self.startYear = startYear
        self.endYear = endYear
        self.restartFileName = None

        taskName = parentTask.taskName
        parallelTaskCount = self.config.getint('execute', 'parallelTaskCount')
        self.subprocessCount = min(
            parallelTaskCount,
            self.config.getint(taskName, 'subprocessCount'))
        self.daskThreads = min(
            multiprocessing.cpu_count(),
            self.config.getint(taskName, 'daskThreads'))

    # ------------------------------------------------------------------

    def setup_and_check(self):
        """
        Locate the MPAS restart file and verify AM is enabled.

        Raises
        ------
        IOError
            If no restart file is available.
        """
        # Authors
        # -------
        # Luke Van Roekel

        super().setup_and_check()

        self.check_analysis_enabled(
            analysisOptionName='config_am_timeseriesstatsmonthly_enable',
            raiseException=True)

        try:
            self.restartFileName = self.runStreams.readpath('restart')[0]
        except ValueError:
            raise IOError(
                'No MPAS-O restart file found: at least one restart file is '
                'required for regional MHT computation.')

    # ------------------------------------------------------------------

    def run_task(self):
        """
        Compute the regional MHT for ``self.startYear``.
        """
        # Authors
        # -------
        # Luke Van Roekel

        self.logger.info(
            '\nComputing regional MHT for {} year {:04d}...'.format(
                self.region, self.startYear))

        config = self.config
        taskName = self.taskName
        sectionName = taskName

        startDate = '{:04d}-01-01_00:00:00'.format(self.startYear)
        endDate = '{:04d}-12-31_23:59:59'.format(self.endYear)

        outputDirectory = os.path.join(
            build_config_full_path(config, 'output', 'timeseriesSubdirectory'),
            'regionalMHT')
        make_directories(outputDirectory)

        regionTag = self.region.replace(' ', '_')
        outFileName = os.path.join(
            outputDirectory,
            'regionalMHT_{}_{:04d}-{:04d}.nc'.format(
                regionTag, self.startYear, self.endYear))

        if os.path.exists(outFileName):
            self.logger.info('  Output exists -- skipping.')
            return

        nLatBins = config.getint(sectionName, 'nLatBins')

        # ------------------------------------------------------------------
        # Dask thread pool context — wraps all xarray lazy I/O in this subtask
        # ------------------------------------------------------------------
        with dask.config.set(scheduler='threads',
                             pool=ThreadPool(self.daskThreads)):

            # --------------------------------------------------------------
            # 1. Load static mesh variables from the restart file
            # --------------------------------------------------------------
            self.logger.info('  Loading mesh variables from restart file...')
            dsMesh = xr.open_dataset(self.restartFileName)
            dsMesh = dsMesh[[
                'dvEdge', 'cellsOnEdge', 'latCell', 'latEdge',
                'maxLevelCell', 'nEdgesOnCell', 'edgesOnCell']].load()

            dvEdge = dsMesh.dvEdge.values             # (nEdges,)
            # MPAS uses 1-based indexing; convert to 0-based
            cellsOnEdge = dsMesh.cellsOnEdge.values.astype(int) - 1  # (nEdges, 2)
            latCell = np.rad2deg(dsMesh.latCell.values)               # (nCells,)
            latEdge = np.rad2deg(dsMesh.latEdge.values)               # (nEdges,)
            maxLevelCell = dsMesh.maxLevelCell.values.astype(int) - 1 # (nCells,)
            nEdgesOnCell = dsMesh.nEdgesOnCell.values.astype(int)     # (nCells,)
            # edgesOnCell: (nCells, maxEdges), 1-based
            edgesOnCell = dsMesh.edgesOnCell.values.astype(int) - 1   # (nCells, maxEdges)

            nCells = latCell.shape[0]
            nEdges = dvEdge.shape[0]
            maxEdges = edgesOnCell.shape[1]

            dsMesh.close()

            # --------------------------------------------------------------
            # 2. Load region + transect masks from the mask file
            # --------------------------------------------------------------
            self.logger.info('  Loading region/transect masks...')
            maskFile = self._get_mask_file()
            dsMask = xr.open_dataset(maskFile).load()

            # Resolve region index from the mask file's regionNames variable
            regionNames = _decode_strings(dsMask.regionNames)
            if self.region not in regionNames:
                raise ValueError(
                    "Region '{}' not found in mask file '{}'.\n"
                    "Available regions: {}".format(
                        self.region, maskFile, regionNames))
            iRegion = regionNames.index(self.region)

            # regionCellMasks: (nRegions, nCells)  — 1 if cell is in region
            regionCellMask = dsMask.regionCellMasks.isel(
                nRegions=iRegion).values.astype(bool)  # (nCells,)

            # transectEdgeMasks:      (nTransects, nEdges)
            # transectEdgeMaskSigns:  (nTransects, nEdges)
            transectEdgeMask = dsMask.transectEdgeMasks.isel(
                nTransects=iRegion).values  # (nEdges,)
            transectEdgeSigns = dsMask.transectEdgeMaskSigns.isel(
                nTransects=iRegion).values.astype(float)  # (nEdges,)

            dsMask.close()

            # Indices of edges that belong to the southern transect
            transectEdgeIndices = np.flatnonzero(transectEdgeMask > 0)

            # Indices of cells inside the basin
            regionCellIndices = np.flatnonzero(regionCellMask)

            # --------------------------------------------------------------
            # 3. Pre-compute edgeSignOnCell: (nCells, maxEdges)
            #    +1 if iCell == cellsOnEdge[iEdge, 1], else -1
            # --------------------------------------------------------------
            self.logger.info('  Pre-computing edgeSignOnCell...')
            edgeSignOnCell = _compute_edge_sign_on_cell(
                nCells, maxEdges, nEdgesOnCell, edgesOnCell, cellsOnEdge)

            # --------------------------------------------------------------
            # 4. Build latitude bins
            #    min = minimum latEdge among transect edges
            #    max = maximum latCell among region cells
            # --------------------------------------------------------------
            if transectEdgeIndices.size == 0:
                raise ValueError(
                    "No transect edges found for region '{}'. "
                    "Check the mask file.".format(self.region))

            minBin = latEdge[transectEdgeIndices].min()
            maxBin = latCell[regionCellIndices].max()
            binBoundaries = np.linspace(minBin, maxBin, nLatBins + 1)

            # bin index for each region cell (0-based, −1 if out of range)
            cellBinIdx = np.searchsorted(binBoundaries, latCell, side='right') - 1
            # mask to cells that are: in the region AND inside the lat range
            inRangeAndRegion = (
                regionCellMask &
                (cellBinIdx >= 0) &
                (cellBinIdx < nLatBins))
            validCellIndices = np.flatnonzero(inRangeAndRegion)
            validCellBins = cellBinIdx[validCellIndices]

            # Pre-select transect arrays
            transectDvEdge = dvEdge[transectEdgeIndices]       # (nT,)
            transectSigns = transectEdgeSigns[transectEdgeIndices]  # (nT,)
            transectCOE = cellsOnEdge[transectEdgeIndices]     # (nT, 2)

            # Pre-select mesh arrays for region cells
            maxEdgesForCell = nEdgesOnCell[validCellIndices]         # (nV,)
            edgesForCell = edgesOnCell[validCellIndices]              # (nV, maxEdges)
            signForCell = edgeSignOnCell[validCellIndices]           # (nV, maxEdges)

            # --------------------------------------------------------------
            # 5. Loop over monthly input files
            # --------------------------------------------------------------
            inputFiles = sorted(self.historyStreams.readpath(
                'timeSeriesStatsMonthlyOutput',
                startDate=startDate,
                endDate=endDate,
                calendar=self.calendar))

            if len(inputFiles) == 0:
                raise IOError(
                    'No timeSeriesStatsMonthly files found for year '
                    '{:04d}'.format(self.startYear))

            years, months = get_files_year_month(
                inputFiles, self.historyStreams,
                'timeSeriesStatsMonthlyOutput')

            # Detect variable names from the first file
            dsFirst = open_mpas_dataset(
                fileName=inputFiles[0],
                calendar=self.calendar,
                startDate=startDate,
                endDate=endDate)
            hasGM = 'timeMonthly_avg_normalGMBolusVelocity' in dsFirst
            hasVelT = ('timeMonthly_avg_velocityZonalTimesTemperature' in dsFirst
                       and 'timeMonthly_avg_velocityMeridionalTimesTemperature'
                       in dsFirst)
            dsFirst.close()

            varList = ['timeMonthly_avg_layerThickness',
                       'timeMonthly_avg_activeTracers_temperature',
                       'timeMonthly_avg_normalVelocity']
            if hasGM:
                varList.append('timeMonthly_avg_normalGMBolusVelocity')

            self.logger.info(
                '  GM bolus velocity detected: {}'.format(hasGM))
            self.logger.info(
                '  Processing {:d} monthly files...'.format(len(inputFiles)))

            mhtLat_list = []   # (nBins+1,) per time step
            mhtLatZ_list = []  # (nVertLevels, nBins+1) per time step

            for fileName in inputFiles:
                self.logger.info('    {}'.format(os.path.basename(fileName)))

                dsIn = open_mpas_dataset(
                    fileName=fileName,
                    calendar=self.calendar,
                    variableList=varList,
                    startDate=startDate,
                    endDate=endDate)
                # Materialise into numpy arrays — all computation below is numpy
                dsIn.load()

                # Handle the Time dimension (should be 1 per monthly file)
                nTimes = dsIn.sizes.get('Time', 1)
                for iTime in range(nTimes):
                    dsT = dsIn.isel(Time=iTime)

                    # MPAS netCDF convention: (nCells, nVertLevels) / (nEdges, nVertLevels)
                    # Transpose to (nVertLevels, nCells/nEdges) for Fortran-style indexing.
                    h = dsT.timeMonthly_avg_layerThickness.values.T    # (nVertLevels, nCells)
                    T = dsT.timeMonthly_avg_activeTracers_temperature.values.T  # (nVertLevels, nCells)
                    vel = dsT.timeMonthly_avg_normalVelocity.values.T  # (nVertLevels, nEdges)
                    if hasGM:
                        velGM = dsT.timeMonthly_avg_normalGMBolusVelocity.values.T
                        vel = vel + velGM

                    # Mask out fill values in velocity
                    vel = np.where(np.abs(vel) > 1e9, 0.0, vel)

                    # MPAS monthly averages contain NaNs at land/masked levels.
                    # Replace with zero so masked points do not contaminate sums.
                    h = np.nan_to_num(h, nan=0.0)
                    T = np.nan_to_num(T, nan=0.0)
                    vel = np.nan_to_num(vel, nan=0.0)

                    nVertLevels = h.shape[0]

                    mhtLatZ, mhtLat = _compute_mht_one_timestep(
                        h=h,
                        T=T,
                        vel=vel,
                        nVertLevels=nVertLevels,
                        nLatBins=nLatBins,
                        transectEdgeIndices=transectEdgeIndices,
                        transectDvEdge=transectDvEdge,
                        transectSigns=transectSigns,
                        transectCOE=transectCOE,
                        cellsOnEdge=cellsOnEdge,
                        maxLevelCell=maxLevelCell,
                        validCellIndices=validCellIndices,
                        validCellBins=validCellBins,
                        maxEdgesForCell=maxEdgesForCell,
                        edgesForCell=edgesForCell,
                        signForCell=signForCell,
                        dvEdge=dvEdge)

                    mhtLat_list.append(mhtLat)
                    mhtLatZ_list.append(mhtLatZ)

                dsIn.close()

            # --------------------------------------------------------------
            # 6. Build output dataset and write
            # --------------------------------------------------------------
            self.logger.info('  Writing output to {}...'.format(outFileName))

            nTotalTimes = len(mhtLat_list)
            mhtLatArr = np.array(mhtLat_list)   # (nTimes, nBins+1)
            mhtLatZArr = np.array(mhtLatZ_list) # (nTimes, nVertLevels, nBins+1)

            dsOut = xr.Dataset()
            dsOut['merHeatTransLat'] = xr.DataArray(
                mhtLatArr,
                dims=['Time', 'nLatBins'],
                attrs={
                    'units': 'PW',
                    'long_name': ('Regional meridional heat transport as a '
                                  'function of latitude (depth-integrated)'),
                    'region': self.region,
                })
            dsOut['merHeatTransLatZ'] = xr.DataArray(
                mhtLatZArr,
                dims=['Time', 'nVertLevels', 'nLatBins'],
                attrs={
                    'units': 'PW',
                    'long_name': ('Regional meridional heat transport as a '
                                  'function of latitude and depth'),
                    'region': self.region,
                })
            dsOut.coords['binBoundaryMerHeatTrans'] = xr.DataArray(
                binBoundaries,
                dims=['nLatBins'],
                attrs={'units': 'degrees_north',
                       'long_name': 'Latitude bin boundaries'})
            dsOut.coords['year'] = ('Time', years[:nTotalTimes])
            dsOut.coords['month'] = ('Time', months[:nTotalTimes])

            write_netcdf_with_fill(dsOut, outFileName)
            self.logger.info('  Done.')

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_mask_file(self):
        """
        Return the path to the MOC basins-and-transects mask file.

        Uses ``regionMaskFile`` from config if set to something other than
        ``'default'``; otherwise falls back to the standard MPAS-Analysis
        mask/obs data path.
        """
        config = self.config
        sectionName = self.taskName
        maskFile = config.get(sectionName, 'regionMaskFile').strip()

        if maskFile == '' or maskFile.lower() == 'default':
            from mpas_analysis.shared.io.utility import get_region_mask
            meshName = config.get('input', 'mpasMeshName')
            # date suffix used by the MOC mask file in the obs store
            try:
                from mpas_analysis.shared.io.utility import \
                    get_geographic_features_date
                date = get_geographic_features_date(config)
            except (ImportError, AttributeError):
                date = '20210623'
            maskFile = get_region_mask(
                config,
                '{}_mocBasinsAndTransects{}.nc'.format(meshName, date))

        if not os.path.exists(maskFile):
            raise IOError(
                'MOC basins/transects mask file not found: {}'.format(
                    maskFile))
        return maskFile


# ---------------------------------------------------------------------------


class CombineRegionalMHTSubtask(AnalysisTask):
    """
    Concatenate per-year regional MHT files into a single combined file.

    Attributes
    ----------
    region : str
        Name of the MOC basin.

    startYears, endYears : list of int
        The years spanned by the compute subtasks.
    """

    # Authors
    # -------
    # Luke Van Roekel

    def __init__(self, parentTask, region, startYears, endYears):
        """
        Construct the subtask.

        Parameters
        ----------
        parentTask : ``RegionalMeridionalHeatTransport``
            The parent task.

        region : str
            Name of the MOC basin.

        startYears, endYears : list of int
            Years to combine.
        """
        # Authors
        # -------
        # Luke Van Roekel

        regionTag = region.replace(' ', '_')
        super().__init__(
            config=parentTask.config,
            taskName=parentTask.taskName,
            componentName=parentTask.componentName,
            tags=parentTask.tags,
            subtaskName='combine_{}'.format(regionTag))

        self.region = region
        self.startYears = startYears
        self.endYears = endYears

    def run_task(self):
        """
        Merge all per-year files for this region into a single NetCDF.
        """
        # Authors
        # -------
        # Luke Van Roekel

        self.logger.info(
            '\nCombining regional MHT time series for {}...'.format(
                self.region))

        config = self.config
        regionTag = self.region.replace(' ', '_')

        outputDirectory = os.path.join(
            build_config_full_path(config, 'output', 'timeseriesSubdirectory'),
            'regionalMHT')

        outFileName = os.path.join(
            outputDirectory,
            'regionalMHT_{}.nc'.format(regionTag))

        # Collect all per-year files
        inFileNames = []
        for startYear, endYear in zip(self.startYears, self.endYears):
            fn = os.path.join(
                outputDirectory,
                'regionalMHT_{}_{:04d}-{:04d}.nc'.format(
                    regionTag, startYear, endYear))
            if os.path.exists(fn):
                inFileNames.append(fn)

        if len(inFileNames) == 0:
            self.logger.warning(
                '  No per-year files found for region {}; skipping.'.format(
                    self.region))
            return

        if os.path.exists(outFileName):
            # Check if it covers all the needed years
            with xr.open_dataset(outFileName) as dsExist:
                nExist = dsExist.sizes.get('Time', 0)
            nExpected = sum(1 for fn in inFileNames)
            if nExist >= nExpected * 12:
                self.logger.info(
                    '  Combined file already up-to-date -- skipping.')
                return

        self.logger.info(
            '  Concatenating {:d} per-year files...'.format(
                len(inFileNames)))
        dsList = [xr.open_dataset(fn) for fn in inFileNames]
        dsOut = xr.concat(dsList, dim='Time')
        for ds in dsList:
            ds.close()

        write_netcdf_with_fill(dsOut, outFileName)
        self.logger.info('  Combined file written to {}'.format(outFileName))


# ---------------------------------------------------------------------------


class PlotRegionalMHTSubtask(AnalysisTask):
    """
    Plot the regional MHT time series and climatology.

    Two plots are produced for each region:

    1. **Climatological 1-D profile** — time-mean MHT vs. latitude (1D line
       plot, optionally with a control-run overlay).
    2. **Hovmöller (time × latitude)** — the full monthly time series as a
       filled-contour plot.

    Attributes
    ----------
    region : str
        Name of the MOC basin.

    controlConfig : mpas_tools.config.MpasConfigParser or None
        Configuration options for a control run (if any).
    """

    # Authors
    # -------
    # Luke Van Roekel

    def __init__(self, parentTask, region, controlConfig=None):
        """
        Construct the subtask.

        Parameters
        ----------
        parentTask : ``RegionalMeridionalHeatTransport``
            The parent task.

        region : str
            Name of the MOC basin.

        controlConfig : mpas_tools.config.MpasConfigParser, optional
            Configuration options for a control run (if any).
        """
        # Authors
        # -------
        # Luke Van Roekel

        regionTag = region.replace(' ', '_')
        super().__init__(
            config=parentTask.config,
            taskName=parentTask.taskName,
            componentName=parentTask.componentName,
            tags=parentTask.tags,
            subtaskName='plot_{}'.format(regionTag))

        self.region = region
        self.controlConfig = controlConfig
        self.xmlFileNames = []
        self.filePrefixes = {}

    def setup_and_check(self):
        """
        Set up output file paths and XML bookkeeping.
        """
        # Authors
        # -------
        # Luke Van Roekel

        super().setup_and_check()

        config = self.config
        mainRunName = config.get('runs', 'mainRunName')
        startYear = config.getint('timeSeries', 'startYear')
        endYear = config.getint('timeSeries', 'endYear')
        regionTag = self.region.replace(' ', '_')

        prefixes = {
            'clim': 'regionalMHT_{}_clim_{}_years{:04d}-{:04d}'.format(
                regionTag, mainRunName, startYear, endYear),
            'hovmoller': 'regionalMHT_{}_hovmoller_{}_years{:04d}-{:04d}'.format(
                regionTag, mainRunName, startYear, endYear),
        }

        for key, prefix in prefixes.items():
            self.filePrefixes[key] = prefix
            self.xmlFileNames.append(
                '{}/{}.xml'.format(self.plotsDirectory, prefix))

    def run_task(self):
        """
        Produce climatology and Hovmöller plots for this region.
        """
        # Authors
        # -------
        # Luke Van Roekel

        self.logger.info(
            '\nPlotting regional MHT for {}...'.format(self.region))

        config = self.config
        taskName = self.taskName
        sectionName = taskName

        mainRunName = config.get('runs', 'mainRunName')
        startYear = config.getint('timeSeries', 'startYear')
        endYear = config.getint('timeSeries', 'endYear')
        xLim = config.getexpression(sectionName, 'xLimGlobal')
        regionTag = self.region.replace(' ', '_')

        outputDirectory = os.path.join(
            build_config_full_path(config, 'output', 'timeseriesSubdirectory'),
            'regionalMHT')
        combinedFile = os.path.join(
            outputDirectory, 'regionalMHT_{}.nc'.format(regionTag))

        if not os.path.exists(combinedFile):
            self.logger.warning(
                '  Combined MHT file not found: {}; skipping plots.'.format(
                    combinedFile))
            return

        dsIn = xr.open_dataset(combinedFile)
        binBoundaries = dsIn.binBoundaryMerHeatTrans.values  # (nBins+1,)
        mhtLat = dsIn.merHeatTransLat.values                 # (nTimes, nBins+1)
        dsIn.close()

        # ------------------------------------------------------------------
        # 1. Climatological 1-D profile
        # ------------------------------------------------------------------
        self.logger.info('  Plotting climatology...')
        mhtClim = np.mean(mhtLat, axis=0)   # (nBins+1,)

        title = '{} Regional MHT Climatology (years {:04d}-{:04d})\n{}'.format(
            self.region, startYear, endYear, mainRunName)

        lineColors = ['k']
        lineWidths = [1.6]
        legendText = [mainRunName]
        xArrays = [binBoundaries]
        fieldArrays = [mhtClim]
        errArrays = [None]

        if self.controlConfig is not None:
            controlRunName = self.controlConfig.get('runs', 'mainRunName')
            controlStartYear = self.controlConfig.getint('timeSeries', 'startYear')
            controlEndYear = self.controlConfig.getint('timeSeries', 'endYear')
            controlOutputDir = os.path.join(
                build_config_full_path(
                    self.controlConfig, 'output', 'timeseriesSubdirectory'),
                'regionalMHT')
            controlFile = os.path.join(
                controlOutputDir,
                'regionalMHT_{}.nc'.format(regionTag))
            if os.path.exists(controlFile):
                dsCtrl = xr.open_dataset(controlFile)
                ctrlClim = np.mean(
                    dsCtrl.merHeatTransLat.values, axis=0)
                ctrlBins = dsCtrl.binBoundaryMerHeatTrans.values
                dsCtrl.close()
                lineColors.append('r')
                lineWidths.append(1.2)
                legendText.append(controlRunName)
                xArrays.append(ctrlBins)
                fieldArrays.append(ctrlClim)
                errArrays.append(None)
            else:
                self.logger.warning(
                    '  Control MHT file not found: {}; skipping '
                    'control overlay.'.format(controlFile))

        if len(legendText) == 1:
            legendText = [None]

        climPrefix = self.filePrefixes['clim']
        climFigure = '{}/{}.png'.format(self.plotsDirectory, climPrefix)
        plot_1D(config, xArrays, fieldArrays, errArrays,
                lineColors=lineColors,
                lineWidths=lineWidths,
                legendText=legendText,
                title=title,
                xlabel='Latitude (deg N)',
                ylabel='Meridional heat transport (PW)',
                fileout=climFigure,
            xLim=xLim)
        self._write_xml(
            climPrefix,
            caption='{} MHT climatology'.format(self.region),
            groupLink='regionalMHT{}'.format(regionTag))

        # ------------------------------------------------------------------
        # 2. Hovmöller (time × latitude)
        # ------------------------------------------------------------------
        self.logger.info('  Plotting Hovmöller...')
        hovPrefix = self.filePrefixes['hovmoller']
        hovFigure = '{}/{}.png'.format(self.plotsDirectory, hovPrefix)

        self._plot_hovmoller(
            mhtLat=mhtLat,
            binBoundaries=binBoundaries,
            outFileName=hovFigure,
            title='{} Regional MHT (years {:04d}-{:04d})\n{}'.format(
                self.region, startYear, endYear, mainRunName),
            xLim=xLim)
        self._write_xml(
            hovPrefix,
            caption='{} MHT time series (Hovmöller)'.format(self.region),
            groupLink='regionalMHT{}'.format(regionTag))

        self.logger.info('  Done.')

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _plot_hovmoller(self, mhtLat, binBoundaries, outFileName, title,
                        xLim):
        """
        Produce a filled-contour Hovmöller plot of MHT vs. time.

        Parameters
        ----------
        mhtLat : numpy.ndarray, shape (nTimes, nBins+1)
            Monthly MHT profiles.

        binBoundaries : numpy.ndarray, shape (nBins+1,)
            Latitude bin boundaries in degrees N.

        outFileName : str
            Full path for the output PNG.

        title : str
            Plot title.

        xLim : list or None
            [minLat, maxLat] axis limits.
        """
        nTimes = mhtLat.shape[0]
        timeAxis = np.arange(nTimes)

        fig, ax = plt.subplots(figsize=(10, 5))
        pcm = ax.pcolormesh(binBoundaries, timeAxis, mhtLat,
                            cmap='RdBu_r', shading='auto')
        plt.colorbar(pcm, ax=ax, label='MHT (PW)')
        ax.set_xlabel('Latitude (deg N)')
        ax.set_ylabel('Month index')
        ax.set_title(title)
        if xLim is not None:
            ax.set_xlim(xLim)
        plt.tight_layout()
        savefig(outFileName, self.config)
        plt.close(fig)

    def _write_xml(self, filePrefix, caption, groupLink):
        write_image_xml(
            config=self.config,
            filePrefix=filePrefix,
            componentName='Ocean',
            componentSubdirectory='ocean',
            galleryGroup='Regional Meridional Heat Transport',
            groupLink=groupLink,
            imageDescription=caption,
            imageCaption=caption)


class PlotRegionalMHTLatitudeTimeSeriesSubtask(AnalysisTask):
    """
    Plot regional MHT time series at selected latitudes and compare to
    observing arrays from AMOCatlas where available.
    """

    def __init__(self, parentTask, region):
        regionTag = region.replace(' ', '_')
        super().__init__(
            config=parentTask.config,
            taskName=parentTask.taskName,
            componentName=parentTask.componentName,
            tags=parentTask.tags,
            subtaskName='plot_latitude_timeseries_{}'.format(regionTag))

        self.region = region
        self.filePrefixes = {}
        self.xmlFileNames = []
        self.enabled = True

    def setup_and_check(self):
        super().setup_and_check()

        config = self.config
        sectionName = 'regionalMHTTimeSeriesComparison'

        if not config.has_section(sectionName):
            self.enabled = False
            self.logger.info(
                '  Section [%s] not found. Skipping regional MHT '
                'latitude-time-series comparison.', sectionName)
            return

        self.enabled = config.getboolean(sectionName, 'enabled')
        if not self.enabled:
            return

        latitudes = config.getexpression(sectionName, 'comparisonLatitudes')
        mainRunName = config.get('runs', 'mainRunName')
        startYear = config.getint('timeSeries', 'startYear')
        endYear = config.getint('timeSeries', 'endYear')
        regionTag = self.region.replace(' ', '_')

        for latitude in latitudes:
            latTag = _lat_to_tag(latitude)
            filePrefix = (
                'regionalMHT_{}_timeseries_{}_{}_years{:04d}-{:04d}'.format(
                    regionTag, latTag, mainRunName, startYear, endYear))
            self.filePrefixes[latitude] = filePrefix
            self.xmlFileNames.append(
                '{}/{}.xml'.format(self.plotsDirectory, filePrefix))

    def run_task(self):
        if not self.enabled:
            return

        self.logger.info(
            '\nPlotting regional MHT latitude time series for {}...'.format(
                self.region))

        config = self.config
        sectionName = 'regionalMHTTimeSeriesComparison'
        regionTag = self.region.replace(' ', '_')
        mainRunName = config.get('runs', 'mainRunName')
        startYear = config.getint('timeSeries', 'startYear')
        endYear = config.getint('timeSeries', 'endYear')
        latitudes = config.getexpression(sectionName, 'comparisonLatitudes')
        latitudeMethod = config.get(sectionName, 'latitudeExtractionMethod')
        timeMode = config.get(sectionName, 'timePeriodMode')
        xLimTime = config.getexpression(sectionName, 'xLimTime')
        yLimMht = config.getexpression(sectionName, 'yLimMHT')
        if config.has_option(sectionName, 'observationMovingAveragePoints'):
            obsMovingAveragePoints = config.getint(
                sectionName, 'observationMovingAveragePoints')
        elif config.has_option(sectionName, 'movingAveragePoints'):
            # Fall back to the standard mpas-analysis smoothing option name.
            obsMovingAveragePoints = config.getint(
                sectionName, 'movingAveragePoints')
        else:
            obsMovingAveragePoints = 12
        compareWithObs = config.getboolean(sectionName,
                                           'compareWithObservations')
        observationRegions = set(config.getexpression(sectionName,
                                  'observationRegions'))
        sambaRegionsToSkip = set(config.getexpression(sectionName,
                                                      'sambaRegionsToSkip'))

        outputDirectory = os.path.join(
            build_config_full_path(config, 'output', 'timeseriesSubdirectory'),
            'regionalMHT')
        combinedFile = os.path.join(outputDirectory,
                                    'regionalMHT_{}.nc'.format(regionTag))

        if not os.path.exists(combinedFile):
            self.logger.warning(
                '  Combined MHT file not found: %s; skipping latitude '
                'time-series plots.', combinedFile)
            return

        with xr.open_dataset(combinedFile) as dsIn:
            binBoundaries = dsIn.binBoundaryMerHeatTrans.values
            mhtLat = dsIn.merHeatTransLat.values
            if 'year' in dsIn.coords:
                years = dsIn.year.values
            else:
                years = startYear + (np.arange(mhtLat.shape[0]) // 12)
            if 'month' in dsIn.coords:
                months = dsIn.month.values
            else:
                months = (np.arange(mhtLat.shape[0]) % 12) + 1

        timeModel = years + (months - 0.5) / 12.0

        # Keep extracted model series in NetCDF for downstream analysis.
        nTimes = len(timeModel)
        nLats = len(latitudes)
        modelSeries = np.full((nTimes, nLats), np.nan)
        modelLatitudes = np.full(nLats, np.nan)

        for latIndex, latitude in enumerate(latitudes):
            modelAtLat, modelLat = _extract_mht_at_latitude(
                mhtLat=mhtLat,
                binBoundaries=binBoundaries,
                targetLatitude=latitude,
                method=latitudeMethod)

            modelSeries[:, latIndex] = modelAtLat
            modelLatitudes[latIndex] = modelLat

            obsData = None
            obsSource = _get_obs_source_for_latitude(latitude)

            if (compareWithObs and obsSource is not None and
                    self.region in observationRegions):
                if obsSource == 'samba' and self.region in sambaRegionsToSkip:
                    self.logger.info(
                        '  Skipping SAMBA comparison for region %s by config.',
                        self.region)
                else:
                    obsData = load_mht_observation_from_amocatlas(
                        obsSource, self.logger)

            fig, ax = plt.subplots(figsize=(11, 5))

            plotModelTime = timeModel
            plotModelSeries = modelAtLat

            if obsData is not None:
                obsTime = obsData['time']
                obsSeries = obsData['mht']
                if timeMode == 'overlap':
                    tMin = max(np.nanmin(plotModelTime), np.nanmin(obsTime))
                    tMax = min(np.nanmax(plotModelTime), np.nanmax(obsTime))
                    modelMask = ((plotModelTime >= tMin) &
                                 (plotModelTime <= tMax))
                    obsMask = ((obsTime >= tMin) & (obsTime <= tMax))
                    plotModelTime = plotModelTime[modelMask]
                    plotModelSeries = plotModelSeries[modelMask]
                    obsTime = obsTime[obsMask]
                    obsSeries = obsSeries[obsMask]
                elif timeMode == 'pin_to_model_end':
                    obsTime = _shift_time_to_model_end(obsTime, plotModelTime)

                if obsMovingAveragePoints > 1:
                    obsDs = xr.Dataset(
                        data_vars={'obsSeries': ('Time', obsSeries)},
                        coords={'Time': ('Time', obsTime)})
                    obsDs = compute_moving_avg(
                        obsDs, movingAveragePoints=obsMovingAveragePoints)
                    obsTime = obsDs.Time.values
                    obsSeries = obsDs.obsSeries.values

                ax.plot(obsTime, obsSeries, color='tab:orange',
                        linewidth=1.6, label=obsData['label'])

            ax.plot(plotModelTime, plotModelSeries, color='k', linewidth=1.8,
                    label=mainRunName)

            ax.set_xlabel('Time (year)')
            ax.set_ylabel('Meridional heat transport (PW)')
            ax.set_title(
                '{} Regional MHT at {:.2f} deg N\n{}'.format(
                    self.region, latitude, mainRunName))

            if xLimTime is not None:
                ax.set_xlim(xLimTime)
            if yLimMht is not None:
                ax.set_ylim(yLimMht)

            ax.grid(True, alpha=0.3)
            ax.legend(loc='best')
            plt.tight_layout()

            filePrefix = self.filePrefixes[latitude]
            outFileName = '{}/{}.png'.format(self.plotsDirectory, filePrefix)
            savefig(outFileName, self.config)
            plt.close(fig)

            caption = (
                '{} MHT time series at {:.2f} deg N'.format(
                    self.region, latitude))
            self._write_xml(filePrefix=filePrefix,
                            caption=caption,
                            groupLink='regionalMHT{}'.format(regionTag))

        dsOut = xr.Dataset()
        dsOut.coords['Time'] = ('Time', timeModel)
        dsOut.coords['year'] = ('Time', years)
        dsOut.coords['month'] = ('Time', months)
        dsOut.coords['comparisonLatitude'] = ('comparisonLatitude', latitudes)
        dsOut['merHeatTransLatComparison'] = xr.DataArray(
            modelSeries,
            dims=['Time', 'comparisonLatitude'],
            attrs={
                'units': 'PW',
                'long_name': ('Regional MHT extracted at configured '
                              'comparison latitudes'),
                'region': self.region,
            })
        dsOut['modelLatitudeUsed'] = xr.DataArray(
            modelLatitudes,
            dims=['comparisonLatitude'],
            attrs={
                'units': 'degrees_north',
                'long_name': 'Model latitude used for each comparison series',
            })

        outFileName = os.path.join(
            outputDirectory,
            'regionalMHT_{}_latitudeTimeSeries.nc'.format(regionTag))
        write_netcdf_with_fill(dsOut, outFileName)

        self.logger.info('  Wrote extracted latitude time series to %s',
                         outFileName)
        self.logger.info('  Done.')

    def _write_xml(self, filePrefix, caption, groupLink):
        write_image_xml(
            config=self.config,
            filePrefix=filePrefix,
            componentName='Ocean',
            componentSubdirectory='ocean',
            galleryGroup='Regional Meridional Heat Transport',
            groupLink=groupLink,
            imageDescription=caption,
            imageCaption=caption)


# ===========================================================================
# Module-level computation helpers
# ===========================================================================

def _decode_strings(da):
    """
    Decode a regionNames DataArray into a list of Python str, stripping the
    trailing ``_MOC`` suffix that the mocBasinsAndTransects mask file uses so
    that callers can specify region names without the suffix (e.g.
    ``'Atlantic'`` instead of ``'Atlantic_MOC'``).

    Handles both:
    * ``(nDim, StrLen)`` character arrays (xarray char dtype)
    * ``(nDim,)`` object/ bytes_ arrays where each element is already a
      Python ``bytes`` or ``numpy.bytes_`` object (newer xarray/netCDF4)
    """
    vals = da.values
    result = []
    for row in vals:
        if isinstance(row, (bytes, np.bytes_)):
            # already a single bytes object
            s = row.decode('utf-8').strip('\x00').strip()
        elif isinstance(row, str):
            s = row.strip('\x00').strip()
        else:
            # iterable of char-bytes (classic netCDF4 char array)
            try:
                s = b''.join(row).decode('utf-8').strip('\x00').strip()
            except (TypeError, AttributeError):
                s = str(row).strip('\x00').strip()
        # Strip the _MOC suffix used by the mocBasinsAndTransects file so that
        # config files can use plain basin names like 'Atlantic'.
        if s.endswith('_MOC'):
            s = s[:-4]
        result.append(s)
    return result


def _lat_to_tag(latitude):
    hemi = 'N' if latitude >= 0.0 else 'S'
    absLat = abs(float(latitude))
    return '{:05.1f}{}'.format(absLat, hemi).replace('.', 'p')


def _get_obs_source_for_latitude(latitude):
    if np.isclose(latitude, 59.0, atol=0.6):
        return 'osnap'
    if np.isclose(latitude, 26.5, atol=0.3):
        return 'rapid_mocha'
    if np.isclose(latitude, -34.5, atol=0.5):
        return 'samba'
    return None


def _extract_mht_at_latitude(mhtLat, binBoundaries, targetLatitude,
                             method='nearest'):
    """
    Extract a model MHT series at a target latitude from binned profiles.

    Parameters
    ----------
    mhtLat : numpy.ndarray, shape (nTimes, nLat)
        Regional MHT as a function of latitude.

    binBoundaries : numpy.ndarray, shape (nLat,)
        Latitude values associated with ``mhtLat``.

    targetLatitude : float
        Desired latitude in degrees north.

    method : {'nearest', 'linear'}
        Extraction method.

    Returns
    -------
    series : numpy.ndarray, shape (nTimes,)
        MHT series in PW at target latitude.

    latitudeUsed : float
        Latitude used for extraction (equal to targetLatitude for linear,
        nearest grid latitude for nearest-neighbor).
    """
    method = method.lower().strip()

    if method == 'nearest':
        latIndex = np.argmin(np.abs(binBoundaries - targetLatitude))
        return mhtLat[:, latIndex], float(binBoundaries[latIndex])

    if method == 'linear':
        nTimes = mhtLat.shape[0]
        series = np.full(nTimes, np.nan)
        for iTime in range(nTimes):
            series[iTime] = np.interp(
                targetLatitude,
                binBoundaries,
                mhtLat[iTime, :],
                left=np.nan,
                right=np.nan)
        return series, float(targetLatitude)

    raise ValueError(
        "Unknown latitude extraction method '{}'. Use 'nearest' or 'linear'."
        .format(method))


def _shift_time_to_model_end(obsTime, modelTime):
    """
    Shift observation timestamps so they end at the model end year while
    preserving observation duration and cadence.

    Parameters
    ----------
    obsTime : numpy.ndarray
        Observation decimal years.

    modelTime : numpy.ndarray
        Model decimal years.

    Returns
    -------
    shiftedTime : numpy.ndarray
        Shifted observation decimal years.
    """
    if len(obsTime) == 0 or len(modelTime) == 0:
        return obsTime

    obsEnd = np.nanmax(obsTime)
    modelEnd = np.nanmax(modelTime)

    if not np.isfinite(obsEnd) or not np.isfinite(modelEnd):
        return obsTime

    return obsTime + (modelEnd - obsEnd)


def _compute_edge_sign_on_cell(nCells, maxEdges, nEdgesOnCell, edgesOnCell,
                                cellsOnEdge):
    """
    Compute ``edgeSignOnCell[nCells, maxEdges]``.

    The sign is ``+1`` if ``iCell`` is the *second* cell adjacent to the
    edge (i.e. ``cellsOnEdge[iEdge, 1] == iCell``), and ``-1`` if it is the
    first cell.  This gives the outward normal sign consistent with the MPAS
    divergence operator.

    Parameters
    ----------
    nCells, maxEdges : int
    nEdgesOnCell : numpy.ndarray, shape (nCells,)
    edgesOnCell : numpy.ndarray, shape (nCells, maxEdges)  (0-based)
    cellsOnEdge : numpy.ndarray, shape (nEdges, 2)         (0-based)

    Returns
    -------
    edgeSignOnCell : numpy.ndarray, shape (nCells, maxEdges), dtype float64
    """
    edgeSignOnCell = np.zeros((nCells, maxEdges), dtype=np.float64)
    for iCell in range(nCells):
        nE = nEdgesOnCell[iCell]
        for i in range(nE):
            iEdge = edgesOnCell[iCell, i]
            if iEdge < 0:
                continue
            if cellsOnEdge[iEdge, 0] == iCell:
                edgeSignOnCell[iCell, i] = -1.0
            else:
                edgeSignOnCell[iCell, i] = 1.0
    return edgeSignOnCell


def _compute_mht_one_timestep(
        h, T, vel, nVertLevels, nLatBins,
        transectEdgeIndices, transectDvEdge, transectSigns, transectCOE,
        cellsOnEdge, maxLevelCell,
        validCellIndices, validCellBins,
        maxEdgesForCell, edgesForCell, signForCell,
        dvEdge):
    """
    Compute MHT for a single time step (vectorized over cells).

    Iterates over edge-slots (maxEdges iterations, ~10) rather than over all
    region cells, so all inner operations are numpy-vectorized.

    Returns
    -------
    mhtLatZ : numpy.ndarray, shape (nVertLevels, nBins+1)
        Depth-resolved MHT in PW accumulated northward from the transect.

    mhtLat : numpy.ndarray, shape (nBins+1,)
        Depth-integrated MHT in PW.
    """
    # ------------------------------------------------------------------
    # Transect: southern-boundary heat passage  (merHeatTransLatZ[:, 0])
    # ------------------------------------------------------------------
    coe0 = np.clip(transectCOE[:, 0], 0, h.shape[1] - 1)
    coe1 = np.clip(transectCOE[:, 1], 0, h.shape[1] - 1)

    h_edge = 0.5 * (h[:, coe0] + h[:, coe1])   # (nz, nT)
    T_edge = 0.5 * (T[:, coe0] + T[:, coe1])   # (nz, nT)
    vel_t  = vel[:, transectEdgeIndices]         # (nz, nT)

    transect_flux = np.sum(
        h_edge * vel_t * T_edge
        * transectSigns[np.newaxis, :]
        * transectDvEdge[np.newaxis, :],
        axis=1)   # (nz,)

    # ------------------------------------------------------------------
    # Cell-divergence accumulation into latitude bins.
    #
    # Strategy: iterate over edge *slots* (0 … maxEdges-1) — typically ~10
    # iterations.  For each slot, vectorize over all valid region cells that
    # have that slot occupied.  This avoids the O(nCells * nEdges * nLevels)
    # Python-loop bottleneck.
    # ------------------------------------------------------------------
    sumMHT = np.zeros((nVertLevels, nLatBins), dtype=np.float64)

    # Level index array used for masking cells that don't reach a given level
    levels = np.arange(nVertLevels)                       # (nz,)
    # 0-based max-level for each valid cell
    kmax_all = maxLevelCell[validCellIndices]             # (nValidCells,)

    maxEdge = edgesForCell.shape[1]

    for e in range(maxEdge):
        # Select valid cells that have this edge slot occupied
        slot_valid = maxEdgesForCell > e              # (nValidCells,) bool
        if not np.any(slot_valid):
            continue

        iEdges_slot = edgesForCell[slot_valid, e]    # (n_e,)
        vidx = np.where(slot_valid)[0]               # indices into validCellIndices

        # Filter padding (-1 edge index) and boundary edges
        edge_ok = iEdges_slot >= 0
        c0_raw  = np.where(edge_ok,
                           cellsOnEdge[np.maximum(iEdges_slot, 0), 0], -1)
        c1_raw  = np.where(edge_ok,
                           cellsOnEdge[np.maximum(iEdges_slot, 0), 1], -1)
        keep    = edge_ok & (c0_raw >= 0) & (c1_raw >= 0)
        if not np.any(keep):
            continue

        iEdges = iEdges_slot[keep]
        vidx   = vidx[keep]
        c0     = c0_raw[keep]
        c1     = c1_raw[keep]

        # Edge-centred h, T, vel  — shape (nz, n_e)
        h_e   = 0.5 * (h[:, c0] + h[:, c1])
        T_e   = 0.5 * (T[:, c0] + T[:, c1])
        vel_e = vel[:, iEdges]

        sign_e = signForCell[vidx, e]    # (n_e,)
        dv_e   = dvEdge[iEdges]          # (n_e,)

        # Mask levels below the cell's ocean floor  (nz, n_e)
        kmax_e = kmax_all[vidx]          # (n_e,)  0-based
        level_mask = (levels[:, np.newaxis] <= kmax_e[np.newaxis, :]).astype(
            np.float64)

        # Divergence contribution for this edge slot  (nz, n_e)
        flux = (-h_e * vel_e * T_e
                * sign_e[np.newaxis, :]
                * dv_e[np.newaxis, :]
                * level_mask)

        # Scatter-add into (nz, nBin)
        bins_e = validCellBins[vidx]     # (n_e,)
        np.add.at(sumMHT, (slice(None), bins_e), flux)

    # ------------------------------------------------------------------
    # Cumulative sum northward: merHeatTransLatZ[:, iBin]
    # iBin=0 is the southern transect passage.
    # ------------------------------------------------------------------
    mhtLatZ = np.zeros((nVertLevels, nLatBins + 1), dtype=np.float64)
    mhtLatZ[:, 0] = transect_flux
    # Vectorized northward cumsum of the per-bin accumulated divergence
    mhtLatZ[:, 1:] = mhtLatZ[:, 0:1] + np.cumsum(sumMHT, axis=1)

    # Scale to PW
    mhtLatZ *= _RHO_CP * _W_TO_PW

    # Depth-integrate
    mhtLat = np.sum(mhtLatZ, axis=0)    # (nBins+1,)

    return mhtLatZ, mhtLat
