"""GCFit's visibility container, independent of ehtim and pyuvdata at runtime.

``load_uvfits(path)`` uses pyuvdata; ``backend='ehtim'`` selects the legacy
reader. Both imports are lazy. ``Observation.from_ehtim(obs)`` copies existing
Obsdata tables without constructing or retaining an ehtim object.

Times are UTC hours relative to integer MJD, UV coordinates are wavelengths in
FITS/ehtim convention, visibilities are Stokes I/Q/U/V in Jy, and sigmas describe
one real/imaginary component. Missing polarized measurements are NaN, not zero.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np


VISIBILITY_DTYPE = np.dtype(
    [('time', 'f8'), ('tint', 'f8'), ('t1', 'U32'), ('t2', 'U32'),
     ('tau1', 'f8'), ('tau2', 'f8'), ('u', 'f8'), ('v', 'f8'), ('w', 'f8')] +
    [(name, 'c16') for name in ('vis', 'qvis', 'uvis', 'vvis')] +
    [(name, 'f8') for name in ('sigma', 'qsigma', 'usigma', 'vsigma')])
STATION_DTYPE = np.dtype(
    [('site', 'U32')] + [(name, 'f8') for name in ('x', 'y', 'z', 'sefdr', 'sefdl')] +
    [('dr', 'c16'), ('dl', 'c16')] +
    [(name, 'f8') for name in ('fr_par', 'fr_elev', 'fr_off')])


def _stokes_from_correlations(values, variances, basis, allow_singlepol):
    """Convert channel-averaged receptor correlations to Stokes and variances."""
    a, b, c, d = (values[key] for key in basis)
    va, vb, vc, vd = (variances[key] for key in basis)
    intensity, ivar = (a+b)/2, (va+vb)/4
    if allow_singlepol:
        only_a, only_b = np.isfinite(a) & ~np.isfinite(b), np.isfinite(b) & ~np.isfinite(a)
        intensity = np.where(only_a, a, np.where(only_b, b, intensity))
        ivar = np.where(only_a, va, np.where(only_b, vb, ivar))
    if basis[0] == -1:  # RR, LL, RL, LR
        return (intensity, (c+d)/2, (c-d)/(2j), (a-b)/2), (ivar, (vc+vd)/4, (vc+vd)/4, (va+vb)/4)
    # XX, YY, XY, YX, in the input feed frame (no parallactic-angle correction).
    return (intensity, (a-b)/2, (c+d)/2, (c-d)/(2j)), (ivar, (va+vb)/4, (vc+vd)/4, (vc+vd)/4)


class Observation:
    """Visibility/station tables and metadata consumed by ModelLikelihood.

    Tables are copied by default. Station order is significant for minimal
    closure sets, so existing observations preserve their order exactly.
    This is the GCFit observation interface, not an implementation of ehtim's
    imaging, calibration, plotting or precomputed closure-table API.
    """

    def __init__(self, data, tarr=None, *, source='', ra=0., dec=0., rf=0., bw=0.,
                 mjd=0, timetype='UTC', scans=None, copy=True, **metadata):
        data = np.asarray(data)
        required = {'time', 't1', 't2', 'u', 'v', 'vis', 'sigma'}
        if data.ndim != 1 or not required <= set(data.dtype.names or ()):
            raise ValueError(f'data must be a one-dimensional structured table with {sorted(required)}')
        self.data = data.copy() if copy else data
        if tarr is None:
            sites = np.unique(np.r_[data['t1'], data['t2']])
            tarr = np.zeros(len(sites), dtype=STATION_DTYPE)
            tarr['site'] = sites
        self.tarr = np.array(tarr, copy=copy)
        if self.tarr.ndim != 1 or 'site' not in (self.tarr.dtype.names or ()):
            raise ValueError('tarr must be a one-dimensional structured station table with site names')
        self.tkey = {str(site): i for i, site in enumerate(self.tarr['site'])}
        if len(self.tkey) != len(self.tarr):
            raise ValueError('Station names must be unique.')
        if not set(np.r_[data['t1'], data['t2']]) <= self.tkey.keys():
            raise ValueError('Visibility stations must all appear in tarr.')
        self.source, self.ra, self.dec = source, ra, dec
        self.rf, self.bw, self.mjd = rf, bw, mjd
        self.timetype, self.polrep = timetype, 'stokes'
        self.scans = deepcopy(scans) if copy else scans
        self.metadata = metadata
        for key in ('ampcal', 'phasecal', 'opacitycal', 'dcal', 'frcal'):
            setattr(self, key, metadata.get(key, True))

    @property
    def tstart(self):
        return float(self.data['time'].min()) if len(self.data) else np.nan

    @property
    def tstop(self):
        return float(self.data['time'].max()) if len(self.data) else np.nan

    def copy(self):
        """Return an independent copy, including tables and metadata."""
        return deepcopy(self)

    def __len__(self):
        return len(self.data)

    @classmethod
    def from_ehtim(cls, obs, *, copy=True, allow_singlepol=True):
        """Convert an existing Stokes or circular Obsdata without importing ehtim."""
        data = np.asarray(obs.data)
        if 'vis' not in (data.dtype.names or ()) and 'rrvis' in (data.dtype.names or ()):
            converted = np.zeros(len(data), dtype=VISIBILITY_DTYPE)
            for key in converted.dtype.names:
                if key in data.dtype.names:
                    converted[key] = data[key]
            names = ('rr', 'll', 'rl', 'lr')
            values = {code: data[name+'vis'] for code, name in zip((-1,-2,-3,-4), names)}
            variances = {code: data[name+'sigma']**2 for code, name in zip((-1,-2,-3,-4), names)}
            stokes, variance = _stokes_from_correlations(values, variances, (-1,-2,-3,-4), allow_singlepol)
            for name, error, value, var in zip(('vis','qvis','uvis','vvis'),
                                              ('sigma','qsigma','usigma','vsigma'), stokes, variance):
                converted[name], converted[error] = value, np.sqrt(var)
            data = converted
        keys = ('source', 'ra', 'dec', 'rf', 'bw', 'mjd', 'timetype', 'scans',
                'ampcal', 'phasecal', 'opacitycal', 'dcal', 'frcal')
        return cls(data, obs.tarr, copy=copy,
                   **{key: getattr(obs, key) for key in keys if hasattr(obs, key)})

    @classmethod
    def from_uvdata(cls, uv, *, allow_singlepol=True, weights=None):
        """Convert a UVData read from UVFITS to a single-frequency observation.

        UVFITS weights carried in nsample_array are interpreted as inverse
        component variances. For UVData originating elsewhere nsample_array is
        generally a sample count: supply inverse-variance ``weights`` explicitly.
        Unflagged channels are coherently arithmetic-averaged per correlation,
        with variance sum(1/weight)/N**2, before Stokes conversion. UV coordinates
        use the mean selected frequency. Select channels in the reader for
        wideband data; this likelihood currently has a monochromatic sky model.
        """
        if str(uv.vis_units).strip().lower() != 'jy':
            raise ValueError('GCFit requires visibility units Jy; calibrate/convert the UVData first.')
        raw = np.asarray(uv.data_array)
        if raw.ndim != 3:
            raise ValueError('Use pyuvdata >= 3 with (baseline-time, frequency, polarization) arrays.')
        flags = np.asarray(uv.flag_array)
        weights = np.asarray(uv.nsample_array if weights is None else weights)
        if weights.shape != raw.shape or flags.shape != raw.shape:
            raise ValueError('Visibility, flag and inverse-variance arrays must have matching shapes.')
        # UVData uses the opposite baseline Fourier convention to UVFITS/ehtim.
        raw = raw.conj().astype(np.complex128)
        valid = ~flags & np.isfinite(raw) & (weights > 0) & ~np.isnan(weights)
        counts = valid.sum(axis=1)
        average = np.full(counts.shape, np.nan+1j*np.nan, dtype=complex)
        variance = np.full(counts.shape, np.nan)
        np.divide(np.where(valid, raw, 0).sum(axis=1), counts, out=average, where=counts > 0)
        channel_var = np.zeros(raw.shape)
        np.divide(1., weights, out=channel_var, where=valid)
        np.divide(channel_var.sum(axis=1), counts**2, out=variance, where=counts > 0)
        codes = np.asarray(uv.polarization_array)
        values, variances = {}, {}
        for code in (1,2,3,4,-1,-2,-3,-4,-5,-6,-7,-8):
            index = np.flatnonzero(codes == code)
            values[code] = average[:, index[0]] if len(index) else np.full(len(raw), np.nan+1j*np.nan)
            variances[code] = variance[:, index[0]] if len(index) else np.full(len(raw), np.nan)
        if 1 in codes:
            stokes, variances_out = [values[k] for k in (1,2,3,4)], [variances[k] for k in (1,2,3,4)]
        elif any(code in codes for code in (-1,-2)):
            stokes, variances_out = _stokes_from_correlations(values, variances, (-1,-2,-3,-4), allow_singlepol)
        elif any(code in codes for code in (-5,-6)):
            raise ValueError('Linear-feed UVData needs feed/parallactic-angle calibration before sky-Stokes conversion.')
        else:
            raise ValueError('No Stokes I or parallel-hand circular correlations available.')
        catalog = uv.phase_center_catalog
        center_ids = np.unique(uv.phase_center_id_array)
        if len(center_ids) != 1 or catalog[center_ids[0]]['cat_type'] != 'sidereal':
            raise ValueError('Select one sidereal phase center before loading into GCFit.')
        center = catalog[center_ids[0]]
        telescope = uv.telescope
        tarr = np.zeros(len(telescope.antenna_numbers), dtype=STATION_DTYPE)
        tarr['site'] = telescope.antenna_names
        location = np.array([part.to_value('m') for part in telescope.location.geocentric])
        xyz = np.asarray(telescope.antenna_positions) + location
        for i, name in enumerate(('x','y','z')):
            tarr[name] = xyz[:, i]
        sites = dict(zip(telescope.antenna_numbers, tarr['site']))
        jd = np.asarray(uv.time_array, dtype=float)
        mjd = int(np.floor(jd.min()-2400000.5))
        frequencies = np.asarray(uv.freq_array)
        rf = float(frequencies.mean())
        data = np.zeros(len(raw), dtype=VISIBILITY_DTYPE)
        data['time'] = (jd-2400000.5-mjd)*24
        data['tint'] = uv.integration_time
        data['t1'] = [sites[number] for number in uv.ant_1_array]
        data['t2'] = [sites[number] for number in uv.ant_2_array]
        for i, name in enumerate(('u','v','w')):
            data[name] = -np.asarray(uv.uvw_array)[:,i]*rf/299792458.
        for name, error, value, var in zip(('vis','qvis','uvis','vvis'),
                                          ('sigma','qsigma','usigma','vsigma'), stokes, variances_out):
            data[name], data[error] = value, np.sqrt(var)
        keep = (data['t1'] != data['t2']) & np.isfinite(data['vis']) & np.isfinite(data['sigma'])
        obs = cls(data[keep], tarr, source=center['cat_name'], rf=rf,
                  bw=float(np.abs(uv.channel_width).sum()), mjd=mjd,
                  ra=float(center['cat_lon'])*12/np.pi, dec=float(center['cat_lat'])*180/np.pi,
                  loader='pyuvdata', history=uv.history)
        obs._canonicalize_baselines()
        return obs

    def _canonicalize_baselines(self):
        """Orient baselines by station order and sort like the legacy reader."""
        data = self.data
        reverse = np.array([self.tkey[b] < self.tkey[a] for a,b in zip(data['t1'], data['t2'])], dtype=bool)
        for a,b in (('t1','t2'), ('tau1','tau2')):
            data[a][reverse], data[b][reverse] = data[b][reverse].copy(), data[a][reverse].copy()
        for key in ('u','v','w'):
            data[key][reverse] *= -1
        for key in ('vis','qvis','uvis','vvis'):
            data[key][reverse] = data[key][reverse].conj()
        # Remove duplicate/conjugate baseline records as the legacy reader does.
        _, first = np.unique(data[['time','t1','t2']], return_index=True)
        data = data[np.sort(first)]
        self.data = data[np.argsort(data, order=['time','t1'])]

    @classmethod
    def load_uvfits(cls, filename, *, backend='pyuvdata', allow_singlepol=True, **reader_kwargs):
        """Load UVFITS with either optional reader, importing it only on demand.

        Reader-specific keywords (e.g. freq_chans for pyuvdata, channel/IF for
        ehtim) pass through unchanged. No automatic fallback changes readers.
        """
        if backend == 'ehtim':
            import ehtim as eh
            return cls.from_ehtim(eh.obsdata.load_uvfits(
                str(filename), allow_singlepol=allow_singlepol, **reader_kwargs))
        if backend != 'pyuvdata':
            raise ValueError("backend must be 'pyuvdata' or 'ehtim'")
        from pyuvdata import UVData
        uv = UVData()
        uv.read_uvfits(str(filename), **reader_kwargs)
        obs = cls.from_uvdata(uv, allow_singlepol=allow_singlepol)
        # pyuvdata does not expose EHT-specific antenna SEFD columns. Preserve
        # those independently of the visibility reader to match closure ordering.
        from astropy.io import fits
        with fits.open(filename) as hdus:
            if 'AIPS NX' in hdus:
                scans = hdus['AIPS NX'].data
                obs.scans = np.column_stack((scans['TIME']-scans['TIME INTERVAL']/2,
                                             scans['TIME']+scans['TIME INTERVAL']/2))*24
            if 'AIPS AN' in hdus:
                antennas = hdus['AIPS AN'].data
                if 'SEFD' in antennas.names:
                    sefd = dict(zip(np.char.strip(antennas['ANNAME'].astype(str)), antennas['SEFD']))
                    for name in ('sefdr','sefdl'):
                        obs.tarr[name] = [sefd.get(site, 0.) for site in obs.tarr['site']]
                    order = np.argsort(np.hypot(obs.tarr['sefdr'], obs.tarr['sefdl']), kind='stable')
                    obs.tarr = obs.tarr[order]
                    obs.tkey = {site: i for i,site in enumerate(obs.tarr['site'])}
                    obs._canonicalize_baselines()
        return obs


def as_observation(obs):
    """Normalize the likelihood boundary; existing GCFit observations retain identity."""
    if obs is None or isinstance(obs, Observation):
        return obs
    if hasattr(obs, 'data') and hasattr(obs, 'tarr'):
        return Observation.from_ehtim(obs)
    raise TypeError('obs must be an Observation or an observation with data and tarr tables.')


def load_uvfits(filename, *, backend='pyuvdata', **kwargs):
    """Convenience wrapper returning Observation; see Observation.load_uvfits."""
    return Observation.load_uvfits(Path(filename), backend=backend, **kwargs)
