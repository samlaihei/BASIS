from BASIS.models import base
from BASIS.modules import utils, vis
from BASIS.modules.dataTerms import DataTerms

from collections.abc import Mapping

import bilby
import numpy as np
import torch


class ModelLikelihood(DataTerms, bilby.Likelihood):
    def __init__(self, obs, model_names=None, imgdim=128, fov=225, count='min',  dterms={'vis':100},
                 static_noise_floor=0, noise_frac=0, noise_factor=1, avg_time=0, scan_avg=False, uvdist_sections=None,
                 use_cov=False, cov_samples=1000):
        """Initialize the ModelLikelihood class.

        Parameters
        ----------
        obs : Observation or ehtim.obsdata.Obsdata
            Visibility data; legacy ehtim observations are converted to Observation.
        model_names : list of str, optional
            The names of the models to use (default is None).
        imgdim : int, optional
            The image dimension (default is 128).
        fov : float, optional
            The field of view in microarcseconds (default is 225).
        count : str, optional
            'min' to use minimum count of triangles, 'max' to use maximum (default is 'min').
        static_noise_floor : float, optional
            The static noise floor to be added in quadrature (default is 0).
        noise_frac : float, optional
            The fraction of additional noise to be added (default is 0).
        noise_factor : float, optional
            The factor to scale the noise (default is 1).
        dterms : dict, optional
            The data terms to include in the likelihood and their weighting (default is visibility data).
        use_cov : bool, optional
            Use covariance likelihoods for each data term (default is False).
            Visibilities use analytical diagonal covariance; other terms use MC.
            Covariances are separate per term, without cross-term correlations.
        cov_samples : int, optional
            Minimum MC draws (default 1000); at least five per real feature are
            used. Covariance is cached after averaging, filtering and augmentation.
        """

        super().__init__(obs, count=count, static_noise_floor=static_noise_floor,
                         noise_frac=noise_frac, noise_factor=noise_factor,
                         avg_time=avg_time, scan_avg=scan_avg, uvdist_sections=uvdist_sections,
                         use_cov=use_cov, cov_samples=cov_samples)
        self.model_names = model_names
        self.imgdim = imgdim
        self.fov = fov
        self.dterms = dterms

        if self.model_names is not None:
            self.model = base.BaseModel(model_list=self.model_names, dim=self.imgdim, fov=self.fov)
            self.configure_closure_model()
            self.params = self.model.params

    def clear_cached_data(self):
        super().clear_cached_data()
        self._uv_plan_cache = {}
        self._gaussian_norm_cache = {}

    def _sample_vis_batched(self, model, uv_group, ttype='analytical'):
        """Sample distinct UV coordinates once, then restore each baseline track."""
        uv_group = np.asarray(uv_group)
        if uv_group.ndim != 3 or uv_group.shape[1] != 2:
            raise ValueError("Expected uv_group shape (n_baselines, 2, n_points).")

        n_baselines = uv_group.shape[0]
        n_points = uv_group.shape[2]
        if not hasattr(self, '_uv_plan_cache'):
            self._uv_plan_cache = {}
        key = id(uv_group)
        plan = self._uv_plan_cache.get(key)
        if plan is None or not np.array_equal(plan[0], uv_group):
            uv_stacked = uv_group.transpose(1, 0, 2).reshape(2, -1)
            unique_uv, inverse = np.unique(uv_stacked.T, axis=0, return_inverse=True)
            plan = (uv_group.copy(), unique_uv.T.copy(), inverse)
            # One plan per shape bounds memory for callers supplying fresh arrays.
            self._uv_plan_cache = {k: v for k, v in self._uv_plan_cache.items()
                                   if v[0].shape != uv_group.shape}
            self._uv_plan_cache[key] = plan

        vis_unique = model.sample_vis(plan[1], ttype=ttype)
        if utils.is_torch(vis_unique):
            inverse = torch.as_tensor(plan[2], device=vis_unique.device)
            vis_stacked = vis_unique[inverse]
        else:
            vis_stacked = np.asarray(vis_unique)[plan[2]]
        return [vis_stacked[i * n_points:(i + 1) * n_points] for i in range(n_baselines)]

    def _gaussian_loglike(self, data, model_data, sigma):
        if utils.is_torch(data) or utils.is_torch(model_data) or utils.is_torch(sigma):
            like = model_data if utils.is_torch(model_data) else data
            data_t = utils.to_torch(data, like=like, complex_ok=True)
            model_t = utils.to_torch(model_data, like=data_t, complex_ok=True)
            residual_t = data_t - model_t
            sigma_t = utils.to_torch(sigma, like=residual_t, complex_ok=False)
            return -0.5 * torch.sum(torch.abs(residual_t / sigma_t) ** 2 + torch.log(2 * torch.pi * sigma_t ** 2))
        sigma = np.asarray(sigma)
        if not hasattr(self, '_gaussian_norm_cache'):
            self._gaussian_norm_cache = {}
        key = (sigma.shape, sigma.dtype.str)
        cached = self._gaussian_norm_cache.get(key)
        if cached is None or not np.array_equal(cached[0], sigma):
            cached = (sigma.copy(), np.log(2 * np.pi * sigma**2))
            self._gaussian_norm_cache[key] = cached
        residual = data - model_data
        return -0.5 * np.sum(np.abs((residual / sigma)**2) + cached[1])

    def _covariance_loglike(self, data, model_data, logcovdet, invcov):
        if utils.is_torch(data) or utils.is_torch(model_data) or utils.is_torch(logcovdet) or utils.is_torch(invcov):
            like = model_data if utils.is_torch(model_data) else data
            data_t = utils.to_torch(data, like=like, complex_ok=True)
            model_t = utils.to_torch(model_data, like=data_t, complex_ok=True)
            residual_t = data_t - model_t
            logcovdet_t = utils.to_torch(logcovdet, like=residual_t, complex_ok=False)
            invcov_t = utils.to_torch(invcov, like=residual_t, complex_ok=False)
            x_t = torch.matmul(invcov_t, residual_t)
            chi2_t = torch.sum(residual_t.conj() * x_t).real
            return -0.5 * (chi2_t + logcovdet_t + data_t.numel() * np.log(2 * np.pi))
        residual = data - model_data
        x = np.matmul(invcov, residual)
        chi2 = np.vdot(residual, x).real
        return -0.5 * (chi2 + logcovdet + np.size(data) * np.log(2 * np.pi))

    def _gaussian_redchi2(self, data, model_data, sigma):
        if utils.is_torch(data) or utils.is_torch(model_data) or utils.is_torch(sigma):
            like = model_data if utils.is_torch(model_data) else data
            data_t = utils.to_torch(data, like=like, complex_ok=True)
            model_t = utils.to_torch(model_data, like=data_t, complex_ok=True)
            residual_t = data_t - model_t
            sigma_t = utils.to_torch(sigma, like=residual_t, complex_ok=False)
            return torch.sum(torch.abs(residual_t / sigma_t) ** 2)/len(data_t)
        residual = data - model_data
        return np.sum(np.abs(residual / sigma) ** 2)/len(data)

    def _covariance_redchi2(self, data, model_data, invcov):
        if utils.is_torch(data) or utils.is_torch(model_data) or utils.is_torch(invcov):
            like = model_data if utils.is_torch(model_data) else data
            data_t = utils.to_torch(data, like=like, complex_ok=True)
            model_t = utils.to_torch(model_data, like=data_t, complex_ok=True)
            residual_t = data_t - model_t
            invcov_t = utils.to_torch(invcov, like=residual_t, complex_ok=False)
            x_t = torch.matmul(invcov_t, residual_t)
            chi2_t = torch.sum(residual_t.conj() * x_t).real
            return chi2_t / len(data)
        residual = data - model_data
        x = np.matmul(invcov, residual)
        chi2 = np.vdot(residual, x).real
        return chi2 / len(data)

    def get_model(self, parameters):
        """Get the model instance based on the model name and parameters.

        Parameters
        ----------
        parameters : dict
            The model parameters.

        Returns
        -------
        model : object
            The model instance.
        """
        self.model.params = parameters
        return self.model

    def reduced_chi2(self, parameters, dtype='vis'):
        """Calculate the reduced chi-squared for the given parameters.

        Parameters
        ----------
        parameters : dict
            The model parameters.
        dtype : str, optional
            The data type to use for the reduced chi-squared calculation ('vis', 'visamp', 'bispec', 'cphase', 'camp', 'logcamp', 'ci'). Default is 'vis'.

        Returns
        -------
        redchi2 : float
            The reduced chi-squared.
        """
        data, sigma, model_data = self.sample_data(parameters, dtype=dtype)
        if self.use_cov:
            if dtype == 'cphase':
                residual = (utils.to_torch(data, like=model_data) - model_data
                            if utils.is_torch(model_data) else data - model_data)
                if utils.is_torch(residual):
                    residual = torch.atan2(torch.sin(residual), torch.cos(residual))
                else:
                    residual = np.angle(np.exp(1j * residual))
                return self._covariance_redchi2(residual, residual * 0, self.cached_noise['invcov_'+dtype])
            return self._covariance_redchi2(utils.real_features(data), utils.real_features(model_data),
                                           self.cached_noise['invcov_'+dtype])
        return self._gaussian_redchi2(data, model_data, sigma)

    def log_likelihood(self, parameters):
        """Calculate the total log-likelihood for the given parameters.

        Parameters
        ----------
        parameters : dict
            The model parameters.

        Returns
        -------
        lnlike : float
            The total log-likelihood.
        """
        lnlike = 0
        dterm_func = {'vis': self.log_likelihood_vis,
                      'visamp': self.log_likelihood_visamp,
                      'bispec': self.log_likelihood_bispec,
                      'cphase': self.log_likelihood_cphase,
                      'camp': self.log_likelihood_camp,
                      'logcamp': self.log_likelihood_logcamp,
                      'ci': self.log_likelihood_ci}

        for dterm, weight in self.dterms.items():
            add_lnlike = 0
            loglike_func = dterm_func.get(dterm, None)
            if loglike_func is not None:
                add_lnlike = loglike_func(parameters)

            add_lnlike *= weight/100
            lnlike += add_lnlike
        return lnlike

    def log_likelihood_batch(self, parameters):
        """Return differentiable log likelihoods for a sequence of parameter maps.

        Model evaluation and observable construction are vectorized. No gradient
        detaching or NumPy conversion is performed. Output shape is ``(batch,)``.
        """
        terms = [term for term, weight in self.dterms.items() if weight != 0]
        data, sigma, predicted = self.sample_data_batch(parameters=parameters, dtypes=terms)
        total = None
        for term in terms:
            model = predicted[term]
            observed = utils.to_torch(data[term], like=model, complex_ok=True)
            error = utils.to_torch(sigma[term], like=model)
            residual = observed - model
            if self.use_cov:
                if term == 'cphase':
                    residual = torch.atan2(torch.sin(residual), torch.cos(residual))
                elif residual.is_complex():
                    residual = torch.cat((residual.real, residual.imag), dim=-1)
                inverse = utils.to_torch(self.cached_noise['invcov_'+term], like=residual)
                logdet = utils.to_torch(self.cached_noise['logcovdet_'+term], like=residual)
                chi2 = torch.einsum('bi,ij,bj->b', residual, inverse, residual)
                value = -0.5 * (chi2 + logdet + residual.shape[-1]*np.log(2*np.pi))
            else:
                chi2 = ((1-torch.cos(residual))/error**2 if term == 'cphase'
                        else torch.abs(residual/error)**2)
                value = -0.5*(chi2 + torch.log(2*torch.pi*error**2)).sum(dim=-1)
            value = value * (self.dterms[term]/100)
            total = value if total is None else total + value
        return total

    def sample_data(self, parameters=None, dtype='vis', ttype=None, min_sep_time=0,
                    avg_time=None, scan_avg=None, uvdist_sections=None, *, image=None, fov=None):
        """Sample one data term from model parameters or a raster image.

        Parameters
        ----------
        parameters : dict
            The model parameters. Supply either parameters or image for a prediction.
        dtype : str, optional
            The data type to sample ('vis', 'visamp', 'bispec', 'cphase', 'camp', 'logcamp', 'ci'). Default is 'vis'.
        ttype : str, optional
            Visibility sampling method. Defaults to 'analytical' for parameters
            and 'dft' for images.
        min_sep_time : float, optional
            The minimum separation time in seconds between repeated triangles or quadrangles (default is 0).
        avg_time : float, optional
            The averaging time in seconds for the data. Default is 0 (no averaging).
        scan_avg : bool, optional
            Whether to perform scan averaging. Default is False.
        avg_time : float, optional
            The averaging time in seconds for the data. Default is self.avg_time.
        scan_avg : bool, optional
            Whether to perform scan averaging. Default is self.scan_avg.
        uvdist_sections : list of float, optional
            The sections of the uvdist to consider. Default is self.uvdist_sections.
        image : array-like, optional
            A real image of shape (self.imgdim, self.imgdim) in Jy per pixel.
        fov : float, optional
            Image field of view in microarcseconds. Defaults to self.fov.

        Returns
        -------
        data : np.ndarray
            The observed data.
        sigma : np.ndarray
            The noise standard deviation.
        model_data : np.ndarray
            The model data.
        """
        if image is not None:
            if parameters is not None:
                raise ValueError("Supply either parameters or image.")
            observed, sigma, predicted = self.sample_data_batch(
                images=[image], dtypes=dtype, ttype=ttype, fov=fov,
                min_sep_time=min_sep_time, avg_time=avg_time, scan_avg=scan_avg,
                uvdist_sections=uvdist_sections)
            return observed[dtype], sigma[dtype], predicted[dtype][0]
        if fov is not None:
            raise ValueError("fov is only available with image.")
        if ttype is None:
            ttype = 'analytical'
        observed, sigma = self.get_term(dtype, min_sep_time, avg_time, scan_avg, uvdist_sections)
        prediction = None
        if parameters is not None:
            sections = self.uvdist_sections if uvdist_sections is None else uvdist_sections
            prediction = self._predict_term(self.get_model(parameters), dtype, ttype, sections)
        return observed, sigma, prediction

    def _predict_term(self, model, dtype, ttype, uvdist_sections):
        """Sample a model on the tracks prepared by get_term."""
        uv = self._ci_raw_uv if dtype == 'ci' else self.uv[dtype]
        sampled = ([model.sample_vis(uv, ttype=ttype)] if uv.ndim == 2
                   else self._sample_vis_batched(model, uv, ttype=ttype))
        return self._sampled_data_term(dtype, sampled, uvdist_sections)

    def sample_data_batch(self, parameters=None, images=None, dtypes=None, ttype=None,
                          fov=None, min_sep_time=0, avg_time=None, scan_avg=None,
                          uvdist_sections=None):
        """Sample selected data terms for a list of parameter mappings or images.

        Supply exactly one of `parameters` (one mapping per model) or `images`
        (an array or sequence with shape `(batch, self.imgdim, self.imgdim)`).
        Image values are in Jy per pixel, with the same orientation as
        `BaseModel.sky_map()`. Image sampling uses the DFT and a common field of
        view in microarcseconds, defaulting to `self.fov`.

        `dtypes` is a term name or iterable of names. It defaults to the terms
        in `self.dterms`. Parameter sampling defaults to the analytical model.
        Use `ttype='dft'` to render the models and Fourier-transform them as a
        batch. Analytical components use torch.vmap over parameter sets on the
        shared UV coordinates; data terms and reductions retain the batch axis.

        Returns `(observed, sigma, predicted)`, three dictionaries keyed by term.
        The predictions are tensors of shape `(batch, n_features)` in input
        order. CI features pack real values followed by imaginary values.
        Averaging, time separation and UV cuts match `sample_data`.
        """
        if (parameters is None) == (images is None):
            raise ValueError("Supply exactly one of parameters or images.")
        if dtypes is None:
            dtypes = self.dterms
        dtypes = tuple(dict.fromkeys([dtypes] if isinstance(dtypes, str) else dtypes))
        supported = self.supported_terms
        if not dtypes or any(dtype not in supported for dtype in dtypes):
            raise ValueError(f"Select at least one data term from {supported}.")

        if ttype is None:
            ttype = 'analytical' if images is None else 'dft'
        if ttype.lower() not in ('analytical', 'analytic', 'direct', 'dft'):
            raise ValueError("ttype must be 'analytical' or 'dft'.")
        use_dft = ttype.lower() in ('direct', 'dft')
        if images is not None:
            if not use_dft:
                raise ValueError("Image sampling requires ttype='dft'.")
            fov = float(self.fov if fov is None else fov)
            if not np.isfinite(fov) or fov <= 0:
                raise ValueError("fov must be positive and finite.")
            if isinstance(images, (list, tuple)) and any(torch.is_tensor(image) for image in images):
                images = torch.stack([torch.as_tensor(image) for image in images])
            else:
                images = torch.as_tensor(np.asarray(images) if not torch.is_tensor(images) else images)
            if (images.ndim != 3 or images.shape[0] == 0
                    or images.shape[1:] != (self.imgdim, self.imgdim) or images.is_complex()):
                raise ValueError(f"images must be real with shape (batch, {self.imgdim}, {self.imgdim}).")
        else:
            if fov is not None:
                raise ValueError("fov is only available with images.")
            if not hasattr(self, 'model'):
                raise ValueError("Parameter sampling requires model_names.")
            parameters = tuple(parameters)
            if not parameters or any(not isinstance(row, Mapping) for row in parameters):
                raise ValueError("parameters must be a nonempty sequence of parameter mappings.")

        observed, sigma, tracks = {}, {}, {}
        for dtype in dtypes:
            observed[dtype], sigma[dtype] = self.get_term(
                dtype=dtype, min_sep_time=min_sep_time, avg_time=avg_time,
                scan_avg=scan_avg, uvdist_sections=uvdist_sections)
            uv = self._ci_raw_uv if dtype == 'ci' else self.uv[dtype]
            tracks[dtype] = uv[None, ...] if uv.ndim == 2 else uv

        stacked_uv = np.concatenate([uv.transpose(0, 2, 1).reshape(-1, 2)
                                     for uv in tracks.values()])
        unique_uv, inverse = np.unique(stacked_uv, axis=0, return_inverse=True)
        if parameters is not None:
            if use_dft:
                # Raster renderers have image-specific normalization/blur paths.
                previous = self.model.params
                try:
                    images = torch.stack([torch.as_tensor(self.get_model(row).sky_map())
                                          for row in parameters])
                    fov = self.fov
                finally:
                    self.model.params = previous
            else:
                sampled = self.model.sample_vis_batch(unique_uv.T, parameters)

        if use_dft:
            # Bound the size of the Fourier basis independently of the UV coverage.
            block_size = max(1, 2**20 // (self.imgdim * self.imgdim))
            if len(unique_uv):
                sampled = torch.cat([vis.DFT(images, unique_uv[start:start + block_size],
                                             xfov=fov, yfov=fov)
                                     for start in range(0, len(unique_uv), block_size)], dim=-1)
            else:
                sampled = vis.DFT(images, unique_uv, xfov=fov, yfov=fov)

        sections = self.uvdist_sections if uvdist_sections is None else uvdist_sections
        predicted = {}
        start = 0
        for dtype, uv in tracks.items():
            n_baselines, _, n_points = uv.shape
            stop = start + n_baselines * n_points
            indices = torch.as_tensor(inverse[start:stop], device=sampled.device)
            baselines = sampled.index_select(-1, indices).reshape(sampled.shape[0], n_baselines, n_points)
            predicted[dtype] = self._sampled_data_term(
                dtype, baselines.unbind(dim=1), sections)
            start = stop
        return observed, sigma, predicted

    def _term_covariance(self, dtype, logcovdet, invcov):
        if self.use_cov:
            return (self.cached_noise['logcovdet_'+dtype],
                    self.cached_noise['invcov_'+dtype])
        return logcovdet, invcov

    def _covariance_term_loglike(self, dtype, data, model_data, logcovdet, invcov):
        if dtype == 'cphase':
            if utils.is_torch(model_data):
                residual = utils.to_torch(data, like=model_data) - model_data
                residual = torch.atan2(torch.sin(residual), torch.cos(residual))
            else:
                residual = np.angle(np.exp(1j * (data - model_data)))
            return self._covariance_loglike(residual, residual * 0, logcovdet, invcov)
        return self._covariance_loglike(utils.real_features(data),
                                       utils.real_features(model_data), logcovdet, invcov)

    def _log_likelihood_dtype(self, parameters, dtype, logcovdet=None, invcov=None):
        """Evaluate one term, sampling before retrieving cached covariance.

        Explicit logcovdet/invcov are used when use_cov is False. Complex
        covariance features and phase wrapping are handled by the covariance
        helper; the diagonal closure-phase path keeps its cosine residual.
        """
        data, sigma, model_data = self.sample_data(parameters, dtype=dtype, ttype='analytical')
        logcovdet, invcov = self._term_covariance(dtype, logcovdet, invcov)
        if dtype != 'cphase':
            if logcovdet is not None and invcov is not None:
                return self._covariance_term_loglike(dtype, data, model_data, logcovdet, invcov)
            return self._gaussian_loglike(data, model_data, sigma)
        if utils.is_torch(model_data):
            data_t = utils.to_torch(data, like=model_data)
            sigma_t = utils.to_torch(sigma, like=model_data)
            residual = 1 - torch.cos(data_t - model_data)
            if logcovdet is not None and invcov is not None:
                return self._covariance_term_loglike('cphase', data_t, model_data, logcovdet, invcov)
            return -0.5 * torch.sum(residual / sigma_t ** 2 + torch.log(2 * torch.pi * sigma_t ** 2))
        residual = 1 - np.cos(data - model_data)
        if logcovdet is not None and invcov is not None:
            return self._covariance_term_loglike('cphase', data, model_data, logcovdet, invcov)
        return -0.5 * np.sum(residual / sigma ** 2 + np.log(2 * np.pi * sigma ** 2))

    def log_likelihood_vis(self, parameters, logcovdet=None, invcov=None):
        """Evaluate the visibility likelihood; see _log_likelihood_dtype."""
        return self._log_likelihood_dtype(parameters, 'vis', logcovdet, invcov)

    def log_likelihood_visamp(self, parameters, logcovdet=None, invcov=None):
        """Evaluate the visibility amplitude likelihood; see _log_likelihood_dtype."""
        return self._log_likelihood_dtype(parameters, 'visamp', logcovdet, invcov)

    def log_likelihood_bispec(self, parameters, logcovdet=None, invcov=None):
        """Evaluate the bispectrum likelihood; see _log_likelihood_dtype."""
        return self._log_likelihood_dtype(parameters, 'bispec', logcovdet, invcov)

    def log_likelihood_cphase(self, parameters, logcovdet=None, invcov=None):
        """Evaluate the closure phase likelihood; see _log_likelihood_dtype."""
        return self._log_likelihood_dtype(parameters, 'cphase', logcovdet, invcov)

    def log_likelihood_camp(self, parameters, logcovdet=None, invcov=None):
        """Evaluate the closure amplitude likelihood; see _log_likelihood_dtype."""
        return self._log_likelihood_dtype(parameters, 'camp', logcovdet, invcov)

    def log_likelihood_logcamp(self, parameters, logcovdet=None, invcov=None):
        """Evaluate the log closure amplitude likelihood; see _log_likelihood_dtype."""
        return self._log_likelihood_dtype(parameters, 'logcamp', logcovdet, invcov)

    def log_likelihood_ci(self, parameters, logcovdet=None, invcov=None):
        """Evaluate the closure invariant likelihood; see _log_likelihood_dtype."""
        return self._log_likelihood_dtype(parameters, 'ci', logcovdet, invcov)

    def plot_all(self, parameters=None, save_path=None, avg_time=None, scan_avg=None,
                 fig=None, axs=None, color='b'):
        """Overlay predictions on the observation plots when parameters are supplied."""
        overlay = None
        if parameters is not None:
            model = self.get_model(parameters)

            def overlay(dtype):
                return self._predict_term(model, dtype, 'analytical', None)

        return super().plot_all(save_path, avg_time, scan_avg, fig, axs, color, overlay=overlay)

    def sample_all(self, parameters=None, ttype='analytical',
                   avg_time=None, scan_avg=None):
        """Sample the model data for all data types.

        Parameters
        ----------
        parameters : dict
            The model parameters.
        ttype : str, optional
            The type of sampling ('analytical' or 'dft'). Default is 'analytical'.
        avg_time : float, optional
            The averaging time in seconds for the data. Default is self.avg_time.
        scan_avg : bool, optional
            Whether to perform scan averaging. Default is self.scan_avg.

        Returns
        -------
        all_data : dict
            A dictionary containing the sampled data for each data type.
        all_sigma : dict
            A dictionary containing the sampled sigma for each data type.
        all_model_data : dict
            A dictionary containing the sampled model data for each data type.
        """
        all_data, all_sigma, all_model_data = {}, {}, {}
        dtypes = self.supported_terms
        for dtype in dtypes:
            data, sigma, model_data = self.sample_data(parameters, dtype=dtype, ttype=ttype, avg_time=avg_time, scan_avg=scan_avg)
            all_data[dtype] = data
            all_sigma[dtype] = sigma
            all_model_data[dtype] = model_data
        return all_data, all_sigma, all_model_data

    def configure_closure_model(self, brightest_value=10, minimum=0.001, maximum=100):
        """Remove closure-only flux/position freedoms and widen relative flux bounds.

        Component zero sets the flux scale and position origin. For identical
        model types, use BaseModel's brightest-component convention as well.
        """
        if not np.isfinite(brightest_value) or brightest_value <= 0:
            raise ValueError('brightest_value must be finite and positive.')
        model = self.model
        active_terms = {term for term, weight in self.dterms.items() if weight != 0}
        if not active_terms or active_terms & {'vis', 'visamp', 'bispec'}:
            return
        if not 0 < minimum < maximum:
            raise ValueError('Closure intensity bounds must satisfy 0 < minimum < maximum.')

        before = {key: (model.params[key], model.param_fixed[key], model.param_limits[key])
                  for key in model.params}
        if len(set(model.model_list)) == 1:
            model.center_and_fix_brightest(brightest_value=brightest_value)
        if '0_I0' in model.params:
            model.params['0_I0'] = brightest_value
            model.param_fixed['0_I0'] = True
            model.param_limits['0_I0'] = (brightest_value, brightest_value)
        for key in ('0_xoff', '0_yoff'):
            if key in model.params:
                model.params[key] = 0
                model.param_fixed[key] = True
        for key in model.params:
            component, name = key.split('_', 1)
            if component != '0' and name == 'I0' and not model.param_fixed[key]:
                low, high = model.param_limits[key]
                model.param_limits[key] = (min(low, minimum), max(high, maximum))
            after = (model.params[key], model.param_fixed[key], model.param_limits[key])
            if before[key] != after:
                print(f'Closure-only setup: {key}: value, fixed, limits '
                      f'{before[key]} -> {after}')
