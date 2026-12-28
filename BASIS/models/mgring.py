from __future__ import division
from __future__ import print_function

from builtins import object
import numpy as np
import torch
from BASIS.models.mring import _ring_image
import BASIS.modules.vis as vis
import BASIS.modules.utils as utils


MODEL_PARAMS = {
    'I0': {"value": 1, "limits": (0.05, 10), "fixed": False}, # Total flux density (Jy)
    "Rp": {"value": 24, "limits": (10, 40), "fixed": False}, # Outer radius (uas)
    "phi": {"value": 180*np.pi/180, "limits": (0, 2*np.pi), "fixed": False}, # Orientation angle (0-2pi radians)
    'mrblur_sigma': {"value": 6, "limits": (2, 15), "fixed": False}, # m-ring Gaussian blur sigma (uas)
    'mrcoeff1': {"value": 0.5, "limits": (0, 0.5), "fixed": False}, # m-ring coefficient 1 (0-0.5)
    'mrcoeff1_phase': {"value": 0, "limits": (-np.pi, np.pi), "fixed": True}, # phase of m-ring coefficient 1 (radians)
    'mrcoeff2': {"value": 0.25, "limits": (0, 0.5), "fixed": False}, # m-ring coefficient 2 (0-0.5)
    'mrcoeff2_phase': {"value": 0.6, "limits": (-np.pi, np.pi), "fixed": False}, # phase of m-ring coefficient 2 (radians)
    'mrcoeff3': {"value": 0.1, "limits": (0, 0.5), "fixed": False}, # m-ring coefficient 3 (0-0.5)
    'mrcoeff3_phase': {"value": 0.5, "limits": (-np.pi, np.pi), "fixed": False}, # phase of m-ring coefficient 3 (radians)
    'mrcoeff4': {"value": 0.2, "limits": (0, 0.5), "fixed": False}, # m-ring coefficient 4 (0-0.5)
    'mrcoeff4_phase': {"value": 0.4, "limits": (-np.pi, np.pi), "fixed": False}, # phase of m-ring coefficient 4 (radians)
    'mrcoeff5': {"value": 0.05, "limits": (0, 0.5), "fixed": False}, # m-ring coefficient 5 (0-0.5)
    'mrcoeff5_phase': {"value": 0.2, "limits": (-np.pi, np.pi), "fixed": False}, # phase of m-ring coefficient 5 (radians)
    # things get a little weird with more coefficients, so we cap off at 5 coeffs
    "concGaussFlux": {"value": 0.6, "limits": (0, 0.99), "fixed": False}, # Fraction of flux in a central Gaussian (default is 0)
    "concGaussSigma": {"value": 50, "limits": (5, 100), "fixed": False}, # Sigma of the central Gaussian (default is 1)
    'stretchx': {"value": 1, "limits": (0.5, 2), "fixed": True}, # Stretch term for the x-axis (default is 1)
    'stretchy': {"value": 1, "limits": (0.5, 2), "fixed": True} # Stretch term for the y-axis (default is 1)
}

def _bessel_jn(n, x):
    """Compute J_n(x) for small non-negative integer n using recurrence."""
    if n == 0:
        return torch.special.bessel_j0(x)
    if n == 1:
        return torch.special.bessel_j1(x)

    j_nm1 = torch.special.bessel_j0(x)
    j_n = torch.special.bessel_j1(x)
    safe_x = torch.where(x == 0, torch.ones_like(x), x)
    for k in range(1, n):
        j_np1 = (2.0 * k / safe_x) * j_n - j_nm1
        if (k + 1) % 2 == 1:
            j_np1 = torch.where(x == 0, torch.zeros_like(j_np1), j_np1)
        j_nm1, j_n = j_n, j_np1
    return j_n


class mgring(object):
    """Class for generating mG-ring models."""

    def __init__(self, I0=1, Rp=40, phi=0,
                 dim=128, fov=225,
                 mrblur_sigma=5,
                 concGaussFlux=0, concGaussSigma=50,
                 stretchx=1, stretchy=1,
                 **kwargs):
        """Creates an m-ring model.

        Args:
            I0 (float) : Total flux (Jy)
            Rp (float) : Ring radius (in uas)
            phi (float) : Position angle (0-pi radians)
            dim (int) : Dimensions of the image along an axis (square image)
            fov (int) : Field of view (in uas)
            mrblur_sigma (float) : m-ring Gaussian blur sigma (in uas)
            stretchx (float) : Stretch term for the x-axis (default is 1)
            stretchy (float) : Stretch term for the y-axis (default is 1)
            mrcoeff1-n (float) : m-ring coefficient magnitudes
            mrcoeff1_phase-n (float) : m-ring coefficient phases (radians)
        Return:
            m-ring model with parameters
        """
        self.MODEL_PARAMS = MODEL_PARAMS
        self.I0 = I0
        self.Rp = Rp
        self.d = Rp * 2
        self.phi = phi
        self.dim = dim
        self.fov = fov
        self.mrblur_sigma = mrblur_sigma
        self.mrblur_fwhm = 2.355 * self.mrblur_sigma
        self.stretchx = stretchx
        self.stretchy = stretchy
        coeff_indices = [
            int(key[len('mrcoeff'):])
            for key in kwargs
            if key.startswith('mrcoeff') and key[len('mrcoeff'):].isdigit()
        ]
        n_coeffs = max(coeff_indices, default=0)
        self.coeff_magnitudes = [kwargs.get(f'mrcoeff{i+1}', 0) for i in range(n_coeffs)]
        self.coeff_phases = [kwargs.get(f'mrcoeff{i+1}_phase', 0) for i in range(n_coeffs)]

        if utils._any_tensor([*self.coeff_magnitudes, *self.coeff_phases]):
            ref = next(value for value in [*self.coeff_magnitudes, *self.coeff_phases]
                       if torch.is_tensor(value))
            magnitudes = torch.stack([
                torch.as_tensor(value, dtype=ref.dtype, device=ref.device)
                for value in self.coeff_magnitudes
            ])
            phases = torch.stack([
                torch.as_tensor(value, dtype=ref.dtype, device=ref.device)
                for value in self.coeff_phases
            ])
            self.coeffs = torch.polar(magnitudes, phases)
        else:
            self.coeffs = (np.asarray(self.coeff_magnitudes, dtype=float)
                           * np.exp(1j * np.asarray(self.coeff_phases, dtype=float)))
        self.concGaussFlux = concGaussFlux * self.I0
        self.concGaussSigma = concGaussSigma
        self.I0 = self.I0 * (1 - concGaussFlux)

        self.X, self.Y = utils.image_axes(self.dim, self.fov)
        self.psize = (self.X[1]-self.X[0])
        

    def concGauss_component(self, ref=None):
        """Generate the concentric Gaussian on the ring's stretched axes."""
        if ref is None:
            params = (self.concGaussFlux, self.concGaussSigma, self.phi, self.stretchx, self.stretchy)
            ref = next((v for v in params if torch.is_tensor(v)), None)
        if ref is not None:
            axis = torch.linspace(-self.fov/2, self.fov/2, self.dim, dtype=ref.dtype, device=ref.device)
            x = torch.exp(-0.5 * (axis / (self.stretchx * self.concGaussSigma))**2)
            y = torch.exp(-0.5 * (axis / (self.stretchy * self.concGaussSigma))**2)
            image = torch.outer(y, x)
        else:
            x = np.exp(-0.5 * (self.X / (self.stretchx * self.concGaussSigma))**2)
            y = np.exp(-0.5 * (self.Y / (self.stretchy * self.concGaussSigma))**2)
            image = np.outer(y, x)
        return image / image.sum() * self.concGaussFlux

    def sky_map(self):
        """Generate the m-ring and its concentric Gaussian."""
        params = (self.I0, self.Rp, self.phi, self.mrblur_sigma, self.concGaussFlux,
                  self.concGaussSigma, self.stretchx, self.stretchy,
                  *self.coeff_magnitudes, *self.coeff_phases)
        ref = next((v for v in params if torch.is_tensor(v)), None)
        return _ring_image(self, ref) + self.concGauss_component(ref)

    def sample_vis(self, uv, ttype='analytical'):
        """Samples the visibilities at given (u, v) coordinates.

        Parameters
        ----------
        uv : array_like
            The (u, v) coordinates in wavelengths.
        ttype : str
            The type of sampling method ('analytical', 'direct'/'dft' or 'fast'/'fft').

        Returns
        -------
        vis : array_like
            The sampled visibilities.
        """
        transform = vis.fourier_transform(ttype)
        if transform is not None:
            return transform(self.sky_map(), uv, xfov=self.fov, yfov=self.fov)

        else:
            uv = torch.as_tensor(uv)
            if uv.ndim != 2 or (uv.shape[0] != 2 and uv.shape[1] != 2):
                raise ValueError("uv must have shape (2, N) or (N, 2).")
            if uv.shape[0] != 2:
                uv = uv.transpose(0, 1)

            phi = torch.as_tensor(self.phi, dtype=uv.dtype, device=uv.device)
            stretchx = torch.as_tensor(self.stretchx, dtype=uv.dtype, device=uv.device)
            stretchy = torch.as_tensor(self.stretchy, dtype=uv.dtype, device=uv.device)
            cos_phi = torch.cos(phi)
            sin_phi = torch.sin(phi)
            u_rot = stretchx * uv[0] * cos_phi + stretchy * uv[1] * sin_phi
            v_rot = stretchx * uv[0] * sin_phi - stretchy * uv[1] * cos_phi
            stretch = torch.stack([torch.as_tensor(value, dtype=uv.dtype, device=uv.device)
                                   for value in (self.stretchx, self.stretchy)])
            rho_uv = torch.sqrt(u_rot**2 + v_rot**2)
            phi_uv = torch.atan2(v_rot, u_rot)

            x_scale = torch.as_tensor(np.pi * self.d * 1e-6 / 206265.0, dtype=uv.dtype, device=uv.device)
            x = x_scale * rho_uv
            anaVis = _bessel_jn(0, x).to(torch.complex64)
            coeffs = torch.as_tensor(self.coeffs, dtype=anaVis.dtype, device=uv.device)
            n_coeff = int(coeffs.numel())
            if n_coeff > 0:
                j_cache = [_bessel_jn(k, x) for k in range(n_coeff + 1)]
                ones = torch.ones_like(phi_uv)
                e_pos_base = torch.polar(ones, phi_uv).to(anaVis.dtype)
                e_neg_base = torch.conj(e_pos_base)
                e_pos_k = torch.ones_like(phi_uv, dtype=anaVis.dtype)
                e_neg_k = torch.ones_like(phi_uv, dtype=anaVis.dtype)
                fourier_phase = torch.tensor(1 + 0j, dtype=anaVis.dtype, device=uv.device)
                quarter_turn = torch.tensor(-1j, dtype=anaVis.dtype, device=uv.device)

                for idx in range(n_coeff):
                    e_pos_k = e_pos_k * e_pos_base
                    e_neg_k = e_neg_k * e_neg_base
                    fourier_phase = fourier_phase * quarter_turn
                    coeff_t = coeffs[idx]
                    j_pos = j_cache[idx + 1]
                    anaVis = anaVis + fourier_phase * j_pos * (
                        coeff_t * e_pos_k + torch.conj(coeff_t) * e_neg_k
                    )

            blur_scale = torch.as_tensor(np.pi * self.mrblur_fwhm * 1e-6 / 206265.0, dtype=uv.dtype, device=uv.device)
            log2 = uv.new_tensor(np.log(2.0))
            blur = torch.exp(-((blur_scale * rho_uv) ** 2) / (4 * log2))
            anaVis = anaVis * self.I0 * blur
            flux = torch.as_tensor(self.concGaussFlux, dtype=uv.dtype, device=uv.device)
            flux = torch.where(flux > 0, flux, torch.zeros_like(flux))
            anaVis = anaVis + vis.stretch_vis(
                uv, lambda uv: vis.circ_gauss(uv, flux, self.concGaussSigma*1e-6/206265,
                                              offset=(0,0)), stretch=stretch)
            return anaVis
