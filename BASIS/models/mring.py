from __future__ import division
from __future__ import print_function

from builtins import object
import numpy as np
import torch
import BASIS.modules.vis as vis
import scipy.special as sp
import BASIS.modules.utils as utils


MODEL_PARAMS = {
    'I0': {"value": 1, "limits": (0.05, 10), "fixed": False}, # Total flux density (Jy)
    "Rp": {"value": 24, "limits": (10, 40), "fixed": False}, # Outer radius (uas)
    "phi": {"value": 180*np.pi/180, "limits": (0, 2*np.pi), "fixed": False}, # Orientation angle (0-2pi radians)
    'mrblur_sigma': {"value": 6, "limits": (5, 15), "fixed": False}, # m-ring Gaussian blur sigma (uas)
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
    'stretchx': {"value": 1, "limits": (0.5, 2), "fixed": True}, # Stretch term for the x-axis (default is 1)
    'stretchy': {"value": 1, "limits": (0.5, 2), "fixed": True} # Stretch term for the y-axis (default is 1)
}

def _ring_visibilities(model, stretched):
    """Evaluate all azimuthal modes with one J0/J1 pair and a single recurrence."""
    u, v = stretched
    phi = vis._to_like(model.phi, u)
    c, s = torch.cos(phi), torch.sin(phi)
    u_rot, v_rot = u * c + v * s, u * s - v * c
    centre = (u_rot == 0) & (v_rot == 0)
    rho = torch.sqrt((u_rot.square() + v_rot.square()).masked_fill(centre, 1)).masked_fill(centre, 0)
    x = vis._to_like(np.pi * model.d * 1e-6 / 206265., u) * rho
    # The forward recurrence amplifies roundoff on short baselines.
    # Evaluate it in double precision and use the small-x series near zero.
    if len(model.coeffs) > 1:
        x = x.double()
    previous = torch.special.bessel_j0(x)
    result = previous.to(torch.complex64)
    coeffs = torch.as_tensor(model.coeffs, dtype=result.dtype, device=u.device)
    if coeffs.numel():
        current = torch.special.bessel_j1(x)
        angle = torch.atan2(v_rot, u_rot.masked_fill(centre, 1))
        step = torch.polar(torch.ones_like(angle), angle).to(result.dtype)
        power = step
        if len(coeffs) > 1:
            small = x.abs() < 0.05
            safe = torch.where(small, 1., x)
            leading = x / 2
            quarter_square = leading.square()
        for k, coeff in enumerate(coeffs, 1):
            if k > 1:
                following = (2 * (k - 1) / safe) * current - previous
                # J_k(x) = (x/2)^k / k! * (1 - x²/(4(k+1)) + O(x⁴)).
                leading = leading * x / (2 * k)
                series = leading * (1 - quarter_square / (k + 1))
                previous, current = current, torch.where(small, series, following)
                power = power * step
            # The negative mode is the conjugate of the positive mode.
            harmonic = 2 * (coeff * power).real
            result = result + ((-1j)**k * current.to(rho.dtype)) * harmonic

    scale = vis._to_like(np.pi * model.mrblur_fwhm * 1e-6 / 206265., u)
    blur = torch.exp(-(scale * rho).square() / (4 * np.log(2.)))
    return result * model.I0 * blur


def _scaled_modes(arg, count):
    """Yield exp(-arg) I_k(arg) once per mode, including the constant mode."""
    tensor = torch.is_tensor(arg)
    special = torch.special if tensor else sp
    previous = special.i0e(arg)
    yield previous
    if not count:
        return
    current = special.i1e(arg)
    yield current
    if count == 1:
        return

    # Forward recurrence loses precision near the origin. For tensors,
    # compute I_k/I_(k-1) backwards there, keeping the calculation on device.
    if tensor:
        cutoff = 2 * count
        small = arg < cutoff
        x = arg.clamp_max(cutoff)
        safe = arg.clamp_min(cutoff)
        ratio = 0.
        ratios = {}
        # Start well above both the requested order and the largest x.
        for k in range(cutoff + 20, 1, -1):
            ratio = x / (2 * k + x * ratio)
            if k <= count:
                ratios[k] = ratio
    else:
        safe = np.maximum(arg, 1)
    for k in range(2, count + 1):
        following = previous - (2 * (k - 1) / safe) * current
        if tensor:
            following = torch.where(small, current * ratios[k], following)
        else:
            small = arg < max(1, k * k / 4)
            following[small] = sp.ive(k, arg[small])
        yield following
        previous, current = current, following


def _ring_image(model, ref):
    """Render the common ring component of mring and mgring."""
    tensor = ref is not None
    backend = torch if tensor else np
    if tensor:
        axis = torch.linspace(-model.fov/2, model.fov/2, model.dim,
                              dtype=ref.dtype, device=ref.device)
        xx, yy = axis[None, :], axis[:, None]
        phi = torch.as_tensor(model.phi, dtype=ref.dtype, device=ref.device)
        coeffs = torch.as_tensor(model.coeffs, device=ref.device)
    else:
        xx, yy = model.X[None, :], model.Y[:, None]
        phi, coeffs = model.phi, model.coeffs

    c, s = backend.cos(phi), backend.sin(phi)
    x = xx * c / model.stretchx + yy * s / model.stretchy
    y = -yy * c / model.stretchy + xx * s / model.stretchx
    if tensor:
        # At the fixed centre of an odd grid the polar angle is arbitrary.
        # Avoid undefined derivatives of sqrt and atan2 at (0, 0).
        centre = (x == 0) & (y == 0)
        radius = torch.sqrt((x.square() + y.square()).masked_fill(centre, 1)).masked_fill(centre, 0)
        angle = torch.atan2(y, x.masked_fill(centre, 1))
    else:
        radius = np.sqrt(x**2 + y**2)
        angle = np.arctan2(y, x)
    scale = 4 * np.log(2) / model.mrblur_fwhm**2
    arg = scale * radius * model.d
    # Absorb the exponential from the scaled Bessel functions into the
    # Gaussian to avoid overflow for narrow rings.
    envelope = backend.exp(-scale * (radius - model.Rp)**2)
    modes = _scaled_modes(arg, len(coeffs))
    intensity = next(modes)
    for k, (coeff, radial) in enumerate(zip(coeffs, modes), 1):
        # I_-k = I_k. The two angular terms are complex conjugates.
        phase = k * angle
        harmonic = coeff.real * backend.cos(phase) - coeff.imag * backend.sin(phase)
        intensity = intensity + 2 * radial * harmonic
    image = envelope * intensity
    return image / image.sum() * model.I0


class mring(object):
    """Class for generating m-ring models."""

    def __init__(self, I0=1, Rp=40, phi=0,
                 dim=128, fov=225,
                 mrblur_sigma=5,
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

        # Keep the Fourier coefficients in polar form at the parameter level,
        # while using one complex vector in all model calculations.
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
            self.coeffs = np.array([m * np.exp(1j * p) for m, p in zip(self.coeff_magnitudes, self.coeff_phases)])
        

        self.X, self.Y = utils.image_axes(self.dim, self.fov)
        self.psize = (self.X[1]-self.X[0])
        

    
    def sky_map(self):
        """Generate the flux-normalized m-ring image."""
        params = (self.I0, self.Rp, self.phi, self.mrblur_sigma, self.stretchx,
                  self.stretchy, *self.coeff_magnitudes, *self.coeff_phases)
        return _ring_image(self, next((v for v in params if torch.is_tensor(v)), None))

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

        uv = torch.as_tensor(uv)
        if uv.ndim != 2:
            raise ValueError("uv must have shape (2, N) or (N, 2).")
        return _ring_visibilities(self, vis.stretched_uv(uv, self.stretchx, self.stretchy))
