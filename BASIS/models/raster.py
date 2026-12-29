from __future__ import division
from __future__ import print_function

from builtins import object
from functools import lru_cache
from math import isqrt
import numpy as np
import torch
import BASIS.modules.vis as vis
import BASIS.modules.utils as utils


DEFAULT_GRID_N = 5
_SPLINE_DEGREE = 3
_EXTENT = None  # Full spline support in uas. None uses the image field of view.

MODEL_PARAMS = {
    'I0': {"value": 10., "limits": (0.05, 10), "fixed": False}, # Total flux density (Jy)
    'contrast': {"value": 1., "limits": (0, 10), "fixed": True}, # Log intensity contrast
    'xoff': {"value": 0., "limits": (-80, 80), "fixed": True}, # x offset (in uas)
    'yoff': {"value": 0., "limits": (-80, 80), "fixed": True}, # y offset (in uas)
}
LATENT_PARAM = {"value": 0., "limits": (-np.inf, np.inf), "fixed": False, "prior": "normal"}

class raster(object):
    """Class for generating continuous B-spline raster models."""

    def __init__(self, I0=1, contrast=1, xoff=0, yoff=0, dim=128, fov=225,
                 grid_n=None, **kwargs):
        """Creates a raster model.

        Args:
            I0 (float) : Total flux (Jy)
            contrast (float) : Scale of the spatial log intensity fluctuations
            xoff (float) : x offset (in uas)
            yoff (float) : y offset (in uas)
            dim (int) : Dimensions of the image along an axis (square image)
            fov (float) : Field of view (in uas)
            grid_n (int) : Control points per axis, inferred from the coefficients
            z1 to zN (float) : Independent Gaussian coefficients, N = grid_n**2 - 1
        """
        self.MODEL_PARAMS = MODEL_PARAMS
        self.model_name = 'raster'
        self.I0 = I0
        self.contrast = contrast
        self.xoff = xoff
        self.yoff = yoff
        self.dim = dim
        self.fov = fov

        if grid_n is None:
            grid_n = isqrt(len(kwargs) + 1) if kwargs else DEFAULT_GRID_N
        if not isinstance(grid_n, (int, np.integer)) or grid_n < 2:
            raise ValueError("A raster needs at least two control points per axis.")
        self.grid_n = grid_n
        self.extent = self.fov if _EXTENT is None else _EXTENT
        if not np.isfinite(self.fov) or not 0 < self.extent <= self.fov:
            raise ValueError("Require 0 < raster extent <= finite image FoV, in microarcseconds.")
        self.spacing = self.extent / (self.grid_n + _SPLINE_DEGREE)

        keys = [f'z{i}' for i in range(1, self.grid_n**2)]
        if kwargs and kwargs.keys() != set(keys):
            raise ValueError(f"Expected raster coefficients z1 through z{self.grid_n**2 - 1}.")
        self.z = [kwargs.get(key, 0.) for key in keys]
        self.ref = next((v for v in [I0, contrast, xoff, yoff, *self.z] if torch.is_tensor(v)), None)

    def weights(self):
        """Compute the normalised flux fractions of the spline components."""
        if self.ref is None:
            z = torch.as_tensor(self.z, dtype=torch.float64)
        else:
            z = torch.stack(utils._as_tensors(*self.z, dtype=self.ref.dtype, device=self.ref.device))
        q, scale = utils._as_tensors(*_spatial_modes(self.grid_n), dtype=z.dtype, device=z.device)
        modes = torch.nn.functional.pad(z * scale, (1, 0)).reshape(self.grid_n, self.grid_n)
        logits = (q @ modes @ q.T) * self.contrast
        return torch.softmax(logits.flatten(), dim=0).reshape(self.grid_n, self.grid_n)

    def _basis(self, coords, offset, centers):
        distance = ((vis._to_like(coords, centers)[..., None] - offset - centers) / self.spacing).abs()
        if _SPLINE_DEGREE == 1:
            return (1 - distance).clamp_min(0)
        return ((2 - distance).clamp_min(0)**3 - 4 * (1 - distance).clamp_min(0)**3) / 6

    def intensity(self, x, y):
        """Evaluate the surface brightness (Jy/uas²) at sky coordinates in uas."""
        weights = self.weights()
        centers = _centers(self.grid_n, self.spacing, weights)
        bx = self._basis(x, self.xoff, centers)
        by = self._basis(y, self.yoff, centers)
        image = ((by @ weights) * bx).sum(-1) * (self.I0 / self.spacing**2)
        if self.ref is None and not utils._any_tensor(x, y):
            return image.numpy()
        return image

    def _pixel_matrix(self, offset, ref):
        if not torch.is_tensor(offset) and offset == 0:
            return _centered_integrals(self.grid_n, self.spacing, self.dim, self.fov).to(ref)
        return _integrals(self.grid_n, self.spacing, self.dim, self.fov, offset, ref)

    def sky_map(self):
        """Generates the intensity map of the model.

        Returns:
            Integrated flux in each image pixel (Jy per pixel)
        """
        weights = self.weights()
        ax = self._pixel_matrix(self.xoff, weights)
        ay = self._pixel_matrix(self.yoff, weights)
        image = (ay @ weights @ ax.T) * self.I0
        return image.numpy() if self.ref is None else image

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
            coords = torch.as_tensor(uv)
            rows = coords.T if coords.ndim == 2 and coords.shape[0] == 2 else coords
            return transform(self.sky_map(), rows, xfov=self.fov, yfov=self.fov)

        weights = self.weights()
        centers = _centers(self.grid_n, self.spacing, weights)
        uas2rad = 4.84813681109536e-12
        return vis.raster(uv, weights, self.I0, self.spacing * uas2rad,
                          centers * uas2rad, _SPLINE_DEGREE,
                          (self.xoff * uas2rad, self.yoff * uas2rad))

@lru_cache(maxsize=32)
def _spatial_modes(n):
    """Return the cosine modes and scales of the nearest-neighbour Gaussian prior."""
    k = np.arange(n)
    q = np.cos(np.pi / n * np.outer(k + 0.5, k)) * np.sqrt(2. / n)
    q[:, 0] = 1 / np.sqrt(n)
    eigenvalues = 4 * np.sin(np.pi * k / (2 * n))**2
    # Adding a constant to all logits leaves the flux fractions unchanged.
    scale = (eigenvalues[:, None] + eigenvalues[None, :]).ravel()[1:] ** -0.5
    return q, scale


def _centers(n, spacing, ref):
    indices = torch.arange(n, device=ref.device, dtype=ref.dtype)
    return (indices - (n - 1) / 2) * spacing


def _integrals(n, spacing, dim, fov, offset, ref):
    """Integrate each spline over the pixels along one image axis."""
    edges = torch.arange(dim + 1, dtype=ref.dtype, device=ref.device)
    edges = (edges - dim / 2) * (fov / dim)
    t = (edges[:, None] - _centers(n, spacing, ref) - offset) / spacing
    # Evaluate the smaller tail directly to avoid cancellation near the support.
    x = torch.where(t < 0, -t, t)
    if _SPLINE_DEGREE == 1:
        tail = (1 - x).clamp_min(0).square() / 2
    else:
        tail = ((2 - x).clamp_min(0)**4 - 4 * (1 - x).clamp_min(0)**4) / 24
    cdf = torch.where(t < 0, tail, 1 - tail)
    return cdf.diff(dim=0)


@lru_cache(maxsize=32)
def _centered_integrals(n, spacing, dim, fov):
    # Cached matrices must remain usable for gradients after inference.
    with torch.inference_mode(False):
        return _integrals(n, spacing, dim, fov, 0., torch.empty((), dtype=torch.float64))
