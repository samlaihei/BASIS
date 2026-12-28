from __future__ import division
from __future__ import print_function

from builtins import object
import numpy as np
import torch
import BASIS.modules.imutils as imutils
import BASIS.modules.vis as vis
import BASIS.modules.utils as utils

MODEL_PARAMS = {
    'I0': {"value": 1, "limits": (0.05, 10), "fixed": False}, # Total flux density (Jy)
    'xoff': {"value": 15, "limits": (-80, 80), "fixed": False}, # x offset (in uas)
    'yoff': {"value": -30, "limits": (-80, 80), "fixed": False}, # y offset (in uas)
    "gauss_blur_sigma": {"value": 4, "limits": (0, 10), "fixed": False} # Gaussian blur sigma (in uas)
}

class point(object):
    """Class for generating geometric point source models."""

    def __init__(self, I0=1, xoff=0, yoff=0,
                 dim=128, fov=225,
                 gauss_blur_sigma=0):
        """Creates a point source model.

        Args:
            I0 (float) : Total flux (Jy)
            xoff (float) : x offset (in uas)
            yoff (float) : y offset (in uas)
            dim (int) : Dimensions of the image along an axis (square image)
            fov (int) : Field of view (in uas)
            gauss_blur_sigma (float) : Gaussian blur sigma (in uas)

        Return:
            Point source model with parameters
        """
        self.MODEL_PARAMS = MODEL_PARAMS
        self.model_name = 'point'
        
        self.I0 = I0
        self.xoff = xoff
        self.yoff = yoff
        self.dim = dim
        self.fov = fov
        self.gauss_blur_sigma = gauss_blur_sigma

        self.X, self.Y = utils.image_axes(self.dim, self.fov)
        self.psize = (self.X[1]-self.X[0])
    
    def sky_map(self):
        """Generates the intensity map of the model
         
        Returns:
            Intensity map of the model
        """
        if utils._any_tensor([self.I0, self.xoff, self.yoff, self.gauss_blur_sigma]):
            ref = next(v for v in [self.I0, self.xoff, self.yoff, self.gauss_blur_sigma] if torch.is_tensor(v))
            axis = torch.linspace(-self.fov/2, self.fov/2, self.dim, dtype=ref.dtype, device=ref.device)
            xoff, yoff, sigma, flux = utils._as_tensors(
                self.xoff, self.yoff, self.gauss_blur_sigma, self.I0, dtype=ref.dtype, device=ref.device)
            if self.gauss_blur_sigma > 0:
                x = torch.exp(-(axis - xoff)**2 / (2 * sigma**2))
                y = torch.exp(-(axis - yoff)**2 / (2 * sigma**2))
                model = torch.outer(y, x)
                return model / model.sum() * flux
            model = axis.new_zeros((self.dim, self.dim))
            model[(axis - yoff).abs().argmin(), (axis - xoff).abs().argmin()] = flux
            return model

        if self.gauss_blur_sigma > 0:
            x = np.exp(-(self.X - self.xoff)**2 / (2 * self.gauss_blur_sigma**2))
            y = np.exp(-(self.Y - self.yoff)**2 / (2 * self.gauss_blur_sigma**2))
            model = np.outer(y, x)
            return model / model.sum() * self.I0
        model = np.zeros((self.dim, self.dim))
        model[np.abs(self.Y - self.yoff).argmin(), np.abs(self.X - self.xoff).argmin()] = self.I0
        return model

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
            anaVis = vis.point(uv, self.I0, offset=(self.xoff*1e-6/206265, self.yoff*1e-6/206265))
            anaVis = vis.blur_by_gauss_kernel(uv, anaVis, self.gauss_blur_sigma*1e-6/206265)
            return anaVis