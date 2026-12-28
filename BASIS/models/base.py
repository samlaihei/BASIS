from __future__ import division
from __future__ import print_function

from builtins import object
from copy import copy
import re
import numpy as np
import torch
import json

from BASIS.models import (
    point,
    disk,
    gauss,
    ring,
    xsring,
    xsringauss,
    sdisk,
    mring,
    mgring,
    pixelgrid,
)
from BASIS.modules import vis


MODEL_LIST = {'point': point.point, 'disk':disk.disk, 'gauss':gauss.gauss, 'sdisk':sdisk.sdisk,
              'ring':ring.ring, 'xsring':xsring.xsring, 'xsringauss':xsringauss.xsringauss,
            'mring': mring.mring, 'mgring': mgring.mgring, 'pixelgrid': pixelgrid.pixelgrid}
MODEL_PARAMS = {'point': point.MODEL_PARAMS, 'disk': disk.MODEL_PARAMS, 'gauss': gauss.MODEL_PARAMS, 'ring': ring.MODEL_PARAMS, 'sdisk': sdisk.MODEL_PARAMS,
                   'xsring': xsring.MODEL_PARAMS, 'xsringauss': xsringauss.MODEL_PARAMS, 
                'mring': mring.MODEL_PARAMS, 'mgring': mgring.MODEL_PARAMS, 'pixelgrid': pixelgrid.MODEL_PARAMS}


def _resolve_model_name(model_name):
    """Resolve model aliases such as mringN or pixelgridN to a concrete model key."""
    if model_name in MODEL_LIST:
        return model_name

    match = re.fullmatch(r"(mring|mgring)(\d+)", model_name)
    if match:
        ncoeff = int(match.group(2))
        if ncoeff < 1:
            raise ValueError("mring coefficient count must be >= 1.")
        return match.group(1)

    match = re.fullmatch(r"pixelgrid(\d+)", model_name)
    if match:
        ngrid = int(match.group(1))
        if ngrid < 1:
            raise ValueError("pixelgrid dimension must be >= 1.")
        return 'pixelgrid'

    raise ValueError(f"Model {model_name} is not recognized.")

def _params_for_model(model_name):
    """Return required parameters for a model, including dynamic mringN coefficients."""
    resolved = _resolve_model_name(model_name)

    if resolved not in ['mring', 'mgring', 'pixelgrid']:
        return MODEL_PARAMS[resolved].keys()

    if resolved == 'mring' or resolved == 'mgring':
        match = re.fullmatch(r"(mring|mgring)(\d+)", model_name)
        if match:
            ncoeff = int(match.group(2))
        else:
            # Keep legacy behaviour for plain "mring" or "mgring".
            ncoeff = len([p for p in MODEL_PARAMS[resolved].keys()
                          if re.fullmatch(r"mrcoeff\d+", p)])
            if ncoeff < 1:
                ncoeff = 1

        base_params = [p for p in MODEL_PARAMS[resolved].keys() if not p.startswith('mrcoeff')]
        coeff_params = [f"mrcoeff{i+1}" for i in range(ncoeff)]
        if resolved in ['mring', 'mgring']:
            coeff_params = [param for i in range(ncoeff)
                            for param in (f"mrcoeff{i+1}", f"mrcoeff{i+1}_phase")]
        return base_params + coeff_params

    match = re.fullmatch(r"pixelgrid(\d+)", model_name)
    if match:
        ngrid = int(match.group(1))
    else:
        # Keep legacy behaviour for plain "pixelgrid".
        npix = len([p for p in MODEL_PARAMS['pixelgrid'].keys() if p.startswith('pix')])
        ngrid = int(np.sqrt(npix))
        if ngrid < 1:
            ngrid = 1

    base_params = [p for p in MODEL_PARAMS['pixelgrid'].keys() if not p.startswith('pix')]
    coeff_params = [f"pix{i+1}" for i in range(ngrid * ngrid)]
    return base_params + coeff_params


def _defaults_for_param(model_name, param):
    """Return defaults entry, using shared defaults for dynamic mrcoeffN parameters."""
    resolved = _resolve_model_name(model_name)
    
    if resolved not in ['mring', 'mgring', 'pixelgrid']:
        return MODEL_PARAMS[resolved][param]

    if resolved == 'mring':
        if param in MODEL_PARAMS['mring']:
            return MODEL_PARAMS['mring'][param]
        if re.fullmatch(r"mrcoeff\d+", param):
            return MODEL_PARAMS['mring']['mrcoeff1']
        if re.fullmatch(r"mrcoeff\d+_phase", param):
            return MODEL_PARAMS['mring']['mrcoeff1_phase']
        raise KeyError(f"No defaults configured for parameter {param}.")

    if resolved == 'mgring':
        if param in MODEL_PARAMS['mgring']:
            return MODEL_PARAMS['mgring'][param]
        if re.fullmatch(r"mrcoeff\d+", param):
            return MODEL_PARAMS['mgring']['mrcoeff1']
        if re.fullmatch(r"mrcoeff\d+_phase", param):
            return MODEL_PARAMS['mgring']['mrcoeff1_phase']
        raise KeyError(f"No defaults configured for parameter {param}.")

    if param in MODEL_PARAMS['pixelgrid']:
        return MODEL_PARAMS['pixelgrid'][param]
    if re.fullmatch(r"pix\d+", param):
        return MODEL_PARAMS['pixelgrid']['pix1']
    raise KeyError(f"No defaults configured for parameter {param}.")
    
    # raise KeyError(f"No defaults configured for parameter {param}.")

class BaseModel(object):
    """Base class for all geometric models."""

    def __init__(self, params=None, model_list=['gauss'], dim=128, fov=225, 
                 randomise_params=False, random_seed=None):
        """Initializes the base model.

        Args:
            params (dict) : Dictionary of parameters for the model
            model_list (list) : List of models to include in the base model
            dim (int) : Dimensions of the image along an axis (square image)
            fov (int) : Field of view (in uas)
            randomise_params (bool or list) : Whether to randomize parameters within their limits. 
                If a list is provided, it should be the same length as model_list and specify whether to randomize each model's parameters.
            random_seed (int) : Random seed for reproducibility when randomizing parameters
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        self.model_list = model_list
        self.dim = dim
        self.fov = fov
        self.params = {}
        self.param_limits = {}
        self.param_fixed = {}

        if isinstance(randomise_params, bool):
            randomise_params = [randomise_params] * len(model_list)
        elif len(randomise_params) != len(model_list):
            randomise_params = [randomise_params[0]] * len(model_list)

        self.X = np.linspace(-self.fov/2, self.fov/2, self.dim)
        self.Y = np.linspace(-self.fov/2, self.fov/2, self.dim)

        for ind, model_name in enumerate(self.model_list):
            required_params = _params_for_model(model_name)
            for param in required_params:
                if randomise_params[ind]:
                    low, high = _defaults_for_param(model_name, param)['limits']
                    fixed = _defaults_for_param(model_name, param)['fixed']
                    if not fixed:
                        self.params[f"{ind}_{param}"] = np.random.uniform(low, high)
                    else:
                        self.params[f"{ind}_{param}"] = _defaults_for_param(model_name, param)['value']
                else:
                    self.params[f"{ind}_{param}"] = _defaults_for_param(model_name, param)['value']
                self.param_limits[f"{ind}_{param}"] = _defaults_for_param(model_name, param)['limits']
                self.param_fixed[f"{ind}_{param}"] = _defaults_for_param(model_name, param)['fixed']
        
        if params is not None:
            # check if all required params are there, more params can be provided
            if set(self.params) not in [set(params.keys()), set(params.keys()).intersection(set(self.params))]:
                print("Provided parameters do not match required parameters for the model list.")
                missing_params = set(self.params) - set(params.keys())
                extra_params = set(params.keys()) - set(self.params)
                print(f"Missing parameters: {missing_params}")
                print(f"Extra parameters: {extra_params}")
                print()

            else:
                # set self.params equal to minimal set of provided params
                self.params = {key: value for key, value in params.items() if key in self.params}

            for key in self.params:
                if key in params:
                    self.params[key] = params[key]

    def load_params_from_file(self, filepath):
        """Reads parameter properties from a json file and updates the model's parameters, limits, and fixed status.

        Args:
            filepath (str) : Path to the parameter properties file
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
            print(f"Loaded parameter properties from {filepath}.")
        for key in self.params.keys():
            if key in data:
                self.params[key] = data[key]['value']
                self.param_limits[key] = (data[key]['limit_low'], data[key]['limit_high'])
                self.param_fixed[key] = data[key]['fixed']
                # print(f"Updated parameter {key}: value={self.params[key]}, limits={self.param_limits[key]}, fixed={self.param_fixed[key]}")
            else:
                # print(f"Parameter {key} not found in file, keeping existing value and limits.")
                pass

        return

    def save_params_to_file(self, filepath):
        """Saves the model's parameters, limits, and fixed status to a json file.

        Args:
            filepath (str) : Path to save the parameter properties file
        """
        data = {}
        for key in self.params.keys():
            data[key] = {
                'value': self.params[key],
                'limit_low': self.param_limits[key][0],
                'limit_high': self.param_limits[key][1],
                'fixed': self.param_fixed[key]
            }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Saved parameter properties to {filepath}.")
        return

    def center_and_fix_brightest(self, center=True, fix_brightest=True, brightest_value=None):
        """Centers the model on the brightest point and optionally fixes the parameters of the brightest component.

        Args:
            center (bool) : Whether to center the model on the brightest point
            fix_brightest (bool) : Whether to fix the parameters of the brightest component after centering
        """
        if not center and not fix_brightest:
            return

        # Consider the first model as the brightest
        if fix_brightest:
            if brightest_value is not None:
                self.params['0_I0'] = brightest_value
            else:
                self.params['0_I0'] = self.param_limits['0_I0'][1]  # Set to max limit value
        self.param_fixed['0_I0'] = fix_brightest  # Fix I0

        if center and '0_xoff' in self.params and '0_yoff' in self.params:
            self.params['0_xoff'] = 0  # Center x offset
            self.params['0_yoff'] = 0  # Center y offset
            self.param_fixed['0_xoff'] = center  # Fix x offset
            self.param_fixed['0_yoff'] = center  # Fix y offset
        
        return


    def randomise_params(self, random_seed=None):
        """Randomizes parameters within their limits.

        Args:
            random_seed (int) : Random seed for reproducibility
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        for key in self.params.keys():
            if not self.param_fixed[key]:
                low, high = self.param_limits[key]
                self.params[key] = np.random.uniform(low, high)

    def num_params(self):
        """Returns the number of parameters in the model."""
        return len(self.params)

    def interchangeable_components(self):
        """Return groups invariant under relabeling with the current model priors.

        Compare every bound and fixed value after loading parameter files and
        applying flux/position anchors. Free initial values do not affect priors.
        This only identifies symmetry; it never sorts forward-model parameters.
        """
        groups = {}
        for index, model_name in enumerate(self.model_list):
            names = sorted(_params_for_model(model_name))
            signature = (_resolve_model_name(model_name), tuple(
                (name, tuple(self.param_limits[f'{index}_{name}']),
                 bool(self.param_fixed[f'{index}_{name}']),
                 float(self.params[f'{index}_{name}']) if self.param_fixed[f'{index}_{name}'] else None)
                for name in names))
            groups.setdefault(signature, []).append(index)
        return [indices for indices in groups.values() if len(indices) > 1]

    def set_params(self, new_params, normalised=False):
        """Sets new parameters for the model from a vector.

        Args:
            new_params (list or array) : List or array of new parameter values in the same order as self.params.keys()
            normalised (bool) : Whether the new parameters are normalized (between 0 and 1) or not
        """
        if len(new_params) != len(self.params):
            raise ValueError(f"Expected {len(self.params)} parameters, got {len(new_params)}.")
        if isinstance(new_params, dict):
            new_params = [new_params[key] for key in self.params.keys()]
        for i, key in enumerate(self.params.keys()):
            low, high = self.param_limits[key]
            value = new_params[i]
            if normalised:
                value = low + value * (high - low)

            if torch.is_tensor(value):
                if torch.any(value < low) or torch.any(value > high):
                    raise ValueError(f"Parameter {key} value {value} is out of bounds ({low}, {high}).")
            else:
                if not (low <= value <= high):
                    raise ValueError(f"Parameter {key} value {value} is out of bounds ({low}, {high}).")

            self.params[key] = value
        

    def _components(self):
        """Construct components using a cached mapping of parameter names."""
        signature = (tuple(self.model_list), tuple(self.params))
        if getattr(self, '_component_signature', None) != signature:
            specs = []
            for ind, model_name in enumerate(self.model_list):
                prefix = f"{ind}_"
                keys = [(key, key[len(prefix):]) for key in self.params if key.startswith(prefix)]
                if {name for key, name in keys} != set(_params_for_model(model_name)):
                    raise ValueError(f"Parameters for model {model_name} are incomplete.")
                specs.append((MODEL_LIST[_resolve_model_name(model_name)], keys))
            self._component_specs = specs
            self._component_signature = signature

        for factory, keys in self._component_specs:
            params = {name: self.params[key] for key, name in keys}
            if factory is pixelgrid.pixelgrid and getattr(self, '_batch_validation_done', False):
                params['validate_flux'] = False
            yield factory(dim=self.dim, fov=self.fov, **params)

    def sky_map(self, params=None):
        """Generates the combined sky map from all models.

        Returns:
            Combined sky map (2D array)
        """
        image = None
        if params is not None:
            self.set_params(params)
        for model_instance in self._components():
            model_image = model_instance.sky_map()
            if image is None:
                image = model_image
                continue
            if torch.is_tensor(image) or torch.is_tensor(model_image):
                if not torch.is_tensor(image):
                    image = torch.as_tensor(image, dtype=model_image.dtype, device=model_image.device)
                if not torch.is_tensor(model_image):
                    model_image = torch.as_tensor(model_image, dtype=image.dtype, device=image.device)
            image = image + model_image
        return image

    def sample_vis(self, uv, ttype='analytical'):
        """Samples the visibility data from the combined sky map.

        Args:
            uv (2D array) : UV coordinates for sampling
            ttype (str) : Sum analytical component visibilities, or transform
                the composite image using direct/dft or interpolated fast/fft.
        Returns:
            Sampled visibility data (1D array)
        """
        uv_t = torch.as_tensor(uv)
        if uv_t.ndim != 2 or (uv_t.shape[0] != 2 and uv_t.shape[1] != 2):
            raise ValueError("uv must have shape (2, N) or (N, 2).")

        if uv_t.shape[0] == 2:
            nvis = uv_t.shape[1]
        else:
            nvis = uv_t.shape[0]

        transform = vis.fourier_transform(ttype)
        if transform is not None:
            uv_rows = uv_t.T if uv_t.shape[0] == 2 else uv_t
            return transform(self.sky_map(), uv_rows, xfov=self.fov, yfov=self.fov)
        else:
            avis = None
            for model_instance in self._components():
                mvis = torch.as_tensor(model_instance.sample_vis(uv_t, ttype=ttype), device=uv_t.device)
                mvis = mvis.reshape(-1).to(torch.complex64)
                if mvis.numel() != nvis:
                    raise ValueError(
                        f"Model {type(model_instance).__name__} returned {mvis.numel()} visibilities, expected {nvis}."
                    )
                avis = mvis if avis is None else avis + mvis
            if avis is None:
                return torch.zeros(nvis, dtype=torch.complex64, device=uv_t.device)
            return avis

    def sample_vis_batch(self, uv, parameters, ttype="analytical"):
        """Sample a batch using analytical vmap or a transform of composite images.

        The model's stored parameters are never mutated. Raster sampling renders each parameter set
        before transforming the stack. Tensor inputs retain their autograd graph.
        """
        parameters = tuple(parameters)
        if not parameters:
            raise ValueError('Supply at least one parameter mapping.')
        keys = tuple(self.params)
        if any(set(row) != set(keys) for row in parameters):
            raise ValueError('Batched parameters must match the model parameter keys.')
        transform = vis.fourier_transform(ttype)
        if transform is not None:
            model = copy(self)
            images = []
            for row in parameters:
                model.params = row
                images.append(torch.as_tensor(model.sky_map()))
            coords = torch.as_tensor(uv)
            rows = coords.T if coords.shape[0] == 2 else coords
            return transform(torch.stack(images), rows, xfov=self.fov, yfov=self.fov)

        ref = next((value for row in parameters for value in row.values()
                    if torch.is_tensor(value)), torch.as_tensor(uv))
        dtype = ref.dtype if ref.is_floating_point() else torch.float64
        columns = {key: torch.stack([torch.as_tensor(row[key], dtype=dtype, device=ref.device)
                                     for row in parameters]) for key in keys}
        dimensions = {key: 0 for key in keys}
        for index, name in enumerate(self.model_list):
            if _resolve_model_name(name) == 'pixelgrid':
                pixel_keys = [key for key in keys if re.fullmatch(f'{index}_pix[0-9]+', key)]
                if torch.any(torch.stack([columns[key] for key in pixel_keys]).sum(0) <= 0):
                    raise ValueError('Pixelgrid has non-positive total flux.')
        uv = torch.as_tensor(uv, device=ref.device)
        # Reuse the scalar analytical implementation under a functional batch
        # transform, on a local model object so no BatchedTensor escapes in state.
        def evaluate(values):
            model = object.__new__(BaseModel)
            model.__dict__ = self.__dict__.copy()
            model.params = values
            model._batch_validation_done = True
            return BaseModel.sample_vis(model, uv)
        return torch.vmap(evaluate, in_dims=(dimensions,))(columns)

    def key_params(self): # only implemented for xsring and xsringauss
        """Returns key parameters for the model
        
        Returns:
            Dictionary of key parameters for the model
        """
        for ind, model_name in enumerate(self.model_list):
            # returns first model's key params if multiple models are present
            if model_name in ['xsring', 'xsringauss']:
                model_params = {key.split('_', 1)[1]: value for key, value in self.params.items() if key.startswith(f"{ind}_")}
                required_params = set(_params_for_model(model_name))
                if set(model_params.keys()) != required_params:
                    raise ValueError(f"Parameters for model {model_name} do not match required parameters.")
                model_key = _resolve_model_name(model_name)
                model_instance = MODEL_LIST[model_key](dim=self.dim, fov=self.fov, **model_params)
                key_params = model_instance.key_params()
                return key_params
        return None
