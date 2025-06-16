import torch
import torch.nn as nn
from typing import Union, Dict
import numpy as np

class LinearNormalizer(nn.Module):
    available_modes = ['limits', 'gaussian']

    def __init__(self, mode='limits', output_max=1.0, output_min=-1.0, range_eps=1e-4, fit_offset=True):
        super(LinearNormalizer, self).__init__()
        assert mode in self.available_modes, f"Mode must be one of {self.available_modes}"
        self.mode = mode
        self.output_max = output_max
        self.output_min = output_min
        self.range_eps = range_eps
        self.fit_offset = fit_offset
        self.params = None

    def fit(self, action: Union[torch.Tensor, np.ndarray]):
        """
        Fit the normalizer based on the input action data.
        """
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action)
        assert isinstance(action, torch.Tensor), "Input action must be a torch.Tensor or numpy.ndarray"

        action = action.float()
        action = action.view(-1, action.shape[-1])

        input_min = action.min(dim=0).values
        input_max = action.max(dim=0).values
        input_mean = action.mean(dim=0)
        input_std = action.std(dim=0)

        if self.mode == 'limits':
            input_range = input_max - input_min
            ignore_dims = input_range < self.range_eps
            input_range[ignore_dims] = self.output_max - self.output_min

            scale = (self.output_max - self.output_min) / input_range
            offset = self.output_min - scale * input_min if self.fit_offset else torch.zeros_like(scale)
            offset[ignore_dims] = (self.output_max + self.output_min) / 2 - input_min[ignore_dims]

        elif self.mode == 'gaussian':
            scale = torch.where(input_std < self.range_eps, torch.tensor(1.0), 1 / input_std)
            offset = -input_mean * scale if self.fit_offset else torch.zeros_like(scale)

        self.params = nn.ParameterDict({
            'scale': nn.Parameter(scale, requires_grad=False),
            'offset': nn.Parameter(offset, requires_grad=False),
            'input_stats': nn.ParameterDict({
                'min': nn.Parameter(input_min, requires_grad=False),
                'max': nn.Parameter(input_max, requires_grad=False),
                'mean': nn.Parameter(input_mean, requires_grad=False),
                'std': nn.Parameter(input_std, requires_grad=False)
            })
        })

    def normalize(self, action: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        """
        Normalize the input action using the fitted parameters.
        """
        assert self.params is not None, "The normalizer must be fitted before calling normalize."
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action)

        action = action.float().to(self.params['scale'].device)
        scale = self.params['scale']
        offset = self.params['offset']

        return action * scale + offset

    def unnormalize(self, action: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        """
        Revert the normalization on the input action.
        """
        assert self.params is not None, "The normalizer must be fitted before calling unnormalize."
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action)

        action = action.float().to(self.params['scale'].device)
        scale = self.params['scale']
        offset = self.params['offset']

        return (action - offset) / scale

    def get_input_stats(self) -> Dict[str, torch.Tensor]:
        """
        Return the statistics of the input data used for fitting.
        """
        return {key: value.clone().detach() for key, value in self.params['input_stats'].items()}

    def __call__(self, action: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        return self.normalize(action)
