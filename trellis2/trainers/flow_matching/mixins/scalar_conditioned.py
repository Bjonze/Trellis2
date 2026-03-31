from typing import *
import torch


class ScalarConditionedMixin:
    """
    Mixin for scalar-feature-conditioned flow models.

    Requires a trainable `conditioner` model in `self.models` / `self.training_models`.
    """

    def _encode_scalar_features(self, cond: torch.Tensor, *, use_training_model: bool) -> torch.Tensor:
        if not isinstance(cond, torch.Tensor):
            raise TypeError(f'Expected scalar conditioning tensor, got {type(cond)}')
        if cond.ndim != 2:
            raise ValueError(f'Expected scalar conditioning shape [B, F], got {tuple(cond.shape)}')
        model_dict = self.training_models if use_training_model else self.models
        if 'conditioner' not in model_dict:
            raise KeyError('Scalar conditioning requires a `conditioner` entry in models.')
        cond = cond.to(self.device)
        return model_dict['conditioner'](cond)

    def get_cond(self, cond, **kwargs):
        cond = self._encode_scalar_features(cond, use_training_model=True)
        kwargs['neg_cond'] = torch.zeros_like(cond)
        return super().get_cond(cond, **kwargs)

    def get_inference_cond(self, cond, **kwargs):
        cond = self._encode_scalar_features(cond, use_training_model=False)
        kwargs['neg_cond'] = torch.zeros_like(cond)
        return super().get_inference_cond(cond, **kwargs)

    def vis_cond(self, cond, **kwargs):
        return {}