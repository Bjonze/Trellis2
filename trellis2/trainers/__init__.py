import importlib

__attributes = {
    'BasicTrainer': 'basic',
    
    'SparseStructureVaeTrainer': 'vae.sparse_structure_vae',
    'ShapeVaeTrainer': 'vae.shape_vae',
    'ShapeVQVaeTrainer': 'vae.shape_vqvae',
    'ShapeVaeFMTrainer': 'vae.shape_vae_fm',
    'PbrVaeTrainer': 'vae.pbr_vae',
    
    'FlowMatchingTrainer': 'flow_matching.flow_matching',
    'FlowMatchingCFGTrainer': 'flow_matching.flow_matching',
    'TextConditionedFlowMatchingCFGTrainer': 'flow_matching.flow_matching',
    'ImageConditionedFlowMatchingCFGTrainer': 'flow_matching.flow_matching',
    'ScalarConditionedFlowMatchingCFGTrainer': 'flow_matching.flow_matching',
    
    'SparseFlowMatchingTrainer': 'flow_matching.sparse_flow_matching',
    'SparseFlowMatchingCFGTrainer': 'flow_matching.sparse_flow_matching',
    'TextConditionedSparseFlowMatchingCFGTrainer': 'flow_matching.sparse_flow_matching',
    'ImageConditionedSparseFlowMatchingCFGTrainer': 'flow_matching.sparse_flow_matching',
    'MultiImageConditionedSparseFlowMatchingCFGTrainer': 'flow_matching.sparse_flow_matching',
    'ScalarConditionedSparseFlowMatchingCFGTrainer': 'flow_matching.sparse_flow_matching',
    
    'DinoV2FeatureExtractor': 'flow_matching.mixins.image_conditioned',
    'DinoV3FeatureExtractor': 'flow_matching.mixins.image_conditioned',

    'SparseVQDiffusionTrainer': 'vq_diffusion.sparse_vq_diffusion',
    'SparseVQDiffusionCFGTrainer': 'vq_diffusion.sparse_vq_diffusion',
    'ScalarConditionedSparseVQDiffusionCFGTrainer': 'vq_diffusion.sparse_vq_diffusion',

    # Contrastive
    'ContrastiveTrainer': 'contrastive.contrastive',
}

__submodules = []

__all__ = list(__attributes.keys()) + __submodules

def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module_name = __attributes[name]
            module = importlib.import_module(f".{module_name}", __name__)
            globals()[name] = getattr(module, name)
        elif name in __submodules:
            module = importlib.import_module(f".{name}", __name__)
            globals()[name] = module
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]


# For Pylance
if __name__ == '__main__':
    from .basic import BasicTrainer

    from .vae.sparse_structure_vae import SparseStructureVaeTrainer
    from .vae.shape_vae import ShapeVaeTrainer
    from .vae.shape_vqvae import ShapeVQVaeTrainer
    from .vae.shape_vae_fm import ShapeVaeFMTrainer
    from .vae.pbr_vae import PbrVaeTrainer
    
    from .flow_matching.flow_matching import (
        FlowMatchingTrainer,
        FlowMatchingCFGTrainer,
        TextConditionedFlowMatchingCFGTrainer,
        ImageConditionedFlowMatchingCFGTrainer,
        ScalarConditionedFlowMatchingCFGTrainer,
    )
    
    from .flow_matching.sparse_flow_matching import (
        SparseFlowMatchingTrainer,
        SparseFlowMatchingCFGTrainer,
        TextConditionedSparseFlowMatchingCFGTrainer,
        ImageConditionedSparseFlowMatchingCFGTrainer,
        ScalarConditionedSparseFlowMatchingCFGTrainer,
    )
    
    from .flow_matching.mixins.image_conditioned import (
        DinoV2FeatureExtractor,
        DinoV3FeatureExtractor,
    )

    from .vq_diffusion.sparse_vq_diffusion import (
        SparseVQDiffusionTrainer,
        SparseVQDiffusionCFGTrainer,
        ScalarConditionedSparseVQDiffusionCFGTrainer,
    )

    from .contrastive.contrastive import ContrastiveTrainer
