import sys
import os
import torch
import torch.nn as nn

# Add DinoUNet project and CUDA ops to Python path
_dinounet_root = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'DinoUNet-main'
)
if _dinounet_root not in sys.path:
    sys.path.insert(0, _dinounet_root)
_dinounet_ops = os.path.join(
    _dinounet_root,
    'dinounet',
    'dinov3',
    'eval',
    'segmentation',
    'models',
    'utils',
    'ops',
)
if _dinounet_ops not in sys.path:
    sys.path.insert(0, _dinounet_ops)

from dinounet_training import DinoUNet


def _get_dinounet_network_config():
    """
    Construct a minimal nnUNet-style network_config dict for DinoUNet.
    Avoids running the full nnUNet plan_and_preprocess pipeline.

    4-stage UNet decoder matching DINOv3's 4-scale output.
    """
    config = {
        'architecture': {
            'n_stages': 4,
            'features_per_stage': [64, 128, 256, 512],
            'conv_op': 'torch.nn.modules.conv.Conv2d',
            'kernel_sizes': [[3, 3], [3, 3], [3, 3], [3, 3]],
            'strides': [[2, 2], [2, 2], [2, 2], [2, 2]],
            'n_conv_per_stage': [2, 2, 2, 2],
            'n_conv_per_stage_decoder': [2, 2, 2],
            'conv_bias': False,
            'norm_op': 'torch.nn.modules.batchnorm.BatchNorm2d',
            'norm_op_kwargs': {},
            'dropout_op': None,
            'dropout_op_kwargs': {},
            'nonlin': 'torch.nn.modules.activation.ReLU',
            'nonlin_kwargs': {'inplace': True},
            'deep_supervision': False,
            'nonlin_first': False,
        }
    }
    return config


def _convert_sync_bn_to_bn(module):
    """Recursively replace all SyncBatchNorm with BatchNorm2d."""
    for name, child in module.named_children():
        if isinstance(child, nn.SyncBatchNorm):
            bn = nn.BatchNorm2d(
                child.num_features,
                eps=child.eps,
                momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats,
            )
            if child.affine:
                bn.weight = child.weight
                bn.bias = child.bias
            bn.running_mean = child.running_mean
            bn.running_var = child.running_var
            bn.num_batches_tracked = child.num_batches_tracked
            setattr(module, name, bn)
        else:
            _convert_sync_bn_to_bn(child)


# DINOv3 embed_dim per model variant
DINOV3_EMBED_DIMS = {
    "dinounet_s": 384,
    "dinounet_b": 768,
    "dinounet_l": 1024,
}


class DinoUNetMaskModel(nn.Module):
    """
    Drop-in replacement for maskModel that uses DinoUNet with DINOv3 ViT-L/16 encoder.

    Interface:
        Input:  (B, 3, H, W) - RGB image, normalized
        Output: tuple of:
            - masks: (B, 3, H, W) in [0, 255] scale
            - global_feat: (B, embed_dim) CLS token features from DINOv3 backbone
    """
    def __init__(self, config):
        super(DinoUNetMaskModel, self).__init__()

        dinov3_pretrained_path = config.get(
            "dinov3PretrainedPath",
            "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
        )
        dinov3_model_name = config.get("dinov3ModelName", "dinounet_l")
        self.embed_dim = DINOV3_EMBED_DIMS[dinov3_model_name]

        network_config = _get_dinounet_network_config()

        self.maskNet = DinoUNet(
            network_config=network_config,
            input_channels=3,
            num_classes=3,
            dinov3_pretrained_path=dinov3_pretrained_path,
            dinov3_model_name=dinov3_model_name,
            deep_supervision=False,
            return_global_features=True,
        )

        # Convert SyncBatchNorm to BatchNorm2d for single-GPU training
        _convert_sync_bn_to_bn(self.maskNet)

    def forward(self, x, return_features=False):
        """
        Args:
            x: (B, 3, H, W) normalized RGB image
            return_features: when True, also return DinoUNet encoder skip features.
        Returns:
            masks: (B, 3, H, W) mask predictions scaled to [0, 255]
            global_feat: (B, embed_dim) DINOv3 CLS token features
        """
        if return_features:
            skips, global_feat = self.maskNet.encoder(x)
            logits = self.maskNet.decoder(skips)
            masks = torch.sigmoid(logits) * 255.0
            return masks, global_feat, skips

        logits, global_feat = self.maskNet(x)
        masks = torch.sigmoid(logits) * 255.0
        return masks, global_feat
