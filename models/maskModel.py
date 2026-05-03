import torch
import torch.nn as nn
from models.imageModels.milesial_UNet import UNet


class maskModel(nn.Module):
    def __init__(
        self,
        config,
    ):
        super(maskModel, self).__init__()
        self.config = config
        mask_type = config.get("maskHead", "unet")

        if mask_type == "unet":
            self.maskNet = UNet(n_channels=3, n_classes=3, bilinear=False)
            state_dict = torch.load(config["maskModelPath"])
            del state_dict["outc.conv.weight"]
            del state_dict["outc.conv.bias"]
            self.maskNet.load_state_dict(state_dict, strict=False)
        elif mask_type in ("dinounet_l", "dinounet_b", "dinounet_s"):
            from models.maskModel_dinounet import DinoUNetMaskModel
            self.maskNet = DinoUNetMaskModel(config)
        else:
            raise ValueError(f"Unknown maskHead: {mask_type}")

    def forward(self, input_v):
        result = self.maskNet(input_v)
        if isinstance(result, tuple):
            predict_mask, _ = result
            return predict_mask
        return result
