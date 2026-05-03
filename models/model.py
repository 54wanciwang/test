import torch
import torch.nn as nn
from transformers import CLIPModel, AutoModel
from models.imageModels import UNet


class CDModel(nn.Module):
    def __init__(
            self,
            config,
            question_vocab,
            input_size,
            textHead,
            imageHead,
            trainText,
            trainImg,
    ):
        super(CDModel, self).__init__()
        self.config = config
        self.num_epochs = config["num_epochs"]
        self.question_vocab = question_vocab
        self.maskHead = config["maskHead"]
        self.textHead = textHead
        self.imageHead = imageHead
        self.imageModelPath = config["imageModelPath"]
        self.textModelPath = config["textModelPath"]
        self.fusion_in = config["FUSION_IN"]
        self.MoE = config['MoE']
        self.fusion_hidden = config["FUSION_HIDDEN"]
        self.num_classes = config["answer_number"]
        self.clipList = config["clipList"]
        self.vitList = config["vitList"]
        self.oneStep = config["one_step"]
        self.layer_outputs = {}
        self.attConfig = self.config["attnConfig"]
        self.use_dinov3_vision = config.get("use_dinov3_vision", False)
        self.compact_evidence_v2 = (
            config.get("compact_evidence_v2", False)
            or config.get("num_evidence_components") == 6
        )
        self.use_type_supervision = config.get("use_type_supervision", False)
        self.use_type_aware_evidence = config.get("use_type_aware_evidence", True)
        self.evidence_use_gt_type_train = config.get("evidence_use_gt_type_train", True)
        self.evidence_use_gt_type_eval = config.get("evidence_use_gt_type_eval", False)
        self.use_component_prior = config.get("use_component_prior", False)
        self.question_classes = config.get("question_classes", 14)
        self.num_evidence_components = config.get("num_evidence_components", 9)
        self.register_buffer(
            "image_mean",
            torch.tensor([0.3833698, 0.39640951, 0.36896593]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.21045856, 0.1946447, 0.18824594]).view(1, 3, 1, 1),
            persistent=False,
        )

        saveDir = config["saveDir"]
        from models import RouterGate
        if self.MoE:
            self.router = RouterGate(config)
        if self.maskHead:
            if not self.oneStep:
                self.maskNet = torch.load(f"{saveDir}maskModel.pth")
                for param in self.maskNet.parameters():
                    param.requires_grad = False
            else:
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

        if self.use_dinov3_vision:
            # Use DINOv3 CLS token features from the mask branch instead of CLIP vision
            visual_out = config.get("VISUAL_OUT", 1024)
            self.lineV = nn.Linear(visual_out, 768)
        elif self.imageHead == "siglip_512":
            siglip_model = AutoModel.from_pretrained(self.imageModelPath)
            self.imgModel = siglip_model.vision_model
            self.lineV = nn.Linear(768, 768)
        elif self.imageHead in self.clipList:
            clip = CLIPModel.from_pretrained(self.imageModelPath)
            self.imgModel = clip.vision_model
            self.lineV = nn.Linear(768, 768)

        if self.textHead == "siglip_512":
            siglip_model = AutoModel.from_pretrained(self.textModelPath)
            self.textModel = siglip_model.text_model
        elif self.textHead in self.clipList:
            clip = CLIPModel.from_pretrained(self.textModelPath)
            self.textModel = clip.text_model
            self.lineQ = nn.Linear(512, 768)
        if self.use_type_supervision or self.use_type_aware_evidence:
            self.type_head = nn.Sequential(
                nn.LayerNorm(self.fusion_in),
                nn.Linear(self.fusion_in, self.fusion_in),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(self.fusion_in, self.question_classes),
            )
        else:
            self.type_head = None

        self.linear_classify1 = nn.Linear(self.fusion_in, self.fusion_hidden)
        self.linear_classify2 = nn.Linear(self.fusion_hidden, self.num_classes)
        self.dropout = torch.nn.Dropout(config["DROPOUT"])
        if not trainText:
            for param in self.textModel.parameters():
                param.requires_grad = False
        if not trainImg and not self.use_dinov3_vision:
            for param in self.imgModel.parameters():
                param.requires_grad = False

    def _question_type_labels(self, question_type, batch_size, device):
        if question_type is None:
            return None
        if isinstance(question_type, str):
            values = [question_type]
        elif isinstance(question_type, torch.Tensor):
            values = [str(item) for item in question_type.detach().cpu().tolist()]
        else:
            values = [str(item) for item in question_type]
        if len(values) != batch_size:
            raise ValueError(
                f"Expected {batch_size} question types, got {len(values)}"
            )
        labels = [int(value) - 1 for value in values]
        for label in labels:
            if label < 0 or label >= self.question_classes:
                raise ValueError(
                    f"Question type label {label + 1} is outside 1..{self.question_classes}"
                )
        return torch.tensor(labels, dtype=torch.long, device=device)

    def _build_type_query(self, type_logits, question_type, batch_size, device):
        use_gt_type = (
            self.evidence_use_gt_type_train
            if self.training
            else self.evidence_use_gt_type_eval
        )
        labels = self._question_type_labels(question_type, batch_size, device)
        if use_gt_type and labels is not None:
            return torch.nn.functional.one_hot(
                labels,
                num_classes=self.question_classes,
            ).to(dtype=type_logits.dtype if type_logits is not None else torch.float32)
        if type_logits is not None:
            return torch.softmax(type_logits, dim=-1)
        return None

    def _denormalize_image(self, image):
        return (image * self.image_std + self.image_mean).clamp(0.0, 1.0)

    def forward(self, input_v, input_q, mask=None, epoch=0, question_type=None, image_original=None):
        mask_features = None
        if self.use_dinov3_vision:
            if self.compact_evidence_v2:
                predict_mask, v_global, mask_features = self.maskNet(
                    input_v,
                    return_features=True,
                )
            else:
                predict_mask, v_global = self.maskNet(input_v)
            v = self.dropout(v_global)
            v = self.lineV(v)
            v = nn.SiLU()(v)
        else:
            predict_mask = self.maskNet(input_v)
            v = self.imgModel(pixel_values=input_v)["pooler_output"]
            v = self.dropout(v)
            v = self.lineV(v)
            v = nn.SiLU()(v)
        m0 = predict_mask[:, 0, :, :].unsqueeze(1) / 255  # source
        m1 = predict_mask[:, 1, :, :].unsqueeze(1) / 255  # target
        m2 = predict_mask[:, 2, :, :].unsqueeze(1) / 255  # background
        if self.textHead == "siglip_512":
            q = self.textModel(input_ids=input_q["input_ids"])["pooler_output"]
        elif self.textHead in self.clipList:
            q = self.textModel(**input_q)["pooler_output"]
            q = self.dropout(q)
            q = self.lineQ(q)
            q = nn.SiLU()(q)
        else:
            q = self.textModel(input_q)
        type_logits = self.type_head(q) if self.type_head is not None else None
        type_query = None
        if self.use_type_aware_evidence:
            type_query = self._build_type_query(
                type_logits,
                question_type,
                batch_size=q.shape[0],
                device=q.device,
            )
        moe, gate_prob, importance_loss, evidence_loss, evidence_info = self.router(
            m0,
            m1,
            m2,
            v,
            q,
            type_query=type_query,
            image_rgb=image_original.to(device=input_v.device, dtype=input_v.dtype)
            if image_original is not None
            else self._denormalize_image(input_v),
            mask_features=mask_features,
            epoch=epoch,
        )
        x = torch.mul(moe, q)

        x = nn.SiLU()(x)
        x = self.dropout(x)
        x = self.linear_classify1(x)
        x = nn.SiLU()(x)
        x = self.dropout(x)
        main_logits = self.linear_classify2(x)

        return {
            "main_logits": main_logits,
            "predict_mask": predict_mask,
            "gate_prob": gate_prob,
            "importance_loss": importance_loss,
            "type_logits": type_logits,
            "type_query": type_query,
            "question_component_pref": evidence_info.get("evidence_demand"),
            "evidence_loss": evidence_loss,
            "evidence_demand": evidence_info.get("evidence_demand"),
            "evidence_scale": evidence_info.get("evidence_scale"),
            "evidence_mask": evidence_info.get("evidence_mask"),
            "expert_input_weight": evidence_info.get("expert_input_weight"),
            "router_top_index": evidence_info.get("top_index"),
            "router_top_weights": evidence_info.get("top_weights"),
            "evidence_names": evidence_info.get("evidence_names"),
        }
