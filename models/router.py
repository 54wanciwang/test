import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision import models
from .modules import CrossAttention
from torch import softmax
import math
import os


LEGACY_EVIDENCE_NAMES = (
    "source",
    "target",
    "background",
    "image",
    "delta",
    "product",
    "pos",
    "scale",
    "shape",
    "rot",
)

EVIDENCE_NAMES = (
    "source",
    "target",
    "background",
    "image",
    "delta",
    "product",
    "pos",
    "scale",
    "rot",
)

COMPACT_EVIDENCE_NAMES = (
    "image",
    "source",
    "target",
    "background",
    "geo",
    "corr",
)


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ConvBN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return self.net(x)


class DirectionalSelectiveBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.branch_sq = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.branch_h = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.branch_v = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.branch_d = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        gate_in = out_channels * 4
        hidden = max(gate_in // 4, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_in, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 4, kernel_size=1),
        )

    def forward(self, x):
        reduced = self.reduce(x)
        fs = self.branch_sq(reduced)
        fh = self.branch_h(reduced)
        fv = self.branch_v(reduced)
        fd = self.branch_d(reduced)
        gates = torch.softmax(self.gate(torch.cat((fs, fh, fv, fd), dim=1)), dim=1)
        fused = (
            fs * gates[:, 0:1]
            + fh * gates[:, 1:2]
            + fv * gates[:, 2:3]
            + fd * gates[:, 3:4]
        )
        return F.silu(fused + reduced)


class OrientationEncoder(nn.Module):
    def __init__(self, directions=4, dropout=0.1, head_dropout=None):
        super().__init__()
        if head_dropout is None:
            head_dropout = dropout
        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.block1 = DirectionalSelectiveBlock(32, 64, stride=2)
        self.block2 = DirectionalSelectiveBlock(64, 128, stride=2)
        self.block3 = DirectionalSelectiveBlock(128, 128, stride=1)
        self.dropout = nn.Dropout(dropout)
        self.dir_head = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(64, directions),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        fmap = self.block3(x)
        vec = F.adaptive_avg_pool2d(fmap, 1).flatten(1)
        vec = self.dropout(vec)
        direction = torch.softmax(self.dir_head(vec), dim=-1)
        return fmap, vec, direction


class RSOERotEvidence(nn.Module):
    """
    Rotation-Aware Selective Orientation Encoder for the rot evidence token.

    It follows the validated standalone rotation module: crop source/target regions
    from RGB image with their masks, encode both crops with a shared orientation
    encoder, then build direction-difference and cyclic-shift rotation evidence.
    """

    def __init__(
            self,
            output_dim,
            directions=4,
            crop_size=96,
            padding_ratio=0.15,
            mask_threshold=0.5,
            dropout=0.15,
            directional_dropout=0.1,
            pretrained_path=None,
            dense_temperature=10.0,
            use_hard_crop_mask=False,
    ):
        super().__init__()
        self.directions = directions
        self.crop_size = crop_size
        self.padding_ratio = padding_ratio
        self.mask_threshold = mask_threshold
        self.dense_temperature = dense_temperature
        self.use_hard_crop_mask = use_hard_crop_mask
        self.encoder = OrientationEncoder(
            directions=directions,
            dropout=directional_dropout,
            head_dropout=dropout,
        )
        raw_dim = 128 * 8 + directions * 4 + 1
        self.rot_token_proj = nn.Sequential(
            nn.LayerNorm(raw_dim),
            nn.Linear(raw_dim, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
        )
        self._load_pretrained(pretrained_path)

    def _load_pretrained(self, pretrained_path):
        if not pretrained_path or not os.path.exists(pretrained_path):
            return
        state = torch.load(pretrained_path, map_location="cpu")
        state = state.get("model", state)
        own_state = self.state_dict()
        matched = {}
        matched_params = 0
        total_params = sum(value.numel() for value in own_state.values())
        for key, value in state.items():
            if key.startswith("dir_encoder."):
                key = "encoder." + key[len("dir_encoder."):]
            elif key.startswith("fusion."):
                key = "rot_token_proj." + key[len("fusion."):]
            if not (key.startswith("encoder.") or key.startswith("rot_token_proj.")):
                continue
            if key in own_state and own_state[key].shape == value.shape:
                matched[key] = value
                matched_params += value.numel()
        if matched and matched_params / max(total_params, 1) >= 0.5:
            self.load_state_dict(matched, strict=False)

    def _prepare_crop_mask(self, mask):
        mask = mask.detach().float().clamp(0.0, 1.0)
        if self.use_hard_crop_mask:
            binary = mask > self.mask_threshold
            if not bool(torch.any(binary).item()) and float(mask.max().item()) > 0:
                binary = mask >= (mask.max() * 0.5)
            return binary.to(dtype=mask.dtype)
        return mask

    def _bbox_from_mask(self, mask):
        binary = mask.detach() > self.mask_threshold
        if not bool(torch.any(binary).item()) and float(mask.detach().max().item()) > 0:
            binary = mask.detach() >= (mask.detach().max() * 0.5)
        height, width = mask.shape
        if not bool(torch.any(binary).item()):
            side = max(8, min(height, width) // 4)
            cy, cx = height // 2, width // 2
            y0 = max(0, cy - side // 2)
            x0 = max(0, cx - side // 2)
            return y0, x0, min(height, y0 + side), min(width, x0 + side)

        ys, xs = torch.where(binary)
        y0 = int(ys.min().item())
        y1 = int(ys.max().item()) + 1
        x0 = int(xs.min().item())
        x1 = int(xs.max().item()) + 1
        return y0, x0, y1, x1

    def _crop_inputs(self, image, source_mask, target_mask):
        image = image.float().clamp(0.0, 1.0)
        source_mask = source_mask.float().clamp(0.0, 1.0)
        target_mask = target_mask.float().clamp(0.0, 1.0)

        batch, _, height, width = image.shape
        mask_height, mask_width = source_mask.shape[-2:]
        scale_y = float(height) / float(mask_height)
        scale_x = float(width) / float(mask_width)
        source_inputs = []
        target_inputs = []
        for idx in range(batch):
            pair_outputs = []
            for mask in (source_mask[idx, 0], target_mask[idx, 0]):
                y0, x0, y1, x1 = self._bbox_from_mask(mask)
                box_h = max(1, y1 - y0)
                box_w = max(1, x1 - x0)
                pad_y = int(math.ceil(box_h * self.padding_ratio))
                pad_x = int(math.ceil(box_w * self.padding_ratio))
                y0p = max(0, y0 - pad_y)
                y1p = min(mask_height, y1 + pad_y)
                x0p = max(0, x0 - pad_x)
                x1p = min(mask_width, x1 + pad_x)
                y0i = max(0, min(height - 1, int(math.floor(y0p * scale_y))))
                y1i = max(y0i + 1, min(height, int(math.ceil(y1p * scale_y))))
                x0i = max(0, min(width - 1, int(math.floor(x0p * scale_x))))
                x1i = max(x0i + 1, min(width, int(math.ceil(x1p * scale_x))))
                crop_rgb = image[idx:idx + 1, :, y0i:y1i, x0i:x1i]
                crop_mask_base = self._prepare_crop_mask(mask)
                mask_at_image = F.interpolate(
                    crop_mask_base.view(1, 1, mask_height, mask_width),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                )
                crop_mask = mask_at_image[:, :, y0i:y1i, x0i:x1i]
                crop_rgb = F.interpolate(
                    crop_rgb,
                    size=(self.crop_size, self.crop_size),
                    mode="bilinear",
                    align_corners=False,
                )
                crop_mask = F.interpolate(
                    crop_mask,
                    size=(self.crop_size, self.crop_size),
                    mode="bilinear",
                    align_corners=False,
                )
                pair_outputs.append(torch.cat([crop_rgb.squeeze(0), crop_mask.squeeze(0)], dim=0))
            source_inputs.append(pair_outputs[0])
            target_inputs.append(pair_outputs[1])
        return torch.stack(source_inputs, dim=0), torch.stack(target_inputs, dim=0)

    def _dense_match(self, source_map, target_map):
        source_tokens = source_map.flatten(2).transpose(1, 2)
        target_tokens = target_map.flatten(2).transpose(1, 2)
        source_norm = F.normalize(source_tokens, dim=-1)
        target_norm = F.normalize(target_tokens, dim=-1)
        sim = torch.bmm(source_norm, target_norm.transpose(1, 2))
        weights = torch.softmax(sim * self.dense_temperature, dim=-1)
        aligned_target = torch.bmm(weights, target_tokens)
        source_pooled = source_tokens.mean(dim=1)
        aligned_pooled = aligned_target.mean(dim=1)
        match_score = sim.max(dim=-1).values.mean(dim=1, keepdim=True)
        return source_pooled, aligned_pooled, match_score

    def forward(self, image, source_mask, target_mask):
        source_input, target_input = self._crop_inputs(image, source_mask, target_mask)
        source_map, source_vec, source_dir = self.encoder(source_input)
        target_map, target_vec, target_dir = self.encoder(target_input)
        source_pooled, aligned_target, match_score = self._dense_match(source_map, target_map)
        cycles = []
        for shift in range(self.directions):
            cycles.append(
                (source_dir * torch.roll(target_dir, shifts=-shift, dims=1)).sum(dim=1, keepdim=True)
            )
        cycle_corr = torch.cat(cycles, dim=1)
        rot_raw = torch.cat(
            [
                source_vec,
                target_vec,
                torch.abs(source_vec - target_vec),
                source_vec * target_vec,
                source_dir,
                target_dir,
                torch.abs(source_dir - target_dir),
                cycle_corr,
                source_pooled,
                aligned_target,
                torch.abs(source_pooled - aligned_target),
                source_pooled * aligned_target,
                match_score,
            ],
            dim=1,
        )
        return self.rot_token_proj(rot_raw)


class Expert(nn.Module):
    def __init__(self, input_dim, emb_size):
        super().__init__()

        self.seq = nn.Sequential(
            nn.Linear(input_dim, emb_size),
            nn.SiLU(),
            nn.Linear(emb_size, emb_size),
        )

    def forward(self, x):
        return self.seq(x)


# Mixture of Experts
class MoE(nn.Module):
    def __init__(self, config, experts, top, emb_size, w_importance=0.01):
        super().__init__()
        self.attConfig = config["attnConfig"]
        self.use_soft_evidence_preference = config.get("use_soft_evidence_preference", False)
        self.num_components = config.get(
            "num_evidence_components",
            len(EVIDENCE_NAMES) if self.use_soft_evidence_preference else 4,
        )
        self.component_dim = emb_size // 4
        expert_input_dim = (
            self.component_dim * self.num_components
            if self.use_soft_evidence_preference
            else emb_size
        )
        self.experts = nn.ModuleList([Expert(expert_input_dim, emb_size) for _ in range(experts)])
        self.num_experts = experts
        self.top = top
        self.crossAtt = CrossAttention(
            self.attConfig["embed_size"],
            self.attConfig["heads"],
            self.attConfig["attn_dropout"],
        )
        self.gate = nn.Linear(emb_size, experts)
        self.noise = nn.Linear(emb_size, experts)  # add noise to gate
        self.w_importance = w_importance  # expert balance(for loss)
        self.use_question_prior_router = config.get("use_question_prior_router", False)
        self.routing_prior_strength = config.get("routing_prior_strength", 0.8)
        self.question_prior_temperature = config.get("question_prior_temperature", 1.0)
        self.question_prior_warmup_epochs = config.get("question_prior_warmup_epochs", 0)
        self.center_question_prior = config.get("center_question_prior", False)
        self.use_global_router = config.get("use_global_router", False)
        self.use_component_prior = config.get("use_component_prior", False)
        self.component_prior_strength = config.get("component_prior_strength", 0.2)
        if self.use_global_router:
            self.global_router = nn.Sequential(
                nn.Linear(emb_size, emb_size),
                nn.LayerNorm(emb_size),
                nn.SiLU(),
            )
        else:
            self.global_router = None
        if self.use_question_prior_router:
            self.question_router = nn.Sequential(
                nn.LayerNorm(emb_size),
                nn.Linear(emb_size, emb_size),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(emb_size, experts),
            )
            nn.init.zeros_(self.question_router[-1].weight)
            nn.init.zeros_(self.question_router[-1].bias)
        else:
            self.question_router = None
        if self.use_soft_evidence_preference:
            self.expert_component_logits = nn.Parameter(
                torch.zeros(experts, self.num_components)
            )
        else:
            self.register_parameter("expert_component_logits", None)

    def _expand_question_features(self, q, x_shape):
        if q.dim() == 2 and len(x_shape) == 2:
            return q
        if q.dim() == 2 and len(x_shape) == 3:
            return (
                q.unsqueeze(1)
                .expand(-1, x_shape[1], -1)
                .reshape(-1, q.size(-1))
            )
        if q.dim() == 3:
            return q.reshape(-1, q.size(-1))
        raise ValueError(f"Unsupported question tensor shape: {tuple(q.shape)}")

    def _compute_prior_strength(self, epoch):
        if not self.use_question_prior_router:
            return 0.0
        if self.question_prior_warmup_epochs <= 0:
            return self.routing_prior_strength
        if epoch is None:
            return self.routing_prior_strength
        warmup_ratio = min(float(epoch + 1) / float(self.question_prior_warmup_epochs), 1.0)
        return self.routing_prior_strength * warmup_ratio

    def _compute_gate_prob(self, x_flat, q_expanded, question_component_pref=None, epoch=None):
        router_context = self.global_router(x_flat) if self.global_router is not None else x_flat
        att = self.crossAtt(router_context.unsqueeze(1), q_expanded.unsqueeze(1)).squeeze(1)
        gate_logits = self.gate(att)
        if self.question_router is not None:
            question_logits = self.question_router(q_expanded)
            if self.center_question_prior:
                question_logits = question_logits - question_logits.mean(dim=-1, keepdim=True)
            question_logits = question_logits / self.question_prior_temperature
            gate_logits = gate_logits + self._compute_prior_strength(epoch) * question_logits
        if (
            self.use_component_prior
            and question_component_pref is not None
            and self.expert_component_logits is not None
        ):
            expert_component_pref = self.get_component_pref()
            compatibility_logits = question_component_pref @ expert_component_pref.t()
            gate_logits = gate_logits + self.component_prior_strength * compatibility_logits

        if self.training:
            noise = torch.randn_like(gate_logits) * nn.functional.softplus(
                self.noise(att)
            )
            gate_logits = gate_logits + noise
        gate_prob = softmax(gate_logits, dim=-1)
        return gate_prob

    def get_component_pref(self):
        if self.expert_component_logits is None:
            return None
        return softmax(self.expert_component_logits, dim=-1)

    def get_component_scale(self):
        if self.expert_component_logits is None:
            return None
        return self.num_components * self.get_component_pref()

    def _run_sparse_experts(self, x_flat, top_weights, top_index):
        top_weights = top_weights.view(-1)
        top_index = top_index.view(-1)

        expanded_x = (
            x_flat.unsqueeze(1)
            .expand(x_flat.size(0), self.top, x_flat.size(-1))
            .reshape(-1, x_flat.size(-1))
        )
        y = torch.zeros_like(expanded_x)

        for expert_i, expert_model in enumerate(self.experts):
            expert_mask = top_index == expert_i
            x_expert = expanded_x[expert_mask]
            if x_expert.numel() == 0:
                continue
            y_expert = expert_model(x_expert)

            add_index = expert_mask.nonzero().flatten()
            y = y.index_add(dim=0, index=add_index, source=y_expert)

        top_weights = top_weights.view(-1, 1).expand(-1, expanded_x.size(-1))
        y = y * top_weights
        y = y.view(-1, self.top, expanded_x.size(-1))
        return y.sum(dim=1)

    def _run_dense_experts(self, components, top_weights, top_index):
        if components.dim() != 3 or components.size(1) != self.num_components:
            raise ValueError(
                f"Expected components with shape (batch, {self.num_components}, dim), got {tuple(components.shape)}"
            )
        component_scale = self.get_component_scale().view(
            1, self.num_experts, self.num_components, 1
        )
        expert_inputs = components.unsqueeze(1) * component_scale
        expert_inputs = expert_inputs.reshape(
            components.size(0), self.num_experts, -1
        )

        expert_outputs = torch.stack(
            [expert(expert_inputs[:, expert_i, :]) for expert_i, expert in enumerate(self.experts)],
            dim=1,
        )
        gather_index = top_index.unsqueeze(-1).expand(-1, -1, expert_outputs.size(-1))
        selected_outputs = expert_outputs.gather(dim=1, index=gather_index)
        return (selected_outputs * top_weights.unsqueeze(-1)).sum(dim=1)

    def forward(self, x, q, components=None, question_component_pref=None, epoch=None):  # x: (batch,seq_len,emb)
        x_shape = x.shape
        x_flat = x.reshape(-1, x_shape[-1])  # (batch*seq_len,emb)
        q_expanded = self._expand_question_features(q, x_shape)
        component_pref_expanded = None
        if question_component_pref is not None:
            component_pref_expanded = self._expand_question_features(
                question_component_pref, x_shape
            )
        gate_prob = self._compute_gate_prob(
            x_flat,
            q_expanded,
            question_component_pref=component_pref_expanded,
            epoch=epoch,
        )

        # top expert
        top_weights, top_index = torch.topk(gate_prob, k=self.top,
                                            dim=-1)  # top_weights: (batch*seq_len,top), top_index: (batch*seq_len,top)
        top_weights = softmax(top_weights, dim=-1)
        component_scale = self.get_component_scale()
        selected_component_scale = None
        if component_scale is not None:
            selected_component_scale = (
                component_scale[top_index] * top_weights.unsqueeze(-1)
            ).sum(dim=1)
        if self.use_soft_evidence_preference and components is not None:
            y = self._run_dense_experts(components, top_weights, top_index)
        else:
            if self.use_soft_evidence_preference:
                raise ValueError("components must be provided when use_soft_evidence_preference is enabled")
            y = self._run_sparse_experts(x_flat, top_weights, top_index)

        # experts balance loss
        # https://arxiv.org/pdf/1701.06538 BALANCING EXPERT UTILIZATION
        importance = gate_prob.sum(dim=0)
        importance_loss = self.w_importance * (torch.std(importance) / torch.mean(importance)) ** 2
        router_aux = {
            "top_index": top_index,
            "top_weights": top_weights,
            "expert_component_scale": component_scale,
            "selected_component_scale": selected_component_scale,
        }
        return y.view(x_shape), gate_prob, importance_loss, router_aux


class RouterGate(nn.Module):
    def __init__(
            self,
            config,
    ):
        super(RouterGate, self).__init__()
        self.config = config
        self.embed_size = self.config["FUSION_IN"]
        self.attConfig = self.config["attnConfig"]
        self.output = int(self.attConfig["embed_size"] / 4)
        experts = self.config["EXPERTS"]
        top = self.config["TOP"]
        self.compact_evidence_v2 = (
            self.config.get("compact_evidence_v2", False)
            or self.config.get("num_evidence_components") == len(COMPACT_EVIDENCE_NAMES)
        )
        self.compact_use_all_evidence = self.config.get("compact_use_all_evidence", True)
        if self.compact_evidence_v2:
            self.evidence_names = COMPACT_EVIDENCE_NAMES
            self.num_components = len(self.evidence_names)
            self.config["num_evidence_components"] = self.num_components
        else:
            self.evidence_names = EVIDENCE_NAMES
            self.num_components = self.config.get("num_evidence_components", len(self.evidence_names))

        if self.num_components != len(self.evidence_names):
            raise ValueError(
                f"Expected {len(self.evidence_names)} evidence components, got {self.num_components}"
            )
        self.moe = MoE(config, experts, top, self.attConfig["embed_size"])
        self.question_classes = self.config.get("question_classes", 14)
        self.evidence_temperature_start = self.config.get("evidence_temperature_start", 1.0)
        self.evidence_temperature_end = self.config.get("evidence_temperature_end", 0.6)
        self.evidence_temperature_anneal_epochs = self.config.get(
            "evidence_temperature_anneal_epochs",
            15,
        )
        self.evidence_full_epochs = self.config.get("evidence_full_epochs", 5)
        self.evidence_top8_epochs = self.config.get("evidence_top8_epochs", 15)
        self.evidence_mid_top_m = self.config.get("evidence_mid_top_m", 8)
        self.evidence_final_top_m = self.config.get("evidence_final_top_m", 6)
        self.evidence_eval_top_m = self.config.get("evidence_eval_top_m", 6)
        default_entropy_target = 3.0 if self.compact_evidence_v2 else 4.0
        default_fallback_index = self.evidence_names.index("image")
        self.evidence_entropy_target = self.config.get(
            "evidence_entropy_target",
            default_entropy_target,
        )
        self.evidence_fallback_index = self.config.get(
            "evidence_fallback_index",
            default_fallback_index,
        )
        self.mask_floor = self.config.get("mask_floor", 0.1)
        self.geometry_use_hard_mask = self.config.get("geometry_use_hard_mask", True)
        self.geometry_mask_threshold = self.config.get("geometry_mask_threshold", 0.5)
        self.geometry_morph_kernel = self.config.get("geometry_morph_kernel", 3)
        self.geometry_morph_min_neighbors = self.config.get("geometry_morph_min_neighbors", 2)
        self.evidence_eps = 1e-6
        self.type_evidence_logits = nn.Parameter(self._init_type_evidence_prior())
        self.linerImg = nn.Linear(self.attConfig["embed_size"], self.output)
        if self.compact_evidence_v2:
            feature_channels = self.config.get("compact_feature_channels", [64, 128, 256, 512])
            self.compact_pool_scales = tuple(self.config.get("compact_pool_scales", (2, 3)))
            pool_dim = sum(int(feature_channels[idx]) for idx in self.compact_pool_scales)
            self.regionProjector = self._make_geo_projector(pool_dim)
            self.geoProjector = self._make_geo_projector(19)
            self.corrProjector = self._make_geo_projector(29)
            self.corr_feature_scale = self.config.get("corr_feature_scale", 3)
            self.corr_roi_size = self.config.get("corr_roi_size", 8)
            self.corr_temperature = self.config.get("corr_temperature", 1.0)
            self.corr_topk = self.config.get("corr_topk", 5)
            self.corr_bbox_threshold = self.config.get("corr_bbox_threshold", 0.1)
            self.corr_bbox_padding = self.config.get("corr_bbox_padding", 0.15)
        else:
            self.cnnEncoder = resnet18(weights=models.ResNet18_Weights.DEFAULT)
            num_ftrs = self.cnnEncoder.fc.in_features
            self.cnnEncoder.fc = torch.nn.Linear(num_ftrs, self.output)
            self.cnnEncoder.conv1 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.posProjector = self._make_geo_projector(8)
            self.scaleProjector = self._make_geo_projector(6)
            self.rotEncoder = RSOERotEvidence(
                output_dim=self.output,
                directions=self.config.get("rsoe_direction_bins", 4),
                crop_size=self.config.get("rsoe_crop_size", 96),
                padding_ratio=self.config.get("rsoe_bbox_padding", 0.15),
                mask_threshold=self.config.get("rsoe_mask_threshold", 0.5),
                dropout=self.config.get("rsoe_dropout", 0.15),
                directional_dropout=self.config.get("rsoe_directional_dropout", 0.1),
                pretrained_path=self.config.get("rsoe_pretrained_path"),
                dense_temperature=self.config.get("rsoe_dense_temperature", 10.0),
                use_hard_crop_mask=self.config.get("rsoe_use_hard_crop_mask", False),
            )
        self.out = nn.Linear(int(self.embed_size * 2), self.embed_size)

    def _make_geo_projector(self, input_dim):
        return nn.Sequential(
            nn.Linear(input_dim, self.output),
            nn.LayerNorm(self.output),
            nn.SiLU(),
        )

    def _init_type_evidence_prior(self):
        prior = torch.zeros(self.question_classes, len(self.evidence_names))

        def add(q_type, names, value):
            row = q_type - 1
            for name in names:
                prior[row, self.evidence_names.index(name)] += value

        if self.compact_evidence_v2:
            add(1, ("image", "background", "source", "target"), 1.0)
            add(2, ("image", "source", "target", "background"), 1.2)
            add(3, ("image", "source", "target"), 1.0)
            add(4, ("geo", "source", "image"), 1.5)
            add(5, ("geo", "source", "image"), 1.5)
            add(6, ("geo", "target", "image"), 1.5)
            add(7, ("geo", "target", "image"), 1.5)
            add(8, ("geo", "target", "image"), 1.5)
            add(9, ("geo", "target", "image"), 1.5)
            add(10, ("geo", "corr", "source", "target"), 1.6)
            add(11, ("geo", "corr", "source", "target"), 1.6)
            add(12, ("geo", "corr", "source", "target"), 1.6)
            add(13, ("geo", "corr", "source", "target"), 1.6)
            add(14, ("corr", "geo", "source", "target"), 1.8)
        else:
            add(1, ("image", "background", "source", "target"), 1.0)
            add(2, ("image", "source", "target", "background"), 1.2)
            add(3, ("image", "source", "target"), 1.0)
            add(4, ("pos", "source", "image"), 1.5)
            add(5, ("pos", "source", "image"), 1.5)
            add(6, ("pos", "target", "image"), 1.5)
            add(7, ("pos", "target", "image"), 1.5)
            add(8, ("scale", "target", "image"), 1.5)
            add(9, ("scale", "target", "image"), 1.5)
            add(10, ("pos", "source", "target", "delta"), 1.6)
            add(11, ("pos", "source", "target", "delta"), 1.6)
            add(12, ("scale", "source", "target", "delta"), 1.6)
            add(13, ("scale", "source", "target", "delta"), 1.6)
            add(14, ("rot", "source", "target", "delta"), 1.8)
        prior[:, self.evidence_names.index("image")] += 0.4
        return prior

    def _evidence_temperature(self, epoch):
        if not self.training:
            return self.evidence_temperature_end
        if epoch is None or self.evidence_temperature_anneal_epochs <= 0:
            return self.evidence_temperature_end
        ratio = min(float(epoch) / float(self.evidence_temperature_anneal_epochs), 1.0)
        return (
            self.evidence_temperature_start
            + ratio * (self.evidence_temperature_end - self.evidence_temperature_start)
        )

    def _top_m_for_epoch(self, epoch):
        if self.compact_evidence_v2 and self.compact_use_all_evidence:
            return self.num_components
        if not self.training:
            return min(self.evidence_eval_top_m, self.num_components)
        if epoch is None or epoch < self.evidence_full_epochs:
            return self.num_components
        if epoch < self.evidence_top8_epochs:
            return min(self.evidence_mid_top_m, self.num_components)
        return min(self.evidence_final_top_m, self.num_components)

    def _clean_mask(self, mask):
        mask = mask.float().clamp(0.0, 1.0)
        return ((mask - self.mask_floor) / (1.0 - self.mask_floor)).clamp(0.0, 1.0)

    def _geometry_mask(self, mask):
        mask = self._clean_mask(mask)
        if not self.geometry_use_hard_mask:
            return mask

        work = mask.detach()
        flat = work.flatten(1)
        max_value = flat.max(dim=1).values.view(-1, 1, 1, 1)
        binary = work > self.geometry_mask_threshold
        empty = binary.flatten(1).sum(dim=1).view(-1, 1, 1, 1) == 0
        fallback = work >= (max_value * 0.5)
        binary = torch.where(empty & (max_value > 0), fallback, binary).to(dtype=mask.dtype)

        kernel = int(self.geometry_morph_kernel or 0)
        min_neighbors = int(self.geometry_morph_min_neighbors or 0)
        if kernel > 1 and min_neighbors > 1:
            if kernel % 2 == 0:
                kernel += 1
            neighbor_count = F.avg_pool2d(
                binary,
                kernel_size=kernel,
                stride=1,
                padding=kernel // 2,
            ) * float(kernel * kernel)
            cleaned = binary * (neighbor_count >= float(min_neighbors)).to(dtype=mask.dtype)
            cleaned_empty = cleaned.flatten(1).sum(dim=1).view(-1, 1, 1, 1) == 0
            binary = torch.where(cleaned_empty, binary, cleaned)
        return binary

    def _mask_stats(self, mask):
        mask = self._geometry_mask(mask)
        batch, _, height, width = mask.shape
        device = mask.device
        dtype = mask.dtype
        eps = self.evidence_eps
        y_coords = torch.linspace(0, 1, height, device=device, dtype=dtype).view(1, 1, height, 1)
        x_coords = torch.linspace(0, 1, width, device=device, dtype=dtype).view(1, 1, 1, width)

        mass = mask.sum(dim=(-2, -1))
        area = mass / float(height * width)
        valid = mass > eps
        cx = (mask * x_coords).sum(dim=(-2, -1)) / (mass + eps)
        cy = (mask * y_coords).sum(dim=(-2, -1)) / (mass + eps)
        cx = torch.where(valid, cx, torch.full_like(cx, 0.5))
        cy = torch.where(valid, cy, torch.full_like(cy, 0.5))

        dx = x_coords - cx.view(batch, 1, 1, 1)
        dy = y_coords - cy.view(batch, 1, 1, 1)
        mu20 = (mask * dx * dx).sum(dim=(-2, -1)) / (mass + eps)
        mu02 = (mask * dy * dy).sum(dim=(-2, -1)) / (mass + eps)
        mu11 = (mask * dx * dy).sum(dim=(-2, -1)) / (mass + eps)
        angle = 0.5 * torch.atan2(2 * mu11, mu20 - mu02 + eps)
        angle = torch.where(valid, angle, torch.zeros_like(angle))

        trace = mu20 + mu02
        det = mu20 * mu02 - mu11 * mu11
        discriminant = torch.clamp(trace * trace - 4 * det, min=0.0)
        sqrt_disc = torch.sqrt(discriminant + eps)
        lam1 = (trace + sqrt_disc) / 2
        lam2 = (trace - sqrt_disc) / 2
        eccentricity = torch.sqrt(
            torch.clamp(1.0 - lam2 / (lam1 + eps), min=0.0, max=1.0)
        )
        eccentricity = torch.where(valid, eccentricity, torch.zeros_like(eccentricity))
        active_x = (mask.sum(dim=-2) > eps).to(dtype)
        active_y = (mask.sum(dim=-1) > eps).to(dtype)
        bbox_w = active_x.sum(dim=-1) / float(width)
        bbox_h = active_y.sum(dim=-1) / float(height)

        return {
            "cx": cx,
            "cy": cy,
            "area": area,
            "angle": angle,
            "ecc": eccentricity,
            "bbox_w": bbox_w,
            "bbox_h": bbox_h,
        }

    def _build_geometry_components(self, source, target, image_rgb):
        soft_s = self._mask_stats(source)
        soft_t = self._mask_stats(target)

        dx = soft_t["cx"] - soft_s["cx"]
        dy = soft_t["cy"] - soft_s["cy"]
        pos_raw = torch.cat(
            [
                soft_s["cx"],
                soft_s["cy"],
                soft_t["cx"],
                soft_t["cy"],
                dx,
                dy,
                torch.abs(dx),
                torch.abs(dy),
            ],
            dim=1,
        )

        area_diff = soft_t["area"] - soft_s["area"]
        area_ratio = soft_t["area"] / (soft_s["area"] + self.evidence_eps)
        area_ratio = torch.clamp(area_ratio, min=0.01, max=100.0)
        scale_raw = torch.cat(
            [
                soft_s["area"],
                soft_t["area"],
                area_diff,
                torch.abs(area_diff),
                area_ratio,
                torch.log(area_ratio),
            ],
            dim=1,
        )

        rot = self.rotEncoder(image_rgb, source, target)

        return (
            self.posProjector(pos_raw),
            self.scaleProjector(scale_raw),
            rot,
        )

    def _pool_feature(self, feat, mask):
        if mask.shape[-2:] != feat.shape[-2:]:
            mask = F.interpolate(mask, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        mask = self._clean_mask(mask).to(dtype=feat.dtype)
        pooled = (feat * mask).sum(dim=(-2, -1))
        denom = mask.sum(dim=(-2, -1)).clamp_min(self.evidence_eps)
        return pooled / denom

    def _build_region_component(self, mask_features, mask):
        pooled = []
        for scale_idx in self.compact_pool_scales:
            pooled.append(self._pool_feature(mask_features[scale_idx], mask))
        return self.regionProjector(torch.cat(pooled, dim=1))

    def _build_compact_geo_component(self, source, target):
        soft_s = self._mask_stats(source)
        soft_t = self._mask_stats(target)
        dx = soft_t["cx"] - soft_s["cx"]
        dy = soft_t["cy"] - soft_s["cy"]
        angle_diff = soft_t["angle"] - soft_s["angle"]

        area_ratio = torch.clamp(
            soft_t["area"] / (soft_s["area"] + self.evidence_eps),
            min=0.01,
            max=100.0,
        )
        width_ratio = torch.clamp(
            soft_t["bbox_w"] / (soft_s["bbox_w"] + self.evidence_eps),
            min=0.01,
            max=100.0,
        )
        height_ratio = torch.clamp(
            soft_t["bbox_h"] / (soft_s["bbox_h"] + self.evidence_eps),
            min=0.01,
            max=100.0,
        )
        geo_raw = torch.cat(
            [
                soft_s["cx"],
                soft_s["cy"],
                soft_t["cx"],
                soft_t["cy"],
                dx,
                dy,
                soft_s["area"],
                soft_t["area"],
                torch.log(area_ratio),
                soft_s["bbox_w"],
                soft_s["bbox_h"],
                soft_t["bbox_w"],
                soft_t["bbox_h"],
                torch.log(width_ratio),
                torch.log(height_ratio),
                soft_s["ecc"],
                soft_t["ecc"],
                torch.sin(2 * angle_diff),
                torch.cos(2 * angle_diff),
            ],
            dim=1,
        )
        return self.geoProjector(geo_raw)

    def _bbox_from_mask(self, mask):
        binary = mask > self.corr_bbox_threshold
        if not bool(torch.any(binary).item()) and float(mask.detach().max().item()) > 0:
            binary = mask >= (mask.detach().max() * 0.5)
        height, width = mask.shape
        if not bool(torch.any(binary).item()):
            return 0, 0, height, width
        ys, xs = torch.where(binary)
        y0 = int(ys.min().item())
        y1 = int(ys.max().item()) + 1
        x0 = int(xs.min().item())
        x1 = int(xs.max().item()) + 1
        box_h = max(1, y1 - y0)
        box_w = max(1, x1 - x0)
        pad_y = int(math.ceil(box_h * self.corr_bbox_padding))
        pad_x = int(math.ceil(box_w * self.corr_bbox_padding))
        y0 = max(0, y0 - pad_y)
        y1 = min(height, y1 + pad_y)
        x0 = max(0, x0 - pad_x)
        x1 = min(width, x1 + pad_x)
        return y0, x0, max(y1, y0 + 1), max(x1, x0 + 1)

    def _crop_resize(self, tensor, box):
        y0, x0, y1, x1 = box
        crop = tensor[:, y0:y1, x0:x1].unsqueeze(0)
        return F.interpolate(
            crop,
            size=(self.corr_roi_size, self.corr_roi_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    def _roi_grid_coords(self, box, fmap_hw, device, dtype):
        y0, x0, y1, x1 = box
        height, width = fmap_hw
        ys = torch.linspace(y0 + 0.5, y1 - 0.5, self.corr_roi_size, device=device, dtype=dtype)
        xs = torch.linspace(x0 + 0.5, x1 - 0.5, self.corr_roi_size, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        gx = gx / max(width - 1, 1) * 2.0 - 1.0
        gy = gy / max(height - 1, 1) * 2.0 - 1.0
        return torch.stack([gx, gy], dim=-1).reshape(-1, 2)

    def _weighted_mean_std(self, values, weights):
        weights = weights / weights.sum().clamp_min(self.evidence_eps)
        mean = (values * weights.unsqueeze(-1)).sum(dim=0)
        var = ((values - mean).pow(2) * weights.unsqueeze(-1)).sum(dim=0)
        return mean, torch.sqrt(var.clamp_min(0.0) + self.evidence_eps)

    def _weighted_affine(self, source_xy, target_xy, weights):
        weights = weights / weights.sum().clamp_min(self.evidence_eps)
        ones = torch.ones(source_xy.size(0), 1, device=source_xy.device, dtype=source_xy.dtype)
        x_aug = torch.cat([source_xy, ones], dim=1)
        sqrt_w = torch.sqrt(weights.clamp_min(self.evidence_eps)).unsqueeze(1)
        xw = x_aug * sqrt_w
        yw = target_xy * sqrt_w
        reg = torch.eye(3, device=source_xy.device, dtype=source_xy.dtype) * 1e-4
        beta = torch.linalg.solve(xw.t() @ xw + reg, xw.t() @ yw)
        pred = x_aug @ beta
        residual = torch.sqrt((((pred - target_xy).pow(2).sum(dim=1)) * weights).sum().clamp_min(0.0) + self.evidence_eps)
        return beta, residual

    def _corr_stats_for_pair(self, feat, source_mask, target_mask):
        feat = feat.float()
        channels, height, width = feat.shape
        source_box = self._bbox_from_mask(source_mask)
        target_box = self._bbox_from_mask(target_mask)

        src_feat = self._crop_resize(feat, source_box)
        tgt_feat = self._crop_resize(feat, target_box)
        src_mask = self._crop_resize(source_mask.unsqueeze(0), source_box).flatten().clamp(0.0, 1.0)
        tgt_mask = self._crop_resize(target_mask.unsqueeze(0), target_box).flatten().clamp(0.0, 1.0)

        src_tokens = F.normalize(src_feat.flatten(1).t(), dim=1)
        tgt_tokens = F.normalize(tgt_feat.flatten(1).t(), dim=1)
        logits = (src_tokens @ tgt_tokens.t()) / math.sqrt(float(channels))
        logits = logits / max(self.corr_temperature, 1e-6)
        logits = logits + torch.log(tgt_mask.clamp_min(1e-4)).unsqueeze(0)
        corr = torch.softmax(logits, dim=1)

        src_w = src_mask.clamp_min(0.0)
        if float(src_w.sum().item()) <= self.evidence_eps:
            src_w = torch.ones_like(src_w)
        src_w = src_w / src_w.sum().clamp_min(self.evidence_eps)

        src_xy = self._roi_grid_coords(source_box, (height, width), feat.device, feat.dtype)
        tgt_xy = self._roi_grid_coords(target_box, (height, width), feat.device, feat.dtype)
        matched_xy = corr @ tgt_xy
        flow = matched_xy - src_xy

        max_corr = corr.max(dim=1).values
        entropy = -(corr * torch.log(corr.clamp_min(1e-8))).sum(dim=1) / math.log(float(corr.size(1)))
        k = min(self.corr_topk, corr.size(1))
        topk_mean = corr.topk(k, dim=1).values.mean(dim=1)
        conf_mean = (max_corr * src_w).sum()
        conf_std = torch.sqrt(((max_corr - conf_mean).pow(2) * src_w).sum().clamp_min(0.0) + self.evidence_eps)
        entropy_mean = (entropy * src_w).sum()
        topk_mean_w = (topk_mean * src_w).sum()

        flow_mean, flow_std = self._weighted_mean_std(flow, src_w)
        flow_norm = torch.linalg.norm(flow, dim=1, ord=2)
        flow_norm_mean = (flow_norm * src_w).sum().view(1)
        flow_norm_std = torch.sqrt(((flow_norm - flow_norm_mean).pow(2) * src_w).sum().clamp_min(0.0) + self.evidence_eps).view(1)

        beta, residual = self._weighted_affine(src_xy, matched_xy, src_w)
        a11 = beta[0, 0]
        a12 = beta[1, 0]
        a21 = beta[0, 1]
        a22 = beta[1, 1]
        bx = beta[2, 0]
        by = beta[2, 1]
        scale_x = torch.sqrt(a11.pow(2) + a21.pow(2) + self.evidence_eps)
        scale_y = torch.sqrt(a12.pow(2) + a22.pow(2) + self.evidence_eps)
        theta = torch.atan2(a21 - a12, a11 + a22 + self.evidence_eps)
        det = a11 * a22 - a12 * a21
        trace = a11 + a22

        bbox_sw = torch.tensor((source_box[3] - source_box[1]) / max(width, 1), device=feat.device, dtype=feat.dtype)
        bbox_sh = torch.tensor((source_box[2] - source_box[0]) / max(height, 1), device=feat.device, dtype=feat.dtype)
        bbox_tw = torch.tensor((target_box[3] - target_box[1]) / max(width, 1), device=feat.device, dtype=feat.dtype)
        bbox_th = torch.tensor((target_box[2] - target_box[0]) / max(height, 1), device=feat.device, dtype=feat.dtype)

        return torch.cat(
            [
                torch.stack([conf_mean, conf_std, entropy_mean, topk_mean_w]),
                flow_mean,
                flow_std,
                flow_norm_mean,
                flow_norm_std,
                torch.stack([a11, a12, a21, a22, bx, by, residual, det, trace]),
                torch.stack([torch.sin(theta), torch.cos(theta), torch.log(scale_x), torch.log(scale_y)]),
                torch.stack([bbox_sw, bbox_sh, bbox_tw, bbox_th, bbox_tw / bbox_sw.clamp_min(self.evidence_eps), bbox_th / bbox_sh.clamp_min(self.evidence_eps)]),
            ],
            dim=0,
        )

    def _build_corr_component(self, mask_features, source, target):
        feat = mask_features[self.corr_feature_scale]
        masks = torch.cat([self._clean_mask(source), self._clean_mask(target)], dim=1)
        if masks.shape[-2:] != feat.shape[-2:]:
            masks = F.interpolate(masks, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        stats = []
        for idx in range(feat.size(0)):
            stats.append(self._corr_stats_for_pair(feat[idx], masks[idx, 0], masks[idx, 1]))
        corr_raw = torch.stack(stats, dim=0).to(dtype=feat.dtype)
        return self.corrProjector(corr_raw)

    def _plan_evidence(self, type_query, batch_size, device, dtype, epoch):
        if type_query is None:
            type_query = torch.full(
                (batch_size, self.question_classes),
                1.0 / self.question_classes,
                device=device,
                dtype=dtype,
            )
        else:
            type_query = type_query.to(device=device, dtype=dtype)
            type_query = type_query / type_query.sum(dim=-1, keepdim=True).clamp_min(self.evidence_eps)

        temperature = self._evidence_temperature(epoch)
        evidence_logits = type_query @ self.type_evidence_logits.to(device=device, dtype=dtype)
        evidence_demand = softmax(evidence_logits / temperature, dim=-1)
        top_m = self._top_m_for_epoch(epoch)
        if top_m >= self.num_components:
            evidence_mask = torch.ones_like(evidence_demand)
        else:
            _, top_indices = torch.topk(evidence_demand, k=top_m, dim=-1)
            evidence_mask = torch.zeros_like(evidence_demand)
            evidence_mask.scatter_(1, top_indices, 1.0)
            evidence_mask[:, self.evidence_fallback_index] = 1.0

        evidence_scale = self.num_components * evidence_demand * evidence_mask
        entropy = -(
            evidence_demand * torch.log(evidence_demand.clamp_min(self.evidence_eps))
        ).sum(dim=-1)
        target_entropy = math.log(float(self.evidence_entropy_target))
        evidence_loss = ((entropy - target_entropy) ** 2).mean()
        return evidence_demand, evidence_scale, evidence_mask, evidence_loss

    def forward(self, source, target, background, image, text, type_query=None, image_rgb=None, mask_features=None, epoch=None):
        if not self.compact_evidence_v2 and image_rgb is None:
            raise ValueError("RouterGate requires image_rgb to build RSOE rot evidence")
        img = self.linerImg(image)
        img = nn.SiLU()(img)
        if self.compact_evidence_v2:
            if mask_features is None:
                raise ValueError("compact_evidence_v2 requires DinoUNet mask_features")
            s = self._build_region_component(mask_features, source)
            t = self._build_region_component(mask_features, target)
            b = self._build_region_component(mask_features, background)
            geo = self._build_compact_geo_component(source, target)
            corr = self._build_corr_component(mask_features, source, target)
            components = torch.stack((img, s, t, b, geo, corr), dim=1)
        else:
            s = self.cnnEncoder(source)
            t = self.cnnEncoder(target)
            b = self.cnnEncoder(background)
            delta = torch.abs(s - t)
            product = s * t
            pos, scale, rot = self._build_geometry_components(source, target, image_rgb)
            components = torch.stack((s, t, b, img, delta, product, pos, scale, rot), dim=1)
        evidence_demand, evidence_scale, evidence_mask, evidence_loss = self._plan_evidence(
            type_query,
            batch_size=components.size(0),
            device=components.device,
            dtype=components.dtype,
            epoch=epoch,
        )
        sparse_components = components * evidence_scale.unsqueeze(-1)
        visionFeatures = torch.cat((s, t, b, img), dim=1)

        moeFeatures, gate_prob, importance_loss, moe_aux = self.moe(
            visionFeatures,
            text,
            components=sparse_components,
            question_component_pref=evidence_demand,
            epoch=epoch,
        )
        expert_input_weight = None
        selected_component_scale = moe_aux.get("selected_component_scale")
        if selected_component_scale is not None:
            expert_input_weight = evidence_scale * selected_component_scale

        evidence_info = {
            "evidence_demand": evidence_demand,
            "evidence_scale": evidence_scale,
            "evidence_mask": evidence_mask,
            "expert_input_weight": expert_input_weight,
            "top_index": moe_aux.get("top_index"),
            "top_weights": moe_aux.get("top_weights"),
            "expert_component_scale": moe_aux.get("expert_component_scale"),
            "evidence_names": self.evidence_names,
        }

        return moeFeatures, gate_prob, importance_loss, evidence_loss, evidence_info

    def get_component_scale(self):
        return self.moe.get_component_scale()
