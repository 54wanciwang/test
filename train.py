import os
import torch
from torch.utils.data import DataLoader
import numpy as np
from src import Logger, train_mask_model
from transformers import optimization
from tqdm import tqdm
import time
import wandb
from test import test_model
import torch.nn.functional as F
from models import maskModel, CDModel
from src import compute_channel_confusion, move_to_device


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
COMPACT_EVIDENCE_MIGRATION = {
    "image": ("image",),
    "source": ("source",),
    "target": ("target",),
    "background": ("background",),
    "geo": ("pos", "scale"),
    "corr": ("delta", "product", "rot"),
}
PRUNED_EVIDENCE_MIGRATION = {name: (name,) for name in EVIDENCE_NAMES}


def _is_compact_evidence_v2(_config):
    return (
        _config.get("compact_evidence_v2", False)
        or _config.get("num_evidence_components") == len(COMPACT_EVIDENCE_NAMES)
    )


def _is_shape_pruned_evidence(_config):
    return (
        not _is_compact_evidence_v2(_config)
        and _config.get("num_evidence_components") == len(EVIDENCE_NAMES)
    )


def _migrate_component_logits(
        old_tensor,
        target_names=COMPACT_EVIDENCE_NAMES,
        migration=COMPACT_EVIDENCE_MIGRATION,
        source_names=LEGACY_EVIDENCE_NAMES,
):
    if old_tensor.size(1) != len(source_names):
        return None
    migrated = old_tensor.new_zeros(old_tensor.size(0), len(target_names))
    for new_idx, name in enumerate(target_names):
        old_indices = [source_names.index(old_name) for old_name in migration[name]]
        migrated[:, new_idx] = old_tensor[:, old_indices].mean(dim=1)
    return migrated


def _migrate_expert_input_weight(
        old_weight,
        target_names=COMPACT_EVIDENCE_NAMES,
        migration=COMPACT_EVIDENCE_MIGRATION,
        source_names=LEGACY_EVIDENCE_NAMES,
):
    component_dim = old_weight.size(1) // len(source_names)
    if component_dim * len(source_names) != old_weight.size(1):
        return None
    old_segments = old_weight.view(old_weight.size(0), len(source_names), component_dim)
    new_segments = []
    for name in target_names:
        old_indices = [source_names.index(old_name) for old_name in migration[name]]
        new_segments.append(old_segments[:, old_indices, :].mean(dim=1))
    return torch.stack(new_segments, dim=1).reshape(old_weight.size(0), -1)


def _load_resume_checkpoint(model, checkpoint_path, compact_evidence_v2, shape_pruned_evidence, logger):
    if not checkpoint_path:
        return
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint and not any(
        isinstance(key, str) and key.startswith("maskNet.") for key in checkpoint.keys()
    ):
        checkpoint = checkpoint["model"]
    model_state = model.state_dict()
    load_state = {}
    migrated_keys = []
    skipped_shape = []
    skipped_missing = []
    for key, value in checkpoint.items():
        if key not in model_state:
            skipped_missing.append(key)
            continue
        target = model_state[key]
        if target.shape == value.shape:
            load_state[key] = value
            continue
        migrated = None
        if compact_evidence_v2:
            if key in ("router.type_evidence_logits", "router.moe.expert_component_logits"):
                migrated = _migrate_component_logits(value)
            elif key.startswith("router.moe.experts.") and key.endswith("seq.0.weight"):
                migrated = _migrate_expert_input_weight(value)
        elif shape_pruned_evidence:
            if key in ("router.type_evidence_logits", "router.moe.expert_component_logits"):
                migrated = _migrate_component_logits(
                    value,
                    target_names=EVIDENCE_NAMES,
                    migration=PRUNED_EVIDENCE_MIGRATION,
                )
            elif key.startswith("router.moe.experts.") and key.endswith("seq.0.weight"):
                migrated = _migrate_expert_input_weight(
                    value,
                    target_names=EVIDENCE_NAMES,
                    migration=PRUNED_EVIDENCE_MIGRATION,
                )
        if migrated is not None and migrated.shape == target.shape:
            load_state[key] = migrated
            migrated_keys.append(key)
        else:
            skipped_shape.append((key, tuple(value.shape), tuple(target.shape)))
    missing, unexpected = model.load_state_dict(load_state, strict=False)
    logger.info(f"Loaded checkpoint: {checkpoint_path}")
    logger.info(
        f"Checkpoint load summary: loaded={len(load_state)}, migrated={len(migrated_keys)}, "
        f"missing_after_partial_load={len(missing)}, unexpected={len(unexpected)}, "
        f"shape_skipped={len(skipped_shape)}, missing_skipped={len(skipped_missing)}"
    )
    if migrated_keys:
        logger.info("Migrated evidence keys: " + ", ".join(migrated_keys[:20]))
    if skipped_shape:
        preview = "; ".join([f"{k}:{old}->{new}" for k, old, new in skipped_shape[:10]])
        logger.info(f"Shape-skipped checkpoint keys: {preview}")


def _apply_compact_finetune_freeze(model, _config, logger):
    if not _config.get("freeze_for_compact_evidence_finetune", False):
        return
    for param in model.parameters():
        param.requires_grad_(False)
    prefixes = tuple(
        _config.get(
            "compact_finetune_trainable_prefixes",
            ("router.", "type_head.", "linear_classify1.", "linear_classify2."),
        )
    )
    trainable = 0
    frozen = 0
    for name, param in model.named_parameters():
        if name.startswith(prefixes):
            param.requires_grad_(True)
            trainable += param.numel()
        else:
            frozen += param.numel()
    logger.info(
        "Compact evidence fine-tune freeze enabled: "
        f"trainable_params={trainable}, frozen_params={frozen}, prefixes={prefixes}"
    )


def _init_expert_usage_meter(classes, num_of_experts):
    return {
        str(i): np.zeros(num_of_experts, dtype=np.float64)
        for i in range(1, classes + 1)
    }


def _update_expert_usage_meter(usage_by_qtype, gate_prob, question_types):
    if gate_prob is None:
        return
    expert_indices = torch.argmax(gate_prob, dim=-1).detach().cpu().tolist()
    for expert_idx, question_type in zip(expert_indices, question_types):
        usage_by_qtype[str(question_type)][int(expert_idx)] += 1


def _log_expert_usage(logger, usage_by_qtype, prefix):
    logger.info(f"{prefix} expert usage (per Q-type):")
    for qt in sorted(usage_by_qtype.keys(), key=int):
        counts = usage_by_qtype[qt]
        total = counts.sum()
        if total <= 0:
            logger.info(f"  Q{qt}: no samples")
            continue
        dist = " | ".join(
            [f"E{idx}:{count / total:.3f}" for idx, count in enumerate(counts)]
        )
        logger.info(f"  Q{qt}: {dist}")


def _log_component_scales(logger, model, prefix):
    router = getattr(model, "router", None)
    if router is None or not hasattr(router, "get_component_scale"):
        return
    component_scale = router.get_component_scale()
    if component_scale is None:
        return
    component_scale = component_scale.detach().cpu()
    component_names = getattr(
        router,
        "evidence_names",
        ("source", "target", "background", "image", "delta", "product"),
    )
    logger.info(f"{prefix} expert evidence preference scales:")
    for expert_idx, scales in enumerate(component_scale):
        names = component_names[: scales.shape[0]]
        scale_str = " | ".join(
            [
                f"{name}:{scales[name_idx].item():.3f}"
                for name_idx, name in enumerate(names)
            ]
        )
        logger.info(f"  E{expert_idx}: {scale_str}")


def _init_evidence_meter(classes, num_components):
    return {
        str(i): {
            "count": 0,
            "demand_sum": np.zeros(num_components, dtype=np.float64),
            "actual_dist_sum": np.zeros(num_components, dtype=np.float64),
            "actual_raw_sum": np.zeros(num_components, dtype=np.float64),
        }
        for i in range(1, classes + 1)
    }


def _update_evidence_meter(meter, outputs, question_types):
    demand = outputs.get("evidence_demand")
    actual = outputs.get("expert_input_weight")
    if demand is None:
        return
    demand_np = demand.detach().cpu().float().numpy()
    actual_np = None
    if actual is not None:
        actual_np = actual.detach().cpu().float().clamp_min(0).numpy()
    for idx, question_type in enumerate(question_types):
        qt = str(question_type)
        if qt not in meter:
            continue
        meter[qt]["count"] += 1
        meter[qt]["demand_sum"] += demand_np[idx]
        if actual_np is not None:
            raw = actual_np[idx]
            meter[qt]["actual_raw_sum"] += raw
            denom = raw.sum()
            if denom > 0:
                meter[qt]["actual_dist_sum"] += raw / denom


def _format_evidence_dist(names, values):
    return " | ".join(
        [f"{name}:{values[idx]:.3f}" for idx, name in enumerate(names)]
    )


def _log_evidence_meter(logger, meter, evidence_names, prefix):
    logger.info(f"{prefix} evidence demand by Q-type:")
    for qt in sorted(meter.keys(), key=int):
        item = meter[qt]
        if item["count"] <= 0:
            logger.info(f"  Q{qt}: no samples")
            continue
        avg = item["demand_sum"] / item["count"]
        logger.info(f"  Q{qt}: {_format_evidence_dist(evidence_names, avg)}")

    logger.info(f"{prefix} actual expert input evidence distribution by Q-type:")
    for qt in sorted(meter.keys(), key=int):
        item = meter[qt]
        if item["count"] <= 0:
            logger.info(f"  Q{qt}: no samples")
            continue
        avg = item["actual_dist_sum"] / item["count"]
        raw_avg = item["actual_raw_sum"] / item["count"]
        logger.info(f"  Q{qt}: {_format_evidence_dist(evidence_names, avg)}")
        logger.info(f"  Q{qt} raw: {_format_evidence_dist(evidence_names, raw_avg)}")


def _question_types_to_labels(question_types, device):
    if isinstance(question_types, torch.Tensor):
        values = [str(item) for item in question_types.detach().cpu().tolist()]
    elif isinstance(question_types, str):
        values = [question_types]
    else:
        values = [str(item) for item in question_types]
    labels = [int(value) - 1 for value in values]
    return torch.tensor(labels, dtype=torch.long, device=device)


def train(_config, train_dataset, val_dataset, test_dataset, device, question_vocab):
    use_wandb = _config['use_wandb']
    wandb_step, wandb_epoch = None, None
    if use_wandb:
        wandb.login(key=_config["wandbKey"])
        wandb_epoch = None
        wandb_step = wandb.init(
            config=_config,
            project=_config["project"] + "_steps",
            name=_config["wandbName"],
            job_type=_config["job_type"],
            reinit=True,
        )
    start = time.time()
    use_moe = _config['MoE']
    textHead = _config["textHead"]
    imageHead = _config["imageHead"]
    trainText = _config["trainText"]
    trainImg = _config["trainImg"]
    image_size = _config["image_resize"]
    batch_size = _config["batch_size"]
    oneStep = _config["one_step"]
    opts = _config["opts"]
    num_epochs = _config["num_epochs"]
    learning_rate = _config["learning_rate"]
    saveDir = _config["saveDir"]
    miniStep = _config["steps"]
    is_scheduler = _config["scheduler"]
    num_workers = _config["num_workers"]
    pin_memory = _config["pin_memory"]
    persistent_workers = _config["persistent_workers"]
    max_train_batches = int(_config.get("max_train_batches", 0) or 0)
    max_val_batches = int(_config.get("max_val_batches", 0) or 0)
    classes = _config["question_classes"]
    num_of_experts = _config["EXPERTS"]
    use_type_supervision = _config.get("use_type_supervision", False)
    type_loss_weight = _config.get("type_loss_weight", 0.0)
    evidence_loss_weight = _config.get("evidence_loss_weight", 0.0)
    step_moe_loss = 0
    if not os.path.isdir(saveDir):
        os.makedirs(saveDir)
    log_file_name = (
            saveDir + "log-" + time.strftime("%Y%m%d-%H%M%S", time.localtime()) + ".log"
    )
    logger = Logger(log_file_name)
    logger.info(f"saveDir: {saveDir}")
    bestVal = 9999999
    bestAcc = 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=max(batch_size, 2),
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )

    optimizer_mask = None
    if oneStep:
        model = CDModel(
            _config,
            question_vocab.getVocab(),
            input_size=image_size,
            textHead=textHead,
            imageHead=imageHead,
            trainText=trainText,
            trainImg=trainImg,
        )
        _load_resume_checkpoint(
            model,
            _config.get("resume_from"),
            _is_compact_evidence_v2(_config),
            _is_shape_pruned_evidence(_config),
            logger,
        )
        _apply_compact_finetune_freeze(model, _config, logger)
        if opts:
            maskNet_params = [p for p in model.maskNet.parameters() if p.requires_grad]
            maskNet_ids = {id(p) for p in model.maskNet.parameters()}
            other_params = [
                p
                for p in model.parameters()
                if id(p) not in maskNet_ids
                if p.requires_grad
            ]
            optimizer_mask = (
                torch.optim.Adam(maskNet_params, lr=_config.get("mask_learning_rate", 1e-3))
                if len(maskNet_params) > 0
                else None
            )

            optimizer = torch.optim.Adam(
                other_params,
                lr=learning_rate,
                weight_decay=_config["weight_decay"],
            )
        else:
            optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=learning_rate,
                weight_decay=_config["weight_decay"],
            )
            if _config["opt"] == "SGD":
                optimizer = torch.optim.SGD(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=learning_rate,
                    weight_decay=_config["weight_decay"],
                    momentum=0.9,
                )
    else:
        mask_model = maskModel(_config).to(device)
        train_mask_model(
            _config,
            mask_model,
            train_loader,
            len(train_dataset),
            val_loader,
            len(val_dataset),
            device,
            logger,
        )
        model = CDModel(
            _config,
            question_vocab.getVocab(),
            input_size=image_size,
            textHead=textHead,
            imageHead=imageHead,
            trainText=trainText,
            trainImg=trainImg,
        )
        _load_resume_checkpoint(
            model,
            _config.get("resume_from"),
            _is_compact_evidence_v2(_config),
            _is_shape_pruned_evidence(_config),
            logger,
        )
        for param in model.maskNet.parameters():
            param.requires_grad = False
        _apply_compact_finetune_freeze(model, _config, logger)
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=learning_rate,
            weight_decay=_config["weight_decay"],
        )

    scheduler = None
    mask_scheduler = None
    if is_scheduler:
        lr_end = _config["end_learning_rate"]
        if _config["CosineAnnealingLR"]:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer=optimizer, T_max=num_epochs, eta_min=lr_end
            )
        elif _config["warmUp"]:
            scheduler = optimization.get_polynomial_decay_schedule_with_warmup(
                optimizer,
                num_warmup_steps=5,
                num_training_steps=num_epochs,
                lr_end=lr_end,
                power=2,
            )
        if oneStep and opts and optimizer_mask is not None:
            mask_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer=optimizer_mask, T_max=num_epochs, eta_min=_config.get("end_learning_rate", 1e-6)
            )

    criterion = torch.nn.CrossEntropyLoss()
    mask_loss_weight = _config.get("mask_loss_weight", 0.3)
    (
        trainLoss,
        trainAccLoss,
        trainMaeLoss,
        trainRmseLoss,
        trainMoeLoss,
        valLoss,
        valAccLoss,
        valMaeLoss,
        valRmseLoss,
        valMoeLoss,
        trainTypeLoss,
        valTypeLoss,
        trainEvidenceLoss,
        valEvidenceLoss,
        acc,
    ) = ([], [], [], [], [], [], [], [], [], [], [], [], [], [], [])

    accPerQuestionType = {str(i): [] for i in range(1, classes + 1)}
    logger.info(
        f"Started training... total epoch: {num_epochs}, batch-size: {int(batch_size * miniStep)}, step: {miniStep}"
    )
    called = False
    model.to(device)
    evidence_names = getattr(getattr(model, "router", None), "evidence_names", tuple(f"e{i}" for i in range(_config.get("num_evidence_components", 9))))
    steps = 0
    for epoch in range(num_epochs):
        # train
        model.train()
        accLoss, maeLoss, rmseLoss, moeLoss, typeLoss, evidenceLoss, expert_count = 0, 0, 0, 0, 0, 0, np.zeros(num_of_experts)
        train_seen = 0
        train_evidence_meter = _init_evidence_meter(classes, len(evidence_names))
        logger.info(f"Epoch {epoch}")
        t1 = time.time()
        if oneStep and epoch >= _config["thread_epoch"] and not called:
            called = True
            for param in model.maskNet.parameters():
                param.requires_grad = False
        for i, data in tqdm(
                enumerate(train_loader, 0),
                total=len(train_loader),
                ncols=100,
                mininterval=1,
        ):
            if max_train_batches > 0 and i >= max_train_batches:
                break
            if len(data) == 6:
                question, answer, image, type_str, mask, image_original = data
            else:
                question, answer, image, type_str, mask = data
                image_original = None
            train_seen += image.shape[0]
            question = move_to_device(question, device)
            outputs = model(
                image.to(device),
                question,
                mask.to(device),
                epoch=epoch,
                question_type=type_str,
                image_original=image_original.to(device) if image_original is not None else None,
            )
            main_logits = outputs["main_logits"]
            pred_mask = outputs["predict_mask"]
            prob = outputs["gate_prob"]
            moe_loss = outputs["importance_loss"]
            evidence_loss = outputs.get("evidence_loss")
            if evidence_loss is None:
                evidence_loss = torch.zeros((), device=device)
            _update_evidence_meter(train_evidence_meter, outputs, type_str)
            answer = answer.to(device)
            type_labels = _question_types_to_labels(type_str, device)
            type_logits = outputs.get("type_logits")
            if use_type_supervision and type_logits is not None:
                type_loss = criterion(type_logits, type_labels)
            else:
                type_loss = torch.zeros((), device=device)
            mae = F.l1_loss(mask.to(device), pred_mask)
            mse = F.mse_loss(mask.to(device), pred_mask)
            rmse = torch.sqrt(mse)
            acc_loss = criterion(main_logits, answer)

            loss = (
                mask_loss_weight * rmse
                + (1 - mask_loss_weight) * acc_loss
                + moe_loss
                + type_loss_weight * type_loss
                + evidence_loss_weight * evidence_loss
            )
            # The ground truth of mask has not been normalized. (Which is intuitively weird)
            # This may be modified in future versions, but currently this method works better than directly normalizing the mask
            if not _config['normalize']:
                mae = mae / 255
                rmse = rmse / 255
            step_acc = acc_loss.cpu().item()
            step_mae = mae.cpu().item()
            step_rmse = rmse.cpu().item()
            step_type_loss = type_loss.detach().cpu().item()
            step_evidence_loss = evidence_loss.detach().cpu().item()
            step_moe_loss = 0.0
            if use_moe:
                step_moe_loss = moe_loss.cpu().item()
            if prob is not None:
                # expert_stats = torch.argmax(prob, dim=-1).cpu().unique(return_counts=True)[1].numpy()
                indices = torch.argmax(prob, dim=-1).cpu()
                counts = torch.bincount(indices, minlength=num_of_experts)
                expert_stats = counts.numpy()
                expert_count = expert_count + expert_stats
            if epoch == 0 and use_wandb:
                wandb_step.log(
                    {
                        "step loss": step_rmse + step_mae + step_acc + type_loss_weight * step_type_loss + evidence_loss_weight * step_evidence_loss,
                        "step acc loss": step_acc,
                        "step mae loss": step_mae,
                        "step rmse loss": step_rmse,
                        "step type loss": step_type_loss,
                        "step evidence loss": step_evidence_loss,
                        "moe balance loss": step_moe_loss
                    },
                    step=steps,
                )
            steps += 1
            accLoss += step_acc * image.shape[0]
            maeLoss += step_mae * image.shape[0]
            rmseLoss += step_rmse * image.shape[0]
            moeLoss += step_moe_loss * image.shape[0]
            typeLoss += step_type_loss * image.shape[0]
            evidenceLoss += step_evidence_loss * image.shape[0]
            # --------------------- L1 ---------------------------
            if _config["L1Reg"]:
                L1_reg = 0
                for param in model.parameters():
                    L1_reg += torch.sum(torch.abs(param))
                loss = (loss + L1_reg * 1e-7) / miniStep
            # -----------------------------------------------------
            else:
                loss = loss / miniStep
            loss.backward()
            if (i + 1) % miniStep == 0:
                if oneStep and opts and optimizer_mask is not None and epoch < _config["thread_epoch"]:
                    optimizer_mask.step()
                    optimizer_mask.zero_grad()
                optimizer.step()
                optimizer.zero_grad()

        train_denom = max(train_seen, 1)
        trainAccLoss.append(accLoss / train_denom)
        trainMaeLoss.append(maeLoss / train_denom)
        trainRmseLoss.append(rmseLoss / train_denom)
        trainMoeLoss.append(moeLoss / train_denom)
        trainTypeLoss.append(typeLoss / train_denom)
        trainEvidenceLoss.append(evidenceLoss / train_denom)
        trainLoss.append(
            trainAccLoss[epoch]
            + trainRmseLoss[epoch]
            + trainMaeLoss[epoch]
            + trainMoeLoss[epoch]
            + type_loss_weight * trainTypeLoss[epoch]
            + evidence_loss_weight * trainEvidenceLoss[epoch]
        )
        t2 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_msg = (
            f"Training: epoch {epoch}, samples: {train_seen}, train loss: {trainLoss[epoch]:.5f}, acc loss : {trainAccLoss[epoch]:.5f}, "
            f"mae loss: {trainMaeLoss[epoch]:.5f}, rmse loss: {trainRmseLoss[epoch]:.5f}, "
            f"type loss: {trainTypeLoss[epoch]:.5f}, evidence loss: {trainEvidenceLoss[epoch]:.5f}, lr: {lr}\n"
            f"Expert count: {expert_count}, MoE loss : {trainMoeLoss[epoch]:.5f}"
        )
        logger.info(train_msg)
        _log_evidence_meter(logger, train_evidence_meter, evidence_names, "Train")
        if use_wandb:
            wandb_step.finish()

        if epoch == 0 and use_wandb:
            wandb_epoch = wandb.init(
                config=_config,
                project=_config["project"],
                name=_config["wandbName"],
                job_type=_config["job_type"],
                reinit=True,
            )
        if use_wandb:
            train_metrics = {
                "train loss": trainLoss[epoch],
                "train acc loss": trainAccLoss[epoch],
                "train mae loss": trainMaeLoss[epoch],
                "train rmse loss": trainRmseLoss[epoch],
                "train moe loss": trainMoeLoss[epoch],
                "train type loss": trainTypeLoss[epoch],
                "train evidence loss": trainEvidenceLoss[epoch],
                "learning rate": lr,
                "train time cost": t2 - t1,
            }
            wandb_epoch.log(train_metrics, step=epoch)
        if is_scheduler:
            scheduler.step()
            if oneStep and opts and mask_scheduler is not None and epoch < _config["thread_epoch"]:
                mask_scheduler.step()
        # --------------------validation-------------------
        v1 = time.time()
        logger.info(f"Validation:")
        with torch.no_grad():
            model.eval()
            accLoss, maeLoss, rmseLoss, moeLoss, typeLoss, evidenceLoss, expert_count = 0, 0, 0, 0, 0, 0, np.zeros(num_of_experts)
            val_seen = 0
            # Per-channel mask metrics accumulators: [source, target, background]
            val_tp = np.zeros(3)
            val_fp = np.zeros(3)
            val_fn = np.zeros(3)
            expert_usage_by_qtype = _init_expert_usage_meter(classes, num_of_experts)
            val_evidence_meter = _init_evidence_meter(classes, len(evidence_names))

            countQuestionType = {str(i): 0 for i in range(1, classes + 1)}
            rightAnswerByQuestionType = {str(i): 0 for i in range(1, classes + 1)}

            for i, data in tqdm(
                    enumerate(val_loader, 0),
                    total=len(val_loader),
                    ncols=100,
                    mininterval=1,
            ):
                if max_val_batches > 0 and i >= max_val_batches:
                    break
                if len(data) == 6:
                    question, answer, image, type_str, mask, image_original = data
                else:
                    question, answer, image, type_str, mask = data
                    image_original = None
                val_seen += image.shape[0]
                question = move_to_device(question, device)
                outputs = model(
                    image.to(device),
                    question,
                    mask.to(device),
                    question_type=type_str,
                    image_original=image_original.to(device) if image_original is not None else None,
                )
                main_logits = outputs["main_logits"]
                pred_mask = outputs["predict_mask"]
                prob = outputs["gate_prob"]
                moe_loss = outputs["importance_loss"]
                evidence_loss = outputs.get("evidence_loss")
                if evidence_loss is None:
                    evidence_loss = torch.zeros((), device=device)
                _update_evidence_meter(val_evidence_meter, outputs, type_str)
                answer = answer.to(device)
                type_labels = _question_types_to_labels(type_str, device)
                type_logits = outputs.get("type_logits")
                if use_type_supervision and type_logits is not None:
                    type_loss = criterion(type_logits, type_labels)
                else:
                    type_loss = torch.zeros((), device=device)
                mae = F.l1_loss(mask.to(device), pred_mask)
                mse = F.mse_loss(mask.to(device), pred_mask)
                rmse = torch.sqrt(mse)

                if prob is not None:
                    indices = torch.argmax(prob, dim=-1).cpu()
                    counts = torch.bincount(indices, minlength=num_of_experts)
                    expert_stats = counts.numpy()
                    expert_count = expert_count + expert_stats
                    _update_expert_usage_meter(expert_usage_by_qtype, prob, type_str)

                # The ground truth of mask has not been normalized. (Which is intuitively weird)
                # This may be modified in future versions, but currently this method works better than directly normalizing the mask
                if not _config['normalize']:
                    mae = mae / 255
                    rmse = rmse / 255
                if use_moe:
                    moeLoss += moe_loss.cpu().item() * image.shape[0]
                acc_loss = criterion(main_logits, answer)
                accLoss += acc_loss.cpu().item() * image.shape[0]
                maeLoss += mae.cpu().item() * image.shape[0]
                rmseLoss += rmse.cpu().item() * image.shape[0]
                typeLoss += type_loss.detach().cpu().item() * image.shape[0]
                evidenceLoss += evidence_loss.detach().cpu().item() * image.shape[0]

                # Per-channel mask metrics (Dice/IoU)
                tp, fp, fn = compute_channel_confusion(
                    mask.to(device) / 255.0,
                    pred_mask / 255.0,
                    threshold=0.5,
                    channels=(0, 1, 2),
                )
                val_tp += tp
                val_fp += fp
                val_fn += fn

                answer = answer.cpu().numpy()
                pred = np.argmax(main_logits.cpu().detach().numpy(), axis=1)

                for j in range(answer.shape[0]):
                    countQuestionType[type_str[j]] += 1
                    if answer[j] == pred[j]:
                        rightAnswerByQuestionType[type_str[j]] += 1

            val_denom = max(val_seen, 1)
            valAccLoss.append(accLoss / val_denom)
            valMaeLoss.append(maeLoss / val_denom)
            valRmseLoss.append(rmseLoss / val_denom)
            valMoeLoss.append(moeLoss / val_denom)
            valTypeLoss.append(typeLoss / val_denom)
            valEvidenceLoss.append(evidenceLoss / val_denom)
            valLoss.append(
                valAccLoss[epoch]
                + valRmseLoss[epoch]
                + valMaeLoss[epoch]
                + type_loss_weight * valTypeLoss[epoch]
                + evidence_loss_weight * valEvidenceLoss[epoch]
            )
            if valLoss[epoch] < bestVal:
                bestVal = valLoss[epoch]
                # torch.save(model, f"{saveDir}bestValiLoss.pth")
                torch.save(model.state_dict(), f"{saveDir}bestValLoss.pth")
            logger.info(
                f"Epoch {epoch}, val samples: {val_seen}, val loss: {valLoss[epoch]:.5f}, acc loss : {valAccLoss[epoch]:.5f}, "
                f"mae loss: {valMaeLoss[epoch]:.5f}, rmse loss: {valRmseLoss[epoch]:.5f}, "
                f"type loss: {valTypeLoss[epoch]:.5f}, evidence loss: {valEvidenceLoss[epoch]:.5f}, "
                f"Expert count: {expert_count}, MoE loss : {valMoeLoss[epoch]:.5f}"
            )
            # Log per-channel mask metrics
            channel_names = ["Source", "Target", "Background"]
            logger.info("Val Mask Metrics:")
            for ch in range(3):
                dice = 2 * val_tp[ch] / (2 * val_tp[ch] + val_fp[ch] + val_fn[ch] + 1e-8)
                iou = val_tp[ch] / (val_tp[ch] + val_fp[ch] + val_fn[ch] + 1e-8)
                logger.info(f"  {channel_names[ch]:12s} - Dice: {dice:.4f}, IoU: {iou:.4f}")

            _log_expert_usage(logger, expert_usage_by_qtype, "Val")
            _log_component_scales(logger, model, "Val")
            _log_evidence_meter(logger, val_evidence_meter, evidence_names, "Val")

            numQuestions = 0
            numRightQuestions = 0
            logger.info("Acc:")
            subclassAcc = {}
            for type_str in countQuestionType.keys():
                if countQuestionType[type_str] > 0:
                    accPerQuestionType[type_str].append(
                        rightAnswerByQuestionType[type_str]
                        * 1.0
                        / countQuestionType[type_str]
                    )
                else:
                    accPerQuestionType[type_str].append(0)
                numQuestions += countQuestionType[type_str]
                numRightQuestions += rightAnswerByQuestionType[type_str]
                subclassAcc[type_str] = tuple(
                    (countQuestionType[type_str], accPerQuestionType[type_str][epoch])
                )
            logger.info(
                "\t".join(
                    [
                        f"{key}({subclassAcc[key][0]}) : {subclassAcc[key][1]:.5f}"
                        for key in subclassAcc.keys()
                    ]
                )
            )

            # ave acc
            acc.append(numRightQuestions * 1.0 / numQuestions)
            if acc[epoch] > bestAcc:
                bestAcc = acc[epoch]
                torch.save(model.state_dict(), f"{saveDir}bestValAcc.pth")
            AA = 0
            for key in subclassAcc.keys():
                if use_wandb:
                    wandb_epoch.log(
                        {"val " + key + " acc": subclassAcc[key][1]}, step=epoch
                    )
                AA += subclassAcc[key][1]
            AA = AA / len(subclassAcc)

            v2 = time.time()
            logger.info(f"overall acc: {acc[epoch]:.5f}\taverage acc: {AA:.5f}")
            if use_wandb:
                wandb_epoch.log(
                    {
                        "val overall acc": acc[epoch],
                        "val average acc": AA,
                        "val loss": valLoss[epoch],
                        "val acc loss": valAccLoss[epoch],
                        "val mae loss": valMaeLoss[epoch],
                        "val rmse loss": valRmseLoss[epoch],
                        "val moe loss": valMoeLoss[epoch],
                        "val type loss": valTypeLoss[epoch],
                        "val evidence loss": valEvidenceLoss[epoch],
                        "validation time cost": v2 - v1,
                    },
                    step=epoch,
                )
        torch.save(model.state_dict(), f"{saveDir}lastValModel.pth")
    if _config.get("skip_final_test", False):
        logger.info("Skipping final test because skip_final_test=True")
    else:
        test_model(
            _config,
            model,
            test_loader,
            len(test_dataset),
            device,
            logger,
            wandb_epoch,
            num_epochs,
        )
    end = time.time()
    logger.info(f"time used: {end - start} s")

    return model
