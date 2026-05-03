import os
import torch
from torch.utils.data import DataLoader
import numpy as np
from src import Loader, SeqEncoder, ex, Logger
import torchvision.transforms as T
from tqdm import tqdm
import time
import torch.nn.functional as F
from models import CDModel
from PIL import Image
import copy
from src import compute_channel_confusion, move_to_device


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


def _save_mask_images(pred_mask, gt_mask, save_dir, batch_idx, batch_size):
    """Save predicted and ground truth masks as PNG images."""
    channel_names = ["source", "target", "background"]
    pred_np = pred_mask.cpu().numpy()
    gt_np = gt_mask.cpu().numpy()

    for j in range(pred_np.shape[0]):
        sample_idx = batch_idx * batch_size + j
        # Save per-channel predictions
        for ch, name in enumerate(channel_names):
            pred_ch = np.clip(pred_np[j, ch], 0, 255).astype(np.uint8)
            gt_ch = np.clip(gt_np[j, ch], 0, 255).astype(np.uint8)
            Image.fromarray(pred_ch).save(
                os.path.join(save_dir, f"{sample_idx:06d}_{name}_pred.png")
            )
            Image.fromarray(gt_ch).save(
                os.path.join(save_dir, f"{sample_idx:06d}_{name}_gt.png")
            )


def test_model(_config, model, test_loader, test_length, device, logger, wandb_epoch=None, epoch=0):
    v1 = time.time()
    use_wandb = _config["use_wandb"]
    use_moe = _config["MoE"]
    classes = _config["question_classes"]
    num_of_experts = _config["EXPERTS"]
    saveDir = _config["saveDir"]
    max_save_samples = _config.get("max_save_masks", 100)
    criterion = torch.nn.CrossEntropyLoss()
    evidence_names = getattr(getattr(model, "router", None), "evidence_names", tuple(f"e{i}" for i in range(_config.get("num_evidence_components", 9))))

    # Create mask output directory
    mask_save_dir = os.path.join(saveDir, "test_masks")
    os.makedirs(mask_save_dir, exist_ok=True)

    logger.info(f"Testing:")
    with torch.no_grad():
        model.eval()
        accLoss, maeLoss, rmseLoss, moeLoss, evidenceLoss, expert_count = 0, 0, 0, 0, 0, np.zeros(num_of_experts)
        # Per-channel mask metrics accumulators
        total_tp = np.zeros(3)
        total_fp = np.zeros(3)
        total_fn = np.zeros(3)
        saved_samples = 0
        expert_usage_by_qtype = _init_expert_usage_meter(classes, num_of_experts)
        test_evidence_meter = _init_evidence_meter(classes, len(evidence_names))

        countQuestionType = {str(i): 0 for i in range(1, classes + 1)}
        rightAnswerByQuestionType = {str(i): 0 for i in range(1, classes + 1)}

        for i, data in tqdm(
                enumerate(test_loader, 0),
                total=len(test_loader),
                ncols=100,
                mininterval=1,
        ):
            question, answer, image, type_str, mask, image_original = data
            question = move_to_device(question, device)
            outputs = model(
                image.to(device),
                question,
                mask.to(device),
                question_type=type_str,
                image_original=image_original.to(device),
            )
            main_logits = outputs["main_logits"]
            pred_mask = outputs["predict_mask"]
            prob = outputs["gate_prob"]
            moe_loss = outputs["importance_loss"]
            evidence_loss = outputs.get("evidence_loss")
            if evidence_loss is None:
                evidence_loss = torch.zeros((), device=device)
            _update_evidence_meter(test_evidence_meter, outputs, type_str)

            answer = answer.to(device)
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

            # Per-channel mask metrics
            gt_norm = mask.to(device) / 255.0
            pred_norm = pred_mask / 255.0
            tp, fp, fn = compute_channel_confusion(
                gt_norm,
                pred_norm,
                threshold=0.5,
                channels=(0, 1, 2),
            )
            total_tp += tp
            total_fp += fp
            total_fn += fn

            # Save predicted masks (limited to max_save_samples)
            if saved_samples < max_save_samples:
                n_to_save = min(image.shape[0], max_save_samples - saved_samples)
                _save_mask_images(
                    pred_mask[:n_to_save], mask[:n_to_save],
                    mask_save_dir, i, image.shape[0]
                )
                saved_samples += n_to_save

            acc_loss = criterion(main_logits, answer)

            accLoss += acc_loss.cpu().item() * image.shape[0]
            maeLoss += mae.cpu().item() * image.shape[0]
            rmseLoss += rmse.cpu().item() * image.shape[0]
            if use_moe:
                moeLoss += moe_loss.cpu().item() * image.shape[0]
            evidenceLoss += evidence_loss.detach().cpu().item() * image.shape[0]
            answer = answer.cpu().numpy()
            pred = np.argmax(main_logits.cpu().detach().numpy(), axis=1)

            for j in range(answer.shape[0]):
                countQuestionType[type_str[j]] += 1
                if answer[j] == pred[j]:
                    rightAnswerByQuestionType[type_str[j]] += 1

        testAccLoss = accLoss / test_length
        testMaeLoss = maeLoss / test_length
        testRmseLoss = rmseLoss / test_length
        testMoeLoss = moeLoss / test_length
        testEvidenceLoss = evidenceLoss / test_length
        testLoss = testAccLoss + testRmseLoss + testMaeLoss
        logger.info(
            f"Epoch {epoch} , test loss: {testLoss:.5f}, acc loss : {testAccLoss:.5f}, "
            f"mae loss: {testMaeLoss:.5f}, rmse loss: {testRmseLoss:.5f}, "
            f"Expert count: {expert_count}, MoE loss : {testMoeLoss:.5f}, "
            f"evidence loss: {testEvidenceLoss:.5f}"
        )

        # Log per-channel mask metrics (Dice, F1, IoU)
        channel_names = ["Source", "Target", "Background"]
        logger.info("Test Mask Metrics (per-channel):")
        for ch in range(3):
            dice = 2 * total_tp[ch] / (2 * total_tp[ch] + total_fp[ch] + total_fn[ch] + 1e-8)
            iou = total_tp[ch] / (total_tp[ch] + total_fp[ch] + total_fn[ch] + 1e-8)
            f1 = dice  # F1 = Dice for binary segmentation
            logger.info(f"  {channel_names[ch]:12s} - Dice: {dice:.4f}, F1: {f1:.4f}, IoU: {iou:.4f}")
            if wandb_epoch and use_wandb:
                wandb_epoch.log({
                    f"test {channel_names[ch].lower()} dice": dice,
                    f"test {channel_names[ch].lower()} iou": iou,
                }, step=epoch)
        logger.info(f"Predicted masks saved to: {mask_save_dir} ({saved_samples} samples)")

        _log_expert_usage(logger, expert_usage_by_qtype, "Test")
        _log_component_scales(logger, model, "Test")
        _log_evidence_meter(logger, test_evidence_meter, evidence_names, "Test")

        numQuestions = 0
        numRightQuestions = 0
        logger.info("Acc:")
        subclassAcc = {}
        accPerQuestionType = {str(i): [] for i in range(1, classes + 1)}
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
                (countQuestionType[type_str], accPerQuestionType[type_str][0])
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
        acc = numRightQuestions * 1.0 / numQuestions
        AA = 0
        for key in subclassAcc.keys():
            if use_wandb:
                if wandb_epoch:
                    wandb_epoch.log({"test " + key + " acc": subclassAcc[key][1]}, step=epoch)
            AA += subclassAcc[key][1]
        AA = AA / len(subclassAcc)

        v2 = time.time()
        logger.info(f"overall acc: {acc:.5f}\taverage acc: {AA:.5f}")
        if wandb_epoch and use_wandb:
            wandb_epoch.log(
                {
                    "test overall acc": acc,
                    "test average acc": AA,
                    "test loss": testLoss,
                    "test acc loss": testAccLoss,
                    "test mae loss": testMaeLoss,
                    "test rmse loss": testRmseLoss,
                    "test moe loss": testMoeLoss,
                    "test evidence loss": testEvidenceLoss,
                    "test time cost": v2 - v1,
                },
                step=epoch,
            )


@ex.automain
def main(_config):
    _config = copy.deepcopy(_config)
    saveDir = _config["saveDir"]
    trainText = _config["trainText"]
    trainImg = _config["trainImg"]
    textHead = _config["textHead"]
    imageHead = _config["imageHead"]
    image_size = _config["image_resize"]
    Data = _config["DataConfig"]
    num_workers = _config["num_workers"]
    pin_memory = _config["pin_memory"]
    persistent_workers = _config["persistent_workers"]
    batch_size = _config["batch_size"]
    if not os.path.exists(saveDir):
        os.mkdir(saveDir)
    log_file_name = (
            saveDir + "Test-" + time.strftime("%Y%m%d-%H%M%S", time.localtime()) + ".log"
    )
    logger = Logger(log_file_name)
    source_img_size = _config["source_image_size"]
    seq_Encoder = SeqEncoder(_config, Data["allQuestionsJSON"], textTokenizer=textHead)
    # RGB
    IMAGENET_MEAN = [0.3833698, 0.39640951, 0.36896593]
    IMAGENET_STD = [0.21045856, 0.1946447, 0.18824594]
    data_transforms = {
        "image": T.Compose(
            [
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                T.Resize((image_size, image_size), antialias=True),
            ]
        ),
        "mask": T.Compose(
            [T.ToTensor(), T.Resize((image_size, image_size), antialias=True)]
        ),
    }
    print("Testing dataset preprocessing...")
    test_dataset = Loader(
        _config,
        Data["test"],
        seq_Encoder,
        source_img_size,
        textHead=textHead,
        imageHead=imageHead,
        train=False,
        transform=data_transforms,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    weightsName = f"{saveDir}lastValModel.pth"
    model = CDModel(
        _config,
        seq_Encoder.getVocab(),
        input_size=image_size,
        textHead=textHead,
        imageHead=imageHead,
        trainText=trainText,
        trainImg=trainImg,
    )
    state_dict = torch.load(weightsName, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    test_length = len(test_dataset)
    test_loader = DataLoader(
        test_dataset,
        batch_size=max(batch_size, 2),
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )
    test_model(_config, model, test_loader, test_length, device, logger)
