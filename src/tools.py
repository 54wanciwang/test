import matplotlib
import numpy as np
import torch
import random
import os
import logging

matplotlib.use('Agg')


def Logger(fileName):
    logger = logging.getLogger('logger')
    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(fileName)
    fh.setLevel(logging.DEBUG)

    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    # logger.addHandler(ch)
    return logger


def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def move_to_device(item, device):
    if hasattr(item, "to"):
        return item.to(device)
    if isinstance(item, dict):
        return {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in item.items()
        }
    return item


def compute_channel_confusion(gt, pred, threshold=0.5, channels=(0, 1, 2), sample_mask=None):
    if sample_mask is not None:
        gt = gt[sample_mask]
        pred = pred[sample_mask]
    tp = np.zeros(len(channels), dtype=np.float64)
    fp = np.zeros(len(channels), dtype=np.float64)
    fn = np.zeros(len(channels), dtype=np.float64)
    if gt.numel() == 0:
        return tp, fp, fn

    gt_bin = (gt > threshold).float()
    pred_bin = (pred > threshold).float()
    for idx, ch in enumerate(channels):
        tp[idx] = (gt_bin[:, ch] * pred_bin[:, ch]).sum().item()
        fp[idx] = ((1 - gt_bin[:, ch]) * pred_bin[:, ch]).sum().item()
        fn[idx] = (gt_bin[:, ch] * (1 - pred_bin[:, ch])).sum().item()
    return tp, fp, fn
