from sacred import Experiment
import os

ex = Experiment("CM-MMoE", save_git_info=False)
#OMP_NUM_THREADS=8 python main.py 2>&1 | head -80

@ex.config
def config():
    # save
    use_wandb = False
    subDir = "CM_MMoE_1"

    # Wandb Config
    # https://docs.wandb.ai/quickstart/
    wandbName = subDir
    wandbKey = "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"
    project = "CM-MMoE"
    job_type = "train"

    MoE = True
    # The bundled Answers.json uses label ids 0..49.
    answer_number = 50
    question_classes = 14
    # if MoE:
    EXPERTS = 8
    TOP = 4
    use_question_prior_router = True
    # Reference-style question prior: keep direct text-to-expert calibration active.
    # Previous softened setting: 0.2 -> Now: 0.8
    routing_prior_strength = 0.8
    # Previous softened setting: 2.0 -> Now: 1.0 (no extra flattening)
    question_prior_temperature = 1.0
    # Previous softened setting: 3 -> Now: 0 (no warmup, active from epoch 0)
    question_prior_warmup_epochs = 0
    # Reference-style behavior: keep raw question logits without mean-centering.
    # Previous experimental option remained False -> Now: False
    center_question_prior = False
    use_soft_evidence_preference = True
    use_global_router = True
    num_evidence_components = 9
    compact_evidence_v2 = False
    compact_use_all_evidence = True
    resume_from = None
    freeze_for_compact_evidence_finetune = False
    compact_finetune_trainable_prefixes = [
        "router.",
        "type_head.",
        "linear_classify1.",
        "linear_classify2.",
    ]
    compact_feature_channels = [64, 128, 256, 512]
    compact_pool_scales = [2, 3]
    corr_feature_scale = 3
    corr_roi_size = 8
    corr_temperature = 1.0
    corr_topk = 5
    corr_bbox_threshold = 0.1
    corr_bbox_padding = 0.15
    mask_floor = 0.1
    geometry_use_hard_mask = True
    geometry_mask_threshold = 0.5
    geometry_morph_kernel = 3
    geometry_morph_min_neighbors = 2
    use_type_aware_evidence = True
    evidence_use_gt_type_train = True
    evidence_use_gt_type_eval = False
    evidence_temperature_start = 1.0
    evidence_temperature_end = 0.6
    evidence_temperature_anneal_epochs = 15
    evidence_full_epochs = 5
    evidence_top8_epochs = 15
    evidence_mid_top_m = 8
    evidence_final_top_m = 6
    evidence_eval_top_m = 6
    evidence_fallback_index = 3
    evidence_entropy_target = 4.0
    evidence_loss_weight = 0.01
    use_component_prior = True
    component_prior_strength = 0.2
    use_type_supervision = True
    type_loss_weight = 0.05

    normalize = False
    opts = True
    one_step = True
    num_epochs = 30
    thread_epoch = 20
    max_train_batches = 0
    max_val_batches = 0
    skip_final_test = False
    max_save_masks = 100

    learning_rate = 5e-5  # 5e-5

    saveDir = "./outputs/"
    saveDir = os.path.join(saveDir, subDir + '/')
    new_data_path = './datasets/'
    source_image_size = 512

    image_resize = 224

    FUSION_IN = 768
    FUSION_HIDDEN = 512
    DROPOUT = 0.3

    add_mask = True
    pin_memory = True
    persistent_workers = True

    num_workers = 8

    rsoe_crop_size = 96
    rsoe_bbox_padding = 0.15
    rsoe_direction_bins = 4
    rsoe_dropout = 0.15
    rsoe_directional_dropout = 0.1
    rsoe_mask_threshold = 0.5
    rsoe_dense_temperature = 10.0
    rsoe_use_hard_crop_mask = False
    rsoe_pretrained_path = None

    real_batch_size = 32
    batch_size = 32  # batch_size * steps == real_batch_size
    steps = int(real_batch_size / batch_size)
    weight_decay = 0
    opt = "Adam"
    scheduler = True
    CosineAnnealingLR = True
    warmUp = False
    L1Reg = False
    resample = False
    trainText = True
    trainImg = True
    finetuneMask = True

    if scheduler:
        end_learning_rate = 1e-6

    json_path = os.path.join(new_data_path, 'JsonFiles')
    DataConfig = {
        "images_path": os.path.join(new_data_path, "image"),
        "sourceMask_path": os.path.join(new_data_path, "source"),
        "targetMask_path": os.path.join(new_data_path, "target"),
        "backgroundMask_path": os.path.join(new_data_path, "background"),
        "seg_path": os.path.join(new_data_path, "segmentation"),
        "answersJson": os.path.join(json_path, "Answers.json"),
        "allQuestionsJSON": os.path.join(json_path, "All_Questions.json"),
        "train": {
            "imagesJSON": os.path.join(json_path, "All_Images.json"),
            "questionsJSON": os.path.join(json_path, "Train_Questions.json"),
        },
        "val": {
            "imagesJSON": os.path.join(json_path, "All_Images.json"),
            "questionsJSON": os.path.join(json_path, "Val_Questions.json"),
        },
        "test": {
            "imagesJSON": os.path.join(json_path, "All_Images.json"),
            "questionsJSON": os.path.join(json_path, "Test_Questions.json"),
        },
    }
    LEN_QUESTION = 40
    clipList = [
        "clip",
        "rsicd",
        "clip_b_32_224",
        "clip_b_16_224",
        "clip_l_14_224",
        "clip_l_14_336",
    ]
    vitList = ["vit-b", "vit-s", "vit-t"]
    maskHead = "dinounet_l"
    if maskHead == "unet":
        maskModelPath = (
            "models/imageModels/milesial_UNet/unet_carvana_scale1.0_epoch2.pth"
        )
        mask_learning_rate = 1e-3
        mask_loss_weight = 0.3
    elif maskHead in ("dinounet_l", "dinounet_b", "dinounet_s"):
        maskModelPath = None
        dinov3PretrainedPath = "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
        dinov3ModelName = maskHead
        mask_learning_rate = 1e-4
        mask_loss_weight = 0.2
        thread_epoch = 20
        real_batch_size = 32
        batch_size = 32
        steps = int(real_batch_size / batch_size)
        use_dinov3_vision = True
        # DINOv3 embed_dim: dinounet_l=1024, dinounet_b=768, dinounet_s=384
        _dinov3_embed_dims = {"dinounet_l": 1024, "dinounet_b": 768, "dinounet_s": 384}
        VISUAL_OUT = _dinov3_embed_dims[maskHead]

    imageHead = "clip_b_32_224"
    if imageHead == "clip_b_32_224":
        imageModelPath = "models/clipModels/openai_clip_b_32"
        if not maskHead in ("dinounet_l", "dinounet_b", "dinounet_s"):
            VISUAL_OUT = 768
        image_resize = 224
    elif imageHead == "siglip_512":
        imageModelPath = "models/clipModels/siglip_512"
        image_resize = 512
    else:
        image_resize = 256
    textHead = "clip_b_32_224"
    if textHead == "clip_b_32_224":
        textModelPath = "models/clipModels/openai_clip_b_32"
        QUESTION_OUT = 512
    elif textHead == "siglip_512":
        textModelPath = "models/clipModels/siglip_512"
        QUESTION_OUT = 768
    elif textHead == "skipthoughts":
        textModelPath = "models/textModels/skip-thoughts"
        QUESTION_OUT = 2400
    attnConfig = {
        "embed_size": FUSION_IN,
        "heads": 6,
        "mlp_input": 768,
        "mlp_ratio": 4,
        "mlp_output": 768,
        "attn_dropout": 0.1,
    }
