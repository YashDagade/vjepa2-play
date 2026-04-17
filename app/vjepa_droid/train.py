# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
    # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
    # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
    # --          TO EACH PROCESS
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass

import copy
import gc
import random
import time
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from app.vjepa_droid.droid import DROIDVideoDataset, init_data
from app.vjepa_droid.mpc import cem, compute_new_pose
from app.vjepa_droid.runtime import (
    encode_clip_tokens,
    estimate_video_tokens_per_second,
    latent_prediction_loss,
    per_step_latent_l1,
    predict_clip_tokens,
)
from app.vjepa_droid.transforms import make_eval_transforms, make_transforms
from app.vjepa_droid.runpod import free_disk_gb, prune_timestamped_checkpoints, read_manifest
from app.vjepa_droid.utils import init_opt, init_video_model, load_checkpoint, load_pretrained
from src.utils.distributed import init_distributed
from src.utils.logging import AverageMeter, CSVLogger, get_logger, gpu_timer

# --
log_timings = True
log_freq = 10
CHECKPOINT_FREQ = 1
GARBAGE_COLLECT_ITR_FREQ = 50
# --

_GLOBAL_SEED = 0
random.seed(_GLOBAL_SEED)
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True


logger = get_logger(__name__, force=True)


_PANEL_BG = (24, 28, 34)
_CARD_BG = (37, 43, 52)
_CARD_BORDER = (72, 81, 95)
_TEXT = (242, 245, 247)
_ACCENT = (255, 168, 76)
_CONTEXT = (101, 153, 255)
_GOAL = (120, 222, 180)
_PLAN = (96, 176, 255)
_DEMO = (119, 221, 119)


def _new_card(width, height, title):
    panel = np.full((height, width, 3), _CARD_BG, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), _CARD_BORDER, 1)
    if title:
        cv2.putText(panel, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, _TEXT, 2, cv2.LINE_AA)
    return panel


def _project_points_2d(*point_groups):
    prepared = []
    counts = []
    for group in point_groups:
        arr = np.asarray(group, dtype=np.float32)
        arr = arr.reshape(arr.shape[0], -1) if arr.size > 0 else arr.reshape(0, 1)
        prepared.append(arr)
        counts.append(arr.shape[0])

    non_empty = [arr for arr in prepared if arr.shape[0] > 0]
    if not non_empty:
        return [np.zeros((0, 2), dtype=np.float32) for _ in prepared]

    stacked = np.concatenate(non_empty, axis=0)
    centered = stacked - stacked.mean(axis=0, keepdims=True)
    if centered.shape[0] == 1:
        projected = np.zeros((1, 2), dtype=np.float32)
    else:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        basis = vh[: min(2, vh.shape[0])].T
        projected = centered @ basis
        if projected.shape[1] == 1:
            projected = np.concatenate([projected, np.zeros_like(projected)], axis=1)

    outputs = []
    offset = 0
    for count in counts:
        outputs.append(projected[offset : offset + count])
        offset += count
    return outputs


def _normalize_2d_points(points, left, top, right, bottom):
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return pts.reshape(0, 2)

    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    if abs(x_max - x_min) < 1e-6:
        x_min -= 1.0
        x_max += 1.0
    if abs(y_max - y_min) < 1e-6:
        y_min -= 1.0
        y_max += 1.0

    pad_x = 0.1 * (x_max - x_min)
    pad_y = 0.1 * (y_max - y_min)
    x_min -= pad_x
    x_max += pad_x
    y_min -= pad_y
    y_max += pad_y

    out = np.zeros_like(pts)
    out[:, 0] = left + (pts[:, 0] - x_min) * (right - left) / max(x_max - x_min, 1e-6)
    out[:, 1] = bottom - (pts[:, 1] - y_min) * (bottom - top) / max(y_max - y_min, 1e-6)
    return out


def _render_latent_trajectory_panel(width, height, observed_latents, planned_latents, marker_index=None):
    panel = _new_card(width, height, "Planned Latent Trajectory")
    obs_proj, plan_proj = _project_points_2d(observed_latents, planned_latents)
    chart_left, chart_top = 56, 58
    chart_right, chart_bottom = width - 22, height - 24

    cv2.rectangle(panel, (chart_left, chart_top), (chart_right, chart_bottom), _CARD_BORDER, 1)
    for frac in (0.25, 0.5, 0.75):
        x = int(round(chart_left + frac * (chart_right - chart_left)))
        y = int(round(chart_top + frac * (chart_bottom - chart_top)))
        cv2.line(panel, (x, chart_top), (x, chart_bottom), _CARD_BORDER, 1, cv2.LINE_AA)
        cv2.line(panel, (chart_left, y), (chart_right, y), _CARD_BORDER, 1, cv2.LINE_AA)

    normalized_all = _normalize_2d_points(
        np.concatenate([obs_proj, plan_proj], axis=0),
        chart_left + 18,
        chart_top + 18,
        chart_right - 18,
        chart_bottom - 18,
    )
    normalized_obs = normalized_all[: len(obs_proj)]
    normalized_plan = normalized_all[len(obs_proj) :]

    if len(normalized_obs) > 1:
        cv2.polylines(panel, [normalized_obs.astype(np.int32)], False, _DEMO, 3, cv2.LINE_AA)
    if len(normalized_plan) > 1:
        cv2.polylines(panel, [normalized_plan.astype(np.int32)], False, _PLAN, 4, cv2.LINE_AA)

    for idx, point in enumerate(normalized_obs):
        is_marker = marker_index is not None and idx == marker_index
        radius = 7 if is_marker else 5
        color = _ACCENT if is_marker else (_CONTEXT if idx == 0 else (_GOAL if idx == len(normalized_obs) - 1 else _DEMO))
        cv2.circle(panel, tuple(point.astype(int)), radius, color, -1, cv2.LINE_AA)
        cv2.putText(
            panel,
            f"d{idx}",
            (int(point[0]) + 8, int(point[1]) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    for idx, point in enumerate(normalized_plan):
        color = _PLAN if idx < len(normalized_plan) - 1 else _ACCENT
        cv2.circle(panel, tuple(point.astype(int)), 7, color, -1, cv2.LINE_AA)
        cv2.putText(
            panel,
            f"p{idx}",
            (int(point[0]) + 8, int(point[1]) + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.line(panel, (chart_right - 236, 26), (chart_right - 208, 26), _PLAN, 4, cv2.LINE_AA)
    cv2.putText(panel, "planned rollout", (chart_right - 198, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _TEXT, 1, cv2.LINE_AA)
    cv2.line(panel, (chart_right - 236, 50), (chart_right - 208, 50), _DEMO, 3, cv2.LINE_AA)
    cv2.putText(panel, "demo trajectory", (chart_right - 198, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _TEXT, 1, cv2.LINE_AA)
    return panel


def _render_pose_path_panel(width, height, observed_states, planned_pose_traj, marker_index=None):
    panel = _new_card(width, height, "End-Effector Path (x-y)")
    observed_xy = np.asarray(observed_states, dtype=np.float32)[:, :2]
    planned_xy = np.asarray(planned_pose_traj, dtype=np.float32)[:, :2]
    obs_xy, plan_xy = _project_points_2d(observed_xy, planned_xy)
    chart_left, chart_top = 56, 58
    chart_right, chart_bottom = width - 22, height - 24
    cv2.rectangle(panel, (chart_left, chart_top), (chart_right, chart_bottom), _CARD_BORDER, 1)
    normalized_all = _normalize_2d_points(
        np.concatenate([obs_xy, plan_xy], axis=0),
        chart_left + 18,
        chart_top + 18,
        chart_right - 18,
        chart_bottom - 18,
    )
    normalized_obs = normalized_all[: len(obs_xy)]
    normalized_plan = normalized_all[len(obs_xy) :]

    if len(normalized_obs) > 1:
        cv2.polylines(panel, [normalized_obs.astype(np.int32)], False, _DEMO, 3, cv2.LINE_AA)
    if len(normalized_plan) > 1:
        cv2.polylines(panel, [normalized_plan.astype(np.int32)], False, _PLAN, 4, cv2.LINE_AA)

    for idx, point in enumerate(normalized_obs):
        is_marker = marker_index is not None and idx == marker_index
        radius = 7 if is_marker else 5
        color = _ACCENT if is_marker else (_CONTEXT if idx == 0 else (_GOAL if idx == len(normalized_obs) - 1 else _DEMO))
        cv2.circle(panel, tuple(point.astype(int)), radius, color, -1, cv2.LINE_AA)
    for idx, point in enumerate(normalized_plan):
        color = _PLAN if idx < len(normalized_plan) - 1 else _ACCENT
        cv2.circle(panel, tuple(point.astype(int)), 7, color, -1, cv2.LINE_AA)

    cv2.line(panel, (chart_right - 220, 26), (chart_right - 192, 26), _PLAN, 4, cv2.LINE_AA)
    cv2.putText(panel, "planned path", (chart_right - 182, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _TEXT, 1, cv2.LINE_AA)
    cv2.line(panel, (chart_right - 220, 50), (chart_right - 192, 50), _DEMO, 3, cv2.LINE_AA)
    cv2.putText(panel, "demo path", (chart_right - 182, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _TEXT, 1, cv2.LINE_AA)
    return panel


def build_planning_preview_images(preview_entry):
    observed_latents = np.asarray(preview_entry["observed_frame_latents"], dtype=np.float32)
    planned_latents = np.asarray(preview_entry["planned_frame_latents"], dtype=np.float32)
    observed_states = np.asarray(preview_entry["observed_states"], dtype=np.float32)
    planned_pose_traj = np.asarray(preview_entry["planned_pose_traj"], dtype=np.float32)
    marker_index = None if len(observed_states) == 0 else len(observed_states) - 1

    latent_panel = _render_latent_trajectory_panel(1400, 900, observed_latents, planned_latents, marker_index=marker_index)
    pose_panel = _render_pose_path_panel(1400, 900, observed_states, planned_pose_traj, marker_index=marker_index)

    return {
        "planned_latent_trajectory": latent_panel,
        "end_effector_path": pose_panel,
    }


def main(args, resume_preempt=False):
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    folder = args.get("folder")
    cfgs_meta = args.get("meta")
    r_file = cfgs_meta.get("resume_checkpoint", None)
    p_file = cfgs_meta.get("pretrain_checkpoint", None)
    load_predictor = cfgs_meta.get("load_predictor", False)
    context_encoder_key = cfgs_meta.get("context_encoder_key", "encoder")
    target_encoder_key = cfgs_meta.get("target_encoder_key", "target_encoder")
    load_encoder = cfgs_meta.get("load_encoder", True)
    seed = cfgs_meta.get("seed", _GLOBAL_SEED)
    save_every_freq = cfgs_meta.get("save_every_freq", -1)
    skip_batches = cfgs_meta.get("skip_batches", -1)
    use_sdpa = cfgs_meta.get("use_sdpa", False)
    sync_gc = cfgs_meta.get("sync_gc", False)
    max_runtime_hours = cfgs_meta.get("max_runtime_hours", None)
    checkpoint_interval_minutes = cfgs_meta.get("checkpoint_interval_minutes", None)
    checkpoint_keep_last = cfgs_meta.get("checkpoint_keep_last", None)
    min_free_disk_gb = cfgs_meta.get("min_free_disk_gb", None)
    which_dtype = cfgs_meta.get("dtype")
    if checkpoint_keep_last is not None:
        checkpoint_keep_last = int(checkpoint_keep_last)
    if min_free_disk_gb is not None:
        min_free_disk_gb = float(min_free_disk_gb)
    logger.info(f"{which_dtype=}")
    if which_dtype.lower() == "bfloat16":
        dtype = torch.bfloat16
        mixed_precision = True
    elif which_dtype.lower() == "float16":
        dtype = torch.float16
        mixed_precision = True
    else:
        dtype = torch.float32
        mixed_precision = False

    # -- MODEL
    cfgs_model = args.get("model")
    compile_model = cfgs_model.get("compile_model", False)
    use_activation_checkpointing = cfgs_model.get("use_activation_checkpointing", False)
    model_name = cfgs_model.get("model_name")
    pred_depth = cfgs_model.get("pred_depth")
    pred_num_heads = cfgs_model.get("pred_num_heads", None)
    pred_embed_dim = cfgs_model.get("pred_embed_dim")
    pred_is_frame_causal = cfgs_model.get("pred_is_frame_causal", True)
    uniform_power = cfgs_model.get("uniform_power", False)
    use_rope = cfgs_model.get("use_rope", False)
    use_silu = cfgs_model.get("use_silu", False)
    use_pred_silu = cfgs_model.get("use_pred_silu", False)
    wide_silu = cfgs_model.get("wide_silu", True)
    use_extrinsics = cfgs_model.get("use_extrinsics", False)

    # -- DATA
    cfgs_data = args.get("data")
    datasets = cfgs_data.get("datasets", [])
    dataset_path = datasets[0]
    dataset_fpcs = cfgs_data.get("dataset_fpcs")
    max_num_frames = max(dataset_fpcs)
    camera_frame = cfgs_data.get("camera_frame", False)
    camera_views = cfgs_data.get("camera_views", ["left_mp4_path"])
    stereo_view = cfgs_data.get("stereo_view", False)
    batch_size = cfgs_data.get("batch_size")
    tubelet_size = cfgs_data.get("tubelet_size")
    fps = cfgs_data.get("fps")
    crop_size = cfgs_data.get("crop_size", 256)
    patch_size = cfgs_data.get("patch_size")
    pin_mem = cfgs_data.get("pin_mem", False)
    num_workers = int(cfgs_data.get("num_workers", 1))
    persistent_workers = cfgs_data.get("persistent_workers", True)
    prefetch_factor = cfgs_data.get("prefetch_factor", None)
    if prefetch_factor is not None:
        prefetch_factor = int(prefetch_factor)
    video_reader_threads = int(cfgs_data.get("video_reader_threads", -1))

    # -- DATA AUGS
    cfgs_data_aug = args.get("data_aug")
    horizontal_flip = cfgs_data_aug.get("horizontal_flip", False)
    ar_range = cfgs_data_aug.get("random_resize_aspect_ratio", [3 / 4, 4 / 3])
    rr_scale = cfgs_data_aug.get("random_resize_scale", [0.3, 1.0])
    motion_shift = cfgs_data_aug.get("motion_shift", False)
    reprob = cfgs_data_aug.get("reprob", 0.0)
    use_aa = cfgs_data_aug.get("auto_augment", False)

    # -- LOSS
    cfgs_loss = args.get("loss")
    loss_exp = cfgs_loss.get("loss_exp")
    normalize_reps = cfgs_loss.get("normalize_reps")
    auto_steps = min(cfgs_loss.get("auto_steps", 1), max_num_frames)
    # --
    tokens_per_frame = int((crop_size // patch_size) ** 2)

    # -- QUALITATIVE
    cfgs_qual = args.get("qualitative", {})
    qualitative_enabled = cfgs_qual.get("enabled", False)
    qualitative_manifest = cfgs_qual.get("manifest_path", None)
    qualitative_interval_minutes = cfgs_qual.get("interval_minutes", None)
    qualitative_num_trajectories = cfgs_qual.get("num_trajectories", 8)
    qualitative_output_dir = cfgs_qual.get("output_dir", None)
    qualitative_mpc = cfgs_qual.get("mpc", {})

    # -- WANDB
    cfgs_wandb = args.get("wandb", {})
    wandb_enabled = cfgs_wandb.get("enabled", False)
    wandb_project = cfgs_wandb.get("project", "vjepa2-ac-play")
    wandb_entity = cfgs_wandb.get("entity", None)
    wandb_run_name = cfgs_wandb.get("run_name", None)
    wandb_job_type = cfgs_wandb.get("job_type", "train")
    wandb_group = cfgs_wandb.get("group", None)
    wandb_mode = cfgs_wandb.get("mode", None)
    wandb_log_interval_steps = cfgs_wandb.get("log_interval_steps", log_freq)
    wandb_media_interval_minutes = cfgs_wandb.get("media_interval_minutes", 240)
    wandb_tags = cfgs_wandb.get("tags", None)

    # -- OPTIMIZATION
    cfgs_opt = args.get("optimization")
    ipe = cfgs_opt.get("ipe", None)
    wd = float(cfgs_opt.get("weight_decay"))
    final_wd = float(cfgs_opt.get("final_weight_decay"))
    num_epochs = cfgs_opt.get("epochs")
    anneal = cfgs_opt.get("anneal")
    warmup = cfgs_opt.get("warmup")
    start_lr = cfgs_opt.get("start_lr")
    lr = cfgs_opt.get("lr")
    final_lr = cfgs_opt.get("final_lr")
    enc_lr_scale = cfgs_opt.get("enc_lr_scale", 1.0)
    betas = cfgs_opt.get("betas", (0.9, 0.999))
    eps = cfgs_opt.get("eps", 1.0e-8)
    # ----------------------------------------------------------------------- #
    # ----------------------------------------------------------------------- #

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    try:
        mp.set_start_method("spawn")
    except Exception:
        pass

    # -- init torch distributed backend
    world_size, rank = init_distributed()
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")

    # -- set device
    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    # -- log/checkpointing paths
    run_dir = Path(folder)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = os.path.join(folder, f"log_r{rank}.csv")
    latest_path = os.path.join(folder, "latest.pt")
    resume_path = os.path.join(folder, r_file) if r_file is not None else latest_path
    if not os.path.exists(resume_path):
        resume_path = None
    state_path = os.path.join(folder, "trainer_state.pt")
    qual_dir = Path(qualitative_output_dir) if qualitative_output_dir else (run_dir / "qualitative")
    if rank == 0 and qualitative_enabled:
        qual_dir.mkdir(parents=True, exist_ok=True)

    # -- make csv_logger
    csv_logger = CSVLogger(
        log_file,
        ("%d", "epoch"),
        ("%d", "itr"),
        ("%.5f", "loss"),
        ("%d", "iter-time(ms)"),
        ("%d", "gpu-time(ms)"),
        ("%d", "dataload-time(ms)"),
        ("%.1f", "tokens-per-sec"),
        mode="+a",
    )

    # -- init model
    encoder, predictor = init_video_model(
        uniform_power=uniform_power,
        device=device,
        patch_size=patch_size,
        max_num_frames=512,
        tubelet_size=tubelet_size,
        model_name=model_name,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_num_heads=pred_num_heads,
        pred_embed_dim=pred_embed_dim,
        action_embed_dim=7,
        pred_is_frame_causal=pred_is_frame_causal,
        use_extrinsics=use_extrinsics,
        use_sdpa=use_sdpa,
        use_silu=use_silu,
        use_pred_silu=use_pred_silu,
        wide_silu=wide_silu,
        use_rope=use_rope,
        use_activation_checkpointing=use_activation_checkpointing,
    )
    target_encoder = copy.deepcopy(encoder)

    if compile_model:
        logger.info("Compiling encoder, target_encoder, and predictor.")
        torch._dynamo.config.optimize_ddp = False
        encoder.compile()
        target_encoder.compile()
        predictor.compile()

    video_collator = torch.utils.data.default_collate
    transform = make_transforms(
        random_horizontal_flip=horizontal_flip,
        random_resize_aspect_ratio=ar_range,
        random_resize_scale=rr_scale,
        reprob=reprob,
        auto_augment=use_aa,
        motion_shift=motion_shift,
        crop_size=crop_size,
    )

    # -- init data-loaders/samplers
    (unsupervised_loader, unsupervised_sampler) = init_data(
        data_path=dataset_path,
        batch_size=batch_size,
        frames_per_clip=max_num_frames,
        tubelet_size=1,
        fps=fps,
        camera_views=camera_views,
        camera_frame=camera_frame,
        stereo_view=stereo_view,
        transform=transform,
        collator=video_collator,
        num_workers=num_workers,
        world_size=world_size,
        pin_mem=pin_mem,
        persistent_workers=persistent_workers,
        rank=rank,
        prefetch_factor=prefetch_factor,
        video_reader_threads=video_reader_threads,
    )
    _dlen = len(unsupervised_loader)
    if ipe is None:
        ipe = _dlen
    logger.info(f"iterations per epoch/dataset length: {ipe}/{_dlen}")

    # -- init optimizer and scheduler
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        encoder=encoder,
        predictor=predictor,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        enc_lr_scale=enc_lr_scale,
        iterations_per_epoch=ipe,
        anneal=anneal,
        warmup=warmup,
        num_epochs=num_epochs,
        mixed_precision=mixed_precision,
        betas=betas,
        eps=eps,
    )
    encoder = DistributedDataParallel(encoder, static_graph=True)
    predictor = DistributedDataParallel(predictor, static_graph=False, find_unused_parameters=True)
    target_encoder = DistributedDataParallel(target_encoder)
    for p in target_encoder.parameters():
        p.requires_grad = False

    if p_file is not None:
        encoder, predictor, target_encoder = load_pretrained(
            r_path=p_file,
            encoder=encoder,
            predictor=predictor,
            context_encoder_key=context_encoder_key,
            target_encoder_key=target_encoder_key,
            target_encoder=target_encoder,
            load_predictor=load_predictor,
            load_encoder=load_encoder,
        )
    else:
        logger.info("No pretrain checkpoint configured. Training starts from current initialization.")

    start_epoch = 0
    # -- load training checkpoint
    if os.path.exists(latest_path):
        (
            encoder,
            predictor,
            target_encoder,
            optimizer,
            scaler,
            start_epoch,
        ) = load_checkpoint(
            r_path=resume_path,
            encoder=encoder,
            predictor=predictor,
            target_encoder=target_encoder,
            opt=optimizer,
            scaler=scaler,
        )
        for _ in range(start_epoch * ipe):
            scheduler.step()
            wd_scheduler.step()

    last_wall_clock_checkpoint = None
    last_wall_clock_qual = None
    last_wandb_media = None
    last_wandb_step = None
    wandb_run_id = None
    if os.path.exists(state_path):
        try:
            state = torch.load(state_path, map_location="cpu")
            last_wall_clock_checkpoint = state.get("last_wall_clock_checkpoint")
            last_wall_clock_qual = state.get("last_wall_clock_qual")
            last_wandb_media = state.get("last_wandb_media")
            last_wandb_step = state.get("last_wandb_step")
            wandb_run_id = state.get("wandb_run_id")
        except Exception as e:
            logger.info(f"Failed to load trainer state: {e}")

    def init_wandb_run():
        if rank != 0 or not wandb_enabled:
            return None, wandb_run_id
        try:
            import wandb

            resolved_run_name = wandb_run_name
            if resolved_run_name is None:
                resolved_run_name = f"{run_dir.name}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"

            candidate_entities = []
            if wandb_entity is not None:
                candidate_entities.append(wandb_entity)

            try:
                viewer = wandb.Api().viewer
                team_entities = [team for team in viewer.teams if team != viewer.entity]
                for team in team_entities:
                    if team not in candidate_entities:
                        candidate_entities.append(team)
                if (viewer.entity not in candidate_entities) and (wandb_entity is None):
                    candidate_entities.append(viewer.entity)
            except Exception:
                if wandb_entity is None:
                    candidate_entities.append(None)

            if not candidate_entities:
                candidate_entities = [None]

            last_error = None
            for candidate_entity in candidate_entities:
                try:
                    init_kwargs = {
                        "project": wandb_project,
                        "name": resolved_run_name,
                        "job_type": wandb_job_type,
                        "config": args,
                        "resume": "allow",
                        "id": wandb_run_id,
                    }
                    if candidate_entity is not None:
                        init_kwargs["entity"] = candidate_entity
                    if wandb_group is not None:
                        init_kwargs["group"] = wandb_group
                    if wandb_mode is not None:
                        init_kwargs["mode"] = wandb_mode
                    if wandb_tags is not None:
                        init_kwargs["tags"] = wandb_tags
                    run = wandb.init(**init_kwargs)
                    return run, run.id
                except Exception as e:
                    last_error = e
                    logger.info(f"Weights & Biases init failed for entity={candidate_entity!r}: {e}")
            if last_error is not None:
                raise last_error
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Weights & Biases logging: {e}") from e

    wandb_run = None
    if rank == 0 and wandb_enabled:
        wandb_run, wandb_run_id = init_wandb_run()
        try:
            resumed_step = getattr(wandb_run, "step", None)
            if resumed_step is not None:
                resumed_step = int(resumed_step)
                last_wandb_step = resumed_step if last_wandb_step is None else max(int(last_wandb_step), resumed_step)
        except Exception:
            pass

    def save_checkpoint(epoch, path):
        if rank != 0:
            return
        save_dict = {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "opt": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "epoch": epoch,
            "loss": loss_meter.avg,
            "batch_size": batch_size,
            "world_size": world_size,
            "lr": lr,
        }
        try:
            torch.save(save_dict, path)
            if Path(path).name.startswith("checkpoint_") and checkpoint_keep_last is not None:
                removed_paths = prune_timestamped_checkpoints(folder, checkpoint_keep_last)
                for removed_path in removed_paths:
                    logger.info(f"Removed old checkpoint due to retention policy: {removed_path}")
        except Exception as e:
            logger.info(f"Encountered exception when saving checkpoint: {e}")

    def save_state():
        if rank != 0:
            return
        try:
            torch.save(
                {
                    "last_wall_clock_checkpoint": last_wall_clock_checkpoint,
                    "last_wall_clock_qual": last_wall_clock_qual,
                    "last_wandb_media": last_wandb_media,
                    "last_wandb_step": last_wandb_step,
                    "wandb_run_id": wandb_run_id,
                },
                state_path,
            )
        except Exception as e:
            logger.info(f"Encountered exception when saving trainer state: {e}")

    def resolve_wandb_step(requested_step):
        resolved_step = int(requested_step)
        for candidate in (last_wandb_step, getattr(wandb_run, "step", None) if wandb_run is not None else None):
            if candidate is None:
                continue
            try:
                resolved_step = max(resolved_step, int(candidate))
            except Exception:
                continue
        return resolved_step

    def should_trigger_wallclock(last_time, interval_minutes):
        if interval_minutes is None:
            return False
        if last_time is None:
            return True
        return (time.time() - last_time) >= (interval_minutes * 60)

    def maybe_checkpoint_wallclock(epoch):
        nonlocal last_wall_clock_checkpoint
        if rank != 0:
            return
        if should_trigger_wallclock(last_wall_clock_checkpoint, checkpoint_interval_minutes):
            save_checkpoint(epoch + 1, latest_path)
            stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
            save_checkpoint(epoch + 1, os.path.join(folder, f"checkpoint_{stamp}.pt"))
            last_wall_clock_checkpoint = time.time()
            save_state()

    def maybe_checkpoint_runtime_exit():
        if max_runtime_hours is None:
            return False
        max_runtime_seconds = max_runtime_hours * 3600.0
        return (time.time() - start_time) >= max_runtime_seconds

    def maybe_abort_for_low_disk_space(context, step=None):
        if rank != 0 or min_free_disk_gb is None:
            return False
        current_free_disk_gb = free_disk_gb(run_dir)
        if current_free_disk_gb >= min_free_disk_gb:
            return False
        logger.info(
            f"{context} Free disk space is below threshold: "
            f"{current_free_disk_gb:.2f} GB available < {min_free_disk_gb:.2f} GB required."
        )
        save_state()
        maybe_log_wandb_metrics(
            {
                "system/free_disk_gb": float(current_free_disk_gb),
                "system/min_free_disk_gb": float(min_free_disk_gb),
                "system/disk_guard_triggered": 1.0,
            },
            step=0 if step is None else step,
        )
        if wandb_run is not None:
            wandb_run.finish()
        return True

    def build_world_model_fn(tokens_per_frame, auto_steps):
        def _step_predictor(reps, actions, poses):
            B, T, N_T, D = reps.size()
            reps = reps.flatten(1, 2)
            next_rep = predictor(reps, actions, poses)[:, -tokens_per_frame:]
            if normalize_reps:
                next_rep = F.layer_norm(next_rep, (next_rep.size(-1),))
            next_rep = next_rep.reshape(B, 1, N_T, D)
            next_pose = compute_new_pose(poses[:, -1:], actions[:, -1:])
            return next_rep, next_pose

        return _step_predictor

    def rollout_action_plan(context_frame, context_pose, action_plan, world_model):
        frame_traj = context_frame
        pose_traj = context_pose
        action_history = None
        for step in range(action_plan.size(1)):
            action_step = action_plan[:, step : step + 1]
            action_history = action_step if action_history is None else torch.cat([action_history, action_step], dim=1)
            next_frame, next_pose = world_model(frame_traj, action_history, pose_traj)
            frame_traj = torch.cat([frame_traj, next_frame], dim=1)
            pose_traj = torch.cat([pose_traj, next_pose], dim=1)
        return frame_traj, pose_traj

    def write_preview_images(preview_images, preview_stem):
        output_paths = {}
        for image_name, image_bgr in preview_images.items():
            output_path = qual_dir / f"{preview_stem}_{image_name}.png"
            temp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
            try:
                success = cv2.imwrite(str(temp_path), np.asarray(image_bgr, dtype=np.uint8))
                if not success:
                    raise IOError(f"cv2.imwrite returned False for {temp_path}")
                temp_path.replace(output_path)
                output_paths[image_name] = output_path
            except Exception as e:
                logger.info(f"Failed to write preview image {image_name}: {e}")
        return output_paths

    def maybe_log_wandb_metrics(payload, step):
        nonlocal last_wandb_step
        if rank != 0 or wandb_run is None:
            return
        try:
            resolved_step = resolve_wandb_step(step)
            wandb_run.log(payload, step=resolved_step)
            last_wandb_step = resolved_step
        except Exception as e:
            logger.info(f"Failed to log metrics to Weights & Biases: {e}")

    def maybe_log_wandb_media(payload, preview_paths, step):
        nonlocal last_wandb_media, last_wandb_step
        if rank != 0 or wandb_run is None:
            return
        if not should_trigger_wallclock(last_wandb_media, wandb_media_interval_minutes):
            return
        try:
            import wandb

            media_payload = dict(payload)
            preview_paths = {} if preview_paths is None else dict(preview_paths)
            if preview_paths.get("planned_latent_trajectory") is not None and os.path.exists(preview_paths["planned_latent_trajectory"]):
                media_payload["qual/planned_latent_trajectory"] = wandb.Image(
                    str(preview_paths["planned_latent_trajectory"])
                )
            if preview_paths.get("end_effector_path") is not None and os.path.exists(preview_paths["end_effector_path"]):
                media_payload["qual/end_effector_path"] = wandb.Image(str(preview_paths["end_effector_path"]))
            resolved_step = resolve_wandb_step(step)
            wandb_run.log(media_payload, step=resolved_step)
            last_wandb_media = time.time()
            last_wandb_step = resolved_step
            save_state()
        except Exception as e:
            logger.info(f"Failed to log media to Weights & Biases: {e}")

    def write_qualitative_snapshot(epoch, itr):
        nonlocal last_wall_clock_qual
        if rank != 0 or not qualitative_enabled:
            return
        if not should_trigger_wallclock(last_wall_clock_qual, qualitative_interval_minutes):
            return
        if qualitative_manifest is None:
            logger.info("Qualitative snapshot skipped (no manifest_path set).")
            last_wall_clock_qual = time.time()
            save_state()
            return

        try:
            qual_paths = read_manifest(qualitative_manifest)
        except Exception as e:
            logger.info(f"Failed to load qualitative manifest: {e}")
            last_wall_clock_qual = time.time()
            save_state()
            return

        if not qual_paths:
            logger.info("Qualitative snapshot skipped (empty manifest).")
            last_wall_clock_qual = time.time()
            save_state()
            return

        rng = np.random.default_rng(int(epoch * 100000 + itr))
        eval_transform = make_eval_transforms(crop_size=crop_size)
        qual_dataset = DROIDVideoDataset(
            data_path=qualitative_manifest,
            frames_per_clip=max_num_frames,
            transform=eval_transform,
            fps=fps,
            camera_views=camera_views,
            frameskip=1,
            camera_frame=camera_frame,
            video_reader_threads=video_reader_threads,
        )

        encoder.eval()
        predictor.eval()
        target_encoder.eval()

        entries = []
        preview_entry = None
        with torch.no_grad():
            for qual_idx, path in enumerate(qual_paths):
                if len(entries) >= qualitative_num_trajectories:
                    break
                try:
                    sample = qual_dataset.load_clip(
                        path,
                        sample_mode="center",
                        rng=rng,
                        transform=eval_transform,
                        return_raw_buffer=True,
                    )
                except Exception as e:
                    logger.info(f"Qualitative load failed for {path}: {e}")
                    continue

                buffer, actions, states, extrinsics, indices, raw_buffer = sample
                clip = torch.as_tensor(buffer, dtype=torch.float32).unsqueeze(0).to(device)
                actions_t = torch.as_tensor(actions, dtype=torch.float32).unsqueeze(0).to(device)
                states_t = torch.as_tensor(states, dtype=torch.float32).unsqueeze(0).to(device)
                extrinsics_t = torch.as_tensor(extrinsics, dtype=torch.float32).unsqueeze(0).to(device)

                h = encode_clip_tokens(target_encoder, clip, 1, max_num_frames, normalize_reps)
                z_tf, z_ar = predict_clip_tokens(
                    predictor,
                    h,
                    actions_t,
                    states_t,
                    extrinsics_t,
                    tokens_per_frame,
                    auto_steps,
                    normalize_reps,
                )
                tf_loss = latent_prediction_loss(z_tf, h, tokens_per_frame, loss_exp)
                ar_loss = latent_prediction_loss(z_ar, h, tokens_per_frame, loss_exp)
                ar_per_step = per_step_latent_l1(z_ar, h, tokens_per_frame).squeeze(0).cpu().numpy()
                frame_tokens = h.reshape(1, max_num_frames, tokens_per_frame, -1)
                observed_frame_latents = frame_tokens.mean(dim=2).squeeze(0).cpu().numpy()
                goal_l1_per_frame = torch.mean(
                    torch.abs(frame_tokens - frame_tokens[:, -1:]),
                    dim=(2, 3),
                ).squeeze(0).cpu().numpy()

                context = h[:, :tokens_per_frame].reshape(1, 1, tokens_per_frame, -1)
                goal = h[:, -tokens_per_frame:].reshape(1, 1, tokens_per_frame, -1)
                pose_context = states_t[:, :1]
                world_model = build_world_model_fn(tokens_per_frame, auto_steps)
                mpc_args = {
                    "rollout": qualitative_mpc.get("rollout", 2),
                    "samples": qualitative_mpc.get("samples", 200),
                    "topk": qualitative_mpc.get("topk", 10),
                    "cem_steps": qualitative_mpc.get("cem_steps", 8),
                    "momentum_mean": qualitative_mpc.get("momentum_mean", 0.15),
                    "momentum_std": qualitative_mpc.get("momentum_std", 0.15),
                    "maxnorm": qualitative_mpc.get("maxnorm", 0.05),
                    "verbose": False,
                    "seed": int(epoch * 100000 + itr + qual_idx),
                }
                action_plan_t, cem_diagnostics = cem(
                    context,
                    pose_context,
                    goal,
                    world_model,
                    return_diagnostics=True,
                    **mpc_args,
                )
                action_plan = action_plan_t[0].cpu().numpy()
                action_plan_t = torch.as_tensor(action_plan, dtype=torch.float32, device=device).unsqueeze(0)
                planned_frame_traj, planned_pose_traj_t = rollout_action_plan(context, pose_context, action_plan_t, world_model)
                planned_final_frame = planned_frame_traj[:, -1:]
                planning_goal_l1 = torch.mean(torch.abs(planned_final_frame - goal[:, -1:])).item()
                planned_frame_latents = planned_frame_traj.mean(dim=2).squeeze(0).cpu().numpy()
                planned_goal_l1_per_step = torch.mean(
                    torch.abs(planned_frame_traj - goal[:, -1:]),
                    dim=(2, 3),
                ).squeeze(0).cpu().numpy()
                planned_pose_traj = planned_pose_traj_t.squeeze(0).cpu().numpy()
                demo_actions = actions[: action_plan.shape[0]]
                expert_plan_l1 = float(np.mean(np.abs(action_plan - demo_actions))) if len(demo_actions) else None
                cem_elite_mean_cost = cem_diagnostics["elite_mean_cost"][0].cpu().numpy()
                cem_elite_min_cost = cem_diagnostics["elite_min_cost"][0].cpu().numpy()
                entry_idx = len(entries)

                entries.append(
                    {
                        "path": path,
                        "indices": indices.tolist(),
                        "tf_loss": float(tf_loss),
                        "ar_loss": float(ar_loss),
                        "planning_goal_l1": float(planning_goal_l1),
                        "expert_plan_l1": expert_plan_l1,
                        "goal_l1_per_frame": goal_l1_per_frame.tolist(),
                        "planned_goal_l1_per_step": planned_goal_l1_per_step.tolist(),
                        "cem_elite_mean_cost": cem_elite_mean_cost.tolist(),
                        "cem_elite_min_cost": cem_elite_min_cost.tolist(),
                        "ar_per_step": ar_per_step.tolist(),
                        "mpc_action_plan": action_plan.tolist(),
                        "planned_pose_traj": planned_pose_traj.tolist(),
                        "states": states.tolist(),
                        "actions": actions.tolist(),
                    }
                )

                # Save a compact planning pack for this entry.
                traj_path = qual_dir / f"epoch{epoch+1}_itr{itr}_sample{entry_idx}.npz"
                np.savez_compressed(
                    traj_path,
                    path=path,
                    indices=indices,
                    states=states,
                    actions=actions,
                    context_frame=raw_buffer[0],
                    goal_frame=raw_buffer[-1],
                    mpc_action_plan=action_plan,
                    planned_pose_traj=planned_pose_traj,
                    planned_goal_l1_per_step=planned_goal_l1_per_step,
                    cem_elite_mean_cost=cem_elite_mean_cost,
                    cem_elite_min_cost=cem_elite_min_cost,
                )
                if preview_entry is None:
                    preview_entry = {
                        "observed_frame_latents": observed_frame_latents,
                        "planned_frame_latents": planned_frame_latents,
                        "observed_states": states.copy(),
                        "planned_pose_traj": planned_pose_traj.copy(),
                    }

        if entries:
            summary_path = qual_dir / f"epoch{epoch+1}_itr{itr}_summary.json"
            with open(summary_path, "w") as f:
                json.dump(
                    {
                        "epoch": epoch + 1,
                        "itr": itr,
                        "num_entries": len(entries),
                        "entries": entries,
                    },
                    f,
                    indent=2,
                )

            preview_paths = {}
            if preview_entry is not None:
                preview_images = build_planning_preview_images(preview_entry)
                preview_paths = write_preview_images(
                    preview_images,
                    f"epoch{epoch+1}_itr{itr}",
                )

            expert_plan_values = [entry["expert_plan_l1"] for entry in entries if entry["expert_plan_l1"] is not None]
            maybe_log_wandb_media(
                {
                    "qual/avg_tf_loss": float(np.mean([entry["tf_loss"] for entry in entries])),
                    "qual/avg_ar_loss": float(np.mean([entry["ar_loss"] for entry in entries])),
                    "qual/avg_planning_goal_l1": float(np.mean([entry["planning_goal_l1"] for entry in entries])),
                    "qual/avg_expert_plan_l1": (
                        float(np.mean(expert_plan_values)) if expert_plan_values else float("nan")
                    ),
                    "qual/avg_cem_final_min_cost": float(np.mean([entry["cem_elite_min_cost"][-1] for entry in entries])),
                    "qual/num_entries": len(entries),
                },
                preview_paths,
                epoch * ipe + itr,
            )

        encoder.train()
        predictor.train()
        target_encoder.train()
        last_wall_clock_qual = time.time()
        save_state()

    logger.info("Initializing loader...")
    unsupervised_sampler.set_epoch(start_epoch)
    loader = iter(unsupervised_loader)

    start_time = time.time()
    if maybe_abort_for_low_disk_space("Startup disk guard triggered."):
        return

    if skip_batches > 0:
        logger.info(f"Skip {skip_batches} batches")
        # -- update distributed-data-loader epoch

        for itr in range(skip_batches):
            if itr % 10 == 0:
                logger.info(f"Skip {itr}/{skip_batches} batches")
            try:
                _ = next(loader)
            except Exception:
                loader = iter(unsupervised_loader)
                _ = next(loader)

    if sync_gc:
        gc.disable()
        gc.collect()

    # -- TRAINING LOOP
    for epoch in range(start_epoch, num_epochs):
        logger.info("Epoch %d" % (epoch + 1))

        loss_meter = AverageMeter()
        jloss_meter = AverageMeter()
        sloss_meter = AverageMeter()
        iter_time_meter = AverageMeter()
        gpu_time_meter = AverageMeter()
        data_elapsed_time_meter = AverageMeter()

        for itr in range(ipe):
            itr_start_time = time.time()
            step = epoch * ipe + itr
            if maybe_abort_for_low_disk_space("Disk guard triggered during training.", step=step):
                return

            iter_retries = 0
            iter_successful = False
            while not iter_successful:
                try:
                    sample = next(loader)
                    iter_successful = True
                except StopIteration:
                    logger.info("Exhausted data loaders. Refreshing...")
                    unsupervised_sampler.set_epoch(epoch)
                    loader = iter(unsupervised_loader)
                except Exception as e:
                    NUM_RETRIES = 5
                    if iter_retries < NUM_RETRIES:
                        logger.warning(f"Encountered exception when loading data (num retries {iter_retries}):\n{e}")
                        iter_retries += 1
                        time.sleep(5)
                    else:
                        logger.warning(f"Exceeded max retries ({NUM_RETRIES}) when loading data. Skipping batch.")
                        raise e

            def load_clips():
                clips = sample[0].to(device, non_blocking=True)  # [B C T H W]
                actions = sample[1].to(device, dtype=torch.float, non_blocking=True)  # [B T-1 7]
                states = sample[2].to(device, dtype=torch.float, non_blocking=True)  # [B T 7]
                extrinsics = sample[3].to(device, dtype=torch.float, non_blocking=True)  # [B T 7]
                return (clips, actions, states, extrinsics)

            clips, actions, states, extrinsics = load_clips()
            data_elapsed_time_ms = (time.time() - itr_start_time) * 1000.0

            if sync_gc and (itr + 1) % GARBAGE_COLLECT_ITR_FREQ == 0:
                logger.info("Running garbage collection...")
                gc.collect()

            def train_step():
                _new_lr = scheduler.step()
                _new_wd = wd_scheduler.step()
                # --

                def forward_target(c):
                    with torch.no_grad():
                        return encode_clip_tokens(target_encoder, c, batch_size, max_num_frames, normalize_reps)

                # Step 1. Forward
                with torch.cuda.amp.autocast(dtype=dtype, enabled=mixed_precision):
                    h = forward_target(clips)
                    z_tf, z_ar = predict_clip_tokens(
                        predictor,
                        h,
                        actions,
                        states,
                        extrinsics,
                        tokens_per_frame,
                        auto_steps,
                        normalize_reps,
                    )
                    jloss = latent_prediction_loss(z_tf, h, tokens_per_frame, loss_exp)
                    sloss = latent_prediction_loss(z_ar, h, tokens_per_frame, loss_exp)
                    loss = jloss + sloss

                # Step 2. Backward & step
                if mixed_precision:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if mixed_precision:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()

                return (
                    float(loss),
                    float(jloss),
                    float(sloss),
                    _new_lr,
                    _new_wd,
                )

            (
                loss,
                jloss,
                sloss,
                _new_lr,
                _new_wd,
            ), gpu_etime_ms = gpu_timer(train_step)
            iter_elapsed_time_ms = (time.time() - itr_start_time) * 1000.0
            tokens_per_sec = estimate_video_tokens_per_second(
                batch_size, max_num_frames, tokens_per_frame, iter_elapsed_time_ms, world_size=world_size
            )
            gpu_busy_ratio = float(np.clip(gpu_etime_ms / max(iter_elapsed_time_ms, 1.0), 0.0, 1.0))
            data_stall_ratio = float(np.clip(data_elapsed_time_ms / max(iter_elapsed_time_ms, 1.0), 0.0, 1.0))
            loss_meter.update(loss)
            jloss_meter.update(jloss)
            sloss_meter.update(sloss)
            iter_time_meter.update(iter_elapsed_time_ms)
            gpu_time_meter.update(gpu_etime_ms)
            data_elapsed_time_meter.update(data_elapsed_time_ms)

            # -- Logging
            def log_stats():
                csv_logger.log(
                    epoch + 1,
                    itr,
                    loss,
                    iter_elapsed_time_ms,
                    gpu_etime_ms,
                    data_elapsed_time_ms,
                    tokens_per_sec,
                )
                if (itr % log_freq == 0) or (itr == ipe - 1) or np.isnan(loss) or np.isinf(loss):
                    logger.info(
                        "[%d, %5d] loss: %.3f [%.2f, %.2f] "
                        "[wd: %.2e] [lr: %.2e] "
                        "[mem: %.2e] [tokens/s: %.1f] "
                        "[gpu-busy: %.2f] "
                        "[data-stall: %.2f] "
                        "[iter: %.1f ms] "
                        "[gpu: %.1f ms] "
                        "[data: %.1f ms]"
                        % (
                            epoch + 1,
                            itr,
                            loss_meter.avg,
                            jloss_meter.avg,
                            sloss_meter.avg,
                            _new_wd,
                            _new_lr,
                            torch.cuda.max_memory_allocated() / 1024.0**2,
                            tokens_per_sec,
                            gpu_busy_ratio,
                            data_stall_ratio,
                            iter_time_meter.avg,
                            gpu_time_meter.avg,
                            data_elapsed_time_meter.avg,
                        )
                    )
                if (itr % wandb_log_interval_steps == 0) or (itr == ipe - 1):
                    maybe_log_wandb_metrics(
                        {
                            "train/loss": float(loss),
                            "train/jloss": float(jloss),
                            "train/sloss": float(sloss),
                            "train/lr": float(_new_lr),
                            "train/wd": float(_new_wd),
                            "perf/tokens_per_sec": float(tokens_per_sec),
                            "perf/iter_time_ms": float(iter_elapsed_time_ms),
                            "perf/gpu_time_ms": float(gpu_etime_ms),
                            "perf/data_time_ms": float(data_elapsed_time_ms),
                            "perf/gpu_busy_ratio": gpu_busy_ratio,
                            "perf/data_stall_ratio": data_stall_ratio,
                            "perf/max_memory_mb": float(torch.cuda.max_memory_allocated() / 1024.0**2),
                            "system/free_disk_gb": float(free_disk_gb(run_dir)),
                            "epoch": epoch + 1,
                            "iter": itr,
                        },
                        step,
                    )

            log_stats()
            assert not np.isnan(loss), "loss is nan"
            if qualitative_enabled:
                write_qualitative_snapshot(epoch, itr)
            maybe_checkpoint_wallclock(epoch)
            if maybe_checkpoint_runtime_exit():
                logger.info("Max runtime reached. Saving final checkpoint and exiting...")
                save_checkpoint(epoch + 1, latest_path)
                save_state()
                if wandb_run is not None:
                    wandb_run.finish()
                return

        # -- Save Checkpoint
        logger.info("avg. loss %.3f" % loss_meter.avg)
        # -- Save Last
        if epoch % CHECKPOINT_FREQ == 0 or epoch == (num_epochs - 1):
            save_checkpoint(epoch + 1, latest_path)
            if save_every_freq > 0 and epoch % save_every_freq == 0:
                save_every_file = f"e{epoch}.pt"
                save_every_path = os.path.join(folder, save_every_file)
                save_checkpoint(epoch + 1, save_every_path)
        maybe_checkpoint_wallclock(epoch)
        if maybe_checkpoint_runtime_exit():
            logger.info("Max runtime reached at epoch end. Saving final checkpoint and exiting...")
            save_checkpoint(epoch + 1, latest_path)
            save_state()
            if wandb_run is not None:
                wandb_run.finish()
            return

    if wandb_run is not None:
        wandb_run.finish()
