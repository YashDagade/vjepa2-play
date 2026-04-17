import torch
import torch.nn.functional as F


def encode_clip_tokens(model, clips, batch_size, num_frames, normalize_reps=True):
    clips = clips.permute(0, 2, 1, 3, 4).flatten(0, 1).unsqueeze(2).repeat(1, 1, 2, 1, 1)
    reps = model(clips)
    reps = reps.reshape(batch_size, num_frames, -1, reps.size(-1)).flatten(1, 2)
    if normalize_reps:
        reps = F.layer_norm(reps, (reps.size(-1),))
    return reps


def predict_clip_tokens(
    predictor,
    target_tokens,
    actions,
    states,
    extrinsics,
    tokens_per_frame,
    auto_steps,
    normalize_reps=True,
):
    def _step_predictor(_z, _a, _s, _e):
        _z = predictor(_z, _a, _s, _e)
        if normalize_reps:
            _z = F.layer_norm(_z, (_z.size(-1),))
        return _z

    z_context = target_tokens[:, :-tokens_per_frame]
    z_tf = _step_predictor(z_context, actions, states[:, :-1], extrinsics[:, :-1])

    z_rollout = torch.cat([target_tokens[:, :tokens_per_frame], z_tf[:, :tokens_per_frame]], dim=1)
    for step in range(1, auto_steps):
        z_next = _step_predictor(
            z_rollout,
            actions[:, : step + 1],
            states[:, : step + 1],
            extrinsics[:, : step + 1],
        )[:, -tokens_per_frame:]
        z_rollout = torch.cat([z_rollout, z_next], dim=1)
    z_ar = z_rollout[:, tokens_per_frame:]

    return z_tf, z_ar


def latent_prediction_loss(pred_tokens, target_tokens, tokens_per_frame, loss_exp=1.0):
    target = target_tokens[:, tokens_per_frame : pred_tokens.size(1) + tokens_per_frame]
    return torch.mean(torch.abs(pred_tokens - target) ** loss_exp) / loss_exp


def per_step_latent_l1(pred_tokens, target_tokens, tokens_per_frame):
    target = target_tokens[:, tokens_per_frame : pred_tokens.size(1) + tokens_per_frame]
    num_steps = pred_tokens.size(1) // tokens_per_frame
    diffs = torch.abs(pred_tokens - target).reshape(
        pred_tokens.size(0), num_steps, tokens_per_frame, pred_tokens.size(-1)
    )
    return diffs.mean(dim=(2, 3))


def estimate_video_tokens_per_second(batch_size, num_frames, tokens_per_frame, iter_time_ms, world_size=1):
    if iter_time_ms <= 0:
        return 0.0
    total_tokens = batch_size * num_frames * tokens_per_frame * max(world_size, 1)
    return float(total_tokens / (iter_time_ms / 1000.0))
