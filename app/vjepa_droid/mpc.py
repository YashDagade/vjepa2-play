import numpy as np
import torch
from scipy.spatial.transform import Rotation

from src.utils.logging import get_logger

logger = get_logger(__name__, force=True)


def l1(a, b):
    return torch.mean(torch.abs(a - b), dim=-1)


def round_small_elements(tensor, threshold):
    mask = torch.abs(tensor) < threshold
    new_tensor = tensor.clone()
    new_tensor[mask] = 0
    return new_tensor


def _expand_for_samples(tensor, samples):
    return tensor.unsqueeze(1).expand(tensor.size(0), samples, *tensor.shape[1:])


def cem(
    context_frame,
    context_pose,
    goal_frame,
    world_model,
    rollout=1,
    cem_steps=10,
    momentum_mean=0.25,
    momentum_std=0.95,
    momentum_mean_gripper=0.15,
    momentum_std_gripper=0.15,
    samples=100,
    topk=10,
    verbose=False,
    maxnorm=0.05,
    axis=None,
    objective=l1,
    close_gripper=None,
    seed=0,
    return_diagnostics=False,
):
    """Cross-Entropy Method planning for latent-action rollouts.

    Inputs are batched over the first dimension and may be used with `B > 1`,
    though the current qualitative path uses `B = 1`.
    """

    axis = {} if axis is None else axis
    batch_size = context_frame.size(0)
    device = context_frame.device
    generator = torch.Generator(device=device).manual_seed(seed)

    mean = torch.zeros((batch_size, rollout, 4), device=device)
    std = torch.ones((batch_size, rollout, 4), device=device)
    std[..., :3] *= maxnorm
    elite_mean_cost = []
    elite_min_cost = []

    for ax, val in axis.items():
        mean[..., ax] = val

    expanded_context_frame = _expand_for_samples(context_frame, samples)
    expanded_goal_frame = _expand_for_samples(goal_frame, samples)
    expanded_context_pose = _expand_for_samples(context_pose, samples)

    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, topk)

    def sample_action_sequences(cur_mean, cur_std):
        candidates = torch.randn(
            batch_size,
            samples,
            rollout,
            4,
            generator=generator,
            device=device,
        )
        candidates = candidates * cur_std.unsqueeze(1) + cur_mean.unsqueeze(1)
        candidates[:, 0] = cur_mean
        candidates[..., :3] = torch.clip(candidates[..., :3], min=-maxnorm, max=maxnorm)
        candidates[..., -1:] = torch.clip(candidates[..., -1:], min=-0.75, max=0.75)
        for ax, val in axis.items():
            candidates[..., ax] = val
        return candidates

    def rollout_candidates(condensed_candidates):
        frame_traj = expanded_context_frame.reshape(batch_size * samples, *context_frame.shape[1:])
        pose_traj = expanded_context_pose.reshape(batch_size * samples, *context_pose.shape[1:])
        full_action_traj = None

        for step in range(rollout):
            action_step = condensed_candidates[:, :, step]
            full_action_step = torch.cat(
                [
                    action_step[..., :3],
                    torch.zeros((batch_size, samples, 3), device=device),
                    action_step[..., -1:],
                ],
                dim=-1,
            )
            if close_gripper is not None and step >= close_gripper:
                full_action_step[..., -1] = 1.0

            action_step_flat = full_action_step.reshape(batch_size * samples, 1, 7)
            if full_action_traj is None:
                full_action_traj = action_step_flat
            else:
                full_action_traj = torch.cat([full_action_traj, action_step_flat], dim=1)

            next_frame, next_pose = world_model(frame_traj, full_action_traj, pose_traj)
            frame_traj = torch.cat([frame_traj, next_frame], dim=1)
            pose_traj = torch.cat([pose_traj, next_pose], dim=1)

        final_frame = frame_traj[:, -1].reshape(batch_size, samples, *frame_traj.shape[2:])
        full_action_traj = full_action_traj.reshape(batch_size, samples, rollout, 7)
        return full_action_traj, final_frame

    for _ in range(cem_steps):
        candidates = sample_action_sequences(mean, std)
        full_action_traj, final_frame = rollout_candidates(candidates)
        costs = objective(
            final_frame.flatten(2),
            expanded_goal_frame[:, :, -1].flatten(2),
        )
        topk_vals, topk_inds = torch.topk(costs, k=topk, dim=1, largest=False)
        elite_mean_cost.append(topk_vals.mean(dim=1).detach().cpu())
        elite_min_cost.append(topk_vals.min(dim=1).values.detach().cpu())
        topk_candidates = candidates[batch_indices, topk_inds]

        mean_selected = topk_candidates.mean(dim=1)
        std_selected = torch.clamp(topk_candidates.std(dim=1), min=1e-4)
        mean = torch.cat(
            [
                mean_selected[..., :3] * (1.0 - momentum_mean) + mean[..., :3] * momentum_mean,
                mean_selected[..., -1:] * (1.0 - momentum_mean_gripper)
                + mean[..., -1:] * momentum_mean_gripper,
            ],
            dim=-1,
        )
        std = torch.cat(
            [
                std_selected[..., :3] * (1.0 - momentum_std) + std[..., :3] * momentum_std,
                std_selected[..., -1:] * (1.0 - momentum_std_gripper) + std[..., -1:] * momentum_std_gripper,
            ],
            dim=-1,
        )
        if verbose:
            logger.info(f"CEM elite cost mean: {topk_vals.mean().item():.6f}")

    actions = torch.cat(
        [
            mean[..., :3],
            torch.zeros((batch_size, rollout, 3), device=device),
            round_small_elements(mean[..., -1:], 0.25),
        ],
        dim=-1,
    )
    if not return_diagnostics:
        return actions

    diagnostics = {
        "elite_mean_cost": torch.stack(elite_mean_cost, dim=1),
        "elite_min_cost": torch.stack(elite_min_cost, dim=1),
    }
    return actions, diagnostics


def compute_new_pose(pose, action):
    device, dtype = pose.device, pose.dtype
    pose = pose[:, 0].detach().cpu().numpy()
    action = action[:, 0].detach().cpu().numpy()

    new_xyz = pose[:, :3] + action[:, :3]
    thetas = pose[:, 3:6]
    delta_thetas = action[:, 3:6]
    matrices = [Rotation.from_euler("xyz", theta, degrees=False).as_matrix() for theta in thetas]
    delta_matrices = [Rotation.from_euler("xyz", theta, degrees=False).as_matrix() for theta in delta_thetas]
    angle_diff = [delta_matrices[t] @ matrices[t] for t in range(len(matrices))]
    angle_diff = [Rotation.from_matrix(mat).as_euler("xyz", degrees=False) for mat in angle_diff]
    new_angle = np.stack([d for d in angle_diff], axis=0)
    new_closedness = np.clip(pose[:, -1:] + action[:, -1:], 0, 1)
    new_pose = np.concatenate([new_xyz, new_angle, new_closedness], axis=-1)
    return torch.from_numpy(new_pose).to(device).to(dtype)[:, None]
