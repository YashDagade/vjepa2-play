import unittest

import torch

from app.vjepa_droid.mpc import cem


class TestDroidMPC(unittest.TestCase):
    def test_cem_returns_expected_shape(self):
        def world_model(frame_traj, action_traj, pose_traj):
            last_frame = frame_traj[:, -1:]
            delta = action_traj[:, -1:, :3].mean(dim=-1, keepdim=True).unsqueeze(-1)
            next_frame = last_frame + delta
            next_pose = pose_traj[:, -1:].clone()
            next_pose[..., :3] = next_pose[..., :3] + action_traj[:, -1:, :3]
            return next_frame, next_pose

        context = torch.zeros(1, 1, 4, 2)
        goal = torch.ones(1, 1, 4, 2) * 0.1
        pose = torch.zeros(1, 1, 7)

        actions = cem(
            context,
            pose,
            goal,
            world_model,
            rollout=2,
            samples=32,
            topk=4,
            cem_steps=3,
            seed=11,
        )

        self.assertEqual(tuple(actions.shape), (1, 2, 7))
        self.assertTrue(torch.all(actions[..., 3:6] == 0))

    def test_cem_can_return_diagnostics(self):
        def world_model(frame_traj, action_traj, pose_traj):
            last_frame = frame_traj[:, -1:]
            delta = action_traj[:, -1:, :3].mean(dim=-1, keepdim=True).unsqueeze(-1)
            next_frame = last_frame + delta
            next_pose = pose_traj[:, -1:].clone()
            next_pose[..., :3] = next_pose[..., :3] + action_traj[:, -1:, :3]
            return next_frame, next_pose

        context = torch.zeros(1, 1, 4, 2)
        goal = torch.ones(1, 1, 4, 2) * 0.1
        pose = torch.zeros(1, 1, 7)

        actions, diagnostics = cem(
            context,
            pose,
            goal,
            world_model,
            rollout=2,
            samples=32,
            topk=4,
            cem_steps=3,
            seed=11,
            return_diagnostics=True,
        )

        self.assertEqual(tuple(actions.shape), (1, 2, 7))
        self.assertEqual(tuple(diagnostics["elite_mean_cost"].shape), (1, 3))
        self.assertEqual(tuple(diagnostics["elite_min_cost"].shape), (1, 3))
