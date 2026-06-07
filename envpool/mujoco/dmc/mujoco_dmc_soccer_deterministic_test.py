# Copyright 2022 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Determinism + spec checks for envpool BoxheadSoccer."""

import numpy as np
from absl.testing import absltest

import envpool.mujoco.dmc.registration  # noqa: F401
from envpool.registration import make_dm, make_gymnasium

_OBS_KEYS = [
    "ball_ego_position", "sensors_velocimeter", "others_ego_position",
    "team_goal_mid", "stats_vel_to_ball", "prev_action",
]


class _MujocoDmcSoccerDeterministicTest(absltest.TestCase):
    def rollout(self, task_id, act_dim, seed, num_envs=4, num_steps=100):
        env = make_dm(task_id, num_envs=num_envs, seed=seed)
        env.reset()
        rng = np.random.RandomState(0)
        out = []
        for _ in range(num_steps):
            action = rng.uniform(
                -1, 1, size=(num_envs, 2, act_dim)
            ).astype(np.float64)
            ts = env.step(action)
            out.append(
                np.concatenate(
                    [np.asarray(getattr(ts.observation, k)).ravel()
                     for k in _OBS_KEYS]
                )
            )
        return np.stack(out)

    def test_deterministic_boxhead(self) -> None:
        a = self.rollout("BoxheadSoccer-v1", 3, 0)
        b = self.rollout("BoxheadSoccer-v1", 3, 0)
        c = self.rollout("BoxheadSoccer-v1", 3, 1)
        np.testing.assert_allclose(a, b)
        self.assertFalse(np.allclose(a, c))

    def test_deterministic_ant(self) -> None:
        a = self.rollout("AntSoccer-v1", 8, 0)
        b = self.rollout("AntSoccer-v1", 8, 0)
        c = self.rollout("AntSoccer-v1", 8, 1)
        np.testing.assert_allclose(a, b)
        self.assertFalse(np.allclose(a, c))

    def test_deterministic_humanoid(self) -> None:
        a = self.rollout("HumanoidSoccer-v1", 56, 0, num_steps=40)
        b = self.rollout("HumanoidSoccer-v1", 56, 0, num_steps=40)
        c = self.rollout("HumanoidSoccer-v1", 56, 1, num_steps=40)
        np.testing.assert_allclose(a, b)
        self.assertFalse(np.allclose(a, c))

    def test_shapes(self) -> None:
        num_envs = 3
        env = make_gymnasium("BoxheadSoccer-v1", num_envs=num_envs, seed=0)
        obs, _ = env.reset()
        # 1v1 -> 2 players per env
        self.assertEqual(obs["ball_ego_position"].shape, (num_envs, 2, 3))
        self.assertEqual(obs["others_ego_position"].shape, (num_envs, 2, 1, 3))
        self.assertEqual(
            obs["others_ego_orientation"].shape, (num_envs, 2, 1, 9)
        )
        self.assertEqual(obs["team_goal_mid"].shape, (num_envs, 2, 3))
        env.step(np.zeros((num_envs, 2, 3), dtype=np.float64))

        env = make_gymnasium("AntSoccer-v1", num_envs=num_envs, seed=0)
        obs, _ = env.reset()
        self.assertEqual(obs["joints_pos"].shape, (num_envs, 2, 8))
        self.assertEqual(obs["end_effectors_pos"].shape, (num_envs, 2, 12))
        self.assertEqual(obs["bodies_pos"].shape, (num_envs, 2, 39))
        self.assertEqual(obs["bodies_quats"].shape, (num_envs, 2, 52))
        self.assertEqual(obs["appendages_pos"].shape, (num_envs, 2, 12))
        env.step(np.zeros((num_envs, 2, 8), dtype=np.float64))

        env = make_gymnasium("HumanoidSoccer-v1", num_envs=num_envs, seed=0)
        obs, _ = env.reset()
        self.assertEqual(obs["joints_pos"].shape, (num_envs, 2, 56))
        self.assertEqual(obs["end_effectors_pos"].shape, (num_envs, 2, 12))
        self.assertEqual(obs["appendages_pos"].shape, (num_envs, 2, 15))
        self.assertNotIn("bodies_pos", obs)
        env.step(np.zeros((num_envs, 2, 56), dtype=np.float64))


if __name__ == "__main__":
    absltest.main()
