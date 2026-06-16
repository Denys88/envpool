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
"""Determinism + semantics tests for AntSumo (TimeChamber MA_Ant_Sumo port)."""

import numpy as np
from absl.testing import absltest

import envpool.mujoco.dmc.registration  # noqa: F401
from envpool.registration import make_gymnasium


class _MujocoDmcSumoTest(absltest.TestCase):
    def rollout(self, seed, num_envs=4, num_steps=200):
        env = make_gymnasium("AntSumo-v1", num_envs=num_envs, seed=seed)
        env.reset()
        rng = np.random.RandomState(0)
        out = []
        for _ in range(num_steps):
            o, r, term, trunc, info = env.step(
                rng.uniform(-1, 1, (num_envs, 2, 8)))
            out.append(np.concatenate([o.ravel(), r.ravel()]))
        return np.stack(out)

    def test_deterministic(self) -> None:
        a = self.rollout(0)
        b = self.rollout(0)
        c = self.rollout(1)
        np.testing.assert_allclose(a, b)
        self.assertFalse(np.allclose(a, c))

    def test_spawn_distribution(self) -> None:
        env = make_gymnasium("AntSumo-v1", num_envs=64, seed=3)
        o, _ = env.reset()
        p0 = o[:, 0, 0:2]
        p1 = o[:, 1, 0:2]
        r0 = np.linalg.norm(p0, axis=1)
        # per-axis radii in (1, 3] imply total radius in (1, 3*sqrt(2)]...
        # but per TimeChamber both axes are < 3, so xy each within [-3, 3]
        self.assertTrue((np.abs(p0) <= 3.0 + 1e-9).all())
        self.assertTrue((r0 > 0.5).all())
        # opponents spawn on the opposite side
        self.assertTrue((np.sum(p0 * p1, axis=1) < 0).all())
        # initial height
        np.testing.assert_allclose(o[:, 0, 2], 1.0)
        # relative xy consistency
        np.testing.assert_allclose(
            o[:, 0, 36:38], p0 - p1, atol=1e-9)
        # symmetric obs: player 1's "self" is player 0's "opponent"
        np.testing.assert_allclose(o[:, 1, 0:3], o[:, 0, 29:32], atol=1e-9)

    def test_standing_is_alive(self) -> None:
        """Zero-action ants settle above the termination height, full hp."""
        env = make_gymnasium("AntSumo-v1", num_envs=4, seed=0)
        env.reset()
        for _ in range(180):
            o, r, term, trunc, info = env.step(np.zeros((4, 2, 8)))
        self.assertTrue((o[:, :, 2] > 0.31).all())
        np.testing.assert_allclose(info["players_hp"], 100.0)
        self.assertFalse(term.any())

    def test_win_lose_terminal(self) -> None:
        """Random play eventually ends episodes with zero-sum +-2000."""
        env = make_gymnasium("AntSumo-v1", num_envs=16, seed=7)
        env.reset()
        rng = np.random.RandomState(1)
        seen = 0
        for _ in range(1000):
            o, r, term, trunc, info = env.step(
                rng.uniform(-1, 1, (16, 2, 8)))
            for j in np.where(term)[0]:
                pr = info["players_reward"][j]
                outf = info["players_out"][j]
                self.assertEqual(outf.sum(), 1.0)  # exactly one loser
                loser = int(outf.argmax())
                # sparse terms dominate: loser ~-2000, winner ~+2000
                self.assertLess(pr[loser], -1900)
                self.assertGreater(pr[1 - loser], 1900)
                seen += 1
            if seen >= 5:
                break
        self.assertGreaterEqual(seen, 5)


if __name__ == "__main__":
    absltest.main()
