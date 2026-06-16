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
"""Throughput benchmark: envpool BoxheadSoccer vs native dm_control soccer."""

import os
import time

import numpy as np
from absl.testing import absltest

import envpool.mujoco.dmc.registration  # noqa: F401
from envpool.registration import make_dm


class _MujocoDmcSoccerBenchmarkTest(absltest.TestCase):
    def _make_dmc(self, walker):
        from dm_control import composer
        from dm_control.locomotion import soccer

        if walker == "Humanoid":
            # build without the CMU mocap initializer (no h5py / 466MB download)
            from dm_control.locomotion.soccer import Task, soccer_ball
            from dm_control.locomotion.soccer.humanoid import Humanoid
            from dm_control.locomotion.soccer.pitch import (
                MINI_FOOTBALL_GOAL_SIZE,
                Pitch,
            )
            from dm_control.locomotion.soccer.team import (
                RGBA_BLUE,
                RGBA_RED,
                Player,
                Team,
            )

            def mk(n, i, t, c):
                return Player(
                    team=t,
                    walker=Humanoid(
                        name=n, walker_id=i, marker_rgba=c,
                        visual=Humanoid.Visual.JERSEY, initializer=None,
                    ),
                )

            players = [mk("home0", 0, Team.HOME, RGBA_BLUE),
                       mk("away0", 1, Team.AWAY, RGBA_RED)]
            task = Task(
                players=players,
                arena=Pitch(size=(12, 9), goal_size=MINI_FOOTBALL_GOAL_SIZE),
                ball=soccer_ball.regulation_soccer_ball(),
            )
            return composer.Environment(
                task=task, time_limit=45.0, random_state=0
            )
        wtype = {"Boxhead": soccer.WalkerType.BOXHEAD,
                 "Ant": soccer.WalkerType.ANT}[walker]
        return soccer.load(
            team_size=1, time_limit=45.0, walker_type=wtype, random_state=0,
        )

    def _bench(self, task_id, walker, act_dim) -> None:
        warmup, steps = 20, 200
        rng = np.random.RandomState(0)

        # --- native dm_control (single env, python control loop) ---
        denv = self._make_dmc(walker)
        denv.reset()
        aspec = denv.action_spec()

        def dm_action():
            return [
                rng.uniform(s.minimum, s.maximum).astype(np.float64)
                for s in aspec
            ]

        for _ in range(warmup):
            if denv.step(dm_action()).last():
                denv.reset()
        t0 = time.time()
        for _ in range(steps):
            if denv.step(dm_action()).last():
                denv.reset()
        dm_sps = steps / (time.time() - t0)

        # --- envpool (batched across threads) ---
        num_envs = max(8, (os.cpu_count() or 8))
        env = make_dm(task_id, num_envs=num_envs, seed=0)
        env.reset()

        def ep_action():
            return rng.uniform(
                -1, 1, size=(num_envs, 2, act_dim)
            ).astype(np.float64)

        for _ in range(warmup):
            env.step(ep_action())
        t0 = time.time()
        for _ in range(steps):
            env.step(ep_action())
        ep_sps = steps * num_envs / (time.time() - t0)

        print(f"\n=============== {task_id} throughput ===============")
        print(f"dm_control (1 env)        : {dm_sps:10.1f} control steps/s")
        print(f"envpool ({num_envs:3d} envs)        : {ep_sps:10.1f} "
              f"control steps/s")
        print(f"speedup                   : {ep_sps / dm_sps:10.1f}x")
        print("=========================================================")
        self.assertGreater(ep_sps, dm_sps)

    def test_benchmark(self) -> None:
        self._bench("BoxheadSoccer-v1", "Boxhead", 3)
        self._bench("AntSoccer-v1", "Ant", 8)
        self._bench("HumanoidSoccer-v1", "Humanoid", 56)


if __name__ == "__main__":
    absltest.main()
