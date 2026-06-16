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
"""Align envpool soccer (BoxHead, Ant) against dm_control locomotion soccer."""

import numpy as np
from absl.testing import absltest
from dm_control import composer
from dm_control.locomotion.soccer import (
    SoccerBall,
    Task,
    WalkerType,
    _make_players,
)
from dm_control.locomotion.soccer.pitch import Pitch

import envpool.mujoco.dmc.registration  # noqa: F401
from envpool.registration import make_dm

# observation keys that map 1:1 by name (flattened comparison)
_COMMON_KEYS = [
    "joints_pos", "joints_vel", "body_height", "end_effectors_pos",
    "world_zaxis", "sensors_velocimeter", "sensors_gyro",
    "sensors_accelerometer", "prev_action", "ball_ego_position",
    "ball_ego_linear_velocity", "ball_ego_angular_velocity",
    "team_goal_back_right", "team_goal_mid", "team_goal_front_left",
    "field_front_left", "opponent_goal_back_left", "opponent_goal_mid",
    "opponent_goal_front_right", "field_back_right", "stats_vel_to_ball",
    "stats_closest_vel_to_ball", "stats_veloc_forward",
    "stats_vel_ball_to_goal", "stats_teammate_spread_out",
    "stats_home_score", "stats_away_score",
]
_ANT_EXTRA_KEYS = ["appendages_pos", "bodies_pos", "bodies_quats"]
_HUMANOID_EXTRA_KEYS = ["appendages_pos"]
# envpool stacks per-other observations; for 1v1 the single "other" is opponent_0
_OTHERS_MAP = {
    "others_ego_position": "opponent_0_ego_position",
    "others_ego_linear_velocity": "opponent_0_ego_linear_velocity",
    "others_ego_end_effectors_pos": "opponent_0_ego_end_effectors_pos",
    "others_ego_orientation": "opponent_0_ego_orientation",
    "others_end_effectors_pos": "opponent_0_end_effectors_pos",
}
_RENAMED = {"stats_avg_teammate_dist": "stats_home_avg_teammate_dist"}

_WALKERS = {
    "Boxhead": (WalkerType.BOXHEAD, _COMMON_KEYS, 3),
    "Ant": (WalkerType.ANT, _COMMON_KEYS + _ANT_EXTRA_KEYS, 8),
    "Humanoid": (WalkerType.HUMANOID, _COMMON_KEYS + _HUMANOID_EXTRA_KEYS, 56),
}


class _MujocoDmcSoccerAlignTest(absltest.TestCase):
    def make_dmc(self, walker: str) -> composer.Environment:
        if walker in ("Boxhead", "Ant"):
            wtype = _WALKERS[walker][0]
            players = _make_players(1, wtype)
            task = Task(
                players=players, arena=Pitch(size=(12, 9)), ball=SoccerBall()
            )
        else:  # Humanoid: build without the CMU mocap initializer (no h5py)
            from dm_control.locomotion.soccer import soccer_ball
            from dm_control.locomotion.soccer.humanoid import Humanoid
            from dm_control.locomotion.soccer.pitch import (
                MINI_FOOTBALL_GOAL_SIZE,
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

            players = [
                mk("home0", 0, Team.HOME, RGBA_BLUE),
                mk("away0", 1, Team.AWAY, RGBA_RED),
            ]
            task = Task(
                players=players,
                arena=Pitch(size=(12, 9), goal_size=MINI_FOOTBALL_GOAL_SIZE),
                ball=soccer_ball.regulation_soccer_ball(),
            )
        return composer.Environment(task=task, time_limit=45.0, random_state=0)

    def dmc_obs(self, denv, qpos, qvel):
        import mujoco

        with denv.physics.reset_context():
            denv.physics.data.qpos[:] = qpos
            denv.physics.data.qvel[:] = qvel
        # envpool computes reset observations after PhysicsAfterReset, which
        # forwards with actuation disabled; match that for the accelerometer
        # (an acc-stage sensor sensitive to actuator forces at ctrl=0).
        old = denv.physics.model.opt.disableflags
        denv.physics.model.opt.disableflags = (
            old | mujoco.mjtDisableBit.mjDSBL_ACTUATION
        )
        denv.physics.forward()
        denv.physics.model.opt.disableflags = old
        # re-sample observables from the injected state (plain update() keeps the
        # pre-injection reset values buffered).
        denv._observation_updater.reset(denv.physics, denv.random_state)
        return denv._observation_updater.get_observation()

    def compare(self, obs, dobs, keys, atol, label, skip=()):
        errs = {}
        for p in range(2):
            for k in keys:
                if k in skip:
                    continue
                a = np.asarray(getattr(obs, k)[0, p]).ravel()
                b = np.asarray(dobs[p][k]).ravel()
                if a.size:
                    errs[(p, k)] = (float(np.max(np.abs(a - b))), a, b)
            for ek, dk in _OTHERS_MAP.items():
                a = np.asarray(getattr(obs, ek)[0, p, 0]).ravel()
                b = np.asarray(dobs[p][dk]).ravel()
                errs[(p, ek)] = (float(np.max(np.abs(a - b))), a, b)
            for ek, dk in _RENAMED.items():
                a = np.asarray(getattr(obs, ek)[0, p]).ravel()
                b = np.asarray(dobs[p][dk]).ravel()
                errs[(p, ek)] = (float(np.max(np.abs(a - b))), a, b)
        max_err = max(v[0] for v in errs.values())
        print(f"[{label}] max obs error = {max_err:.3e}")
        for (p, k), (e, a, b) in sorted(
            errs.items(), key=lambda kv: -kv[1][0]
        )[:6]:
            if e > atol:
                print(f"  p{p} {k}: err={e:.3e} ep={a} dm={b}")
        self.assertLess(max_err, atol, f"{label}: obs mismatch {max_err}")

    def _run(self, walker: str) -> None:
        _, keys, act_dim = _WALKERS[walker]
        task_id = f"{walker}Soccer-v1"

        # reset-state alignment over several resets
        env = make_dm(task_id, num_envs=1, seed=0)
        denv = self.make_dmc(walker)
        for trial in range(5):
            ts = env.reset()
            obs = ts.observation
            qpos = np.asarray(obs.qpos0[0], dtype=np.float64)
            qvel = np.asarray(obs.qvel0[0], dtype=np.float64)
            dobs = self.dmc_obs(denv, qpos, qvel)
            self.compare(obs, dobs, keys, 1e-6, f"{walker}-reset{trial}")

        # dynamics alignment: same start state + same actions
        env = make_dm(task_id, num_envs=1, seed=1)
        denv = self.make_dmc(walker)
        ts = env.reset()
        obs = ts.observation
        qpos = np.asarray(obs.qpos0[0], dtype=np.float64)
        qvel = np.asarray(obs.qvel0[0], dtype=np.float64)
        with denv.physics.reset_context():
            denv.physics.data.qpos[:] = qpos
            denv.physics.data.qvel[:] = qvel
        denv.physics.forward()
        rng = np.random.RandomState(2)
        for step in range(30):
            action = rng.uniform(
                -0.5, 0.5, size=(1, 2, act_dim)
            ).astype(np.float64)
            ts = env.step(action)
            obs = ts.observation
            denv.physics.set_control(action[0].ravel())
            denv.physics.step(5)
            denv._observation_updater.reset(denv.physics, denv.random_state)
            dobs = denv._observation_updater.get_observation()
            for p in range(2):
                np.testing.assert_allclose(
                    np.asarray(obs.prev_action[0, p]).ravel(), action[0, p]
                )
            self.compare(
                obs, dobs, keys, 5e-4, f"{walker}-step{step}",
                skip=("prev_action",),
            )

    def test_boxhead(self) -> None:
        self._run("Boxhead")

    def test_ant(self) -> None:
        self._run("Ant")

    def test_humanoid(self) -> None:
        self._run("Humanoid")


if __name__ == "__main__":
    absltest.main()
