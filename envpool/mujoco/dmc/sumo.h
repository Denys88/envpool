/*
 * Copyright 2022 Garena Online Private Limited
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Ant Sumo: two-ant sumo wrestling, ported from TimeChamber's MA_Ant_Sumo
// (IsaacGym): https://github.com/inspirai/TimeChamber
//
// Two ants fight inside a virtual ring (radius 3). An ant loses when its
// torso leaves the ring or its hp reaches 0 (hp drops by 1 every control
// step the torso is below the termination height — a knockdown mechanic).
// Timeout is a draw (both penalized). Control is PD position drive at 60 Hz
// (IsaacGym DOF_MODE_POS, Kp 85 / Kd 2), actions are joint position targets
// in [-1, 1] rad.
//
// Multi-agent layout follows soccer.h: one EnvPool env = one match with 2
// players; per-player quantities carry a leading player axis. The scalar
// `reward` is player 0's reward; `info:players_reward` holds both. Both
// players' rewards are computed symmetrically (TimeChamber trains player 0
// only and serves the opponent from a policy pool — that pairing lives in
// the training harness, not the env).

#ifndef ENVPOOL_MUJOCO_DMC_SUMO_H_
#define ENVPOOL_MUJOCO_DMC_SUMO_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/mujoco/dmc/mujoco_env.h"
#include "envpool/mujoco/dmc/utils.h"

namespace mujoco_dmc {

static constexpr int kSumoPlayers = 2;
static constexpr int kSumoDofs = 8;   // hinge joints per ant
static constexpr int kSumoObs = 40;   // per-player observation size

std::string GetSumoXML(const std::string& base_path,
                       const std::string& task_name) {
  return GetFileContent(base_path, "ant_sumo.xml");
}

class SumoEnvFns {
 public:
  static decltype(auto) DefaultConfig() {
    return MakeDict("frame_skip"_.Bind(2), "frame_stack"_.Bind(1),
                    "task_name"_.Bind(std::string("sumo")),
                    "arena_radius"_.Bind(3.0),
                    "termination_height"_.Bind(0.31), "init_hp"_.Bind(100),
                    "win_reward"_.Bind(2000.0), "draw_penalty"_.Bind(-1000.0),
                    "dense_reward_scale"_.Bind(1.0));
  }
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    return MakeDict(
        "obs:observation"_.Bind(Spec<mjtNum>({kSumoPlayers, kSumoObs})),
        "info:players_reward"_.Bind(Spec<mjtNum>({kSumoPlayers})),
        "info:players_hp"_.Bind(Spec<mjtNum>({kSumoPlayers})),
        "info:players_out"_.Bind(Spec<mjtNum>({kSumoPlayers}))
#ifdef ENVPOOL_TEST
            ,
        "info:qpos0"_.Bind(Spec<mjtNum>({30})),
        "info:qvel0"_.Bind(Spec<mjtNum>({28}))
#endif
    );  // NOLINT
  }
  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict(
        "action"_.Bind(Spec<mjtNum>({-1, kSumoPlayers, kSumoDofs},
                                    {-1.0, 1.0})));
  }
};

using SumoEnvSpec = EnvSpec<SumoEnvFns>;

class SumoEnv : public Env<SumoEnvSpec>, public MujocoEnv {
 protected:
  // TimeChamber MA_Ant_Sumo constants (ma_ant_sumo.py)
  static constexpr double kMoveToOpRewardScale = 1.0;
  static constexpr double kJointsAtLimitCost = -0.1;
  static constexpr double kPushScale = 1.0;
  static constexpr double kActionCostScale = -0.000025;
  static constexpr double kNotMovePenaltyScale = -10.0;
  static constexpr double kDofVelScale = 0.2;
  static constexpr double kSpawnRadiusLo = 1.0;  // borderline - 2
  static constexpr double kInitZ = 1.0;

  double arena_radius_, termination_height_, win_reward_, draw_penalty_,
      dense_reward_scale_;
  int init_hp_;
  double ctrl_dt_;

  // per-ant addresses
  std::array<int, kSumoPlayers> qpos_base_, qvel_base_, torso_body_;
  std::array<std::array<int, kSumoDofs>, kSumoPlayers> dof_qpos_, dof_dof_;
  std::array<std::array<double, kSumoDofs>, kSumoPlayers> dof_lo_, dof_hi_;

  std::array<int, kSumoPlayers> hp_;
  std::array<bool, kSumoPlayers> is_out_;
  std::array<std::array<double, 2>, kSumoPlayers> pos_before_;
  std::array<double, kSumoPlayers> players_reward_;

 public:
  SumoEnv(const Spec& spec, int env_id)
      : Env<SumoEnvSpec>(spec, env_id),
        MujocoEnv(
            spec.config["base_path"_],
            GetSumoXML(spec.config["base_path"_], spec.config["task_name"_]),
            spec.config["frame_skip"_], spec.config["max_episode_steps"_],
            spec.config["frame_stack"_]),
        arena_radius_(spec.config["arena_radius"_]),
        termination_height_(spec.config["termination_height"_]),
        win_reward_(spec.config["win_reward"_]),
        draw_penalty_(spec.config["draw_penalty"_]),
        dense_reward_scale_(spec.config["dense_reward_scale"_]),
        init_hp_(spec.config["init_hp"_]),
        ctrl_dt_(model_->opt.timestep *
                 static_cast<double>(spec.config["frame_skip"_])) {
    const char* joints[kSumoDofs] = {"hip_1", "ankle_1", "hip_2", "ankle_2",
                                     "hip_3", "ankle_3", "hip_4", "ankle_4"};
    for (int p = 0; p < kSumoPlayers; ++p) {
      std::string prefix = "ant" + std::to_string(p) + "/";
      int root = mj_name2id(model_, mjOBJ_JOINT, (prefix + "root").c_str());
      qpos_base_[p] = model_->jnt_qposadr[root];
      qvel_base_[p] = model_->jnt_dofadr[root];
      torso_body_[p] =
          mj_name2id(model_, mjOBJ_BODY, (prefix + "torso").c_str());
      for (int j = 0; j < kSumoDofs; ++j) {
        int jid = mj_name2id(model_, mjOBJ_JOINT, (prefix + joints[j]).c_str());
        dof_qpos_[p][j] = model_->jnt_qposadr[jid];
        dof_dof_[p][j] = model_->jnt_dofadr[jid];
        dof_lo_[p][j] = model_->jnt_range[jid * 2 + 0];
        dof_hi_[p][j] = model_->jnt_range[jid * 2 + 1];
      }
    }
  }

  void TaskInitializeEpisode() override {
    hp_.fill(init_hp_);
    is_out_.fill(false);
    players_reward_.fill(0);
    reward_ = 0;
    RandUniform unif(0, 1);
    double theta = unif(gen_) * 2 * M_PI;
    // TimeChamber samples ONE dof pos/vel noise vector shared by both ants
    std::array<double, kSumoDofs> dpos;
    std::array<double, kSumoDofs> dvel;
    for (int j = 0; j < kSumoDofs; ++j) {
      dpos[j] = (unif(gen_) * 2 - 1) * 0.2;
      dvel[j] = (unif(gen_) * 2 - 1) * 0.1;
    }
    for (int p = 0; p < kSumoPlayers; ++p) {
      double phi = theta + (p == 0 ? 0 : M_PI);
      double rx = kSpawnRadiusLo + unif(gen_) * (arena_radius_ - kSpawnRadiusLo);
      double ry = kSpawnRadiusLo + unif(gen_) * (arena_radius_ - kSpawnRadiusLo);
      int b = qpos_base_[p];
      data_->qpos[b + 0] = rx * std::cos(phi);
      data_->qpos[b + 1] = ry * std::sin(phi);
      data_->qpos[b + 2] = kInitZ;
      double yaw = (unif(gen_) * 2 - 1) * M_PI;
      data_->qpos[b + 3] = std::cos(yaw / 2);
      data_->qpos[b + 4] = 0;
      data_->qpos[b + 5] = 0;
      data_->qpos[b + 6] = std::sin(yaw / 2);
      for (int j = 0; j < kSumoDofs; ++j) {
        data_->qpos[dof_qpos_[p][j]] =
            std::clamp(dpos[j], dof_lo_[p][j], dof_hi_[p][j]);
        data_->qvel[dof_dof_[p][j]] = dvel[j];
      }
      int v = qvel_base_[p];
      for (int k = 0; k < 6; ++k) {
        data_->qvel[v + k] = 0;
      }
      pos_before_[p] = {data_->qpos[b + 0], data_->qpos[b + 1]};
    }
#ifdef ENVPOOL_TEST
    std::memcpy(qpos0_.get(), data_->qpos, sizeof(mjtNum) * model_->nq);
    qvel0_.assign(data_->qvel, data_->qvel + model_->nv);
#endif
  }

  bool IsDone() override { return done_; }

  void Reset() override {
    ControlReset();
    WriteState(true);
  }

  void Step(const Action& action) override {
    auto* act = static_cast<mjtNum*>(action["action"_].Data());
    ControlStep(act);
    WriteState(false);
  }

  void TaskBeforeStep(const mjtNum* action) override {
    // actions are PD position targets in [-1, 1] rad (clamped to joint
    // limits by the actuator); record xy for the move-toward-opponent term
    for (int p = 0; p < kSumoPlayers; ++p) {
      int b = qpos_base_[p];
      pos_before_[p] = {data_->qpos[b + 0], data_->qpos[b + 1]};
    }
    PhysicsSetControl(action);
  }

  void TaskAfterStep() override {
    for (int p = 0; p < kSumoPlayers; ++p) {
      if (data_->qpos[qpos_base_[p] + 2] < termination_height_) {
        hp_[p] -= 1;
      }
      double x = data_->qpos[qpos_base_[p] + 0];
      double y = data_->qpos[qpos_base_[p] + 1];
      is_out_[p] =
          (x * x + y * y >= arena_radius_ * arena_radius_) || hp_[p] <= 0;
    }
  }

  float TaskGetReward() override {
    bool draw = elapsed_step_ + 1 >= max_episode_steps_;
    for (int p = 0; p < kSumoPlayers; ++p) {
      int o = 1 - p;
      double rew = 0;
      // sparse: win / lose / draw
      rew += win_reward_ * (is_out_[o] ? 1.0 : 0.0);
      rew -= win_reward_ * (is_out_[p] ? 1.0 : 0.0);
      if (draw) {
        rew += draw_penalty_;
      }
      // dense terms (TimeChamber compute_ant_reward)
      const mjtNum* qp = data_->qpos + qpos_base_[p];
      const mjtNum* qo = data_->qpos + qpos_base_[o];
      double mvx = (qp[0] - pos_before_[p][0]) / ctrl_dt_;
      double mvy = (qp[1] - pos_before_[p][1]) / ctrl_dt_;
      double dx = qo[0] - pos_before_[p][0];
      double dy = qo[1] - pos_before_[p][1];
      double dn = std::sqrt(dx * dx + dy * dy);
      double move = 0;
      if (dn > 0) {
        move = std::max(0.0, (mvx * dx + mvy * dy) / dn);
      }
      double at_limit = 0;
      double action_cost = 0;
      double abs_torque = 0;
      for (int j = 0; j < kSumoDofs; ++j) {
        double q = data_->qpos[dof_qpos_[p][j]];
        double scaled = (2 * q - (dof_hi_[p][j] + dof_lo_[p][j])) /
                        (dof_hi_[p][j] - dof_lo_[p][j]);
        if (scaled > 0.99) {
          at_limit += 1;
        }
        double tau = data_->qfrc_actuator[dof_dof_[p][j]];
        action_cost += tau * tau;
        abs_torque += std::abs(tau);
      }
      double push = -kPushScale * std::exp(-std::sqrt(qo[0] * qo[0] +
                                                      qo[1] * qo[1]));
      double dense = kMoveToOpRewardScale * move +
                     kJointsAtLimitCost * at_limit + push +
                     kActionCostScale * action_cost +
                     kNotMovePenaltyScale * std::exp(-abs_torque);
      rew += dense * dense_reward_scale_;
      players_reward_[p] = rew;
    }
    return static_cast<float>(players_reward_[0]);
  }

  bool TaskShouldTerminateEpisode() override {
    return is_out_[0] || is_out_[1];
  }

 private:
  void WriteState(bool reset) {
    State state = Allocate();
    state["reward"_] = reward_;
    state["discount"_] = discount_;
    auto* obs = static_cast<mjtNum*>(state["obs:observation"_].Data());
    auto* prew = static_cast<mjtNum*>(state["info:players_reward"_].Data());
    auto* php = static_cast<mjtNum*>(state["info:players_hp"_].Data());
    auto* pout = static_cast<mjtNum*>(state["info:players_out"_].Data());
    for (int p = 0; p < kSumoPlayers; ++p) {
      int o = 1 - p;
      mjtNum* w = obs + p * kSumoObs;
      const mjtNum* qp = data_->qpos + qpos_base_[p];
      const mjtNum* qo = data_->qpos + qpos_base_[o];
      const mjtNum* vp = data_->qvel + qvel_base_[p];
      // 0-2 self root position
      w[0] = qp[0];
      w[1] = qp[1];
      w[2] = qp[2];
      // 3-6 self quaternion in IsaacGym order (x, y, z, w)
      w[3] = qp[4];
      w[4] = qp[5];
      w[5] = qp[6];
      w[6] = qp[3];
      // 7-9 linear velocity (world frame for a free joint)
      w[7] = vp[0];
      w[8] = vp[1];
      w[9] = vp[2];
      // 10-12 angular velocity, world frame: R * omega_body
      const mjtNum* R = data_->xmat + torso_body_[p] * 9;
      for (int r = 0; r < 3; ++r) {
        w[10 + r] = R[r * 3 + 0] * vp[3] + R[r * 3 + 1] * vp[4] +
                    R[r * 3 + 2] * vp[5];
      }
      // 13-20 dof positions scaled to [-1, 1]; 21-28 dof velocities * 0.2
      for (int j = 0; j < kSumoDofs; ++j) {
        double q = data_->qpos[dof_qpos_[p][j]];
        w[13 + j] = (2 * q - (dof_hi_[p][j] + dof_lo_[p][j])) /
                    (dof_hi_[p][j] - dof_lo_[p][j]);
        w[21 + j] = data_->qvel[dof_dof_[p][j]] * kDofVelScale;
      }
      // 29-35 opponent root position + quaternion (x, y, z, w)
      w[29] = qo[0];
      w[30] = qo[1];
      w[31] = qo[2];
      w[32] = qo[4];
      w[33] = qo[5];
      w[34] = qo[6];
      w[35] = qo[3];
      // 36-37 relative xy; 38-39 fallen flags
      w[36] = qp[0] - qo[0];
      w[37] = qp[1] - qo[1];
      w[38] = qp[2] < termination_height_ ? 1.0 : 0.0;
      w[39] = qo[2] < termination_height_ ? 1.0 : 0.0;

      prew[p] = players_reward_[p];
      php[p] = hp_[p];
      pout[p] = is_out_[p] ? 1.0 : 0.0;
    }
#ifdef ENVPOOL_TEST
    state["info:qpos0"_].Assign(qpos0_.get(), model_->nq);
    state["info:qvel0"_].Assign(qvel0_.data(), model_->nv);
#endif
  }

#ifdef ENVPOOL_TEST
  std::vector<mjtNum> qvel0_;
#endif
};

using SumoEnvPool = AsyncEnvPool<SumoEnv>;

}  // namespace mujoco_dmc

#endif  // ENVPOOL_MUJOCO_DMC_SUMO_H_
