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
// dm_control locomotion soccer (BoxHead / Ant walkers).
// https://github.com/google-deepmind/dm_control/tree/main/dm_control/locomotion/soccer
//
// This is a multi-agent environment: one EnvPool env == one soccer match with
// `2 * team_size` players. Per-player quantities (observations, actions,
// rewards) carry a leading player axis of size `num_players`. Players are
// ordered [home_0, ..., home_{team_size-1}, away_0, ..., away_{team_size-1}].
// The scalar `reward` is the home-team reward; `info:players_reward` holds the
// per-player reward (+1 scoring team / -1 conceding team / 0).
//
// Differences from upstream dm_control: the pitch size is fixed (the model is
// static, so `RandomizedPitch` per-episode resizing is not supported) and
// file-based decorative textures are replaced by builtin ones (rendering only;
// physics and sensors are identical). Almost every observation is read directly
// from MuJoCo sensors baked into the generated MJCF; arena landmarks and stats
// are computed here. The Humanoid walker resets to the mocap-free `upright_pose`
// (CMU mocap initialization is not ported); observations and dynamics are
// bit-for-bit identical to dm_control, only the reset pose distribution differs.

#ifndef ENVPOOL_MUJOCO_DMC_SOCCER_H_
#define ENVPOOL_MUJOCO_DMC_SOCCER_H_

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

// Fixed pitch half-extents (must match the generated model, Pitch(size=12,9)).
static const double kPitchHalfX = 12.0;
static const double kPitchHalfY = 9.0;
static const double kSpawnRatio = 0.6;
static const double kInitBallZ = 0.5;
static const int kMaxResetRetries = 100;

enum SoccerWalkerKind { kBoxhead = 0, kAnt = 1, kHumanoid = 2 };

template <SoccerWalkerKind W>
struct SoccerWalker;

template <>
struct SoccerWalker<kBoxhead> {
  static constexpr int kAct = 3;        // roll, steer, kick
  static constexpr int kNumJoints = 1;  // observable joint: kick
  static constexpr int kNumEff = 1;     // end effector: head_body
  static constexpr bool kHasBodies = false;
  static constexpr int kNumBodies = 0;
  static constexpr bool kHasAppendages = false;
  static constexpr bool kAppendagesComputed = false;
  static constexpr int kNumApp = 0;
  static constexpr bool kFreeRoot = false;  // 3 slide root joints
  static constexpr double kResetZ = 0;
  static std::string Name() { return "boxhead"; }
  static std::string Root() { return "head_body"; }
  static std::string VeloSensor() { return "sensor_torso_vel"; }
  static std::string GyroSensor() { return "sensor_torso_gyro"; }
  static std::string AccelSensor() { return "sensor_torso_accel"; }
  static std::array<double, 4> BaseQuat() { return {1, 0, 0, 0}; }
  static std::vector<std::string> Joints() { return {"kick"}; }
  static std::vector<std::string> Effs() { return {"head_body"}; }
  static std::vector<std::string> Bodies() { return {}; }
  static std::vector<std::string> Appendages() { return {}; }
};

template <>
struct SoccerWalker<kAnt> {
  static constexpr int kAct = 8;
  static constexpr int kNumJoints = 8;
  static constexpr int kNumEff = 4;
  static constexpr bool kHasBodies = true;
  static constexpr int kNumBodies = 13;
  static constexpr bool kHasAppendages = true;
  static constexpr bool kAppendagesComputed = false;  // sensor-backed
  static constexpr int kNumApp = 4;
  static constexpr bool kFreeRoot = true;
  static constexpr double kResetZ = 0;
  static std::string Name() { return "ant"; }
  static std::string Root() { return "torso"; }
  static std::string VeloSensor() { return "torso_vel"; }
  static std::string GyroSensor() { return "torso_gyro"; }
  static std::string AccelSensor() { return "torso_accel"; }
  static std::array<double, 4> BaseQuat() { return {1, 0, 0, 0}; }
  static std::vector<std::string> Joints() {
    return {"front_left_hip",  "front_left_ankle", "front_right_hip",
            "front_right_ankle", "back_right_hip",  "back_right_ankle",
            "back_left_hip",   "back_left_ankle"};
  }
  static std::vector<std::string> Effs() {
    return {"front_left_foot", "front_right_foot", "back_right_foot",
            "back_left_foot"};
  }
  static std::vector<std::string> Appendages() { return Effs(); }
  static std::vector<std::string> Bodies() {
    return {"torso",           "front_left_leg",   "front_left_aux",
            "front_left_foot", "front_right_leg",  "front_right_aux",
            "front_right_foot", "back_right_leg",  "back_right_aux",
            "back_right_foot", "back_left_leg",    "back_left_aux",
            "back_left_foot"};
  }
};

template <>
struct SoccerWalker<kHumanoid> {
  static constexpr int kAct = 56;
  static constexpr int kNumJoints = 56;
  static constexpr int kNumEff = 4;
  static constexpr bool kHasBodies = false;
  static constexpr int kNumBodies = 0;
  static constexpr bool kHasAppendages = true;
  static constexpr bool kAppendagesComputed = true;  // R^T (xpos - root)
  static constexpr int kNumApp = 5;
  static constexpr bool kFreeRoot = true;
  static constexpr double kResetZ = 0.94;  // CMU humanoid upright_pose height
  static std::string Name() { return "humanoid"; }
  static std::string Root() { return "root"; }
  static std::string VeloSensor() { return "sensor_root_veloc"; }
  static std::string GyroSensor() { return "sensor_root_gyro"; }
  static std::string AccelSensor() { return "sensor_root_accel"; }
  // CMU humanoid upright_pose orientation (un-normalized; normalized at reset).
  static std::array<double, 4> BaseQuat() { return {0.859, 1, 1, 0.859}; }
  static std::vector<std::string> Joints() {
    return {"headrx",      "headry",      "headrz",      "lclaviclery",
            "lclaviclerz", "lfemurrx",    "lfemurry",    "lfemurrz",
            "lfingersrx",  "lfootrx",     "lfootrz",     "lhandrx",
            "lhandrz",     "lhumerusrx",  "lhumerusry",  "lhumerusrz",
            "lowerbackrx", "lowerbackry", "lowerbackrz", "lowerneckrx",
            "lowerneckry", "lowerneckrz", "lradiusrx",   "lthumbrx",
            "lthumbrz",    "ltibiarx",    "ltoesrx",     "lwristry",
            "rclaviclery", "rclaviclerz", "rfemurrx",    "rfemurry",
            "rfemurrz",    "rfingersrx",  "rfootrx",     "rfootrz",
            "rhandrx",     "rhandrz",     "rhumerusrx",  "rhumerusry",
            "rhumerusrz",  "rradiusrx",   "rthumbrx",    "rthumbrz",
            "rtibiarx",    "rtoesrx",     "rwristry",    "thoraxrx",
            "thoraxry",    "thoraxrz",    "upperbackrx", "upperbackry",
            "upperbackrz", "upperneckrx", "upperneckry", "upperneckrz"};
  }
  static std::vector<std::string> Effs() {
    return {"rradius", "lradius", "rfoot", "lfoot"};
  }
  static std::vector<std::string> Appendages() {
    return {"rradius", "lradius", "rfoot", "lfoot", "head"};
  }
  static std::vector<std::string> Bodies() { return {}; }
};

template <SoccerWalkerKind W>
std::string GetSoccerXML(const std::string& base_path, int team_size) {
  return GetFileContent(base_path, SoccerWalker<W>::Name() + "_soccer_" +
                                       std::to_string(team_size) + "v" +
                                       std::to_string(team_size) + ".xml");
}

template <SoccerWalkerKind W>
class SoccerEnvFnsT {
  using Wk = SoccerWalker<W>;

 public:
  static decltype(auto) DefaultConfig() {
    return MakeDict("frame_skip"_.Bind(5), "frame_stack"_.Bind(1),
                    "task_name"_.Bind(std::string("soccer")),
                    "team_size"_.Bind(1));
  }
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    int ts = conf["team_size"_];
    int np = 2 * ts;
    int no = np - 1;
    int na = Wk::kAct;
    int nj = Wk::kNumJoints;
    int ne = 3 * Wk::kNumEff;
    [[maybe_unused]] int nap = 3 * Wk::kNumApp;
    [[maybe_unused]] int nb = Wk::kNumBodies;
    // per-player qpos/qvel sizes for the test info fields.
    [[maybe_unused]] int nq_p = Wk::kFreeRoot ? (7 + nj) : 6;
    [[maybe_unused]] int nv_p = Wk::kFreeRoot ? (6 + nj) : 6;
    if constexpr (!Wk::kHasAppendages) {
      return MakeDict(
          "obs:joints_pos"_.Bind(Spec<mjtNum>({np, nj})),
          "obs:joints_vel"_.Bind(Spec<mjtNum>({np, nj})),
          "obs:body_height"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:end_effectors_pos"_.Bind(Spec<mjtNum>({np, ne})),
          "obs:world_zaxis"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:sensors_velocimeter"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:sensors_gyro"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:sensors_accelerometer"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:prev_action"_.Bind(Spec<mjtNum>({np, na})),
          "obs:ball_ego_position"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:ball_ego_linear_velocity"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:ball_ego_angular_velocity"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:others_ego_position"_.Bind(Spec<mjtNum>({np, no, 3})),
          "obs:others_ego_linear_velocity"_.Bind(Spec<mjtNum>({np, no, 3})),
          "obs:others_ego_end_effectors_pos"_.Bind(Spec<mjtNum>({np, no, ne})),
          "obs:others_ego_orientation"_.Bind(Spec<mjtNum>({np, no, 9})),
          "obs:others_end_effectors_pos"_.Bind(Spec<mjtNum>({np, no, ne})),
          "obs:others_is_teammate"_.Bind(Spec<mjtNum>({np, no})),
          "obs:team_goal_back_right"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:team_goal_mid"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:team_goal_front_left"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:field_front_left"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:opponent_goal_back_left"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:opponent_goal_mid"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:opponent_goal_front_right"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:field_back_right"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:stats_vel_to_ball"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_closest_vel_to_ball"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_veloc_forward"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_vel_ball_to_goal"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_avg_teammate_dist"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_teammate_spread_out"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_home_score"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_away_score"_.Bind(Spec<mjtNum>({np, 1})),
          "info:players_reward"_.Bind(Spec<mjtNum>({np}))
#ifdef ENVPOOL_TEST
              ,
          "info:qpos0"_.Bind(Spec<mjtNum>({7 + np * nq_p})),
          "info:qvel0"_.Bind(Spec<mjtNum>({6 + np * nv_p}))
#endif
      );  // NOLINT
    } else if constexpr (Wk::kHasBodies) {
      return MakeDict(
          "obs:joints_pos"_.Bind(Spec<mjtNum>({np, nj})),
          "obs:joints_vel"_.Bind(Spec<mjtNum>({np, nj})),
          "obs:body_height"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:end_effectors_pos"_.Bind(Spec<mjtNum>({np, ne})),
          "obs:appendages_pos"_.Bind(Spec<mjtNum>({np, nap})),
          "obs:bodies_pos"_.Bind(Spec<mjtNum>({np, nb * 3})),
          "obs:bodies_quats"_.Bind(Spec<mjtNum>({np, nb * 4})),
          "obs:world_zaxis"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:sensors_velocimeter"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:sensors_gyro"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:sensors_accelerometer"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:prev_action"_.Bind(Spec<mjtNum>({np, na})),
          "obs:ball_ego_position"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:ball_ego_linear_velocity"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:ball_ego_angular_velocity"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:others_ego_position"_.Bind(Spec<mjtNum>({np, no, 3})),
          "obs:others_ego_linear_velocity"_.Bind(Spec<mjtNum>({np, no, 3})),
          "obs:others_ego_end_effectors_pos"_.Bind(Spec<mjtNum>({np, no, ne})),
          "obs:others_ego_orientation"_.Bind(Spec<mjtNum>({np, no, 9})),
          "obs:others_end_effectors_pos"_.Bind(Spec<mjtNum>({np, no, ne})),
          "obs:others_is_teammate"_.Bind(Spec<mjtNum>({np, no})),
          "obs:team_goal_back_right"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:team_goal_mid"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:team_goal_front_left"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:field_front_left"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:opponent_goal_back_left"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:opponent_goal_mid"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:opponent_goal_front_right"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:field_back_right"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:stats_vel_to_ball"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_closest_vel_to_ball"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_veloc_forward"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_vel_ball_to_goal"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_avg_teammate_dist"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_teammate_spread_out"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_home_score"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_away_score"_.Bind(Spec<mjtNum>({np, 1})),
          "info:players_reward"_.Bind(Spec<mjtNum>({np}))
#ifdef ENVPOOL_TEST
              ,
          "info:qpos0"_.Bind(Spec<mjtNum>({7 + np * nq_p})),
          "info:qvel0"_.Bind(Spec<mjtNum>({6 + np * nv_p}))
#endif
      );  // NOLINT
    } else {
      // appendages, no bodies (humanoid)
      return MakeDict(
          "obs:joints_pos"_.Bind(Spec<mjtNum>({np, nj})),
          "obs:joints_vel"_.Bind(Spec<mjtNum>({np, nj})),
          "obs:body_height"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:end_effectors_pos"_.Bind(Spec<mjtNum>({np, ne})),
          "obs:appendages_pos"_.Bind(Spec<mjtNum>({np, nap})),
          "obs:world_zaxis"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:sensors_velocimeter"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:sensors_gyro"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:sensors_accelerometer"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:prev_action"_.Bind(Spec<mjtNum>({np, na})),
          "obs:ball_ego_position"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:ball_ego_linear_velocity"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:ball_ego_angular_velocity"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:others_ego_position"_.Bind(Spec<mjtNum>({np, no, 3})),
          "obs:others_ego_linear_velocity"_.Bind(Spec<mjtNum>({np, no, 3})),
          "obs:others_ego_end_effectors_pos"_.Bind(Spec<mjtNum>({np, no, ne})),
          "obs:others_ego_orientation"_.Bind(Spec<mjtNum>({np, no, 9})),
          "obs:others_end_effectors_pos"_.Bind(Spec<mjtNum>({np, no, ne})),
          "obs:others_is_teammate"_.Bind(Spec<mjtNum>({np, no})),
          "obs:team_goal_back_right"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:team_goal_mid"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:team_goal_front_left"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:field_front_left"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:opponent_goal_back_left"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:opponent_goal_mid"_.Bind(Spec<mjtNum>({np, 3})),
          "obs:opponent_goal_front_right"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:field_back_right"_.Bind(Spec<mjtNum>({np, 2})),
          "obs:stats_vel_to_ball"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_closest_vel_to_ball"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_veloc_forward"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_vel_ball_to_goal"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_avg_teammate_dist"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_teammate_spread_out"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_home_score"_.Bind(Spec<mjtNum>({np, 1})),
          "obs:stats_away_score"_.Bind(Spec<mjtNum>({np, 1})),
          "info:players_reward"_.Bind(Spec<mjtNum>({np}))
#ifdef ENVPOOL_TEST
              ,
          "info:qpos0"_.Bind(Spec<mjtNum>({7 + np * nq_p})),
          "info:qvel0"_.Bind(Spec<mjtNum>({6 + np * nv_p}))
#endif
      );  // NOLINT
    }
  }
  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    int np = 2 * static_cast<int>(conf["team_size"_]);
    return MakeDict(
        "action"_.Bind(Spec<mjtNum>({-1, np, Wk::kAct}, {-1.0, 1.0})));
  }
};

template <SoccerWalkerKind W>
using SoccerEnvSpecT = EnvSpec<SoccerEnvFnsT<W>>;

template <typename EnvSpecT, bool kFromPixels, SoccerWalkerKind W>
class SoccerEnvBase : public Env<EnvSpecT>, public MujocoEnv {
 protected:
  using Base = Env<EnvSpecT>;
  using Base::Allocate;
  using Base::gen_;
  using Wk = SoccerWalker<W>;

  enum Team { kNone = 0, kHome = 1, kAway = 2 };

  struct OtherRef {
    int idx;
    bool is_teammate;
    int adr_ego_pos, adr_ego_linvel, adr_ego_ori_x, adr_ego_ori_y, adr_ego_ori_z;
    std::vector<int> adr_ego_eff;    // per end-effector (in self frame)
    std::vector<int> adr_other_eff;  // other's own end-effectors
  };

  int team_size_, num_players_;
  static constexpr int kAct = Wk::kAct;
  static constexpr int kNumEff = Wk::kNumEff;

  std::vector<int> body_id_;  // root body id per player
  std::vector<std::vector<int>> joint_qpos_, joint_dof_;  // observable joints
  std::vector<std::vector<int>> adr_eff_;      // self end-effector sensors
  std::vector<std::vector<int>> adr_app_;      // appendage sensors (ant)
  std::vector<std::vector<int>> app_body_id_;  // appendage bodies (computed)
  std::vector<std::vector<int>> adr_body_pos_, adr_body_quat_;  // bodies (ant)
  std::vector<int> adr_velo_, adr_gyro_, adr_accel_, adr_ball_pos_,
      adr_ball_linvel_, adr_ball_angvel_;
  std::vector<std::vector<OtherRef>> others_;
  // boxhead reset joints
  std::vector<int> rootx_qpos_, rooty_qpos_, rootz_qpos_, steer_qpos_, kick_qpos_,
      roll_qpos_;
  // ant reset: free joint qpos address per player
  std::vector<int> free_qpos_;

  int ball_geom_, adr_ball_world_linvel_;
  int site_hg_lo_, site_hg_mid_, site_hg_up_, site_ag_lo_, site_ag_mid_,
      site_ag_up_, site_f_lo_, site_f_up_;
  std::array<mjtNum, 3> hgoal_lo_, hgoal_up_, agoal_lo_, agoal_up_;
  std::vector<int> geom_owner_;

  std::vector<mjtNum> prev_action_;
  std::vector<float> players_reward_;
  int scoring_team_{kNone};

 public:
  using Spec = EnvSpecT;
  using Action = typename Base::Action;
  using State = typename Base::State;

  SoccerEnvBase(const Spec& spec, int env_id)
      : Env<EnvSpecT>(spec, env_id),
        MujocoEnv(spec.config["base_path"_],
                  GetSoccerXML<W>(spec.config["base_path"_],
                                  spec.config["team_size"_]),
                  spec.config["frame_skip"_], spec.config["max_episode_steps"_],
                  spec.config["frame_stack"_]),
        team_size_(spec.config["team_size"_]),
        num_players_(2 * team_size_) {
    const int np = num_players_;
    prev_action_.assign(np * kAct, 0);
    players_reward_.assign(np, 0);
    body_id_.resize(np);
    joint_qpos_.resize(np);
    joint_dof_.resize(np);
    adr_eff_.resize(np);
    adr_app_.resize(np);
    adr_body_pos_.resize(np);
    adr_body_quat_.resize(np);
    adr_velo_.resize(np);
    adr_gyro_.resize(np);
    adr_accel_.resize(np);
    adr_ball_pos_.resize(np);
    adr_ball_linvel_.resize(np);
    adr_ball_angvel_.resize(np);
    others_.resize(np);
    rootx_qpos_.resize(np);
    rooty_qpos_.resize(np);
    rootz_qpos_.resize(np);
    steer_qpos_.resize(np);
    kick_qpos_.resize(np);
    roll_qpos_.resize(np);
    free_qpos_.resize(np);

    app_body_id_.resize(np);
    auto joints = Wk::Joints();
    auto effs = Wk::Effs();
    auto bodies = Wk::Bodies();
    auto apps = Wk::Appendages();
    for (int p = 0; p < np; ++p) {
      std::string pn = PlayerName(p);
      body_id_[p] = BodyId(pn + "/" + Wk::Root());
      for (const auto& j : joints) {
        joint_qpos_[p].push_back(JointQpos(pn + "/" + j));
        joint_dof_[p].push_back(JointDof(pn + "/" + j));
      }
      for (const auto& e : effs) {
        adr_eff_[p].push_back(SensorAdr(pn + "/" + e + "_end_effector"));
      }
      adr_velo_[p] = SensorAdr(pn + "/" + Wk::VeloSensor());
      adr_gyro_[p] = SensorAdr(pn + "/" + Wk::GyroSensor());
      adr_accel_[p] = SensorAdr(pn + "/" + Wk::AccelSensor());
      adr_ball_pos_[p] = SensorAdr(pn + "/ball_ego_pos");
      adr_ball_linvel_[p] = SensorAdr(pn + "/ball_ego_linvel");
      adr_ball_angvel_[p] = SensorAdr(pn + "/ball_ego_angvel");
      if constexpr (!Wk::kFreeRoot) {
        rootx_qpos_[p] = JointQpos(pn + "/root_x/");
        rooty_qpos_[p] = JointQpos(pn + "/root_y/");
        rootz_qpos_[p] = JointQpos(pn + "/root_z/");
        steer_qpos_[p] = JointQpos(pn + "/steer");
        kick_qpos_[p] = JointQpos(pn + "/kick");
        roll_qpos_[p] = JointQpos(pn + "/roll");
      } else {
        free_qpos_[p] = JointQpos(pn + "/");
      }
      if constexpr (Wk::kHasAppendages) {
        if constexpr (Wk::kAppendagesComputed) {
          for (const auto& a : apps) {
            app_body_id_[p].push_back(BodyId(pn + "/" + a));
          }
        } else {
          for (const auto& a : apps) {
            adr_app_[p].push_back(SensorAdr(pn + "/" + a + "_appendage"));
          }
        }
      }
      if constexpr (Wk::kHasBodies) {
        for (const auto& b : bodies) {
          adr_body_pos_[p].push_back(SensorAdr(pn + "/" + b + "_ego_body_pos"));
          adr_body_quat_[p].push_back(
              SensorAdr(pn + "/" + b + "_ego_body_quat"));
        }
      }
    }
    // per-player "others" refs, replicating dm_control iteration order
    for (int p = 0; p < np; ++p) {
      std::string pn = PlayerName(p);
      int tcount = 0, ocount = 0;
      std::vector<OtherRef> tm, op;
      for (int q = 0; q < np; ++q) {
        if (q == p) {
          continue;
        }
        bool same = TeamOf(p) == TeamOf(q);
        std::string prefix = same ? ("teammate_" + std::to_string(tcount++))
                                  : ("opponent_" + std::to_string(ocount++));
        OtherRef ref;
        ref.idx = q;
        ref.is_teammate = same;
        ref.adr_ego_pos = SensorAdr(pn + "/" + prefix + "_ego_position");
        ref.adr_ego_linvel =
            SensorAdr(pn + "/" + prefix + "_ego_linear_velocity");
        ref.adr_ego_ori_x = SensorAdr(pn + "/" + prefix + "_ego_orientation_x");
        ref.adr_ego_ori_y = SensorAdr(pn + "/" + prefix + "_ego_orientation_y");
        ref.adr_ego_ori_z = SensorAdr(pn + "/" + prefix + "_ego_orientation_z");
        for (const auto& e : effs) {
          ref.adr_ego_eff.push_back(
              SensorAdr(pn + "/" + e + "_" + prefix + "_end_effector"));
          ref.adr_other_eff.push_back(
              SensorAdr(PlayerName(q) + "/" + e + "_end_effector"));
        }
        (same ? tm : op).push_back(ref);
      }
      for (const auto& r : tm) {
        others_[p].push_back(r);
      }
      for (const auto& r : op) {
        others_[p].push_back(r);
      }
    }
    ball_geom_ = GeomId("soccer_ball/geom");
    adr_ball_world_linvel_ = SensorAdr("soccer_ball/linear_velocity");
    site_hg_lo_ = SiteId("home_goal/lower");
    site_hg_mid_ = SiteId("home_goal/mid");
    site_hg_up_ = SiteId("home_goal/upper");
    site_ag_lo_ = SiteId("away_goal/lower");
    site_ag_mid_ = SiteId("away_goal/mid");
    site_ag_up_ = SiteId("away_goal/upper");
    site_f_lo_ = SiteId("field/lower");
    site_f_up_ = SiteId("field/upper");
    ComputeGoalBox("home_goal/detection_zone", &hgoal_lo_, &hgoal_up_);
    ComputeGoalBox("away_goal/detection_zone", &agoal_lo_, &agoal_up_);
    geom_owner_.assign(model_->ngeom, -1);
    for (int g = 0; g < model_->ngeom; ++g) {
      if (g == ball_geom_) {
        geom_owner_[g] = np;
        continue;
      }
      int b = model_->geom_bodyid[g];
      const char* bn = mj_id2name(model_, mjOBJ_BODY, b);
      if (bn == nullptr) {
        continue;
      }
      std::string name(bn);
      for (int p = 0; p < np; ++p) {
        std::string pre = PlayerName(p) + "/";
        if (name.compare(0, pre.size(), pre) == 0) {
          geom_owner_[g] = p;
          break;
        }
      }
    }
  }

  void TaskInitializeEpisode() override {
    std::fill(prev_action_.begin(), prev_action_.end(), 0);
    std::fill(players_reward_.begin(), players_reward_.end(), 0);
    scoring_team_ = kNone;
    reward_ = 0;
    RandUniform unif(0, 1);
    double sx = kPitchHalfX * kSpawnRatio;
    double sy = kPitchHalfY * kSpawnRatio;
    int retries = 0;
    while (true) {
      data_->qpos[0] = (unif(gen_) * 2 - 1) * sx;
      data_->qpos[1] = (unif(gen_) * 2 - 1) * sy;
      data_->qpos[2] = kInitBallZ;
      data_->qpos[3] = 1;
      data_->qpos[4] = data_->qpos[5] = data_->qpos[6] = 0;
      for (int p = 0; p < num_players_; ++p) {
        double x = (unif(gen_) * 2 - 1) * sx;
        double y = (unif(gen_) * 2 - 1) * sy;
        double rot = (unif(gen_) * 2 - 1) * M_PI;
        if constexpr (!Wk::kFreeRoot) {
          data_->qpos[rootx_qpos_[p]] = x;
          data_->qpos[rooty_qpos_[p]] = y;
          data_->qpos[rootz_qpos_[p]] = 0;
          data_->qpos[steer_qpos_[p]] = rot;
          data_->qpos[kick_qpos_[p]] = 0;
          data_->qpos[roll_qpos_[p]] = 0;
        } else {
          int f = free_qpos_[p];
          data_->qpos[f + 0] = x;
          data_->qpos[f + 1] = y;
          data_->qpos[f + 2] = Wk::kResetZ;
          // compose yaw with the walker's upright base orientation
          mjtNum yaw[4] = {std::cos(rot / 2), 0, 0, std::sin(rot / 2)};
          auto base = Wk::BaseQuat();
          mjtNum bq[4] = {base[0], base[1], base[2], base[3]};
          mju_normalize4(bq);
          mjtNum q[4];
          mju_mulQuat(q, yaw, bq);
          data_->qpos[f + 3] = q[0];
          data_->qpos[f + 4] = q[1];
          data_->qpos[f + 5] = q[2];
          data_->qpos[f + 6] = q[3];
          for (int j : joint_qpos_[p]) {
            data_->qpos[j] = 0;
          }
        }
      }
      std::fill(data_->qvel, data_->qvel + model_->nv, 0.0);
      PhysicsForward();
      if (!HasRelevantContact() || ++retries > kMaxResetRetries) {
        break;
      }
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
    std::memcpy(prev_action_.data(), action,
                sizeof(mjtNum) * num_players_ * kAct);
    PhysicsSetControl(action);
  }

  void TaskAfterStep() override { scoring_team_ = DetectGoal(); }

  float TaskGetReward() override {
    for (int p = 0; p < num_players_; ++p) {
      players_reward_[p] = scoring_team_ == kNone ? 0.0F
                           : (TeamOf(p) == scoring_team_ ? 1.0F : -1.0F);
    }
    if (scoring_team_ == kHome) {
      return 1.0F;
    }
    if (scoring_team_ == kAway) {
      return -1.0F;
    }
    return 0.0F;
  }

  bool TaskShouldTerminateEpisode() override { return scoring_team_ != kNone; }

 private:
  std::string PlayerName(int p) const {
    return (p < team_size_ ? "home" : "away") +
           std::to_string(p < team_size_ ? p : p - team_size_);
  }
  int TeamOf(int p) const { return p < team_size_ ? kHome : kAway; }
  int BodyId(const std::string& n) const {
    return mj_name2id(model_, mjOBJ_BODY, n.c_str());
  }
  int GeomId(const std::string& n) const {
    return mj_name2id(model_, mjOBJ_GEOM, n.c_str());
  }
  int SiteId(const std::string& n) const {
    return mj_name2id(model_, mjOBJ_SITE, n.c_str());
  }
  int JointQpos(const std::string& n) const {
    int j = mj_name2id(model_, mjOBJ_JOINT, n.c_str());
    return j < 0 ? -1 : model_->jnt_qposadr[j];
  }
  int JointDof(const std::string& n) const {
    int j = mj_name2id(model_, mjOBJ_JOINT, n.c_str());
    return j < 0 ? -1 : model_->jnt_dofadr[j];
  }
  int SensorAdr(const std::string& n) const {
    int s = mj_name2id(model_, mjOBJ_SENSOR, n.c_str());
    return s < 0 ? -1 : model_->sensor_adr[s];
  }
  void ComputeGoalBox(const std::string& site_name, std::array<mjtNum, 3>* lo,
                      std::array<mjtNum, 3>* up) {
    int s = SiteId(site_name);
    for (int k = 0; k < 3; ++k) {
      mjtNum c = model_->site_pos[s * 3 + k];
      mjtNum h = model_->site_size[s * 3 + k];
      (*lo)[k] = c - h;
      (*up)[k] = c + h;
    }
  }
  int DetectGoal() const {
    const mjtNum* b = data_->geom_xpos + ball_geom_ * 3;
    bool in_home = b[0] > hgoal_lo_[0] && b[0] < hgoal_up_[0] &&
                   b[1] > hgoal_lo_[1] && b[1] < hgoal_up_[1] &&
                   b[2] > hgoal_lo_[2] && b[2] < hgoal_up_[2];
    if (in_home) {
      return kAway;
    }
    bool in_away = b[0] > agoal_lo_[0] && b[0] < agoal_up_[0] &&
                   b[1] > agoal_lo_[1] && b[1] < agoal_up_[1] &&
                   b[2] > agoal_lo_[2] && b[2] < agoal_up_[2];
    if (in_away) {
      return kHome;
    }
    return kNone;
  }
  bool HasRelevantContact() const {
    for (int i = 0; i < data_->ncon; ++i) {
      int a = geom_owner_[data_->contact[i].geom1];
      int b = geom_owner_[data_->contact[i].geom2];
      if (a >= 0 && b >= 0 && a != b) {
        return true;
      }
    }
    return false;
  }
  void ToEgo(int p, const mjtNum* delta, int dim, mjtNum* out) const {
    const mjtNum* R = data_->xmat + body_id_[p] * 9;
    for (int c = 0; c < dim; ++c) {
      mjtNum acc = 0;
      for (int r = 0; r < dim; ++r) {
        acc += R[r * 3 + c] * delta[r];
      }
      out[c] = acc;
    }
  }
  void LandmarkEgo(int p, int site_id, int dim, mjtNum* out) const {
    const mjtNum* x = data_->site_xpos + site_id * 3;
    const mjtNum* root = data_->xpos + body_id_[p] * 3;
    mjtNum delta[3] = {x[0] - root[0], x[1] - root[1], x[2] - root[2]};
    ToEgo(p, delta, dim, out);
  }
  static void Copy3(mjtNum* dst, const mjtNum* src) {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
  }
  static void CopyN(mjtNum* dst, const mjtNum* src, int n) {
    for (int i = 0; i < n; ++i) {
      dst[i] = src[i];
    }
  }
  mjtNum DistXYZ(int p, int q) const {
    const mjtNum* a = data_->xpos + body_id_[p] * 3;
    const mjtNum* b = data_->xpos + body_id_[q] * 3;
    mjtNum dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }
  mjtNum BallDist(int p) const {
    const mjtNum* root = data_->xpos + body_id_[p] * 3;
    const mjtNum* b = data_->geom_xpos + ball_geom_ * 3;
    mjtNum dx = b[0] - root[0], dy = b[1] - root[1];
    return std::sqrt(dx * dx + dy * dy);
  }
  bool IsClosestOnTeam(int p) const {
    mjtNum d = BallDist(p);
    for (int q = 0; q < num_players_; ++q) {
      if (q != p && TeamOf(q) == TeamOf(p) && BallDist(q) < d) {
        return false;
      }
    }
    return true;
  }
  mjtNum AvgTeammateDist(int p) const {
    mjtNum sum = 0;
    int cnt = 0;
    for (int q = 0; q < num_players_; ++q) {
      if (q != p && TeamOf(q) == TeamOf(p)) {
        sum += DistXYZ(p, q);
        ++cnt;
      }
    }
    return cnt > 0 ? sum / cnt : 0.0;
  }
  mjtNum VelBallToGoal(int p) const {
    bool home = TeamOf(p) == kHome;
    const mjtNum* su = data_->site_xpos + (home ? site_ag_up_ : site_hg_up_) * 3;
    const mjtNum* sl = data_->site_xpos + (home ? site_ag_lo_ : site_hg_lo_) * 3;
    const mjtNum* b = data_->geom_xpos + ball_geom_ * 3;
    mjtNum dir[3] = {(su[0] + sl[0]) / 2 - b[0], (su[1] + sl[1]) / 2 - b[1],
                     (su[2] + sl[2]) / 2 - b[2]};
    mjtNum n = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if (n > 0) {
      dir[0] /= n;
      dir[1] /= n;
      dir[2] /= n;
    }
    const mjtNum* bv = data_->sensordata + adr_ball_world_linvel_;
    return dir[0] * bv[0] + dir[1] * bv[1] + dir[2] * bv[2];
  }

  void WriteState(bool reset) {
    State state = Allocate();
    state["reward"_] = reward_;
    state["discount"_] = discount_;
    const int np = num_players_;
    const int no = np - 1;
    [[maybe_unused]] const int nb = Wk::kNumBodies;
    const int njoint = static_cast<int>(joint_qpos_[0].size());

    auto* joints_pos = static_cast<mjtNum*>(state["obs:joints_pos"_].Data());
    auto* joints_vel = static_cast<mjtNum*>(state["obs:joints_vel"_].Data());
    auto* body_height = static_cast<mjtNum*>(state["obs:body_height"_].Data());
    auto* eff = static_cast<mjtNum*>(state["obs:end_effectors_pos"_].Data());
    auto* wzaxis = static_cast<mjtNum*>(state["obs:world_zaxis"_].Data());
    auto* velo = static_cast<mjtNum*>(state["obs:sensors_velocimeter"_].Data());
    auto* gyro = static_cast<mjtNum*>(state["obs:sensors_gyro"_].Data());
    auto* accel =
        static_cast<mjtNum*>(state["obs:sensors_accelerometer"_].Data());
    auto* pa = static_cast<mjtNum*>(state["obs:prev_action"_].Data());
    auto* bep = static_cast<mjtNum*>(state["obs:ball_ego_position"_].Data());
    auto* bev =
        static_cast<mjtNum*>(state["obs:ball_ego_linear_velocity"_].Data());
    auto* bea =
        static_cast<mjtNum*>(state["obs:ball_ego_angular_velocity"_].Data());
    auto* o_pos = static_cast<mjtNum*>(state["obs:others_ego_position"_].Data());
    auto* o_vel =
        static_cast<mjtNum*>(state["obs:others_ego_linear_velocity"_].Data());
    auto* o_eff =
        static_cast<mjtNum*>(state["obs:others_ego_end_effectors_pos"_].Data());
    auto* o_ori =
        static_cast<mjtNum*>(state["obs:others_ego_orientation"_].Data());
    auto* o_oeff =
        static_cast<mjtNum*>(state["obs:others_end_effectors_pos"_].Data());
    auto* o_tm = static_cast<mjtNum*>(state["obs:others_is_teammate"_].Data());
    auto* l_tgbr =
        static_cast<mjtNum*>(state["obs:team_goal_back_right"_].Data());
    auto* l_tgm = static_cast<mjtNum*>(state["obs:team_goal_mid"_].Data());
    auto* l_tgfl =
        static_cast<mjtNum*>(state["obs:team_goal_front_left"_].Data());
    auto* l_ffl = static_cast<mjtNum*>(state["obs:field_front_left"_].Data());
    auto* l_ogbl =
        static_cast<mjtNum*>(state["obs:opponent_goal_back_left"_].Data());
    auto* l_ogm = static_cast<mjtNum*>(state["obs:opponent_goal_mid"_].Data());
    auto* l_ogfr =
        static_cast<mjtNum*>(state["obs:opponent_goal_front_right"_].Data());
    auto* l_fbr = static_cast<mjtNum*>(state["obs:field_back_right"_].Data());
    auto* s_vtb = static_cast<mjtNum*>(state["obs:stats_vel_to_ball"_].Data());
    auto* s_cvtb =
        static_cast<mjtNum*>(state["obs:stats_closest_vel_to_ball"_].Data());
    auto* s_vf = static_cast<mjtNum*>(state["obs:stats_veloc_forward"_].Data());
    auto* s_vbg =
        static_cast<mjtNum*>(state["obs:stats_vel_ball_to_goal"_].Data());
    auto* s_atd =
        static_cast<mjtNum*>(state["obs:stats_avg_teammate_dist"_].Data());
    auto* s_tso =
        static_cast<mjtNum*>(state["obs:stats_teammate_spread_out"_].Data());
    auto* s_hs = static_cast<mjtNum*>(state["obs:stats_home_score"_].Data());
    auto* s_as = static_cast<mjtNum*>(state["obs:stats_away_score"_].Data());
    auto* prew = static_cast<mjtNum*>(state["info:players_reward"_].Data());

    [[maybe_unused]] mjtNum* app = nullptr;
    mjtNum* bpos = nullptr;
    mjtNum* bquat = nullptr;
    if constexpr (Wk::kHasAppendages) {
      app = static_cast<mjtNum*>(state["obs:appendages_pos"_].Data());
    }
    if constexpr (Wk::kHasBodies) {
      bpos = static_cast<mjtNum*>(state["obs:bodies_pos"_].Data());
      bquat = static_cast<mjtNum*>(state["obs:bodies_quats"_].Data());
    }

    const mjtNum* ball_x = data_->geom_xpos + ball_geom_ * 3;
    const mjtNum* sd = data_->sensordata;

    for (int p = 0; p < np; ++p) {
      const mjtNum* root = data_->xpos + body_id_[p] * 3;
      const mjtNum* R = data_->xmat + body_id_[p] * 9;
      for (int j = 0; j < njoint; ++j) {
        joints_pos[p * njoint + j] = data_->qpos[joint_qpos_[p][j]];
        joints_vel[p * njoint + j] = data_->qvel[joint_dof_[p][j]];
      }
      body_height[p] = root[2];
      for (int e = 0; e < kNumEff; ++e) {
        Copy3(eff + (p * kNumEff + e) * 3, sd + adr_eff_[p][e]);
      }
      wzaxis[p * 3 + 0] = R[6];
      wzaxis[p * 3 + 1] = R[7];
      wzaxis[p * 3 + 2] = R[8];
      Copy3(velo + p * 3, sd + adr_velo_[p]);
      Copy3(gyro + p * 3, sd + adr_gyro_[p]);
      Copy3(accel + p * 3, sd + adr_accel_[p]);
      for (int k = 0; k < kAct; ++k) {
        pa[p * kAct + k] = prev_action_[p * kAct + k];
      }
      if constexpr (Wk::kHasAppendages) {
        const int kNumApp = Wk::kNumApp;
        if constexpr (Wk::kAppendagesComputed) {
          for (int a = 0; a < kNumApp; ++a) {
            const mjtNum* x = data_->xpos + app_body_id_[p][a] * 3;
            mjtNum delta[3] = {x[0] - root[0], x[1] - root[1], x[2] - root[2]};
            ToEgo(p, delta, 3, app + (p * kNumApp + a) * 3);
          }
        } else {
          for (int a = 0; a < kNumApp; ++a) {
            Copy3(app + (p * kNumApp + a) * 3, sd + adr_app_[p][a]);
          }
        }
      }
      if constexpr (Wk::kHasBodies) {
        for (int b = 0; b < nb; ++b) {
          Copy3(bpos + (p * nb + b) * 3, sd + adr_body_pos_[p][b]);
          CopyN(bquat + (p * nb + b) * 4, sd + adr_body_quat_[p][b], 4);
        }
      }
      Copy3(bep + p * 3, sd + adr_ball_pos_[p]);
      Copy3(bev + p * 3, sd + adr_ball_linvel_[p]);
      Copy3(bea + p * 3, sd + adr_ball_angvel_[p]);
      for (int j = 0; j < no; ++j) {
        const OtherRef& ref = others_[p][j];
        Copy3(o_pos + (p * no + j) * 3, sd + ref.adr_ego_pos);
        Copy3(o_vel + (p * no + j) * 3, sd + ref.adr_ego_linvel);
        for (int e = 0; e < kNumEff; ++e) {
          Copy3(o_eff + ((p * no + j) * kNumEff + e) * 3,
                sd + ref.adr_ego_eff[e]);
          Copy3(o_oeff + ((p * no + j) * kNumEff + e) * 3,
                sd + ref.adr_other_eff[e]);
        }
        Copy3(o_ori + (p * no + j) * 9 + 0, sd + ref.adr_ego_ori_x);
        Copy3(o_ori + (p * no + j) * 9 + 3, sd + ref.adr_ego_ori_y);
        Copy3(o_ori + (p * no + j) * 9 + 6, sd + ref.adr_ego_ori_z);
        o_tm[p * no + j] = ref.is_teammate ? 1.0 : 0.0;
      }
      bool home = TeamOf(p) == kHome;
      LandmarkEgo(p, home ? site_hg_lo_ : site_ag_up_, 2, l_tgbr + p * 2);
      LandmarkEgo(p, home ? site_hg_mid_ : site_ag_mid_, 3, l_tgm + p * 3);
      LandmarkEgo(p, home ? site_hg_up_ : site_ag_lo_, 2, l_tgfl + p * 2);
      LandmarkEgo(p, home ? site_f_up_ : site_f_lo_, 2, l_ffl + p * 2);
      LandmarkEgo(p, home ? site_ag_up_ : site_hg_lo_, 2, l_ogbl + p * 2);
      LandmarkEgo(p, home ? site_ag_mid_ : site_hg_mid_, 3, l_ogm + p * 3);
      LandmarkEgo(p, home ? site_ag_lo_ : site_hg_up_, 2, l_ogfr + p * 2);
      LandmarkEgo(p, home ? site_f_lo_ : site_f_up_, 2, l_fbr + p * 2);
      mjtNum dir_xy[2] = {ball_x[0] - root[0], ball_x[1] - root[1]};
      mjtNum nrm = std::sqrt(dir_xy[0] * dir_xy[0] + dir_xy[1] * dir_xy[1]);
      const mjtNum* cvel = data_->cvel + body_id_[p] * 6;
      mjtNum vtb = (dir_xy[0] / (nrm + 1e-7)) * cvel[3] +
                   (dir_xy[1] / (nrm + 1e-7)) * cvel[4];
      s_vtb[p] = vtb;
      s_cvtb[p] = IsClosestOnTeam(p) ? vtb : 0.0;
      s_vf[p] = sd[adr_velo_[p]];
      s_vbg[p] = VelBallToGoal(p);
      mjtNum avg = AvgTeammateDist(p);
      s_atd[p] = avg;
      s_tso[p] = avg > 5.0 ? 1.0 : 0.0;
      s_hs[p] = scoring_team_ == kHome ? 1.0 : 0.0;
      s_as[p] = scoring_team_ == kAway ? 1.0 : 0.0;
      prew[p] = players_reward_[p];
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

using SoccerBoxheadEnvSpec = SoccerEnvSpecT<kBoxhead>;
using SoccerBoxheadEnv = SoccerEnvBase<SoccerBoxheadEnvSpec, false, kBoxhead>;
using SoccerBoxheadEnvPool = AsyncEnvPool<SoccerBoxheadEnv>;

using SoccerAntEnvSpec = SoccerEnvSpecT<kAnt>;
using SoccerAntEnv = SoccerEnvBase<SoccerAntEnvSpec, false, kAnt>;
using SoccerAntEnvPool = AsyncEnvPool<SoccerAntEnv>;

using SoccerHumanoidEnvSpec = SoccerEnvSpecT<kHumanoid>;
using SoccerHumanoidEnv = SoccerEnvBase<SoccerHumanoidEnvSpec, false, kHumanoid>;
using SoccerHumanoidEnvPool = AsyncEnvPool<SoccerHumanoidEnv>;

}  // namespace mujoco_dmc

#endif  // ENVPOOL_MUJOCO_DMC_SOCCER_H_
