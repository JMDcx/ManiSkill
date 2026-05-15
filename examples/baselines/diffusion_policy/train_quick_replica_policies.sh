#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/xinyuan/ManiSkill
SCRIPT_DIR="$REPO_ROOT/examples/baselines/diffusion_policy"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

cd "$SCRIPT_DIR"

COMMON_ARGS=(
  --control-mode pd_joint_delta_pos
  --sim-backend cpu
  --num-demos 5
  --total_iters 5000
  --batch_size 64
  --num_eval_envs 1
  --num_eval_episodes 3
  --eval_freq 2500
  --no-capture-video
)

train_one() {
  local env_id="$1"
  local demo_path="$2"
  local max_steps="$3"
  local exp_name="$4"

  echo
  echo "===== Training $env_id ====="
  echo "Demo: $demo_path"
  echo "Exp:  $exp_name"
  python train.py \
    --env-id "$env_id" \
    --demo-path "$demo_path" \
    --max_episode_steps "$max_steps" \
    --exp-name "$exp_name" \
    "${COMMON_ARGS[@]}"
}

train_one \
  ReplicaCADLiftBowl-v1 \
  "$REPO_ROOT/demos/ReplicaCADLiftBowl-v1/motionplanning/20260512_141729.state.pd_joint_delta_pos.physx_cpu.h5" \
  400 \
  quick-ReplicaCADLiftBowl-joint-delta

train_one \
  ReplicaCADLiftCup-v1 \
  "$REPO_ROOT/demos/ReplicaCADLiftCup-v1/motionplanning/20260512_143310.state.pd_joint_delta_pos.physx_cpu.h5" \
  400 \
  quick-ReplicaCADLiftCup-joint-delta

train_one \
  ReplicaCADPlaceBowlSink-v1 \
  "$REPO_ROOT/demos/ReplicaCADPlaceBowlSink-v1/motionplanning/20260513_172329.state.pd_joint_delta_pos.physx_cpu.h5" \
  250 \
  quick-ReplicaCADPlaceBowlSink-joint-delta

train_one \
  ReplicaCADPlaceCupSink-v1 \
  "$REPO_ROOT/demos/ReplicaCADPlaceCupSink-v1/motionplanning/20260512_214151.state.pd_joint_delta_pos.physx_cpu.h5" \
  250 \
  quick-ReplicaCADPlaceCupSink-joint-delta

train_one \
  ReplicaCADPushPlate01-v1 \
  "$REPO_ROOT/demos/ReplicaCADPushPlate01-v1/motionplanning/20260512_195657.state.pd_joint_delta_pos.physx_cpu.h5" \
  350 \
  quick-ReplicaCADPushPlate01-joint-delta

echo
echo "All quick ReplicaCAD policy trainings finished."
