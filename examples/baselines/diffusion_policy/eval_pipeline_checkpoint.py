import argparse
import sys
from collections import deque
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import mani_skill.envs  # noqa: F401
from mani_skill.trajectory import utils as trajectory_utils
from mani_skill.trajectory.replay_trajectory import _join_nested_state_names
from mani_skill.utils import common
from mani_skill.utils.wrappers import CPUGymWrapper

from train import Agent, Args


class AgentEnvSpec:
    def __init__(self, obs_shape, action_space):
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=obs_shape,
            dtype=np.float32,
        )
        self.single_action_space = action_space


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--place-checkpoint", required=True)
    parser.add_argument("--pick-checkpoint")
    parser.add_argument("--handoff-state-path")
    parser.add_argument("--handoff-traj-id", default="traj_0")
    parser.add_argument("--motion-planning-handoff", action="store_true")
    parser.add_argument("--control-mode", default="pd_joint_delta_pos")
    parser.add_argument("--max-episode-steps", type=int, default=250)
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--act-horizon", type=int, default=8)
    parser.add_argument("--pred-horizon", type=int, default=16)
    parser.add_argument("--checkpoint-key", default="ema_agent")
    parser.add_argument("--pick-steps", type=int, default=320)
    parser.add_argument("--place-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--vis", action="store_true")
    return parser.parse_args()


def _get_motion_planning_pick_to_handoff(env_id):
    if env_id == "ReplicaCADPlaceBowlSink-v1":
        from mani_skill.examples.motionplanning.panda.solutions.replicacad_place_bowl_sink import (
            _pick_to_handoff,
        )

        return _pick_to_handoff
    if env_id == "ReplicaCADPlaceCupSink-v1":
        from mani_skill.examples.motionplanning.panda.solutions.replicacad_place_cup_sink import (
            _pick_to_handoff,
        )

        return _pick_to_handoff
    if env_id == "ReplicaCADPlaceCup03Sink-v1":
        from mani_skill.examples.motionplanning.panda.solutions.replicacad_lift_cup_03 import (
            _pick_to_handoff,
        )

        return _pick_to_handoff
    raise ValueError(f"No motion-planning handoff helper configured for {env_id}")


def build_motion_planning_handoff_state(args):
    from mani_skill.examples.motionplanning.panda.motionplanner import (
        PandaArmMotionPlanningSolver,
    )

    mp_env = gym.make(
        args.env_id,
        obs_mode="none",
        control_mode="pd_joint_pos",
        reward_mode="sparse",
        render_mode="rgb_array",
        max_episode_steps=args.max_episode_steps,
    )
    mp_env.reset(seed=args.seed, options={"reconfigure": True})
    planner = PandaArmMotionPlanningSolver(
        mp_env,
        debug=False,
        vis=args.vis,
        base_pose=mp_env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=args.vis,
        print_env_info=False,
        joint_vel_limits=0.5,
        joint_acc_limits=0.5,
    )
    pick_to_handoff = _get_motion_planning_pick_to_handoff(args.env_id)
    res, _ = pick_to_handoff(mp_env, planner)
    planner.close()
    if res == -1:
        mp_env.close()
        raise RuntimeError("Motion planning pick-to-handoff failed")
    state = mp_env.unwrapped.get_state_dict()
    mp_env.close()
    return state


def make_agent(env, checkpoint_path, args, device):
    agent_args = Args(
        env_id=args.env_id,
        control_mode=args.control_mode,
        sim_backend="cpu",
        max_episode_steps=args.max_episode_steps,
        obs_horizon=args.obs_horizon,
        act_horizon=args.act_horizon,
        pred_horizon=args.pred_horizon,
        capture_video=False,
        cuda=not args.no_cuda,
    )
    obs_shape = (args.obs_horizon,) + env.observation_space.shape
    agent = Agent(AgentEnvSpec(obs_shape, env.action_space), agent_args).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    agent.load_state_dict(checkpoint[args.checkpoint_key])
    agent.eval()
    return agent


def get_obs(env):
    return common.unbatch(common.to_numpy(env.base_env.get_obs()))


def set_handoff_state(env, handoff_state_path, traj_id):
    with h5py.File(handoff_state_path, "r") as f:
        states = trajectory_utils.dict_to_list_of_dicts(f[traj_id]["env_states"])
    state = _join_nested_state_names(states[0])
    env.base_env.set_state_dict(state)
    print_debug_state(env, "handoff")
    return get_obs(env)


def print_debug_state(env, label):
    base_env = env.base_env
    if hasattr(base_env, "target_object"):
        target_pos = common.to_numpy(base_env.target_object.pose.p[0])
        tcp_pos = common.to_numpy(base_env.agent.tcp.pose.p[0])
        print(f"{label} target xyz: {target_pos}")
        print(f"{label} tcp xyz: {tcp_pos}")


def rollout_policy(env, agent, obs, args, device, max_steps, label):
    history = deque([obs.copy() for _ in range(args.obs_horizon)], maxlen=args.obs_horizon)
    info = {}
    steps = 0
    with torch.no_grad():
        while max_steps is None or steps < max_steps:
            obs_seq = np.stack(history, axis=0)[None]
            obs_tensor = torch.as_tensor(obs_seq, dtype=torch.float32, device=device)
            action_seq = agent.get_action(obs_tensor).cpu().numpy()[0]
            for action in action_seq:
                obs, _, _, truncated, info = env.step(action)
                history.append(obs.copy())
                steps += 1
                if args.vis:
                    env.base_env.render_human()
                if bool(np.asarray(truncated).item()):
                    print(f"{label} truncated after {steps} steps")
                    return obs, info, True
                if max_steps is not None and steps >= max_steps:
                    return obs, info, False
    return obs, info, False


def print_episode_info(info):
    episode = info.get("episode", {})
    if not episode:
        print("No episode metrics in final info")
        return
    for key, value in episode.items():
        print(f"{key}: {np.asarray(value).item():.4f}")


def main():
    args = parse_args()
    if (
        not args.pick_checkpoint
        and not args.handoff_state_path
        and not args.motion_planning_handoff
    ):
        raise ValueError(
            "Provide --pick-checkpoint, --handoff-state-path, or --motion-planning-handoff"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu"
    )

    raw_env = gym.make(
        args.env_id,
        obs_mode="state",
        control_mode=args.control_mode,
        reward_mode="sparse",
        render_mode="rgb_array",
        max_episode_steps=args.max_episode_steps,
    )
    env = CPUGymWrapper(raw_env, ignore_terminations=True, record_metrics=True)

    place_agent = make_agent(env, args.place_checkpoint, args, device)
    pick_agent = (
        make_agent(env, args.pick_checkpoint, args, device)
        if args.pick_checkpoint
        else None
    )

    obs, _ = env.reset(seed=args.seed)
    if args.motion_planning_handoff:
        state = build_motion_planning_handoff_state(args)
        env.base_env.set_state_dict(state)
        obs = get_obs(env)
        print("Built handoff state with motion planning")
        print_debug_state(env, "motion-planning handoff")
    elif args.handoff_state_path:
        obs = set_handoff_state(env, args.handoff_state_path, args.handoff_traj_id)
        print(f"Loaded handoff state from {args.handoff_state_path}:{args.handoff_traj_id}")
    else:
        obs, _, _ = rollout_policy(
            env,
            pick_agent,
            obs,
            args,
            device,
            args.pick_steps,
            "pick",
        )
        print(f"Finished learned pick prelude for {args.pick_steps} steps")

    _, info, _ = rollout_policy(
        env,
        place_agent,
        obs,
        args,
        device,
        args.place_steps,
        "place",
    )
    print_episode_info(info)
    env.close()


if __name__ == "__main__":
    main()
