import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from diffusion_policy.make_env import make_eval_envs
from train import Agent, Args


def _find_base_env(env):
    current = env
    while current is not None:
        if hasattr(current, "base_env"):
            return current.base_env
        current = getattr(current, "env", None)
    return None


def _append_episode_metrics(info, metrics):
    if "final_info" in info:
        final_infos = info["final_info"]
        if isinstance(final_infos, dict):
            final_infos = [final_infos]
        for final_info in final_infos:
            episode = final_info.get("episode", {})
            for key, value in episode.items():
                metrics.setdefault(key, []).append(np.asarray(value).item())
    elif "episode" in info:
        for key, value in info["episode"].items():
            values = np.asarray(value).reshape(-1)
            for item in values:
                metrics.setdefault(key, []).append(item.item())
    else:
        print("Warning: no episode metrics found in info")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--control-mode", default="pd_joint_delta_pos")
    parser.add_argument("--sim-backend", default="cpu")
    parser.add_argument("--num-eval-episodes", type=int, default=1)
    parser.add_argument("--max-episode-steps", type=int, default=400)
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--act-horizon", type=int, default=8)
    parser.add_argument("--pred-horizon", type=int, default=16)
    parser.add_argument("--checkpoint-key", default="ema_agent")
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--vis", action="store_true")
    return parser.parse_args()


def main():
    cli_args = parse_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not cli_args.no_cuda else "cpu"
    )

    agent_args = Args(
        env_id=cli_args.env_id,
        control_mode=cli_args.control_mode,
        sim_backend=cli_args.sim_backend,
        max_episode_steps=cli_args.max_episode_steps,
        obs_horizon=cli_args.obs_horizon,
        act_horizon=cli_args.act_horizon,
        pred_horizon=cli_args.pred_horizon,
        capture_video=False,
        cuda=not cli_args.no_cuda,
    )
    env_kwargs = dict(
        control_mode=cli_args.control_mode,
        reward_mode="sparse",
        obs_mode="state",
        render_mode="rgb_array",
        max_episode_steps=cli_args.max_episode_steps,
    )
    eval_envs = make_eval_envs(
        cli_args.env_id,
        1,
        cli_args.sim_backend,
        env_kwargs,
        dict(obs_horizon=cli_args.obs_horizon),
    )

    agent = Agent(eval_envs, agent_args).to(device)
    checkpoint = torch.load(cli_args.checkpoint, map_location=device)
    agent.load_state_dict(checkpoint[cli_args.checkpoint_key])
    agent.eval()

    base_env = _find_base_env(eval_envs.envs[0]) if cli_args.sim_backend == "cpu" else None
    metrics = {}
    episode_count = 0
    obs, _ = eval_envs.reset()

    with torch.no_grad():
        while episode_count < cli_args.num_eval_episodes:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
            action_seq = agent.get_action(obs_tensor)
            if cli_args.sim_backend == "cpu":
                action_seq = action_seq.cpu().numpy()

            for step_idx in range(action_seq.shape[1]):
                obs, _, _, truncated, info = eval_envs.step(action_seq[:, step_idx])
                if cli_args.vis and base_env is not None:
                    base_env.render_human()
                if np.asarray(truncated).any():
                    _append_episode_metrics(info, metrics)
                    episode_count += eval_envs.num_envs
                    print(f"Finished episode {episode_count}/{cli_args.num_eval_episodes}")
                    break

    eval_envs.close()
    for key, values in metrics.items():
        print(f"{key}: {np.mean(values):.4f}")


if __name__ == "__main__":
    main()
