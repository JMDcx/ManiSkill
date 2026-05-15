from collections import defaultdict
import gymnasium
import numpy as np
import torch

from mani_skill.utils import common

def collect_episode_info(infos, result):
    if "final_info" in infos: # infos is a dict

        indices = np.where(infos["_final_info"])[0] # not all envs are done at the same time
        for i in indices:
            info = infos["final_info"][i] # info is also a dict
            ep = info['episode']
            result['return'].append(ep['r'][0])
            result['episode_len'].append(ep["l"][0])
            if "success" in info:
                result['success'].append(info['success'])
            if "fail" in info:
                result['fail'].append(info['fail'])
    return result

def evaluate(n: int, agent, eval_envs, device, sim_backend: str):
    agent.eval()
    with torch.no_grad():
        eval_metrics = defaultdict(list)
        obs, info = eval_envs.reset()
        eps_count = 0
        while eps_count < n:
            obs = common.to_tensor(obs, device)
            action_seq = agent.get_action(obs)
            if sim_backend == "cpu":
                action_seq = action_seq.cpu().numpy()
            for i in range(action_seq.shape[1]):
                obs, rew, terminated, truncated, info = eval_envs.step(action_seq[:, i])
                if truncated.any():
                    break

            if truncated.any():
                assert truncated.all() == truncated.any(), "all episodes should truncate at the same time for fair evaluation with other algorithms"
                if "final_info" in info:
                    if isinstance(info["final_info"], dict):
                        for k, v in info["final_info"]["episode"].items():
                            if hasattr(v, "float"):
                                v = v.float().cpu().numpy()
                            eval_metrics[k].append(v)
                    else:
                        for final_info in info["final_info"]:
                            for k, v in final_info["episode"].items():
                                eval_metrics[k].append(v)
                elif "episode" in info:
                    for k, v in info["episode"].items():
                        eval_metrics[k].append(v)
                else:
                    raise KeyError(
                        "Evaluation info does not contain 'final_info' or 'episode'"
                    )
                eps_count += eval_envs.num_envs
    agent.train()
    for k in eval_metrics.keys():
        eval_metrics[k] = np.stack(eval_metrics[k])
    return eval_metrics
