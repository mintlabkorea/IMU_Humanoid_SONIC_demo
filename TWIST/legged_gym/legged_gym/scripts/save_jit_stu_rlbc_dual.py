"""Trace a dual-obs student (32-ch mimic obs: [3]=abs yaw, [31]=heading err) to JIT.

G1 only. Reuses HardwareRefNN/get_load_path from save_jit_stu_rlbc.py;
the only difference is n_mimic_obs = 8 + 23 + 1.
"""
import argparse
import os
import sys

sys.path.append("../../../rsl_rl")
import torch
from termcolor import cprint

from save_jit_stu_rlbc import HardwareRefNN, get_load_path


def main(args):
    load_run = "../../logs/{}/{}".format(args.proj_name, args.exptid)

    history_len = 10
    num_actions = 23
    n_proprio = 3 + 2 + 3 * num_actions
    n_mimic_obs = 8 + 23 + 1  # dual: 32nd channel = heading err
    n_obs_single = n_mimic_obs + n_proprio
    num_observations = n_obs_single * (history_len + 1)

    device = torch.device("cpu")
    policy = HardwareRefNN(
        num_obs=num_observations,
        num_motion_observations=n_mimic_obs,
        num_prop=n_proprio,
        num_actions=num_actions,
    ).to(device)

    load_path, checkpoint = get_load_path(root=load_run, checkpoint=args.checkpoint)
    load_run = os.path.dirname(load_path)
    cprint(f"Loading model from: {load_path}", "green")
    ac_state_dict = torch.load(load_path, map_location=device)
    policy.load_state_dict(ac_state_dict["model_state_dict"], strict=False)
    policy.load_normalizer(ac_state_dict["normalizer"])

    os.makedirs(os.path.join(load_run, "traced"), exist_ok=True)

    policy.eval()
    with torch.no_grad():
        obs_input = torch.ones(2, num_observations, device=device)
        traced_policy = torch.jit.trace(policy, obs_input)
        assert torch.allclose(traced_policy(obs_input), policy(obs_input)), "traced output mismatch"
        save_path = os.path.join(load_run, "traced", f"{args.exptid}-{checkpoint}-jit.pt")
        traced_policy.save(save_path)
        cprint(f"Saved traced_actor at {os.path.abspath(save_path)}", "green")
        cprint(f"num_observations={num_observations} (n_mimic_obs={n_mimic_obs})", "green")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proj_name", type=str, required=True)
    parser.add_argument("--exptid", type=str, required=True)
    parser.add_argument("--checkpoint", type=int, default=-1)
    main(parser.parse_args())
