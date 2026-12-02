# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import os
from datetime import datetime

import isaacgym
from legged_gym.envs import *
import legged_gym.envs.g1.g1_mimic_distill_heading  # noqa: F401 — self-registers g1_*_heading tasks
import legged_gym.envs.g1.g1_mimic_distill_dualteacher  # noqa: F401 -- registers g1_priv_mimic_dual
import legged_gym.envs.g1.g1_mimic_distill_heading_anklelag  # noqa: F401 — g1_*_heading_anklelag
from legged_gym.gym_utils import get_args, task_registry

import torch
import wandb

def train(args):
    args.headless = True
    
    log_pth = LEGGED_GYM_ROOT_DIR + "/logs/{}/".format(args.proj_name) + args.exptid
    try:
        os.makedirs(log_pth)
    except:
        pass
    
    if args.debug:
        mode = "disabled"
        args.rows = 10
        args.cols = 5
        args.num_envs = 32
        args.headless = False
    else:
        mode = "online"
    
    if args.no_wandb:
        mode = "disabled"
        
    robot_type = args.task.split("_")[0]
    
    wandb_project = f"{robot_type}_mimic"
    wandb.init(project=wandb_project, name=args.exptid, mode=mode, dir="../../logs")
    # wandb.save(LEGGED_GYM_ENVS_DIR + "/base/legged_robot_config.py", policy="now")
    # wandb.save(LEGGED_GYM_ENVS_DIR + "/base/legged_robot.py", policy="now")
    # wandb.save(LEGGED_GYM_ENVS_DIR + "/base/humanoid_config.py", policy="now")
    # wandb.save(LEGGED_GYM_ENVS_DIR + "/base/humanoid.py", policy="now")
    if robot_type == "g1":
        wandb.save(LEGGED_GYM_ENVS_DIR + "/g1/g1_mimic_distill_config_heading.py", policy="now")
    
    # B1 heading sweep: override the registered config from CLI (--heading_* flags) so
    # parallel runs vary hyperparameters without editing the config file.
    env_cfg, _ = task_registry.get_cfgs(args.task)
    if getattr(args, 'heading_perturb', None) is not None:
        env_cfg.env.heading_perturb = bool(args.heading_perturb)
    if getattr(args, 'heading_cur_init', None) is not None:
        env_cfg.env.heading_cur_init = args.heading_cur_init
    if getattr(args, 'heading_cur_max', None) is not None:
        env_cfg.env.heading_cur_max = args.heading_cur_max
    if getattr(args, 'heading_cur_steps', None) is not None:
        env_cfg.env.heading_cur_steps = args.heading_cur_steps
    print(f"[B1 sweep] heading_perturb={env_cfg.env.heading_perturb}, "
          f"cur_init={env_cfg.env.heading_cur_init}, cur_max={env_cfg.env.heading_cur_max}, "
          f"cur_steps={env_cfg.env.heading_cur_steps}")
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    ppo_runner, train_cfg = task_registry.make_alg_runner(log_root=log_pth, env=env, name=args.task, args=args)
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)
    

if __name__ == "__main__":
    import argparse
    import sys
    # Parse B1 heading-sweep overrides BEFORE get_args() (isaacgym's parser rejects
    # unknown flags), then strip them from argv so get_args() only sees its own args.
    _hp = argparse.ArgumentParser(add_help=False)
    _hp.add_argument("--heading_perturb", type=int, default=None, help="1/0: enable reset heading perturbation")
    _hp.add_argument("--heading_cur_init", type=float, default=None, help="curriculum start |yaw| (rad)")
    _hp.add_argument("--heading_cur_max", type=float, default=None, help="curriculum max |yaw| (rad)")
    _hp.add_argument("--heading_cur_steps", type=float, default=None, help="common_step_counter to ramp init->max")
    _hargs, _rest = _hp.parse_known_args()
    sys.argv = [sys.argv[0]] + _rest
    args = get_args()
    args.heading_perturb = _hargs.heading_perturb
    args.heading_cur_init = _hargs.heading_cur_init
    args.heading_cur_max = _hargs.heading_cur_max
    args.heading_cur_steps = _hargs.heading_cur_steps
    train(args)
