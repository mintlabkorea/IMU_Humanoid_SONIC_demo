#!/usr/bin/env python3
# server_low_level_policy_real.py

import argparse
import time
import json
import zlib
import numpy as np
import torch
import redis
from collections import deque
from tqdm import tqdm
from robot_control.common.remote_controller import KeyMap

from robot_control.g1_wrapper import G1RealWorldEnv
from robot_control.config import Config
import os
from data_utils.rot_utils import quatToEuler
from data_utils.params import DEFAULT_MIMIC_OBS
from session_log_writer import SessionLogSplitter, save_frames

# from robot_control.dex_hand_wrapper import Dex3_1_Controller
# from data_utils.params import DEX31_QPOS_OPEN, DEX31_QPOS_CLOSE

# from robot_control.speaker import Speaker

def extract_mimic_obs_to_body_and_wrist(mimic_obs):
    total_degrees = 33
    wrist_ids = [27, 32]
    other_ids = [f for f in range(total_degrees) if f not in wrist_ids]
    policy_target = mimic_obs[other_ids]
    wrist_dof_pos = mimic_obs[wrist_ids]
    
    return policy_target, wrist_dof_pos

class RealTimePolicyControllerReal(object):
    """
    参考 server_low_level_policy_sim.py 结构，但内部针对真实机器人环境做适配。
    """
    def __init__(self,
                 policy_path,
                 config_path,
                 device='cuda',
                 net='lo',
                 domain_id=1,
                 auto_confirm=False,
                 log_path=None,
                 log_live=False,
                 log_split=False):
        self.redis_client = None

        try:
            self.redis_client = redis.Redis(host='localhost', port=6379, db=0)
        except Exception as e:
            print(f"Error connecting to Redis: {e}")
            self.redis_client = None


        self.config = Config(config_path)
        self.env = G1RealWorldEnv(net=net, config=self.config, domain_id=domain_id)
        self.auto_confirm = auto_confirm

        self.device = device
        self.policy = torch.jit.load(policy_path, map_location=device)
        self.policy.eval()
        print(f"Policy loaded from {policy_path}")

        # 4. 定义一些和动作/观测相关的参数（示例）
        self.num_actions = 23
        self.default_dof_pos = np.concatenate([self.config.default_angles,
                                               self.config.arm_waist_target], axis=0)
        # 若需要的话，可进一步调节观测中对关节位置、速度等做 scale
        self.ang_vel_scale = 0.25
        self.dof_vel_scale = 0.05
        self.dof_pos_scale = 1.0

        self.ankle_idx = [4, 5, 10, 11]

        # 这里给定一个简化的观测长度(与 sim2real_mimic.py 中一致)
        # 假设我们只拼接 mimic_obs + proprio + 历史
        # 实际中需根据你自己的模型观测来修改
        self.n_mimic_obs = 8 + self.num_actions  # 参考 sim2real_mimic.py
        self.n_proprio = self.n_mimic_obs + 3 + 2 + 3*self.num_actions
        self.history_len = 10  # 跟 sim 中一样维护10帧历史
        self.proprio_history_buf = deque(maxlen=self.history_len)

        for _ in range(self.history_len):
            self.proprio_history_buf.append(np.zeros(self.n_proprio, dtype=np.float32))


        self.last_action = np.zeros(self.num_actions, dtype=np.float32)

        self.control_dt = self.config.control_dt
        self.action_scale = self.config.action_scale

        # Policy ease-in: blend policy action from 0 to full scale over the
        # first ease_in_steps of the main loop, preventing a sudden jerk at
        # "Begin main policy loop." when the first non-zero policy output is
        # amplified by action_scale (= 0.5). 50 steps = 1.0s at 50Hz.
        self.ease_in_steps = 50

        # Tracking log: per-frame reference (mimic_obs) vs actual robot state.
        # None disables logging entirely. When set to a path, the main loop
        # appends one record per step and `finally` dumps to an npz so we can
        # analyze how well the policy tracks the reference offline.
        self.log_path = log_path
        self.log_buffer = [] if log_path is not None else None
        # log_live: when True, log EVERY main-loop step (live IMU deploy
        # diagnostics) instead of only during batch playback. Lets the offline
        # analysis recover the live reference-stream rate / staleness / timing
        # jitter the policy actually receives — the suspected sim2real cause.
        self.log_live = log_live
        # log_split: --log_path is a directory, one npz per playback session
        # (Start->Stop on the high-level GUI) instead of one file on exit.
        self.log_splitter = (SessionLogSplitter(log_path, self.redis_client)
                             if log_split and log_path is not None else None)

    def _dump_log(self):
        """Save the tracking log as a single .npz when the main loop exits."""
        if not self.log_buffer and self.log_splitter is None:
            return
        import signal
        # Ignore SIGINT while writing so a second Ctrl+C can't abort the save
        # mid-stack/savez and lose the whole buffer (a large batch takes seconds).
        _prev = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            buf = self.log_buffer
            if self.log_splitter is not None:
                # Split mode: completed sessions are already on disk; flush an
                # interrupted one as *_partial and wait for pending writers.
                self.log_splitter.close(buf)
                self.log_buffer = []
                return
            print(f"[log] saving tracking log ({len(buf)} frames), do not interrupt ...")
            path = save_frames(self.log_path, buf)   # never clobbers (unique_path)
            print(f"[log] wrote tracking log: {path} ({len(buf)} frames)")
        finally:
            signal.signal(signal.SIGINT, _prev)

    def reset_robot(self):
        """
        Pre-policy safety sequence.

        - Real mode (auto_confirm=False): requires operator to press remote
          START, then A, as safety checkpoints.
        - Sim mode (auto_confirm=True): skips remote-button waits; briefly
          zero-torques, moves to default pose over 2s, briefly holds default,
          then proceeds to the main policy loop.
        """
        if self.auto_confirm:
            print("Entering zero torque state (auto-confirm, no remote wait) ...")
        else:
            print("Entering zero torque state, waiting for user to enter `start` ...")
        self.env.zero_torque_state(auto_confirm=self.auto_confirm)

        print("Moving to default position ...")
        self.env.move_to_default_pos()

        if self.auto_confirm:
            print("Holding default pose briefly (auto-confirm) ...")
        else:
            print("Now in default position, press A to continue ...")
        self.env.default_pos_state(auto_confirm=self.auto_confirm)

        print("Robot will hold default pos. If needed, do other checks here.")

        # 如果需要再移动到某个"运动起始位姿"，可以自行在此实现
        # 比如在 sim2real_mimic.py 中是 get_motion_start_pos() 等

        # Sanitize Redis: overwrite any stale action_mimic_g1 with DEFAULT so
        # the very first main-loop iteration cannot snap to a leftover value.
        print("Initializing Redis action_mimic_g1 to DEFAULT_MIMIC_OBS (sanitize stale).")
        if self.redis_client is not None:
            try:
                default_obs = np.asarray(DEFAULT_MIMIC_OBS["g1"], dtype=np.float32)
                self.redis_client.set(
                    "action_mimic_g1",
                    json.dumps(default_obs.tolist())
                )
            except Exception as e:
                print(f"[warn] failed to initialize Redis action_mimic_g1: {e}")

    def warmup(self, num_iter=30):
        """Fill proprio_history_buf with real values while PD-holding default pose.

        Runs for num_iter * control_dt seconds (0.6s at 50Hz). Does NOT execute
        the policy — robot simply holds default pose via PD, and the
        observation buffer is populated with realistic proprio values. This
        prevents the first real policy inference from seeing zero-initialized
        history (out-of-distribution).
        """
        print(f"Warmup: holding default pose for {num_iter} steps "
              f"({num_iter * self.control_dt:.2f}s) to fill history buffer.")
        default_obs_full = np.asarray(DEFAULT_MIMIC_OBS["g1"], dtype=np.float32)
        action_mimic, wrist_dof_pos = extract_mimic_obs_to_body_and_wrist(default_obs_full)

        # Note: no mid-warmup Select break. Warmup is short (~0.6s) and must
        # complete in full to guarantee history buffer is filled. Use Ctrl+C
        # to abort the process entirely if needed.
        for _ in range(num_iter):
            t_start = time.time()

            dof_pos, dof_vel, quat, ang_vel = self.env.get_robot_state()
            rpy = quatToEuler(quat)

            obs_dof_vel = dof_vel.copy()
            obs_dof_vel[self.ankle_idx] = 0.0

            obs_proprio = np.concatenate([
                ang_vel * self.ang_vel_scale,
                rpy[:2],
                (dof_pos - self.default_dof_pos) * self.dof_pos_scale,
                obs_dof_vel * self.dof_vel_scale,
                self.last_action,  # zeros during warmup
            ])

            obs_full = np.concatenate([action_mimic, obs_proprio])
            self.proprio_history_buf.append(obs_full)

            # Hold default pose via PD (no policy inference during warmup).
            target_dof_pos = self.default_dof_pos.copy()
            self.env.send_robot_action(
                target_dof_pos, 1.0, 1.0,
                left_wrist_roll=wrist_dof_pos[0],
                right_wrist_roll=wrist_dof_pos[1],
            )

            elapsed = time.time() - t_start
            if elapsed < self.control_dt:
                time.sleep(self.control_dt - elapsed)
        print("Warmup complete.")

    def run(self):
        """
        主循环：从 Redis 或本地构造 mimic_obs，获取机器人状态 -> 前向策略 -> 发送动作
        """
        # Clear any stale batch-done signal so we don't exit immediately on a
        # leftover flag from a previous batch (sim/batch deploy only).
        if self.auto_confirm and self.redis_client is not None:
            try:
                self.redis_client.set("batch_done_g1", "0")
            except Exception:
                pass
        self.reset_robot()
        self.warmup()
        print("Begin main policy loop. Press [Select] on remote to exit.")

        main_loop_step = 0

        # Live reference-stream diagnostics (consumer side): track when the
        # published mimic_obs actually changes, so the offline analysis can
        # recover the effective reference Hz, per-frame staleness, and timing
        # jitter the policy receives (vs the 50Hz control target). Cheap; no
        # effect on the control path.
        _prev_mimic = None
        _ref_seq = 0
        _last_change_mono = None   # time.perf_counter() of last reference change

        # 主循环
        try:
            while True:
                t_start = time.time()

                # Press the select key to exit
                if self.env.remote_controller.button[KeyMap.select] == 1:
                    print("Select pressed, exiting main loop.")
                    break

                # Auto-exit when the batch publisher signals completion (sim
                # batch deploy only): break cleanly so the finally block's
                # _dump_log() saves batch.npz without a manual Ctrl+C.
                if self.auto_confirm and self.redis_client is not None:
                    try:
                        if self.redis_client.get("batch_done_g1") == b"1":
                            print("batch_done signal received, exiting main loop.")
                            break
                    except Exception:
                        pass
                
                # get robot state
                dof_pos, dof_vel, quat, ang_vel = self.env.get_robot_state()
                
                rpy = quatToEuler(quat)

                obs_dof_vel = dof_vel.copy()
                obs_dof_vel[self.ankle_idx] = 0.0  # 根据你的机器人具体情况决定

                obs_proprio = np.concatenate([
                    ang_vel * self.ang_vel_scale,
                    rpy[:2],
                    (dof_pos - self.default_dof_pos) * self.dof_pos_scale,
                    obs_dof_vel * self.dof_vel_scale,
                    self.last_action
                ])
                
                # Send proprio to Redis (best-effort; don't crash on Redis issues).
                if self.redis_client is not None:
                    try:
                        proprio_json = json.dumps(obs_proprio.tolist())
                        self.redis_client.set("state_body_g1", proprio_json)
                    except Exception as e:
                        print(f"[warn] Redis write (state_body_g1) error: {e}")
                
                
                # Safe Redis read with DEFAULT fallback — no crash on
                # empty / malformed / unavailable Redis. Robot holds default
                # pose when high-level isn't publishing yet.
                default_obs = np.asarray(DEFAULT_MIMIC_OBS["g1"], dtype=np.float32)
                action_mimic_full = default_obs
                # Producer timing meta (live IMU deploy delay analysis). To keep
                # the reference and its meta consistent, read BOTH in one MGET
                # (--log_live only) so they come from the same Redis snapshot; the
                # meta embeds mimic_crc so a mismatched pair is detectable offline.
                # t_get is stamped right after the GET on the same host clock.
                _meta_seq = -1; _meta_t_capture = np.nan; _meta_t_pub = np.nan
                _meta_crc = -1; _recv_crc = -1
                _raw_yaw6 = [np.nan] * 6   # raw (pre-calib) sensor yaws from producer
                _gp_root_quat = [np.nan] * 4   # GP est root orient wxyz (pre-GMR)
                _gmr_root_quat = [np.nan] * 4  # GMR ref root orient wxyz (post-GMR)
                action_mimic_json = None
                if self.redis_client is not None:
                    try:
                        if self.log_live:
                            action_mimic_json, _mj = self.redis_client.mget(
                                "action_mimic_g1", "action_mimic_meta_g1")
                            _t_get = time.perf_counter()
                            if _mj is not None:
                                _m = json.loads(_mj)
                                _meta_seq = int(_m.get("seq", -1))
                                _meta_t_capture = float(_m.get("t_capture", np.nan))
                                _meta_t_pub = float(_m.get("t_pub", np.nan))
                                _meta_crc = int(_m.get("crc", -1))
                                _ry = _m.get("raw_yaw6")
                                if isinstance(_ry, list) and len(_ry) == 6:
                                    _raw_yaw6 = [float(v) for v in _ry]
                                _gq = _m.get("gp_root_quat")
                                if isinstance(_gq, list) and len(_gq) == 4:
                                    _gp_root_quat = [float(v) for v in _gq]
                                _mq = _m.get("gmr_root_quat")
                                if isinstance(_mq, list) and len(_mq) == 4:
                                    _gmr_root_quat = [float(v) for v in _mq]
                        else:
                            action_mimic_json = self.redis_client.get("action_mimic_g1")
                            _t_get = time.perf_counter()
                        if action_mimic_json is not None:
                            if self.log_live:
                                _bytes = (action_mimic_json.encode() if isinstance(action_mimic_json, str)
                                          else action_mimic_json)
                                _recv_crc = zlib.crc32(_bytes)   # == meta_crc -> pair valid
                            parsed = np.asarray(json.loads(action_mimic_json), dtype=np.float32)
                            if parsed.shape == default_obs.shape:
                                action_mimic_full = parsed
                            else:
                                print(f"[warn] action_mimic_g1 shape {parsed.shape} != "
                                      f"{default_obs.shape}; using default.")
                    except Exception as e:
                        _t_get = time.perf_counter()
                        print(f"[warn] Redis read error, using default mimic_obs: {e}")
                else:
                    _t_get = time.perf_counter()

                action_mimic, wrist_dof_pos = extract_mimic_obs_to_body_and_wrist(action_mimic_full)

                # Live ref-stream diagnostics: did the published reference VALUE
                # change this step (proxy for a new GP/GMR frame) or is it a stale
                # repeat? Gives the effective new-frame rate and the staleness the
                # policy eats. Uses a monotonic clock captured right at the Redis
                # read so intervals/age are NTP-step-proof and not biased by the
                # loop-top time.time(). (Caveat: value-change, not publish-count —
                # during a truly static pose it under-counts new frames.)
                _t_mono = time.perf_counter()
                if _prev_mimic is None or not np.array_equal(action_mimic_full, _prev_mimic):
                    _ref_changed = True
                    _ref_seq += 1
                    _last_change_mono = _t_mono
                    _prev_mimic = action_mimic_full.copy()
                else:
                    _ref_changed = False
                _ref_age = (_t_mono - _last_change_mono) if _last_change_mono is not None else 0.0

                obs_full = np.concatenate([action_mimic, obs_proprio])

                obs_hist = np.array(self.proprio_history_buf).flatten()
                obs_buf = np.concatenate([obs_full, obs_hist])
                self.proprio_history_buf.append(obs_full)

                obs_tensor = torch.from_numpy(obs_buf).float().unsqueeze(0).to(self.device)
                with torch.no_grad():
                    raw_action = self.policy(obs_tensor).cpu().numpy().squeeze()
                self.last_action = raw_action.copy()

                raw_action = np.clip(raw_action, -10.0, 10.0)

                # Policy ease-in: blend policy action amplitude AND wrist
                # deviation from 0 to 1 over the first `ease_in_steps` of
                # the main loop. Prevents a sudden jerk when the first
                # non-zero policy output is amplified by action_scale, and
                # when wrist targets from mimic_obs differ from default (0).
                if main_loop_step < self.ease_in_steps:
                    ease_alpha = (main_loop_step + 1) / self.ease_in_steps
                else:
                    ease_alpha = 1.0
                target_dof_pos = self.default_dof_pos + raw_action * self.action_scale * ease_alpha
                eased_left_wrist = wrist_dof_pos[0] * ease_alpha
                eased_right_wrist = wrist_dof_pos[1] * ease_alpha

                kp_scale = 1.0
                kd_scale = 1.0
                self.env.send_robot_action(target_dof_pos, kp_scale, kd_scale,
                                           left_wrist_roll=eased_left_wrist,
                                           right_wrist_roll=eased_right_wrist)

                # Tracking log: append one record per frame. By default (batch
                # deploy) only when server_high_level signals an active playback
                # session via Redis key "playback_active_g1" (filters idle frames
                # between Stop and the next Start). With --log_live (live IMU
                # deploy diagnostics) every step is logged regardless.
                if self.log_buffer is not None:
                    # In --log_live we log every step, so skip the per-step
                    # playback_active_g1 Redis GET (saves a round-trip in the
                    # 50Hz loop). In batch mode, gate on it as before.
                    playback_active = False
                    if not self.log_live and self.redis_client is not None:
                        try:
                            raw = self.redis_client.get("playback_active_g1")
                            playback_active = (raw is not None) and (raw == b"1")
                        except Exception:
                            playback_active = False
                    if self.log_splitter is not None:
                        self.log_buffer = self.log_splitter.update(
                            playback_active, self.log_buffer)
                    if playback_active or self.log_live:
                        try:
                            base_accel = np.asarray(
                                self.env.low_state.imu_state.accelerometer, dtype=np.float32)
                        except Exception:
                            base_accel = np.zeros(3, dtype=np.float32)
                        self.log_buffer.append({
                            't': t_start,
                            'main_loop_step': main_loop_step,
                            'ease_alpha': float(ease_alpha),
                            'mimic_obs_full': action_mimic_full.astype(np.float32).copy(),
                            'action_mimic_31': action_mimic.astype(np.float32).copy(),
                            'wrist_dof_pos': wrist_dof_pos.astype(np.float32).copy(),
                            'dof_pos': dof_pos.astype(np.float32).copy(),
                            'dof_vel': dof_vel.astype(np.float32).copy(),
                            'quat_wxyz': np.asarray(quat, dtype=np.float32).copy(),
                            'ang_vel': np.asarray(ang_vel, dtype=np.float32).copy(),
                            'rpy': rpy.astype(np.float32).copy(),
                            'raw_action': raw_action.astype(np.float32).copy(),
                            'target_dof_pos': target_dof_pos.astype(np.float32).copy(),
                            # live reference-stream diagnostics (consumer side)
                            'ref_changed': bool(_ref_changed),
                            'ref_seq': np.int64(_ref_seq),
                            'ref_age_consumer': np.float32(_ref_age),
                            'base_accel': base_accel.copy(),
                            'playback_active': bool(playback_active),
                            # producer timing meta (end-to-end latency analysis)
                            'meta_seq': np.int64(_meta_seq),
                            'meta_t_capture': np.float64(_meta_t_capture),
                            'meta_t_pub': np.float64(_meta_t_pub),
                            'meta_crc': np.int64(_meta_crc),   # producer's crc of its mimic
                            'recv_crc': np.int64(_recv_crc),   # consumer's crc of received mimic; ==meta_crc => pair valid
                            'raw_yaw6': np.asarray(_raw_yaw6, dtype=np.float32),  # raw sensor yaws [L_Arm,R_Arm,L_Leg,R_Leg,Head,Pelvis]
                            'gp_root_quat': np.asarray(_gp_root_quat, dtype=np.float32),    # GP est root orient wxyz (pre-GMR)
                            'gmr_root_quat': np.asarray(_gmr_root_quat, dtype=np.float32),  # GMR ref root orient wxyz (post-GMR)
                            't_get': np.float64(_t_get),
                        })

                main_loop_step += 1

                elapsed = time.time() - t_start
                if elapsed < self.control_dt:
                    time.sleep(self.control_dt - elapsed)
        except Exception as e:
            print(f"Error in main loop: {e}")
        finally:
            # Dump tracking log BEFORE zero_torque_state(): in real mode the
            # latter blocks waiting for the START button, so saving after it
            # risks losing the log entirely if the operator aborts.
            # Guard the dump so a save failure can never skip the safety stop.
            try:
                self._dump_log()
            except Exception as e:
                print(f"[log] failed to dump tracking log: {e}")
            self.env.zero_torque_state(auto_confirm=self.auto_confirm)


# Mode presets: (domain_id, network_interface)
# - sim:  unitree_mujoco.py (DOMAIN_ID=1, INTERFACE="lo")
# - real: Unitree G1 robot on enp6s0 (domain 0 per Unitree convention)
MODE_PRESETS = {
    "sim":  {"domain_id": 1, "net": "lo"},
    "real": {"domain_id": 0, "net": "enp6s0"},
}


def main_low_level_real(args):
    preset = MODE_PRESETS[args.mode]
    # Sim auto-confirms the reset_robot safety checkpoints (no remote emulator
    # in unitree_mujoco). Real keeps the operator-in-the-loop gating.
    auto_confirm = (args.mode == "sim")
    print(f"[mode={args.mode}] domain_id={preset['domain_id']}, "
          f"net={preset['net']}, auto_confirm={auto_confirm}")
    if args.log_live and not args.log_path:
        print("[warn] --log_live has no effect without --log_path; no log will be "
              "saved. Pass --log_path logs/live.npz to capture the diagnostics.")
    if args.log_split and (not args.log_path or args.log_live):
        raise SystemExit("--log_split needs --log_path DIR and cannot be combined "
                         "with --log_live (sessions are cut on playback_active_g1).")
    controller = RealTimePolicyControllerReal(
        policy_path=args.policy_path,
        config_path=args.config_path,
        device=args.device,
        net=preset["net"],
        domain_id=preset["domain_id"],
        auto_confirm=auto_confirm,
        log_path=args.log_path,
        log_live=args.log_live,
        log_split=args.log_split,
    )
    controller.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_path",  help="Path to the policy",
                        default="../assets/twist_general_motion_tracker.pt"
                        )

    HERE = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--config_path", type=str, default=os.path.join(HERE, "robot_control/configs/g1.yaml"),
                        help="Robot config file path.")
    parser.add_argument("--device", type=str, default='cuda',
                        help="Device for inference: cpu or cuda.")
    parser.add_argument("--mode", type=str, default="sim",
                        choices=list(MODE_PRESETS.keys()),
                        help="Deployment target: 'sim' (unitree_mujoco, domain 1, lo) "
                             "or 'real' (Unitree G1 robot, domain 0, enp6s0).")
    parser.add_argument("--log_path", type=str, default=None,
                        help="If set, save per-frame tracking log (reference + actual) "
                             "to this .npz on exit, e.g. logs/tracking.npz.")
    parser.add_argument("--log_live", action="store_true",
                        help="Log EVERY main-loop step (live IMU deploy diagnostics: "
                             "reference rate / staleness / timing-jitter), not only "
                             "during batch playback. Requires --log_path.")
    parser.add_argument("--log_split", action="store_true",
                        help="Treat --log_path as a DIRECTORY and write one npz per "
                             "high-level playback session (Start->Stop), named "
                             "<idx>_<clip>.npz, so a replay batch needs no server restarts.")


    args = parser.parse_args()

    main_low_level_real(args)
