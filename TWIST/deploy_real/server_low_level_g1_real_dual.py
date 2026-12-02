#!/usr/bin/env python3
# server_low_level_g1_real_dual.py
#
# Real-robot low-level server for DUAL-trained (32-ch mimic obs) students in
# TWIST/assets/dual_students/. Copy of server_low_level_g1_real_b1heading.py
# with the B1 injection block replaced by the DUAL injection from
# server_low_level_g1_sim_dual_gate0.py:
#   - mimic_obs[3] = frame-aligned abs yaw = wrap(heading_err + robot_yaw)
#   - extra 32nd channel = latched heading_err = wrap(ref_yaw - robot_yaw - offset)
# The err channel lives INSIDE each 106-wide history frame (offset 31 + 106*k),
# total policy input 1166. Session lifecycle (offset re-latch on sustained stop,
# stale-ref timeout, fail-safe to err=0) is kept from the b1 real server.

import argparse
import time
import json
import zlib
import numpy as np
import torch
import redis
from collections import deque
from robot_control.common.remote_controller import KeyMap

from robot_control.g1_wrapper import G1RealWorldEnv
from robot_control.config import Config
import os
from data_utils.rot_utils import quatToEuler
from heading_corrector import wrap_to_pi
from data_utils.params import DEFAULT_MIMIC_OBS
from session_log_writer import SessionLogSplitter, save_frames

# --ref_stride_gain: L/R hip_pitch, knee in the 31-D policy mimic_obs (dof block starts at 8).
STRIDE_IDX = [8, 11, 14, 17]
STRIDE_EMA_ALPHA = 0.03  # per 50 Hz step -> ~0.66 s running mean (same as sim2sim test)


def _yaw_from_quat_wxyz(q):
    """Yaw (rad) from a wxyz quaternion (Unitree IMU convention)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def extract_mimic_obs_to_body_and_wrist(mimic_obs):
    total_degrees = 33
    wrist_ids = [27, 32]
    other_ids = [f for f in range(total_degrees) if f not in wrist_ids]
    policy_target = mimic_obs[other_ids]
    wrist_dof_pos = mimic_obs[wrist_ids]

    return policy_target, wrist_dof_pos


class RealTimePolicyControllerReal(object):
    """
    Real-robot low-level controller for dual (32-ch) students.
    Structure follows server_low_level_g1_real.py / _b1heading.py.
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
                 log_split=False,
                 dual_heading=False,
                 dual_lpf_hz=0.0,
                 heading_force_active=False,
                 ref_vel_gain=1.0,
                 ref_vel_cap=0.8,
                 ref_vy_gain=1.0,
                 ref_stride_gain=1.0):
        self.redis_client = None
        # Stride boost: amplify L/R hip_pitch + knee swing about a causal EMA (~0.7 s)
        # so the mean posture is kept and only the step amplitude grows. 1.0 = off.
        self.ref_stride_gain = float(ref_stride_gain)
        self._stride_lp = None
        # Reference root-velocity boost (mimic_obs[4:6] = body vx, vy): small/slow
        # human steps (~0.25 m/s) make dual students step in place; scaling the
        # velocity command (legs untouched) restores travel in sim2sim. 1.0 = off.
        self.ref_vel_gain = float(ref_vel_gain)
        self.ref_vel_cap = float(ref_vel_cap)
        # vy has its own gain, off (1.0) by default: --ref_vel_gain boosts forward vx only.
        self.ref_vel_gains = np.array([self.ref_vel_gain, float(ref_vy_gain)])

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

        self.num_actions = 23
        self.default_dof_pos = np.concatenate([self.config.default_angles,
                                               self.config.arm_waist_target], axis=0)
        self.ang_vel_scale = 0.25
        self.dof_vel_scale = 0.05
        self.dof_pos_scale = 1.0

        self.ankle_idx = [4, 5, 10, 11]

        # --- DUAL: mimic_obs[3] = frame-aligned abs yaw, 32nd channel = heading_err ---
        # Dual students were trained with a 32-ch mimic obs where the yaw slot holds
        # abs yaw reconstructed as wrap(heading_err + robot_yaw) and channel 31 holds
        # heading_err = wrap(ref_yaw - robot_yaw). Deploy computes the SAME quantities,
        # latching the constant GMR<->IMU frame offset at session start so heading_err
        # starts at ~0 (as at training reset). The invariant obs[3] - robot_yaw =
        # heading_err is maintained on EVERY frame (default/stale frames use err=0 /
        # last-held err), so the policy never sees the raw GMR-frame ref yaw.
        self.dual_heading = dual_heading
        self.heading_force_active = heading_force_active  # bypass playback gate (headless test)
        self._dual_offset = None                          # GMR<->IMU frame offset, re-latched per teleop session
        self._dual_prev_active = False
        self._dual_inactive_count = 0
        self._dual_stop_debounce = 50                     # inactive frames (1.0s @50Hz) before a session counts as stopped
        self._dual_stale_count = 0                        # consecutive DEFAULT/absent-ref frames since last real ref
        self._dual_ref_timeout = 25                       # after this many stale frames (0.5s) fail-safe heading_err->0
        self._dual_on = False
        self._dual_e = 0.0
        self._dual_e_last = 0.0                           # last VALID heading_err, held briefly over stale/NaN frames
        self._dual_abs_yaw = 0.0
        self._dual_robot_yaw_last = 0.0                   # hold over invalid-quat frames so obs[3] can't go NaN
        # Low-pass on heading_err fed to the policy (0 = off = raw, matching the
        # training distribution). Same wrap-aware EMA as the sim dual server.
        self.dual_lpf_hz = float(dual_lpf_hz)
        self._dual_lpf_alpha = (1.0 - np.exp(-2.0 * np.pi * self.dual_lpf_hz * 0.02)
                                if self.dual_lpf_hz > 0.0 else 1.0)
        self._dual_e_filt = 0.0
        if self.dual_heading:
            print("[DUAL] mimic_obs[3] = aligned abs yaw, ch32 = latched heading_err. "
                  "Use ONLY with a dual-trained (32-ch, 1166-input) policy.")
        else:
            print("[DUAL][WARNING] --dual_heading NOT set: running in plain 31-ch mode. "
                  "A dual (32-ch, 1166-input) policy will fail/misbehave — pass --dual_heading for dual students.")

        # Dual policies expect a 32-ch mimic obs per frame (single-frame size 106,
        # obs_buf 11*106 = 1166); without the flag this file behaves like the plain
        # real server (31-ch, 1155).
        self.n_mimic_obs = (8 + self.num_actions) + (1 if self.dual_heading else 0)
        self.n_proprio = self.n_mimic_obs + 3 + 2 + 3*self.num_actions
        self.history_len = 10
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
        # diagnostics) instead of only during batch playback.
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
        action_mimic_default, wrist_dof_pos = extract_mimic_obs_to_body_and_wrist(default_obs_full)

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

            action_mimic = action_mimic_default.copy()
            if self.dual_heading:
                # Keep the training invariant obs[3] - robot_yaw = heading_err (= 0
                # pre-session) even in warmup history: yaw slot = current robot yaw,
                # err channel = 0. DEFAULT's yaw (0) would break it by the IMU yaw.
                _q = np.asarray(quat, dtype=np.float64)
                q_norm = float(np.linalg.norm(_q))
                if np.isfinite(q_norm) and q_norm > 1e-6:
                    self._dual_robot_yaw_last = _yaw_from_quat_wxyz(_q / q_norm)
                action_mimic[3] = self._dual_robot_yaw_last
                obs_full = np.concatenate([action_mimic,
                                           np.zeros(1, dtype=np.float32),
                                           obs_proprio])
            else:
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
        Main loop: read mimic_obs from Redis, get robot state -> policy -> send action.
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
        self._dual_offset = None
        self._dual_prev_active = False
        self._dual_inactive_count = 0
        self._dual_stale_count = 0
        self._dual_e_last = 0.0
        self._dual_e_filt = 0.0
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
                obs_dof_vel[self.ankle_idx] = 0.0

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
                if np.any(self.ref_vel_gains != 1.0):
                    action_mimic[4:6] = np.clip(action_mimic[4:6] * self.ref_vel_gains,
                                                -self.ref_vel_cap, self.ref_vel_cap)
                if self.ref_stride_gain != 1.0:
                    legs = action_mimic[STRIDE_IDX]
                    if self._stride_lp is None:
                        self._stride_lp = legs.copy()
                    self._stride_lp += STRIDE_EMA_ALPHA * (legs - self._stride_lp)
                    action_mimic[STRIDE_IDX] = self._stride_lp + self.ref_stride_gain * (legs - self._stride_lp)

                # --- DUAL: idx 3 = aligned abs yaw, extra 32nd channel = heading_err ---
                # action_mimic (31D) head = [height(0), roll(1), pitch(2), yaw(3), ...].
                # Training built the yaw slot as wrap(heading_err + robot_yaw), so the
                # invariant obs[3] - robot_yaw = heading_err must hold at deploy too;
                # feeding the raw GMR-frame ref yaw would break it by the frame offset.
                # Session lifecycle (offset re-latch after a sustained stop, stale-ref
                # timeout, fail-safe err->0) mirrors the b1heading real server.
                dual_err_ch = None
                self._dual_on = False
                if self.dual_heading:
                    # Normalize the IMU quaternion before extracting yaw: the yaw formula
                    # is not scale-invariant, so a non-unit quat would bias the angle.
                    _q = np.asarray(quat, dtype=np.float64)
                    q_norm = float(np.linalg.norm(_q))
                    quat_ok = np.isfinite(q_norm) and q_norm > 1e-6
                    robot_yaw = _yaw_from_quat_wxyz(_q / q_norm) if quat_ok else np.nan
                    # True reference absolute yaw (GMR frame), captured BEFORE the
                    # overwrite below (idx 3 gets the frame-ALIGNED yaw).
                    ref_yaw = float(action_mimic[3])

                    # Freshness signal := the reference is a REAL motion frame, not the
                    # DEFAULT that the producer's default/interp/stop writes and our own
                    # reset push (and the Redis-empty fallback) leave in action_mimic_g1.
                    ref_is_default = (action_mimic_json is None) or bool(
                        np.allclose(action_mimic_full, default_obs, rtol=0.0, atol=1e-4))

                    hc_active = self.heading_force_active
                    if not hc_active and self.redis_client is not None:
                        try:
                            _raw = self.redis_client.get("playback_active_g1")
                            hc_active = (_raw is not None) and (_raw == b"1")
                        except Exception:
                            hc_active = self._dual_prev_active
                    # Re-latch the frame offset only after a SUSTAINED stop
                    # (>_dual_stop_debounce frames = 1.0s), so a brief active-key flicker
                    # (transient None/b"0" or a ~0.5s network hiccup) can't silently
                    # re-zero heading mid-teleop and throw away accumulated correction.
                    if hc_active:
                        if self._dual_inactive_count > self._dual_stop_debounce:
                            self._dual_offset = None          # new session -> re-calibrate
                            self._dual_e_last = 0.0
                            self._dual_e_filt = 0.0
                            self._dual_stale_count = 0
                        self._dual_inactive_count = 0
                    else:
                        self._dual_inactive_count += 1
                    self._dual_prev_active = hc_active

                    # Usable this frame := finite IMU yaw AND a finite, REAL (non-DEFAULT)
                    # reference payload. `ref_finite` guards the whole 33D vector so a NaN
                    # in any channel is never latched/tracked against.
                    ref_finite = bool(np.all(np.isfinite(action_mimic_full)))
                    usable = (quat_ok and np.isfinite(robot_yaw) and np.isfinite(ref_yaw)
                              and ref_finite and not ref_is_default)

                    if self._dual_offset is None:
                        # Session-start calibration (operator-facing == robot-facing):
                        # latch heading-zero on the FIRST usable (real, finite) reference
                        # while playback is active. Until then command err=0 (aligned ->
                        # no turn) -- fail-closed.
                        if usable and hc_active:
                            self._dual_offset = wrap_to_pi(ref_yaw - robot_yaw)
                            self._dual_e_last = 0.0
                            self._dual_e_filt = 0.0
                            self._dual_stale_count = 0
                            print(f"[DUAL calib] heading-zero set: offset="
                                  f"{np.rad2deg(self._dual_offset):.1f} deg "
                                  f"(ref={np.rad2deg(ref_yaw):.1f}, "
                                  f"robot={np.rad2deg(robot_yaw):.1f})")
                        heading_err = 0.0
                    elif usable:
                        heading_err_raw = wrap_to_pi(ref_yaw - robot_yaw - self._dual_offset)
                        # Wrap-aware EMA: increment toward the raw err so a +-pi
                        # crossing cannot blend to a bogus mid value; the state is
                        # re-wrapped so the err channel can never leave the trained
                        # [-pi, pi] range.
                        self._dual_e_filt = wrap_to_pi(
                            self._dual_e_filt + self._dual_lpf_alpha * wrap_to_pi(
                                heading_err_raw - self._dual_e_filt))
                        heading_err = self._dual_e_filt
                        self._dual_e_last = heading_err
                        self._dual_stale_count = 0
                    else:
                        # No usable command this frame (invalid IMU/payload OR
                        # DEFAULT/absent ref): hold the last valid err briefly, then
                        # fail-safe to 0 AND clear it, so neither a stalled/crashed
                        # producer nor a later invalid frame can hold or resurrect a
                        # turn command indefinitely.
                        self._dual_stale_count += 1
                        if self._dual_stale_count > self._dual_ref_timeout:
                            heading_err = 0.0
                            self._dual_e_last = 0.0
                            self._dual_e_filt = 0.0
                        else:
                            heading_err = self._dual_e_last

                    # obs[3] must ALWAYS be wrap(err + robot_yaw); hold the last valid
                    # robot yaw over an invalid-quat frame so it can't go NaN.
                    if quat_ok:
                        self._dual_robot_yaw_last = robot_yaw
                    else:
                        robot_yaw = self._dual_robot_yaw_last
                    abs_yaw = wrap_to_pi(heading_err + robot_yaw)
                    action_mimic[3] = abs_yaw
                    dual_err_ch = np.array([heading_err], dtype=np.float32)
                    self._dual_on = True
                    self._dual_e = heading_err
                    self._dual_abs_yaw = abs_yaw
                    self._dual_ref_yaw = ref_yaw
                    self._dual_robot_yaw = robot_yaw
                else:
                    self._dual_e = 0.0
                    self._dual_abs_yaw = 0.0
                    self._dual_ref_yaw = 0.0
                    self._dual_robot_yaw = 0.0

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

                # Per-frame obs: [mimic(31), err(1) if dual, proprio(74)] — the err
                # channel repeats inside every history frame (offset 31 + 106*k).
                if dual_err_ch is not None:
                    obs_full = np.concatenate([action_mimic, dual_err_ch, obs_proprio])
                else:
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
                            # DUAL heading obs (mirrors the sim dual server's _dual_log)
                            'dual_on': bool(self._dual_on),
                            'dual_heading_err': np.float32(self._dual_e),
                            'dual_abs_yaw': np.float32(self._dual_abs_yaw),
                            'dual_ref_yaw': np.float32(self._dual_ref_yaw),
                            'dual_robot_yaw': np.float32(self._dual_robot_yaw),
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
        dual_heading=args.dual_heading,
        dual_lpf_hz=args.dual_lpf_hz,
        heading_force_active=args.heading_force_active,
        ref_vel_gain=args.ref_vel_gain,
        ref_vel_cap=args.ref_vel_cap,
        ref_vy_gain=args.ref_vy_gain,
        ref_stride_gain=args.ref_stride_gain,
    )
    controller.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_path",  help="Path to the policy",
                        default="../assets/dual_students/dual_paired_v2_lowmu_stu-30000-jit.pt"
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
    parser.add_argument("--dual_heading", action="store_true",
                        help="mimic_obs[3] = frame-aligned abs yaw + 32nd channel = latched heading_err; "
                             "REQUIRED for dual-trained (32-ch, 1166-input) policies, WRONG for 31-ch policies.")
    parser.add_argument("--dual_lpf_hz", type=float, default=0.0,
                        help="Low-pass cutoff [Hz] on heading_err fed to the policy (0 = off = raw, "
                             "matching the training distribution).")
    parser.add_argument("--heading_force_active", action="store_true",
                        help="Bypass the playback_active gate for the DUAL offset latch (headless testing).")
    parser.add_argument("--ref_vel_gain", type=float, default=1.0,
                        help="Multiply reference body vx (mimic_obs[4]) before the policy "
                             "(1.0 = off). ~2 helps small/slow steps actually travel.")
    parser.add_argument("--ref_vel_cap", type=float, default=0.8,
                        help="|vx|,|vy| clamp [m/s] applied after --ref_vel_gain.")
    parser.add_argument("--ref_vy_gain", type=float, default=1.0,
                        help="Separate gain for lateral vy (mimic_obs[5]); 1.0 = off (default).")
    parser.add_argument("--ref_stride_gain", type=float, default=1.0,
                        help="Amplify reference hip_pitch/knee swing about a ~0.7 s running mean "
                             "(1.0 = off). 1.3-1.5 lengthens small steps.")

    args = parser.parse_args()

    main_low_level_real(args)
