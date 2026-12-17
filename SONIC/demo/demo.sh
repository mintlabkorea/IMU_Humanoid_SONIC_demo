#!/bin/bash
# One-click G1 demo with SONIC. Operator manual: SONIC/demo/manual.html
#   high : server_high_level_globalpose_sonic.py   (Awinda -> GlobalPose -> SMPL -> ZMQ)
#   low  : g1_deploy_onnx_ref on the robot LAN      (SMPL -> SONIC policy -> G1)
#   sim  : MuJoCo, for rehearsing without the robot
#
# Usage:  ./demo.sh                        # robot demo: opens low + high
#         ./demo.sh rehearse               # same thing on MuJoCo: opens sim + low-sim + high
#         ./demo.sh high|low|low-sim|sim   # run one role in the current terminal
set -u
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
SONIC="$(dirname "$HERE")"
REPO="$(dirname "$SONIC")/GR00T-WholeBodyControl"
SIM_PY="$REPO/.venv_sim/bin/python"
POLICY=policy/release
# Per-PC settings; override from the environment.
G1_IFACE="${G1_IFACE:-enp6s0}"                 # wired port the robot is on
G1_NM_PROFILE="${G1_NM_PROFILE:-unitree g1}"   # NetworkManager profile with a 192.168.123.x address
CONDA_BASE="${CONDA_BASE:-$HOME/anaconda3}"
G1_SUBNET=192.168.123.

say () { echo "[demo] $*"; }
pause_close () { read -rp "[demo] Enter를 누르면 창이 닫힙니다."; }
die () { echo; say "중단: $*"; pause_close; exit 1; }

open_window () {  # title, role
  # bash -i so ~/.bashrc is sourced, same as a hand-opened terminal.
  gnome-terminal --title="$1" -- bash -ic "$(printf '%q' "$HERE/demo.sh") $2"
}

# The deploy binary picks the robot port by NAME and then uses its FIRST address. If the lab
# address comes first, ping to the robot works but no robot state ever arrives.
first_addr () { ip -4 -o addr show dev "$G1_IFACE" 2>/dev/null | awk 'NR==1 {split($4, a, "/"); print a[1]}'; }
on_robot_lan () { [[ "$(first_addr)" == "$G1_SUBNET"* ]]; }

require_robot_lan () {
  on_robot_lan && return
  local addr; addr=$(first_addr)
  say "$G1_IFACE 의 첫 번째 주소가 '${addr:-없음}' 입니다. 로봇망(${G1_SUBNET}x)이어야 합니다."
  say "'$G1_NM_PROFILE' 프로필로 바꾸면 이 PC의 유선 인터넷이 끊깁니다."
  local ans; read -rp "[demo] 지금 바꿀까요? [y/n] " ans
  [[ "$ans" == [yY] ]] || die "로봇망으로 바꾸지 않았습니다."
  nmcli con up "$G1_NM_PROFILE" ifname "$G1_IFACE" || die "프로필 전환 실패. 랜선이 로봇에 꽂혀 있는지 확인하세요."
  on_robot_lan || die "전환했지만 첫 번째 주소가 여전히 '$(first_addr)' 입니다."
}

# Two controllers must never command one robot.
require_no_other_controller () {
  # Anchored to the program itself, so an editor or shell that merely mentions the name is not a hit.
  local other; other=$(pgrep -af '^[^ ]*python[0-9.]* (-[^ ]+ )*([^ ]*/)?(server_low_level_g1|tactile_arm_sweep)|^[^ ]*release/g1_deploy_onnx_ref ' | cut -c1-120)
  [ -z "$other" ] || die "로봇을 움직이는 다른 프로그램이 켜져 있습니다. 먼저 종료하세요:
$other"
}

confirm_robot_ready () {
  echo
  say "다음 단계에서 로봇의 힘이 잠깐 빠진 뒤, 3초 동안 스스로 기본 자세로 움직입니다."
  say "  1. 로봇이 갠트리에 매달려 있고 발이 바닥에 살짝 닿아 있다"
  say "  2. 로봇 주변에 사람과 물건이 없다"
  say "  3. 정지 키(영문 o)를 누를 사람이 이 창 앞에 있다"
  local ans; read -rp "[demo] 모두 맞으면 영문으로 y 를 누르고 Enter: " ans
  [[ "$ans" == [yY] ]] || die "'$ans' 이(가) 입력되어 시작하지 않았습니다. 한글 입력 상태라면 한/영 키를 누르고 다시 실행하세요."
}

run_deploy () {  # interface, extra deploy args...
  local iface=$1; shift
  cd "$REPO/gear_sonic_deploy" || die "SONIC 폴더가 없습니다: $REPO"
  echo
  say "키 (영문 입력 상태):  ]  정책 시작   Enter  따라하기 켜기/끄기   i  정면 다시 맞추기"
  say "정지:  o   (숫자 0, Ctrl+C, 창 닫기도 같은 정지로 처리됩니다)"
  echo
  /usr/bin/python3 "$HERE/deploy_keys.py" ./target/release/g1_deploy_onnx_ref "$iface" \
    "$POLICY/model_decoder.onnx" reference/example/ \
    --obs-config "$POLICY/observation_config.yaml" \
    --encoder-file "$POLICY/model_encoder.onnx" \
    --planner-file planner/target_vel/V2/planner_sonic.onnx \
    --input-type zmq --output-type zmq "$@"
}

if [ $# -eq 0 ]; then
  open_window "G1 데모 - 로봇 (SONIC)" low && open_window "G1 데모 - IMU (GlobalPose)" high
  exit $?
fi

role=$1
case "$role" in
  rehearse)
    open_window "리허설 - MuJoCo" sim && open_window "리허설 - 로봇 (SONIC)" low-sim &&
      open_window "리허설 - IMU (GlobalPose)" high
    exit $? ;;
  high|low|low-sim|sim) ;;
  *) echo "usage: $0 [rehearse|high|low|low-sim|sim]"; exit 2 ;;
esac

# One instance per role; low and low-sim share ports, so they share a lock.
exec 9>"/tmp/g1_sonic_demo_${role%-sim}.lock"
flock -n 9 || die "같은 창이 이미 열려 있습니다 ($role)."

case "$role" in
  high)
    source "$CONDA_BASE/etc/profile.d/conda.sh" || die "conda 를 찾지 못했습니다: $CONDA_BASE"
    conda activate awinda_total || die "conda 환경 awinda_total 을 켜지 못했습니다."
    python "$SONIC/live/server_high_level_globalpose_sonic.py"
    rc=$? ;;
  sim)
    source "$SONIC/local_env.sh"
    cd "$REPO" || die "SONIC 폴더가 없습니다: $REPO"
    "$SIM_PY" gear_sonic/scripts/run_sim_loop.py
    rc=$? ;;
  low-sim)
    source "$SONIC/local_env.sh"
    run_deploy lo --disable-crc-check
    rc=$? ;;
  low)
    require_no_other_controller
    require_robot_lan
    source "$SONIC/local_env.sh"
    say "로봇 상태 점검 중 (읽기 전용)..."
    "$SIM_PY" "$SONIC/verify/preflight_real.py" --interface "$G1_IFACE" ||
      die "사전 점검 실패. 로봇 전원과 랜선을 확인하세요."
    confirm_robot_ready
    run_deploy "$G1_IFACE"
    rc=$? ;;
esac

echo
say "$role 종료 (코드 $rc)"
pause_close
exit "$rc"
