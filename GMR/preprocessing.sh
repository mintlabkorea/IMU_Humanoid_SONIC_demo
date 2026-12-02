#!/bin/bash
set -euo pipefail

# ==== 기본 설정 ====
BASE_SRC="/home/mint/IMU_Humanoid/GMR/datasets/AMASS"
BASE_TGT="/home/mint/IMU_Humanoid/GMR/processed_datasets/AMASS"
ROBOT="unitree_g1"

# ==== 여기에서 돌리고 싶은 폴더만 골라 적기 ====
# 예시: AMASS/ACCAD, AMASS/BioMotionLab_NTroje, AMASS/CMU 만 돌리고 싶다면:
SPLITS=(
  "CMU"
  "CNRS"
  "DFaust"
  "EyesJapanDataset"
  "GRAB"
  "HDM05"
  "HumanEva"
  "KIT"
  "MoSh"
  "PosePrior"
  "SFU"
  "SOMA"
  "SSM"
  "TCDHands"
  "TotalCapture"
  "Transitions"
  "WEIZMANN"
)

# ==== 루프 시작 ====
for SPLIT_NAME in "${SPLITS[@]}"; do
  SRC_DIR="${BASE_SRC}/${SPLIT_NAME}"
  TGT_DIR="${BASE_TGT}/${SPLIT_NAME}"

  echo "========================================"
  echo " Processing AMASS / ${SPLIT_NAME} for ${ROBOT}"
  echo "  SRC: ${SRC_DIR}"
  echo "  TGT: ${TGT_DIR}"
  echo "========================================"

  # 소스 폴더가 실제로 있는지 체크 (없으면 건너뜀)
  if [ ! -d "${SRC_DIR}" ]; then
    echo "⚠️  Warning: SRC folder does not exist, skipping: ${SRC_DIR}"
    continue
  fi

  python scripts/smplx_to_robot_dataset.py \
    --src_folder "${SRC_DIR}" \
    --tgt_folder "${TGT_DIR}" \
    --robot "${ROBOT}"
done

echo "✅ Selected AMASS splits processed successfully."

