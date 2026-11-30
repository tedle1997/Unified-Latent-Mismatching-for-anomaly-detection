#!/usr/bin/env bash
# Download official VisA_20220922.tar, convert to MVTec-style 1cls layout at data/visa/1cls,
# and verify compatibility with flow_mismatching.data.{TrainDataset,TestDataset}.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${REPO_DIR}/.." && pwd)}"
export PROJECT_DIR
[ -f "${PROJECT_DIR}/env.sh" ] && source "${PROJECT_DIR}/env.sh"
export PYTHONUNBUFFERED=1

RAW_DIR="${PROJECT_DIR}/data/visa_raw"
VISA_DIR="${PROJECT_DIR}/data/visa"
TAR_PATH="${RAW_DIR}/VisA_20220922.tar"
TAR_URL="https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
EXPECTED_BYTES=1929840640

mkdir -p "${RAW_DIR}" "${VISA_DIR}"

echo "[$(date)] === [VisA] 1/4 Downloading VisA_20220922.tar (resumable) ==="
curl -fL -C - --retry 5 --retry-delay 5 -o "${TAR_PATH}" "${TAR_URL}"

ACTUAL_BYTES=$(stat -c%s "${TAR_PATH}")
if [ "${ACTUAL_BYTES}" -ne "${EXPECTED_BYTES}" ]; then
  echo "ERROR: Expected ${EXPECTED_BYTES} bytes, got ${ACTUAL_BYTES} bytes."
  exit 1
fi
echo "[$(date)] Download verified (${ACTUAL_BYTES} bytes)."

if [ ! -f "${RAW_DIR}/prepare_data.py" ]; then
  curl -fsSL -o "${RAW_DIR}/prepare_data.py" \
    "https://raw.githubusercontent.com/amazon-science/spot-diff/main/utils/prepare_data.py"
fi
if [ ! -f "${RAW_DIR}/1cls.csv" ]; then
  curl -fsSL -o "${RAW_DIR}/1cls.csv" \
    "https://raw.githubusercontent.com/amazon-science/spot-diff/main/split_csv/1cls.csv"
fi

echo "[$(date)] === [VisA] 2/4 Extracting tar archive ==="
EXTRACT_DIR="${RAW_DIR}/extracted"
mkdir -p "${EXTRACT_DIR}"
tar -xf "${TAR_PATH}" -C "${EXTRACT_DIR}"

CANDLE_DIR="$(find "${EXTRACT_DIR}" -maxdepth 3 -type d -name candle | head -n 1)"
if [ -z "${CANDLE_DIR}" ]; then
  echo "ERROR: Could not locate 'candle' class directory inside ${EXTRACT_DIR}"
  exit 1
fi
SRC_DATA_DIR="$(dirname "${CANDLE_DIR}")"
echo "[$(date)] Extracted VisA root: ${SRC_DATA_DIR}"

echo "[$(date)] === [VisA] 3/4 Converting to 1cls MVTec layout at ${VISA_DIR}/1cls ==="
python "${RAW_DIR}/prepare_data.py" \
  --split-type 1cls \
  --data-folder "${SRC_DATA_DIR}" \
  --save-folder "${VISA_DIR}" \
  --split-file "${RAW_DIR}/1cls.csv"

echo "[$(date)] === [VisA] 4/4 Verifying dataset with flow_mismatching.data ==="
cd "${REPO_DIR}"
python - <<'EOF'
import os
from flow_mismatching.data import NORM_STATS, discover_classes, TrainDataset, TestDataset

root = os.path.join(os.environ.get("PROJECT_DIR", ".."), "data", "visa", "1cls")
mean, std = NORM_STATS["visa"]
classes = discover_classes(root, "train")
assert len(classes) == 12, f"Expected 12 VisA classes, got {len(classes)}: {classes}"
train_ds = TrainDataset(root, classes, img_size=128, mean=mean, std=std)
total_test = 0
total_anom = 0
for c in classes:
    td = TestDataset(root, c, img_size=128, mean=mean, std=std)
    n_anom = sum(1 for item in td.items if item[2] == 1)
    total_test += len(td)
    total_anom += n_anom
    # Spot-check loading first good and first anomalous sample + binary mask
    img, mask, label, name = td[0]
    assert img.shape == (3, 128, 128)
    for idx, item in enumerate(td.items):
        if item[2] == 1:
            img_a, mask_a, label_a, name_a = td[idx]
            assert mask_a.shape == (1, 128, 128)
            assert mask_a.max().item() == 1.0, f"Empty mask for {c}/{name_a}"
            break
print(f"VERIFIED VisA 1cls: {len(classes)} classes, {len(train_ds)} train images, {total_test} test images ({total_anom} anomalous).")
EOF

echo "[$(date)] Cleaning up raw archive directory ${RAW_DIR}..."
rm -rf "${RAW_DIR}"
echo "[$(date)] === VisA PREPARATION COMPLETE (${VISA_DIR}/1cls) ==="
