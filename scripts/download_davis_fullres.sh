#!/bin/bash
# Download DAVIS full-resolution JPEG frames.
#
# Usage:
#   bash scripts/download_davis_fullres.sh [DATA_DIR]          # DAVIS 2017 Full-Resolution (~2.8 GB)
#   bash scripts/download_davis_fullres.sh [DATA_DIR] --2016   # DAVIS 2016 1080p (~1.8 GB)
#
# Default DATA_DIR: ./data/DAVIS

set -euo pipefail

MODE="2017"
# NOTE (new users): Default download root for DAVIS (pass a custom directory as $1).
ROOT="./data/DAVIS"
for arg in "$@"; do
    if [ "${arg}" = "--2016" ]; then
        MODE="2016"
    else
        ROOT="${arg}"
    fi
done

ROOT="$(mkdir -p "${ROOT}" && cd "${ROOT}" && pwd)"
DL="${ROOT}/_downloads"
mkdir -p "${DL}"
cd "${DL}"

if [ "${MODE}" = "2016" ]; then
    ZIP="DAVIS-data.zip"
    URL="https://cgl.ethz.ch/Downloads/Data/Davis/${ZIP}"
    TARGET_SUBDIR="1080p"
    echo "=== DAVIS 2016 (1080p, 50 sequences) ==="
else
    ZIP="DAVIS-2017-trainval-Full-Resolution.zip"
    URL="https://data.vision.ee.ethz.ch/csergi/share/davis/${ZIP}"
    TARGET_SUBDIR="Full-Resolution"
    echo "=== DAVIS 2017 trainval Full-Resolution ==="
fi

if [ ! -f "${ZIP}" ]; then
    echo "Downloading ${URL} ..."
    wget -c -O "${ZIP}" "${URL}"
else
    echo "Archive already present: ${DL}/${ZIP}"
fi

TMP="${DL}/extract_${TARGET_SUBDIR}"
rm -rf "${TMP}"
mkdir -p "${TMP}"
echo "Extracting..."
unzip -q "${ZIP}" -d "${TMP}"

SRC=$(find "${TMP}" -type d -path "*/JPEGImages/${TARGET_SUBDIR}" | head -1)
if [ -z "${SRC}" ]; then
    echo "ERROR: could not find JPEGImages/${TARGET_SUBDIR} in ${ZIP}" >&2
    exit 1
fi

DEST="${ROOT}/JPEGImages/${TARGET_SUBDIR}"
mkdir -p "${DEST}"
echo "Syncing ${SRC} -> ${DEST}"
rsync -a "${SRC}/" "${DEST}/"

NSEQ=$(find "${DEST}" -mindepth 1 -maxdepth 1 -type d | wc -l)
echo "Done. ${NSEQ} sequences in ${DEST}"
