#!/bin/bash
# Registered method: per-pixel variance from rendered moments (the paper's method).
#
# Method contract (every scripts/methods/<name>.sh is scored as entry <name>):
#   bash scripts/methods/<name>.sh INPUT_DIR OUTPUT_DIR
# INPUT_DIR holds one <scene>.npz per (scene, model); write OUTPUT_DIR/<scene>.npz
# with the uncertainty maps / view scores described in briefing/evaluation.md.
set -e
cd "$(dirname "$0")/../.."
python -m method.predict --inputs "$1" --outputs "$2"
