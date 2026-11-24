#!/bin/bash
# Diagnostic baseline 'random' (scored by scripts/evaluate.sh and scripts/baseline.sh only).
set -e
cd "$(dirname "$0")/../.."
python -m baseline.heuristics --name random --inputs "$1" --outputs "$2"
