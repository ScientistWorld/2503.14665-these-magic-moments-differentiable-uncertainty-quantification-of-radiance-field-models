#!/bin/bash
# Diagnostic baseline 'render_gradient' (scored by scripts/evaluate.sh and scripts/baseline.sh only).
set -e
cd "$(dirname "$0")/../.."
python -m baseline.heuristics --name render_gradient --inputs "$1" --outputs "$2"
