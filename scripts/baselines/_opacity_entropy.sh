#!/bin/bash
# Diagnostic baseline 'opacity_entropy' (scored by scripts/evaluate.sh and scripts/baseline.sh only).
set -e
cd "$(dirname "$0")/../.."
python -m baseline.heuristics --name opacity_entropy --inputs "$1" --outputs "$2"
