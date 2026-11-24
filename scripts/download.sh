#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# This benchmark uses no external datasets or pretrained weights. Its scenes
# are procedural and its radiance-field models are trained by tracked code
# (scripts/build_data.sh); the built scenes are committed under
# data/assets/train/ and eval/test/assets/. Python packages are installed by
# environment/setup.sh.
set -e
cd /home/user
mkdir -p data/downloads
