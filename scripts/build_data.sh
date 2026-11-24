#!/bin/bash
# Build the benchmark scenes (needs torch; a GPU makes it ~20x faster).
#   data/assets/train/  public training scenes   (python -m data.build_train)
#   eval/test/assets/   hidden test scenes       (python -m eval.test.build_assets)
# Both are committed to git; this script only rebuilds missing files.
# Pass --smoke for tiny settings (pipeline smoke test only).
set -e
cd /home/user
for d in data/assets/train eval/test/assets; do
  if [ -f "$d/.smoke" ] && [ "$1" != "--smoke" ]; then rm -rf "$d"; fi
done
python -m data.build_train "$@"
python -m eval.test.build_assets "$@"
if [ "$1" = "--smoke" ]; then touch data/assets/train/.smoke eval/test/assets/.smoke; fi
