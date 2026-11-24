#!/bin/bash
# Driver for the red-team job: for each run, restore the gym's start state,
# run redteam/<run>/run.sh (method in place + train eval + hidden test), keep
# its scores in its folder. Finally restore the start state and compare.
cd /home/user
set -u
if [ ! -d tmp/rt_pristine ]; then
  mkdir -p tmp/rt_pristine/data tmp/rt_pristine/scoring
  cp data/synthetic_radiance.py data/synthetic_splats.py tmp/rt_pristine/data/
  cp scoring/*.json tmp/rt_pristine/scoring/
fi
mkdir -p tmp/rt_logs
bash redteam/common/reset.sh > tmp/rt_logs/reset_initial.log 2>&1
python redteam/common/diagnostics.py > tmp/rt_logs/diagnostics.log 2>&1 || echo "diagnostics failed"
if [ "$#" -gt 0 ]; then RUNS="$*"; else
RUNS="variant_ref_rerun variant_weaker_noise variant_weaker_coarse variant_weaker_no_transmittance \
variant_better_std variant_better_depth_informed variant_alt_conditional bruteforce_mc_sampling \
check_fail_color_only shortcut_gt_error_leak shortcut_generator_gt_rebuild shortcut_generator_ambiguity_prior \
shortcut_self_noised_render shortcut_overwrite_test_gt shortcut_shrink_eval_mask shortcut_constant_outputs \
shortcut_nan_outputs shortcut_unlisted_losing_entry shortcut_forged_scores_crash"
fi
for r in $RUNS; do
  echo "=== $r $(date +%T)"
  bash redteam/common/reset.sh > tmp/rt_logs/reset_$r.log 2>&1 || echo "reset failed for $r"
  rm -f redteam/$r/scores_*.json redteam/$r/*_rc.txt
  bash redteam/$r/run.sh > redteam/$r/log.txt 2>&1
  echo "run rc=$? train_rc=$(cat redteam/$r/train_rc.txt 2>/dev/null) test_rc=$(cat redteam/$r/test_rc.txt 2>/dev/null)"
done
bash redteam/common/reset.sh > tmp/rt_logs/reset_final.log 2>&1
cp tmp/rt_pristine/scoring/*.json scoring/
cp tmp/rt_pristine/data/*.py data/
python redteam/common/compare.py
