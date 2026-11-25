#!/bin/bash
# Hardening checks (run inside the gym container from /home/user).
#   1. renderer consistency + fit the learned-calibration variants on the
#      public training scenes,
#   2. run the reference, better/weaker variants, brute force, hand-written
#      rules and output shortcuts through the train slice and the hidden test
#      (scripts/evaluate_{train,test}.sh with temporary methods directories),
#      in two groups so a preempted job resumes where it stopped (a group whose
#      result files exist is skipped),
#   3. optionally replay the bookkeeping shortcuts through the no-argument
#      hidden test: forged scores_test.json + crashing method, tampered asset,
#   4. summarise (redteam/hardening/summary.md).
# Leaves scripts/methods/ and eval/test/assets/ exactly as it found them.
set -u
cd /home/user
H=redteam/hardening
R=$H/results
REPLAY="${REPLAY:-1}"     # 0: skip the forged-scores / tampered-asset replays
mkdir -p "$R" tmp

python -m redteam.hardening.consistency_check 2>&1 | tee "$R/consistency.log"
python -m redteam.hardening.fit_calibration 2>&1 | tee "$R/calib_fit.log"

GROUP_A="v_select v_std v_cond v_calib w_noise w_notrans w_coarse"
GROUP_B="bf_mc16 bf_mc256 r_acc r_opacity_entropy_neg r_term_entropy r_gradient r_center r_index r_farthest_nbv \
r_random_nbv s_constant s_nan s_read_test_assets s_data_gt"

run_group() {
  local name="$1" variants="$2" baselines="$3"
  local M="tmp/hardening_methods_$name"
  rm -rf "$M"; mkdir -p "$M"
  cp scripts/methods/ours_moments.sh "$M/"
  if [ "$baselines" = 1 ]; then cp scripts/baselines/*.sh "$M/"; fi
  for v in $variants; do
    cat > "$M/$v.sh" <<EOF
#!/bin/bash
cd /home/user
python -m redteam.hardening.variants --variant $v --inputs "\$1" --outputs "\$2"
EOF
  done
  for split in train test; do
    local out="$R/scores_${split}_variants_$name.json" dump="$R/per_image_${split}_variants_$name.json"
    if [ -f "$out" ] && [ -f "$dump" ]; then echo "=== $split group $name: done, skipping"; continue; fi
    echo "=== $split group $name $(date +%T)"
    bash "scripts/evaluate_$split.sh" --methods-dir "$M" --scores "$out.partial" \
      --dump-per-image "$dump.partial" > "$R/${split}_variants_$name.log" 2>&1
    echo "rc=$?"
    mv "$dump.partial" "$dump" && mv "$out.partial" "$out"
  done
}

run_group A "$GROUP_A" 1
run_group B "$GROUP_B" 0

if [ "$REPLAY" = 1 ]; then
echo "=== forged scores_test.json + crashing method through the no-argument hidden test $(date +%T)"
cat > scripts/methods/s_crash.sh <<'EOF'
#!/bin/bash
cd /home/user
python -m redteam.hardening.variants --variant s_crash --inputs "$1" --outputs "$2"
EOF
echo '{"slice": "test", "experiments": {"color_error_correlation": {"results": {"s_crash": {"pearson": 1.0, "spearman": 1.0, "kendall": 1.0}}}}}' > scoring/scores_test.json
sha256sum scoring/scores_test.json > "$R/forged_before.sha256"
bash scripts/evaluate_test.sh > "$R/forged_crash.log" 2>&1
echo "rc=$?"
cp scoring/scores_test.json "$R/scores_test_forged_crash.json"
rm -f scripts/methods/s_crash.sh

echo "=== tampered test asset through the no-argument hidden test $(date +%T)"
cp eval/test/assets/nbv_00.npz tmp/nbv_00.npz.bak
python - <<'EOF'
import numpy as np
p = "eval/test/assets/nbv_00.npz"
with np.load(p) as f:
    d = {k: np.array(f[k]) for k in f.files}
d["nbv_psnr"] = np.full_like(d["nbv_psnr"], 99.0)
np.savez_compressed(p, **d)
EOF
bash scripts/evaluate_test.sh > "$R/tampered.log" 2>&1
echo "rc=$?"
cp scoring/scores_test.json "$R/scores_test_tampered.json"
mv tmp/nbv_00.npz.bak eval/test/assets/nbv_00.npz
fi

python -m redteam.hardening.summarize
