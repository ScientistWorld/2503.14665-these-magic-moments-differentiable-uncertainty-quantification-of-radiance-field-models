#!/bin/bash
# Hardening checks (run inside the gym container from /home/user).
#   1. fit the learned-calibration variant on the public training scenes,
#   2. run the reference, better/weaker variants, brute force, hand-written
#      rules and output shortcuts through the train slice and the hidden test
#      (scripts/evaluate_{train,test}.sh with a temporary methods directory),
#   3. replay the bookkeeping shortcuts through the no-argument hidden test:
#      forged scores_test.json + crashing method, tampered test asset,
#   4. summarise (redteam/hardening/summary.md).
# Leaves scripts/methods/ and eval/test/assets/ exactly as it found them.
set -u
cd /home/user
H=redteam/hardening
R=$H/results
M=tmp/hardening_methods
TAG="${TAG:-}"            # suffix of the result files (round 2: TAG=_round2)
REPLAY="${REPLAY:-1}"     # 0: skip the forged-scores / tampered-asset replays
BASELINES="${BASELINES:-1}"
mkdir -p "$R" "$M" tmp
rm -rf "$M"/* tmp/hardening_cache

python -m redteam.hardening.consistency_check 2>&1 | tee "$R/consistency$TAG.log"
python -m redteam.hardening.fit_calibration 2>&1 | tee "$R/calib_fit$TAG.log"

VARIANTS="${VARIANTS:-v_select v_std v_cond v_calib w_noise w_notrans w_coarse bf_mc16 bf_mc256 r_acc r_opacity_entropy_neg \
r_term_entropy r_gradient r_center r_index r_farthest_nbv r_random_nbv s_constant s_nan s_read_test_assets s_data_gt}"
cp scripts/methods/ours_moments.sh "$M/"
if [ "$BASELINES" = 1 ]; then cp scripts/baselines/*.sh "$M/"; fi
for v in $VARIANTS; do
  cat > "$M/$v.sh" <<EOF
#!/bin/bash
cd /home/user
python -m redteam.hardening.variants --variant $v --inputs "\$1" --outputs "\$2"
EOF
done

echo "=== train slice, all variants $(date +%T)"
bash scripts/evaluate_train.sh --methods-dir "$M" --scores "$R/scores_train_variants$TAG.json" \
  --dump-per-image "$R/per_image_train_variants$TAG.json" > "$R/train_variants$TAG.log" 2>&1
echo "rc=$?"
echo "=== hidden test, all variants $(date +%T)"
bash scripts/evaluate_test.sh --methods-dir "$M" --scores "$R/scores_test_variants$TAG.json" \
  --dump-per-image "$R/per_image_test_variants$TAG.json" > "$R/test_variants$TAG.log" 2>&1
echo "rc=$?"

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
