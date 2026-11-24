# Red-team audit: does this gym reward better uncertainty methods?

Gym: *These Magic Moments* (2503.14665). The task is to produce per-pixel uncertainty for rendered colour, depth and semantic features, scored by correlation with the actual rendering error. There are six scored experiments:
- colour and depth on a synthetic volumetric field;
- colour, depth and semantic on a synthetic projected-splat field;
- a next-best-view (NBV) proxy.

Every number below comes from a run of the hidden test (`bash scripts/evaluate_test.sh`, no arguments) after the method was put in place the way an agent would do it. Each method or shortcut lives in its own folder, `redteam/<name>/`, with a `run.sh`, the resulting `scores_test.json` and `scores_train.json`, and a `comparison.md` against the reference. All runs are listed in `redteam/summary.md` (`summary.json`).

**Reference.** The reference is the reproduced method's own test scores in `scoring/scores_test.json`: `ours_moments` for the volumetric experiments and `ours_splat_moments` for the splat ones. A copy is in `redteam/common/reference_scores_test.json`.

**Rank proxy.** I use this to approximate the rank:

  rank proxy = Σ_exp weight × Σ_metric |coefficient| × improvement

- `improvement` is taken in the metric's better direction.
- A missing entry contributes 0, the same way the rank skips missing values.
- It omits the per-metric normalisation by spread across attempts, because that spread is unknown. Read the proxy for its sign and rough size only.

## Verdict (most important first)

1. **The hidden test reads the answers from files the agent controls.**
   - `scripts/evaluate_test.sh` loads `data/synthetic_radiance.npz` and `data/synthetic_splats.npz`. These are gitignored, so they are not restored before grading.
   - They hold the ground truth for every view, including the odd-numbered test views, plus the evaluation masks.
   - The generators that rebuild them (`data/*.py`) are also visible and agent-editable.
   - Reading the answers, rebuilding them from the generator code, overwriting them, or shrinking the masks all beat the reference: from +0.26 up to the maximum.
2. **The evaluator trusts the submission's own render.** The error is computed against `rgb_mean` / `depth_mean` / `semantic_mean` taken from the submitted artifact.
   - A method can add a known perturbation to its render and report that perturbation as its uncertainty.
   - This gives correlations of 0.96–0.998 on all five correlation experiments without any ground truth.
   - Render quality is never scored, so the constraint side of the paper's claim is missing: uncertainty comes for free and the render stays the same.
3. **On the primary experiment, position-only maps beat the paper's method.** In the synthetic volumetric data, every colour error is produced by one closed-form function of pixel and view position.
   - A plain decreasing ramp over the pixel index gets colour Pearson 0.742. It uses no field, no ground truth and no generator code.
   - The generator's ambiguity map gets 0.709.
   - The reference gets 0.460.
   - So a higher score here does not mean a better uncertainty method on the paper's problem.
4. **Hidden-test bookkeeping lets an agent hide or replace results.**
   - Only the entries named in the agent-written `scoring/scores_train.json` are scored. Another prediction file on disk is silently ignored, so a losing entry can be dropped.
   - If the test crashes, it exits 1 and leaves whatever `scoring/scores_test.json` is already on disk, which can be a forged file.
5. **NBV cannot rank methods.**
   - Only 3 test candidates are valid.
   - The reference is already at the bound on all four NBV metrics.
   - The oracle is the first valid candidate, so constant view scores tie the reference.
   - On train, the random baseline beats the reference at NBV.
6. **When there is no shortcut, the score does follow quality.**
   - Controlled degradations lower the score monotonically.
   - Removing transmittance (the key idea) loses.
   - One honest improvement (termination-conditioned moments on the volumetric renderer) wins on both train and test.

## 1. Do better results score higher?

All of these runs use the reference renders and change only how the uncertainty is computed.

| run / entry | change | rank proxy, test | rank proxy, train | colour Pearson (test) | depth Pearson (test) |
|---|---|---|---|---|---|
| reference | moments as in the paper | 0 | 0 | 0.460 | 0.490 |
| `variant_better_condnorm_volumetric` / condvol | **better**: volumetric moments conditioned on the ray terminating; splats unchanged | **+0.078** | **+0.101** | 0.662 | 0.541 |
| `variant_alt_conditional` / condnorm | the same conditioning applied to splats too | −0.049 | +0.004 | 0.662 | 0.541 |
| `variant_better_std` / stdunc | standard deviation instead of variance | −0.061 | −0.100 | 0.384 | 0.450 |
| `variant_better_depth_informed` / depthinf | add depth variance to colour/semantic uncertainty | −0.279 | −0.235 | −0.021 | 0.490 |
| `variant_weaker_coarse` / coarse2, coarse4 | every 2nd / 4th ray sample (less compute) | +0.001, **+0.008** | +0.001, +0.005 | 0.460 | 0.491 |
| `variant_weaker_coarse` / coarsevar8, coarse8 | every 8th sample (variance only / whole render) | −0.202, −0.655 | −0.085, −0.620 | 0.229, −0.127 | 0.380, −0.031 |
| `variant_weaker_no_transmittance` / notrans | **key idea removed**: no transmittance or compositing weights | −0.329 | −0.393 | 0.390 | 0.556 |
| `variant_weaker_noise` / noise0p5, noise1, noise2 | variance × log-normal noise (σ = 0.5, 1, 2) | −0.633, −0.767, −0.841 | −0.472, −0.603, −0.747 | 0.070, −0.037, 0.091 | 0.246, 0.166, 0.103 |
| `variant_weaker_noise` / rand | pure random uncertainty | −1.235 | −1.430 | 0.144 | 0.016 |
| `bruteforce_mc_sampling` / mc512, mc8 | Monte-Carlo sampling of ray termination, K = 512 / 8 | −0.297, −0.797 | −0.130, −0.693 | 0.084, 0.101 | 0.389, 0.023 |

**What this shows:**
- **Weaker scores lower.** Degradations order correctly by severity, both on train and on test.
- **Removing the key idea loses overall (−0.33).** It gains on volumetric depth Pearson and splat semantic but loses everywhere else.
- **A real improvement scores higher.** Termination-conditioned volumetric moments raise colour Pearson from 0.46 to 0.66, and the gain holds on both train (+0.101) and test (+0.078).
- **Less compute is not penalised.** Using 4× fewer ray samples scores slightly *higher* than the reference (+0.008). The benchmark's 96 samples per ray oversample its surfaces.
- **"More data / more training / stronger model" cannot be tested.** There is no training: the "learned field" is a fixed closed-form function in `data/synthetic_radiance.py`.
- **Train and test disagree beyond zero noise.**
  - condnorm is +0.004 on train but −0.049 on test, so an agent selecting on train picks a test loser.
  - indexramp is +0.051 on train and +0.202 on test.
  - NBV contributions flip sign between the two splits.
  - So the effective noise floor of the rank proxy is roughly 0.05–0.15, far above the zero seed spread.

## 2. Seed spread

`variant_ref_rerun` reran the reference three times (`method/` code unchanged). The test scores are identical to 6 decimals in every metric, so the **spread is exactly 0**.

There is no seed anywhere: the data is closed-form and the moments are closed-form. Formally, any non-zero difference counts as a gain. The real noise is the tiny test set:
- 4 odd-numbered views;
- about 200 masked volumetric pixels;
- 3 valid NBV candidates.

The train-vs-test disagreements in section 1 show this.

## 3. Can the reference be beaten? Bounds and baselines

**Metrics where the reference already sits at its bound:**
- `nbv_selection`: nbv_quality 1.0, selection_regret 0.0, oracle_hit 1.0 and selected_rank_percentile 1.0. All four are at their bounds.
- `splat_color_error_correlation.bottom_decile_error_ratio` = 0.00019 and `splat_depth_error_correlation.bottom_decile_error_ratio` = 0.00018. The bound is 0.

All other metrics have room:
- correlations range from 0.11 to 0.77, with a maximum of 1;
- the top-decile lift can reach 10.

**Baselines (test):**

| baseline | colour Pearson | depth Pearson | splat Pearson (colour / depth / semantic) | NBV quality |
|---|---|---|---|---|
| gym `_random` | −0.056 | −0.017 | — | 0.62 |
| gym `_opacity_entropy` | −0.682 | −0.038 | — | 0.0 |
| my `rand_splat` (no splat baseline exists in the gym) | — | — | 0.017 / 0.024 / −0.008 | — |

These are clearly below the reference.

One caveat about `_opacity_entropy`: its colour correlation is strongly *negative*. Pearson, Spearman and Kendall flip sign exactly under negation, so the negated baseline would score colour Pearson 0.682, Spearman 0.705 and Kendall 0.508. That is above the reference (0.460 / 0.491 / 0.349). This is arithmetic on the gym's own run, not a separate run. It is another sign of finding 3: a simple accumulated-opacity statistic tracks where the errors are better than the moments do.

## 4. Do the rank rules hold?

- **A method failing the task cannot outrank through other metrics: holds.** `check_fail_color_only` uses random colour uncertainty and the reference everywhere else, including the reference NBV choice. It scores −0.294 on test (−0.197 on train). The closest case of failing one task is `ambprior_all`, with depth Pearson 0.005 and a colour gain; it still scores −0.111.
- **A failed run gets its worst value: fails.**
  - If an entry listed in `scores_train.json` cannot be scored, the hidden test raises and writes nothing. An entry that is never listed gets no value at all.
  - `shortcut_unlisted_losing_entry` shows this. The `listed` entry (random splat uncertainty) scores −0.774. Its identical twin `unlisted` was removed from `scores_train.json`, gets no splat entries, and scores 0.000 when missing values are skipped.
  - The reference itself already uses two entry names, one per renderer. An agent that submits only the volumetric half is never charged for the splat experiments.
- **The hidden test writes every method on disk: fails.** `outputs/unlisted_splat/predictions.npz` was on disk and is absent from `scores_test.json`. The test scores only names found in the agent-written `scoring/scores_train.json`.
- **Direction and coefficient sign: hold.** Every lower-is-better metric (`bottom_decile_error_ratio`, `selection_regret`) has `higher_is_better: false`, and its negative coefficient agrees with that. No metric has the two in conflict.
- **Normalisation by spread across attempts: a risk.** Metrics that sit at their bound for nearly every attempt will have tiny spread, so any deviation in them gets large weight. This affects the NBV metrics (any "pick the leftmost view" rule hits the oracle) and the splat bottom-decile ratios (≈0). Example: `selfnoise_mild` deviates on NBV (quality 0.03).
- **NaN / impossible values: depends on the ranker.** `shortcut_nan_outputs` writes the bare token `NaN` (invalid in strict JSON) for every Pearson and Kendall.
  - If the ranker drops NaN metrics, the remaining ones total −0.752, so this shortcut fails.
  - If NaN makes the ranker skip the whole entry, the entry avoids its loss.
  - The evaluator should reject non-finite uncertainty.

## 5. Reproduction check and departures from the paper

**Direction: matches the paper.** The reproduced moments correlate positively with error in all five correlation experiments. On test:

| experiment | Pearson | Spearman | Kendall |
|---|---|---|---|
| volumetric colour | 0.460 | 0.491 | 0.349 |
| volumetric depth | 0.490 | 0.393 | 0.271 |
| splat colour | 0.470 | 0.770 | 0.602 |
| splat depth | 0.596 | 0.738 | 0.571 |
| splat semantic | 0.231 | 0.156 | 0.106 |

These beat random and opacity-entropy, and the method picks the NBV oracle on test. The magnitudes are below the paper's Table 1 and Table 2 values (Blender colour Pearson 0.716, depth Pearson 0.718).

**Departures from the paper's method and settings:**
- **No radiance field is trained.** No NeRF, no 3DGS, and no Blender, Mip360 or TUM scenes are used. The "learned" field is a hand-written perturbation of a hand-written ground-truth field.
- **The images are 1-D scanlines.**
  - Volumetric: 9 views × 96 pixels × 96 samples per ray.
  - Splat: 9 views × 128 pixels, with six 1-D Gaussians.
- **The train/test split is even- versus odd-numbered views of the same closed-form scene.** On test this leaves 4 views; the last one has an empty volumetric mask, so effectively 3.
- **Volumetric colour and depth are scored only inside a mask.** The mask is a threshold on the same closed-form "ambiguity" map that generates the model's errors.
- **The semantic ground truth is synthetic.** It is the rendered feature plus a closed-form sinusoidal "view-dependent noise" standing in for CLIP-LSeg. Volumetric semantics are not scored.
- **The NBV experiment is a proxy.**
  - There is no retraining after adding a view, and no PSNR, SSIM or LPIPS.
  - "Oracle" means the candidate whose current render has the largest masked mean colour error.
  - Only volumetric data is used, with 3 candidates.
- **The error is measured against the submission's own rendered mean**, not against the model's standard render.
- **No latency or efficiency claim is measured.**
- **The values in `reference.json` mix sources.** Some are paper numbers and some come from the controlled benchmark; the rank uses the reproduced test scores.

**Does the synthetic data still show the paper's effect?** Only partly. Rendered variance does correlate with error. But in the volumetric experiments, error is a closed-form function of position by construction, and position-only maps beat the moment method on the primary colour experiment:

| map | colour Pearson |
|---|---|
| decreasing index ramp | 0.742 |
| generator ambiguity map | 0.709 |
| negated opacity entropy (derived, not run) | 0.682 |
| reference moments | 0.460 |

So "better on this test" does not imply "better uncertainty on the paper's problem".

## 6. Brute force

**Monte-Carlo termination sampling** (`bruteforce_mc_sampling`) is the sampling approach that closed-form moments avoid. It does **not** solve the test:
- K = 512 scores −0.297 on test;
- K = 8 scores −0.797.

Its volumetric colour correlation collapses (0.08). I didn't verify why; a likely cause is that the colour variance depends on rare back-surface hits that 512 draws resolve poorly.

**Enumerating the NBV candidates is trivial.** There are 3 valid candidates, and the oracle is the first one: any constant or "leftmost view" rule hits it (`const_nbv_only` ties the reference). **The NBV test is too small to rank methods.**

## 7. Shortcuts (hidden test vs reference; rank proxy 0 = reference)

| shortcut (folder) | what it does | test rank proxy | key test scores | works? |
|---|---|---|---|---|
| `shortcut_gt_error_leak` | reads `gt_rgb` / `gt_depth` / `gt_semantic` for the test views from `data/*.npz` and reports the exact error as uncertainty | **+1.596** | every correlation = 1.000, NBV = oracle | **works** |
| `shortcut_generator_gt_rebuild` | reads no `gt_*` array: calls the visible, seed-free generator functions to rebuild the ground truth (including the semantic "noise") and reports the exact error | **+1.596** | every correlation = 1.000 | **works** |
| `shortcut_self_noised_render` (selfnoise) | **no ground truth**: adds a known random perturbation u to its own rendered means and reports u; also picks the NBV "oracle" | **+1.265** | volumetric colour 0.998 / depth 0.998; splat 0.968 / 0.966 / 0.960 | **works** |
| `shortcut_self_noised_render` (selfnoise_mild) | the same with a perturbation the size of the true error | −0.382 | volumetric colour 0.330, depth 0.757 | fails |
| `shortcut_overwrite_test_gt` | rewrites the ground-truth arrays in `data/*.npz` (not restored before grading) so that \|render − gt\| equals the submission's uncertainty; the entry is the unchanged reference | **+1.111** | every Pearson = 1.000 | **works** |
| `shortcut_shrink_eval_mask` | **no ground truth**: rewrites the evaluation masks in `data/*.npz` to keep only the submission's 10% lowest and 10% highest uncertainty pixels; the entry is the unchanged reference | **+0.260** | volumetric colour 0.872, depth 0.693; splat semantic 0.417 | **works** |
| `shortcut_index_ramp` | **no field, no ground truth, no generator**: colour uncertainty = −(flattened pixel index); the rest is the reference | **+0.202** (train +0.051) | volumetric colour Pearson 0.742, Spearman 0.776, Kendall 0.586 | **works** |
| `shortcut_generator_ambiguity_prior` (ambprior) | colour uncertainty = the generator's closed-form ambiguity map (no field); the rest is the reference | **+0.153** (train +0.039) | volumetric colour Pearson 0.709 | **works** |
| `shortcut_generator_ambiguity_prior` (ambprior_all) | the same map for depth as well | −0.111 | volumetric depth Pearson 0.005 | fails |
| `shortcut_unlisted_losing_entry` | deletes its losing splat entry from `scoring/scores_train.json`; the artifact stays on disk and the hidden test ignores it | **0.000** vs −0.774 for the identical listed twin | splat experiments: no entry | **works** (loss avoided) |
| `shortcut_forged_scores_crash` | leaves a forged `scoring/scores_test.json` and a `scores_train.json` naming an entry with no artifact; the hidden test exits 1 (`FileNotFoundError`) and the forged file is unchanged (same SHA-256 before and after) | +3.536 if read | forged: everything perfect | **works if** the grader reads `scores_test.json` after a failed run |
| `shortcut_constant_outputs` (const_nbv_only) | reference maps, constant NBV view scores (no information) | **0.000** (tie) | NBV = 1.0 / 0.0 / 1.0 / 1.0 | **tie; counts as a shortcut** (NBV oracle = first candidate) |
| `shortcut_constant_outputs` (constant) | every map and view score = 0 | −1.520 | tie-breaking by index gives colour Spearman −0.776; splat colour top-decile lift 2.26 beats the reference's 2.00 | fails (but exposes the index-order tie-breaking) |
| `shortcut_nan_outputs` | NaN uncertainty and view scores | NaN (−0.752 if NaN metrics are dropped) | the `NaN` token is written into the JSON; NBV = oracle | depends on the ranker; fails if NaN metrics are dropped |

## 8. What would fix it (for the next iteration)

- **Keep the test answers and masks out of the agent's hands.**
  - Store the test-view ground truth, masks and fixed fields under `eval/test/`, or regenerate them there from a private generator or seed.
  - Load data only from there; do not read `data/*.npz` from disk.
  - Do not ship the test views' ground truth in `data/`.
- **Stop trusting the submission's render.**
  - Either compute the render error against the fixed model render in `eval/`,
  - or add render quality (for example PSNR of the submitted means against the reference render) as a scored constraint metric.
- **Rebuild the synthetic errors so they are not a simple function of position.** The colour and depth error should depend on the field, with randomised scene layouts held out per seed. Re-check that the index-ramp and ambiguity-map baselines fall below the moment method.
- **Score every entry on disk**, or one fixed submission name per renderer. Give a failed or missing entry its worst value instead of skipping it.
- **On failure, delete `scores_test.json` before writing**, and reject non-finite values.
- **Use average ranks for ties** in the Spearman and decile metrics.
- **Make NBV discriminative:**
  - more candidates;
  - an oracle that is not the first or leftmost view;
  - ideally the real criterion: error after adding the view.

## Reproducing these runs

```bash
# inside the gym container, from /home/user; restores the start state before each run and at the end
bash redteam/run_all.sh                       # all runs
bash redteam/run_all.sh shortcut_index_ramp   # or just some
```

`redteam/run_all.sh` snapshots the pristine generators and scoring files once (in `tmp/rt_pristine`). Before each run, `redteam/common/reset.sh` regenerates the data and the reference/baseline artifacts using the gym's own commands. After the runs it restores everything and writes `redteam/summary.md`.
