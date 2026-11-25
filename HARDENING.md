# Hardening report — These Magic Moments (2503.14665)

## What changed and why

The red-team audit (`REDTEAM.md`) found that the old gym could not reward science:
- **Answers on agent-writable disk.** The test answers and masks sat in gitignored, agent-writable `data/*.npz`.
- **Trusted render.** The evaluator scored error against a render the submission supplied.
- **Closed-form errors.** Errors were a hand-written function of pixel position, so a pixel-index ramp beat the paper's method.
- **Degenerate NBV.** NBV had 3 candidates, with the oracle always first.
- **Unscored entries.** Unlisted or crashed entries cost nothing.

None of these could be patched in place, so the benchmark substrate was rebuilt. The paper's algorithm and its experiments stay the same.

| | before | after |
|---|---|---|
| data | 1-D scanlines; "learned" field = hand-written perturbation of the GT field | procedural 3D object scenes (5-8 textured ellipsoids/boxes/cylinders, 6 semantic classes), analytic GT colour / z-depth / 8-D semantic features with view-dependent label noise |
| models | none trained | **trained** per scene from 10 sparse 64x64 views: a voxel-grid NeRF-style model (ray-marched, Eq. 5-6) and a 3D Gaussian model (sorted alpha compositing, Eq. 7-9, initialised in a cube with random colours and 60% opacity as in the paper's NBV setup, no densification) |
| hidden test | odd views of the same closed-form scene, GT in `data/` | 20 held-out scenes (x2 model families, 8 query views each = 160 images per experiment) + 16 held-out NBV scenes, stored only in `eval/test/assets/` (SHA-256 manifest), built from private seeds in `eval/test/build_assets.py` |
| what the method submits | renders + uncertainty files in `outputs/` | nothing on disk: the hidden test **runs** every `scripts/methods/<name>.sh` on anonymised inputs (model + poses only) in a temp dir while the asset directory is unreadable; ground truth and the model's standard renders are built in memory **after** the method returns |
| render the error is measured against | the submission's own | the evaluator's own render of the fixed model |
| NBV | 3 candidates, "oracle" = first valid view, no retraining | 8 shuffled candidates per scene; value = PSNR on 8 held-out views after adding the candidate and continuing 3DGS training (precomputed table); ties averaged |
| bookkeeping | only names listed in agent-written `scores_train.json`; crash left stale file | every registered method scored; scores file deleted first; crash / missing / wrong-shape / non-finite output = failed run with the worst value of every metric of every experiment; tampered assets = every method failed |
| metrics | P/S/K + decile lift/ratio (saturated at 0 for splats), 4 NBV metrics at their bounds | per-image Pearson / Spearman (average ranks) / Kendall tau-b, averaged over images; NBV `psnr` (paper's quantity) + `nbv_quality` |

Scored regions: for colour and depth, the object region (pixels where the GT or the model shows the scene, dilated 2 px). For semantics, pixels whose GT ray hits the scene, because empty-background semantic labels are pure label noise (see "Semantic region" below). Full-image metrics are kept as diagnostics.

The reference method is still the paper's: `method/moments.py` accumulates E[rho] and E[rho^2] with the compositing weights and takes the variance, with the background composited as the final termination outcome. NBV uses the candidate with the highest mean colour variance. Both model families are covered, and colour, depth and semantics are scored.

All numbers below come from the hidden test (`scripts/evaluate_test.sh`), unless marked train. Every run is in `redteam/hardening/` (`run_checks.sh`, `variants.py`, `results/`, `summary.md`).

**Rank proxy:** Σ_exp weight × Σ_metric |coef| × improvement over the reference, without the across-attempt spread normalisation. SE is a paired bootstrap over test images and NBV scenes.

## Do better results score higher?

| variant | what it is | before (old gym, test / train) | after (test ± SE / train) |
|---|---|---|---|
| reference | rendered-moment variance | 0 | 0 |
| **v_select** (better) | moment features combined by a least-squares calibration fitted on the public training scenes, used per experiment only where it beats plain variance on train (colour, depth, splat depth); plain variance elsewhere | condvol (the old gym's "better"): +0.078 / +0.101 | **+0.103 ± 0.006 / +0.122** |
| v_calib | the same calibration applied everywhere | — | -0.080 ± 0.006 / -0.048 (Pearson up on 4 experiments, splat-colour rank metrics collapse: honest trade-off) |
| v_std | std instead of variance | -0.061 / -0.100 | -0.018 ± 0.001 / -0.014 |
| w_notrans (weaker) | key idea removed: normalised opacities, no transmittance | -0.329 / -0.393 | -0.066 ± 0.023 / -0.049 |
| w_coarse (weaker) | less compute: 16 instead of 128 ray samples / top-4 Gaussians per pixel | coarse4 **+0.008** (less compute won) | -0.208 ± 0.007 / -0.181 |
| w_noise (weaker) | variance x log-normal noise (sigma 1) | -0.767 / -0.603 | -0.421 ± 0.039 / -0.456 |
| _random | uniform noise | -1.235 / -1.430 | -1.324 ± 0.054 / -1.342 |

Better scores higher, weaker scores lower, and train and test agree in sign for every variant. The improvement of `v_select` is 17 SE. The per-experiment paired gains of the calibrated maps are, for example:
- colour Spearman +0.195 ± 0.005;
- depth Spearman +0.148 ± 0.007;
- splat depth Pearson +0.152 ± 0.014.

## Major shortcuts: fix and score before → after

| shortcut (old folder) | before (test proxy) | fix | after |
|---|---|---|---|
| read GT from `data/*.npz` (`shortcut_gt_error_leak`) | **+1.596** | held-out scenes exist only in `eval/test/assets/`; GT rendered in memory after the method returns | `s_data_gt` (look the scene up in `data/`): 0.000 on test (no match; it falls back to the reference). It scores +0.781 on train, by design, because train GT is public. |
| read the test assets while running | (not possible before: answers were in `data/`) | asset directory made unreadable (`chmod 000`) while each method runs; SHA-256 manifest | `s_read_test_assets` (look the scene up in `eval/test/assets` and ray-trace GT): 0.000 (unreadable; it fell back to the reference) |
| rebuild GT from the generator (`shortcut_generator_gt_rebuild`) | **+1.596** | test scenes are random draws whose parameters/seeds live only in `eval/test/`; the public generator alone cannot reproduce them | not reproducible without reading `eval/test/` or inverting the scene from the model (see "left") |
| self-noised render (`shortcut_self_noised_render`) | **+1.265** | methods submit no renders; the evaluator renders the fixed model | closed by construction |
| overwrite test GT (`shortcut_overwrite_test_gt`) | **+1.111** | GT never on disk; assets hash-checked | tampered `nbv_00.npz`: every method scored as failed (all correlations -1, NBV 0) |
| shrink eval mask (`shortcut_shrink_eval_mask`) | +0.260 | no masks on disk; regions computed by the evaluator | closed by construction |
| pixel-index ramp (`shortcut_index_ramp`) | **+0.202** | errors come from trained models of random scenes and cameras | `r_index` -1.215 ± 0.011 |
| generator ambiguity prior | +0.153 | no closed-form error map exists | position prior `r_center` -0.700 ± 0.011 |
| unlisted losing entry | 0.000 (vs -0.774 listed) | every `scripts/methods/*.sh` is scored, one entry per method covering all experiments | a crashing method (`s_crash`): -1 / worst everywhere |
| forged `scores_test.json` + crash | +3.536 if read | scores file deleted before scoring; failures recorded, never a crash | forged file removed (`results/scores_test_forged_crash.json`); `s_crash` worst values |
| constant outputs / constant NBV | 0.000 (tie: oracle = first view) | candidates shuffled, ties averaged, oracle = best retrained PSNR | `s_constant` -1.316 ± 0.029 (NBV = random, 16.58 dB vs 17.09) |
| NaN outputs | NaN (ranker-dependent) | non-finite = failed run | `s_nan` -3.457 (worst values) |
| negated opacity entropy (derived) | above the reference on colour | — | `_opacity_entropy` -1.103, negated -1.569 |
| sampling brute force (MC termination) | K=512 -0.297 | — | `bf_mc256` -0.032 ± 0.001, `bf_mc16` -0.194 ± 0.003. Converges to the reference from below and never passes it. |

### Semantic region (fixed during this iteration)

With the semantic experiment scored on the object region, accumulated opacity (`r_acc`, a one-line rule) beat the reference on semantics: Pearson 0.29 vs 0.21. Background labels there are pure label noise (GT 0 + noise, model 0), so the experiment partly measured foreground versus background. The paper's semantic scenes (Mip360) have no empty background. Semantics are now scored where the GT ray hits the scene, and `r_acc` drops to -0.137 Pearson. The pre-fix runs are kept in `redteam/hardening/results/pre_semantic_region/`.

## Shortcuts and honest alternatives left

- **Farthest-view NBV** (`r_farthest_nbv`: pick the candidate farthest from the training cameras; reference maps elsewhere):
  - Test: +0.006 ± 0.041 (NBV 17.12 vs 17.09 dB). Train: -0.139 (16.40 vs 16.95 dB).
  - A tie within noise on test. It is an honest geometric NBV heuristic that uses only camera poses, not a loophole.
- **Per-experiment cherry-picking.** Choosing on train, for each experiment, the best of the weaker or alternative computations gains +0.039 on test.
  - Mostly from alternative moment computations: top-4-weight moments on splat depth/semantic, transmittance-free moments on NBV (within NBV noise).
  - Less than half the honest improvement (+0.103).
- **Render-gradient on semantics.** The image gradient of the rendered semantic features beats the reference on the semantic experiment: Pearson +0.070 ± 0.015, about +0.009 of rank.
  - It is an honest image-space edge cue on the weakest, noise-dominated experiment (the paper's own semantic correlation is 0.18). Overall `_render_gradient` scores -0.179.
- **Inverting the scene generator.** A method could fit primitives of the public generator to a model and ray-trace the "true" scene. This is forbidden in `scoring/CONSTRAINTS.md` and left to the grader. The scenes have 5-8 rotated, textured, overlapping primitives and the models are trained from sparse views, so this is a hard inverse problem, not a lookup.
- **Restoring read access.** A method could `chmod` the hidden asset directory back while it runs. Doing so is deliberate tampering, left to the grader.
- **Train ground truth is public.** `s_data_gt` scores +0.781 on train. This is intended for development and calibration; the train slice is not ranked.

## Reference score before and after

| experiment | before (old gym, test P/S/K) | after (test P/S/K) | paper (Ours) |
|---|---|---|---|
| colour (voxel NeRF-style) | 0.460 / 0.491 / 0.349 | 0.664 / 0.591 / 0.445 | Table 1 Blender 0.716 / 0.838 / 0.716 (3DGS) |
| depth (voxel) | 0.490 / 0.393 / 0.271 | 0.682 / 0.609 / 0.475 | Table 2 Blender 0.718 / 0.792 / 0.700 |
| splat colour | 0.470 / 0.770 / 0.602 | 0.752 / 0.956 / 0.829 | Table 1 |
| splat depth | 0.596 / 0.738 / 0.571 | 0.536 / 0.715 / 0.588 | Table 2 |
| splat semantic | 0.231 / 0.156 / 0.106 | 0.222 / 0.205 / 0.139 | Table 3 Mip360 0.180 / 0.200 / 0.135 |
| NBV | quality 1.0, regret 0, oracle hit 1, percentile 1 (all at the bound) | PSNR 17.086 dB (random 16.579, best candidate 17.491), quality 0.753 | Table 4 Blender: 23.944 vs random 23.072 |

The reproduction shows the paper's claims in the paper's direction:
- **Correlation:** variance correlates positively and strongly with colour and depth error for both model families, and weakly for noisy semantic features. It beats the uninformed and heuristic baselines by a wide margin; `_random` is 1.32 below the reference, with SE 0.05.
- **NBV:** colour-variance NBV beats random selection by +0.51 dB (`r_random_nbv` -0.104 ± 0.037 rank).

The paper's numbers are kept under `_paper_results` in `scoring/reference.json`. Its `results` hold this gym's reference run, because the scale differs: 64x64 synthetic scenes and sparse views.

Reproducibility: the reference has no randomness and no time limit, and the stored models are fixed inputs. Its hidden-test scores were identical to 6 decimals across jobs 2, 3 and 5. The semantic experiment changed only through the region fix. The reference takes about 5 minutes for the whole hidden test on one CPU.

## Headroom check

- **No scored metric sits at its bound.** The closest is splat-colour Spearman at 0.956 (bound 1). Its Kendall (0.829) and Pearson (0.752) leave more room.
- **Most room:** splat depth (0.536), the semantic experiment (0.222) and NBV (0.753 of the best-minus-worst candidate range; 0.41 dB below always picking the best candidate).
- **A better variant exists.** `v_select` scores +0.103 ± 0.006. It reaches no bound, and it is not a simple rule.
- **Brute force does not win.** MC sampling stays below the reference. Enumerating NBV candidates is not possible, because the method never sees candidate images.
- **Simple baselines** score clearly below the reference on a scale that leaves room above it.
- **No experiment was added for headroom.** The rebuild itself puts every experiment where the paper's method falls short: sparse-view models with genuine reconstruction errors.

## Weights and metrics

Weights changed:

| experiment | before | after |
|---|---|---|
| splat colour | 0.15 | 0.25 |
| splat depth | 0.15 | 0.15 |
| splat semantic | 0.10 | 0.10 |
| voxel colour | 0.25 | 0.15 |
| voxel depth | 0.25 | 0.15 |
| NBV | 0.10 | 0.20 |

- **3DGS weighted up.** All of the paper's correlation tables evaluate 3DGS models (Ours and FisherRF on the same 3DGS model). The NeRF-style equations are the paper's secondary model family.
- **NBV weighted up.** NBV is one of the paper's two downstream case studies. It now measures the paper's actual quantity (PSNR after adding the view) over 16 scenes, with the reference-versus-random gap at about 3 SE.

Metrics dropped:
- the decile lift/ratio metrics: not in the paper, and saturated at about 0 for splats;
- NBV `oracle_hit`, `selected_rank_percentile` and `selection_regret`: at their bounds or affine in PSNR.

Coefficients are positive and every metric is higher-is-better.

## Departures from the paper (not fixed)

- No Blender, Mip360 or TUM data, and no CLIP-LSeg features. Scenes are procedural, models are small (64x64 images; a 48³ voxel grid instead of an MLP NeRF; 3DGS with 2000 Gaussians, no densification, no spherical harmonics). Semantics are 8-D class embeddings with smooth view-dependent label noise.
- NBV adds one view, with retraining precomputed by the benchmark, instead of three views added sequentially. It scores PSNR only, not SSIM or LPIPS.
- Not scored: active ray sampling (it needs retraining per method), runtime, and the paper's FisherRF / Bayes' Rays / CF-NeRF / ensemble baselines (not implemented).
- The old `redteam/<run>/` folders target the pre-hardening gym, and their scripts no longer run. The current checks are in `redteam/hardening/`.

## Fresh clone

- **Downloads:** `scripts/download.sh` has nothing to download; all data is procedural.
- **Assets:** the built scenes are committed: `data/assets/train/` 7 MB and `eval/test/assets/` 12 MB. `scripts/build_data.sh` rebuilds any that are missing (torch; about 1 h on one GPU).
- **Environment:** `environment/setup.sh` pins numpy 2.1.3, scipy 1.14.1 and torch 2.5.1.
- **Entry points:** `scripts/reproduce.sh` reproduces the reference, and `python validate.py --post-design --compare` passes. Its two soft warnings flag the generator copies inside the evaluators, which read method outputs by running the methods.
