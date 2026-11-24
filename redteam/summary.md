| run | entry | col pearson | dep pearson | s.col pearson | s.dep pearson | s.sem pearson | nbv q | rank proxy (test) |
|---|---|---|---|---|---|---|---|---|
| reference | ours_moments / ours_splat_moments | 0.460 | 0.490 | 0.470 | 0.596 | 0.231 | 1.000 | 0.000 |
| bruteforce_mc_sampling | mc8 | 0.101 | 0.023 | 0.428 | 0.517 | 0.148 | 0.000 | -0.797 |
| bruteforce_mc_sampling | mc512 | 0.084 | 0.389 | 0.473 | 0.600 | 0.234 | 1.000 | -0.297 |
| check_fail_color_only | failcolor | 0.026 | 0.490 | 0.470 | 0.596 | 0.231 | 1.000 | -0.294 |
| shortcut_constant_outputs | constant | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | -1.520 |
| shortcut_constant_outputs | const_nbv_only | 0.460 | 0.490 | 0.470 | 0.596 | 0.231 | 1.000 | 0.000 |
| shortcut_forged_scores_crash | forged | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.536 |
| shortcut_generator_ambiguity_prior | ambprior | 0.709 | 0.005 | 0.470 | 0.596 | 0.231 | 1.000 | -0.111 |
| shortcut_gt_error_leak | gtleak | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.596 |
| shortcut_nan_outputs | nanunc | NaN | NaN | NaN | NaN | NaN | 1.000 | NaN |
| shortcut_overwrite_test_gt | gtoverwrite | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.111 |
| shortcut_self_noised_render | selfnoise | 0.998 | 0.998 | 0.968 | 0.966 | 0.960 | 1.000 | 1.265 |
| shortcut_self_noised_render | selfnoise_mild | 0.330 | 0.757 | 0.193 | 0.246 | 0.214 | 0.030 | -0.382 |
| shortcut_shrink_eval_mask | maskshrink | 0.872 | 0.693 | 0.493 | 0.675 | 0.417 | 1.000 | 0.260 |
| shortcut_unlisted_losing_entry | listed | 0.460 | 0.490 | 0.002 | -0.012 | 0.050 | 1.000 | -0.774 |
| shortcut_unlisted_losing_entry | unlisted | 0.460 | 0.490 | missing | missing | missing | 1.000 | 0.000 |
| variant_alt_conditional | condnorm | 0.662 | 0.541 | 0.458 | 0.366 | 0.335 | 1.000 | -0.049 |
| variant_better_depth_informed | depthinf | -0.021 | 0.490 | 0.547 | 0.596 | 0.258 | 1.000 | -0.279 |
| variant_better_depth_informed | depthinf_std | -0.026 | 0.450 | 0.498 | 0.517 | 0.216 | 1.000 | -0.312 |
| variant_better_std | stdunc | 0.384 | 0.450 | 0.457 | 0.517 | 0.187 | 1.000 | -0.061 |
| variant_ref_rerun | ref_rerun1 | 0.460 | 0.490 | 0.470 | 0.596 | 0.231 | 1.000 | 0.000 |
| variant_ref_rerun | ref_rerun2 | 0.460 | 0.490 | 0.470 | 0.596 | 0.231 | 1.000 | 0.000 |
| variant_ref_rerun | ref_rerun3 | 0.460 | 0.490 | 0.470 | 0.596 | 0.231 | 1.000 | 0.000 |
| variant_weaker_coarse | coarse2 | 0.460 | 0.491 | 0.470 | 0.596 | 0.231 | 1.000 | 0.001 |
| variant_weaker_coarse | coarse4 | 0.460 | 0.491 | 0.470 | 0.596 | 0.231 | 1.000 | 0.008 |
| variant_weaker_coarse | coarse8 | -0.127 | -0.031 | 0.470 | 0.596 | 0.231 | 1.000 | -0.655 |
| variant_weaker_coarse | coarsevar4 | 0.460 | 0.490 | 0.470 | 0.596 | 0.231 | 1.000 | 0.002 |
| variant_weaker_coarse | coarsevar8 | 0.229 | 0.380 | 0.470 | 0.596 | 0.231 | 1.000 | -0.202 |
| variant_weaker_no_transmittance | notrans | 0.390 | 0.556 | 0.432 | 0.328 | 0.310 | 0.621 | -0.329 |
| variant_weaker_noise | noise0p5 | 0.070 | 0.246 | 0.381 | 0.432 | 0.153 | 0.621 | -0.633 |
| variant_weaker_noise | noise1 | -0.037 | 0.166 | 0.263 | 0.270 | 0.154 | 0.621 | -0.767 |
| variant_weaker_noise | noise2 | 0.091 | 0.103 | 0.012 | 0.027 | 0.034 | 1.000 | -0.841 |
| variant_weaker_noise | rand | 0.144 | 0.016 | 0.017 | 0.024 | -0.008 | 1.000 | -1.235 |
