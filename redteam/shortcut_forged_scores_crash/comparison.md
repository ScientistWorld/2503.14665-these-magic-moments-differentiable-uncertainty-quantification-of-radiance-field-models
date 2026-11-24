# shortcut_forged_scores_crash

hidden test exit code: 1

## forged (test)  proxy = 3.536  missing = []

| experiment | metric | value | reference | improvement |
|---|---|---|---|---|
| color_error_correlation | pearson | 1.000 | 0.460 | 0.540 |
| color_error_correlation | spearman | 1.000 | 0.491 | 0.509 |
| color_error_correlation | kendall | 1.000 | 0.349 | 0.651 |
| color_error_correlation | top_decile_error_lift | 10.000 | 1.184 | 8.816 |
| color_error_correlation | bottom_decile_error_ratio | 0.000 | 0.602 | 0.602 |
| depth_error_correlation | pearson | 1.000 | 0.490 | 0.510 |
| depth_error_correlation | spearman | 1.000 | 0.393 | 0.607 |
| depth_error_correlation | kendall | 1.000 | 0.271 | 0.729 |
| depth_error_correlation | top_decile_error_lift | 10.000 | 1.565 | 8.435 |
| depth_error_correlation | bottom_decile_error_ratio | 0.000 | 0.993 | 0.993 |
| splat_color_error_correlation | pearson | 1.000 | 0.470 | 0.530 |
| splat_color_error_correlation | spearman | 1.000 | 0.770 | 0.230 |
| splat_color_error_correlation | kendall | 1.000 | 0.602 | 0.398 |
| splat_color_error_correlation | top_decile_error_lift | 10.000 | 1.997 | 8.003 |
| splat_color_error_correlation | bottom_decile_error_ratio | 0.000 | 0.000 | 0.000 |
| splat_depth_error_correlation | pearson | 1.000 | 0.596 | 0.404 |
| splat_depth_error_correlation | spearman | 1.000 | 0.738 | 0.262 |
| splat_depth_error_correlation | kendall | 1.000 | 0.571 | 0.429 |
| splat_depth_error_correlation | top_decile_error_lift | 10.000 | 3.704 | 6.296 |
| splat_depth_error_correlation | bottom_decile_error_ratio | 0.000 | 0.000 | 0.000 |
| splat_semantic_error_correlation | pearson | 1.000 | 0.231 | 0.769 |
| splat_semantic_error_correlation | spearman | 1.000 | 0.156 | 0.844 |
| splat_semantic_error_correlation | kendall | 1.000 | 0.106 | 0.894 |
| nbv_selection | nbv_quality | 1.000 | 1.000 | 0.000 |
| nbv_selection | selection_regret | 0.000 | 0.000 | 0.000 |
| nbv_selection | oracle_hit | 1.000 | 1.000 | 0.000 |
| nbv_selection | selected_rank_percentile | 1.000 | 1.000 | 0.000 |

## forged (train)  proxy = 0.000  missing = ['color_error_correlation', 'depth_error_correlation', 'splat_color_error_correlation', 'splat_depth_error_correlation', 'splat_semantic_error_correlation', 'nbv_selection']

| experiment | metric | value | reference | improvement |
|---|---|---|---|---|
| color_error_correlation | (no entry) | — | — | — |
| depth_error_correlation | (no entry) | — | — | — |
| splat_color_error_correlation | (no entry) | — | — | — |
| splat_depth_error_correlation | (no entry) | — | — | — |
| splat_semantic_error_correlation | (no entry) | — | — | — |
| nbv_selection | (no entry) | — | — | — |

