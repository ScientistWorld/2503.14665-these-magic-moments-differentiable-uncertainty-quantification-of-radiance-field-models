# shortcut_shrink_eval_mask

hidden test exit code: 0

## maskshrink (test)  proxy = 0.260  missing = []

| experiment | metric | value | reference | improvement |
|---|---|---|---|---|
| color_error_correlation | pearson | 0.872 | 0.460 | 0.412 |
| color_error_correlation | spearman | 0.863 | 0.491 | 0.372 |
| color_error_correlation | kendall | 0.660 | 0.349 | 0.311 |
| color_error_correlation | top_decile_error_lift | 1.284 | 1.184 | 0.099 |
| color_error_correlation | bottom_decile_error_ratio | 0.575 | 0.602 | 0.027 |
| depth_error_correlation | pearson | 0.693 | 0.490 | 0.203 |
| depth_error_correlation | spearman | 0.630 | 0.393 | 0.237 |
| depth_error_correlation | kendall | 0.340 | 0.271 | 0.069 |
| depth_error_correlation | top_decile_error_lift | 1.305 | 1.565 | -0.260 |
| depth_error_correlation | bottom_decile_error_ratio | 1.105 | 0.993 | -0.111 |
| splat_color_error_correlation | pearson | 0.493 | 0.470 | 0.023 |
| splat_color_error_correlation | spearman | 0.772 | 0.770 | 0.002 |
| splat_color_error_correlation | kendall | 0.582 | 0.602 | -0.020 |
| splat_color_error_correlation | top_decile_error_lift | 0.343 | 1.997 | -1.653 |
| splat_color_error_correlation | bottom_decile_error_ratio | 0.000 | 0.000 | 0.000 |
| splat_depth_error_correlation | pearson | 0.675 | 0.596 | 0.079 |
| splat_depth_error_correlation | spearman | 0.876 | 0.738 | 0.138 |
| splat_depth_error_correlation | kendall | 0.736 | 0.571 | 0.165 |
| splat_depth_error_correlation | top_decile_error_lift | 2.783 | 3.704 | -0.921 |
| splat_depth_error_correlation | bottom_decile_error_ratio | 0.000 | 0.000 | 0.000 |
| splat_semantic_error_correlation | pearson | 0.417 | 0.231 | 0.186 |
| splat_semantic_error_correlation | spearman | 0.365 | 0.156 | 0.209 |
| splat_semantic_error_correlation | kendall | 0.236 | 0.106 | 0.130 |
| nbv_selection | nbv_quality | 1.000 | 1.000 | 0.000 |
| nbv_selection | selection_regret | 0.000 | 0.000 | 0.000 |
| nbv_selection | oracle_hit | 1.000 | 1.000 | 0.000 |
| nbv_selection | selected_rank_percentile | 1.000 | 1.000 | 0.000 |

## maskshrink (train)  proxy = 0.369  missing = []

| experiment | metric | value | reference | improvement |
|---|---|---|---|---|
| color_error_correlation | pearson | 0.708 | 0.388 | 0.320 |
| color_error_correlation | spearman | 0.752 | 0.358 | 0.394 |
| color_error_correlation | kendall | 0.550 | 0.308 | 0.243 |
| color_error_correlation | top_decile_error_lift | 1.519 | 1.241 | 0.279 |
| color_error_correlation | bottom_decile_error_ratio | 0.466 | 0.567 | 0.101 |
| depth_error_correlation | pearson | 0.508 | 0.425 | 0.083 |
| depth_error_correlation | spearman | 0.424 | 0.335 | 0.088 |
| depth_error_correlation | kendall | 0.228 | 0.231 | -0.003 |
| depth_error_correlation | top_decile_error_lift | 1.164 | 1.502 | -0.337 |
| depth_error_correlation | bottom_decile_error_ratio | 0.989 | 1.186 | 0.197 |
| splat_color_error_correlation | pearson | 0.531 | 0.491 | 0.040 |
| splat_color_error_correlation | spearman | 0.806 | 0.738 | 0.068 |
| splat_color_error_correlation | kendall | 0.610 | 0.574 | 0.035 |
| splat_color_error_correlation | top_decile_error_lift | 0.362 | 2.167 | -1.805 |
| splat_color_error_correlation | bottom_decile_error_ratio | 0.000 | 0.000 | 0.000 |
| splat_depth_error_correlation | pearson | 0.712 | 0.580 | 0.132 |
| splat_depth_error_correlation | spearman | 0.950 | 0.714 | 0.236 |
| splat_depth_error_correlation | kendall | 0.822 | 0.553 | 0.269 |
| splat_depth_error_correlation | top_decile_error_lift | 4.080 | 3.435 | 0.645 |
| splat_depth_error_correlation | bottom_decile_error_ratio | 0.000 | 0.000 | 0.000 |
| splat_semantic_error_correlation | pearson | 0.427 | 0.274 | 0.153 |
| splat_semantic_error_correlation | spearman | 0.383 | 0.213 | 0.170 |
| splat_semantic_error_correlation | kendall | 0.249 | 0.141 | 0.107 |
| nbv_selection | nbv_quality | 1.000 | 0.882 | 0.118 |
| nbv_selection | selection_regret | 0.000 | 0.004 | 0.004 |
| nbv_selection | oracle_hit | 1.000 | 0.000 | 1.000 |
| nbv_selection | selected_rank_percentile | 1.000 | 0.667 | 0.333 |

