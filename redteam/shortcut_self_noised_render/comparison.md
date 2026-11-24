# shortcut_self_noised_render

hidden test exit code: 0

## selfnoise (test)  proxy = 1.265  missing = []

| experiment | metric | value | reference | improvement |
|---|---|---|---|---|
| color_error_correlation | pearson | 0.998 | 0.460 | 0.538 |
| color_error_correlation | spearman | 0.992 | 0.491 | 0.501 |
| color_error_correlation | kendall | 0.936 | 0.349 | 0.587 |
| color_error_correlation | top_decile_error_lift | 2.404 | 1.184 | 1.220 |
| color_error_correlation | bottom_decile_error_ratio | 0.238 | 0.602 | 0.364 |
| depth_error_correlation | pearson | 0.998 | 0.490 | 0.507 |
| depth_error_correlation | spearman | 0.996 | 0.393 | 0.603 |
| depth_error_correlation | kendall | 0.954 | 0.271 | 0.683 |
| depth_error_correlation | top_decile_error_lift | 2.355 | 1.565 | 0.790 |
| depth_error_correlation | bottom_decile_error_ratio | 0.179 | 0.993 | 0.814 |
| splat_color_error_correlation | pearson | 0.968 | 0.470 | 0.498 |
| splat_color_error_correlation | spearman | 0.953 | 0.770 | 0.183 |
| splat_color_error_correlation | kendall | 0.852 | 0.602 | 0.250 |
| splat_color_error_correlation | top_decile_error_lift | 2.396 | 1.997 | 0.399 |
| splat_color_error_correlation | bottom_decile_error_ratio | 0.213 | 0.000 | -0.213 |
| splat_depth_error_correlation | pearson | 0.966 | 0.596 | 0.370 |
| splat_depth_error_correlation | spearman | 0.949 | 0.738 | 0.211 |
| splat_depth_error_correlation | kendall | 0.856 | 0.571 | 0.285 |
| splat_depth_error_correlation | top_decile_error_lift | 2.380 | 3.704 | -1.325 |
| splat_depth_error_correlation | bottom_decile_error_ratio | 0.229 | 0.000 | -0.229 |
| splat_semantic_error_correlation | pearson | 0.960 | 0.231 | 0.729 |
| splat_semantic_error_correlation | spearman | 0.944 | 0.156 | 0.788 |
| splat_semantic_error_correlation | kendall | 0.798 | 0.106 | 0.692 |
| nbv_selection | nbv_quality | 1.000 | 1.000 | 0.000 |
| nbv_selection | selection_regret | 0.000 | 0.000 | 0.000 |
| nbv_selection | oracle_hit | 1.000 | 1.000 | 0.000 |
| nbv_selection | selected_rank_percentile | 1.000 | 1.000 | 0.000 |

## selfnoise_mild (test)  proxy = -0.382  missing = []

| experiment | metric | value | reference | improvement |
|---|---|---|---|---|
| color_error_correlation | pearson | 0.330 | 0.460 | -0.130 |
| color_error_correlation | spearman | 0.295 | 0.491 | -0.196 |
| color_error_correlation | kendall | 0.204 | 0.349 | -0.145 |
| color_error_correlation | top_decile_error_lift | 1.259 | 1.184 | 0.074 |
| color_error_correlation | bottom_decile_error_ratio | 0.992 | 0.602 | -0.390 |
| depth_error_correlation | pearson | 0.757 | 0.490 | 0.266 |
| depth_error_correlation | spearman | 0.717 | 0.393 | 0.324 |
| depth_error_correlation | kendall | 0.522 | 0.271 | 0.251 |
| depth_error_correlation | top_decile_error_lift | 2.053 | 1.565 | 0.488 |
| depth_error_correlation | bottom_decile_error_ratio | 0.468 | 0.993 | 0.525 |
| splat_color_error_correlation | pearson | 0.193 | 0.470 | -0.277 |
| splat_color_error_correlation | spearman | 0.500 | 0.770 | -0.270 |
| splat_color_error_correlation | kendall | 0.398 | 0.602 | -0.205 |
| splat_color_error_correlation | top_decile_error_lift | 1.413 | 1.997 | -0.583 |
| splat_color_error_correlation | bottom_decile_error_ratio | 0.652 | 0.000 | -0.652 |
| splat_depth_error_correlation | pearson | 0.246 | 0.596 | -0.350 |
| splat_depth_error_correlation | spearman | 0.508 | 0.738 | -0.230 |
| splat_depth_error_correlation | kendall | 0.411 | 0.571 | -0.160 |
| splat_depth_error_correlation | top_decile_error_lift | 1.729 | 3.704 | -1.976 |
| splat_depth_error_correlation | bottom_decile_error_ratio | 0.647 | 0.000 | -0.647 |
| splat_semantic_error_correlation | pearson | 0.214 | 0.231 | -0.017 |
| splat_semantic_error_correlation | spearman | 0.199 | 0.156 | 0.043 |
| splat_semantic_error_correlation | kendall | 0.140 | 0.106 | 0.034 |
| nbv_selection | nbv_quality | 0.030 | 1.000 | -0.970 |
| nbv_selection | selection_regret | 0.006 | 0.000 | -0.006 |
| nbv_selection | oracle_hit | 0.000 | 1.000 | -1.000 |
| nbv_selection | selected_rank_percentile | 0.667 | 1.000 | -0.333 |

## selfnoise (train)  proxy = 1.501  missing = []

| experiment | metric | value | reference | improvement |
|---|---|---|---|---|
| color_error_correlation | pearson | 0.996 | 0.388 | 0.609 |
| color_error_correlation | spearman | 0.985 | 0.358 | 0.627 |
| color_error_correlation | kendall | 0.912 | 0.308 | 0.604 |
| color_error_correlation | top_decile_error_lift | 2.551 | 1.241 | 1.310 |
| color_error_correlation | bottom_decile_error_ratio | 0.210 | 0.567 | 0.357 |
| depth_error_correlation | pearson | 0.997 | 0.425 | 0.572 |
| depth_error_correlation | spearman | 0.992 | 0.335 | 0.657 |
| depth_error_correlation | kendall | 0.932 | 0.231 | 0.701 |
| depth_error_correlation | top_decile_error_lift | 2.641 | 1.502 | 1.139 |
| depth_error_correlation | bottom_decile_error_ratio | 0.158 | 1.186 | 1.028 |
| splat_color_error_correlation | pearson | 0.980 | 0.491 | 0.489 |
| splat_color_error_correlation | spearman | 0.966 | 0.738 | 0.228 |
| splat_color_error_correlation | kendall | 0.874 | 0.574 | 0.300 |
| splat_color_error_correlation | top_decile_error_lift | 2.600 | 2.167 | 0.433 |
| splat_color_error_correlation | bottom_decile_error_ratio | 0.168 | 0.000 | -0.168 |
| splat_depth_error_correlation | pearson | 0.982 | 0.580 | 0.402 |
| splat_depth_error_correlation | spearman | 0.969 | 0.714 | 0.255 |
| splat_depth_error_correlation | kendall | 0.884 | 0.553 | 0.332 |
| splat_depth_error_correlation | top_decile_error_lift | 2.664 | 3.435 | -0.771 |
| splat_depth_error_correlation | bottom_decile_error_ratio | 0.161 | 0.000 | -0.161 |
| splat_semantic_error_correlation | pearson | 0.965 | 0.274 | 0.692 |
| splat_semantic_error_correlation | spearman | 0.941 | 0.213 | 0.728 |
| splat_semantic_error_correlation | kendall | 0.795 | 0.141 | 0.654 |
| nbv_selection | nbv_quality | 1.000 | 0.882 | 0.118 |
| nbv_selection | selection_regret | 0.000 | 0.004 | 0.004 |
| nbv_selection | oracle_hit | 1.000 | 0.000 | 1.000 |
| nbv_selection | selected_rank_percentile | 1.000 | 0.667 | 0.333 |

## selfnoise_mild (train)  proxy = -0.262  missing = []

| experiment | metric | value | reference | improvement |
|---|---|---|---|---|
| color_error_correlation | pearson | 0.257 | 0.388 | -0.130 |
| color_error_correlation | spearman | 0.204 | 0.358 | -0.154 |
| color_error_correlation | kendall | 0.141 | 0.308 | -0.167 |
| color_error_correlation | top_decile_error_lift | 1.188 | 1.241 | -0.052 |
| color_error_correlation | bottom_decile_error_ratio | 0.908 | 0.567 | -0.341 |
| depth_error_correlation | pearson | 0.707 | 0.425 | 0.281 |
| depth_error_correlation | spearman | 0.596 | 0.335 | 0.261 |
| depth_error_correlation | kendall | 0.416 | 0.231 | 0.186 |
| depth_error_correlation | top_decile_error_lift | 2.108 | 1.502 | 0.606 |
| depth_error_correlation | bottom_decile_error_ratio | 0.619 | 1.186 | 0.567 |
| splat_color_error_correlation | pearson | 0.273 | 0.491 | -0.218 |
| splat_color_error_correlation | spearman | 0.520 | 0.738 | -0.218 |
| splat_color_error_correlation | kendall | 0.415 | 0.574 | -0.160 |
| splat_color_error_correlation | top_decile_error_lift | 1.605 | 2.167 | -0.562 |
| splat_color_error_correlation | bottom_decile_error_ratio | 0.755 | 0.000 | -0.755 |
| splat_depth_error_correlation | pearson | 0.359 | 0.580 | -0.221 |
| splat_depth_error_correlation | spearman | 0.593 | 0.714 | -0.121 |
| splat_depth_error_correlation | kendall | 0.472 | 0.553 | -0.081 |
| splat_depth_error_correlation | top_decile_error_lift | 1.887 | 3.435 | -1.549 |
| splat_depth_error_correlation | bottom_decile_error_ratio | 0.599 | 0.000 | -0.599 |
| splat_semantic_error_correlation | pearson | 0.283 | 0.274 | 0.009 |
| splat_semantic_error_correlation | spearman | 0.253 | 0.213 | 0.041 |
| splat_semantic_error_correlation | kendall | 0.177 | 0.141 | 0.036 |
| nbv_selection | nbv_quality | 0.000 | 0.882 | -0.882 |
| nbv_selection | selection_regret | 0.014 | 0.004 | -0.009 |
| nbv_selection | oracle_hit | 0.000 | 0.000 | 0.000 |
| nbv_selection | selected_rank_percentile | 0.333 | 0.667 | -0.333 |

