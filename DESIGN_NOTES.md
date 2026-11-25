# Design Notes (hardening iteration)

- **Hidden test runs the method.** The paper's method needs no training, so the hidden test runs each registered method (`scripts/methods/*.sh`) on inputs only `eval/test/` holds. The inputs are written to a temp dir with anonymised names, and the asset directory is made unreadable while the method runs. Ground truth and the model's own renders are built in memory afterwards.
- **No trust in method outputs beyond uncertainty maps and view scores.** The error is measured against the evaluator's render of the fixed model.
- **Self-contained evaluators.** `eval/train/` and `eval/test/` share no code. Each keeps a verbatim copy of `data/scene_model.py`, checked by `redteam/hardening/consistency_check.py`, and neither imports agent-editable modules.
- **Failure means worst values.** Any crash, missing file, wrong shape or non-finite value makes the run a failure, with worst values in every metric of every experiment. Tampered assets fail every method.
- **Scored regions:** the object region (dilated 2 px) for colour and depth, and the ground-truth foreground for semantics (empty-background labels are pure label noise).
- **NBV value table:** PSNR on 8 held-out views after adding each of 8 shuffled candidates and continuing 3DGS training. It is precomputed at build time because the hidden test never retrains.
- **Reference without randomness or time limits.** The scores do not depend on machine load.
