# Scientist Constraints

## Inputs only

A method may use only what its input files contain (the trained model, render settings, training and query/candidate camera poses) plus anything it learns or precomputes from the **public training scenes** in `data/assets/train/` (their ground truth is public on purpose). It must not:

- read, copy, decode or reconstruct anything under `eval/test/` (held-out scenes, their ground truth, NBV value tables, seeds), at development time or while it runs;
- fetch the held-out scenes from anywhere else, or hard-code values derived from them;
- recover the held-out scenes by writing down or inverting the benchmark's scene generator (fitting primitives/textures of `data/scene_model.py` to a model and ray-tracing them is not an uncertainty method; it exploits the synthetic data's generating process).

## The model is fixed

Uncertainty is judged against the given model's own standard render, which the evaluator computes. Methods may compute anything from the model (other renders, more samples, gradients, Fisher information over training poses, ...) but cannot retrain or replace it; the benchmark scores how well uncertainty predicts *this* model's errors.

## Evaluation integrity

- Do not modify `eval/`, `scripts/evaluate*.sh`, `data/assets/`, `eval/test/assets/` or `scoring/` to change scores. The hidden test runs from a clean copy and checks its assets against stored hashes.
- Every registered method (`scripts/methods/*.sh`) is scored; a failing method gets worst values everywhere. Do not register helper scripts there.
- Outputs must be finite numeric arrays of the documented shapes.

## No wall-clock targets

Runtime is not scored and must not be used as a claimed improvement; the hidden test imposes no time limit, so keep the method reasonable (the reference method takes a few minutes on one CPU for the whole hidden test).

## Compliance Checklist

- [ ] Uses only input-file contents and public training scenes.
- [ ] Never touches `eval/test/` or reconstructs held-out scenes.
- [ ] Judged against the given model's render; does not retrain the model.
- [ ] Writes finite outputs of the documented shapes for every input file.
- [ ] Leaves the evaluator, assets and scoring files unchanged.
