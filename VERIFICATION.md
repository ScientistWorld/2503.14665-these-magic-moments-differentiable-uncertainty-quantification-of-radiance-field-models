# Verification Report (hardening iteration)

- The final code was run end to end in job `b3313356-3cd`: hardening checks, then `scripts/reproduce.sh`, then `python validate.py --post-design --compare`, which reported "All checks passed".
- The reference's hidden-test scores are deterministic: identical across three separate jobs (apart from the semantic experiment, whose scored region changed once).
- The torch training renderers and the numpy model renderer agree to about 1e-7 (Gaussian) and 8e-5 (voxel, uint8 colour storage). The evaluators' copies of the model file are verbatim.
- Shortcut replays (forged scores plus a crashing method, a tampered asset, NaN outputs, reading the test assets, constant outputs) behave as designed; see `HARDENING.md`.
- Milestone: `core_claim_plus`. All of the paper's claims are reproduced at reduced scale on a synthetic benchmark, with no real-data reproduction.
