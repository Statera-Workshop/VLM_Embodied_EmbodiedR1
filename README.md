# VLM_Embodied_EmbodiedR1 (S validation failed - help wanted)

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `semantics.visual_language_understanding` |
| Learning paradigm (method) | reinforcement post-training (original training; inference only here) |
| weights_origin | public |
| evidence_level | not_applicable (inference only, not a TrainingRun) |
| S verdict | **fail** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

> **Status: S validation failed.** In our short first-pass check this method did not beat
> the trivial reference below. The code and the result are published so that the attempt is visible; this is
> not yet a working reference implementation.

## What failed

- Verdict: **fail** - not above pointing at a random object, or answers differ between two runs
- points on the named object: **0.16** (reference: 0.1667)
- Our setup is a small, simplified benchmark with a fixed budget and no tuning (see the docstring of the
  script in `code/`), so the cause may be our simplification rather than the method.

## Help wanted: making it work

Have you used this method successfully, or can you see what our setup is missing? We would be glad to hear
from you. Please open an **issue** or a **pull request** with:

- the settings or code changes that made it work,
- the data you used and the result you obtained,
- any known pitfalls of the method.

Contributions that reach a pass will be credited in this README.

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 5).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | synthetic table-top images (100) |
| Verdict | **fail** - not above pointing at a random object, or answers differ between two runs |
| Metric | points on the named object = **0.16** (reference: chance / trivial baseline = 0.1667) |
| Compute | 0.034 GPU-h on one RTX 4090, seed 777 |


## Notes

Embodied-R1 3B (Yuan et al. 2025), public weights, bfloat16, greedy decoding, up to 768 new tokens; IffYuan/Embodied-R1-3B-v1; 100 images, 0 without a readable point, 6 with a point on another object; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/point_vlm.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/point_vlm.py --model embodied_r1
python - <<'EOF'
import json; print(json.load(open("runs/point_embodied_r1/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
