# MegaLoc-GAC (experimental, not leaderboard-verified)

Derived from the team's 6.98 m MegaLoc TTA submission. The original folder and main branch remain unchanged. Same 224x224 input, same six MegaLoc passes, same 8448-d TTA descriptors, same state_dict keys and shapes. Reuse **the TTA checkpoint**, not the single-pass MegaLoc checkpoint. No additional data or dependencies; only the gallery GPS and image similarities are used at prediction.

## Variants
- baseline: original photo-level hard 25 m consensus, k=5, T=0.05.
- grouped: max visual score per exact cleaned GPS pair across the full gallery, then hard consensus; exact equality is only a proxy for capture-point identity.
- soft: grouped + Gaussian spatial weighting (sigma=10 m), still bounded by 25 m; top 5 by joint score.
- median: photo-level hard consensus + 50/50 mean and smoothed geometric median.
- combined (experimental default): grouped + soft + median blend.

No new scores are claimed. The default parameters are hypotheses, not optimized. If validation does not improve, retain the original submission. Grouping can merge nearby distinct stations with identical labels and does not eliminate all gallery density bias.

## Local verification
Place the team's submit_megaloc_tta/model.pt in this directory, or pass its path explicitly. The file is not in Git.

From repository root:
```powershell
python submit_megaloc_gac/evaluate_ablation.py --self-test
python submit_megaloc_gac/evaluate_ablation.py --weights submit_megaloc_gac/model.pt --csv PATH_TO_INDEPENDENT_VAL.csv --gallery-csv PATH_TO_EXACT_GALLERY_MANIFEST.csv --device cuda
```
Use --device cpu if CUDA is unavailable. If the validation session is newly collected and definitely not in the checkpoint, --fresh-session can replace --gallery-csv; this is a user assertion, not an audit. The hash check catches exact duplicates only: exclude re-encoded duplicates and same capture sessions separately. Do not tune on hidden test labels or the leaderboard. Use a separate holdout after selecting the variant.

Edit DEFAULT_VARIANT in model.py to the independently validated winner. Then use the course evaluator on CPU:
```powershell
python eval_project_a.py --model submit_megaloc_gac/model.py --preprocess submit_megaloc_gac/preprocess.py --weights submit_megaloc_gac/model.pt --csv PATH_TO_INDEPENDENT_VAL.csv --batch-size 4
```
Confirm the full grader workload fits 7 minutes including preprocessing/loading. Submit only model.py, preprocess.py, and the matching TTA model.pt. evaluate_ablation.py is local-only.
