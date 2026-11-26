# Joint ResNet-18 MSE baseline

Best checkpoint from epoch 7 of the 10-epoch joint MSE run. Configuration and train-only GPS normalization are in run_config.json. Fixed manifests include all splits; validation loads only the 108 validation images.

Weights version: abc-baseline-v1. Download best_model.pth from the draft release with that tag after release publication. Keep the weight beside this README. Verify its SHA-256 against weights.sha256.

From the repository root:

```bash
python -m pip install torch torchvision pandas numpy scikit-learn
gh release download abc-baseline-v1 --repo Diara0430/CIS-5190-Final-Project --pattern best_model.pth --dir experiments/abc_baseline
python experiments/abc_baseline/validate.py
```

Place original photos at raw_photos/A, raw_photos/B, and raw_photos/C, matching original_path in the manifests. Existing data/raw/B photos can be made available with a local raw_photos/B symlink. No photos or weights are duplicated in git.

Validation reuses tested baseline/model.py and eval_project_a.py, applies the saved training normalization, and reports overall and per-area mean Haversine distance. Expected rounded means: overall 45.74 m, A 40.48 m, B 50.32 m, C 39.98 m. A compatible CPU PyTorch environment matching run_config.json reproduces the saved results. validation_predictions_reproduced.csv and validation_summary_reproduced.csv are generated locally.

training_source.py preserves the actual run script for provenance; historical comparison inputs referenced there belong to the local experiment archive. The supported handoff command is validate.py.
