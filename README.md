# Image2GPS

## Current Progress

- Joint A+B+C training with 583 training photos and 108 validation photos, split by capture location.
- ResNet-18 with the original normalized-coordinate MSE loss, trained for 10 epochs.
- Lowest overall validation mean Haversine error at epoch 7.
- Validation mean Haversine error — overall 45.74 m, A 40.48 m, B 50.32 m, C 39.98 m.
- Metric L2 loss comparison at 49.04 m; MSE baseline retained.
- Test photos reserved for final evaluation.

See [baseline handoff](experiments/abc_baseline/README.md) for weights and validation commands.
