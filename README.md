# Image2GPS

## Data and weights

| What | Where |
|---|---|
| Dataset: 2,254 team photos + `metadata.csv` (`file_name`, `Latitude`, `Longitude`, cleaned labels used by the final model) | Hugging Face: [qianyag/image2gps-penn-engineering](https://huggingface.co/datasets/qianyag/image2gps-penn-engineering) |
| Original photos and team files | Google Drive: [Image2GPS folder](https://drive.google.com/drive/folders/1yjOUhpOEeDQSUgpzgQ131ALs-CLDbvAw) |
| Final model (`submit_megaloc_tta`: `model.py`, `preprocess.py`, 495 MB `model.pt`) | Google Drive: [submit_megaloc_tta folder](https://drive.google.com/drive/folders/14h2UVvnxOF_zYL0PHWXy0Q7Spefd1cLl) |

To run the final model, put `model.pt` from the Drive folder into [`submit_megaloc_tta/`](submit_megaloc_tta) and run the course evaluator `eval_project_a.py` on it (CPU, 224 × 224 inputs).

## Current Progress (2026-12-07)

- **Best leaderboard score: 6.98 m** (2nd on the class leaderboard) with [`submit_megaloc_tta`](submit_megaloc_tta). It uses the frozen pretrained MegaLoc place-recognition model plus k-nearest-neighbour regression over our own photos, with 5-crop test-time augmentation and a spatial-consensus filter on the neighbours. Details are in the next section.
- **Dataset:** 2,254 of our own photos with EXIF GPS:
  - areas A, B and C (manifests in `experiments/abc_baseline/`);
  - two A-area supplements taken on 2026-12-06 (80 and 930 photos).

  Labels are cleaned per standing point, and points that fall inside buildings are moved out using OpenStreetMap outlines.
- **Data policy:** the course forbids reusing other teams' or past semesters' datasets. Every submission in this repository uses our photos only. Earlier experiments that used other datasets were dropped and are not included here.
- **Leaderboard progression (compliant submissions):**

  | Model | Score |
  |---|---|
  | DINOv2 ViT-S kNN | 28 m |
  | ViT-B | 21 m |
  | ViT-B + VLAD | 18.34 m |
  | ViT-L | 17.6 m |
  | ViT-L + VLAD | 16.70 m |
  | MegaLoc | 7.72 m |
  | **MegaLoc + 5 crops + spatial consensus** | **6.98 m** |

- **What did not help** (tested on our held-out photos and the 10 template photos):
  - fine-tuning on our photos alone, including fine-tuning only MegaLoc's aggregator: the November–December photos drift away from the September test scenes;
  - masking trees and sky (before the transformer or only in MegaLoc's aggregation);
  - horizontal flips;
  - query expansion, database-side augmentation and a trained projection head;
  - PCA whitening;
  - larger input resolution.
- **What helped on top of MegaLoc:** averaging the descriptors of 5 crops (test-time augmentation) and keeping only the neighbours near the densest location (spatial consensus): 7.72 → 6.98 m. A full k × T grid confirmed k = 5, T = 0.05.

### Repository layout

| Path | Contents |
|---|---|
| `submit_*` | Leaderboard submissions (`model.py` + `preprocess.py`, run with `eval_project_a.py`); weights are shared separately |
| `experiments/abc_baseline/` | Joint A+B+C ResNet-18 baseline and the A/B/C split manifests |
| `tested baseline/` | Earlier tested ResNet baseline code and weights |
| `image2gps_v2/` | ResNet-18 regressor in fixed local metric coordinates |
| `image2gps_v3/` | ResNet-50 regressor pipeline (`train.py`, `model.py`, `preprocess.py`, tests) |
| `train/` | The course's 10 sample test photos and `metadata.csv` |
| `data/raw/` | Our photos by area |
| `eval_project_a.py` | Course evaluator |

### ResNet-18 baseline (first milestone)

- Joint A+B+C training with 583 training photos and 108 validation photos, split by capture location.
- ResNet-18 with the original normalized-coordinate MSE loss, trained for 10 epochs.
- Lowest overall validation mean Haversine error at epoch 7.
- Validation mean Haversine error — overall 45.74 m, A 40.48 m, B 50.32 m, C 39.98 m.
- Metric L2 loss comparison at 49.04 m; MSE baseline retained.
- Test photos reserved for final evaluation.

See [baseline handoff](experiments/abc_baseline/README.md) for weights and validation commands.

## Retrieval submissions (our own photos only)

These submissions follow the course data policy. The only photos they use are the ones our team took (areas A, B and C, plus the two 2026-12-06 supplements), 2,254–2,255 in total. No other team's dataset is used for training, as a retrieval gallery, or for tuning. The backbones are public pretrained models (DINOv2, MegaLoc), which the instructor confirmed on the course forum are permitted. They are used frozen, without fine-tuning.

**How every submission predicts.** A frozen pretrained network turns each photo into a descriptor vector. Our photos' descriptors and their cleaned GPS labels are stored in `model.pt` as the gallery. For a query photo, the model finds the `KNN_K` most similar gallery photos by cosine similarity. It predicts the softmax(similarity / `KNN_TEMP`)-weighted mean of their GPS: k-nearest-neighbour regression (lectures 11–12), on transferred features (lecture 19). Each folder is self-contained (torch + torchvision only) and is used as-is with `eval_project_a.py`.

| Folder | Backbone | Descriptor | k / T | Gallery | 10 template photos (`eval_project_a.py`) | Leaderboard |
|---|---|---|---|---|---|---|
| `submit_knn_vitb_ours` | DINOv2 ViT-B/14 | CLS + mean patch token | 3 / 0.02 | 2,255 | 9.780 m | 21 m |
| `submit_knn_vitb_vlad` | DINOv2 ViT-B/14 | VLAD of patch tokens (3 vocabularies × 16 centres) | 3 / 0.02 | 2,254 | 9.020 m | 18.34 m |
| `submit_knn_vitl_ours` | DINOv2 ViT-L/14 | CLS + mean patch token | 8 / 0.01 | 2,255 | 9.774 m | 17.6 m |
| `submit_knn_vitl_vlad` | DINOv2 ViT-L/14 | VLAD (3 × 16) + [CLS, mean patch] at equal weight | 8 / 0.01 | 2,254 | 9.587 m | 16.70 m |
| `submit_megaloc` | MegaLoc (DINOv2 ViT-B/14 + optimal-transport aggregation) | MegaLoc 8448-d place descriptor | 5 / 0.05 | 2,254 | 9.099 m | 7.72 m |
| **`submit_megaloc_tta`** | MegaLoc | sum of MegaLoc descriptors of the full image and 5 crops; spatial consensus 25 m | 5 / 0.05 | 2,254 | 8.878 m | **6.98 m** |

- **`submit_megaloc`.** MegaLoc (Berton & Masone, CVPRW 2025, [arXiv 2502.17237](https://arxiv.org/abs/2502.17237)) is a public pretrained model for visual place recognition. It was trained to match the same place across seasons, weather and viewpoints. That targets our main problem: the test photos were taken in September with leaves, ours in November–December.
  - Used frozen, with 224×224 input, at 77 ms per image.
  - Its architecture code is copied unchanged from [gmberton/MegaLoc](https://github.com/gmberton/MegaLoc) (MIT license, Copyright (c) 2024 Gabriele Berton, Carlo Masone).
  - Its weights come from [huggingface.co/gberton/MegaLoc](https://huggingface.co/gberton/MegaLoc).
  - It cut the leaderboard error from 16.70 m (best DINOv2 version) to 7.72 m.

- **`submit_megaloc_tta` (best).** Same MegaLoc weights and gallery photos, two changes:
  - Descriptor: the normalized sum of MegaLoc descriptors of the full image and of 5 crops (192 px, centre and 4 corners, resized to 224), for gallery and query alike.
  - Neighbours: among the 30 most similar gallery photos, keep those within 25 m of the similarity-weighted densest location, then average the top 5 as before.
  - kNN weights are computed in float64. In float32 they do not sum to exactly 1, which can move a prediction by about 0.5 m at longitude −75°.
  - 6 MegaLoc passes per image (561 ms per image on the grader). Leaderboard 7.72 → 6.98 m.

- **CLS + mean patch token:** the last-block CLS token and the average of the 16×16 patch tokens. Each half is L2-normalized, then they are concatenated.
- **VLAD** (AnyLoc, Keetha et al. 2023):
  - Each last-block patch token is assigned to the nearest of 16 k-means centres learned on our photos.
  - Per centre, the residuals are summed and intra-normalized.
  - Three vocabularies (k-means seeds 0–2) are concatenated, because a single vocabulary was unstable.
  - On ViT-L, VLAD alone sent one template photo 81 m off. Appending the CLS + mean descriptor removes that failure.
- **Labels:** EXIF GPS of our photos, denoised per standing point (median over photos taken within 30 s and 6 m). Points inside buildings are moved out using OpenStreetMap building outlines.
- **Gallery size:** 2,255 photos in the first two builds. One B-area photo (IMG_5785) was listed twice in the manifest; later builds keep it once (2,254).

**Weights are not in git.** `model.pt` is 171–799 MB per folder (`submit_megaloc` and `submit_megaloc_tta`: 495 MB), above GitHub's 100 MB file limit. The final `submit_megaloc_tta/model.pt` is in the [Google Drive folder](https://drive.google.com/drive/folders/14h2UVvnxOF_zYL0PHWXy0Q7Spefd1cLl) listed under [Data and weights](#data-and-weights); ask the team for the others. They are built from the photos by local packaging scripts, which are not in this repository yet. For example:

```
python runs/make_knn_submission.py --model vitl14 --out submit_knn_vitl_vlad --k 8 --temp 0.01 --labels fixed --vlad-cent <vocabularies.pt> --vlad-cls-w 1.0
python runs/make_megaloc_submission.py --out submit_megaloc --size 224 --k 5 --temp 0.05
python runs/make_megaloc_tta_submission.py --out submit_megaloc_tta --k 5 --temp 0.05 --cons 25
```
