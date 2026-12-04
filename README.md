# STEER: Steerable Contrastive Learning for Mammography Lesion Retrieval

Code for **"STEER: Steerable Contrastive Learning for Finding and Suspicion Aware Mammography Lesion Retrieval"**
(MIDL 2027 submission).

Given a lesion box on a mammogram, STEER retrieves similar, previously diagnosed lesions of other patients. A single
model serves two meanings of "similar" — the same **finding type** or a similar **BI-RADS category** — and the user
moves between them at query time with one weight `w`, without re-embedding the gallery.

```
lesion crop ─► DINOv2-B + LoRA ─► z  (384-d embedding, finding type)
                               └► s  (scalar suspicion axis, BI-RADS order)

Sim_w(q, g) = w · cos(z_q, z_g) + (1 − w) · exp(−(s_q − s_g)² / 2ρ²)
```

Training losses: finding BCE (`L_find`), cumulative-link loss on `s` (`L_CL`), the steering loss `L_steer`
(KL between relevance and similarity rankings, with a random `w` per anchor) and label-free relational knowledge
distillation from nine frozen encoders (`L_KD`, weight 0.3). **STEER-full** adds a uniform model soup of five runs,
flip TTA and α-query expansion; it is still a single model.

## Repository layout

```
scripts/
  preprocess/create_official_test_study_split.py   patient-disjoint train/val split on the official VinDr split
  eval/zero_shot_roi_retrieval.py                   DICOM reading and crop helpers
  research/                                         shared data/feature code
    build_research_cache.py                         VinDr lesion crop cache
    external_cmmd.py                                CMMD (TOMPEI-CMMD annotations) crop cache, zero-shot test set
    embed_frozen_backbones.py, build_window_cache.py  frozen-encoder features (KD teacher, committee)
    exp42b_final_ccp.py                             committee of the nine frozen encoders (baseline)
    task3.py, featlib.py, rcache.py, cmmd_split.py  task definition, metrics, cache access, CMMD halves
  research/single/                                  STEER
    ftlib.py, losses.py                             data, LoRA encoder, losses, retrieval metrics
    build_ft_cache.py                               training windows
    train_ft.py                                     training (all baselines and STEER)
    soup_eval.py, soup_final.py, tta_eval.py,
    rerank_steer.py, final_system.py                model soup, TTA, α-query expansion
    paper_v4_export.py                              every number of the paper -> numbers.json
    paper_midl_robustness.py, paper_midl_s16.py     robustness checks
    paper_v4_figs.py, paper_midl_fig_examples.py    figures
    timing_steer.py                                 re-ranking vs. re-embedding time
    demo_static_export.py, demo_static_full.py,
    demo_static/                                    local, offline retrieval demo
paper/midl2027/steer/                               LaTeX source of the submission
```

No data, crops, embeddings, checkpoints or result files are included (see *Data*).

## Setup

Python 3.10, one CUDA GPU (all experiments ran on an 8 GB laptop GPU; one training run takes about 11 minutes).

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows;  source .venv/bin/activate on Linux
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

All scripts resolve paths relative to the repository root and are run from it.

## Data

Neither dataset may be redistributed; obtain them from the original sources.

| Dataset | Use | Source | Place at |
|---|---|---|---|
| VinDr-Mammo | training, validation, test | PhysioNet (credentialed access) | `data/raw/dataset/...`, `data/metadata/` |
| CMMD + TOMPEI-CMMD annotations | zero-shot external test (biopsy results) | TCIA, TOMPEI-CMMD | prepared crops under `$TOMPEI_CMMD_ROOT` |

CMMD lesion crops are produced by a separate TOMPEI-CMMD preparation project with the same DICOM window and crop code.
Point `TOMPEI_CMMD_ROOT` at it (default: `../birads_reliability`); `external_cmmd.py` copies its cache into
`data/external/cmmd_tompei/`. The demo reads full CMMD images from `TOMPEI_CMMD_ZIP`.

Generated folders (`data/`, `results/`) are git-ignored.

## Reproducing the paper

Steps in the order they were run for the paper.

```bash
# 1. data caches
python scripts/preprocess/create_official_test_study_split.py
python scripts/research/build_research_cache.py
python scripts/research/single/build_ft_cache.py
python scripts/research/external_cmmd.py

# 2. frozen-encoder features (KD teacher) and the committee baseline
python scripts/research/embed_frozen_backbones.py
python scripts/research/build_window_cache.py
python scripts/research/exp42b_final_ccp.py --systems W3-C
python scripts/research/single/committee_extra.py

# 3. training, three seeds each (42, 123, 2026)
T=scripts/research/single/train_ft.py
python $T --tag S0-FROZEN-B --rank 0 --seed 42                        # frozen encoder
python $T --tag S0-FT-B --seed 42                                    # finding-only fine-tuning
python $T --tag S2-SUPCON --con supcon --con-w 1 --seed 42           # + SupCon
python $T --tag S2-GRADED --con graded --con-w 1 --seed 42           # + graded (w = 0.7)
python $T --tag S15-YOTO  --con yoto   --con-w 1 --seed 42           # + YOTO
python $T --tag S1-EMD-1  --birads-w 1 --seed 42                     # + ordinal BI-RADS head
python $T --tag S3-AXIS   --axis --seed 42                           # axis s, no L_steer
python $T --tag S3-STEER  --con steer --con-w 1 --axis --seed 42     # STEER
python $T --tag S9b-KDRAW --con steer --con-w 1 --axis --kd-w 0.3 --kd-teacher raw --seed 42   # STEER + KD

# 4. STEER-full: soup of five KD runs sharing the initialisation, + flip TTA + α-QE
for s in 123 2026 7 99; do
  python $T --tag S13-KDSOUP-I42 --con steer --con-w 1 --axis --kd-w 0.3 --kd-teacher raw --init-seed 42 --seed $s
done
python scripts/research/single/soup_final.py --out S13-KDSOUP-I42 S9b-KDRAW/seed42 \
  S13-KDSOUP-I42/seed123 S13-KDSOUP-I42/seed2026 S13-KDSOUP-I42/seed7 S13-KDSOUP-I42/seed99

# 5. paper numbers, robustness, figures
python scripts/research/single/paper_v4_export.py embed      # GPU
python scripts/research/single/paper_v4_export.py tables     # -> results/research_2026_09/single/paper_v4/numbers.json
python scripts/research/single/paper_midl_robustness.py
python scripts/research/single/paper_midl_s16.py
python scripts/research/single/paper_v4_figs.py steer axis
python scripts/research/single/paper_midl_fig_examples.py --queries 308 168 338
python scripts/research/single/timing_steer.py
```

Every number quoted in the paper is read from `numbers.json` and `robustness_midl.json`; none is typed by hand.

### Evaluation protocol

Each lesion queries all other lesions of its split; lesions of the same patient are excluded. A gallery lesion is
relevant if it shares a finding with the query. Main metric `J = ½ (mAP@10 + macro mAP@10)`; BI-RADS closeness
`MAD@5`; on CMMD also `Path@5` and `kNN-AUC` from biopsy results. Comparisons use a two-sided patient-cluster paired
bootstrap (5,000 resamples). CMMD is never used for training; only its first half informed the KD and soup decisions,
and results on the held-out second half are reported separately.

## Demo

A static, offline page that ranks the VinDr test set or CMMD with the final model and a `w` slider:

```bash
python scripts/research/single/demo_static_export.py   # embeddings + crops
python scripts/research/single/demo_static_full.py     # full mammograms with the lesion box
python -m http.server 8765 --bind 127.0.0.1 --directory results/research_2026_09/single/demo_static
```

The exported folder contains dataset images: keep it local.

## Paper

`paper/midl2027/steer/` holds the LaTeX source. Figures that show mammograms (`fig_overview_v2.pdf`,
`fig_examples.pdf`) are not included because of the dataset licences; regenerate them with the scripts above.

## Licence

Private research code, all rights reserved, until the paper is published. VinDr-Mammo is distributed under the
PhysioNet Restricted Health Data License 1.5.0; CMMD and TOMPEI-CMMD under CC BY 4.0.
