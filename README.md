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
metadata/cmmd_tompei/                               CMMD image and lesion-box manifests (CC BY 4.0, see Data)
scripts/
  preprocess/audit_dataset.py, create_splits.py     VinDr annotation audit and patient-level split
  preprocess/create_official_test_study_split.py   patient-disjoint train/val split on the official VinDr split
  eval/zero_shot_roi_retrieval.py                   DICOM reading and crop helpers
  research/                                         shared data/feature code
    build_research_cache.py                         VinDr lesion crop cache
    build_cmmd_cache.py                             CMMD crop cache + frozen features from the TCIA download
    external_cmmd.py                                CMMD test set (label mapping, cache access)
    embed_frozen_backbones.py, build_window_cache.py,
    window_bins.py                                  frozen-encoder features (KD teacher, committee)
    exp42b_final_ccp.py                             committee of the nine frozen encoders (baseline)
    build_perturbed_cache.py                        user-like query boxes (box-robustness test)
    task3.py, featlib.py, rcache.py, cmmd_split.py  task definition, metrics, cache access, CMMD halves
  research/single/                                  STEER
    ftlib.py, losses.py                             data, LoRA encoder, losses, retrieval metrics
    build_ft_cache.py                               training windows
    train_ft.py                                     training (all baselines and STEER)
    soup_eval.py, soup_final.py, tta_eval.py,
    rerank_steer.py, final_system.py                model soup, TTA, α-query expansion
    build_fa_cache.py, region_nodes*.py,
    build_refine_windows.py, box_refine_eval.py,
    box_robustness.py                               inputs and evaluation of the ablations (Appendix)
    paper_v4_export.py                              every number of the paper -> numbers.json
    paper_midl_tables.py                            table rows in the layout of main.tex
    paper_midl_robustness.py, paper_midl_s16.py     robustness checks
    paper_v4_figs.py, paper_v4_fig1.py,
    paper_midl_fig_examples.py                      figures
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

`pandas` is needed only by the two VinDr audit/split scripts.

All scripts resolve paths relative to the repository root and are run from it.

## Data

The images are not included and may not be redistributed; obtain them from the original sources.

| Dataset | Use | Source | Place at |
|---|---|---|---|
| VinDr-Mammo 1.0.0 | training, validation, test | PhysioNet (credentialed access) | `data/raw/dataset/vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0/images/`, `data/metadata/finding_annotations.csv` |
| CMMD | zero-shot external test (biopsy results) | TCIA, collection CMMD (doi:10.7937/tcia.eqde-4b16) | any folder or the downloaded zip, passed with `--dicom` |
| TOMPEI-CMMD | lesion polygons and finding labels for CMMD | TCIA (analysis result of CMMD) | already converted in `metadata/cmmd_tompei/` |

`metadata/cmmd_tompei/images.csv` lists the 4,162 CMMD images used (relative DICOM path, patient, view, pathology)
and `boxes.csv` the 1,770 lesion boxes derived from the official TOMPEI-CMMD MLO polygons. Both are derived from
CC BY 4.0 data (CMMD, TOMPEI-CMMD); cite the original collections when using them. No VinDr-derived file is included.

Generated folders (`data/`, `results/`) are git-ignored.

## Reproducing the paper

Steps in the order they were run for the paper. All commands are run from the repository root.

### 1. Data caches

```bash
# VinDr: annotation audit -> lesion table, then the patient-disjoint train/val split inside the official training set
A=results/dataset_audit/vindr_original_finding_audit
python scripts/preprocess/audit_dataset.py --metadata data/metadata/finding_annotations.csv --out-dir $A \
  --patient-col study_id --image-col image_id --exam-col study_id --finding-col finding_categories \
  --birads-col finding_birads --pathology-col breast_birads --view-col view_position --laterality-col laterality \
  --bbox-format xyxy --x-col xmin --y-col ymin --x2-col xmax --y2-col ymax \
  --image-width-col width --image-height-col height --normal-values "['No Finding']"
python scripts/preprocess/create_splits.py --lesions $A/lesions.csv --out $A/patient_split_v1.csv \
  --stratify-cols finding_category birads pathology
python scripts/preprocess/create_official_test_study_split.py
python scripts/research/build_research_cache.py              # tight / square / context crops (CPU)
python scripts/research/single/build_ft_cache.py              # 1.8x training windows at 448 px

# CMMD: crops with the same DICOM window and crop code, plus the frozen-encoder features (GPU)
python scripts/research/build_cmmd_cache.py --dicom path/to/CMMD --embed
```

`create_official_test_study_split.py` and `build_research_cache.py` can also append Detector Negative candidates from
an earlier detector study; STEER does not use them, and both scripts skip them when the file is absent (lesion
indices do not change).

### 2. Frozen-encoder features (KD teacher) and the committee baseline

```bash
python scripts/research/embed_frozen_backbones.py
python scripts/research/build_window_cache.py
python scripts/research/window_bins.py
python scripts/research/exp42b_final_ccp.py --systems W3-C
python scripts/research/single/committee_extra.py
```

### 3. Training

Every row is trained with seeds 42, 123 and 2026 (`--seed`); `T=scripts/research/single/train_ft.py` and
`ST="--con steer --con-w 1 --axis"` (the STEER losses).

```bash
# Table 2
python $T --tag S0-FROZEN-B --rank 0                    # frozen encoder
python $T --tag S0-FT-B                                 # finding-only fine-tuning
python $T --tag S2-SUPCON --con supcon --con-w 1        # + SupCon
python $T --tag S2-GRADED --con graded --con-w 1        # + graded (w = 0.7)
python $T --tag S15-YOTO  --con yoto   --con-w 1        # + YOTO
python $T --tag S15-YOTO-LAST --con yoto --con-w 1 --select last
python $T --tag S1-EMD-1  --birads-w 1                  # + ordinal BI-RADS head
python $T --tag S1-EMD-3  --birads-w 3
python $T --tag S3-AXIS   --axis                        # axis s, no L_steer
python $T --tag S3-STEER  $ST                           # STEER
python $T --tag S9b-KDRAW $ST --kd-w 0.3 --kd-teacher raw   # STEER + KD

# Appendix ablations (all on top of STEER)
python $T --tag S3-STEER-L   $ST --enc dinov2_l --grad-ckpt          # DINOv2-L encoder
python $T --tag S3-STEER-EMD $ST --birads-w 0.3                      # + BI-RADS head on z
python $T --tag S9c-KD01     $ST --kd-w 0.1 --kd-teacher raw         # KD weight 0.1
python $T --tag S9c-KD10     $ST --kd-w 1.0 --kd-teacher raw         # KD weight 1.0
python $T --tag S4L-NODES    $ST --region                            # + frozen region nodes
python $T --tag S5-LOC       $ST --win window24_640 --aug-scale-max 1.6 --aug-shift 0.2 --loc   # box-refinement head
python $T --tag S6-ADV       $ST --adv-w 0.05                        # scanner-adversarial
python $T --tag S8-BAL       $ST --sampler balanced                  # class-balanced sampling
python $T --tag S12-EMA      $ST --ema 0.998                         # weight EMA
python $T --tag S14-FAAUX    $ST --fa-aux                            # + focal-asymmetry lesions
python $T --tag S16-SIG05    $ST --sigma 0.5                         # sensitivity of the steering loss
python $T --tag S16-SIG2     $ST --sigma 2.0
python $T --tag S16-TAU005   $ST --tau 0.05
python $T --tag S16-TAU02    $ST --tau 0.2
```

Inputs of the ablations, built once before the corresponding run:

```bash
python scripts/research/single/build_ft_cache.py --scale 2.4 --size 640   # window24_640 (S5-LOC)
python scripts/research/single/build_fa_cache.py                          # S14-FAAUX
python scripts/research/single/region_nodes.py                            # S4L-NODES (needs window_bins.py)
```

### 4. Model soups and STEER-full

Soups average runs that share one initialisation (`--init-seed 42`, seeds 123, 2026, 7, 99) with the seed-42 run.

```bash
python scripts/research/single/final_system.py S3-STEER
for s in 123 2026 7 99; do
  python $T --tag S7-SOUP-I42    $ST --init-seed 42 --seed $s
  python $T --tag S13-KDSOUP-I42 $ST --kd-w 0.3 --kd-teacher raw --init-seed 42 --seed $s
done
python scripts/research/single/soup_final.py S3-STEER/seed42 \
  S7-SOUP-I42/seed123 S7-SOUP-I42/seed2026 S7-SOUP-I42/seed7 S7-SOUP-I42/seed99           # STEER soup
python scripts/research/single/soup_final.py --out S13-KDSOUP-I42 S9b-KDRAW/seed42 \
  S13-KDSOUP-I42/seed123 S13-KDSOUP-I42/seed2026 S13-KDSOUP-I42/seed7 S13-KDSOUP-I42/seed99  # KD soup = STEER-full
```

Flip TTA and alpha-query expansion are applied at evaluation time (`paper_v4_export.py`).

### 5. Box robustness (Appendix)

```bash
mkdir -p results/research_2026_09/single/logs
python scripts/research/build_perturbed_cache.py
python scripts/research/single/region_nodes_perturbed.py
python scripts/research/single/box_robustness.py S0-FT-B S3-STEER S3-AXIS S1-EMD-1 S2-SUPCON S4L-NODES \
  > results/research_2026_09/single/logs/box_robustness_stage0-3.log
python scripts/research/single/build_refine_windows.py
python scripts/research/single/box_refine_eval.py S5-LOC S3-STEER
```

### 6. Paper numbers, tables and figures

```bash
python scripts/research/single/paper_v4_export.py embed      # GPU
python scripts/research/single/paper_v4_export.py tables     # -> results/research_2026_09/single/paper_v4/numbers.json
python scripts/research/single/paper_midl_tables.py          # table rows in the layout of main.tex
python scripts/research/single/paper_midl_robustness.py      # reads the box-robustness log
python scripts/research/single/paper_midl_s16.py
python scripts/research/single/paper_v4_figs.py steer axis
python scripts/research/single/paper_v4_fig1.py              # assets of Fig. 1 (needs tectonic)
python scripts/research/single/paper_midl_fig_examples.py --queries 308 168 338
python scripts/research/single/timing_steer.py
```

Every number quoted in the paper is read from `numbers.json` and `robustness_midl.json`; none is typed by hand.
`main.tex` holds the table rows inline; they are the `*_v4_rows.tex` written by `paper_midl_tables.py`.
Fig. 1 is `figures/fig_overview_v2.tex`, a hand-arranged layout of the exported assets: run
`tectonic fig_overview_v2.tex` in `paper/midl2027/steer/figures/`.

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
python scripts/research/single/demo_static_full.py --cmmd-dicom path/to/CMMD   # full mammograms with the box
python -m http.server 8765 --bind 127.0.0.1 --directory results/research_2026_09/single/demo_static
```

The exported folder contains dataset images: keep it local.

## Paper

`paper/midl2027/steer/` holds the LaTeX source and the compiled submission (`main.pdf`); it compiles as is
(`tectonic main.tex`). The figures that show mammograms (`fig_overview_v2.pdf`, `fig_examples.pdf`) are included as
published in the paper; the scripts above regenerate them
(`paper_v4_fig1.py` + `fig_overview_v2.tex`, `paper_midl_fig_examples.py`).

## Licence

Private research code, all rights reserved, until the paper is published. VinDr-Mammo is distributed under the
PhysioNet Restricted Health Data License 1.5.0; CMMD and TOMPEI-CMMD under CC BY 4.0, which also covers the
manifests in `metadata/cmmd_tompei/`.
