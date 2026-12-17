# MLMUQ (B-lite) — reproducible implementation

PyTorch implementation of the revised MLMUQ framework described in the revised
manuscript: a full-network mean-field variational Bayesian multimodal network
with episodic meta-learning, uncertainty-weighted cross-modality attention, and
a deterministic uncertainty-conditioned guidance heuristic.

## Environment

```bash
cd code
python3 -m venv .venv
.venv/bin/pip install -r mlmuq/requirements.txt
```

## Data

The three public CSV files are read from `../数据集/` by default:

| Dataset | File | License / source |
|---|---|---|
| ECS | `1-400 education_career_success.csv` | Kaggle `adilshamim8/education-and-career-success` |
| JP | `2-700 job_placement.csv` | Kaggle `mahad049/job-placement-dataset` |
| NG | `3-5219 nigerian-graduates.csv` | Kaggle `stutern/nigerian-gradaute-report-2018`, CC BY-SA 4.0 (Stutern, Nigerian Graduate Report 2018) |

All preprocessing (imputation, standardisation, category vocabularies) is fitted
on the meta-training partition only and applied to the held-out test partition.
The 80/20 split is stratified per dataset and depends only on the run seed.

### Harmonised five-level outcome mapping (internal codes 0–4 = L1–L5)

* **ECS** (400 retained): Entry → L2; Mid with `Starting_Salary < 90,000` → L3;
  Mid with `Starting_Salary >= 90,000` → L4; Senior → L5. L1 is empty in ECS.
  Distribution: 0 / 80 / 154 / 107 / 59.
* **JP** (700 retained): Not Placed → L1; Placed by within-sample salary
  quartiles: ≤63,000 → L2; 64,000–65,000 → L3; 66,000 → L4; ≥67,000 → L5.
  Distribution: 130 / 194 / 136 / 136 / 104.
* **NG** (5,219 → 5,210; 9 full-time records with missing current income are
  excluded): Unemployed/NYSC/further study/time out/other → L1; self-employed/
  volunteer/unpaid/internship/due to start → L2; full-time paid with current
  monthly income < ₦100k → L3; ₦100k–199,999 → L4; ≥ ₦200k → L5.
  Distribution: 2,582 / 1,266 / 830 / 383 / 149.
* Pooled: 6,310 records; stratified split → meta-train 5,048 / test 1,262
  (ECS 320/80, JP 560/140, NG 4,168/1,042).
* NG `Course` (127 values) is deterministically mapped to broad disciplines
  by keyword rules; the full mapping is written to
  `results/ng_course_discipline_mapping.csv`.
* NG `Skills_Prepared` is expanded into 6 binary indicators plus one missing
  indicator (3,432 non-missing / 1,787 missing).
* JP PII columns (`id`, `name`, `college_name`) and ECS `Student_ID` are never
  used as features; `Gender`/`age` are retained only for the fairness audit.

## Model (B-lite)

* **Full-network mean-field variational posterior** over all parameters of the
  three modality encoders, the cross-modality attention module, and the
  classification head (163,557 parameters with hidden_dim=128 and encoder dims
  128-64-64).
* **MC modality uncertainty** for modality $i$:
  $\sigma_i^2 = \frac{1}{Sd}\sum_s \|h_i^{(s)} - \bar h_i\|_2^2$,
  $\sigma_i = \sqrt{\sigma_i^2} + 10^{-6}$, with $M=10$ samples during
  training and $S=100$ at evaluation; $\sigma_i$ is normalized by the mean
  over available modalities before entering attention. The softplus
  uncertainty head was removed.
* **Inner loop**: $K=5$ SGD steps on the support set starting from the
  posterior-mean parameters.
* **Outer loop**: full-network SVI/ELBO step (reparameterised Monte-Carlo)
  combining episodic query NLL and a natural 512-example global mini-batch
  NLL with unit weight each, plus KL to the data-dependent prior, and a
  first-order Reptile-style update of the posterior mean (rate 0.02).
* **Data-dependent prior** over all parameters, initialised $\mathcal{N}(0,I)$
  and updated every 10 outer iterations by quantile matching
  (location $(1-\lambda_{\text{reg}})\times$ median, scale
  $\max((1-\lambda_{\text{reg}})\times\text{IQR}/2,\,10^{-3})$,
  $\lambda_{\text{reg}}=0.01$). The drift-free floor variant avoids posterior
  scale drift.
* **Final configuration**: hidden_dim=128, encoder dims (128,64,64),
  embedding_dim=32, 4 attention heads, dropout=0.40, batch normalization;
  outer iterations=1200, meta-batch=4, support=5/class, natural query sets of
  total size 15×available classes, K=5, inner lr=0.05, Reptile lr=0.02,
  AdamW lr=1e-3 with weight decay 1e-4, prior update every 10 iterations,
  KL weight fixed at 0.05 (normalizer 200), M=10 training samples, S=100
  evaluation samples with a fixed evaluation seed.
* **Evaluation**: query and global mini-batches follow the natural class
  distribution, so no post-hoc class-prior correction is applied.
* **Guidance**: deterministic cohort-relative uncertainty triage heuristic. The
  epistemic dominance ratio $r=\hat E/(\hat E+\hat A)$ is retained as a
  descriptive diagnostic, but action categories use tertile cut-points of
  total uncertainty $\hat U$ and the upper-tertile cut-point of epistemic
  uncertainty $\hat E$ computed from the unlabelled prediction cohort:
  $\hat U\le q_{1/3}(\hat U)$ minimal support; middle tertile moderate
  support; top tertile split into information-gathering
  ($\hat E\ge q_{2/3}(\hat E)$) and expectation management
  ($\hat E<q_{2/3}(\hat E)$). No reinforcement learning, reward, or learned
  policy parameters are used.
* **Conformal prediction**: `mlmuq/conformal.py` implements LAC
  ($1-\bar p_y$) and ordinal-distance
  ($\mathbb E_{\bar p}[|Y-y|]/(K-1)$) nonconformity scores, split-conformal
  quantiles, prediction sets, and coverage/set-size diagnostics.
  `mlmuq/conformal_analysis.py` evaluates marginal and domain-conditional
  calibration on 50/50 stratified calibration/evaluation splits for all saved
  methods (`results/conformal/summary.json`).
* **Optional training-time options** (defaults disabled; recorded main results
  correspond to all zeros): class-weighted loss, ordinal-distance loss penalty,
  label smoothing, and soft-label distillation from an out-of-fold XGBoost
  teacher (`mlmuq/distill.py`, `mlmuq/distill_experiment.py`). The teacher is
  built on meta-training data only; the evaluated model remains MLMUQ alone.
  Screening scripts: `tuning/screen_loss.py`, `tuning/screen_distill.py`.
* **Statistics**: `mlmuq/stats_analysis.py` computes record-level paired
  bootstrap confidence intervals and accuracy non-inferiority/TOST tests
  (`results/analysis/non_inferiority.json`); `mlmuq/temperature_scaling.py`
  evaluates post-hoc temperature scaling on held-out calibration halves
  (`results/analysis/temperature_scaling.json`).
* **Structurally missing modalities** (JP has no skills field, NG has no
  experience field) are represented by an availability mask; attention only
  averages over available modalities.

## Commands

Run all experiments (from `code/`). The parallel driver
`run_all_experiments_parallel.sh` launches the independent seeds/variants in
parallel and writes logs to `results/logs/`; the sequential commands are:

```bash
.venv/bin/python -m mlmuq.experiments --which main
.venv/bin/python -m mlmuq.experiments --which baselines
.venv/bin/python -m mlmuq.experiments --which ablations
.venv/bin/python -m mlmuq.experiments --which controlled
.venv/bin/python -m mlmuq.experiments --which fairness
.venv/bin/python -m mlmuq.experiments --which error
.venv/bin/python -m mlmuq.experiments --which stats
.venv/bin/python -m mlmuq.conformal_analysis
.venv/bin/python -m mlmuq.stats_analysis
.venv/bin/python -m mlmuq.temperature_scaling
.venv/bin/python -m mlmuq.distill_experiment --seed 42 --weight 0.5 --temperature 1.0
```

All outputs are written under `code/results/`:

* `main/seed_<s>/metrics.json`, `checkpoint.pt`, `test_predictions.npz`
* `baselines/seed_<s>/<method>_metrics.json`, `<method>_preds.npz`
* `ablations/seed_<s>/<variant>.json`, `summary.json`
* `controlled/{coverage,label_noise,missing_modality,cross_dataset_transfer}.json`
* `fairness/fairness_audit_summary.csv`
* `error_analysis/{error_analysis.json,per_class_summary.csv,mean_confusion_matrix.csv}`
* `stats/{paired_tests.json,table1_summary.csv}`
* `distill/seed_<s>/` (5-seed tree-teacher distillation run; `comparison.json`
  compares it with the main runs)
* `conformal/summary.json`, `analysis/{non_inferiority,temperature_scaling}.json`
* `RESULTS_SUMMARY.md` (compiled by `python -m mlmuq.summary_report`)
* `../可编辑图/revised/` (figures regenerated by `python -m mlmuq.figures`)

Every number in the revised manuscript is read from these real run logs.
