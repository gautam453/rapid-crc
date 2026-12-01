# RAPID-CRC

**Invariant and Compositionally Aware Machine Learning Resolves Cross-Country Calibration Decay in Metagenomic Colorectal Cancer Screening**

RAPID-CRC is a cross-national shotgun metagenomics diagnostic framework evaluated across 7 independent international colorectal cancer (CRC) cohorts ($N = 1,408$: France, Austria, Germany, Italy, China, Japan, and the USA; $N = 1,225$ primary CRC/control and $N = 183$ adenomas) plus an external Inflammatory Bowel Disease (IBD) negative-control cohort ($N = 220$; grand total $N = 1,628$).

## Key Components

- **Compositional Geometry ([src/transforms.py](src/transforms.py)):** Multiplicative zero-replacement Centered Log-Ratio (CLR), within-sample relative rank normalization, and $\log_{10}(x + 10^{-5})$ baseline.
- **Zero-Leakage LODO Data Loader ([src/data_loader.py](src/data_loader.py)):** Subject-level deduplication and strict training-fold-only prevalence filtering ($\ge 10^{-4}$ abundance in $\ge 5\%$ of training samples).
- **Invariant & Baseline Models ([src/invariant_risk.py](src/invariant_risk.py), [src/stability_selection.py](src/stability_selection.py), [src/models_baselines.py](src/models_baselines.py)):** IRMv1-MLP, GroupDRO, Multi-Cohort Bootstrap Stability Selection ($\Pi_j \ge 0.70$), L1-Logistic Regression, Random Forest, and Post-Hoc Calibrated Random Forests (Platt scaling & isotonic regression).
- **Clinical Utility & Triage ([src/clinical_eval.py](src/clinical_eval.py), [src/metrics.py](src/metrics.py)):** Country confounder leakage audit, Stage I/II vs. III/IV sensitivity, adenoma progression, IBD specificity, strictly nested qPCR panel ablation (3–20 species), selective uncertainty abstention, and Decision Curve Analysis (DCA).

## Repository Structure

```text
rapid-crc/
├── src/
│   ├── data_loader.py
│   ├── transforms.py
│   ├── models_baselines.py
│   ├── stability_selection.py
│   ├── invariant_risk.py
│   ├── metrics.py
│   └── clinical_eval.py
├── scripts/
│   ├── run_experiments.py
│   ├── compute_figure_extras.py
│   └── generate_figures.py
├── results/
│   ├── lodo_benchmarks.csv
│   ├── panel_ablation.csv
│   ├── risk_coverage.csv
│   ├── decision_curve.csv
│   ├── pcoa_coordinates.csv
│   ├── figure_extras.json
│   └── summary.json
├── figures/
│   ├── Fig1_Cohort_Batch_Structure.png
│   ├── Fig2_Discrimination_Calibration_Paradox.png
│   ├── Fig3_Causal_Feature_Audit.png
│   ├── Fig4_Stage_Progression_IBD_Specificity.png
│   ├── Fig5_Targeted_qPCR_Panel_Ablation.png
│   └── Fig6_Selective_Abstention_Decision_Curve.png
├── MANUSCRIPT.md
├── requirements.txt
└── .gitignore
```

## Reproducing the Benchmarks

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the harmonized mOTUs v2.5 taxonomic abundance tables and metadata from Zenodo (`DOI: 10.5281/zenodo.4454489`) into `data/metadata/` and `data/motus/`.
3. Run the end-to-end LODO benchmark and clinical evaluation suite:
   ```bash
   python scripts/run_experiments.py
   ```
4. Compute PCoA coordinates and regenerate all 6 publication figures:
   ```bash
   python scripts/compute_figure_extras.py
   python scripts/generate_figures.py
   ```
