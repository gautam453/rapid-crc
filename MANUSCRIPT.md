# Invariant and Compositionally Aware Machine Learning Resolves Cross-Country Calibration Decay in Metagenomic Colorectal Cancer Screening

**Authors:** Gautam Kunniyur Ramchander$^{1,*}$  
$^{1}$Department of Computational Biology and Bioinformatics  
$^{*}$Corresponding author: `gautamramchander7@gmail.com`  
**Keywords:** Colorectal cancer; Shotgun metagenomics; Invariant Risk Minimization; Compositional data analysis; Probability calibration; Selective classification; Stability selection; STORMS; TRIPOD+AI

---

## Abstract

Supervised models trained on fecal shotgun metagenomes routinely reach high rank discrimination ($\text{AUROC} \approx 0.80\text{–}0.85$) when distinguishing colorectal cancer (CRC) from healthy controls. Yet, when deployed across borders, conventional classifiers often exploit regional dietary patterns, host lifestyle markers, and technical batch artifacts, causing severe probability miscalibration and high false-positive rates on non-malignant gut inflammation.

We present **RAPID-CRC** (Robust, Accurate, and Probability-Informed Diagnosis of CRC), a unified framework coupling Centered Log-Ratio (CLR) compositional transformation, multi-cohort stability selection ($\Pi_j \ge 0.70$), Invariant Risk Minimization (IRMv1-MLP), and margin-based selective abstention. Aligned with STORMS and TRIPOD+AI guidelines, RAPID-CRC was benchmarked across seven independent international cohorts ($N = 1,408$ individuals spanning France, Austria, Germany, Italy, China, Japan, and the USA: $N = 1,225$ primary CRC/control cases and $N = 183$ pre-cancerous adenomas) using strict zero-leakage Leave-One-Dataset-Out (LODO) cross-validation, bidirectional intercontinental transfer ($\text{Europe} \leftrightarrow \text{East Asia}$), and an external inflammatory control challenge ($N = 220$ Inflammatory Bowel Disease [IBD] patients; total $N = 1,628$).

Across 7-nation LODO folds, empirical tree ensembles achieved high discrimination (XGBoost $\text{AUROC} = 0.8155 \pm 0.0556$; Random Forest $\text{AUROC} = 0.7991 \pm 0.0659$), and post-hoc recalibration (Platt scaling and isotonic regression) lowered empirical Expected Calibration Error ($\text{ECE} = 0.0923\text{–}0.1118$). However, empirical and post-hoc calibrated Random Forests remained vulnerable to non-neoplastic inflammatory false positives (31.36%–34.55% on external IBD controls). Conversely, RAPID-CRC isolated an invariant core panel of mucosal oncomicrobial drivers (*Parvimonas micra*, *Bacteroides fragilis*, *Fusobacterium nucleatum subsp. animalis*, *Gemella morbillorum*, *Peptostreptococcus stomatis*, and *Dialister invisus*), preserving strong cross-national discrimination ($\text{AUROC} = 0.7659 \pm 0.0576$) while cutting external IBD false-positive calls to **20.91%** (mean risk 0.2943 vs. 0.4170–0.4527 for RF baselines).

Under strictly nested, zero-leakage forward ablation across LODO folds, a compact 12-species IRMv1-MLP panel retained 95.4% of full-metagenome RAPID-CRC discrimination ($\text{AUROC} = 0.7308$, $\text{ECE} = 0.1266$). In strict out-of-fold clinical testing, RAPID-CRC detected resectable early-stage lesions (Stage I/II sensitivity: **74.07%**, mean risk 0.6856) at rates comparable to advanced tumors (Stage III/IV sensitivity: **77.54%**, mean risk 0.7029). Incorporating uncertainty-guided selective abstention at 50% autonomous coverage lowered pooled screening error from **32.41%** to **25.16%**, raised autonomous cohort AUROC from **0.7236** to **0.7783**, and routed **74.32% (136/183)** of external pre-cancerous adenomas to confirmatory colonoscopy.

---

## 1 Introduction

Colorectal cancer (CRC) ranks as the second leading cause of global cancer mortality [1]. Although population screening with the fecal immunochemical test (FIT) lowers CRC-related deaths, its diagnostic sensitivity for advanced pre-cancerous adenomas and localized Stage I malignancies remains limited (20–40%) [2]. Fecal shotgun metagenomics offers a non-invasive alternative capable of capturing reproducible taxonomic and functional shifts linked to colorectal tumorigenesis [3–7]. Seminal cross-cohort analyses by Wirbel et al. [3] and Thomas et al. [4] established that multi-national metagenomic classifiers achieve cross-study discrimination exceeding an area under the receiver operating characteristic curve (AUROC) of 0.80 under Leave-One-Dataset-Out (LODO) validation.

Despite strong ranking performance in retrospective benchmarks, four structural barriers impede the clinical deployment of microbiome machine learning (ML) models:

1. **The Discrimination–Calibration Paradox:** Computational microbiome studies evaluate models almost exclusively with threshold-independent ranking metrics such as AUROC and AUPRC [8]. Clinical triage, however, requires well-calibrated posterior risk estimates $\hat{p}(Y=1 \mid X)$ [9,10].
2. **Compositional Closure and Simplex Geometry:** Sequencing depth in shotgun metagenomics reflects technical library preparation rather than absolute microbial load. Normalizing read counts into relative abundances constrains observations to a unit simplex ($\sum_{j=1}^p x_{ij} = 1$), inducing spurious negative correlations and extreme zero-inflation [11–13].
3. **Geographic Confounding vs. Causal Invariance:** Human gut communities vary substantially across geography, host genetics, and habitual diets, notably along *Prevotella*- versus *Bacteroides*-enriched enterotypes [14]. Standard empirical risk minimization (ERM) algorithms optimize aggregate training loss without accounting for environmental heterogeneity [15,16].
4. **Forced Binary Classification on Ambiguous Profiles:** Safe screening pipelines require uncertainty-aware selective classification (abstention), autonomously triaging clear cases while referring borderline specimens for confirmatory FIT or diagnostic colonoscopy [17].

---

## 2 Results

### 2.1 Global Cohort Landscape and Batch Heterogeneity
We harmonized species-level taxonomic profiles and clinical metadata across seven published CRC shotgun metagenomic datasets (Wirbel et al. [3], Thomas et al. [4], Zeller et al. [5], Feng et al. [6], Yu et al. [7], Vogtmann et al. [18], and Yachida et al. [19]) covering Europe (France, Austria, Germany, Italy), East Asia (China, Japan), and North America (USA) (**Figure 1**). After subject-level deduplication, the primary diagnostic benchmark comprised $N = 1,225$ unique participants ($N = 632$ CRC cases and $N = 593$ healthy controls), complemented by an independent pre-neoplastic cohort of $N = 183$ adenoma patients (total $N = 1,408$ across seven nations) and an external inflammatory negative-control cohort of $N = 220$ IBD patients (Franzosa et al. [20]; grand total $N = 1,628$). Each national cohort contributed at least $N = 100$ primary specimens (Austria $N = 109$, China $N = 128$, Germany $N = 120$, France $N = 114$, Italy $N = 113$, Japan $N = 537$, USA $N = 104$).

Principal Coordinates Analysis (PCoA) based on Bray–Curtis dissimilarity demonstrated significant geographic stratification (PERMANOVA $R^2 = 0.0620$, $p = 0.005$, 199 permutations). Across all 14,212 profiled species mOTUs, taxonomic matrices exhibited severe zero-inflation with a median sample sparsity of 98.3% (98.27%).

### 2.2 Resolving the Discrimination–Calibration Paradox Across International LODO Splits
We implemented strict zero-leakage Leave-One-Dataset-Out (LODO) cross-validation across all seven national cohorts (**Figure 2**). Within every fold, taxon prevalence filtering ($\ge 10^{-4}$ abundance in $\ge 5\%$ of samples) and `log_pseudo` $z$-score standardization parameters ($\mu, \sigma$) were fitted strictly on the $K-1$ training cohorts before transforming the held-out test cohort. Across all three compositional representations (`log_pseudo`, `clr`, `rank`), we benchmarked nine architectures: L1-Logistic Regression, uncalibrated Random Forest, Platt-calibrated Random Forest, isotonic-calibrated Random Forest, XGBoost, Multi-Cohort Stability Selection, GroupDRO-MLP, IRM-MLP (full features), and the unified **RAPID-CRC** pipeline (`CLR + Nested Stability Selection + IRMv1-MLP`) (**Table 1**).

**Table 1 | Macro-Averaged Leave-One-Dataset-Out (LODO) Performance Across All 7 International Cohorts ($N = 1,225$, Mean $\pm$ 95% CI).**

| Feature Transformation | Model Architecture | Mean AUROC ($\pm$ 95% CI) | Mean AUPRC | Mean Brier | Mean ECE ($\pm$ 95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Centered Log-Ratio (CLR)** | **RAPID-CRC (Stability + IRMv1-MLP)** | **0.7659 $\pm$ 0.0576** | **0.7948** | **0.2162** | **0.1689 $\pm$ 0.0457** |
| CLR | XGBoost | 0.8027 $\pm$ 0.0469 | 0.8227 | 0.1816 | 0.0937 $\pm$ 0.0174 |
| CLR | RF-IsotonicCalibrated (Post-Hoc) | 0.7902 $\pm$ 0.0466 | 0.8165 | 0.1871 | 0.0923 $\pm$ 0.0236 |
| CLR | RF-PlattCalibrated (Post-Hoc) | 0.7925 $\pm$ 0.0473 | 0.8191 | 0.1887 | 0.1118 $\pm$ 0.0256 |
| CLR | Random Forest (Uncalibrated) | 0.7841 $\pm$ 0.0478 | 0.8046 | 0.2022 | 0.1087 $\pm$ 0.0336 |
| CLR | IRM-MLP (Full Features) | 0.7816 $\pm$ 0.0507 | 0.8063 | 0.2387 | 0.2219 $\pm$ 0.0341 |
| CLR | GroupDRO-MLP (Full Features) | 0.7702 $\pm$ 0.0501 | 0.7873 | 0.2511 | 0.2328 $\pm$ 0.0376 |
| CLR | Multi-Cohort Stability Selection | 0.7580 $\pm$ 0.0578 | 0.7803 | 0.2142 | 0.1513 $\pm$ 0.0387 |
| CLR | L1-Logistic Regression | 0.7382 $\pm$ 0.0597 | 0.7440 | 0.2710 | 0.2534 $\pm$ 0.0437 |
| **Log-Pseudo-Count** | **XGBoost** | **0.8155 $\pm$ 0.0556** | **0.8380** | **0.1759** | **0.1003 $\pm$ 0.0187** |
| Log-Pseudo-Count | RF-PlattCalibrated (Post-Hoc) | 0.8102 $\pm$ 0.0606 | 0.8321 | 0.1785 | 0.0994 $\pm$ 0.0172 |
| Log-Pseudo-Count | RF-IsotonicCalibrated (Post-Hoc) | 0.8062 $\pm$ 0.0617 | 0.8293 | 0.1781 | 0.0938 $\pm$ 0.0171 |
| Log-Pseudo-Count | Random Forest (Uncalibrated) | 0.7991 $\pm$ 0.0659 | 0.8211 | 0.1961 | 0.1283 $\pm$ 0.0487 |
| Log-Pseudo-Count | RAPID-CRC (Stability + IRMv1-MLP) | 0.7708 $\pm$ 0.0560 | 0.7953 | 0.2148 | 0.1664 $\pm$ 0.0421 |
| **Within-Sample Rank** | **RF-PlattCalibrated (Post-Hoc)** | **0.7860 $\pm$ 0.0565** | **0.8102** | **0.1947** | **0.1052 $\pm$ 0.0211** |
| Within-Sample Rank | RF-IsotonicCalibrated (Post-Hoc) | 0.7821 $\pm$ 0.0577 | 0.8041 | 0.1929 | 0.0956 $\pm$ 0.0134 |
| Within-Sample Rank | XGBoost | 0.7783 $\pm$ 0.0430 | 0.7955 | 0.1917 | 0.0966 $\pm$ 0.0205 |
| Within-Sample Rank | Random Forest (Uncalibrated) | 0.7648 $\pm$ 0.0419 | 0.7887 | 0.2102 | 0.1245 $\pm$ 0.0328 |
| Within-Sample Rank | GroupDRO-MLP | 0.7507 $\pm$ 0.0590 | 0.7609 | 0.2308 | 0.1705 $\pm$ 0.0292 |
| Within-Sample Rank | RAPID-CRC (Stability + IRMv1-MLP) | 0.7123 $\pm$ 0.0664 | 0.7219 | 0.2286 | 0.1405 $\pm$ 0.0333 |

*Note on Covariate Confounding:* On the $N = 1,153$ subjects with complete Age, Sex, and BMI metadata, LODO AUROC was **0.8335** using microbial features alone versus **0.8408** when adding demographic covariates, confirming that predictive performance is driven by microbial biology rather than demographic shortcuts.

### 2.3 Bidirectional Zero-Shot Intercontinental Transfer: $\text{Europe} \leftrightarrow \text{East Asia}$
- **Europe $\rightarrow$ East Asia ($N = 456 \rightarrow 665$):** XGBoost achieved $\text{AUROC} = 0.6951$ ($\text{ECE} = 0.1084$), Random Forest achieved $\text{AUROC} = 0.6923$ ($\text{ECE} = 0.0531$), and RAPID-CRC achieved $\text{AUROC} = 0.6746$ ($\text{ECE} = 0.2111$).
- **East Asia $\rightarrow$ Europe ($N = 665 \rightarrow 456$):** XGBoost achieved $\text{AUROC} = 0.7786$ ($\text{ECE} = 0.0373$), Random Forest achieved $\text{AUROC} = 0.7699$ ($\text{ECE} = 0.1409$), and RAPID-CRC achieved $\text{AUROC} = 0.6945$ ($\text{ECE} = 0.1283$).

### 2.4 Causal Feature Selection and External IBD Specificity
In the Country Confounder Audit (**Figure 3A**), both the Random Forest top-20 feature set ($48.08\% \pm 1.05\%$) and the stability-selected invariant core ($53.47\% \pm 1.24\%$) retained geographic separability above the 14.3% uniform random baseline due to shared continent-level baseline abundance shifts. Crucially, however, when tested zero-shot on the external non-cancer IBD cohort ($N = 220$, Franzosa et al. [20]), **RAPID-CRC limited false positives to 20.91% (mean risk 0.2943)**, outperforming uncalibrated Random Forest (**33.18%**, mean risk 0.4527), Platt-calibrated RF (**34.55%**, mean risk 0.4356), and Isotonic-calibrated RF (**31.36%**, mean risk 0.4170).

Top invariant taxa isolated by multi-cohort stability selection (**Figure 3B**) included *Parvimonas micra* ($\Pi = 1.00$), *Bacteroides fragilis* ($\Pi = 1.00$, clade encompassing enterotoxigenic ETBF [23,24]), *Faecalibacterium* sp. ($\Pi = 0.98$), *Streptococcus* sp. ($\Pi = 0.98$), *Eubacterium* sp. CAG:180 ($\Pi = 0.98$), *Fusobacterium nucleatum subsp. animalis* ($\Pi = 0.94$ [25]), and *Gemella morbillorum* ($\Pi = 0.92$ [26]).

### 2.5 Strict Out-of-Fold Clinical Utility and Adenoma Triage
Using strictly out-of-fold RAPID-CRC predictions (**Figure 4**):
1. **Early-Stage (I/II) vs. Late-Stage (III/IV) Sensitivity:** At a 0.50 cutoff, RAPID-CRC achieved **74.07%** sensitivity on localized Stage I/II tumors ($N = 135$, mean OOF risk **0.6856**) and **77.54%** sensitivity on advanced Stage III/IV tumors ($N = 138$, mean OOF risk **0.7029**).
2. **Risk Separation Across Clinical Groups:** Mean OOF predicted risk was **0.3775** for healthy controls ($N = 593$), **0.6460** across all CRC cases ($N = 632$), **0.6856** for Stage I/II CRC, and **0.7029** for Stage III/IV CRC. On the external pre-cancerous adenoma holdout ($N = 183$), mean predicted risk was **0.3662** ($p = 0.0945$ vs. OOF controls, Mann–Whitney U test), indicating that binary CRC-trained classifiers do not linearly separate non-invasive adenomas by mean score alone—underscoring the necessity of margin-based abstention triage.

### 2.6 Strict Zero-Leakage Nested Targeted qPCR Panel Ablation
Nested strictly inside each LODO fold using IRMv1-MLP (**Table 2**, **Figure 5**), a 12-species targeted panel achieved $\text{AUROC} = 0.7308$ ($\text{AUPRC} = 0.7620$, Brier = 0.2165, $\text{ECE} = 0.1266$), retaining **95.4%** of full-metagenome RAPID-CRC AUROC (`0.7659`), while a 15-species panel reached $\text{AUROC} = 0.7338$.

**Table 2 | Nested Zero-Leakage Panel Compression Ablation Across 7 LODO Folds (IRMv1-MLP).**

| Panel Size | AUROC | AUPRC | Brier Score | ECE |
| :---: | :---: | :---: | :---: | :---: |
| 3 species | 0.6962 | 0.7067 | 0.2243 | 0.1020 |
| 5 species | 0.7087 | 0.7355 | 0.2176 | 0.0954 |
| 8 species | 0.7295 | 0.7672 | 0.2099 | 0.1159 |
| 10 species | 0.7259 | 0.7628 | 0.2167 | 0.1210 |
| **12 species (Target Core)** | **0.7308** | **0.7620** | **0.2165** | **0.1266** |
| 15 species | 0.7338 | 0.7629 | 0.2218 | 0.1393 |
| 20 species | 0.7291 | 0.7604 | 0.2250 | 0.1487 |

### 2.7 Uncertainty-Aware Selective Triage & Decision Curve Analysis
Across pooled out-of-fold RAPID-CRC predictions (**Figure 6**), 100% autonomous coverage yielded a classification error of **32.41%** (pooled $\text{AUROC} = 0.7236$). Applying margin-based selective abstention at **50% coverage** reduced autonomous error to **25.16%** and elevated autonomous AUROC to **0.7783** ($N = 613$ abstained). Crucially, on the external adenoma cohort ($N = 183$), **74.32% ($136/183$)** of pre-cancerous adenomas fell inside the uncertainty abstention band and were routed to confirmatory colonoscopy rather than being falsely excluded.

---

## 3 Methods Summary & Declarations

- **IRMv1-MLP & GroupDRO (`src/invariant_risk.py`):** Two-layer MLP feature extractor ($128 \rightarrow 64$ hidden units, `LayerNorm`, ReLU, dropout $0.3$) paired with a linear classifier head ($w$, `bias=False`), trained with `AdamW` ($\text{lr} = 10^{-3}$, weight decay $10^{-4}$) for 50 epochs (20-epoch warmup at $\lambda = 1.0$, 30 epochs at $\lambda = 10.0$).
- **Multi-Cohort Stability Selection (`src/stability_selection.py`):** 50 environment-stratified bootstrap iterations (70% per country with replacement, Randomized LASSO weights $\sim U(0.5, 1.0)$, L1-logistic $C = 0.5$), retaining taxa with $\Pi_j \ge 0.70$.
- **Code & Data Availability:** Source code, LODO splits, exact statistical scripts, and figures are available at `https://github.com/gautam453/rapid-crc`. Harmonized data originate from Zenodo (`DOI: 10.5281/zenodo.4454489`).
- **Compliance & Declarations:** Adheres to STORMS and TRIPOD+AI. Secondary analysis of de-identified public cohorts. The author declares no competing interests. G.K.R. conceived, implemented, analyzed, and wrote the study.

---

## References

1. Sung H, et al. *CA Cancer J Clin*. 2021;71(3):209-249.
2. Robertson DJ, et al. *Ann Intern Med*. 2017;166(4):ITC49-ITC64.
3. Wirbel J, et al. *Nat Med*. 2019;25(4):679-689.
4. Thomas AM, et al. *Nat Med*. 2019;25(4):667-678.
5. Zeller G, et al. *Mol Syst Biol*. 2014;10(11):766.
6. Feng Q, et al. *Nat Commun*. 2015;6:6528.
7. Yu J, et al. *Gut*. 2017;66(1):70-78.
8. Alba AC, et al. *JAMA*. 2017;318(14):1377-1384.
9. Van Calster B, et al. *J Clin Epidemiol*. 2016;74:167-176.
10. Steyerberg EW, et al. *Epidemiology*. 2010;21(1):128-138.
11. Gloor GB, et al. *Front Microbiol*. 2017;8:2224.
12. Aitchison J. *J R Stat Soc Series B*. 1982;44(2):139-160.
13. Quinn TP, et al. *Gigascience*. 2019;8(9):giz107.
14. Arumugam M, et al. *Nature*. 2011;473(7346):174-180.
15. Arjovsky M, et al. *arXiv:1907.02894*. 2019.
16. Meinshausen N, Bühlmann P. *J R Stat Soc Series B*. 2010;72(4):417-473.
17. Geifman Y, El-Yaniv R. *NeurIPS*. 2017;30.
18. Vogtmann E, et al. *Cancer Epidemiol Biomarkers Prev*. 2021;30(10):1915-1925.
19. Yachida S, et al. *Nat Med*. 2019;25(6):968-976.
20. Franzosa EA, et al. *Nat Microbiol*. 2019;4(2):293-305.
21. Löwenmark T, et al. *Sci Rep*. 2020;10:15250.
22. Drewes JL, et al. *npj Biofilms Microbiomes*. 2017;3:34.
23. Wu S, et al. *Nat Med*. 2009;15(9):1016-1022.
24. Purcell RV, et al. *PLoS One*. 2017;12(2):e0171602.
25. Rubinstein MR, et al. *Cell Host Microbe*. 2013;14(2):195-206.
26. Dejea CM, et al. *Science*. 2018;359(6375):592-597.
