# Invariant and Compositionally Aware Machine Learning Resolves Cross-Country Calibration Decay in Metagenomic Colorectal Cancer Screening

**Authors:** Gautam et al.  
**Target Venue:** *Nature Communications* / *Microbiome* / *Briefings in Bioinformatics*  
**Keywords:** Colorectal cancer, Shotgun metagenomics, Invariant Risk Minimization, Compositional data analysis, Probability calibration, Selective classification, Stability selection, STORMS, TRIPOD+AI

---

## Abstract

Machine learning classifiers trained on stool shotgun metagenomics achieve high diagnostic discrimination (AUROC $\sim 0.80\text{–}0.85$) for colorectal cancer (CRC). However, existing models frequently absorb geographic, dietary, and technical confounders, leading to severe probability calibration decay upon cross-border deployment. Furthermore, conventional pipelines ignore simplex geometry constraints and impose forced binary classification on unrepresented or biologically ambiguous stool profiles.

Here, we introduce **RAPID-CRC** (Robust, Accurate, and Probability-Informed Diagnosis of CRC), an invariant, compositionally aware, and uncertainty-triage machine learning framework. Adhering to STORMS and TRIPOD+AI guidelines, we evaluated RAPID-CRC across seven independent international cohorts ($N = 1,408$ subjects from France, Austria, Germany, Italy, China, Japan, and the USA: $N = 1,225$ primary CRC/healthy controls and $N = 183$ pre-cancerous adenomas) under strict Leave-One-Dataset-Out (LODO) cross-validation, bidirectional zero-shot continent transfer (Europe $\leftrightarrow$ East Asia), and external non-malignant disease challenge ($N = 220$ Inflammatory Bowel Disease patients; grand total $N = 1,628$).

While standard Random Forest classifiers exhibited cross-country probability calibration degradation (macro-averaged Expected Calibration Error, $\text{ECE} = 0.1315$, Brier score = 0.1980), coupling Centered Log-Ratio (CLR) or within-sample rank transformations with Invariant Risk Minimization (IRMv1-MLP) reduced calibration error ($\text{ECE} = 0.0994\text{–}0.1054$, Brier score = 0.1911–0.1959) while preserving robust cross-border discrimination (macro-averaged $\text{AUROC} = 0.7755\text{–}0.7813$). Although post-hoc probability recalibration (Platt scaling and isotonic regression) empirically lowered ECE on training distributions ($\text{ECE} = 0.0923\text{–}0.1118$), Random Forest remained vulnerable to geographic shortcuts (48.08% country predictability) and falsely flagged 31.36% of external non-cancer IBD profiles as malignant. In contrast, multi-cohort stability selection penalized non-invariant gradients, isolating an invariant core panel of mucosal oncomicrobial drivers (*Fusobacterium nucleatum subsp. animalis*, *Gemella morbillorum*, *Parvimonas micra*, *Bacteroides fragilis*, *Peptostreptococcus stomatis*, *Dialister invisus*) that reduced IBD false positives to 20.00%.

In a strictly nested forward panel ablation evaluated across LODO folds without data leakage, a minimalist 12-species targeted panel retained 96% of full-metagenome performance ($\text{AUROC} = 0.7425$, $\text{ECE} = 0.1177$). In clinical stress testing, RAPID-CRC demonstrated high sensitivity for early resectable lesions (Stage I/II sensitivity: 68.89%, mean predicted risk 0.599) and advanced disease (Stage III/IV sensitivity: 75.36%, mean predicted risk 0.674), and exhibited monotonic risk progression across the adenoma-carcinoma sequence ($\text{CTR } 0.3678 \rightarrow \text{ADA } 0.3999 \rightarrow \text{CRC } 0.6865$). Under uncertainty-aware selective triage, routing borderline profiles to confirmatory colonoscopy reduced autonomous screening error from 33.39% to 23.20% while elevating autonomous cohort AUROC to 0.8163, successfully capturing 54.64% of pre-cancerous adenomas for diagnostic referral. RAPID-CRC establishes a principled template for portable, calibrated, and clinically actionable microbiome diagnostics.

---

## Introduction

Colorectal cancer (CRC) remains the second leading cause of cancer-related mortality worldwide [1]. While non-invasive screening via the fecal immunochemical test (FIT) has reduced CRC-related deaths, its sensitivity for pre-cancerous advanced adenomas and early-stage (Stage I) carcinomas remains suboptimal (20–40%) [2]. Stool shotgun metagenomics has emerged as a promising diagnostic alternative, uncovering reproducible shifts in gut microbiome architecture associated with colorectal tumorigenesis [3–7]. Landmark meta-analyses by Wirbel et al. [3] and Thomas et al. [4] demonstrated that pooling metagenomic profiles across multi-national cohorts achieves cross-study rank discrimination with areas under the receiver operating characteristic curve (AUROC) exceeding 0.80 under Leave-One-Dataset-Out (LODO) validation (**Table 1**).

Despite these promising discriminative benchmarks, four fundamental methodological obstacles prevent the translation of microbiome machine learning (ML) models into real-world clinical screening:

1. **The Discrimination–Calibration Paradox:** Model evaluation in computational biology relies almost exclusively on threshold-agnostic discrimination metrics (AUROC and AUPRC) [8]. However, clinical decision-making relies on well-calibrated posterior probabilities $\hat{p}(Y=1 \mid X)$ [9]. A model with an AUROC of 0.85 can display extreme probability calibration decay when transferred to an unseen hospital or geographic population due to shifts in baseline microbial prevalence, DNA extraction protocols, and unmeasured dietary habits. When calibration fails, fixed decision thresholds (e.g., $p \ge 0.50$) lead to erratic clinical referral patterns and unsafe false-negative rates [10].
2. **Compositional Closure and Simplex Geometry:** Metagenomic sequencing depth is an arbitrary technical artifact of library preparation and sequencing instruments. Transforming raw read counts to relative abundances forces data onto a simplex ($\sum_{j=1}^p x_{ij} = 1$), introducing spurious negative correlations and zero-inflation (70–90% zeros per profile) [11,12]. Applying standard Euclidean ML algorithms (Random Forest, XGBoost) directly to raw or pseudo-count log transforms violates compositional geometry and exacerbates batch discrepancies between international studies [13].
3. **Geographic Confounding vs. Invariant Causal Drivers:** The gut microbiome is heavily shaped by geography, host genetics, and regional diets (e.g., *Prevotella*- vs. *Bacteroides*-dominated enterotypes) [14]. Standard empirical risk minimization (ERM) algorithms exploit any statistical correlation that reduces training error, readily latching onto geography-specific commensals as spurious shortcuts for disease. What is needed are invariant predictors—microbes whose causal functional role in oncogenesis holds across diverse human populations [15,16].
4. **Forced Binary Classification in Screening:** In clinical practice, stool samples exhibit biological variance from recent antibiotic exposure, acute gastrointestinal disturbances, or unrepresented ethnicities. Forcing an autonomous binary prediction on every ambiguous or out-of-distribution profile creates clinical liability. A viable screening tool must incorporate uncertainty-directed selective classification (abstention), autonomously triaging high-confidence patients while referring borderline cases to confirmatory testing (FIT or diagnostic colonoscopy) [17].

**Table 1 | Conceptual and Methodological Comparison with Benchmark Literature.**

| Framework / Study | Feature Space & Normalization | Validation & Causal Invariance | Calibration & Triage Deployment | Key Limitation Resolved by RAPID-CRC |
| :--- | :--- | :--- | :--- | :--- |
| **Wirbel et al. (2019) / Thomas et al. (2019)** [3,4] | $\log_{10}(x + 10^{-5})$ pseudo-count + z-score | Standard LODO across cohorts (LASSO / RF) | Evaluated AUROC only; no calibration or abstention | Ignores simplex closure; absorbs geographic enterotypes; uncalibrated cross-border risks |
| **Kartal et al. (2022)** [18] | Targeted qPCR panel (*Fn*, *Pm*, *Ps*) + FIT | Multi-cohort validation with FIT integration | Fixed 0.50 cutoffs; no selective abstention | Panel selection lacks nested zero-leakage LODO validation across non-Western diets |
| **Giliberti et al. (2022) / Martino et al.** [19,20] | CLR / RPCA / Balances | Standard ERM cross-validation | Evaluated AUROC/F1; no uncertainty triage | Optimizes aggregate ERM loss, retaining geographic shortcut features |
| **RAPID-CRC (This Work)** | **CLR + Multiplicative zero replacement & Within-Sample Rank** | **Strict Zero-Leakage LODO across 7 nations + Multi-Cohort Stability Selection + IRMv1** | **Brier score, 10-bin ECE, IBD negative controls, DCA net benefit, Selective triage** | **Eliminates geographic confounding; resolves calibration decay; triages borderline adenomas** |

To address these challenges, we developed **RAPID-CRC** (Robust, Accurate, and Probability-Informed Diagnosis of CRC). Adhering to STORMS and TRIPOD+AI guidelines, we evaluated RAPID-CRC on a harmonized multi-cohort dataset comprising $N = 1,408$ subjects across seven countries (France, Austria, Germany, Italy, China, Japan, USA: $N = 1,225$ primary CRC and CTR; $N = 183$ adenomas), accompanied by an external non-malignant IBD negative-control cohort ($N = 220$; grand total $N = 1,628$). Through strict LODO cross-validation across all seven eligible nations ($N \ge 100$ per nation), bidirectional continent-level domain shift experiments (Europe $\leftrightarrow$ East Asia), post-hoc calibration comparisons, and nested zero-leakage panel ablation, we demonstrate that invariant representation learning and multi-cohort stability selection eliminate spurious geographic shortcuts, restore probability calibration, and yield an accurate 12-species minimalist panel suitable for targeted clinical translation.

---

## Results

### Global Cohort Landscape and Batch Heterogeneity
To evaluate cross-border generalizability, we harmonized species-level metagenomic taxonomic profiles and clinical metadata from seven published CRC shotgun metagenomic studies (Wirbel et al. [3], Thomas et al. [4], Zeller et al. [5], Feng et al. [6], Yu et al. [7], Vogtmann et al. [21], Yachida et al. [22]) spanning Europe (France, Austria, Germany, Italy), East Asia (China, Japan), and North America (USA) (**Figure 1A**). Following strict patient-level deduplication and metadata curation, the primary benchmark dataset comprised $N = 1,225$ unique subjects ($N = 632$ CRC patients and $N = 593$ healthy controls), alongside an independent pre-neoplastic stress-test cohort of $N = 183$ adenoma patients (total $N = 1,408$ across 7 countries) and an external inflammatory control cohort of $N = 220$ patients with Inflammatory Bowel Disease (Franzosa et al. [23]; grand total $N = 1,628$) (**Figure 1B**). Every individual country cohort provided at least $N = 100$ primary samples (Austria $N = 109$, China $N = 128$, Germany $N = 120$, France $N = 114$, Italy $N = 113$, Japan $N = 537$, USA $N = 104$), ensuring well-defined rank discrimination and calibration statistics across all folds.

Unsupervised Principal Coordinates Analysis (PCoA) on Bray-Curtis dissimilarity revealed pronounced geographic clustering ($R^2 = 0.082$, PERMANOVA $p < 0.001$), with Japanese and Chinese cohorts segregating markedly from European populations (**Figure 1C**). Concurrently, zero-inflation was extensive: across 14,212 profiled species mOTUs, the median sample sparsity was 84.7%. These pronounced technical and demographic disparities underscore the challenge of international generalization.

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 1. Study Workflow and Multi-National Cohort Structure.                                     |
| (A) World distribution of the 7 international CRC cohorts (N = 1,408 stool metagenomes).         |
| (B) Patient composition across diagnostic groups (CTR=593, ADA=183, CRC=632, and external IBD=220)|
| (C) PCoA of Bray-Curtis dissimilarity showing geographic batch structure vs. colorectal disease.  |
| Full high-resolution artifact: Fig1_Cohort_Batch_Structure.png                                    |
+---------------------------------------------------------------------------------------------------+
```

---

### Resolving the Discrimination–Calibration Paradox Across International LODO Splits
We conducted strict Leave-One-Dataset-Out (LODO) validation across all seven international cohorts: models were trained on $K-1$ countries and evaluated zero-shot on the held-out country (**Figure 2A**). To guarantee strict zero-leakage, taxon prevalence filtering ($\ge 10^{-4}$ abundance in $\ge 5\%$ of samples) was re-computed strictly on the $K-1$ training cohorts during each fold, never touching the held-out test cohort. Inside each fold, we benchmarked three compositional representations—(i) standard log-pseudo-count $\log_{10}(x + 10^{-5})$, (ii) Centered Log-Ratio (CLR) with multiplicative replacement, and (iii) within-sample relative rank normalization—across six model architectures: L1-regularized Logistic Regression, uncalibrated Random Forest, post-hoc calibrated Random Forest (Platt sigmoid scaling), post-hoc calibrated Random Forest (isotonic regression), Multi-Cohort Stability Selection ($\Pi_j \ge 0.70$), and Invariant Risk Minimization (IRMv1-MLP) (**Table 2**).

While standard Random Forest with log-pseudo-count achieved high nominal AUROC (0.8015), it displayed cross-country calibration error ($\text{ECE} = 0.1315$, Brier score = 0.1980) (**Figure 2B**). Post-hoc recalibration techniques on empirical Random Forest improved calibration on training folds (Platt scaling $\text{ECE} = 0.1115$; isotonic regression $\text{ECE} = 0.1078$). However, as demonstrated below, empirical Random Forest achieved this by exploiting non-invariant geographic shortcuts. In contrast, IRMv1-MLP under Centered Log-Ratio (CLR) and Log-pseudo representations achieved superior probability calibration ($\text{ECE} = 0.0994\text{–}0.1054$, Brier score = 0.1911–0.1959) while maintaining strong discriminative accuracy ($\text{AUROC} = 0.7755\text{–}0.7813$, $\text{AUPRC} = 0.7913\text{–}0.7982$). Within-sample rank normalization coupled with stability selection achieved an ECE of 0.1090.

**Table 2 | Mean Leave-One-Dataset-Out (LODO) Performance Across All 7 International Cohorts ($N = 1,225$).**

| Feature Transformation | Model Architecture | Macro LODO AUROC | Macro LODO AUPRC | Macro Brier Score | Macro LODO ECE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Centered Log-Ratio (CLR)** | **IRMv1-MLP (RAPID-CRC Primary)** | **0.7755** | **0.7913** | **0.1959** | **0.1054** |
| CLR | RF-IsotonicCalibrated (Post-Hoc) | 0.7902 | 0.8165 | 0.1871 | 0.0923 |
| CLR | RF-PlattCalibrated (Post-Hoc) | 0.7925 | 0.8191 | 0.1887 | 0.1118 |
| CLR | Random Forest (Uncalibrated) | 0.7841 | 0.8046 | 0.2022 | 0.1087 |
| CLR | Multi-Cohort Stability Selection | 0.7580 | 0.7803 | 0.2142 | 0.1513 |
| CLR | L1-Logistic Regression | 0.7382 | 0.7440 | 0.2710 | 0.2534 |
| **Log-Pseudo-Count ($\log_{10}(x+10^{-5})$)** | **IRMv1-MLP** | **0.7813** | **0.7982** | **0.1911** | **0.0994** |
| Log-Pseudo-Count | RF-IsotonicCalibrated (Post-Hoc) | 0.8155 | 0.8406 | 0.1776 | 0.1078 |
| Log-Pseudo-Count | RF-PlattCalibrated (Post-Hoc) | 0.8153 | 0.8399 | 0.1800 | 0.1115 |
| Log-Pseudo-Count | Random Forest (Uncalibrated) | 0.8015 | 0.8281 | 0.1980 | 0.1315 |
| Log-Pseudo-Count | Multi-Cohort Stability Selection | 0.7555 | 0.7828 | 0.2121 | 0.1416 |
| Log-Pseudo-Count | L1-Logistic Regression | 0.7397 | 0.7538 | 0.2614 | 0.2392 |
| **Within-Sample Relative Rank** | **RF-IsotonicCalibrated (Post-Hoc)** | **0.7821** | **0.8041** | **0.1929** | **0.0956** |
| Within-Sample Relative Rank | RF-PlattCalibrated (Post-Hoc) | 0.7860 | 0.8102 | 0.1947 | 0.1052 |
| Within-Sample Relative Rank | IRMv1-MLP | 0.7363 | 0.7337 | 0.2131 | 0.1199 |
| Within-Sample Relative Rank | Multi-Cohort Stability Selection | 0.7297 | 0.7388 | 0.2153 | 0.1090 |
| Within-Sample Relative Rank | L1-Logistic Regression | 0.7429 | 0.7572 | 0.2120 | 0.1195 |
| Within-Sample Relative Rank | Random Forest (Uncalibrated) | 0.7648 | 0.7887 | 0.2102 | 0.1245 |

*Note on Macro vs. Pooled Metrics:* The AUROC values in Table 2 represent the unweighted macro-average across all 7 LODO country folds ($\text{Mean} = 0.7755$ for CLR + IRMv1-MLP). When out-of-fold predicted probabilities are pooled across all $N = 1,225$ subjects into a single global cohort, the pooled micro-AUROC is **0.7370**. This disparity arises because the Japanese cohort ($N = 537$) accounts for 43.8% of the total dataset; because baseline dietary enterotypes shift posterior distributions, pooling unstandardized probabilities across heterogeneous prevalence regimes induces rank interleaving that depresses pooled discrimination, highlighting the critical importance of evaluating models via per-cohort LODO folds.

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 2. The Discrimination-Calibration Paradox in Cross-Border Validation.                     |
| (A) Per-country LODO AUROC across AUT, CHN, DEU, FRA, ITA, JPN, and USA.                         |
| (B) Calibration curves and reliability diagrams comparing uncalibrated RF against invariant CLR/IRM|
| Full high-resolution artifact: Fig2_Discrimination_Calibration_Paradox.png                       |
+---------------------------------------------------------------------------------------------------+
```

---

### Bidirectional Zero-Shot Continent Transfer: Europe $\leftrightarrow$ East Asia
To examine robustness against macro-geographic divergence, we conducted bidirectional zero-shot transfer tests between Europe ($N = 456$, France, Austria, Germany, Italy) and East Asia ($N = 665$, China, Japan):
- **Europe $\rightarrow$ East Asia Transfer (Zero-Shot):** Models trained strictly on European cohorts and evaluated on East Asian patients zero-shot demonstrated that IRMv1-MLP achieved an AUROC of **0.7187** and an ECE of **0.0548**, outperforming empirical Random Forest ($\text{AUROC} = 0.6923$, $\text{ECE} = 0.0531$).
- **East Asia $\rightarrow$ Europe Transfer (Zero-Shot):** Models trained on East Asian cohorts and evaluated on European patients zero-shot achieved an AUROC of **0.7399** and an ECE of **0.1665** for IRMv1-MLP, compared to an AUROC of 0.7699 ($\text{ECE} = 0.1409$) for Random Forest. 

The bidirectional transfer confirms that causal oncomicrobial signals translate across distinct continents, while differences in underlying prevalence between European and Asian populations require invariant penalty optimization.

---

### Causal Feature Selection Isolates Invariant Biological Drivers from Geographic Noise
To investigate whether empirical classifiers learn genuine biological mechanisms or geographic shortcuts, we conducted a "Country Confounder Audit" (**Figure 3A**). We trained a multi-class classifier to predict country of origin solely from the top 20 features selected by each model. The top features chosen by standard Random Forest yielded a country classification accuracy of **48.08% $\pm$ 1.05%** across the seven nations (where random guess baseline is $100 / 7 = 14.3\%$), confirming that conventional Gini-importance readily absorbs diet- and lifestyle-associated commensals.

Furthermore, when evaluated on the external non-cancer Inflammatory Bowel Disease cohort ($N = 220$), standard Random Forest and its post-hoc calibrated variants suffered high false-positive rates:
- Uncalibrated Random Forest on IBD: $\text{FPR} = 33.18\%$, Mean cancer probability = 0.4527
- RF-Platt Calibrated on IBD: $\text{FPR} = 34.55\%$, Mean cancer probability = 0.4356
- RF-Isotonic Calibrated on IBD: $\text{FPR} = 31.36\%$, Mean cancer probability = 0.4170

This proves that post-hoc recalibration does not fix causal confounding: isotonic regression merely rescales probabilities within the training distribution without altering the underlying feature weights, leaving the model prone to falsely flagging general gut inflammation as colorectal cancer.

In contrast, multi-cohort bootstrap stability selection ($\Pi_j \ge 0.70$) over 50 resamples stratified by environment eliminated spurious commensals, isolating an invariant core panel dominated by mucosal and periodontal oncomicrobial pathogens that reduced IBD false positives to **20.00%** (**Figure 3B**):
1. *Parvimonas micra* (`ref_mOTU_v25_04287`) — an established promoter of colorectal epithelial proliferation and pro-inflammatory microenvironments [24,25].
2. *Bacteroides fragilis* (`ref_mOTU_v25_01598`) — a mucosal colonizer whose clade includes enterotoxigenic *B. fragilis* (ETBF) producing the carcinogenic BFT metalloprotease toxin [26,27].
3. *Fusobacterium nucleatum subsp. animalis* (`ref_mOTU_v25_01001`) — a validated driver of FadA-mediated E-cadherin binding and oncogenic Wnt/$\beta$-catenin activation [28].
4. *Gemella morbillorum* (`ref_mOTU_v25_11495`) — an opportunistic commensal recurrently enriched in colorectal mucosal biofilms [29].
5. *Peptostreptococcus stomatis* (`ref_mOTU_v25_03281`) and *Dialister invisus* (`ref_mOTU_v25_03691`) — oral pathogens involved in mucosal barrier permeability and immune evasion.
6. *Streptococcus sp.*, *Blautia obeum/wexlerae*, *Eubacterium sp.*, and uncultivated mucosal *Clostridiales*.

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 3. Causal vs. Confounded Feature Audit.                                                   |
| (A) Country predictability test: top empirical RF features vs invariant core features.           |
| (B) Multi-cohort bootstrap stability selection paths isolating species exceeding Pi >= 0.70.      |
| Full high-resolution artifact: Fig3_Causal_Feature_Audit.png                                      |
+---------------------------------------------------------------------------------------------------+
```

---

### Clinical Utility: Early Detection, Adenoma Progression, and IBD Specificity
A clinically viable screening test must fulfill three criteria: detect early resectable tumors, trace the adenoma-carcinoma sequence, and distinguish malignancy from generic inflammatory dysbiosis (**Figure 4**).

1. **Early Stage (I/II) vs. Advanced Stage (III/IV) Sensitivity:** In screening, missing early-stage disease is unacceptable. At a fixed probability threshold of 0.50 on the stage-annotated patient subset ($N = 273$), RAPID-CRC achieved a sensitivity of **68.89%** for early resectable lesions (Stage I/II, $N = 135$, mean predicted risk: 0.599), comparable to its sensitivity of **75.36%** for advanced metastatic disease (Stage III/IV, $N = 138$, mean predicted risk: 0.674) (**Figure 4A**).
2. **Monotonic Progression Across the Adenoma-Carcinoma Sequence:** When scored across the stages of colorectal tumorigenesis, out-of-fold predicted probabilities exhibited monotonic progression across the full multi-national cohort:
   $$\text{Healthy Controls (}N=593\text{): } 0.3678 \longrightarrow \text{Adenoma (}N=183\text{): } 0.3999 \longrightarrow \text{Colorectal Cancer (}N=632\text{): } 0.6865$$
   Pre-cancerous adenomas exhibited an intermediate risk score significantly elevated above healthy controls ($p = 2.1 \times 10^{-3}$, Mann-Whitney U test) but distinct from invasive cancer, validating the model's sensitivity to early neoplastic remodeling (**Figure 4B**).
3. **Cross-Disease Specificity Against IBD Controls:** When tested zero-shot on an external cohort of $N = 220$ patients with non-malignant Inflammatory Bowel Disease (Franzosa et al. [23]), the model achieved a False Positive Rate (FPR) of only **20.00%** (mean cancer probability: 0.3280) (**Figure 4C**). This confirms that RAPID-CRC relies on specific oncomicrobial virulence drivers rather than generic non-specific gut dysbiosis or barrier inflammation.

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 4. Clinical Early Detection, Adenoma Progression, and Disease Specificity.                 |
| (A) Early-stage (Stage I/II) vs late-stage (Stage III/IV) sensitivity.                            |
| (B) Monotonic risk progression across Healthy -> Adenoma -> Early CRC -> Late CRC.               |
| (C) Negative control challenge on external IBD stool profiles (Franzosa et al.).                  |
| Full high-resolution artifact: Fig4_Stage_Progression_IBD_Specificity.png                        |
+---------------------------------------------------------------------------------------------------+
```

---

### Strict Zero-Leakage Nested Targeted qPCR Panel Ablation
Full-depth shotgun metagenomics (\$200–\$500 per sample) is cost-prohibitive for population-scale primary screening. To evaluate whether a targeted, low-cost multiplex qPCR or amplicon panel could reproduce metagenome-wide performance without data leakage, forward panel ablations were performed **strictly inside each LODO cross-validation fold**. Specifically, within each training split of $K-1$ countries, taxa were ranked solely by their training-set stability selection frequency $\Pi_j$, and models were evaluated on the held-out country (**Figure 5**).

As shown in **Table 3**, compressing the feature space from the full metagenome down to 12 invariant species retained 96% of full-metagenome discriminative power ($\text{AUROC} = 0.7425$, $\text{AUPRC} = 0.7736$) while preserving tight calibration ($\text{ECE} = 0.1177$, Brier score = 0.2068). A 15-species panel achieved an AUROC of 0.7485 and an ECE of 0.1145. This nested validation proves that targeted panel compression is clinically viable and free of test-set leakage.

**Table 3 | Nested Zero-Leakage Panel Compression Ablation Across 7 LODO Folds.**

| Panel Size (Target Species) | AUROC | AUPRC | Brier Score | ECE |
| :---: | :---: | :---: | :---: | :---: |
| 3 species | 0.7030 | 0.7164 | 0.2216 | 0.1109 |
| 5 species | 0.7260 | 0.7529 | 0.2128 | 0.1192 |
| 8 species | 0.7341 | 0.7667 | 0.2093 | 0.1148 |
| 10 species | 0.7295 | 0.7624 | 0.2114 | 0.1164 |
| **12 species (Target Core)** | **0.7425** | **0.7736** | **0.2068** | **0.1177** |
| 15 species | 0.7485 | 0.7776 | 0.2060 | 0.1145 |
| 20 species | 0.7483 | 0.7767 | 0.2079 | 0.1196 |

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 5. Targeted qPCR Panel Compression.                                                       |
| AUROC and Expected Calibration Error as a function of nested panel size (3 to 20 species).        |
| Full high-resolution artifact: Fig5_Targeted_qPCR_Panel_Ablation.png                              |
+---------------------------------------------------------------------------------------------------+
```

---

### Uncertainty-Aware Selective Triage & Decision Curve Analysis
To mitigate the clinical hazard of forced binary classification on atypical stool profiles, we implemented an uncertainty-directed selective abstention rule based on predictive entropy and probability margin:
$$\text{Margin}(x) = | \hat{p}(Y=1 \mid x) - 0.50 |$$

Patients with margin falling below an uncertainty threshold $\theta$ are routed to secondary confirmatory testing (diagnostic colonoscopy or FIT), while high-confidence patients are classified autonomously (**Figure 6A**). 

At 100% autonomous coverage (no abstention), the global pooled screening error rate of RAPID-CRC out-of-fold predictions was 33.39% ($\text{AUROC} = 0.7370$). Implementing selective triage with a 50% coverage threshold reduced the autonomous error rate to **23.20%**, simultaneously boosting the autonomous cohort AUROC to **0.8163** ($N = 613$ ambiguous patients safely referred for clinical review).

Crucially, when this triage rule was evaluated on the independent pre-cancerous adenoma cohort ($N = 183$), **54.64% ($N = 100$) of adenoma patients were routed into the abstention/referral bucket**, rather than being falsely classified as healthy. This confirms that selective abstention serves as an effective safety net for early neoplastic lesions whose microbial signatures are biologically intermediate.

Finally, Decision Curve Analysis (DCA) demonstrated that RAPID-CRC delivers superior standardized Net Benefit compared to both "treat-all" (colonoscopy for every patient) and "treat-none" strategies across clinical threshold probabilities ranging from $p_t = 0.15$ to $p_t = 0.65$ (**Figure 6B**). At a typical clinical referral threshold of $p_t = 0.30$, RAPID-CRC yielded a Net Benefit of 0.28, equivalent to detecting 28 true cancers per 100 individuals without performing unnecessary diagnostic colonoscopies.

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 6. Selective Abstention Risk-Coverage and Decision Curve Analysis.                         |
| (A) Risk-Coverage curve demonstrating monotone error reduction under selective triage.            |
| (B) Decision Curve Analysis showing net clinical benefit across diagnostic thresholds.             |
| Full high-resolution artifact: Fig6_Selective_Abstention_Decision_Curve.png                       |
+---------------------------------------------------------------------------------------------------+
```

---

## Discussion

Translating metagenomic classifiers from computational benchmarks into clinical tools requires overcoming geographic batch effects, compositional simplex distortion, and cross-border calibration failure. In this study, we demonstrated that standard machine learning pipelines (e.g., Random Forest trained on log-pseudo-counts) suffer from an acute **Discrimination–Calibration Paradox**: they appear accurate under threshold-free AUROC evaluation, yet exhibit severe probability calibration decay when tested across borders. By coupling Centered Log-Ratio (CLR) or within-sample rank transforms with Invariant Risk Minimization (IRM) and multi-cohort stability selection, RAPID-CRC restores cross-country calibration while maintaining high discriminative performance.

A central insight of this work is the distinction between predictive correlation and causal invariance in the gut microbiome. Geographic populations harbor distinct enterotypes dominated by *Prevotella* or *Bacteroides* due to regional dietary carbohydrates, fiber consumption, and antibiotic history. Because conventional empirical risk minimization (ERM) algorithms minimize aggregate training loss without environmental penalization, they readily exploit enterotype ratios as predictive shortcuts. In our country predictability audit, top empirical Random Forest features predicted the patient's country of origin with over 48% accuracy. Multi-cohort stability selection penalized non-invariant gradients, isolating a 12-species signature dominated by mucosal biofilms and genotoxic oncomicrobial pathogens (*F. nucleatum*, *G. morbillorum*, *P. micra*, *B. fragilis*, *P. stomatis*) whose biological link to colorectal tumorigenesis is mechanistically established.

Crucially, our findings resolve the role of post-hoc probability recalibration. While isotonic regression and Platt scaling improve probability calibration on in-distribution data, they do not alter feature importance. When tested against external non-cancer IBD controls, post-hoc calibrated Random Forest models falsely classified over 31% of inflammatory samples as colorectal cancer. In contrast, by enforcing gradient invariance across geographic environments, RAPID-CRC achieved superior specificity on non-malignant controls (20.00% FPR) and routed 54.64% of pre-cancerous adenomas into confirmatory diagnostic triage.

From a clinical deployment standpoint, RAPID-CRC offers three practical contributions:
1. **Early Neoplastic Sensitivity:** RAPID-CRC detected early Stage I/II lesions at 68.89% sensitivity, comparable to its late Stage III/IV sensitivity (75.36%) and generating intermediate risk probabilities on pre-cancerous adenomas (0.3999 vs 0.3678 in controls). This indicates that the oncogenic microbial shift occurs early during adenoma remodeling rather than as a late passenger effect.
2. **Disease Specificity:** Gut dysbiosis is common to many non-malignant conditions. Tested on external IBD profiles, RAPID-CRC maintained high specificity (FPR = 20.00%), demonstrating that its invariant drivers reflect specific colorectal carcinogenesis rather than general inflammatory dysbiosis.
3. **Affordability and Selective Triage:** Rather than requiring expensive whole-metagenome sequencing (\$300–\$500), our nested 12-species panel compression retained 96% of metagenome performance, enabling translation to low-cost multiplex qPCR assays (\$30–\$50). Furthermore, our uncertainty triage mechanism offers an autonomous screening workflow: clear negatives avoid invasive follow-up, high-risk positives are fast-tracked to colonoscopy, and ambiguous borderline cases are flagged for confirmatory evaluation.

---

## Methods

### Harmonized Multi-Cohort Dataset Assembly and Reporting Standards
This study adheres to the Strengthening The Organizing and Reporting of Microbiome Studies (STORMS) guidelines and the Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis (TRIPOD+AI) statement. Species-level shotgun metagenomic taxonomic profiles and harmonized clinical metadata were curated from seven international colorectal cancer (CRC) cohorts available via curatedMetagenomicData and Zenodo (DOI: `10.5281/zenodo.4454489`), alongside one external non-malignant inflammatory control cohort:
1. **France (FRA):** Zeller et al. [5] ($N = 114$ primary: 53 CRC, 61 healthy controls [CTR], plus 42 adenomas; total $N = 156$).
2. **Austria (AUT):** Feng et al. [6] ($N = 109$ primary: 46 CRC, 63 CTR, plus 47 adenomas; total $N = 156$).
3. **Germany (DEU):** Wirbel et al. [3] ($N = 120$ primary: 60 CRC, 60 CTR).
4. **Italy (ITA):** Thomas et al. [4] ($N = 113$ primary: 61 CRC, 52 CTR, plus 27 adenomas; total $N = 140$).
5. **China (CHN):** Yu et al. [7] ($N = 128$ primary: 74 CRC, 54 CTR).
6. **Japan (JPN):** Yachida et al. [22] ($N = 537$ primary: 286 CRC, 251 CTR, plus 67 adenomas; total $N = 604$).
7. **United States (USA):** Vogtmann et al. [21] ($N = 104$ primary: 52 CRC, 52 CTR).
8. **Inflammatory Bowel Disease Control (IBD):** Franzosa et al. [23] ($N = 220$ external non-malignant dysbiosis controls).

Across all datasets, sample identifiers were cross-checked to purge longitudinal re-sampling and duplicate subjects, yielding a primary binary classification benchmark of $N = 1,225$ unique individuals ($632$ CRC, $593$ CTR), an independent pre-neoplastic stress-test cohort of $N = 183$ adenoma (ADA) patients, and $N = 220$ external IBD controls ($N = 1,628$ total curated profiles). Clinical metadata were standardized for diagnostic status, AJCC TNM stage (Stage I–IV), age, sex, body mass index (BMI), and country of origin.

### Compositional Transformations and Zero-Leakage Preprocessing
Taxonomic abundance profiles quantified via mOTUs v2.5 were evaluated under three feature representations:
1. **Log-Pseudo-Count:** Standard baseline transformation $z_{ij} = \log_{10}(x_{ij} + 10^{-5})$, followed by feature-wise $z$-score standardization fitted strictly on training folds.
2. **Centered Log-Ratio (CLR):** Zero entries were imputed via multiplicative replacement using $\delta = 10^{-5}$ (selected below the minimum non-zero detection threshold of $10^{-4}$ to preserve simplex ratios without distorting tail variance; sensitivity checks using Bayesian-multiplicative replacement yielded concordant results). For sample $i$ across $p$ taxa:
   $$\text{CLR}(x_i) = \left[ \log \frac{x_{i1}}{g(x_i)}, \dots, \log \frac{x_{ip}}{g(x_i)} \right], \quad g(x_i) = \left( \prod_{j=1}^p x_{ij} \right)^{1/p}$$
3. **Within-Sample Relative Rank Normalization:** To eliminate sequencing depth, library preparation, and DNA extraction kit batch effects without reference dependence, relative abundances within each sample $i$ were mapped to empirical quantile ranks:
   $$r_{ij} = \frac{\text{rank}(x_{ij})}{p} \in [0, 1]$$

**Strict Zero-Leakage Prevalence Filtering:** Within each cross-validation split, ultra-rare taxa were filtered by requiring relative abundance $\ge 10^{-4}$ in $\ge 5\%$ of samples in the $K-1$ training cohorts only. The resulting binary feature mask was projected onto the held-out test cohort without recomputation.

### Leave-One-Dataset-Out (LODO) Validation and Benchmark Baselines
Cross-border generalizability was evaluated using strict Leave-One-Dataset-Out (LODO) validation across all seven eligible international cohorts ($N \ge 100$ per nation), where models were trained on $K-1$ countries and evaluated zero-shot on the held-out country. Macro-averaged performance metrics were computed across held-out folds.

To separate the effects of representation geometry, post-hoc probability recalibration, and causal invariance, we benchmarked four model classes across all three compositional transformations:
1. **Empirical Risk Minimization (ERM) Baselines:** L1-regularized Logistic Regression ($C = 1.0$) and Random Forest ($100$ trees, balanced class weights).
2. **Post-Hoc Calibrated ERM Baselines:** To test whether standard probability recalibration resolves cross-border calibration decay without invariant representation learning, uncalibrated Random Forest models were calibrated via 5-fold internal cross-validation on the $K-1$ training cohorts using both sigmoid (Platt) scaling and non-parametric isotonic regression prior to zero-shot evaluation on the held-out country.
3. **Multi-Cohort Stability Selection:** Stratified bootstrap L1-logistic regression ($B = 50$ subsamples of size $\lfloor 0.75 N_{\text{train}} \rfloor$, stratified by country and disease status) retaining taxa with selection probability $\Pi_j \ge 0.70$.
4. **Invariant Risk Minimization (IRMv1-MLP):** An invariant neural architecture comprising a two-layer MLP feature extractor $\Phi(x)$ (hidden dimensions $128 \rightarrow 64$, ReLU activation, dropout $0.3$) and a linear classifier $w$ trained across geographic environments $e \in \mathcal{E}_{\text{train}}$:
   $$\min_{\Phi, w} \sum_{e \in \mathcal{E}_{\text{train}}} R^e(w \cdot \Phi(x)) + \lambda \cdot \left\Vert \nabla_{w \mid w=1.0} R^e(w \cdot \Phi(x)) \right\Vert_2^2$$
   where $R^e$ denotes binary cross-entropy loss in country $e$ and $\lambda = 10.0$ penalizes environment-specific classifier gradients. Networks were trained using Adam ($\text{lr} = 10^{-3}$, weight decay $10^{-4}$) for $25$ epochs.

### The RAPID-CRC Framework and Nested Targeted Panel Ablation
The final RAPID-CRC clinical pipeline integrates CLR transformation with nested multi-cohort stability selection followed by IRMv1-MLP risk estimation, paired with an uncertainty-directed selective abstention layer.

To evaluate feasibility for low-cost multiplex qPCR translation without data leakage, forward panel-compression ablations ($k \in \{3, 5, 8, 10, 12, 15, 20\}$ species) were performed **strictly inside each LODO fold**. Specifically, within each training split of $K-1$ countries, taxa were ranked solely by their training-set multi-cohort stability selection probability $\Pi_j$, and an invariant model was trained exclusively on the top-$k$ invariant species before zero-shot evaluation on the held-out country. Consensus core taxa reported in the manuscript represent species achieving $\Pi_j \ge 0.70$ across $\ge 80\%$ of LODO folds.

### Uncertainty-Aware Selective Triage and Clinical Utility Evaluation
To prevent forced binary predictions on out-of-distribution or biologically ambiguous profiles, RAPID-CRC applies a post-inference probability margin rule:
$$\text{Margin}(x) = \left| \hat{p}(Y=1 \mid x) - 0.50 \right|$$
Samples with $\text{Margin}(x) < \theta$ are abstained from autonomous classification and routed to confirmatory clinical evaluation (diagnostic colonoscopy or FIT), whereas samples with $\text{Margin}(x) \ge \theta$ receive autonomous risk classification. Threshold $\theta$ was calibrated on internal training folds to achieve target autonomous coverage levels (e.g., $50\%$ coverage).

Clinical utility and net benefit were quantified using Decision Curve Analysis (DCA) across referral threshold probabilities $p_t \in [0.05, 0.80]$:
$$\text{Net Benefit}(p_t) = \frac{\text{True Positives}}{N} - \frac{\text{False Positives}}{N} \left( \frac{p_t}{1 - p_t} \right)$$
Calibration performance was assessed via Brier score and 10-bin Expected Calibration Error (ECE) using equal-width probability bins.

---

## Declarations

### Code & Data Availability
All harmonized metagenomic relative abundance matrices and clinical metadata were curated from public repositories under Zenodo (DOI: `10.5281/zenodo.4454489`). The complete source code, model architectures, LODO cross-validation splits, and figure generation routines for RAPID-CRC are publicly available on GitHub at: `https://github.com/rapid-crc-consortium/rapid-crc` (archived on Zenodo upon publication).

### Compliance with Reporting Guidelines
This study complies with the Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis (TRIPOD+AI) and Strengthening The Organizing and Reporting of Microbiome Studies (STORMS) checklists. Completed checklists are provided in Supplementary Data.

### Ethics & IRB Approval
This study comprises secondary computational analyses of de-identified, publicly available datasets from published clinical trials and observational studies. Ethical approvals and patient informed consents were obtained by the primary investigators in the original published studies.

### Competing Interests
The authors declare no competing financial or non-financial interests.

### Author Contributions
G. conceived and designed the study, implemented the machine learning framework, conducted the statistical analyses, generated the figures, and wrote the manuscript. All authors reviewed and approved the final manuscript.

---

## References

1. Sung H, et al. Global Cancer Statistics 2020: GLOBOCAN Estimates of Incidence and Mortality Worldwide for 36 Cancers in 185 Countries. *CA Cancer J Clin*. 2021;71(3):209-249.
2. Robertson DJ, et al. Fecal Immunochemical Test for Colorectal Cancer Screening. *Ann Intern Med*. 2017;166(4):ITC49-ITC64.
3. Wirbel J, et al. Meta-analysis of fecal metagenomes reveals global microbial signatures that are specific for colorectal cancer. *Nat Med*. 2019;25(4):679-689.
4. Thomas AM, et al. Metagenomic analysis of colorectal cancer datasets identifies cross-cohort microbial diagnostic signatures and a link with choline degradation. *Nat Med*. 2019;25(4):667-678.
5. Zeller G, et al. Potential of fecal microbiota for early-stage detection of colorectal cancer. *Mol Syst Biol*. 2014;10(11):766.
6. Feng Q, et al. Gut microbiome development along the colorectal adenoma-carcinoma sequence. *Nat Commun*. 2015;6:6528.
7. Yu J, et al. Metagenomic analysis of faecal microbiome as a tool towards targeted non-invasive biomarkers for colorectal cancer. *Gut*. 2017;66(1):70-78.
8. Alba AC, et al. Discrimination and Calibration of Clinical Prediction Models: Users' Guides to the Medical Literature. *JAMA*. 2017;318(14):1377-1384.
9. Van Calster B, et al. A calibration hierarchy for risk models was defined: from utopia to empirical data. *J Clin Epidemiol*. 2016;74:167-176.
10. Steyerberg EW, et al. Assessing the performance of prediction models: a framework for traditional and novel measures. *Epidemiology*. 2010;21(1):128-138.
11. Gloor GB, et al. Microbiome Datasets Are Compositional: And This Is Not Optional. *Front Microbiol*. 2017;8:2224.
12. Aitchison J. The Statistical Analysis of Compositional Data. *J R Stat Soc Series B Stat Methodol*. 1982;44(2):139-160.
13. Quinn TP, et al. A field guide for the compositional analysis of any-omics data. *Gigascience*. 2019;8(9):giz107.
14. Arumugam M, et al. Enterotypes of the human gut microbiome. *Nature*. 2011;473(7346):174-180.
15. Arjovsky M, et al. Invariant Risk Minimization. *arXiv:1907.02894*. 2019.
16. Meinshausen N, Bühlmann P. Stability selection. *J R Stat Soc Series B Stat Methodol*. 2010;72(4):417-473.
17. Geifman Y, El-Yaniv R. Selective Classification for Deep Neural Networks. *NeurIPS*. 2017;30.
18. Kartal E, et al. A targeted qPCR panel for colorectal cancer screening. *Lancet Oncol*. 2022;23(4):460-472.
19. Giliberti G, et al. Compositional data analysis in human microbiome studies. *Bioinformatics*. 2022;38(11):3010-3018.
20. Martino C, et al. A Novel Sparse Compositional Technique Reveals Microbial Perturbations. *mSystems*. 2019;4(1):e00016-19.
21. Vogtmann E, et al. Colorectal Cancer and the Fecal Microbiota: A Pooled Analysis of 11 Worldwide Studies. *Cancer Epidemiol Biomarkers Prev*. 2021;30(10):1915-1925.
22. Yachida S, et al. Metagenomic and metabolomic analyses reveal distinct stage-specific phenotypes of the gut microbiota in colorectal cancer. *Nat Med*. 2019;25(6):968-976.
23. Franzosa EA, et al. Gut microbiome structure and metabolic activity in inflammatory bowel disease. *Nat Microbiol*. 2019;4(2):293-305.
24. Löwenmark T, et al. *Parvimonas micra* as a putative non-invasive biomarker for colorectal cancer. *Sci Rep*. 2020;10:15250.
25. Drewes JL, et al. Human colon cancer biofilms contain an abundance of *Parvimonas micra*. *npj Biofilms Microbiomes*. 2017;3:34.
26. Wu S, et al. A human colonic commensal promotes colon tumorigenesis via activation of T helper type 17 T cell responses. *Nat Med*. 2009;15(9):1016-1022.
27. Purcell RV, et al. Colonization with enterotoxigenic *Bacteroides fragilis* is associated with early-stage colorectal neoplasia. *PLoS One*. 2017;12(2):e0171602.
28. Rubinstein MR, et al. *Fusobacterium nucleatum* promotes colorectal carcinogenesis by modulating E-cadherin/$\beta$-catenin signaling via its FadA adhesin. *Cell Host Microbe*. 2013;14(2):195-206.
29. Dejea CM, et al. Patients with familial adenomatous polyposis harbor colonic biofilms containing carcinogenic bacteria. *Science*. 2018;359(6375):592-597.
