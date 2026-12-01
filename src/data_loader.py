"""
Harmonized Data Loader for Multi-Cohort Shotgun Metagenomic Colorectal Cancer Studies
- Parses metadata and mOTUs taxonomic abundance profiles
- Implements strict patient-level deduplication
- Enforces leakage-free feature filtering (computed strictly on training folds)
- Prepares Leave-One-Dataset-Out (LODO) and Continent transfer splits
"""

import os
import glob
import numpy as np
import pandas as pd

COHORT_SPECS = {
    "Zeller_2014": {"country": "France", "code": "FRA", "continent": "Europe"},
    "Feng_2015": {"country": "Austria", "code": "AUT", "continent": "Europe"},
    "Yu_2017": {"country": "China", "code": "CHN", "continent": "East_Asia"},
    "Vogtmann_2016": {"country": "USA", "code": "USA", "continent": "North_America"},
    "Wirbel_2019": {"country": "Germany", "code": "DEU", "continent": "Europe"},
    "Thomas_2019": {"country": "Italy", "code": "ITA", "continent": "Europe"},
    "Yachida_2019": {"country": "Japan", "code": "JPN", "continent": "East_Asia"},
}

def load_all_cohorts(data_dir):
    """
    Loads all CRC cohorts and harmonizes sample metadata and taxonomic profiles.
    Returns:
        df_profiles: pd.DataFrame (samples x species relative abundance)
        df_meta: pd.DataFrame (sample metadata, country, group, AJCC stage, etc.)
    """
    meta_dir = os.path.join(data_dir, "metadata")
    motus_dir = os.path.join(data_dir, "motus")
    
    all_profiles = []
    all_meta = []
    
    for study_id, info in COHORT_SPECS.items():
        meta_file = os.path.join(meta_dir, f"meta_{study_id}.tsv")
        motus_file = os.path.join(motus_dir, f"{study_id}_motus.tsv")
        
        if not os.path.exists(meta_file) or not os.path.exists(motus_file):
            print(f"[Warning] Missing files for {study_id}, skipping.")
            continue
            
        meta = pd.read_csv(meta_file, sep="\t")
        motus = pd.read_csv(motus_file, sep="\t", index_col=0)
        
        # Remove unassigned row '-1'
        if "-1" in motus.index:
            motus = motus.drop("-1", axis=0)
            
        # Standardize sample column names
        # Metadata sample ID column
        id_col = "Sample_ID" if "Sample_ID" in meta.columns else meta.columns[0]
        meta = meta.dropna(subset=[id_col])
        meta[id_col] = meta[id_col].astype(str)
        
        # Keep only samples present in both metadata and abundance matrix
        common_samples = [s for s in meta[id_col] if s in motus.columns]
        if len(common_samples) == 0:
            print(f"[Warning] No overlapping samples for {study_id}")
            continue
            
        meta = meta[meta[id_col].isin(common_samples)].copy()
        
        # Deduplicate patients if External_ID or subject ID exists and is informative
        ext_col = "External_ID" if "External_ID" in meta.columns else None
        if ext_col and meta[ext_col].nunique() > 1:
            meta = meta.drop_duplicates(subset=[ext_col], keep="first")
            common_samples = meta[id_col].tolist()
            
        motus_subset = motus[common_samples].T # Now samples x species
        
        # Convert raw counts to relative abundances (sum to 1)
        row_sums = motus_subset.sum(axis=1)
        row_sums[row_sums == 0] = 1.0
        motus_rel = motus_subset.div(row_sums, axis=0)
        
        # Add standardized columns to metadata
        meta["Study"] = study_id
        meta["Country_Name"] = info["country"]
        meta["Country_Code"] = info["code"]
        meta["Continent"] = info["continent"]
        
        # Harmonize Group (CRC, CTR, ADA)
        grp_col = "Group" if "Group" in meta.columns else "group"
        if grp_col in meta.columns:
            meta["Standard_Group"] = meta[grp_col].str.upper()
        else:
            meta["Standard_Group"] = "UNKNOWN"
            
        # AJCC stage harmonization
        stage_col = "AJCC_stage" if "AJCC_stage" in meta.columns else "ajcc_stage"
        if stage_col in meta.columns:
            meta["AJCC_Clean"] = meta[stage_col].fillna("Unknown").astype(str).str.strip().str.upper()
        else:
            meta["AJCC_Clean"] = "Unknown"
            
        meta = meta.set_index(id_col)
        motus_rel.index = meta.index
        
        all_profiles.append(motus_rel)
        all_meta.append(meta)
        print(f"Loaded {study_id} ({info['country']}): {len(meta)} samples.")

    # Harmonize features across all studies by filling missing taxa with 0.0
    combined_profiles = pd.concat(all_profiles, axis=0).fillna(0.0)
    combined_meta = pd.concat(all_meta, axis=0)
    
    print(f"Total Combined Cohort: {combined_profiles.shape[0]} samples x {combined_profiles.shape[1]} species.")
    return combined_profiles, combined_meta

def load_ibd_cohort(data_dir):
    """
    Loads Franzosa et al. (2019) / HMP2 IBD negative control cohort.
    Used to test cross-disease specificity against non-CRC dysbiosis.
    """
    meta_file = os.path.join(data_dir, "metadata", "meta_Franzosa_2019.tsv")
    motus_file = os.path.join(data_dir, "motus", "Franzosa_2019_motus.tsv")
    
    if not os.path.exists(meta_file) or not os.path.exists(motus_file):
        return None, None
        
    meta = pd.read_csv(meta_file, sep="\t")
    motus = pd.read_csv(motus_file, sep="\t", index_col=0)
    if "-1" in motus.index:
        motus = motus.drop("-1", axis=0)
        
    id_col = "Sample_ID" if "Sample_ID" in meta.columns else meta.columns[0]
    common = [s for s in meta[id_col].astype(str) if s in motus.columns]
    
    meta = meta[meta[id_col].astype(str).isin(common)].copy()
    motus_sub = motus[common].T
    row_sums = motus_sub.sum(axis=1)
    row_sums[row_sums == 0] = 1.0
    motus_rel = motus_sub.div(row_sums, axis=0)
    
    meta = meta.set_index(id_col)
    motus_rel.index = meta.index
    print(f"Loaded IBD Negative Control (Franzosa 2019): {len(meta)} samples.")
    return motus_rel, meta

def filter_prevalence_train_only(X_train, X_test, min_rel_abund=1e-4, min_prevalence=0.05):
    """
    Filters ultra-rare noise taxa strictly on the training set:
    Retains species present at >= min_rel_abund in >= min_prevalence of training samples.
    Applies the resulting feature mask to X_test without looking at test samples.
    """
    n_train = len(X_train)
    prevalence = np.mean(X_train >= min_rel_abund, axis=0)
    feature_mask = prevalence >= min_prevalence
    return feature_mask
