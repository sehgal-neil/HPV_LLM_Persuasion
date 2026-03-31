# HPV Vaccination Chatbot RCT — Public Code and Data

This repository contains the anonymised dataset and analysis code for the
manuscript:

Large Language Model–Based Chatbot Conversations and Parental Intentions for HPV Vaccination for Children: A Randomized Clinical Trial


---

## Contents

| File / folder | Description |
|---|---|
| `itt_reanalysis_public.py` | Main ITT analysis (MICE + OLS, ~20 min) |
| `generate_figures_and_tables.py` | Generates all figures and supplementary tables from pre-computed results |
| `itt_outputs/data/itt_master_dataset.csv` | Anonymised participant-level dataset (N=1,297) |
| `itt_outputs/data/avg_imputed_immediate_intent.csv` | Per-participant MICE-averaged immediate intent (for Fig A) |

---

## What was removed

The following were removed from the public dataset to protect participant privacy:

- **Participant identifiers**: Prolific IDs, CloudResearch Connect IDs, Qualtrics
  response/session IDs. Replaced with a randomly assigned `anonymous_id` that
  links `itt_master_dataset.csv` to `avg_imputed_immediate_intent.csv`.
- **Conversation logs**: Full chatbot conversation transcripts (`chathistory*` columns).
- **IP addresses and geolocation coordinates**.
- **Device fingerprinting**: Browser, OS, screen resolution.

Retained variables include arm assignment, all recoded/categorical outcomes and
covariates, baseline and follow-up intent scores, and derived flag variables used
in the analysis.

---

## How to run


Full replication from anonymised data (~20 min)

```bash
python itt_reanalysis_public.py
```

Runs 50 MICE imputations (PMM, k=10 neighbours, seed 20260321), pools estimates
using Rubin's rules, and regenerates all output files.

---

## Requirements

```
Python >= 3.9
pandas
numpy
scipy
statsmodels
matplotlib
seaborn
openpyxl
```

Install with:

```bash
pip install pandas numpy scipy statsmodels matplotlib seaborn openpyxl
```

---

## Variable dictionary

Key variables in `itt_master_dataset.csv`:

| Variable | Description |
|---|---|
| `anonymous_id` | Anonymous participant identifier (links to avg_imputed file) |
| `assigned_arm` | Randomised arm: No_Message / CDC / Chatbot_Long / Chatbot_Short |
| `assigned_platform` | Recruitment platform: prolific / connect |
| `baseline_hpv_intent` | Baseline HPV vaccination likelihood (0–100) |
| `immediate_intent` | Post-intervention HPV vaccination likelihood (0–100) |
| `day15_intent` | 15-day follow-up HPV vaccination likelihood (0–100; 100 if vaccinated) |
| `day45_intent` | 45-day follow-up HPV vaccination likelihood (0–100; 100 if vaccinated) |
| `day15_vaccinated` | Child vaccinated by 15-day follow-up (0/1) |
| `day45_vaccinated` | Child vaccinated by 45-day follow-up (0/1) |
| `baseline_pacv` | Baseline PACV-5 hesitancy score (0–6) |
| `is_per_protocol_930` | complete-case indicator (0/1) |
| `p_initial` | Child's first initial (single letter) |
