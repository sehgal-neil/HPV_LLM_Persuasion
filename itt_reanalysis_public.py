# =============================================================================
# itt_reanalysis_public.py
# Public analysis script for:
#   "Conversational AI Chatbots for HPV Vaccination: A Randomized Trial"
#
# This script reproduces all primary and sensitivity analyses reported in the
# manuscript.  It reads from the anonymised master dataset in
# itt_outputs/data/itt_master_dataset.csv and runs MICE imputation (~20 min).
#
# Quick start (figures/tables only, no MICE):
#   python generate_figures_and_tables.py
#
# Requirements: Python >=3.9, pandas, numpy, scipy, statsmodels, matplotlib,
#               seaborn, openpyxl
# MICE seed: 20260321
# =============================================================================

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / "itt_outputs" / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency
from statsmodels.imputation.mice import MICEData


OUTPUT_DIR = BASE_DIR / "itt_outputs"
DATA_DIR = OUTPUT_DIR / "data"
TABLE_DIR = OUTPUT_DIR / "tables"
FIG_DIR = OUTPUT_DIR / "figures"



ARM_ORDER = ["No_Message", "CDC", "Chatbot_Long", "Chatbot_Short"]
ARM_LABELS = {
    "No_Message": "No Message",
    "CDC": "Public Health Reading Material",
    "Chatbot_Long": "Default Chatbot",
    "Chatbot_Short": "Conversational Chatbot",
}
RANDOM_SEED = 20260321


def ensure_output_dirs() -> None:
    for path in [OUTPUT_DIR, DATA_DIR, TABLE_DIR, FIG_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".mplconfig"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)


def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def lower_clean(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def bool_flag_to_int(series: pd.Series) -> pd.Series:
    return series.astype("boolean").fillna(False).astype(int)


def map_pacv_1_to_4(series: pd.Series) -> pd.Series:
    return series.map(
        {
            "Strongly Agree": 0,
            "Agree": 0,
            "Strongly agree": 0,
            "Neutral": 1,
            "Disagree": 1,
            "Strongly Disagree": 1,
        }
    )


def map_pacv_5(series: pd.Series) -> pd.Series:
    return series.map(
        {
            "Not at all hesitant": 0,
            "Not too hesitant": 0,
            "Not sure/I don’t know": 1,
            "Not sure/I don't know": 1,
            "Somewhat hesitant": 2,
            "Very hesitant": 2,
        }
    )


def pooled_sd(x: pd.Series, y: pd.Series) -> float:
    x = x.dropna()
    y = y.dropna()
    if len(x) < 2 or len(y) < 2:
        return np.nan
    s1 = x.std(ddof=1)
    s2 = y.std(ddof=1)
    return math.sqrt(((len(x) - 1) * s1**2 + (len(y) - 1) * s2**2) / (len(x) + len(y) - 2))


def smd_continuous(x: pd.Series, group: pd.Series) -> float:
    grp1 = x[group == 1]
    grp0 = x[group == 0]
    psd = pooled_sd(grp1, grp0)
    if not np.isfinite(psd) or psd == 0:
        return np.nan
    return (grp1.mean() - grp0.mean()) / psd


def smd_binary(x: pd.Series, group: pd.Series) -> float:
    p1 = x[group == 1].mean()
    p0 = x[group == 0].mean()
    denom = math.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    if denom == 0:
        return np.nan
    return (p1 - p0) / denom


def norm_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


@dataclass
class RubinResult:
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    df: float


def rubin_pool(estimates: Iterable[float], variances: Iterable[float]) -> RubinResult:
    estimates = np.asarray(list(estimates), dtype=float)
    variances = np.asarray(list(variances), dtype=float)
    mask = np.isfinite(estimates) & np.isfinite(variances)
    estimates = estimates[mask]
    variances = variances[mask]
    m = len(estimates)
    if m == 0:
        return RubinResult(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    q_bar = estimates.mean()
    u_bar = variances.mean()
    if m == 1:
        total_var = u_bar
        se = math.sqrt(total_var)
        z = q_bar / se if se else np.nan
        p = 2 * (1 - norm_cdf(abs(z))) if np.isfinite(z) else np.nan
        return RubinResult(q_bar, se, q_bar - 1.96 * se, q_bar + 1.96 * se, p, np.inf)
    b = estimates.var(ddof=1)
    total_var = u_bar + (1 + 1 / m) * b
    se = math.sqrt(total_var)
    if b == 0:
        df = np.inf
        crit = 1.96
        p = 2 * (1 - norm_cdf(abs(q_bar / se))) if se else np.nan
    else:
        df = (m - 1) * (1 + u_bar / ((1 + 1 / m) * b)) ** 2
        crit = st.t.ppf(0.975, df)
        p = 2 * (1 - st.t.cdf(abs(q_bar / se), df)) if se else np.nan
    return RubinResult(q_bar, se, q_bar - crit * se, q_bar + crit * se, p, df)


def recode_race(series: pd.Series) -> pd.Series:
    series = series.astype(str).replace(
        {
            "Black or African American": "Black",
            "An ethnicity not listed here": "Other",
            "American Indian or Alaska Native": "Other",
            "Korean": "Asian",
            "CONSENT_REVOKED": "Other",
            "Prefer not to say": "Other",
        }
    )
    allowed = {"White", "Black", "Asian", "Mixed", "Other"}
    series = series.where(series.isin(allowed), "Other")
    return series


def recode_gender(series: pd.Series) -> pd.Series:
    s = series.astype(str)
    return s.replace(
        {
            "Woman or female": "Woman",
            "Man or male": "Man",
        }
    ).where(s.isin(["Woman or female", "Man or male"]), "Other").replace(
        {"Woman or female": "Woman", "Man or male": "Man"}
    )


def recode_education(series: pd.Series) -> pd.Series:
    mapping = {
        # Raw Qualtrics strings → display labels
        "Less than high school": "Less than high school",
        "High school diploma or GED": "High school diploma or GED",
        "High school diploma or equivalent (e.g., GED)": "High school diploma or GED",
        "Associate degree (e.g., AA, AS)": "Associate degree",
        "Some college, no degree": "Some college, no degree",
        "Bachelor’s degree (e.g., BA, BS)": "Bachelor’s degree",
        "Master’s degree (e.g., MA, MS, MBA)": "Master’s degree",
        "Master’s degree (e.g., MA, MS, MEd)": "Master’s degree",
        "Doctorate or professional degree (e.g., PhD, JD, MD)": "Doctorate or professional degree",
        "Professional degree (e.g., MD, DDS, DVM)": "Doctorate or professional degree",
        "Doctorate degree (e.g., PhD, EdD)": "Doctorate or professional degree",
    }
    out = series.astype(str).replace(mapping)
    allowed = {
        "Less than high school",
        "High school diploma or GED",
        "Associate degree",
        "Some college, no degree",
        "Bachelor’s degree",
        "Master’s degree",
        "Doctorate or professional degree",
    }
    return out.where(out.isin(allowed), "Other")


def extract_top_reason(df: pd.DataFrame) -> pd.Series:
    reason_cols = [f"p_reasons1_{i}" for i in range(1, 14)]
    pretty_reason = {
        "p_reasons1_1": "vaccine not recommended",
        "p_reasons1_2": "vaccine not necessary",
        "p_reasons1_3": "child fearful",
        "p_reasons1_4": "child not sexually active",
        "p_reasons1_5": "child not old enough",
        "p_reasons1_6": "side effects",
        "p_reasons1_7": "family decision",
        "p_reasons1_8": "not a school requirement",
        "p_reasons1_9": "need more information",
        "p_reasons1_10": "not believing in vaccinations",
        "p_reasons1_11": "vaccine too new",
        "p_reasons1_12": "child should decide when older",
        "p_reasons1_13": "other",
    }
    reason_scores = df[reason_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    top = reason_scores.idxmax(axis=1).map(pretty_reason)
    return top.fillna("other")


def encode_analysis_dataset(master: pd.DataFrame) -> pd.DataFrame:
    df = master.copy()
    df["arm_cdc"] = df["assigned_arm"].eq("CDC").astype(int)
    df["arm_default"] = df["assigned_arm"].eq("Chatbot_Long").astype(int)
    df["arm_conversational"] = df["assigned_arm"].eq("Chatbot_Short").astype(int)
    df["country_uk"] = df["p_country"].eq("United Kingdom").astype(int)
    df["country_canada"] = df["p_country"].eq("Canada").astype(int)
    df["platform_connect"] = df["assigned_platform"].eq("connect").astype(int)
    df["female"] = df["gender_group"].eq("Woman").astype(int)
    df["gender_other"] = df["gender_group"].eq("Other").astype(int)
    for race in ["Black", "Asian", "Mixed", "Other"]:
        df[f"race_{race.lower()}"] = df["Race"].eq(race).astype(int)
    for edu in ["Some college", "Bachelor's degree", "Graduate degree", "Other"]:
        key = edu.lower().replace(" ", "_").replace("'", "")
        df[f"edu_{key}"] = df["education_group"].eq(edu).astype(int)
    reason_series = df["reason_sentence"].fillna("other").astype(str).str.lower()
    reason_series = reason_series.apply(lambda x: re.sub(r"[^a-z0-9]+", "_", x).strip("_"))
    reason_dummies = pd.get_dummies(reason_series, prefix="reason")
    frequent = [c for c in reason_dummies.columns if reason_dummies[c].sum() >= 50]
    df = pd.concat([df, reason_dummies[sorted(frequent)]], axis=1)
    for col in [
        "baseline_covid_intent",
        "baseline_flu_intent",
        "immediate_covid_intent",
        "immediate_flu_intent",
        "immediate_pacv",
        "donated",
        "message_effectiveness_sum",
        "empathetic_numeric",
        "useful_numeric",
        "relatable_numeric",
        "time_spent_surplus",
        "day15_intent_no_recode",
        "day45_intent_no_recode",
    ]:
        if col in df.columns:
            df[col] = to_numeric(df[col])

    # Ensure post-intervention concern columns are numeric
    for i in range(1, 14):
        pre_col = f"p_reasons1_{i}"
        post_col = f"reasons1_post_{i}"
        if pre_col in df.columns:
            df[pre_col] = to_numeric(df[pre_col])
        if post_col in df.columns:
            df[post_col] = to_numeric(df[post_col])

    return df


def create_mice_data(df: pd.DataFrame) -> MICEData:
    impute_cols = [
        "baseline_hpv_intent",
        "baseline_covid_intent",
        "baseline_flu_intent",
        "baseline_pacv",
        "Age",
        "arm_cdc",
        "arm_default",
        "arm_conversational",
        "country_uk",
        "country_canada",
        "platform_connect",
        "female",
        "gender_other",
        "baseline_child_unsure_hpv",
        "race_black",
        "race_asian",
        "race_mixed",
        "race_other",
        "edu_some_college",
        "edu_bachelors_degree",
        "edu_graduate_degree",
        "edu_other",
        # entered_s2 captures whether the participant engaged at all; the
        # individual process-check variables (attention, recaptcha, initial
        # match) are post-randomisation survey mechanics that are undefined
        # for non-entrants and can introduce post-treatment bias if imputed.
        "entered_s2",
        "survey2_progress100",
        "immediate_intent",
        "immediate_covid_intent",
        "immediate_flu_intent",
        "immediate_pacv",
        "day15_intent",
        "day45_intent",
        "follow_up_interest",
        "day15_vaccinated",
        "day45_vaccinated",
        "donated",
        "day15_intent_no_recode",
        "day45_intent_no_recode",
        "message_effectiveness_sum",
        "empathetic_numeric",
        "useful_numeric",
        "relatable_numeric",
    ]
    # NOTE: p_reasons1_{i} (baseline HPV non-vaccination reasons) and
    # reasons1_post_{i} (post-intervention concern ratings) are intentionally
    # excluded from MICE.  They appear in Table 1 and the completer table as
    # observed baseline characteristics only; imputing 26 extra columns
    # substantially increases run time without improving the main outcome
    # estimates.  The hesitancy-concerns analysis (Figure S5) uses complete-case
    # OLS within each imputed dataset, which is appropriate because concern
    # ratings are only available for Survey 2 completers.
    #
    # `appointment_click_us` is structurally undefined outside the US, so keep it
    # out of the shared imputation model rather than treating those cells as MAR.
    impute_cols += [c for c in df.columns if c.startswith("reason_") and c != "reason_sentence"]
    imp_df = df[impute_cols].copy()
    for col in imp_df.columns:
        imp_df[col] = to_numeric(imp_df[col])
    mice = MICEData(imp_df, k_pmm=10)
    mice.update_all(10)
    return mice


def primary_analysis_formula(outcome: str, baseline_var: str = "baseline_hpv_intent") -> str:
    return f"{outcome} ~ arm_cdc + arm_default + arm_conversational + {baseline_var}"


def full_adjustment_formula(outcome: str, baseline_var: str = "baseline_hpv_intent") -> str:
    return (
        primary_analysis_formula(outcome, baseline_var=baseline_var)
        + " + baseline_pacv + country_uk + country_canada + platform_connect"
    )


def fit_ols(df: pd.DataFrame, outcome: str, baseline_var: str = "baseline_hpv_intent", full_adjustment: bool = False):
    formula = (
        full_adjustment_formula(outcome, baseline_var=baseline_var)
        if full_adjustment
        else primary_analysis_formula(outcome, baseline_var=baseline_var)
    )
    return smf.ols(formula, data=df).fit(cov_type="HC2")


def fit_binomial(
    df: pd.DataFrame, outcome: str, baseline_var: str = "baseline_hpv_intent", full_adjustment: bool = False
):
    formula = (
        full_adjustment_formula(outcome, baseline_var=baseline_var)
        if full_adjustment
        else primary_analysis_formula(outcome, baseline_var=baseline_var)
    )
    model = smf.glm(
        formula,
        data=df,
        family=sm.families.Binomial(),
    )
    return model.fit()


def contrast_from_result(result, name: str) -> tuple[float, float]:
    params = result.params
    cov = result.cov_params()
    if name == "cdc_vs_no":
        vec = np.zeros(len(params))
        vec[params.index.get_loc("arm_cdc")] = 1
    elif name == "default_vs_no":
        vec = np.zeros(len(params))
        vec[params.index.get_loc("arm_default")] = 1
    elif name == "conversational_vs_no":
        vec = np.zeros(len(params))
        vec[params.index.get_loc("arm_conversational")] = 1
    elif name == "default_vs_cdc":
        vec = np.zeros(len(params))
        vec[params.index.get_loc("arm_default")] = 1
        vec[params.index.get_loc("arm_cdc")] = -1
    elif name == "conversational_vs_cdc":
        vec = np.zeros(len(params))
        vec[params.index.get_loc("arm_conversational")] = 1
        vec[params.index.get_loc("arm_cdc")] = -1
    else:
        raise KeyError(name)
    est = float(np.dot(vec, params))
    var = float(np.dot(vec, np.dot(cov, vec)))
    return est, var


def pooled_arm_means(imputed_datasets: list[pd.DataFrame], outcome: str) -> dict[str, RubinResult]:
    means = {arm: [] for arm in ARM_ORDER}
    variances = {arm: [] for arm in ARM_ORDER}
    for df in imputed_datasets:
        for arm in ARM_ORDER:
            arm_values = df.loc[df["assigned_arm"] == arm, outcome].dropna()
            means[arm].append(float(arm_values.mean()))
            if len(arm_values) > 1:
                variances[arm].append(float(arm_values.var(ddof=1) / len(arm_values)))
            elif len(arm_values) == 1:
                variances[arm].append(0.0)
            else:
                variances[arm].append(np.nan)
    return {arm: rubin_pool(means[arm], variances[arm]) for arm in ARM_ORDER}


def pooled_marginal_risks(
    imputed_datasets: list[pd.DataFrame],
    outcome: str,
    baseline_var: str = "baseline_hpv_intent",
    us_only: bool = False,
    full_adjustment: bool = False,
):
    risks = {arm: [] for arm in ARM_ORDER}
    for df in imputed_datasets:
        if us_only:
            use = df[df["p_country"] == "United States"].copy()
        else:
            use = df.copy()
        result = fit_binomial(use, outcome, baseline_var=baseline_var, full_adjustment=full_adjustment)
        for arm in ARM_ORDER:
            tmp = use.copy()
            tmp["arm_cdc"] = int(arm == "CDC")
            tmp["arm_default"] = int(arm == "Chatbot_Long")
            tmp["arm_conversational"] = int(arm == "Chatbot_Short")
            risks[arm].append(float(result.predict(tmp).mean()))
    return {arm: float(np.mean(vals)) for arm, vals in risks.items()}


def run_imputations(df: pd.DataFrame, n_imputations: int = 50, skip: int = 3) -> list[pd.DataFrame]:
    # MICE uses NumPy's global RNG, so set a fixed seed to keep the
    # reviewer-facing results and generated tables reproducible across runs.
    import sys, time
    np.random.seed(RANDOM_SEED)
    print(f"  Building MICE model ({df.shape[1]} columns, {df.shape[0]} rows)...", flush=True)
    t0 = time.time()
    mice = create_mice_data(df)
    print(f"  MICE model ready ({time.time()-t0:.1f}s). Running {n_imputations} imputations...", flush=True)
    imputed = []
    base_columns = df.columns.tolist()
    observed = df.copy()
    for i in range(n_imputations):
        mice.update_all(skip)
        draw = mice.data.copy()
        imp = observed.copy()
        for col in draw.columns:
            imp[col] = draw[col].values
        imp["assigned_arm"] = pd.Categorical(imp["assigned_arm"], categories=ARM_ORDER, ordered=True)
        imputed.append(imp[base_columns].copy())
        if (i + 1) % 10 == 0:
            print(f"  Imputation {i+1}/{n_imputations} done ({time.time()-t0:.1f}s elapsed)", flush=True)
    print(f"  All {n_imputations} imputations complete ({time.time()-t0:.1f}s total)", flush=True)
    return imputed


def pool_continuous_models(
    imputed_datasets: list[pd.DataFrame],
    outcome: str,
    baseline_var: str = "baseline_hpv_intent",
    full_adjustment: bool = False,
) -> dict[str, RubinResult]:
    estimates = {
        "cdc_vs_no": [],
        "default_vs_no": [],
        "conversational_vs_no": [],
        "default_vs_cdc": [],
        "conversational_vs_cdc": [],
    }
    variances = {k: [] for k in estimates}
    d_estimates = {k: [] for k in estimates}
    d_variances = {k: [] for k in estimates}
    for df in imputed_datasets:
        result = fit_ols(df, outcome, baseline_var=baseline_var, full_adjustment=full_adjustment)
        resid_sd = math.sqrt(result.scale)
        for key in estimates:
            est, var = contrast_from_result(result, key)
            estimates[key].append(est)
            variances[key].append(var)
            d_estimates[key].append(est / resid_sd)
            d_variances[key].append(var / (resid_sd**2))
    pooled = {k: rubin_pool(estimates[k], variances[k]) for k in estimates}
    pooled_d = {f"{k}_d": rubin_pool(d_estimates[k], d_variances[k]) for k in estimates}
    return {**pooled, **pooled_d}


def pool_binary_models(
    imputed_datasets: list[pd.DataFrame],
    outcome: str,
    baseline_var: str = "baseline_hpv_intent",
    us_only: bool = False,
    full_adjustment: bool = False,
):
    estimates = {
        "cdc_vs_no": [],
        "default_vs_no": [],
        "conversational_vs_no": [],
        "default_vs_cdc": [],
        "conversational_vs_cdc": [],
    }
    variances = {k: [] for k in estimates}
    for df in imputed_datasets:
        use = df[df["p_country"] == "United States"].copy() if us_only else df.copy()
        result = fit_binomial(use, outcome, baseline_var=baseline_var, full_adjustment=full_adjustment)
        for key in estimates:
            est, var = contrast_from_result(result, key)
            estimates[key].append(est)
            variances[key].append(var)
    pooled = {k: rubin_pool(estimates[k], variances[k]) for k in estimates}
    return pooled


def format_p(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def exp_or_inf(x: float) -> float:
    if not np.isfinite(x):
        return np.nan
    if x > 709:
        return np.inf
    if x < -745:
        return 0.0
    return math.exp(x)


def format_number(x: float, digits: int = 2) -> str:
    if not np.isfinite(x):
        if np.isposinf(x):
            return "Inf"
        if np.isneginf(x):
            return "-Inf"
        return ""
    ax = abs(x)
    if ax >= 1000 or (ax > 0 and ax < 10 ** (-digits)):
        return f"{x:.2e}"
    return f"{x:.{digits}f}"


def format_ci(lo: float, hi: float, digits: int = 2) -> str:
    lo_str = format_number(lo, digits)
    hi_str = format_number(hi, digits)
    if not lo_str or not hi_str:
        return ""
    return f"{lo_str} to {hi_str}"


def make_counts(master: pd.DataFrame) -> pd.DataFrame:
    counts = master.groupby("assigned_arm", observed=False).agg(
        randomized=("user_id", "size"),
        entered_s2=("entered_s2", "sum"),
        immediate_observed=("immediate_observed", "sum"),
        day15_observed=("day15_observed", "sum"),
        day45_observed=("day45_observed", "sum"),
        attention_fail_s2=("attention_pass_s2", lambda x: int(((x == 0) & (master.loc[x.index, "entered_s2"] == 1)).sum())),
        recaptcha_fail_s2=("recaptcha_pass_s2", lambda x: int(((x == 0) & (master.loc[x.index, "entered_s2"] == 1)).sum())),
        technical_issue_s2=("technical_issue_s2", lambda x: int(((x == 1) & (master.loc[x.index, "entered_s2"] == 1)).sum())),
        initial_mismatch_s2=("initial_match_s2", lambda x: int(((x == 0) & (master.loc[x.index, "entered_s2"] == 1)).sum())),
        pp_930=("is_per_protocol_930", "sum"),
    ).reindex(ARM_ORDER)
    counts["immediate_missing"] = counts["randomized"] - counts["immediate_observed"]
    counts["never_entered_s2"] = counts["randomized"] - counts["entered_s2"]
    counts["entered_without_primary"] = counts["entered_s2"] - counts["immediate_observed"]
    return counts


def _baseline_continuous_row(df: pd.DataFrame, label: str, col: str) -> dict:
    """Return a single mean (SD) row with ANOVA p-value for baseline tables."""
    series = pd.to_numeric(df[col], errors="coerce")
    groups = [series[df["assigned_arm"] == arm].dropna() for arm in ARM_ORDER]
    groups_valid = [g for g in groups if len(g) > 1]
    p = st.f_oneway(*groups_valid).pvalue if len(groups_valid) >= 2 else float("nan")
    row = {"Characteristic": label, "p_value": format_p(p)}
    row["Overall"] = f"{series.mean():.2f} ({series.std(ddof=1):.2f})"
    for arm in ARM_ORDER:
        sub = series[df["assigned_arm"] == arm]
        row[ARM_LABELS[arm]] = f"{sub.mean():.2f} ({sub.std(ddof=1):.2f})"
    return row


def _baseline_categorical_rows(df: pd.DataFrame, header: str, col: str) -> list[dict]:
    """Return header + level rows for a categorical variable in baseline tables."""
    series = df[col].astype(str).replace("nan", pd.NA).dropna()
    valid = df.loc[series.index]
    table = pd.crosstab(valid[col].astype(str), valid["assigned_arm"])
    p = chi2_contingency(table)[1] if table.shape[0] > 1 else float("nan")
    rows = [
        {
            "Characteristic": header,
            "p_value": format_p(p),
            "Overall": "",
            ARM_LABELS["No_Message"]: "",
            ARM_LABELS["CDC"]: "",
            ARM_LABELS["Chatbot_Long"]: "",
            ARM_LABELS["Chatbot_Short"]: "",
        }
    ]
    n_total = len(df)
    arm_totals = {arm: int((df["assigned_arm"] == arm).sum()) for arm in ARM_ORDER}
    for level in sorted(table.index):
        row = {"Characteristic": f"  {level}", "p_value": ""}
        overall_n = int((df[col].astype(str) == level).sum())
        row["Overall"] = f"{overall_n} ({overall_n / n_total * 100:.1f})"
        for arm in ARM_ORDER:
            arm_n = int(((df["assigned_arm"] == arm) & (df[col].astype(str) == level)).sum())
            row[ARM_LABELS[arm]] = f"{arm_n} ({arm_n / arm_totals[arm] * 100:.1f})"
        rows.append(row)
    return rows


def make_baseline_table(master: pd.DataFrame) -> pd.DataFrame:
    df = master.copy()
    rows = []

    # ── Continuous variables ─────────────────────────────────────────────────
    continuous_vars = [
        ("Age, mean (SD)", "Age"),
        ("Baseline HPV vaccine likelihood (0–100), mean (SD)", "baseline_hpv_intent"),
        ("Baseline COVID-19 vaccine likelihood (0–100), mean (SD)", "baseline_covid_intent"),
        ("Baseline flu vaccine likelihood (0–100), mean (SD)", "baseline_flu_intent"),
        ("PACV-5 General Vaccine Hesitancy (0–6), mean (SD)", "baseline_pacv"),
        ("Trust in Public Health Agency (1–5), mean (SD)", "trust_public_health"),
    ]
    for label, col in continuous_vars:
        rows.append(_baseline_continuous_row(df, label, col))

    # ── Categorical variables ────────────────────────────────────────────────
    categorical_vars = [
        ("Race", "Race"),
        ("Country", "p_country"),
        ("Gender", "gender_group"),
        ("Education", "education_group"),
        ("Rural/Urban", "rural_urban"),
        ("Self-Reported Health", "health"),
        ("Political Ideology", "politics"),
        ("Religiosity", "religious"),
        ("Child HPV Vaccine Status", "p_hpv_vax"),
        ("Child COVID-19 Vaccine Status", "covid_vax"),
        ("Parent Vaccinated for COVID-19", "parent_covid_vax"),
        ("Familiarity with AI", "familiar_AI"),
        ("AI Usage", "use_AI"),
        ("Trust in AI", "trust_AI"),
        ("Recruited via Prolific (vs CloudResearch Connect)", "connect_prolific"),
    ]
    for header, col in categorical_vars:
        rows.extend(_baseline_categorical_rows(df, header, col))

    # ── HPV Non-Vaccination Reasons (0–100 scale), mean (SD) ────────────────
    rows.append({
        "Characteristic": "HPV Non-Vaccination Reasons (0–100 scale)",
        "p_value": "",
        "Overall": "",
        ARM_LABELS["No_Message"]: "",
        ARM_LABELS["CDC"]: "",
        ARM_LABELS["Chatbot_Long"]: "",
        ARM_LABELS["Chatbot_Short"]: "",
    })
    for i, label in enumerate(CONCERN_LABELS, start=1):
        col = f"p_reasons1_{i}"
        if col in df.columns:
            rows.append(_baseline_continuous_row(df, f"  {label}", col))

    return pd.DataFrame(rows)


def make_completer_table(master: pd.DataFrame, observed_col: str) -> pd.DataFrame:
    df = master.copy()
    df["observed"] = df[observed_col].astype(int)
    obs_total = int((df["observed"] == 1).sum())
    miss_total = int((df["observed"] == 0).sum())
    rows = []

    def _cont_row(label: str, col: str) -> dict:
        series = pd.to_numeric(df[col], errors="coerce")
        grp1 = series[df["observed"] == 1].dropna()
        grp0 = series[df["observed"] == 0].dropna()
        p = st.ttest_ind(grp1, grp0, equal_var=False).pvalue if (len(grp1) > 1 and len(grp0) > 1) else float("nan")
        return {
            "Characteristic": label,
            "Observed (n={})".format(obs_total): f"{grp1.mean():.2f} ({grp1.std(ddof=1):.2f})",
            "Missing (n={})".format(miss_total): f"{grp0.mean():.2f} ({grp0.std(ddof=1):.2f})",
            "SMD": f"{smd_continuous(series, df['observed']):.2f}",
            "p_value": format_p(p),
        }

    def _cat_rows(header: str, col: str) -> list[dict]:
        series = df[col].astype(str).replace("nan", pd.NA)
        valid_idx = series.dropna().index
        tbl = pd.crosstab(series[valid_idx], df.loc[valid_idx, "observed"])
        if 1 not in tbl.columns:
            tbl[1] = 0
        if 0 not in tbl.columns:
            tbl[0] = 0
        p = chi2_contingency(tbl)[1] if tbl.shape[0] > 1 else float("nan")
        out = [{
            "Characteristic": header,
            "Observed (n={})".format(obs_total): "",
            "Missing (n={})".format(miss_total): "",
            "SMD": "",
            "p_value": format_p(p),
        }]
        for level in sorted(tbl.index):
            x = (df[col].astype(str) == level).astype(int)
            obs_n = int(((df["observed"] == 1) & (x == 1)).sum())
            miss_n = int(((df["observed"] == 0) & (x == 1)).sum())
            out.append({
                "Characteristic": f"  {level}",
                "Observed (n={})".format(obs_total): f"{obs_n} ({obs_n / obs_total * 100:.1f})",
                "Missing (n={})".format(miss_total): f"{miss_n} ({miss_n / miss_total * 100:.1f})",
                "SMD": f"{smd_binary(x, df['observed']):.2f}",
                "p_value": "",
            })
        return out

    # ── Continuous ───────────────────────────────────────────────────────────
    for label, col in [
        ("Age", "Age"),
        ("Baseline HPV vaccine likelihood (0–100)", "baseline_hpv_intent"),
        ("Baseline COVID-19 vaccine likelihood (0–100)", "baseline_covid_intent"),
        ("Baseline flu vaccine likelihood (0–100)", "baseline_flu_intent"),
        ("PACV-5 General Vaccine Hesitancy (0–6)", "baseline_pacv"),
        ("Trust in Public Health Agency (1–5)", "trust_public_health"),
    ]:
        rows.append(_cont_row(label, col))

    # ── Categorical ──────────────────────────────────────────────────────────
    for header, col in [
        ("Race", "Race"),
        ("Country", "p_country"),
        ("Gender", "gender_group"),
        ("Education", "education_group"),
        ("Rural/Urban", "rural_urban"),
        ("Self-Reported Health", "health"),
        ("Political Ideology", "politics"),
        ("Religiosity", "religious"),
        ("Child HPV Vaccine Status", "p_hpv_vax"),
        ("Child COVID-19 Vaccine Status", "covid_vax"),
        ("Parent Vaccinated for COVID-19", "parent_covid_vax"),
        ("Familiarity with AI", "familiar_AI"),
        ("AI Usage", "use_AI"),
        ("Trust in AI", "trust_AI"),
        ("Recruited via Prolific (vs CloudResearch Connect)", "connect_prolific"),
    ]:
        rows.extend(_cat_rows(header, col))

    # ── HPV Non-Vaccination Reasons (0–100), mean (SD) ───────────────────────
    rows.append({
        "Characteristic": "HPV Non-Vaccination Reasons (0–100 scale)",
        "Observed (n={})".format(obs_total): "",
        "Missing (n={})".format(miss_total): "",
        "SMD": "",
        "p_value": "",
    })
    for i, label in enumerate(CONCERN_LABELS, start=1):
        col = f"p_reasons1_{i}"
        if col in df.columns:
            rows.append(_cont_row(f"  {label}", col))

    return pd.DataFrame(rows)


def make_attrition_tests(master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, col in [
        ("Immediate primary outcome observed", "immediate_observed"),
        ("15-day intent observed", "day15_observed"),
        ("45-day intent observed", "day45_observed"),
    ]:
        table = pd.crosstab(master["assigned_arm"], master[col])
        chi2, p, _, _ = chi2_contingency(table)
        result = smf.glm(
            f"{col} ~ arm_cdc + arm_default + arm_conversational",
            data=encode_analysis_dataset(master),
            family=sm.families.Binomial(),
        ).fit()
        rows.append(
            {
                "Wave": label,
                "Chi-square": f"{chi2:.2f}",
                "Chi-square p": format_p(p),
                "CDC vs No Message OR": format_number(exp_or_inf(result.params["arm_cdc"])),
                "CDC vs No Message p": format_p(result.pvalues["arm_cdc"]),
                "Default vs No Message OR": format_number(exp_or_inf(result.params["arm_default"])),
                "Default vs No Message p": format_p(result.pvalues["arm_default"]),
                "Conversational vs No Message OR": format_number(
                    exp_or_inf(result.params["arm_conversational"])
                ),
                "Conversational vs No Message p": format_p(result.pvalues["arm_conversational"]),
            }
        )
    return pd.DataFrame(rows)


def plot_diagnostics(master: pd.DataFrame) -> dict:
    """Enhanced OLS diagnostics with formal tests for heteroskedasticity,
    normality, and multicollinearity.  Returns a dict of test results."""
    from statsmodels.stats.diagnostic import het_breuschpagan, het_white
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    obs = master[master["immediate_observed"] == 1].copy()
    obs["assigned_arm_label"] = obs["assigned_arm"].map(ARM_LABELS)
    plt.figure(figsize=(10, 6))
    sns.histplot(data=obs, x="immediate_intent", hue="assigned_arm_label", element="step", stat="density", common_norm=False)
    plt.xlim(0, 100)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "immediate_intent_distribution.png", dpi=200)
    plt.close()

    encoded_obs = encode_analysis_dataset(obs)
    result = fit_ols(encoded_obs, "immediate_intent")
    fitted = result.fittedvalues
    resid = result.resid
    infl = result.get_influence()
    cooks = infl.cooks_distance[0]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].scatter(fitted, resid, alpha=0.4, s=10)
    axes[0, 0].axhline(0, color="black", linewidth=1)
    axes[0, 0].set_xlabel("Fitted")
    axes[0, 0].set_ylabel("Residual")
    axes[0, 0].set_title("Residual vs Fitted")

    sm.qqplot(resid, line="45", ax=axes[0, 1])
    axes[0, 1].set_title("Q-Q Plot of Residuals")

    axes[1, 0].scatter(np.arange(len(cooks)), cooks, alpha=0.4, s=10)
    axes[1, 0].set_title("Cook's Distance")
    axes[1, 0].set_xlabel("Observation")
    axes[1, 0].set_ylabel("Cook's D")

    # Scale-location plot
    std_resid = resid / resid.std()
    axes[1, 1].scatter(fitted, np.sqrt(np.abs(std_resid)), alpha=0.4, s=10)
    axes[1, 1].set_xlabel("Fitted")
    axes[1, 1].set_ylabel("sqrt(|Standardized Residual|)")
    axes[1, 1].set_title("Scale-Location")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "immediate_ols_diagnostics.png", dpi=200)
    plt.close()

    # Formal diagnostic tests
    diag = {}
    # Breusch-Pagan
    bp_stat, bp_p, bp_f, bp_fp = het_breuschpagan(resid, result.model.exog)
    diag["breusch_pagan"] = {"LM_stat": float(bp_stat), "LM_p": float(bp_p), "F_stat": float(bp_f), "F_p": float(bp_fp)}

    # White's test
    try:
        w_stat, w_p, w_f, w_fp = het_white(resid, result.model.exog)
        diag["white_test"] = {"stat": float(w_stat), "p": float(w_p), "F_stat": float(w_f), "F_p": float(w_fp)}
    except Exception:
        diag["white_test"] = {"note": "Could not compute (possible multicollinearity in cross-terms)"}

    # D'Agostino-Pearson normality test (better for large N than Shapiro-Wilk)
    dagostino_stat, dagostino_p = st.normaltest(resid)
    diag["dagostino_pearson"] = {"stat": float(dagostino_stat), "p": float(dagostino_p)}

    # Shapiro-Wilk on a subsample if N > 5000 (limit)
    n = len(resid)
    if n <= 5000:
        sw_stat, sw_p = st.shapiro(resid)
        diag["shapiro_wilk"] = {"stat": float(sw_stat), "p": float(sw_p)}
    else:
        sub = np.random.choice(resid, 5000, replace=False)
        sw_stat, sw_p = st.shapiro(sub)
        diag["shapiro_wilk"] = {"stat": float(sw_stat), "p": float(sw_p), "note": "Based on random subsample of 5000"}

    # VIF
    exog_cols = [c for c in result.model.exog_names if c != "Intercept"]
    exog_df = pd.DataFrame(result.model.exog, columns=result.model.exog_names)
    if "Intercept" in exog_df.columns:
        exog_no_const = exog_df.drop(columns=["Intercept"])
    else:
        exog_no_const = exog_df
    vif_data = []
    for i, col in enumerate(exog_no_const.columns):
        vif_val = variance_inflation_factor(exog_no_const.values, i)
        vif_data.append({"variable": col, "VIF": round(float(vif_val), 2)})
    diag["vif"] = vif_data

    # Summary statistics
    diag["residual_stats"] = {
        "mean": float(resid.mean()),
        "std": float(resid.std()),
        "skewness": float(st.skew(resid)),
        "kurtosis": float(st.kurtosis(resid)),
        "n_observations": n,
        "n_cooks_gt_4_over_n": int((cooks > 4 / n).sum()),
    }

    # Write diagnostic summary
    lines = [
        "# OLS Regression Diagnostics for Primary Outcome (Immediate HPV Vaccine Intention)",
        "",
        "## Heteroskedasticity Tests",
        f"- Breusch-Pagan LM statistic: {bp_stat:.2f}, p = {bp_p:.4f}",
        f"- Breusch-Pagan F statistic: {bp_f:.2f}, p = {bp_fp:.4f}",
    ]
    if isinstance(diag["white_test"], dict) and "stat" in diag["white_test"]:
        lines.append(f"- White's test statistic: {diag['white_test']['stat']:.2f}, p = {diag['white_test']['p']:.4f}")
    lines += [
        "",
        "**Note:** HC2 heteroskedasticity-robust standard errors are used throughout,",
        "so inference is valid regardless of heteroskedasticity.",
        "",
        "## Normality of Residuals",
        f"- D'Agostino-Pearson K-squared: {dagostino_stat:.2f}, p = {dagostino_p:.4f}",
        f"- Shapiro-Wilk W: {diag['shapiro_wilk']['stat']:.4f}, p = {diag['shapiro_wilk']['p']:.4f}",
        "",
        "**Note:** With N > 1000, the central limit theorem ensures that coefficient",
        "estimates and HC2 robust standard errors are asymptotically valid even without",
        "perfectly normal residuals. The bounded 0-100 outcome is additionally addressed",
        "by the fractional logit sensitivity analysis.",
        "",
        "## Residual Summary Statistics",
        f"- Skewness: {diag['residual_stats']['skewness']:.3f}",
        f"- Excess kurtosis: {diag['residual_stats']['kurtosis']:.3f}",
        f"- Observations with Cook's D > 4/n: {diag['residual_stats']['n_cooks_gt_4_over_n']}",
        "",
        "## Variance Inflation Factors",
    ]
    for v in vif_data:
        lines.append(f"- {v['variable']}: {v['VIF']}")
    (TABLE_DIR / "ols_diagnostics_summary.md").write_text("\n".join(lines) + "\n")

    return diag


# ── Intervention fidelity descriptives ────────────────────────────────────────


def compute_intervention_fidelity(master: pd.DataFrame) -> dict:
    """Parse chatbot transcripts and compute word/turn statistics.
    Also tabulate CDC reading honesty-check responses."""
    import json as _json

    chat_cols = sorted([c for c in master.columns if c.startswith("chathistory")])

    def _first_nonmissing(row):
        for c in chat_cols:
            v = row.get(c)
            if pd.notna(v) and str(v).strip() not in ("", "nan", "None", "NaN"):
                return str(v)
        return None

    def _count_words(text):
        if not text:
            return 0
        import re as _re
        cleaned = _re.sub(r"[^\w''-]+", " ", text).strip()
        return len(cleaned.split()) if cleaned else 0

    def _parse_chat(raw):
        try:
            payload = _json.loads(raw)
            if isinstance(payload, str):
                payload = _json.loads(payload)
        except Exception:
            return None
        messages = payload.get("messages", [])
        if not messages:
            return None
        user_turns = [m for m in messages if m.get("role") == "user"]
        asst_turns = [m for m in messages if m.get("role") == "assistant"]
        user_words = sum(_count_words(str(m.get("content", ""))) for m in user_turns)
        asst_words = sum(_count_words(str(m.get("content", ""))) for m in asst_turns)
        return {
            "participant_turns": len(user_turns),
            "chatbot_turns": len(asst_turns),
            "participant_words": user_words,
            "chatbot_words": asst_words,
        }

    chatbot_rows = master[master["assigned_arm"].isin(["Chatbot_Long", "Chatbot_Short"])].copy()
    records = []
    for _, row in chatbot_rows.iterrows():
        raw = _first_nonmissing(row)
        if raw is None:
            continue
        metrics = _parse_chat(raw)
        if metrics is None:
            continue
        metrics["user_id"] = row["user_id"]
        metrics["assigned_arm"] = row["assigned_arm"]
        if metrics["participant_turns"] > 0:
            metrics["participant_words_per_turn"] = metrics["participant_words"] / metrics["participant_turns"]
        else:
            metrics["participant_words_per_turn"] = np.nan
        if metrics["chatbot_turns"] > 0:
            metrics["chatbot_words_per_turn"] = metrics["chatbot_words"] / metrics["chatbot_turns"]
        else:
            metrics["chatbot_words_per_turn"] = np.nan
        records.append(metrics)

    chat_df = pd.DataFrame(records)
    default_df = chat_df[chat_df["assigned_arm"] == "Chatbot_Long"]
    conv_df = chat_df[chat_df["assigned_arm"] == "Chatbot_Short"]

    def _mean_sd(series):
        return f"{series.mean():.1f} ({series.std():.1f})"

    def _wilcox_p(a, b):
        try:
            _, p = st.mannwhitneyu(a.dropna(), b.dropna(), alternative="two-sided")
            return p
        except Exception:
            return np.nan

    metrics_list = ["chatbot_turns", "participant_turns", "chatbot_words", "participant_words",
                    "chatbot_words_per_turn", "participant_words_per_turn"]
    labels = ["Chatbot Turns", "Participant Turns", "Chatbot Words", "Participant Words",
              "Chatbot Words per Turn", "Participant Words per Turn"]

    summary_rows = []
    for metric, label in zip(metrics_list, labels):
        p_val = _wilcox_p(default_df[metric], conv_df[metric])
        summary_rows.append({
            "Characteristic": label,
            "Overall": _mean_sd(chat_df[metric]),
            "Default Chatbot": _mean_sd(default_df[metric]),
            "Conversational Chatbot": _mean_sd(conv_df[metric]),
            "p-value": format_p(p_val),
        })
    summary_df = pd.DataFrame(summary_rows)
    write_table(summary_df, "intervention_fidelity_chatbot")

    # CDC reading honesty check
    cdc_df = master[(master["assigned_arm"] == "CDC") & master["honesty_check"].notna()].copy()
    cdc_df = cdc_df[cdc_df["honesty_check"].astype(str).str.strip() != ""]
    cdc_n = len(cdc_df)
    read_carefully = int((cdc_df["honesty_check"] == "Yes, I read it carefully").sum())
    skimmed = int((cdc_df["honesty_check"] == "I skimmed it, but didn't read it carefully").sum())
    cdc_rows = [
        {"Metric": "CDC participants with observed response", "N": cdc_n, "Percent": "100.0"},
        {"Metric": "Reported reading carefully", "N": read_carefully, "Percent": f"{100*read_carefully/cdc_n:.1f}" if cdc_n else ""},
        {"Metric": "Reported skimming", "N": skimmed, "Percent": f"{100*skimmed/cdc_n:.1f}" if cdc_n else ""},
    ]
    cdc_summary = pd.DataFrame(cdc_rows)
    write_table(cdc_summary, "intervention_fidelity_cdc_reading")

    return {
        "chatbot_summary": summary_df.to_dict(orient="records"),
        "cdc_reading": cdc_rows,
        "n_chatbot_conversations": len(chat_df),
        "n_default": len(default_df),
        "n_conversational": len(conv_df),
        "overall_participant_words_mean": float(chat_df["participant_words"].mean()),
        "overall_participant_words_sd": float(chat_df["participant_words"].std()),
        "overall_chatbot_words_mean": float(chat_df["chatbot_words"].mean()),
        "overall_chatbot_words_sd": float(chat_df["chatbot_words"].std()),
    }


# ── Table S10: Message rating / process outcomes (intervention arms only) ────


def intervention_contrast_from_result(result, name: str) -> tuple[float, float]:
    """Extract contrast from model with arm factor (Public Health = reference)."""
    params = result.params
    cov = result.cov_params()
    vec = np.zeros(len(params))
    if name == "default_vs_public":
        vec[params.index.get_loc("arm_default")] = 1
    elif name == "conversational_vs_public":
        vec[params.index.get_loc("arm_conversational")] = 1
    elif name == "conversational_vs_default":
        vec[params.index.get_loc("arm_conversational")] = 1
        vec[params.index.get_loc("arm_default")] = -1
    else:
        raise KeyError(name)
    est = float(np.dot(vec, params))
    var = float(np.dot(vec, np.dot(cov, vec)))
    return est, var


def compute_table_s10(imputed_datasets: list[pd.DataFrame]) -> pd.DataFrame:
    """Compute message ratings and process outcomes for intervention arms,
    using filtered main imputed datasets."""
    outcomes = [
        ("message_effectiveness_sum", "Message Effectiveness Scale (4-20)"),
        ("empathetic_numeric", "How Empathetic (1-5)"),
        ("useful_numeric", "How Useful (1-5)"),
        ("relatable_numeric", "How Relatable (1-5)"),
    ]
    contrasts = ["default_vs_public", "conversational_vs_public", "conversational_vs_default"]
    contrast_labels = {
        "default_vs_public": "Default Chatbot vs Public Health",
        "conversational_vs_public": "Conversational Chatbot vs Public Health",
        "conversational_vs_default": "Conversational Chatbot vs Default Chatbot",
    }

    rows = []
    for outcome_col, outcome_label in outcomes:
        estimates = {k: [] for k in contrasts}
        variances = {k: [] for k in contrasts}
        means = {"CDC": [], "Chatbot_Long": [], "Chatbot_Short": []}

        for df in imputed_datasets:
            intervention = df[df["assigned_arm"].isin(["CDC", "Chatbot_Long", "Chatbot_Short"])].copy()
            intervention["arm_default"] = (intervention["assigned_arm"] == "Chatbot_Long").astype(int)
            intervention["arm_conversational"] = (intervention["assigned_arm"] == "Chatbot_Short").astype(int)
            formula = f"{outcome_col} ~ arm_default + arm_conversational"
            try:
                res = smf.ols(formula, data=intervention).fit(cov_type="HC2")
            except Exception:
                continue
            for key in contrasts:
                est, var = intervention_contrast_from_result(res, key)
                estimates[key].append(est)
                variances[key].append(var)
            for arm in means:
                arm_vals = intervention.loc[intervention["assigned_arm"] == arm, outcome_col].dropna()
                means[arm].append(float(arm_vals.mean()) if len(arm_vals) else np.nan)

        for key in contrasts:
            pooled = rubin_pool(estimates[key], variances[key])
            rows.append({
                "Outcome": outcome_label,
                "Contrast": contrast_labels[key],
                "Public Health mean": f"{np.nanmean(means['CDC']):.2f}",
                "Default mean": f"{np.nanmean(means['Chatbot_Long']):.2f}",
                "Conversational mean": f"{np.nanmean(means['Chatbot_Short']):.2f}",
                "Estimate": format_number(pooled.estimate),
                "95% CI": format_ci(pooled.ci_low, pooled.ci_high),
                "p-value": format_p(pooled.p_value),
            })

    # Time spent: observed only (not imputed) -- use first imputed dataset for structure
    df0 = imputed_datasets[0]
    intervention = df0[df0["assigned_arm"].isin(["CDC", "Chatbot_Long", "Chatbot_Short"])].copy()
    intervention = intervention[intervention["time_spent_surplus"].notna()].copy()
    intervention["arm_default"] = (intervention["assigned_arm"] == "Chatbot_Long").astype(int)
    intervention["arm_conversational"] = (intervention["assigned_arm"] == "Chatbot_Short").astype(int)
    if len(intervention) > 10:
        res = smf.ols("time_spent_surplus ~ arm_default + arm_conversational", data=intervention).fit(cov_type="HC2")
        for key in ["default_vs_public", "conversational_vs_public", "conversational_vs_default"]:
            est, var = intervention_contrast_from_result(res, key)
            pooled = RubinResult(est, math.sqrt(var), est - 1.96 * math.sqrt(var), est + 1.96 * math.sqrt(var),
                                 2 * (1 - st.t.cdf(abs(est / math.sqrt(var)), len(intervention) - 3)), len(intervention) - 3)
            rows.append({
                "Outcome": "Surplus Time Spent (>3 min floor), seconds",
                "Contrast": contrast_labels[key],
                "Public Health mean": f"{intervention.loc[intervention['assigned_arm']=='CDC', 'time_spent_surplus'].mean():.1f}",
                "Default mean": f"{intervention.loc[intervention['assigned_arm']=='Chatbot_Long', 'time_spent_surplus'].mean():.1f}",
                "Conversational mean": f"{intervention.loc[intervention['assigned_arm']=='Chatbot_Short', 'time_spent_surplus'].mean():.1f}",
                "Estimate": format_number(pooled.estimate),
                "95% CI": format_ci(pooled.ci_low, pooled.ci_high),
                "p-value": format_p(pooled.p_value),
            })

    table_df = pd.DataFrame(rows)
    write_table(table_df, "tableS10_process_outcomes")
    table_df.to_csv(DATA_DIR / "tableS10_process_outcomes.csv", index=False)
    return table_df


# ── Figure S5: Hesitancy concerns with FDR correction ────────────────────────


CONCERN_LABELS = [
'the vaccine not being recommended',
'the vaccine not being necessary',
'their child being fearful',
'their child not being sexually active',
'their child not being old enough',
'side effects',
'it being a family decision',
'it not being a school requirement',
'needing more information',
'not believing in vaccinations',
'the vaccine being too new',
"letting their child decide when they're older",
"other"
]


def compute_hesitancy_concerns(
    imputed_datasets: list[pd.DataFrame],
) -> pd.DataFrame:
    """Run OLS for each of 13 concern items + mean, with FDR correction."""
    from statsmodels.stats.multitest import multipletests

    contrasts = ["cdc_vs_no", "default_vs_no", "conversational_vs_no"]
    contrast_labels = {
        "cdc_vs_no": "Public Health vs No Message",
        "default_vs_no": "Default Chatbot vs No Message",
        "conversational_vs_no": "Conversational Chatbot vs No Message",
    }

    all_rows = []
    all_pvals = []

    concern_items = list(range(1, 14))
    for idx in concern_items + ["mean"]:
        if idx == "mean":
            post_col = "reasons1_post_mean"
            pre_col = "p_reasons1_mean"
            label = "Mean across all 13 concerns"
        else:
            post_col = f"reasons1_post_{idx}"
            pre_col = f"p_reasons1_{idx}"
            label = CONCERN_LABELS[idx - 1] if idx <= len(CONCERN_LABELS) else f"Concern {idx}"

        estimates = {k: [] for k in contrasts}
        variances = {k: [] for k in contrasts}

        for df in imputed_datasets:
            dfc = df.copy()
            if idx == "mean":
                post_cols = [f"reasons1_post_{i}" for i in range(1, 14)]
                pre_cols = [f"p_reasons1_{i}" for i in range(1, 14)]
                dfc[post_col] = dfc[post_cols].mean(axis=1)
                dfc[pre_col] = dfc[pre_cols].mean(axis=1)

            if pre_col not in dfc.columns or post_col not in dfc.columns:
                continue

            formula = f"{post_col} ~ arm_cdc + arm_default + arm_conversational + {pre_col}"
            try:
                res = smf.ols(formula, data=dfc).fit(cov_type="HC2")
            except Exception:
                continue
            for key in contrasts:
                est, var = contrast_from_result(res, key)
                estimates[key].append(est)
                variances[key].append(var)

        for key in contrasts:
            pooled = rubin_pool(estimates[key], variances[key])
            row = {
                "Concern": label,
                "Contrast": contrast_labels[key],
                "Estimate": pooled.estimate,
                "SE": pooled.se,
                "CI_low": pooled.ci_low,
                "CI_high": pooled.ci_high,
                "p_value": pooled.p_value,
            }
            all_rows.append(row)
            all_pvals.append(pooled.p_value)

    results_df = pd.DataFrame(all_rows)

    # FDR correction across all tests
    valid_mask = np.isfinite(all_pvals)
    valid_pvals = np.array(all_pvals)[valid_mask]
    fdr_corrected = np.full(len(all_pvals), np.nan)
    if len(valid_pvals) > 0:
        _, corrected, _, _ = multipletests(valid_pvals, method="fdr_bh")
        fdr_corrected[valid_mask] = corrected
    results_df["p_fdr"] = fdr_corrected

    # Format columns for output
    results_df["Estimate_fmt"] = results_df["Estimate"].apply(lambda x: format_number(x))
    results_df["95% CI"] = results_df.apply(lambda r: format_ci(r["CI_low"], r["CI_high"]), axis=1)
    results_df["p_raw"] = results_df["p_value"].apply(format_p)
    results_df["p_FDR"] = results_df["p_fdr"].apply(format_p)

    results_df.to_csv(DATA_DIR / "figureS5_hesitancy_concerns.csv", index=False)

    output_df = results_df[["Concern", "Contrast", "Estimate_fmt", "95% CI", "p_raw", "p_FDR"]].copy()
    output_df.columns = ["Concern", "Contrast", "Estimate", "95% CI", "p-value (raw)", "p-value (FDR)"]
    write_table(output_df, "figureS5_hesitancy_concerns")

    # Generate forest plot
    _plot_hesitancy_forest(results_df)

    return results_df


def _plot_hesitancy_forest(results_df: pd.DataFrame) -> None:
    """Create a forest plot of hesitancy concern effects."""
    contrast_colors = {
        "Public Health vs No Message": "#1f77b4",
        "Default Chatbot vs No Message": "#ff7f0e",
        "Conversational Chatbot vs No Message": "#2ca02c",
    }
    concerns = results_df["Concern"].unique()
    n_concerns = len(concerns)

    fig, ax = plt.subplots(figsize=(10, max(8, n_concerns * 0.6)))
    y_positions = np.arange(n_concerns)
    offsets = {"Public Health vs No Message": 0.2, "Default Chatbot vs No Message": 0, "Conversational Chatbot vs No Message": -0.2}

    for contrast, color in contrast_colors.items():
        subset = results_df[results_df["Contrast"] == contrast]
        for i, concern in enumerate(concerns):
            row = subset[subset["Concern"] == concern]
            if row.empty:
                continue
            r = row.iloc[0]
            y = n_concerns - 1 - i + offsets[contrast]
            marker = "o" if r["p_fdr"] < 0.05 else "s"
            ax.errorbar(r["Estimate"], y, xerr=[[r["Estimate"] - r["CI_low"]], [r["CI_high"] - r["Estimate"]]],
                       fmt=marker, color=color, markersize=5, capsize=2, linewidth=1)

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(np.arange(n_concerns))
    ax.set_yticklabels(list(reversed(concerns)), fontsize=8)
    ax.set_xlabel("Adjusted mean difference in concern importance (0-100 scale)")
    ax.set_title("Figure S5: Intervention Effects on HPV Vaccine Hesitancy Concerns")

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker="o", color=c, label=l, markersize=5, linestyle="None")
                       for l, c in contrast_colors.items()]
    legend_elements.append(Line2D([0], [0], marker="o", color="gray", label="FDR p < .05 (circle)", markersize=5, linestyle="None"))
    legend_elements.append(Line2D([0], [0], marker="s", color="gray", label="FDR p >= .05 (square)", markersize=5, linestyle="None"))
    ax.legend(handles=legend_elements, fontsize=7, loc="lower right")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "figureS5_hesitancy_concerns_itt_python.png", dpi=200)
    plt.close()


# ── Sensitivity analysis: exclude vaccinated participants at follow-up ─────────
# Participants who reported vaccination by each follow-up date were skipped
# past the intent question (no observed intent score).  The primary analysis
# recodes their intent to 100 (ceiling).  This sensitivity instead excludes
# them entirely, estimating effects among those who had not yet vaccinated.


def compute_exclude_vaccinated_sensitivity(imputed_datasets: list[pd.DataFrame]) -> dict:
    """Run follow-up intent models excluding participants with vaccinated == 1
    in each imputed dataset (i.e., those who reported or were imputed as having
    vaccinated by the follow-up date)."""
    results = {}
    for wave, outcome, vacc_col in [
        ("day15", "day15_intent", "day15_vaccinated"),
        ("day45", "day45_intent", "day45_vaccinated"),
    ]:
        filtered = [
            df[pd.to_numeric(df[vacc_col], errors="coerce").fillna(0) < 0.5].copy()
            for df in imputed_datasets
        ]
        results[wave] = pool_continuous_models(filtered, outcome)
    return results


def write_table(df: pd.DataFrame, name: str) -> None:
    path = TABLE_DIR / f"{name}.md"
    headers = [str(c).replace("|", "\\|") for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for val in row.tolist():
            if pd.isna(val):
                vals.append("")
            else:
                vals.append(str(val).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n")


def make_secondary_continuous_rows(
    outcome_label: str, fit_result: dict[str, RubinResult], contrast_labels: dict[str, str]
) -> list[dict[str, str]]:
    rows = []
    for key in [
        "cdc_vs_no",
        "default_vs_no",
        "conversational_vs_no",
        "default_vs_cdc",
        "conversational_vs_cdc",
    ]:
        pooled = fit_result[key]
        pooled_d = fit_result[f"{key}_d"]
        rows.append(
            {
                "Outcome": outcome_label,
                "Contrast": contrast_labels[key],
                "Estimand": "Adjusted mean difference",
                "Estimate": format_number(pooled.estimate),
                "95% CI": format_ci(pooled.ci_low, pooled.ci_high),
                "p-value": format_p(pooled.p_value),
                "Cohen's d": format_number(pooled_d.estimate),
                "d 95% CI": format_ci(pooled_d.ci_low, pooled_d.ci_high),
            }
        )
    return rows


def make_secondary_binary_rows(
    outcome_label: str,
    fit_result: dict[str, RubinResult],
    risk_result: dict[str, float],
    contrast_labels: dict[str, str],
    note: str = "",
) -> list[dict[str, str]]:
    rows = []
    for key, risk_diff in [
        ("cdc_vs_no", risk_result["CDC"] - risk_result["No_Message"]),
        ("default_vs_no", risk_result["Chatbot_Long"] - risk_result["No_Message"]),
        ("conversational_vs_no", risk_result["Chatbot_Short"] - risk_result["No_Message"]),
        ("default_vs_cdc", risk_result["Chatbot_Long"] - risk_result["CDC"]),
        ("conversational_vs_cdc", risk_result["Chatbot_Short"] - risk_result["CDC"]),
    ]:
        pooled = fit_result[key]
        rows.append(
            {
                "Outcome": outcome_label,
                "Contrast": contrast_labels[key],
                "Estimand": "Odds ratio",
                "OR": format_number(exp_or_inf(pooled.estimate)),
                "OR 95% CI": format_ci(exp_or_inf(pooled.ci_low), exp_or_inf(pooled.ci_high)),
                "p-value": format_p(pooled.p_value),
                "Marginal risk difference": f"{risk_diff:.3f}",
                "Note": note,
            }
        )
    return rows


def run_pipeline() -> dict:
    ensure_output_dirs()
    # Load pre-built anonymised dataset (anonymous_id replaces user_id)
    master = pd.read_csv(DATA_DIR / "itt_master_dataset.csv", low_memory=False)
    master = master.rename(columns={"anonymous_id": "user_id"})
    encoded = encode_analysis_dataset(master)
    counts = make_counts(master)
    counts.to_csv(DATA_DIR / "counts_by_arm.csv")

    imputed = run_imputations(encoded, n_imputations=50, skip=3)

    # ── Cache imputed datasets so downstream scripts (e.g. moderator analysis)
    #    can reload them without re-running MICE ─────────────────────────────
    import pickle as _pickle
    _cache_path = DATA_DIR / "imputed_datasets.pkl"
    with open(_cache_path, "wb") as _f:
        _pickle.dump(imputed, _f, protocol=4)
    print(f"  Saved imputed cache → {_cache_path} ({_cache_path.stat().st_size // 1024} KB)")

    # ── Save per-participant averaged imputed values for figure generation ────
    # Stack immediate_intent across all 50 imputations and average per participant
    imputed_intent_cols = pd.concat(
        [df[["immediate_intent"]].rename(columns={"immediate_intent": f"imp_{i}"})
         for i, df in enumerate(imputed)],
        axis=1,
    )
    avg_imputed = master[["user_id", "assigned_arm", "baseline_hpv_intent"]].copy()
    avg_imputed["immediate_intent_avg_imputed"] = imputed_intent_cols.mean(axis=1).values
    avg_imputed = avg_imputed.rename(columns={"user_id": "anonymous_id"})
    avg_imputed.to_csv(DATA_DIR / "avg_imputed_immediate_intent.csv", index=False)
    print("  Saved avg_imputed_immediate_intent.csv")

    continuous_results = {
        "immediate": pool_continuous_models(imputed, "immediate_intent"),
        "day15": pool_continuous_models(imputed, "day15_intent"),
        "day45": pool_continuous_models(imputed, "day45_intent"),
    }
    continuous_results_full_adjustment = {
        "immediate": pool_continuous_models(imputed, "immediate_intent", full_adjustment=True),
        "day15": pool_continuous_models(imputed, "day15_intent", full_adjustment=True),
        "day45": pool_continuous_models(imputed, "day45_intent", full_adjustment=True),
    }
    secondary_continuous_results_for_workbook = {
        "Immediate HPV vaccine likelihood (0-100)": continuous_results["immediate"],
        "Immediate COVID vaccine likelihood (0-100)": pool_continuous_models(
            imputed, "immediate_covid_intent", baseline_var="baseline_covid_intent"
        ),
        "Immediate flu vaccine likelihood (0-100)": pool_continuous_models(
            imputed, "immediate_flu_intent", baseline_var="baseline_flu_intent"
        ),
        "Immediate PACV-5 (0-6)": pool_continuous_models(imputed, "immediate_pacv", baseline_var="baseline_pacv"),
        "15-day HPV vaccine likelihood (0-100)": continuous_results["day15"],
        "45-day HPV vaccine likelihood (0-100)": continuous_results["day45"],
    }
    binary_results = {
        "follow_up_interest": pool_binary_models(imputed, "follow_up_interest"),
        "appointment_click_us": pool_binary_models(imputed, "appointment_click_us", us_only=True),
        "donated": pool_binary_models(imputed, "donated"),
        "day15_vaccinated": pool_binary_models(imputed, "day15_vaccinated"),
        "day45_vaccinated": pool_binary_models(imputed, "day45_vaccinated"),
    }

    arm_means = {
        "immediate": pooled_arm_means(imputed, "immediate_intent"),
        "day15": pooled_arm_means(imputed, "day15_intent"),
        "day45": pooled_arm_means(imputed, "day45_intent"),
    }
    marginal_risks = {
        "follow_up_interest": pooled_marginal_risks(imputed, "follow_up_interest"),
        "appointment_click_us": pooled_marginal_risks(imputed, "appointment_click_us", us_only=True),
        "donated": pooled_marginal_risks(imputed, "donated"),
        "day15_vaccinated": pooled_marginal_risks(imputed, "day15_vaccinated"),
        "day45_vaccinated": pooled_marginal_risks(imputed, "day45_vaccinated"),
    }

    frac_storage: dict[str, tuple[list, list]] = {
        "cdc_vs_no": ([], []),
        "default_vs_no": ([], []),
        "conversational_vs_no": ([], []),
    }
    for df in imputed:
        use = df.copy()
        use["immediate_frac"] = use["immediate_intent"] / 100.0
        res = smf.glm(
            primary_analysis_formula("immediate_frac"),
            data=use,
            family=sm.families.Binomial(),
        ).fit()
        for contrast_key in frac_storage:
            est, var = contrast_from_result(res, contrast_key)
            frac_storage[contrast_key][0].append(est)
            frac_storage[contrast_key][1].append(var)
    fractional_logit_results = {
        k: rubin_pool(ests, vars_) for k, (ests, vars_) in frac_storage.items()
    }
    # Backward-compat alias
    fractional_logit_default_vs_no = fractional_logit_results["default_vs_no"]

    observed = master[master["immediate_observed"] == 1].copy()
    ipw_model = smf.glm(
        "immediate_observed ~ arm_cdc + arm_default + arm_conversational + baseline_hpv_intent + baseline_pacv + country_uk + country_canada + platform_connect",
        data=encoded,
        family=sm.families.Binomial(),
    ).fit()
    observed_encoded = encode_analysis_dataset(observed)
    observed_encoded["ipw"] = 1 / ipw_model.predict(observed_encoded)
    ipw_result = smf.wls(
        primary_analysis_formula("immediate_intent"),
        data=observed_encoded,
        weights=observed_encoded["ipw"],
    ).fit(cov_type="HC2")
    ipw_contrasts = {
        "cdc_vs_no":            ("arm_cdc",            ipw_result),
        "default_vs_no":        ("arm_default",        ipw_result),
        "conversational_vs_no": ("arm_conversational", ipw_result),
    }
    ipw_results_all = {
        k: {
            "estimate": float(ipw_result.params[param]),
            "se":       float(ipw_result.bse[param]),
            "ci_low":   float(ipw_result.conf_int().loc[param, 0]),
            "ci_high":  float(ipw_result.conf_int().loc[param, 1]),
            "p_value":  float(ipw_result.pvalues[param]),
        }
        for k, (param, _) in ipw_contrasts.items()
    }

    baseline_table = make_baseline_table(master)
    attrition_table = make_attrition_tests(master)
    completer_table = make_completer_table(master, "immediate_observed")
    write_table(baseline_table, "table1_randomized_baseline")
    write_table(attrition_table, "tableS_attrition_tests")
    write_table(completer_table, "tableS_completer_vs_noncompleter")

    primary_rows = []
    for arm in ARM_ORDER:
        primary_rows.append(
            {
                "Arm": ARM_LABELS[arm],
                "Randomized N": int(counts.loc[arm, "randomized"]),
                "Observed N": int(counts.loc[arm, "immediate_observed"]),
                "MI-pooled post score": f"{arm_means['immediate'][arm].estimate:.2f}",
                "95% CI": format_ci(
                    arm_means["immediate"][arm].ci_low,
                    arm_means["immediate"][arm].ci_high,
                ),
            }
        )
    primary_df = pd.DataFrame(primary_rows)
    write_table(primary_df, "table2_primary_arm_means")

    contrast_df = pd.DataFrame(
        [
            {
                "Contrast": "Public Health vs No Message",
                "Adjusted mean difference": f"{continuous_results['immediate']['cdc_vs_no'].estimate:.2f}",
                "95% CI": format_ci(
                    continuous_results["immediate"]["cdc_vs_no"].ci_low,
                    continuous_results["immediate"]["cdc_vs_no"].ci_high,
                ),
                "p-value": format_p(continuous_results["immediate"]["cdc_vs_no"].p_value),
                "Cohen's d": f"{continuous_results['immediate']['cdc_vs_no_d'].estimate:.2f}",
                "d 95% CI": format_ci(
                    continuous_results["immediate"]["cdc_vs_no_d"].ci_low,
                    continuous_results["immediate"]["cdc_vs_no_d"].ci_high,
                ),
            },
            {
                "Contrast": "Default Chatbot vs No Message",
                "Adjusted mean difference": f"{continuous_results['immediate']['default_vs_no'].estimate:.2f}",
                "95% CI": format_ci(
                    continuous_results["immediate"]["default_vs_no"].ci_low,
                    continuous_results["immediate"]["default_vs_no"].ci_high,
                ),
                "p-value": format_p(continuous_results["immediate"]["default_vs_no"].p_value),
                "Cohen's d": f"{continuous_results['immediate']['default_vs_no_d'].estimate:.2f}",
                "d 95% CI": format_ci(
                    continuous_results["immediate"]["default_vs_no_d"].ci_low,
                    continuous_results["immediate"]["default_vs_no_d"].ci_high,
                ),
            },
            {
                "Contrast": "Conversational Chatbot vs No Message",
                "Adjusted mean difference": f"{continuous_results['immediate']['conversational_vs_no'].estimate:.2f}",
                "95% CI": format_ci(
                    continuous_results["immediate"]["conversational_vs_no"].ci_low,
                    continuous_results["immediate"]["conversational_vs_no"].ci_high,
                ),
                "p-value": format_p(continuous_results["immediate"]["conversational_vs_no"].p_value),
                "Cohen's d": f"{continuous_results['immediate']['conversational_vs_no_d'].estimate:.2f}",
                "d 95% CI": format_ci(
                    continuous_results["immediate"]["conversational_vs_no_d"].ci_low,
                    continuous_results["immediate"]["conversational_vs_no_d"].ci_high,
                ),
            },
            {
                "Contrast": "Default Chatbot vs Public Health",
                "Adjusted mean difference": f"{continuous_results['immediate']['default_vs_cdc'].estimate:.2f}",
                "95% CI": format_ci(
                    continuous_results["immediate"]["default_vs_cdc"].ci_low,
                    continuous_results["immediate"]["default_vs_cdc"].ci_high,
                ),
                "p-value": format_p(continuous_results["immediate"]["default_vs_cdc"].p_value),
                "Cohen's d": f"{continuous_results['immediate']['default_vs_cdc_d'].estimate:.2f}",
                "d 95% CI": format_ci(
                    continuous_results["immediate"]["default_vs_cdc_d"].ci_low,
                    continuous_results["immediate"]["default_vs_cdc_d"].ci_high,
                ),
            },
            {
                "Contrast": "Conversational Chatbot vs Public Health",
                "Adjusted mean difference": f"{continuous_results['immediate']['conversational_vs_cdc'].estimate:.2f}",
                "95% CI": format_ci(
                    continuous_results["immediate"]["conversational_vs_cdc"].ci_low,
                    continuous_results["immediate"]["conversational_vs_cdc"].ci_high,
                ),
                "p-value": format_p(continuous_results["immediate"]["conversational_vs_cdc"].p_value),
                "Cohen's d": f"{continuous_results['immediate']['conversational_vs_cdc_d'].estimate:.2f}",
                "d 95% CI": format_ci(
                    continuous_results["immediate"]["conversational_vs_cdc_d"].ci_low,
                    continuous_results["immediate"]["conversational_vs_cdc_d"].ci_high,
                ),
            },
        ]
    )
    write_table(contrast_df, "table2_primary_contrasts")

    sensitivity_rows = []
    wave_labels = {
        "immediate": "Immediate intent",
        "day15": "15-day intent",
        "day45": "45-day intent",
    }
    contrast_labels = {
        "cdc_vs_no": "Public Health vs No Message",
        "default_vs_no": "Default Chatbot vs No Message",
        "conversational_vs_no": "Conversational Chatbot vs No Message",
        "default_vs_cdc": "Default Chatbot vs Public Health",
        "conversational_vs_cdc": "Conversational Chatbot vs Public Health",
    }
    for wave in ["immediate", "day15", "day45"]:
        for key in [
            "cdc_vs_no",
            "default_vs_no",
            "conversational_vs_no",
            "default_vs_cdc",
            "conversational_vs_cdc",
        ]:
            pooled = continuous_results_full_adjustment[wave][key]
            pooled_d = continuous_results_full_adjustment[wave][f"{key}_d"]
            sensitivity_rows.append(
                {
                    "Outcome": wave_labels[wave],
                    "Contrast": contrast_labels[key],
                    "Adjusted mean difference": f"{pooled.estimate:.2f}",
                    "95% CI": format_ci(pooled.ci_low, pooled.ci_high),
                    "p-value": format_p(pooled.p_value),
                    "Cohen's d": f"{pooled_d.estimate:.2f}",
                    "d 95% CI": format_ci(pooled_d.ci_low, pooled_d.ci_high),
                }
            )
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    write_table(sensitivity_df, "tableS_full_adjustment_sensitivity")

    binary_rows = []
    for outcome, label in [
        ("follow_up_interest", "Interested in vaccine follow-up material"),
        ("appointment_click_us", "Clicked vaccine appointment link (US only)"),
        ("donated", "Donated to immunization charity"),
        ("day15_vaccinated", "Vaccinated by 15 days"),
        ("day45_vaccinated", "Vaccinated by 45 days"),
    ]:
        for arm in ["CDC", "Chatbot_Long", "Chatbot_Short"]:
            key = {
                "CDC": "cdc_vs_no",
                "Chatbot_Long": "default_vs_no",
                "Chatbot_Short": "conversational_vs_no",
            }[arm]
            pooled = binary_results[outcome][key]
            binary_rows.append(
                {
                    "Outcome": label,
                    "Contrast": f"{ARM_LABELS[arm]} vs No Message",
                    "OR": format_number(exp_or_inf(pooled.estimate)),
                    "OR 95% CI": format_ci(exp_or_inf(pooled.ci_low), exp_or_inf(pooled.ci_high)),
                    "p-value": format_p(pooled.p_value),
                    "Marginal risk difference": f"{marginal_risks[outcome][arm] - marginal_risks[outcome]['No_Message']:.3f}",
                }
            )
    binary_df = pd.DataFrame(binary_rows)
    write_table(binary_df, "tableS_binary_outcomes")

    secondary_continuous_rows = []
    for outcome_label in [
        "Immediate HPV vaccine likelihood (0-100)",
        "Immediate COVID vaccine likelihood (0-100)",
        "Immediate flu vaccine likelihood (0-100)",
        "Immediate PACV-5 (0-6)",
        "15-day HPV vaccine likelihood (0-100)",
        "45-day HPV vaccine likelihood (0-100)",
    ]:
        secondary_continuous_rows.extend(
            make_secondary_continuous_rows(
                outcome_label,
                secondary_continuous_results_for_workbook[outcome_label],
                contrast_labels,
            )
        )
    secondary_continuous_df = pd.DataFrame(secondary_continuous_rows)
    secondary_continuous_df.to_csv(DATA_DIR / "tableS_secondary_immediate_continuous_from_python.csv", index=False)

    binary_contrast_labels = {
        "cdc_vs_no": "Public Health vs No Message",
        "default_vs_no": "Default Chatbot vs No Message",
        "conversational_vs_no": "Conversational Chatbot vs No Message",
        "default_vs_cdc": "Default Chatbot vs Public Health",
        "conversational_vs_cdc": "Conversational Chatbot vs Public Health",
    }
    secondary_binary_rows = []
    secondary_binary_rows.extend(
        make_secondary_binary_rows(
            "Interested in vaccine follow-up material",
            binary_results["follow_up_interest"],
            marginal_risks["follow_up_interest"],
            binary_contrast_labels,
        )
    )
    secondary_binary_rows.extend(
        make_secondary_binary_rows(
            "Clicked vaccine appointment link (US only)",
            binary_results["appointment_click_us"],
            marginal_risks["appointment_click_us"],
            binary_contrast_labels,
            note="Observed US participants only; not included in shared multiple-imputation model.",
        )
    )
    secondary_binary_rows.extend(
        make_secondary_binary_rows(
            "Donated to immunization charity",
            binary_results["donated"],
            marginal_risks["donated"],
            binary_contrast_labels,
        )
    )
    secondary_binary_rows.extend(
        make_secondary_binary_rows(
            "Vaccinated by 15 days",
            binary_results["day15_vaccinated"],
            marginal_risks["day15_vaccinated"],
            binary_contrast_labels,
        )
    )
    secondary_binary_rows.extend(
        make_secondary_binary_rows(
            "Vaccinated by 45 days",
            binary_results["day45_vaccinated"],
            marginal_risks["day45_vaccinated"],
            binary_contrast_labels,
        )
    )
    secondary_binary_df = pd.DataFrame(secondary_binary_rows)
    secondary_binary_df.to_csv(DATA_DIR / "tableS_secondary_immediate_binary_from_python.csv", index=False)

    # ── Enhanced diagnostics ─────────────────────────────────────────────────
    print("Running enhanced OLS diagnostics...")
    diag_results = plot_diagnostics(master)

    # ── Intervention fidelity ─────────────────────────────────────────────────
    print("Computing intervention fidelity descriptives...")
    fidelity_results = compute_intervention_fidelity(master)

    # ── Table S10: process outcomes (intervention arms only) ──────────────────
    print("Computing Table S10 process outcomes...")
    table_s10 = compute_table_s10(imputed)

    # ── Figure S5: hesitancy concerns with FDR ────────────────────────────────
    print("Computing hesitancy concerns with FDR correction...")
    concerns_df = compute_hesitancy_concerns(imputed)

    # ── Sensitivity: exclude vaccinated participants at follow-up ─────────────
    print("Running exclude-vaccinated sensitivity analysis...")
    excl_vax_results = compute_exclude_vaccinated_sensitivity(imputed)

    # Write exclude-vaccinated sensitivity table
    contrast_labels = {
        "cdc_vs_no": "Public Health vs No Message",
        "default_vs_no": "Default Chatbot vs No Message",
        "conversational_vs_no": "Conversational Chatbot vs No Message",
        "default_vs_cdc": "Default Chatbot vs Public Health",
        "conversational_vs_cdc": "Conversational Chatbot vs Public Health",
    }
    excl_vax_rows = []
    wave_labels_ev = {"day15": "15-day intent", "day45": "45-day intent"}
    for wave in ["day15", "day45"]:
        main = continuous_results[wave]
        alt = excl_vax_results[wave]
        for key in ["cdc_vs_no", "default_vs_no", "conversational_vs_no", "default_vs_cdc", "conversational_vs_cdc"]:
            main_r = main[key]
            alt_r = alt[key]
            excl_vax_rows.append({
                "Outcome": wave_labels_ev[wave],
                "Contrast": contrast_labels[key],
                "Primary estimate (all randomized)": format_number(main_r.estimate),
                "Primary 95% CI": format_ci(main_r.ci_low, main_r.ci_high),
                "Primary p-value": format_p(main_r.p_value),
                "Excl-vaccinated estimate": format_number(alt_r.estimate),
                "Excl-vaccinated 95% CI": format_ci(alt_r.ci_low, alt_r.ci_high),
                "Excl-vaccinated p-value": format_p(alt_r.p_value),
            })
    excl_vax_df = pd.DataFrame(excl_vax_rows)
    write_table(excl_vax_df, "tableS_sensitivity_excl_vaccinated")

    # ── OLS diagnostics + fractional logit + IPW supplement table ────────────
    CONTRAST_LABELS = {
        "cdc_vs_no":            "Public Health vs No Message",
        "default_vs_no":        "Default Chatbot vs No Message",
        "conversational_vs_no": "Conversational Chatbot vs No Message",
    }
    ols_immediate = continuous_results["immediate"]
    diag_rows = []
    for contrast_key, label in CONTRAST_LABELS.items():
        ols_r   = ols_immediate[contrast_key]
        frac_r  = fractional_logit_results[contrast_key]
        ipw_r   = ipw_results_all[contrast_key]
        diag_rows.append({
            "Contrast": label,
            "OLS estimate (pts)": format_number(ols_r.estimate),
            "OLS 95% CI": format_ci(ols_r.ci_low, ols_r.ci_high),
            "OLS p-value": format_p(ols_r.p_value),
            "Frac. logit log-OR": format_number(frac_r.estimate),
            "Frac. logit 95% CI": format_ci(frac_r.ci_low, frac_r.ci_high),
            "Frac. logit p-value": format_p(frac_r.p_value),
            "IPW-WLS estimate (pts)": format_number(ipw_r["estimate"]),
            "IPW-WLS 95% CI": format_ci(ipw_r["ci_low"], ipw_r["ci_high"]),
            "IPW-WLS p-value": format_p(ipw_r["p_value"]),
        })
    write_table(pd.DataFrame(diag_rows), "tableS_ols_diagnostics_sensitivity")

    # ── Save comprehensive results JSON ───────────────────────────────────────
    results = {
        "counts": counts.to_dict(orient="index"),
        "continuous_results": {
            wave: {k: vars(v) for k, v in res.items()} for wave, res in continuous_results.items()
        },
        "continuous_results_full_adjustment": {
            wave: {k: vars(v) for k, v in res.items()} for wave, res in continuous_results_full_adjustment.items()
        },
        "secondary_immediate_continuous_results": {
            outcome: {k: vars(v) for k, v in res.items()}
            for outcome, res in secondary_continuous_results_for_workbook.items()
        },
        "binary_results": {
            wave: {k: vars(v) for k, v in res.items()} for wave, res in binary_results.items()
        },
        "arm_means": {
            wave: {arm: vars(res) for arm, res in arm_res.items()} for wave, arm_res in arm_means.items()
        },
        "marginal_risks": marginal_risks,
        "fractional_logit_results": {k: vars(v) for k, v in fractional_logit_results.items()},
        "fractional_logit_default_vs_no": vars(fractional_logit_default_vs_no),  # backward-compat
        "ipw_results": ipw_results_all,
        "ipw_default_vs_no": ipw_results_all["default_vs_no"],  # backward-compat
        "per_protocol_n": int(master["is_per_protocol_930"].sum()),
        "diagnostics": diag_results,
        "intervention_fidelity": fidelity_results,
        "excl_vaccinated_sensitivity": {
            wave: {k: vars(v) for k, v in res.items()} for wave, res in excl_vax_results.items()
        },
    }
    (DATA_DIR / "results.json").write_text(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    ensure_output_dirs()
    run_pipeline()
