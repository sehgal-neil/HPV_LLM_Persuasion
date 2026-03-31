"""
generate_figures_and_tables.py
-------------------------------
Generates three manuscript figures and two supplemental tables from
pre-computed results (results.json and itt_master_dataset.csv).
Does NOT re-run MICE; reads everything from disk.

Outputs written to:  itt_outputs/figures/
                     itt_outputs/tables/

Figures
-------
  figA_change_scores.png          — Strip plot of raw Δ intent by arm
  figB_ols_forest.png             — OLS forest plot (vs no-message)
  figC_trajectory_se.png          — Arm-mean trajectory, SE bars
  figC_trajectory_ci.png          — Arm-mean trajectory, 95% CI bars

Tables
------
  tableS_followup_contrasts.md    — 15-day + 45-day OLS contrasts
  tableS_secondary_continuous.md  — Secondary continuous outcomes with Cohen's d
  tableS_binary_outcomes_full.md  — Binary outcomes with all 5 contrasts
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
OUT_DIR    = BASE_DIR / "itt_outputs"
FIG_DIR    = OUT_DIR / "figures"
TABLE_DIR  = OUT_DIR / "tables"
DATA_DIR   = OUT_DIR / "data"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_JSON   = DATA_DIR / "results.json"
MASTER_CSV     = DATA_DIR / "itt_master_dataset.csv"

# ── Color palette (user-specified, 4 arms) ─────────────────────────────────────
ARM_ORDER  = ["No_Message", "CDC", "Chatbot_Long", "Chatbot_Short"]
ARM_LABELS = {
    "No_Message":   "No Message",
    "CDC":          "Public Health",
    "Chatbot_Long": "Default Chatbot",
    "Chatbot_Short":"Conversational Chatbot",
}
COLORS = {
    "No_Message":   "#D55E00",
    "CDC":          "#F5C710",
    "Chatbot_Long": "#56B4E9",
    "Chatbot_Short":"#E69F00",
}

# ── Helpers ────────────────────────────────────────────────────────────────────

def format_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def format_ci(lo: float, hi: float) -> str:
    return f"{lo:.2f} to {hi:.2f}"


def write_table(df: pd.DataFrame, name: str) -> None:
    path = TABLE_DIR / f"{name}.md"
    path.write_text(df.to_markdown(index=False))
    print(f"  Wrote {path.name}")


# ── Load data ──────────────────────────────────────────────────────────────────

def load_results() -> dict:
    with open(RESULTS_JSON) as f:
        return json.load(f)


def load_master() -> pd.DataFrame:
    df = pd.read_csv(MASTER_CSV, low_memory=False)
    # anonymous_id replaces user_id in the public release
    if "anonymous_id" in df.columns and "user_id" not in df.columns:
        df = df.rename(columns={"anonymous_id": "user_id"})
    return df


# ══════════════════════════════════════════════════════════════════════════════
# TABLES
# ══════════════════════════════════════════════════════════════════════════════

CONTRAST_LABELS = {
    "cdc_vs_no":             "Public Health vs No Message",
    "default_vs_no":         "Default Chatbot vs No Message",
    "conversational_vs_no":  "Conversational Chatbot vs No Message",
    "default_vs_cdc":        "Default Chatbot vs Public Health",
    "conversational_vs_cdc": "Conversational Chatbot vs Public Health",
}

CONTRAST_ORDER = list(CONTRAST_LABELS.keys())


def build_followup_contrasts_table(r: dict) -> pd.DataFrame:
    """15-day and 45-day OLS contrasts with Cohen's d."""
    rows = []
    for wave_label, wave_key in [("15-day HPV intent", "day15"),
                                  ("45-day HPV intent", "day45")]:
        wave_data = r["continuous_results"][wave_key]
        for ck in CONTRAST_ORDER:
            est = wave_data[ck]
            d   = wave_data[f"{ck}_d"]
            rows.append({
                "Outcome":                wave_label,
                "Contrast":               CONTRAST_LABELS[ck],
                "Adjusted mean difference": f"{est['estimate']:.2f}",
                "95% CI":                 format_ci(est["ci_low"], est["ci_high"]),
                "p-value":                format_p(est["p_value"]),
                "Cohen's d":              f"{d['estimate']:.2f}",
                "d 95% CI":               format_ci(d["ci_low"], d["ci_high"]),
            })
    return pd.DataFrame(rows)


def build_secondary_continuous_table(r: dict) -> pd.DataFrame:
    """Immediate secondary continuous outcomes with Cohen's d computed from
    the pooled residual SD stored alongside each contrast estimate.

    Cohen's d is approximated as estimate / pooled_within_SD, where the
    pooled within-SD is estimated from the master dataset's baseline SD for
    each outcome (standard approach when residual SD is not stored).
    """
    master = load_master()

    # Map outcome label → baseline column for SD estimation
    baseline_cols = {
        "Immediate COVID vaccine likelihood (0-100)": "baseline_covid_intent",
        "Immediate flu vaccine likelihood (0-100)":   "baseline_flu_intent",
        "Immediate PACV-5 (0-6)":                    "baseline_pacv",
        "15-day HPV vaccine likelihood (0-100)":      "baseline_hpv_intent",
        "45-day HPV vaccine likelihood (0-100)":      "baseline_hpv_intent",
    }

    # Outcome display order (skip immediate HPV — that's the primary table)
    outcomes_order = [
        "Immediate COVID vaccine likelihood (0-100)",
        "Immediate flu vaccine likelihood (0-100)",
        "Immediate PACV-5 (0-6)",
        "15-day HPV vaccine likelihood (0-100)",
        "45-day HPV vaccine likelihood (0-100)",
    ]

    rows = []
    sec = r["secondary_immediate_continuous_results"]

    for outcome_label in outcomes_order:
        outcome_data = sec[outcome_label]
        # Estimate pooled SD from the outcome distribution at baseline
        base_col = baseline_cols[outcome_label]
        pooled_sd = float(master[base_col].dropna().std(ddof=1))

        for ck in CONTRAST_ORDER:
            est = outcome_data[ck]
            d_est = est["estimate"] / pooled_sd if pooled_sd > 0 else float("nan")
            d_lo  = est["ci_low"]  / pooled_sd if pooled_sd > 0 else float("nan")
            d_hi  = est["ci_high"] / pooled_sd if pooled_sd > 0 else float("nan")
            rows.append({
                "Outcome":                  outcome_label,
                "Contrast":                 CONTRAST_LABELS[ck],
                "Adjusted mean difference": f"{est['estimate']:.2f}",
                "95% CI":                   format_ci(est["ci_low"], est["ci_high"]),
                "p-value":                  format_p(est["p_value"]),
                "Cohen's d":                f"{d_est:.2f}",
                "d 95% CI":                 format_ci(d_lo, d_hi),
            })
    return pd.DataFrame(rows)


def build_binary_outcomes_table(r: dict) -> pd.DataFrame:
    """Binary secondary outcomes — all 5 contrasts per outcome."""
    outcome_labels = {
        "follow_up_interest":  "Interested in vaccine follow-up materials",
        "appointment_click_us":"Clicked vaccine appointment link (US only)",
        "donated":             "Donated to immunization charity",
        "day15_vaccinated":    "Vaccinated by 15 days",
        "day45_vaccinated":    "Vaccinated by 45 days",
    }
    marginal_arm_order = ["No_Message", "CDC", "Chatbot_Long", "Chatbot_Short"]
    marginal_labels    = ["No Message", "Public Health", "Default Chatbot", "Conversational Chatbot"]

    rows = []
    for outcome_key, outcome_label in outcome_labels.items():
        outcome_data = r["binary_results"][outcome_key]
        risks        = r["marginal_risks"][outcome_key]

        # Header row with arm-level marginal risks
        risk_str = "  |  ".join(
            f"{lbl}: {risks[arm]:.1%}"
            for arm, lbl in zip(marginal_arm_order, marginal_labels)
        )
        rows.append({
            "Outcome":   outcome_label,
            "Contrast":  f"Marginal predicted probabilities — {risk_str}",
            "OR":        "",
            "OR 95% CI": "",
            "p-value":   "",
        })

        for ck in CONTRAST_ORDER:
            est = outcome_data[ck]
            log_or  = est["estimate"]
            log_lo  = est["ci_low"]
            log_hi  = est["ci_high"]
            p_value = est["p_value"]

            # Exponentiate safely
            def safe_exp(x):
                try:
                    v = math.exp(x)
                    return f"{v:.2f}" if v < 1e6 else "Inf"
                except Exception:
                    return "Inf"

            rows.append({
                "Outcome":   "",
                "Contrast":  CONTRAST_LABELS[ck],
                "OR":        safe_exp(log_or),
                "OR 95% CI": f"{safe_exp(log_lo)} to {safe_exp(log_hi)}",
                "p-value":   format_p(p_value),
            })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family":  "sans-serif",
    "font.size":    11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


def fig_a_change_scores(master: pd.DataFrame) -> None:
    """Strip plot of raw (post - pre) intent change scores by arm.

    For participants with an observed immediate outcome (n=1096), the observed
    post-intervention score is used. For non-completers (n=201), the average
    imputed immediate intent across 50 MICE imputations is used.
    """
    avg_imp_path = DATA_DIR / "avg_imputed_immediate_intent.csv"
    if not avg_imp_path.exists():
        print("  WARNING: avg_imputed_immediate_intent.csv not found. "
              "Re-run itt_reanalysis.py first. Falling back to observed only.")
        df = master[master["immediate_observed"] == 1].copy()
        df["change"] = df["immediate_intent"] - df["baseline_hpv_intent"]
    else:
        avg_imp = pd.read_csv(avg_imp_path)
        if "anonymous_id" in avg_imp.columns and "user_id" not in avg_imp.columns:
            avg_imp = avg_imp.rename(columns={"anonymous_id": "user_id"})
        df = master[["user_id", "assigned_arm", "baseline_hpv_intent",
                     "immediate_intent", "immediate_observed"]].copy()
        df = df.merge(avg_imp[["user_id", "immediate_intent_avg_imputed"]],
                      on="user_id", how="left")
        # Use observed score where available; fall back to averaged imputed
        df["intent_for_plot"] = np.where(
            df["immediate_observed"] == 1,
            df["immediate_intent"],
            df["immediate_intent_avg_imputed"],
        )
        df["change"] = df["intent_for_plot"] - df["baseline_hpv_intent"]

    df = df.dropna(subset=["change", "assigned_arm"])

    fig, ax = plt.subplots(figsize=(8, 5))

    rng = np.random.default_rng(42)
    y_positions = {arm: i for i, arm in enumerate(ARM_ORDER)}

    for arm in ARM_ORDER:
        sub  = df[df["assigned_arm"] == arm]["change"].values
        y_base = y_positions[arm]
        jitter = rng.uniform(-0.35, 0.35, size=len(sub))
        ax.scatter(
            sub, y_base + jitter,
            color=COLORS[arm], alpha=0.45, s=8, linewidths=0, zorder=2,
        )
        mean_val = float(np.mean(sub))
        se_val   = float(np.std(sub, ddof=1) / math.sqrt(len(sub)))
        # Mean ± SE as a horizontal errorbar with vertical caps
        ax.errorbar(
            mean_val, y_base, xerr=se_val,
            fmt="none",
            color="black", ecolor="black",
            elinewidth=2.0, capsize=6, capthick=2.0,
            zorder=5,
        )
        # Thick vertical tick at the mean
        ax.plot([mean_val, mean_val], [y_base - 0.38, y_base + 0.38],
                color="black", linewidth=2.5, zorder=5)

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels([ARM_LABELS[a] for a in ARM_ORDER])
    ax.set_xlabel("Change in HPV vaccination intent (post − pre; 0–100 scale)")
    ax.set_xlim(-105, 105)

    plt.tight_layout()
    for ext in ("png", "pdf", "eps"):
        path = FIG_DIR / f"figA_change_scores.{ext}"
        plt.savefig(path, dpi=200, bbox_inches="tight")
        print(f"  Saved {path.name}")
    plt.close()


def fig_b_ols_forest(r: dict) -> None:
    """Forest plot of OLS contrasts vs no-message (immediate intent)."""
    contrasts = ["cdc_vs_no", "default_vs_no", "conversational_vs_no"]
    labels    = [CONTRAST_LABELS[c].replace(" vs No Message", "") for c in contrasts]
    colors    = [COLORS["CDC"], COLORS["Chatbot_Long"], COLORS["Chatbot_Short"]]

    ests, lo, hi, pvals = [], [], [], []
    for ck in contrasts:
        e = r["continuous_results"]["immediate"][ck]
        ests.append(e["estimate"])
        lo.append(e["ci_low"])
        hi.append(e["ci_high"])
        pvals.append(e["p_value"])

    fig, ax = plt.subplots(figsize=(7, 3.5))
    y = list(range(len(contrasts)))[::-1]   # top-to-bottom order

    for i, (yi, est, l, h, col, pv, lbl) in enumerate(
            zip(y, ests, lo, hi, colors, pvals, labels)):
        ax.plot([l, h], [yi, yi], color=col, linewidth=2.2, zorder=3)
        ax.scatter(est, yi, color=col, s=70, zorder=4)
        p_str = "P < .001" if pv < 0.001 else f"P = {pv:.3f}"
        ax.text(h + 0.5, yi, f" {est:.2f} ({l:.2f}, {h:.2f})\n {p_str}",
                va="center", fontsize=9.5, color="black")

    ax.axvline(0, color="black", linewidth=0.9, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Adjusted mean difference in HPV vaccination intent (0–100)")
    ax.set_xlim(-4, max(hi) + 12)
    ax.set_ylim(-0.6, len(contrasts) - 0.4)

    plt.tight_layout()
    for ext in ("png", "pdf", "eps"):
        path = FIG_DIR / f"figB_ols_forest.{ext}"
        plt.savefig(path, dpi=200, bbox_inches="tight")
        print(f"  Saved {path.name}")
    plt.close()


def _get_trajectory_data(r: dict, master: pd.DataFrame
                          ) -> tuple[list[str], dict[str, list], dict[str, list], dict[str, list]]:
    """Collect arm means, SEs, and 95% CIs across all 4 timepoints."""
    timepoints = ["Baseline", "Immediate", "15-Day", "45-Day"]

    means_by_arm: dict[str, list] = {a: [] for a in ARM_ORDER}
    se_by_arm:    dict[str, list] = {a: [] for a in ARM_ORDER}
    ci_by_arm:    dict[str, list] = {a: [] for a in ARM_ORDER}

    # ── Baseline: observed means from master dataset ───────────────────────────
    for arm in ARM_ORDER:
        vals = master.loc[master["assigned_arm"] == arm, "baseline_hpv_intent"].dropna()
        means_by_arm[arm].append(vals.mean())
        se = vals.std(ddof=1) / math.sqrt(len(vals))
        se_by_arm[arm].append(se)
        ci_by_arm[arm].append(1.96 * se)

    # ── Immediate / 15-day / 45-day: MICE-pooled arm means from results.json ───
    for wave_key in ["immediate", "day15", "day45"]:
        wave_means = r["arm_means"][wave_key]
        for arm in ARM_ORDER:
            v = wave_means[arm]
            est   = v["estimate"]
            ci_lo = v["ci_low"]
            ci_hi = v["ci_high"]
            half_ci = (ci_hi - ci_lo) / 2          # half-width of 95% CI
            se_approx = half_ci / 1.96
            means_by_arm[arm].append(est)
            se_by_arm[arm].append(se_approx)
            ci_by_arm[arm].append(half_ci)

    return timepoints, means_by_arm, se_by_arm, ci_by_arm


def _draw_trajectory(timepoints, means_by_arm, err_by_arm,
                     err_label: str, title_suffix: str, filename: str) -> None:
    """Generic trajectory plotter; err_by_arm holds half-error-bar widths."""
    fig, ax = plt.subplots(figsize=(8, 5))

    x_base   = np.arange(len(timepoints), dtype=float)
    # Small horizontal jitter offsets so lines don't overlap
    offsets  = {
        "No_Message":   -0.06,
        "CDC":          -0.02,
        "Chatbot_Long":  0.02,
        "Chatbot_Short": 0.06,
    }

    for arm in ARM_ORDER:
        x = x_base + offsets[arm]
        m = means_by_arm[arm]
        e = err_by_arm[arm]
        col = COLORS[arm]
        lbl = ARM_LABELS[arm]

        ax.errorbar(
            x, m, yerr=e,
            color=col, label=lbl,
            marker="o", markersize=6,
            linewidth=2, capsize=4, capthick=1.5,
            elinewidth=1.5, zorder=3,
        )

    ax.set_xticks(x_base)
    ax.set_xticklabels(timepoints, fontsize=11)
    ax.set_ylabel("HPV vaccination intent (0–100 scale)")
    ax.set_xlabel("Study timepoint")
    ax.legend(loc="upper right", frameon=False, fontsize=10)

    plt.tight_layout()
    stem = Path(filename).stem
    for ext in ("png", "pdf", "eps"):
        path = FIG_DIR / f"{stem}.{ext}"
        plt.savefig(path, dpi=200, bbox_inches="tight")
        print(f"  Saved {path.name}")
    plt.close()


def fig_c_trajectory(r: dict, master: pd.DataFrame) -> None:
    """Two trajectory figures: one with SE bars, one with 95% CI bars."""
    timepoints, means_by_arm, se_by_arm, ci_by_arm = _get_trajectory_data(r, master)

    _draw_trajectory(timepoints, means_by_arm, se_by_arm,
                     err_label="SE", title_suffix="± SE",
                     filename="figC_trajectory_se.png")

    _draw_trajectory(timepoints, means_by_arm, ci_by_arm,
                     err_label="95% CI", title_suffix="95% CI",
                     filename="figC_trajectory_ci.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("Loading data...")
    r      = load_results()
    master = load_master()

    print("\nGenerating tables...")
    followup_df   = build_followup_contrasts_table(r)
    write_table(followup_df, "tableS_followup_contrasts")

    secondary_df  = build_secondary_continuous_table(r)
    write_table(secondary_df, "tableS_secondary_continuous")

    binary_df     = build_binary_outcomes_table(r)
    write_table(binary_df, "tableS_binary_outcomes_full")

    print("\nGenerating figures...")
    fig_a_change_scores(master)
    fig_b_ols_forest(r)
    fig_c_trajectory(r, master)

    print("\nDone. All outputs written.")


if __name__ == "__main__":
    main()
