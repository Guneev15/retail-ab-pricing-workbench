"""Statistical experimentation engine: SRM check, hypothesis tests, CIs, segmentation & power."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy import stats


def check_srm(df: pd.DataFrame, expected_treatment_ratio: float = 0.5, alpha: float = 0.01) -> dict:
    """Run Chi-Square goodness-of-fit test for Sample Ratio Mismatch (SRM)."""
    if df.empty or "variant" not in df.columns:
        return {
            "control_n": 0,
            "treatment_n": 0,
            "total_n": 0,
            "control_share": 0.0,
            "treatment_share": 0.0,
            "chi2_stat": 0.0,
            "p_value": 1.0,
            "srm_detected": False,
            "status": "NO DATA",
        }

    counts = df["variant"].value_counts()
    c_n = int(counts.get("Control", 0))
    t_n = int(counts.get("Treatment", 0))
    total_n = c_n + t_n

    if total_n == 0:
        return {
            "control_n": 0,
            "treatment_n": 0,
            "total_n": 0,
            "control_share": 0.0,
            "treatment_share": 0.0,
            "chi2_stat": 0.0,
            "p_value": 1.0,
            "srm_detected": False,
            "status": "NO DATA",
        }

    exp_c = total_n * (1.0 - expected_treatment_ratio)
    exp_t = total_n * expected_treatment_ratio
    chi2_stat, p_val = stats.chisquare(f_obs=[c_n, t_n], f_exp=[exp_c, exp_t])
    srm_detected = bool(p_val < alpha)

    return {
        "control_n": c_n,
        "treatment_n": t_n,
        "total_n": total_n,
        "control_share": round(c_n / total_n, 4),
        "treatment_share": round(t_n / total_n, 4),
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": round(float(p_val), 4),
        "srm_detected": srm_detected,
        "status": "SRM DETECTED (INVALID SPLIT)" if srm_detected else "HEALTHY (50/50 SPLIT VERIFIED)",
    }


def inject_simulated_srm(df: pd.DataFrame, drop_mobile_treatment_frac: float = 0.22, seed: int = 99) -> pd.DataFrame:
    """Educational helper: simulate a tracking bug that drops Treatment Mobile sessions."""
    rng = np.random.default_rng(seed)
    mask_bug = (df["variant"] == "Treatment") & (df["device"] == "Mobile")
    keep = np.ones(len(df), dtype=bool)
    bug_idx = np.flatnonzero(mask_bug)
    drop_draws = rng.random(bug_idx.size) < drop_mobile_treatment_frac
    keep[bug_idx[drop_draws]] = False
    return df.loc[keep].reset_index(drop=True)


def _two_proportion_z_test(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> dict:
    """Two-proportion z-test with unpooled 95% confidence interval for (p_t - p_c)."""
    if n_c == 0 or n_t == 0:
        return {
            "control_mean": 0.0,
            "treatment_mean": 0.0,
            "abs_lift": 0.0,
            "rel_lift_pct": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "stat": 0.0,
            "p_value": 1.0,
            "significant": False,
        }

    p_c = x_c / n_c
    p_t = x_t / n_t
    diff = p_t - p_c

    # Pooled SE for hypothesis test
    p_pool = (x_c + x_t) / (n_c + n_t)
    se_pool = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n_c + 1.0 / n_t), 1e-12))
    z_stat = diff / se_pool
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    # Unpooled SE for confidence interval
    se_unpooled = math.sqrt(max(p_c * (1.0 - p_c) / n_c + p_t * (1.0 - p_t) / n_t, 1e-12))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_low = diff - z_crit * se_unpooled
    ci_high = diff + z_crit * se_unpooled

    rel_lift = (diff / p_c * 100.0) if p_c > 0 else 0.0
    return {
        "control_mean": p_c,
        "treatment_mean": p_t,
        "abs_lift": diff,
        "rel_lift_pct": rel_lift,
        "ci_lower": ci_low,
        "ci_upper": ci_high,
        "stat": float(z_stat),
        "p_value": p_val,
        "significant": bool(p_val < alpha),
    }


def _welch_t_test(vals_c: np.ndarray, vals_t: np.ndarray, alpha: float = 0.05) -> dict:
    """Welch's two-sample t-test with Welch-Satterthwaite confidence interval for (mean_t - mean_c)."""
    n_c = len(vals_c)
    n_t = len(vals_t)
    if n_c < 2 or n_t < 2:
        return {
            "control_mean": float(np.mean(vals_c)) if n_c > 0 else 0.0,
            "treatment_mean": float(np.mean(vals_t)) if n_t > 0 else 0.0,
            "abs_lift": 0.0,
            "rel_lift_pct": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "stat": 0.0,
            "p_value": 1.0,
            "significant": False,
        }

    m_c = float(np.mean(vals_c))
    m_t = float(np.mean(vals_t))
    v_c = float(np.var(vals_c, ddof=1))
    v_t = float(np.var(vals_t, ddof=1))
    diff = m_t - m_c

    t_stat, p_val = stats.ttest_ind(vals_t, vals_c, equal_var=False)

    se = math.sqrt(max(v_c / n_c + v_t / n_t, 1e-12))
    # Welch-Satterthwaite df
    num = (v_c / n_c + v_t / n_t) ** 2
    den = ((v_c / n_c) ** 2) / max(n_c - 1, 1) + ((v_t / n_t) ** 2) / max(n_t - 1, 1)
    df_welch = num / max(den, 1e-12)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_welch))

    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se
    rel_lift = (diff / abs(m_c) * 100.0) if abs(m_c) > 1e-9 else 0.0

    return {
        "control_mean": m_c,
        "treatment_mean": m_t,
        "abs_lift": diff,
        "rel_lift_pct": rel_lift,
        "ci_lower": ci_low,
        "ci_upper": ci_high,
        "stat": float(t_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < alpha),
    }


def analyze_ab_metrics(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Run statistical inference on Conversion Rate, AOV, Return Rate, and Net Profit/Session."""
    ctrl = df[df["variant"] == "Control"]
    treat = df[df["variant"] == "Treatment"]

    ctrl_conv = ctrl[ctrl["converted"] == 1]
    treat_conv = treat[treat["converted"] == 1]

    cr_res = _two_proportion_z_test(
        int(ctrl["converted"].sum()), len(ctrl), int(treat["converted"].sum()), len(treat), alpha=alpha
    )
    aov_res = _welch_t_test(
        ctrl_conv["order_value"].to_numpy(dtype=float),
        treat_conv["order_value"].to_numpy(dtype=float),
        alpha=alpha,
    )
    ret_res = _two_proportion_z_test(
        int(ctrl_conv["returned"].sum()), len(ctrl_conv), int(treat_conv["returned"].sum()), len(treat_conv), alpha=alpha
    )
    profit_res = _welch_t_test(
        ctrl["net_profit"].to_numpy(dtype=float),
        treat["net_profit"].to_numpy(dtype=float),
        alpha=alpha,
    )

    specs = [
        ("Conversion Rate", "Proportion (z-test)", "rate", cr_res),
        ("Average Order Value (AOV)", "Welch t-test", "currency", aov_res),
        ("Return Rate (Guardrail)", "Proportion (z-test)", "rate", ret_res),
        ("Net Profit per Session (North Star)", "Welch t-test", "currency", profit_res),
    ]

    rows = []
    for name, test_type, fmt_kind, res in specs:
        direction = (
            "Positive" if res["abs_lift"] > 0 else ("Negative" if res["abs_lift"] < 0 else "Flat")
        )
        rows.append(
            {
                "Metric": name,
                "Test": test_type,
                "Format": fmt_kind,
                "Control": res["control_mean"],
                "Treatment": res["treatment_mean"],
                "Abs Lift": res["abs_lift"],
                "Rel Lift %": round(res["rel_lift_pct"], 2),
                "CI Lower": res["ci_lower"],
                "CI Upper": res["ci_upper"],
                "Stat": round(res["stat"], 3),
                "p_value": round(res["p_value"], 4),
                "Significant": res["significant"],
                "Direction": direction,
            }
        )

    return pd.DataFrame(rows)


def segment_breakdown(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Compute segment-level A/B lift across device x buyer_type to expose heterogeneous effects."""
    rows = []
    for (dev, bt), seg_df in df.groupby(["device", "buyer_type"]):
        ctrl = seg_df[seg_df["variant"] == "Control"]
        treat = seg_df[seg_df["variant"] == "Treatment"]
        ctrl_conv = ctrl[ctrl["converted"] == 1]
        treat_conv = treat[treat["converted"] == 1]

        cr_res = _two_proportion_z_test(
            int(ctrl["converted"].sum()), len(ctrl), int(treat["converted"].sum()), len(treat), alpha=alpha
        )
        aov_res = _welch_t_test(
            ctrl_conv["order_value"].to_numpy(dtype=float),
            treat_conv["order_value"].to_numpy(dtype=float),
            alpha=alpha,
        )
        ret_res = _two_proportion_z_test(
            int(ctrl_conv["returned"].sum()), len(ctrl_conv), int(treat_conv["returned"].sum()), len(treat_conv), alpha=alpha
        )
        prof_res = _welch_t_test(
            ctrl["net_profit"].to_numpy(dtype=float),
            treat["net_profit"].to_numpy(dtype=float),
            alpha=alpha,
        )

        if prof_res["significant"] and prof_res["abs_lift"] > 0:
            seg_rec = "Roll Out ($59 + Bundle)"
        elif prof_res["significant"] and prof_res["abs_lift"] < 0:
            seg_rec = "Hold Out (Keep $49)"
        else:
            seg_rec = "Hold / Monitor"

        rows.append(
            {
                "Segment": f"{dev} | {bt}",
                "Device": dev,
                "Buyer Type": bt,
                "Sessions": len(seg_df),
                "Control N": len(ctrl),
                "Treatment N": len(treat),
                "Control CR %": round(cr_res["control_mean"] * 100.0, 2),
                "Treatment CR %": round(cr_res["treatment_mean"] * 100.0, 2),
                "CR Lift (pp)": round(cr_res["abs_lift"] * 100.0, 2),
                "CR p_value": round(cr_res["p_value"], 4),
                "Control AOV": round(aov_res["control_mean"], 2),
                "Treatment AOV": round(aov_res["treatment_mean"], 2),
                "AOV Lift ($)": round(aov_res["abs_lift"], 2),
                "Control Return %": round(ret_res["control_mean"] * 100.0, 2),
                "Treatment Return %": round(ret_res["treatment_mean"] * 100.0, 2),
                "Control Profit/Sess": round(prof_res["control_mean"], 3),
                "Treatment Profit/Sess": round(prof_res["treatment_mean"], 3),
                "Profit/Sess Lift ($)": round(prof_res["abs_lift"], 3),
                "Profit CI Lower": round(prof_res["ci_lower"], 3),
                "Profit CI Upper": round(prof_res["ci_upper"], 3),
                "Profit p_value": round(prof_res["p_value"], 4),
                "Profit Significant": prof_res["significant"],
                "Segment Action": seg_rec,
            }
        )

    return pd.DataFrame(rows).sort_values("Profit/Sess Lift ($)", ascending=False).reset_index(drop=True)


def required_sample_size(
    baseline_cr: float,
    mde_rel: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    """Compute required sample size per variant and total for a 50/50 two-proportion z-test."""
    p1 = float(np.clip(baseline_cr, 0.001, 0.95))
    p2 = float(np.clip(p1 * (1.0 + mde_rel), 0.0011, 0.99))
    diff = abs(p2 - p1)
    if diff < 1e-6:
        raise ValueError("Minimum Detectable Effect (mde_rel) must be non-zero.")

    p_bar = (p1 + p2) / 2.0
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))

    num = z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_beta * math.sqrt(
        p1 * (1.0 - p1) + p2 * (1.0 - p2)
    )
    n_per_variant = int(math.ceil((num / diff) ** 2))

    return {
        "n_per_variant": n_per_variant,
        "total_sample_size": n_per_variant * 2,
        "baseline_cr": round(p1, 4),
        "target_cr": round(p2, 4),
        "mde_abs": round(p2 - p1, 4),
        "mde_rel": round(mde_rel, 4),
        "alpha": alpha,
        "power": power,
    }


def recompute_profit_with_shipping_cost(
    df: pd.DataFrame,
    carrier_shipping_cost: float = 8.00,
    customer_shipping_fee: float = 6.95,
) -> pd.DataFrame:
    """Recalculate shipping_subsidy and net_profit under a hypothetical carrier shipping cost."""
    out = df.copy()
    conv_mask = out["converted"] == 1
    if not conv_mask.any():
        return out

    thresholds = np.where(out.loc[conv_mask, "variant"] == "Treatment", 59.0, 49.0)
    qualifies_free = out.loc[conv_mask, "order_value"].to_numpy(dtype=float) >= thresholds
    new_subsidy = np.where(
        qualifies_free,
        carrier_shipping_cost,
        max(0.0, carrier_shipping_cost - customer_shipping_fee),
    )

    old_subsidy = out.loc[conv_mask, "shipping_subsidy"].to_numpy(dtype=float)
    out.loc[conv_mask, "shipping_subsidy"] = np.round(new_subsidy, 2)
    out.loc[conv_mask, "net_profit"] = np.round(
        out.loc[conv_mask, "net_profit"].to_numpy(dtype=float) + (old_subsidy - new_subsidy),
        2,
    )
    return out


def generate_decision(
    srm_res: dict,
    metrics_df: pd.DataFrame,
    segment_df: pd.DataFrame,
) -> dict:
    """Executive Decision Engine returning SHIP / TARGETED ROLLOUT / DO NOT SHIP."""
    if srm_res.get("srm_detected", False):
        return {
            "decision": "DO NOT SHIP",
            "badge_color": "#F43F5E",
            "headline": "Experiment Invalidated by Sample Ratio Mismatch (SRM)",
            "rationale": (
                f"Traffic split is {srm_res['control_share']*100:.1f}% Control vs. "
                f"{srm_res['treatment_share']*100:.1f}% Treatment (Chi2={srm_res['chi2_stat']:.2f}, "
                f"p={srm_res['p_value']:.4f} < 0.01). Fix assignment/telemetry before making product decisions."
            ),
            "guardrail_status": "BLOCKED (SRM Failure)",
            "target_segments": [],
            "holdout_segments": segment_df["Segment"].tolist() if not segment_df.empty else [],
        }

    m_idx = metrics_df.set_index("Metric")
    prof_row = m_idx.loc["Net Profit per Session (North Star)"]
    ret_row = m_idx.loc["Return Rate (Guardrail)"]
    cr_row = m_idx.loc["Conversion Rate"]
    aov_row = m_idx.loc["Average Order Value (AOV)"]

    ret_degraded = bool(ret_row["Significant"] and ret_row["Abs Lift"] > 0)
    winners = (
        segment_df.loc[
            segment_df["Profit Significant"] & (segment_df["Profit/Sess Lift ($)"] > 0), "Segment"
        ].tolist()
        if not segment_df.empty
        else []
    )
    losers = (
        segment_df.loc[
            segment_df["Profit Significant"] & (segment_df["Profit/Sess Lift ($)"] < 0), "Segment"
        ].tolist()
        if not segment_df.empty
        else []
    )

    if prof_row["Significant"] and prof_row["Abs Lift"] > 0 and not ret_degraded and not losers:
        decision = "SHIP"
        badge_color = "#10B981"
        headline = "Broadly Profitable: Ship $59 Threshold + Smart Bundle Nudge Globally"
        rationale = (
            f"Net Profit/Session increased by ${prof_row['Abs Lift']:+.3f} "
            f"(p={prof_row['p_value']:.4f}) with no significant return-rate degradation or losing segments."
        )
    elif winners and (losers or not prof_row["Significant"]):
        decision = "TARGETED ROLLOUT"
        badge_color = "#F59E0B"
        headline = "Heterogeneous Treatment Effect: Ship Only to Winning Segments"
        rationale = (
            f"Blended Net Profit/Session (${prof_row['Abs Lift']:+.3f}, p={prof_row['p_value']:.4f}) and "
            f"Conversion ({cr_row['Abs Lift']*100:+.2f} pp) mask opposing segment behaviors despite AOV rising "
            f"${aov_row['Abs Lift']:+.2f}. Roll out $59 + Smart Bundle to {', '.join(winners)}, while keeping "
            f"$49 flat threshold for {', '.join(losers) if losers else 'price-sensitive cohorts'}."
        )
    else:
        decision = "DO NOT SHIP"
        badge_color = "#F43F5E"
        headline = "Do Not Ship: Insufficient Profit Lift or Guardrail Degradation"
        rationale = (
            f"Net Profit/Session moved by ${prof_row['Abs Lift']:+.3f} (p={prof_row['p_value']:.4f}) "
            f"and Return Rate moved by {ret_row['Abs Lift']*100:+.2f} pp (p={ret_row['p_value']:.4f})."
        )

    guardrail_status = (
        "WARNING: Return Rate Elevated" if ret_degraded else "PASS: Guardrails Controlled in Target Segments"
    )
    if not losers and not ret_degraded and decision == "SHIP":
        guardrail_status = "PASS: All Guardrails Healthy"

    return {
        "decision": decision,
        "badge_color": badge_color,
        "headline": headline,
        "rationale": rationale,
        "guardrail_status": guardrail_status,
        "target_segments": winners,
        "holdout_segments": losers,
    }
