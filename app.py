"""Streamlit Experimentation Workbench for Free-Shipping Threshold & Tiered Pricing A/B Test."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import generate_ab_sessions
from src.experiment import (
    analyze_ab_metrics,
    check_srm,
    generate_decision,
    inject_simulated_srm,
    recompute_profit_with_shipping_cost,
    required_sample_size,
    segment_breakdown,
)

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(
    page_title="Omnichannel Pricing & Shipping A/B Workbench",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 14px 18px;
    }
    .guide-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .guide-card h4 { margin: 0 0 6px 0; color: #38BDF8; font-size: 1.05rem; }
    .guide-card p { margin: 0; color: #E2E8F0; line-height: 1.5; font-size: 0.95rem; }
    .decision-box {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_sessions() -> pd.DataFrame:
    path = DATA_DIR / "ab_sessions.csv"
    if not path.exists():
        return generate_ab_sessions(output_dir=DATA_DIR)
    return pd.read_csv(path)


raw_df = load_sessions()

# Sidebar Filters & SRM Bug Toggle
st.sidebar.title("Experiment Controls")
simulate_srm = st.sidebar.toggle(
    "Inject Simulated SRM Bug",
    value=False,
    help="Educational toggle: drops ~22% of Treatment Mobile sessions to simulate a telemetry/bucketing bug.",
)

working_df = inject_simulated_srm(raw_df) if simulate_srm else raw_df.copy()

selected_devices = st.sidebar.multiselect(
    "Device",
    options=["Mobile", "Desktop"],
    default=["Mobile", "Desktop"],
)
selected_buyers = st.sidebar.multiselect(
    "Buyer Type",
    options=["New", "Repeat"],
    default=["New", "Repeat"],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Control: Flat $49 Free-Shipping Threshold | "
    "Treatment: $59 Threshold + Smart Bundle Nudge (24,000 sessions)."
)

if not selected_devices or not selected_buyers:
    st.warning("Select at least one Device and one Buyer Type in the sidebar.")
    st.stop()

df_f = working_df[
    working_df["device"].isin(selected_devices)
    & working_df["buyer_type"].isin(selected_buyers)
].copy()

if df_f.empty:
    st.warning("No sessions match the selected filters.")
    st.stop()

srm_res = check_srm(df_f)
metrics_df = analyze_ab_metrics(df_f)
seg_df = segment_breakdown(df_f)
decision_info = generate_decision(srm_res, metrics_df, seg_df)

# Header & Top KPI Cards
st.title("Omnichannel Free-Shipping Threshold A/B Workbench")
st.caption(
    "Control ($49 Flat Threshold) vs. Treatment ($59 Threshold + Smart Bundle Nudge) — "
    "SRM Diagnostics, Guardrails & Heterogeneous Segment Effects."
)

m_idx = metrics_df.set_index("Metric")
cr_row = m_idx.loc["Conversion Rate"]
aov_row = m_idx.loc["Average Order Value (AOV)"]
ret_row = m_idx.loc["Return Rate (Guardrail)"]
prof_row = m_idx.loc["Net Profit per Session (North Star)"]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Sessions Analyzed", f"{srm_res['total_n']:,}", delta=f"{srm_res['treatment_share']*100:.1f}% Treat")
k2.metric(
    "Conversion Rate",
    f"{cr_row['Treatment']*100:.2f}%",
    delta=f"{cr_row['Abs Lift']*100:+.2f} pp (p={cr_row['p_value']:.3f})",
)
k3.metric(
    "Avg Order Value",
    f"${aov_row['Treatment']:.2f}",
    delta=f"${aov_row['Abs Lift']:+.2f} ({aov_row['Rel Lift %']:+.1f}%)",
)
k4.metric(
    "Return Rate (Guardrail)",
    f"{ret_row['Treatment']*100:.2f}%",
    delta=f"{ret_row['Abs Lift']*100:+.2f} pp (p={ret_row['p_value']:.3f})",
    delta_color="inverse",
)
k5.metric(
    "Net Profit / Session",
    f"${prof_row['Treatment']:.3f}",
    delta=f"${prof_row['Abs Lift']:+.3f} (p={prof_row['p_value']:.3f})",
)

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Experiment Health & Headline Lift",
        "Segment Deep-Dive & Simpson's Paradox",
        "Power & Shipping Economics Calculator",
        "Executive Decision Memo & Stats Guide",
    ]
)

# ------------------------------------------------------------------
# TAB 1: Experiment Health & Headline Lift
# ------------------------------------------------------------------
with tab1:
    if srm_res["srm_detected"]:
        st.error(
            f"**{srm_res['status']}** — Control: {srm_res['control_n']:,} ({srm_res['control_share']*100:.2f}%) | "
            f"Treatment: {srm_res['treatment_n']:,} ({srm_res['treatment_share']*100:.2f}%) | "
            f"Chi² = {srm_res['chi2_stat']:.2f}, p = {srm_res['p_value']:.4f}. "
            "Do not trust headline lifts when SRM is present!"
        )
    else:
        st.success(
            f"**SRM Check: {srm_res['status']}** — Control: {srm_res['control_n']:,} ({srm_res['control_share']*100:.2f}%) | "
            f"Treatment: {srm_res['treatment_n']:,} ({srm_res['treatment_share']*100:.2f}%) | "
            f"Chi² = {srm_res['chi2_stat']:.2f}, p = {srm_res['p_value']:.4f}"
        )

    # 95% Confidence Interval Forest Plot (Relative Lift %)
    plot_df = metrics_df.copy()
    plot_df["Rel CI Lower %"] = (plot_df["CI Lower"] / plot_df["Control"].abs().clip(lower=1e-6)) * 100.0
    plot_df["Rel CI Upper %"] = (plot_df["CI Upper"] / plot_df["Control"].abs().clip(lower=1e-6)) * 100.0
    plot_df["Err Plus"] = plot_df["Rel CI Upper %"] - plot_df["Rel Lift %"]
    plot_df["Err Minus"] = plot_df["Rel Lift %"] - plot_df["Rel CI Lower %"]

    colors = []
    for _, r in plot_df.iterrows():
        if not r["Significant"]:
            colors.append("#94A3B8")
        elif "Return Rate" in r["Metric"]:
            colors.append("#F43F5E" if r["Abs Lift"] > 0 else "#10B981")
        else:
            colors.append("#10B981" if r["Abs Lift"] > 0 else "#F43F5E")

    fig_forest = go.Figure()
    fig_forest.add_trace(
        go.Scatter(
            x=plot_df["Rel Lift %"],
            y=plot_df["Metric"],
            mode="markers+text",
            text=plot_df["Rel Lift %"].map(lambda v: f"{v:+.1f}%"),
            textposition="top center",
            marker=dict(size=12, color=colors),
            error_x=dict(
                type="data",
                symmetric=False,
                array=plot_df["Err Plus"],
                arrayminus=plot_df["Err Minus"],
                color="#38BDF8",
                thickness=2,
            ),
            name="Relative Lift (95% CI)",
        )
    )
    fig_forest.add_vline(x=0, line_dash="dash", line_color="#64748B")
    fig_forest.update_layout(
        title="95% Confidence Interval Forest Plot (Relative Lift % vs. Control)",
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        xaxis_title="Relative Lift vs. Control (%)",
        yaxis=dict(autorange="reversed"),
        height=360,
        margin=dict(t=50, b=40, l=20, r=20),
    )
    st.plotly_chart(fig_forest, use_container_width=True)

    st.subheader("Headline Hypothesis Test Scorecard")
    formatted_rows = []
    for _, r in metrics_df.iterrows():
        if r["Format"] == "rate":
            c_str = f"{r['Control']*100:.2f}%"
            t_str = f"{r['Treatment']*100:.2f}%"
            l_str = f"{r['Abs Lift']*100:+.2f} pp"
            ci_str = f"[{r['CI Lower']*100:+.2f}, {r['CI Upper']*100:+.2f}] pp"
        else:
            c_str = f"${r['Control']:.2f}"
            t_str = f"${r['Treatment']:.2f}"
            l_str = f"${r['Abs Lift']:+.3f}"
            ci_str = f"[${r['CI Lower']:+.3f}, ${r['CI Upper']:+.3f}]"

        formatted_rows.append(
            {
                "Metric": r["Metric"],
                "Statistical Test": r["Test"],
                "Control": c_str,
                "Treatment": t_str,
                "Absolute Lift": l_str,
                "Relative Lift": f"{r['Rel Lift %']:+.2f}%",
                "95% Confidence Interval": ci_str,
                "p-value": f"{r['p_value']:.4f}",
                "Stat. Significant (α=0.05)": "Yes" if r["Significant"] else "No",
            }
        )
    st.dataframe(pd.DataFrame(formatted_rows), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------
# TAB 2: Segment Deep-Dive & Simpson's Paradox
# ------------------------------------------------------------------
with tab2:
    st.info(
        "**Why Blended Averages Mislead (Heterogeneous Treatment Effects & Simpson's Paradox):** "
        "At the aggregate level, Net Profit per Session appears statistically inconclusive and Conversion Rate "
        "looks flat. Segmenting by `Device × Buyer Type` reveals that **Repeat** shoppers spend into the $59 "
        "bundle threshold profitably, whereas **New** shoppers (especially on Mobile) abandon carts and pad "
        "orders with return-prone items."
    )

    s_left, s_right = st.columns(2)
    blended_profit_lift = float(prof_row["Abs Lift"])
    blended_cr_lift_pp = float(cr_row["Abs Lift"] * 100.0)

    with s_left:
        fig_seg_prof = px.bar(
            seg_df,
            x="Segment",
            y="Profit/Sess Lift ($)",
            color="Profit/Sess Lift ($)",
            color_continuous_scale=["#F43F5E", "#F59E0B", "#10B981"],
            text=seg_df["Profit/Sess Lift ($)"].map(lambda v: f"${v:+.2f}"),
            title="Net Profit / Session Lift ($) by Segment vs. Blended Average",
        )
        fig_seg_prof.add_hline(
            y=blended_profit_lift,
            line_dash="dash",
            line_color="#38BDF8",
            annotation_text=f"Blended Lift: ${blended_profit_lift:+.2f}",
            annotation_position="top right",
        )
        fig_seg_prof.add_hline(y=0, line_color="#64748B")
        fig_seg_prof.update_traces(textposition="outside")
        fig_seg_prof.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_seg_prof, use_container_width=True)

    with s_right:
        fig_seg_cr = px.bar(
            seg_df,
            x="Segment",
            y="CR Lift (pp)",
            color="CR Lift (pp)",
            color_continuous_scale=["#F43F5E", "#F59E0B", "#10B981"],
            text=seg_df["CR Lift (pp)"].map(lambda v: f"{v:+.2f} pp"),
            title="Conversion Rate Lift (pp) by Segment vs. Blended Average",
        )
        fig_seg_cr.add_hline(
            y=blended_cr_lift_pp,
            line_dash="dash",
            line_color="#38BDF8",
            annotation_text=f"Blended CR Lift: {blended_cr_lift_pp:+.2f} pp",
            annotation_position="top right",
        )
        fig_seg_cr.add_hline(y=0, line_color="#64748B")
        fig_seg_cr.update_traces(textposition="outside")
        fig_seg_cr.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_seg_cr, use_container_width=True)

    st.subheader("Segment-Level Experiment Scorecard (Device × Buyer Type)")
    seg_cols = [
        "Segment",
        "Sessions",
        "Control CR %",
        "Treatment CR %",
        "CR Lift (pp)",
        "Control AOV",
        "Treatment AOV",
        "Control Return %",
        "Treatment Return %",
        "Profit/Sess Lift ($)",
        "Profit p_value",
        "Segment Action",
    ]
    st.dataframe(
        seg_df[seg_cols].style.format(
            {
                "Sessions": "{:,}",
                "Control CR %": "{:.2f}%",
                "Treatment CR %": "{:.2f}%",
                "CR Lift (pp)": "{:+.2f}",
                "Control AOV": "${:.2f}",
                "Treatment AOV": "${:.2f}",
                "Control Return %": "{:.2f}%",
                "Treatment Return %": "{:.2f}%",
                "Profit/Sess Lift ($)": "${:+.3f}",
                "Profit p_value": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ------------------------------------------------------------------
# TAB 3: Power & Shipping Economics Calculator
# ------------------------------------------------------------------
with tab3:
    p_left, p_right = st.columns(2)

    with p_left:
        st.subheader("Sample Size & Statistical Power Planner")
        base_cr_pct = st.slider("Baseline Conversion Rate (%)", 1.0, 20.0, 5.9, 0.1)
        mde_rel_pct = st.slider("Minimum Detectable Effect — Relative Lift (%)", 2.0, 30.0, 10.0, 1.0)
        alpha_val = st.selectbox("Significance Level (α)", [0.01, 0.05, 0.10], index=1)
        power_val = st.slider("Statistical Power (1 - β)", 0.70, 0.95, 0.80, 0.05)

        pwr = required_sample_size(
            baseline_cr=base_cr_pct / 100.0,
            mde_rel=mde_rel_pct / 100.0,
            alpha=float(alpha_val),
            power=float(power_val),
        )
        pc1, pc2 = st.columns(2)
        pc1.metric("Required Sessions / Variant", f"{pwr['n_per_variant']:,}")
        pc2.metric("Total Experiment Sessions (50/50)", f"{pwr['total_sample_size']:,}")

        mde_grid = np.linspace(3.0, 25.0, 23)
        n_grid = [
            required_sample_size(base_cr_pct / 100.0, m / 100.0, float(alpha_val), float(power_val))[
                "total_sample_size"
            ]
            for m in mde_grid
        ]
        fig_pwr = px.line(
            x=mde_grid,
            y=n_grid,
            markers=True,
            title="Total Required Sample Size vs. Relative MDE (%)",
            labels={"x": "Relative MDE (%)", "y": "Total Sessions Required"},
        )
        fig_pwr.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
        )
        st.plotly_chart(fig_pwr, use_container_width=True)

    with p_right:
        st.subheader("Carrier Shipping Cost Sensitivity Simulator")
        carrier_cost = st.slider(
            "Assumed Carrier Shipping Cost per Order ($)",
            min_value=5.0,
            max_value=12.0,
            value=8.0,
            step=0.5,
        )
        sens_df = recompute_profit_with_shipping_cost(df_f, carrier_shipping_cost=carrier_cost)
        sens_metrics = analyze_ab_metrics(sens_df)
        sens_prof = sens_metrics.set_index("Metric").loc["Net Profit per Session (North Star)"]

        sc1, sc2 = st.columns(2)
        sc1.metric("Control Profit / Session", f"${sens_prof['Control']:.3f}")
        sc2.metric(
            "Treatment Profit / Session",
            f"${sens_prof['Treatment']:.3f}",
            delta=f"${sens_prof['Abs Lift']:+.3f} (p={sens_prof['p_value']:.4f})",
        )

        cost_grid = np.linspace(5.0, 12.0, 15)
        sens_rows = []
        for c_cost in cost_grid:
            tmp = recompute_profit_with_shipping_cost(df_f, carrier_shipping_cost=float(c_cost))
            ctrl_p = float(tmp.loc[tmp["variant"] == "Control", "net_profit"].mean())
            treat_p = float(tmp.loc[tmp["variant"] == "Treatment", "net_profit"].mean())
            sens_rows.append({"Carrier Cost ($)": c_cost, "Variant": "Control ($49)", "Profit/Session ($)": ctrl_p})
            sens_rows.append({"Carrier Cost ($)": c_cost, "Variant": "Treatment ($59+Bundle)", "Profit/Session ($)": treat_p})

        fig_sens = px.line(
            pd.DataFrame(sens_rows),
            x="Carrier Cost ($)",
            y="Profit/Session ($)",
            color="Variant",
            markers=True,
            title="Net Profit / Session Sensitivity to Carrier Shipping Inflation",
            color_discrete_map={
                "Control ($49)": "#94A3B8",
                "Treatment ($59+Bundle)": "#38BDF8",
            },
        )
        fig_sens.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
        )
        st.plotly_chart(fig_sens, use_container_width=True)

# ------------------------------------------------------------------
# TAB 4: Executive Decision Memo & Plain-English Stats Guide
# ------------------------------------------------------------------
with tab4:
    st.subheader("Executive Decision Memo")
    target_str = ", ".join(decision_info["target_segments"]) or "None"
    holdout_str = ", ".join(decision_info["holdout_segments"]) or "None"

    memo_md = f"""# Experiment Decision Memo: Free-Shipping Threshold ($49 vs. $59 + Smart Bundle)

**Recommendation:** `{decision_info['decision']}`  
**Headline:** {decision_info['headline']}

## 1. Experiment Integrity & Guardrails
- **Sample Ratio Mismatch (SRM):** {srm_res['status']} (Control: {srm_res['control_n']:,}, Treatment: {srm_res['treatment_n']:,}, p={srm_res['p_value']:.4f})
- **Guardrail Status:** {decision_info['guardrail_status']}

## 2. Headline Results (Blended)
- **Conversion Rate:** {cr_row['Control']*100:.2f}% → {cr_row['Treatment']*100:.2f}% ({cr_row['Abs Lift']*100:+.2f} pp, p={cr_row['p_value']:.4f})
- **Average Order Value (AOV):** ${aov_row['Control']:.2f} → ${aov_row['Treatment']:.2f} (${aov_row['Abs Lift']:+.2f}, p={aov_row['p_value']:.4f})
- **Return Rate (Guardrail):** {ret_row['Control']*100:.2f}% → {ret_row['Treatment']*100:.2f}% ({ret_row['Abs Lift']*100:+.2f} pp, p={ret_row['p_value']:.4f})
- **Net Profit / Session:** ${prof_row['Control']:.3f} → ${prof_row['Treatment']:.3f} (${prof_row['Abs Lift']:+.3f}, p={prof_row['p_value']:.4f})

## 3. Rollout Plan
- **Roll Out ($59 + Smart Bundle):** {target_str}
- **Hold Out (Keep $49 Flat):** {holdout_str}
- **Rationale:** {decision_info['rationale']}
"""

    st.markdown(
        f"""
        <div class="decision-box" style="border-left: 5px solid {decision_info['badge_color']};">
            <h3 style="margin-top:0; color:{decision_info['badge_color']};">
                Decision: {decision_info['decision']}
            </h3>
            <p style="font-weight:600; color:#F8FAFC; margin-bottom:8px;">{decision_info['headline']}</p>
            <p style="color:#CBD5E1; margin-bottom:8px;">{decision_info['rationale']}</p>
            <p style="color:#94A3B8; margin:0;">
                <strong>Target Rollout:</strong> {target_str} &nbsp;|&nbsp;
                <strong>Holdout:</strong> {holdout_str} &nbsp;|&nbsp;
                <strong>Guardrails:</strong> {decision_info['guardrail_status']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.download_button(
        label="Download Executive Memo (.md)",
        data=memo_md,
        file_name="shipping_threshold_ab_decision_memo.md",
        mime="text/markdown",
    )

    st.markdown("---")
    st.subheader("Plain-English Statistics Guide")
    stats_guides = [
        (
            "p-value",
            "The p-value measures how likely it is that we would see a difference at least this large purely by random chance if the new $59 threshold actually had zero true effect. A small p-value (< 0.05) gives us confidence the lift or drop is real rather than noise.",
        ),
        (
            "95% Confidence Interval (CI)",
            "Instead of a single point estimate, the 95% confidence interval gives the plausible range for the true treatment effect. If the interval sits completely above zero (or below zero), the effect is statistically significant at α = 0.05.",
        ),
        (
            "Sample Ratio Mismatch (SRM)",
            "SRM checks whether the observed Control vs. Treatment user counts match the intended 50/50 split using a Chi-Square test. If SRM fails (p < 0.01), a tracking, caching, or routing bug biased the groups—making all downstream p-values invalid.",
        ),
        (
            "Guardrail Metrics",
            "Guardrail metrics (like Return Rate and Net Profit/Session) protect the business from optimizing one vanity number—such as AOV—at the expense of customer satisfaction or unit margins. Even if AOV jumps, a spike in returns can wipe out profit.",
        ),
        (
            "Simpson's Paradox & Heterogeneous Treatment Effects",
            "Blended averages can hide or even reverse what is happening inside key customer segments. Here, Repeat buyers respond profitably to the $59 smart bundle while New Mobile buyers abandon carts, making a targeted rollout far superior to an all-or-nothing launch.",
        ),
    ]
    for title, body in stats_guides:
        st.markdown(
            f'<div class="guide-card"><h4>{title}</h4><p>{body}</p></div>',
            unsafe_allow_html=True,
        )
