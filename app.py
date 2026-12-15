"""Free-Shipping A/B Test Analysis — Streamlit Application."""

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
    page_title="Shipping A/B Test Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #111827;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    section[data-testid="stSidebar"] {
        background-color: #F9FAFB;
        border-right: 1px solid #E5E7EB;
    }
    .app-header {
        margin-bottom: 1.25rem;
    }
    .app-header h1 {
        font-size: 1.65rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: #111827;
        margin: 0 0 0.25rem 0;
        line-height: 1.25;
    }
    .app-header p {
        font-size: 0.925rem;
        color: #6B7280;
        margin: 0;
        line-height: 1.45;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 14px 16px;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.78rem;
        font-weight: 500;
        color: #6B7280;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem;
        font-weight: 600;
        color: #111827;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.78rem;
        font-variant-numeric: tabular-nums;
    }
    /* Crisp underline-tab navigation via horizontal st.radio */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-direction: row;
        gap: 1.5rem;
        border-bottom: 1px solid #E5E7EB;
        padding-bottom: 0;
        margin-top: 0.5rem;
        margin-bottom: 1.5rem;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        padding: 0.55rem 0.15rem !important;
        margin: 0 !important;
        cursor: pointer;
        transition: color 0.15s ease, border-color 0.15s ease;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label p {
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        color: #6B7280 !important;
        margin: 0 !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:hover p {
        color: #111827 !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        border-bottom: 2px solid #2563EB !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #2563EB !important;
        font-weight: 600 !important;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #111827;
        margin: 0.5rem 0 0.75rem 0;
        letter-spacing: -0.01em;
    }
    .status-banner {
        background-color: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 1.1rem;
        font-size: 0.88rem;
        color: #111827;
        line-height: 1.5;
    }
    .note-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .note-card h4 {
        margin: 0 0 6px 0;
        color: #111827;
        font-size: 0.98rem;
        font-weight: 600;
    }
    .note-card p {
        margin: 0;
        color: #4B5563;
        line-height: 1.55;
        font-size: 0.9rem;
    }
    .decision-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    hr.hairline {
        border: none;
        border-top: 1px solid #E5E7EB;
        margin: 1.25rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_chart(fig: go.Figure, title: str, yaxis_title: str = "", xaxis_title: str = "", height: int = 360) -> go.Figure:
    """Apply restrained light-minimalist styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#111827"), x=0, xanchor="left"),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#111827", family="sans-serif", size=12),
        xaxis=dict(
            showgrid=False,
            linecolor="#E5E7EB",
            tickfont=dict(color="#6B7280"),
            title_font=dict(color="#4B5563"),
            title=xaxis_title,
        ),
        yaxis=dict(
            gridcolor="#F3F4F6",
            zerolinecolor="#E5E7EB",
            tickfont=dict(color="#6B7280"),
            title_font=dict(color="#4B5563"),
            title=yaxis_title,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color="#4B5563"),
            title_text="",
        ),
        height=height,
        margin=dict(t=52, b=32, l=16, r=16),
    )
    return fig


@st.cache_data
def load_sessions() -> pd.DataFrame:
    path = DATA_DIR / "ab_sessions.csv"
    if not path.exists():
        return generate_ab_sessions(output_dir=DATA_DIR)
    return pd.read_csv(path)


raw_df = load_sessions()

# Sidebar Filters & SRM Check Toggle
st.sidebar.markdown("### Filters")
simulate_srm = st.sidebar.toggle(
    "Inject Simulated SRM Bug",
    value=False,
    help="Drops ~22% of Treatment Mobile sessions to illustrate a routing/telemetry imbalance.",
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
    "Control: Flat $49 free-shipping threshold. "
    "Treatment: $59 threshold + bundle prompt (24,000 sessions)."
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

# Header
st.markdown(
    """
    <div class="app-header">
        <h1>Free-Shipping A/B Test Analysis</h1>
        <p>Control ($49 flat threshold) vs. Treatment ($59 threshold + bundle prompt) across 24,000 randomized sessions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPI Row
m_idx = metrics_df.set_index("Metric")
cr_row = m_idx.loc["Conversion Rate"]
aov_row = m_idx.loc["Average Order Value (AOV)"]
ret_row = m_idx.loc["Return Rate (Guardrail)"]
prof_row = m_idx.loc["Net Profit per Session (North Star)"]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Sessions Analyzed", f"{srm_res['total_n']:,}", delta=f"{srm_res['treatment_share']*100:.1f}% Treat", delta_color="off")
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

# Top Horizontal Navigation
VIEWS = ["Test Results", "Segments", "Power & Margin", "Notes"]
active_view = st.radio(
    "Navigation",
    options=VIEWS,
    horizontal=True,
    label_visibility="collapsed",
)

# ------------------------------------------------------------------
# VIEW 1: Test Results
# ------------------------------------------------------------------
if active_view == "Test Results":
    if srm_res["srm_detected"]:
        st.markdown(
            f"""
            <div class="status-banner" style="border-left: 3px solid #DC2626;">
                <strong style="color:#DC2626;">SRM Check Failed ({srm_res['status']})</strong> —
                Control: {srm_res['control_n']:,} ({srm_res['control_share']*100:.2f}%) |
                Treatment: {srm_res['treatment_n']:,} ({srm_res['treatment_share']*100:.2f}%) |
                Chi2 = {srm_res['chi2_stat']:.2f}, p = {srm_res['p_value']:.4f}.
                Headline lifts are biased when sample ratio mismatch is present.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="status-banner" style="border-left: 3px solid #059669;">
                <strong style="color:#059669;">SRM Check Passed</strong> —
                Control: {srm_res['control_n']:,} ({srm_res['control_share']*100:.2f}%) |
                Treatment: {srm_res['treatment_n']:,} ({srm_res['treatment_share']*100:.2f}%) |
                Chi2 = {srm_res['chi2_stat']:.2f}, p = {srm_res['p_value']:.4f}
            </div>
            """,
            unsafe_allow_html=True,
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
            colors.append("#DC2626" if r["Abs Lift"] > 0 else "#059669")
        else:
            colors.append("#059669" if r["Abs Lift"] > 0 else "#DC2626")

    fig_forest = go.Figure()
    fig_forest.add_trace(
        go.Scatter(
            x=plot_df["Rel Lift %"],
            y=plot_df["Metric"],
            mode="markers+text",
            text=plot_df["Rel Lift %"].map(lambda v: f"{v:+.1f}%"),
            textposition="top center",
            textfont=dict(color="#111827", size=11),
            marker=dict(size=10, color=colors),
            error_x=dict(
                type="data",
                symmetric=False,
                array=plot_df["Err Plus"],
                arrayminus=plot_df["Err Minus"],
                color="#1F2937",
                thickness=1.6,
            ),
            name="Relative Lift (95% CI)",
        )
    )
    fig_forest.add_vline(x=0, line_dash="dash", line_color="#94A3B8", line_width=1.2)
    style_chart(
        fig_forest,
        "95% Confidence Interval Forest Plot (Relative Lift % vs. Control)",
        xaxis_title="Relative Lift vs. Control (%)",
        height=350,
    )
    fig_forest.update_layout(
        yaxis=dict(autorange="reversed", gridcolor="#F3F4F6"),
        xaxis=dict(gridcolor="#F3F4F6", showgrid=True),
        showlegend=False,
    )
    st.plotly_chart(fig_forest, use_container_width=True)

    st.markdown('<div class="section-title">Hypothesis Test Scorecard</div>', unsafe_allow_html=True)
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
                "Significant (alpha=0.05)": "Yes" if r["Significant"] else "No",
            }
        )
    st.dataframe(pd.DataFrame(formatted_rows), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------
# VIEW 2: Segments
# ------------------------------------------------------------------
elif active_view == "Segments":
    st.markdown(
        """
        <div class="status-banner" style="border-left: 3px solid #2563EB;">
            <strong>Heterogeneous Segment Effects:</strong>
            At the blended level, Net Profit per Session is inconclusive and Conversion Rate looks flat.
            Breaking results out by <code>Device x Buyer Type</code> shows that <strong>Repeat</strong> buyers
            spend up to the $59 threshold profitably, while <strong>New</strong> shoppers abandon carts
            and return padded items at higher rates.
        </div>
        """,
        unsafe_allow_html=True,
    )

    s_left, s_right = st.columns(2)
    blended_profit_lift = float(prof_row["Abs Lift"])
    blended_cr_lift_pp = float(cr_row["Abs Lift"] * 100.0)

    with s_left:
        prof_colors = ["#059669" if v > 0 else "#DC2626" for v in seg_df["Profit/Sess Lift ($)"]]
        fig_seg_prof = go.Figure(
            go.Bar(
                x=seg_df["Segment"],
                y=seg_df["Profit/Sess Lift ($)"],
                marker_color=prof_colors,
                text=seg_df["Profit/Sess Lift ($)"].map(lambda v: f"${v:+.2f}"),
                textposition="outside",
                textfont=dict(color="#111827", size=11),
            )
        )
        fig_seg_prof.add_hline(
            y=blended_profit_lift,
            line_dash="dash",
            line_color="#1F2937",
            line_width=1.2,
            annotation_text=f"Blended: ${blended_profit_lift:+.2f}",
            annotation_position="top right",
            annotation_font=dict(color="#4B5563", size=11),
        )
        fig_seg_prof.add_hline(y=0, line_color="#E5E7EB", line_width=1)
        style_chart(fig_seg_prof, "Net Profit / Session Lift ($) by Segment", yaxis_title="Lift ($ / Session)")
        fig_seg_prof.update_layout(showlegend=False)
        st.plotly_chart(fig_seg_prof, use_container_width=True)

    with s_right:
        cr_colors = ["#059669" if v > 0 else "#DC2626" for v in seg_df["CR Lift (pp)"]]
        fig_seg_cr = go.Figure(
            go.Bar(
                x=seg_df["Segment"],
                y=seg_df["CR Lift (pp)"],
                marker_color=cr_colors,
                text=seg_df["CR Lift (pp)"].map(lambda v: f"{v:+.2f} pp"),
                textposition="outside",
                textfont=dict(color="#111827", size=11),
            )
        )
        fig_seg_cr.add_hline(
            y=blended_cr_lift_pp,
            line_dash="dash",
            line_color="#1F2937",
            line_width=1.2,
            annotation_text=f"Blended: {blended_cr_lift_pp:+.2f} pp",
            annotation_position="top right",
            annotation_font=dict(color="#4B5563", size=11),
        )
        fig_seg_cr.add_hline(y=0, line_color="#E5E7EB", line_width=1)
        style_chart(fig_seg_cr, "Conversion Rate Lift (pp) by Segment", yaxis_title="Lift (percentage points)")
        fig_seg_cr.update_layout(showlegend=False)
        st.plotly_chart(fig_seg_cr, use_container_width=True)

    st.markdown('<div class="section-title">Segment Scorecard (Device x Buyer Type)</div>', unsafe_allow_html=True)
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
# VIEW 3: Power & Margin
# ------------------------------------------------------------------
elif active_view == "Power & Margin":
    p_left, p_right = st.columns(2)

    with p_left:
        st.markdown('<div class="section-title">Sample Size &amp; Power Planner</div>', unsafe_allow_html=True)
        base_cr_pct = st.slider("Baseline Conversion Rate (%)", 1.0, 20.0, 5.9, 0.1)
        mde_rel_pct = st.slider("Minimum Detectable Effect — Relative Lift (%)", 2.0, 30.0, 10.0, 1.0)
        alpha_val = st.selectbox("Significance Level (alpha)", [0.01, 0.05, 0.10], index=1)
        power_val = st.slider("Statistical Power (1 - beta)", 0.70, 0.95, 0.80, 0.05)

        pwr = required_sample_size(
            baseline_cr=base_cr_pct / 100.0,
            mde_rel=mde_rel_pct / 100.0,
            alpha=float(alpha_val),
            power=float(power_val),
        )
        pc1, pc2 = st.columns(2)
        pc1.metric("Required Sessions / Variant", f"{pwr['n_per_variant']:,}")
        pc2.metric("Total Sessions (50/50)", f"{pwr['total_sample_size']:,}")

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
            color_discrete_sequence=["#2563EB"],
        )
        style_chart(
            fig_pwr,
            "Required Sample Size vs. Relative MDE (%)",
            yaxis_title="Total Sessions Required",
            xaxis_title="Relative MDE (%)",
        )
        st.plotly_chart(fig_pwr, use_container_width=True)

    with p_right:
        st.markdown('<div class="section-title">Carrier Shipping Cost Sensitivity</div>', unsafe_allow_html=True)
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
            color_discrete_map={
                "Control ($49)": "#94A3B8",
                "Treatment ($59+Bundle)": "#2563EB",
            },
        )
        style_chart(
            fig_sens,
            "Net Profit / Session vs. Carrier Shipping Cost",
            yaxis_title="Profit / Session ($)",
            xaxis_title="Carrier Cost ($)",
        )
        st.plotly_chart(fig_sens, use_container_width=True)

# ------------------------------------------------------------------
# VIEW 4: Notes
# ------------------------------------------------------------------
elif active_view == "Notes":
    st.markdown('<div class="section-title">Decision Summary</div>', unsafe_allow_html=True)
    target_str = ", ".join(decision_info["target_segments"]) or "None"
    holdout_str = ", ".join(decision_info["holdout_segments"]) or "None"

    accent_map = {
        "#10B981": "#059669",
        "#F59E0B": "#B45309",
        "#F43F5E": "#DC2626",
    }
    accent = accent_map.get(decision_info["badge_color"], "#2563EB")

    memo_md = f"""# Experiment Decision Memo: Free-Shipping Threshold ($49 vs. $59 + Smart Bundle)

**Recommendation:** `{decision_info['decision']}`  
**Headline:** {decision_info['headline']}

## 1. Experiment Integrity & Guardrails
- **Sample Ratio Mismatch (SRM):** {srm_res['status']} (Control: {srm_res['control_n']:,}, Treatment: {srm_res['treatment_n']:,}, p={srm_res['p_value']:.4f})
- **Guardrail Status:** {decision_info['guardrail_status']}

## 2. Headline Results (Blended)
- **Conversion Rate:** {cr_row['Control']*100:.2f}% -> {cr_row['Treatment']*100:.2f}% ({cr_row['Abs Lift']*100:+.2f} pp, p={cr_row['p_value']:.4f})
- **Average Order Value (AOV):** ${aov_row['Control']:.2f} -> ${aov_row['Treatment']:.2f} (${aov_row['Abs Lift']:+.2f}, p={aov_row['p_value']:.4f})
- **Return Rate (Guardrail):** {ret_row['Control']*100:.2f}% -> {ret_row['Treatment']*100:.2f}% ({ret_row['Abs Lift']*100:+.2f} pp, p={ret_row['p_value']:.4f})
- **Net Profit / Session:** ${prof_row['Control']:.3f} -> ${prof_row['Treatment']:.3f} (${prof_row['Abs Lift']:+.3f}, p={prof_row['p_value']:.4f})

## 3. Rollout Plan
- **Roll Out ($59 + Smart Bundle):** {target_str}
- **Hold Out (Keep $49 Flat):** {holdout_str}
- **Rationale:** {decision_info['rationale']}
"""

    st.markdown(
        f"""
        <div class="decision-card" style="border-left: 4px solid {accent};">
            <h3 style="margin:0 0 6px 0; color:{accent}; font-size:1.05rem;">
                Decision: {decision_info['decision']}
            </h3>
            <p style="font-weight:600; color:#111827; margin-bottom:8px; font-size:0.95rem;">{decision_info['headline']}</p>
            <p style="color:#4B5563; margin-bottom:10px; font-size:0.9rem; line-height:1.5;">{decision_info['rationale']}</p>
            <p style="color:#6B7280; margin:0; font-size:0.84rem;">
                <strong>Target Rollout:</strong> {target_str} &nbsp;|&nbsp;
                <strong>Holdout:</strong> {holdout_str} &nbsp;|&nbsp;
                <strong>Guardrails:</strong> {decision_info['guardrail_status']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.download_button(
        label="Download Decision Memo (.md)",
        data=memo_md,
        file_name="shipping_threshold_ab_decision_memo.md",
        mime="text/markdown",
    )

    st.markdown('<hr class="hairline">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Statistical Notes &amp; Definitions</div>', unsafe_allow_html=True)
    stats_guides = [
        (
            "p-value",
            "Probability of observing a difference at least as large as the test result purely by random chance under the null hypothesis of no effect. A threshold of alpha = 0.05 is used to flag statistically significant shifts.",
        ),
        (
            "95% Confidence Interval (CI)",
            "Plausible range for the true treatment effect. If the interval lies entirely above or below zero, the lift or decline is statistically significant at alpha = 0.05.",
        ),
        (
            "Sample Ratio Mismatch (SRM)",
            "Chi-square goodness-of-fit test verifying that observed Control and Treatment counts match the intended 50/50 split. An SRM failure (p < 0.01) indicates tracking, caching, or routing bias that invalidates downstream lift estimates.",
        ),
        (
            "Guardrail Metrics",
            "Secondary metrics such as Return Rate tracked alongside Net Profit per Session to ensure AOV gains do not come from order padding and elevated returns.",
        ),
        (
            "Heterogeneous Treatment Effects (Simpson's Paradox)",
            "Aggregate averages can mask opposite-direction effects across customer segments. Here, Repeat buyers respond profitably to the $59 bundle prompt while New Mobile buyers abandon carts, making a targeted rollout preferable to a global launch.",
        ),
    ]
    for title, body in stats_guides:
        st.markdown(
            f'<div class="note-card"><h4>{title}</h4><p>{body}</p></div>',
            unsafe_allow_html=True,
        )
