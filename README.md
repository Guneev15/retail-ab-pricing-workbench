# Free-Shipping A/B Test Analysis

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://retail-ab-pricing-w-shu4esxbnjjjgdqd6vgfvt.streamlit.app/)
**Live Demo:** https://retail-ab-pricing-w-shu4esxbnjjjgdqd6vgfvt.streamlit.app/

An interactive **Free-Shipping A/B Test Analysis** application built with Python, Streamlit, Plotly, Pandas, and SciPy across 24,000 randomized e-commerce sessions.

---

## Experiment Design & Key Findings

- **Control**: Flat `$49` Free-Shipping Threshold (`n = 11,918`)
- **Treatment**: `$59` Free-Shipping Threshold + Smart Bundle Nudge (`n = 12,082`)

1. **Experiment Integrity**: Passes Sample Ratio Mismatch (`Chi² = 1.12`, `p = 0.2898 > 0.10`), confirming clean 50/50 randomization.
2. **Blended Averages**: Overall Conversion Rate stays flat (`5.88% → 5.77%`, `p = 0.7088`) and Net Profit/Session appears inconclusive (`+$0.130`, `p = 0.1086`), while AOV increases `+$11.29` (`p < 0.0001`) and the Return Rate guardrail rises (`4.71% → 8.18%`, `p = 0.0082`).
3. **Heterogeneous Treatment Effects**: Segmenting across `Device × Buyer Type` exposes opposite-direction effects:
   - **Winners (`Roll Out $59 + Bundle`)**: `Desktop | Repeat` (`+$1.13/session`, `p = 0.0001`) and `Mobile | Repeat` (`+$0.44/session`, `p = 0.0079`).
   - **Losers (`Keep $49 Flat`)**: `Mobile | New` (`-1.47 pp` CR, `-$0.24/session`, `p = 0.0110`) and `Desktop | New` (`-$0.35/session`, `p = 0.0319`).
4. **Decision Engine Output**: **`TARGETED ROLLOUT`** — personalize the `$59 + Smart Bundle` threshold to Repeat shoppers while preserving the `$49` threshold for New shoppers.

---

## Project Architecture

```text
retail-ab-pricing-workbench/
├── .streamlit/
│   └── config.toml             # Light minimalist theme
├── data/
│   └── ab_sessions.csv         # 24,000 simulated sessions with segment & unit profit data
├── notebooks/
│   └── walkthrough.ipynb       # Statistical inference & segmentation notebook
├── src/
│   ├── __init__.py
│   ├── data_generator.py       # Deterministic 50/50 A/B session simulator (seed=42)
│   └── experiment.py           # SRM, z-test, Welch t-test, power & decision engine
├── tests/
│   └── test_core.py            # Unit tests (unittest)
├── app.py                      # Streamlit application
├── INTERVIEW_GUIDE.md          # STAR story & experimentation Q&A prep
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
python -m src.data_generator
python -m unittest discover -s tests -v
streamlit run app.py
```

---

## Application Views
- **Test Results**: Chi-Square SRM health check, 95% confidence interval forest plot, and hypothesis test scorecard.
- **Segments**: `Device × Buyer Type` profit and conversion lift breakdown comparing blended vs. segment-level effects.
- **Power & Margin**: Two-proportion sample size calculator and carrier shipping cost sensitivity simulator (`$5`–`$12`).
- **Notes**: Decision summary with Markdown export and statistical definitions.
