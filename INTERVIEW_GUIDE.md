# Interview Guide — Omnichannel Free-Shipping Threshold A/B Workbench

## 1. 60-Second Elevator Pitch
> "I built an end-to-end Pricing & Free-Shipping A/B Experiment Workbench over 24,000 sessions testing a `$59` threshold plus Smart Bundle nudge against a flat `$49` threshold. After validating experiment health with a Chi-Square Sample Ratio Mismatch check, I saw that blended Net Profit per Session looked inconclusive (`p = 0.11`) even though AOV jumped `+$11.29`. Segmenting by `Device × Buyer Type` uncovered strong heterogeneous effects: Repeat buyers generated `+$0.44` to `+$1.13` extra profit per session, whereas New shoppers abandoned carts and drove higher return rates. My Decision Engine therefore recommended a **Targeted Rollout** to Repeat shoppers rather than an all-or-nothing ship."

---

## 2. STAR Behavioral Story

- **Situation**: Merchandising proposed raising the free-shipping threshold from `$49` to `$59` paired with a cart bundle nudge to boost AOV and offset rising carrier costs.
- **Task**: Evaluate causal impact on conversion, AOV, return-rate guardrails, and true Net Profit per Session—and build a repeatable experimentation workbench for product managers.
- **Action**:
  - Validated randomization integrity via a Chi-Square SRM test (`p = 0.2898`) and added an interactive SRM-bug simulator to demonstrate telemetry failure modes.
  - Applied two-proportion z-tests for binary rates (Conversion, Return Rate) and Welch's unequal-variance t-tests for skewed continuous metrics (AOV, Net Profit/Session) with 95% confidence intervals.
  - Ran `Device × Buyer Type` subgroup analysis, built a statistical power calculator, and modeled carrier shipping cost sensitivity from `$5` to `$12`.
- **Result**: Prevented a costly global rollout that would have hurt New-visitor conversion (`-1.47 pp` on `Mobile | New`) while capturing profitable AOV expansion on Repeat buyers (`+$1.13/session` on `Desktop | Repeat`).

---

## 3. Common Experimentation Interview Questions

### Q1: Why test Sample Ratio Mismatch (SRM) before looking at p-values?
If a 50/50 experiment shows a 48/52 split (`p < 0.01`), randomization is broken (e.g., client-side redirect latency, bot filtering mismatch, or cache skew). Any downstream lift estimate is confounded by selection bias and cannot be trusted.

### Q2: Why use Welch's t-test for AOV and Net Profit per Session instead of a standard Student's t-test?
E-commerce order values and session profits are heavily zero-inflated and right-skewed, and Treatment often changes variance (especially when pushing baskets over a `$59` threshold). Welch's t-test does not assume equal variance across Control and Treatment.

### Q3: How do you decide between `SHIP`, `TARGETED ROLLOUT`, and `DO NOT SHIP`?
First, SRM must pass. Next, I evaluate the North Star metric (`Net Profit/Session`, not vanity AOV) alongside Guardrails (`Return Rate`). When blended results mask statistically significant opposing segment effects—like profitable Repeat buyers vs. cart-abandoning New Mobile buyers—targeted segmentation maximizes profit without harming acquisition.
