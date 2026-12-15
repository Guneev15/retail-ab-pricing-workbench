"""Deterministic synthetic A/B experiment generator for Free-Shipping Threshold & Bundle Nudge."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


SEGMENTS = [
    ("Mobile", "New", 0.36),
    ("Mobile", "Repeat", 0.26),
    ("Desktop", "New", 0.22),
    ("Desktop", "Repeat", 0.16),
]

# Segment parameters: (cr_ctrl, cr_treat, aov_ctrl, aov_treat, ret_ctrl, ret_treat)
SEGMENT_PARAMS = {
    ("Mobile", "New"): (0.044, 0.027, 51.0, 58.0, 0.075, 0.115),
    ("Mobile", "Repeat"): (0.068, 0.074, 57.0, 67.5, 0.055, 0.062),
    ("Desktop", "New"): (0.055, 0.050, 56.0, 65.5, 0.068, 0.088),
    ("Desktop", "Repeat"): (0.090, 0.112, 65.0, 77.5, 0.048, 0.052),
}

CONTROL_THRESHOLD = 49.0
TREATMENT_THRESHOLD = 59.0
BASE_CARRIER_COST = 8.00
CUSTOMER_SHIPPING_FEE = 6.95


def generate_ab_sessions(
    output_dir: str | Path = "data",
    n_sessions: int = 24000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate ~24,000 randomized 50/50 A/B experiment sessions with segment heterogeneity.

    Control: Flat $49 Free-Shipping Threshold.
    Treatment: $59 Free-Shipping Threshold + Smart Bundle Nudge.

    Returns:
        DataFrame saved to ``<output_dir>/ab_sessions.csv``.
    """
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    seg_labels = [(d, b) for d, b, _ in SEGMENTS]
    seg_weights = np.array([w for _, _, w in SEGMENTS], dtype=float)
    seg_weights /= seg_weights.sum()

    seg_idx = rng.choice(len(seg_labels), size=n_sessions, p=seg_weights)
    devices = np.array([seg_labels[i][0] for i in seg_idx], dtype=object)
    buyer_types = np.array([seg_labels[i][1] for i in seg_idx], dtype=object)

    # Clean 50/50 Bernoulli randomization (passes SRM cleanly)
    variants = rng.choice(["Control", "Treatment"], size=n_sessions, p=[0.5, 0.5])

    converted = np.zeros(n_sessions, dtype=int)
    order_value = np.zeros(n_sessions, dtype=float)
    cogs = np.zeros(n_sessions, dtype=float)
    shipping_subsidy = np.zeros(n_sessions, dtype=float)
    returned = np.zeros(n_sessions, dtype=int)
    net_profit = np.zeros(n_sessions, dtype=float)

    for (dev, bt), (cr_c, cr_t, aov_c, aov_t, ret_c, ret_t) in SEGMENT_PARAMS.items():
        seg_mask = (devices == dev) & (buyer_types == bt)
        for var, cr, aov_mean, ret_p, threshold in [
            ("Control", cr_c, aov_c, ret_c, CONTROL_THRESHOLD),
            ("Treatment", cr_t, aov_t, ret_t, TREATMENT_THRESHOLD),
        ]:
            mask = seg_mask & (variants == var)
            n_grp = int(mask.sum())
            if n_grp == 0:
                continue

            conv_draws = (rng.random(n_grp) < cr).astype(int)
            converted[mask] = conv_draws

            conv_idx = np.flatnonzero(mask)[conv_draws == 1]
            n_conv = conv_idx.size
            if n_conv == 0:
                continue

            # Order values: bimodal/skewed slightly around threshold for Treatment bundle nudge
            if var == "Treatment":
                baskets = rng.normal(aov_mean, 11.5, size=n_conv)
                # Smart bundle nudge pulls ~45% of orders near $50-58 up over the $59 threshold
                nudge_mask = (baskets >= 46.0) & (baskets < 59.0) & (rng.random(n_conv) < 0.52)
                baskets[nudge_mask] = rng.uniform(59.5, 69.0, size=int(nudge_mask.sum()))
            else:
                baskets = rng.normal(aov_mean, 11.0, size=n_conv)
                # Control $49 threshold nudge behavior
                near_mask = (baskets >= 43.0) & (baskets < 49.0) & (rng.random(n_conv) < 0.35)
                baskets[near_mask] = rng.uniform(49.5, 56.0, size=int(near_mask.sum()))

            baskets = np.round(np.clip(baskets, 24.0, 145.0), 2)
            order_value[conv_idx] = baskets

            # COGS ~50% of order value
            order_cogs = np.round(baskets * rng.normal(0.50, 0.02, size=n_conv), 2)
            cogs[conv_idx] = order_cogs

            # Merchant shipping subsidy: carrier cost (~$8) minus $6.95 fee if below threshold
            carrier_cost = np.clip(rng.normal(BASE_CARRIER_COST, 0.45, size=n_conv), 6.5, 10.5)
            qualifies_free = baskets >= threshold
            subsidies = np.where(
                qualifies_free,
                carrier_cost,
                np.maximum(0.0, carrier_cost - CUSTOMER_SHIPPING_FEE),
            )
            subsidies = np.round(subsidies, 2)
            shipping_subsidy[conv_idx] = subsidies

            # Return events
            ret_draws = (rng.random(n_conv) < ret_p).astype(int)
            returned[conv_idx] = ret_draws

            # Net profit: fulfilled orders earn (order_value - cogs - shipping_subsidy);
            # returned orders lose salvage/markdown (35% of order_value) + shipping_subsidy + $7.50 reverse logistics
            profits = np.where(
                ret_draws == 0,
                baskets - order_cogs - subsidies,
                -(0.35 * baskets + subsidies + 7.50),
            )
            net_profit[conv_idx] = np.round(profits, 2)

    df = pd.DataFrame(
        {
            "session_id": [f"SESS_{i + 1:05d}" for i in range(n_sessions)],
            "variant": variants,
            "device": devices,
            "buyer_type": buyer_types,
            "converted": converted,
            "order_value": order_value,
            "cogs": cogs,
            "shipping_subsidy": shipping_subsidy,
            "returned": returned,
            "net_profit": net_profit,
        }
    )

    df.to_csv(out_path / "ab_sessions.csv", index=False)
    return df


if __name__ == "__main__":
    sessions = generate_ab_sessions()
    print(f"Generated {len(sessions):,} A/B sessions.")
