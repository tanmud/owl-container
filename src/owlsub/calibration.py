"""Risk -> category (low/medium/high, thresholds = training-set risk tertiles) and risk -> 'years' mapping. Both come from config/calibration.json
(written by scripts/calibrate.py from the training-set risks of the FINAL model(s); status field says whether it is a placeholder)."""
import json
import numpy as np


def load(path):
    with open(path) as f:
        return json.load(f)


def category(risk, cal):
    t1, t2 = cal["tertile_thresholds"]
    return "low" if risk < t1 else ("medium" if risk < t2 else "high")


def years(risk, cal):
    """Monotone DEcreasing map risk -> predicted years to BCR: the risk's percentile in the training-risk distribution is mapped through the
    training follow-up-time quantile function (percentile q of risk -> time quantile 1-q), linearly interpolated, clipped to the training range.
    Only the ordering matters for the C-index; the scale is just plausible. Set cal['years_semantics']='risk' to output the raw risk instead."""
    if cal.get("years_semantics", "time") == "risk":
        return float(risk)
    tr = np.asarray(cal["train_risk_sorted"], float)
    tq = np.asarray(cal["followup_quantiles"], float)  # quantile function of follow-up years at len(tq) equally spaced probs 0..1
    q = np.interp(risk, tr, np.linspace(0, 1, len(tr)))
    y = float(np.interp(1.0 - q, np.linspace(0, 1, len(tq)), tq))
    # strictly monotone outside the training risk range (avoid ties for out-of-range test risks)
    return y - 1e-3 * float(risk - np.clip(risk, tr[0], tr[-1]))
