# Dropout Risk Threshold Policy

The risk bands classify a model's estimated dropout probability using the thresholds in
[`config/risk_thresholds.json`](../config/risk_thresholds.json):

| Risk level | Dropout probability |
|---|---:|
| Low Risk | Less than 0.35 |
| Medium Risk | At least 0.35 and less than 0.65 |
| High Risk | At least 0.65 |

These cutoffs are provisional operational bands coordinated with Member 4, not
scientifically calibrated or validated thresholds. They should not be used as the
sole basis for student interventions; institutions should calibrate them against
local outcomes and review their impact before operational use.