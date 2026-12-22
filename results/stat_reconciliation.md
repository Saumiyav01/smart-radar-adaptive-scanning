# Statistical reconciliation of the E1 S8 - S0 result

Source: `results/e1_summary.json` (`S8_r1_minus_baseline_J`, `K2`), protocol `docs/e1_protocol.md`. Nothing here is a new test: it explains how four numbers about the same quantity fit together. 29 non-empty test scenes, paired by scene.

| quantity | value | what it is |
|---|---|---|
| point estimate | dJ = J(S8) - J(S0) = **-0.036** (-0.0355) | mean over 29 scenes of the per-scene difference |
| 95 % interval | **[-0.071, -0.005]** | percentile bootstrap over scenes, 10,000 resamples, seed 0; no multiplicity adjustment |
| raw p | **0.015** | two-sided bootstrap p: 2 x min(share of resamples with mean <= 0, share >= 0), floored at 1/10,001 |
| Holm-adjusted p | **0.128** | Holm step-down over the family of 12 comparisons of S8 against S0, S1, S2, S3, S4, S4b, S5a_u/c, S5b_u/c, S5c_u/c |

## 1. The four numbers are consistent
The interval and the raw p come from the same bootstrap distribution. A percentile 95 % interval that excludes 0 corresponds to a two-sided bootstrap p below about 0.05 (here 0.015), so [-0.071, -0.005] and p = 0.015 say the same thing. The interval's upper end, -0.005, is close to 0, which is also why the p-value is not much smaller.

## 2. How 0.015 becomes 0.128
Holm sorts the 12 raw p-values and multiplies the i-th smallest (i = 1..12) by 13 - i, then takes a running maximum:

| rank | comparison | raw p | x multiplier | running max (Holm) |
|---|---|---|---|---|
| 1 | S8 vs S3 | 0.0001 | 12 | 0.0012 |
| 2 | S8 vs S4b | 0.0001 | 11 | 0.0012 |
| 3 | S8 vs S5a_u | 0.0128 | 10 | **0.128** |
| 4 | S8 vs S5c_u | 0.0128 | 9 | 0.128 (0.115) |
| 5 | S8 vs S5b_u | 0.0130 | 8 | 0.128 (0.104) |
| 6 | **S8 vs S0** | **0.0150** | 7 | **0.128** (0.105) |
| 7-10 | S5c_c, S5b_c, S5a_c, S4 | 0.0156 - 0.0256 | 6 - 3 | 0.128 |
| 11 | S8 vs S1 | 0.0452 | 2 | 0.128 |
| 12 | S8 vs S2 | 0.4084 | 1 | 0.4084 |

The S0 comparison's own product is 0.015 x 7 = 0.105. It is reported as 0.128 because Holm's adjusted p-values are non-decreasing in the sorted order, and the third-smallest raw p (0.0128) times 10 already equals 0.128. Nine of the twelve adjusted p-values are therefore equal to 0.128: they share one binding constraint, they are not nine independent results.

## 3. Two different questions: the K2 rule versus familywise inference
- **K2 (pre-registered falsification rule):** met if the lower 95 % bound of J(S8) - J(S0) is **not above 0**. It asks whether S8 is *demonstrated to beat* S0. It is a one-sided condition on an **unadjusted** interval chosen in advance and about **one** pre-specified comparison (S0). Lower bound -0.071 <= 0, so K2 is **met** and the claim "S8 gains over S0" is falsified. It would have been met equally for an interval such as [-0.02, +0.03]: K2 does not require S8 to be shown worse.
- **Holm-adjusted p (familywise inference):** answers a different question, "can we reject equality with S8 in each of 12 comparisons while controlling the familywise error rate at 5 %?" At 0.128 the answer for S0 is **no**. So the data do **not** establish at the familywise level that S8 is *worse* than S0 either.
- **Together:** S8 is not shown to beat S0 (K2 met, unadjusted interval entirely below 0), and "S8 is significantly worse than S0" is supported only at the unadjusted level (raw p = 0.015), not after correcting for the 12-comparison family (0.128). The accurate summary is "no evidence of a gain; the estimated loss of 0.036 is suggestive but not familywise-significant".

## 4. What each number may and may not be used for
- K2 / the falsification verdict: the **interval**, as pre-registered. Using the Holm p-value to overturn K2 would change the rule after seeing the data, and the rule asks about superiority, not about significance of a loss.
- Statements that S8 is *worse* than S0: must quote **0.128** (adjusted) alongside -0.036 [-0.071, -0.005]; the raw 0.015 may be given only labelled as unadjusted.
- The family is the 12 baselines of the headline table; secondary outcomes (POI, TTFI, yield) and the E2-E5 analyses carry no adjustment and are exploratory.
- With n = 29 scenes and an upper bound near 0, the interval is wide relative to the effect; the evidence does not distinguish a small loss from none.

## 5. Related, not a contradiction
Later exploratory work moves the S8 - S0 point estimate with the calibrator (E3 folds, `diagnostic_v2` calibrator sensitivity), up to about -0.003. Those are post-hoc and do not change the pre-registered interval or verdict above.
