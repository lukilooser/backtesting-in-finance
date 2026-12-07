# Half-scale features with the ridge penalty put back on the same footing

Exploratory variant (notes, Section "Exploratory pipeline variants", paragraph "The [-0.5, 0.5] scale with
the penalty compensated"). Run once with `scripts/half_scale_fair.py --real` on 7 December 2026 from commit
`7f047b0` (no uncommitted changes, recorded in `run.json`; 6 minutes) and copied here unchanged from
`data/results/half_scale_fair/`. It never replaces the pre-registered conclusion of the final run.

The tutors' [-0.5, 0.5] feature scale differs from the final run's unit variance by the factor
sqrt(12) (N - 1) / N in a month of N stocks, so with the same penalty grid it makes every penalty about 12
times stronger (variant `half_scale` of `report/results/ta_variants/`). Here the grid is divided by 12.

- `variants.csv`: mean of Y_t, one-sided 90% EWC and self-normalised bounds, p-value, book returns and
  Sharpe ratios, share of months at the largest penalty.
- `half_scale_fair/`: every output of the final-run pipeline under this variant.
- `run.json`: settings, commit and the gap to the final run's Y_t.

Result: mean -3.1 bp per month, one-sided 90% EWC bound -8.4 bp (final run: -2.2 and -7.6; uncompensated
half scale: -3.6 and -11.1). The rescaled penalty is the final run's in 100% (B) and 99% (B and Z) of the
months; Y_t correlates 0.96 with the final run's, and the whole gap in the mean comes from the one or two
months where the B and Z model chose another penalty (164 bp in one month). The scale itself changes
nothing; the earlier difference came from the penalty grid.
