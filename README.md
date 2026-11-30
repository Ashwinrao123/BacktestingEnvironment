Using docs/PROJECT_OVERVIEW.md (which I've reviewed and corrected) and the code, review
this backtesting framework as a skeptical senior quant researcher. Do NOT modify code;
write findings to docs/REVIEW.md.

Assess, citing file:function for each finding:

1. Correctness risks (highest priority)
   - lookahead bias: signals or weights using data not available at decision time
   - survivorship / universe construction issues
   - P&L normalization mixing, unit errors, sign errors
   - overlapping holding periods and how statistics/t-stats are computed
   - missing or unrealistic transaction costs (bid-ask in vol terms by liquidity, tenor, delta)
   - handling of missing data, stale marks, corporate actions, earnings dates

2. Research usability
   - how hard is it to add a new signal and test it? What should the signal interface be?
   - are results reproducible (configs, seeds, experiment logging)?
   - standard tearsheet: what metrics/breakdowns exist vs. are missing
     (net/gross Sharpe, turnover, drawdown, IC, decay, by asset class/tenor/delta/sector/year/regime)

3. Engineering
   - performance bottlenecks (row loops, repeated loads; would polars/duckdb help?)
   - code structure, duplication, hardcoded paths/params, test coverage gaps

For each finding give: severity (critical / high / medium / low), evidence, why it
matters for results, and a concrete proposed fix. End with a prioritized roadmap:
what to fix first to trust results, then what to build to speed up research. For any
critical correctness issue, propose a test that would have caught it.