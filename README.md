I've inherited this repo from a colleague. It's an early-stage backtesting framework for
delta-hedged options returns (P&L series split by ticker, tenor, delta, call/put,
rebalanced at a fixed frequency). Before anyone changes anything, I need an accurate map
of what exists. Do NOT modify any code.

Explore the whole workspace (#codebase), then write your findings to
docs/PROJECT_OVERVIEW.md with these sections:

1. Purpose & status — what the system does today, end to end, in plain English.
   What looks finished, half-built, or abandoned (dead code, TODOs, stubs).

2. Structure — directory tree with one line per module explaining its role.
   Identify entry points (scripts, CLIs, notebooks, main functions) and how a backtest
   is actually launched.

3. Data inputs — for every data source: file paths/tables/APIs, formats, how it is
   loaded, and the schema (columns, dtypes, keys, units). Specifically determine:
   - how P&L is defined and normalized (per premium, per vega, raw $?)
   - date/timestamp conventions and when a value is assumed known
   - how tenor, delta, call/put, and the universe are represented
   - any joins to other data (IV, realized vol, earnings, sectors, costs)
   - any cleaning, filtering, or fill-forward applied

4. Pipeline / data flow — trace one backtest from raw data to final output, step by
   step, naming the function at each step (file:function). Include a mermaid diagram.

5. Core logic — how signals are defined, how they become positions/weights, how
   P&L is computed, how transaction costs/turnover are handled (or not), and how
   rebalancing works.

6. Outputs — everything the system produces: files, tables, plots, metrics. For each,
   say where it's written, its format/schema, and what it means.

7. Configuration & dependencies — config files, parameters and their defaults,
   hardcoded values/paths, external libraries, environment assumptions.

8. Tests & validation — what tests exist, what they cover, whether they pass (you may
   run the test suite and read-only scripts, but don't write files except the overview).

9. Open questions — anything ambiguous or that you couldn't verify from the code.

Rules:
- Cite file paths and function names for every claim.
- Clearly label each statement as VERIFIED (read in code / ran it) or INFERRED.
- Don't guess units or conventions — if the code doesn't say, list it under Open Questions.
- No improvement suggestions yet; this pass is description only.
