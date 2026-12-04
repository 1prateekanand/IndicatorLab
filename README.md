# LangGraphIndicator

A LangGraph StateGraph pipeline for NIFTY intraday strategy generation and group-wise combination
optimisation, with walk-forward validation.

**Status: the software is built and tested on synthetic data. No NIFTY results have been produced.**
The 10-year NIFTY 1-minute CSV set is not available in the build environment, so the real-data run must
be executed on your machine (see *Running on real data*). Do not treat any synthetic output as market
performance.

## What it does

The pipeline has exactly two logical AI agents, both run inside one LangGraph `StateGraph`:

- **Agent 1 — strategy generation and individual backtests.** Reads `config/strategy_catalogue.yaml`,
  parses each rule with a safe DSL (no `eval`/`exec`), validates it against the computed indicator
  columns, versions each strategy with a hash, and runs every eligible strategy on the full history
  through the shared engine. These numbers are **reporting only**. They are never used for selection,
  because that would leak future information into the optimisation.
- **Agent 2 — group-wise combination search with walk-forward validation.** For each indicator group
  (A–E) and each walk-forward fold:
  1. Sequential Forward Floating Selection searches over (indicator, strategy variant) pairs. Candidates
     are scored on the **fit** slice only, and the best subset of each size is kept.
  2. The **validation** slice chooses among those subsets.
  3. The chosen subset is frozen and tested **once** on the **out-of-sample** window.

Group results are aggregated from out-of-sample test trades only.

The shared backtest engine uses a signal at the bar close, fills at the next bar's open, applies a
stop, target, max-hold and session square-off, deducts round-trip costs, and never holds a position
overnight.

## Project layout

```
config/config.yaml                  all run settings (data, costs, backtest, walk-forward, search, groups)
config/strategy_catalogue.yaml      195 catalogue strategies (179 eligible) and indicator status
run_pipeline.py                     command-line entry point
src/lgi/pipeline.py                 run / resume driver, config override handling
src/lgi/graph/                      state, nodes, StateGraph wiring with SQLite checkpointing
src/lgi/agents/                     agent1_individual.py, agent2_optimizer.py
src/lgi/strategies/                 safe rule DSL, catalogue loading, compilation, signal generation
src/lgi/indicators/library.py       causal, session-aware indicator library
src/lgi/backtest/                   shared engine and metrics (Wilson, PF, objective)
src/lgi/optimization/               combination rules and SFFS search
src/lgi/validation/walk_forward.py  folds with purge gaps and an inner fit/validation split
src/lgi/storage/store.py            SQLite experiment store (individual results, fold records)
src/lgi/reporting/report.py         leaderboards (CSV and XLSX), data-quality and final reports
src/lgi/data/                       CSV loader, session resampling, synthetic smoke-test generator
tests/                              49 automated tests (see *Tests*)
source_material/                    copies of the original notebooks and documents (originals unchanged)
results/                            run outputs, one folder per run id (created on first run)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Developed and tested with Python 3.13, pandas 3.0.5, numpy 2.5.3, langgraph 1.2.24 and
langgraph-checkpoint-sqlite 3.1.3. `requirements.txt` lists minimum versions. Pin exact versions with
`pip freeze` if you need strict reproducibility.

## Running on real data

1. Put the 1-minute NIFTY CSV files in one folder. The loader matches `data.file_glob`
   (default `**/NIFTY50_1min_*.csv`) recursively and accepts common column names
   (`datetime`/`date_time`/`date`, `o`/`h`/`l`/`c`/`v` and similar).
2. Edit `config/config.yaml`:
   ```yaml
   data:
     source: csv
     folder: "C:/path/to/nifty_data"     # Windows example; the default is a Google Colab Drive path
   ```
   The default `folder` is `/content/drive/MyDrive/Documents/nifty_data`, which applies only in Colab.
   On your own machine, change it to your local folder.
3. Run:
   ```bash
   python run_pipeline.py --run-id nifty_v1
   ```
4. If a run is interrupted, resume it. This reuses every completed fold stored in SQLite and reloads the
   exact configuration the run started with:
   ```bash
   python run_pipeline.py --resume nifty_v1
   ```

Outputs go to `results/<run-id>/`:

| File | Contents |
|---|---|
| `config_used.yaml` | exact configuration of the run (reproducibility) |
| `data_quality.md` | cleaning counts, session and bar statistics |
| `catalogue_report.json` | strategy counts, invalid and ineligible details |
| `individual_leaderboard.csv`, `leaderboards.xlsx` | Agent 1 results (reporting only) |
| `group_oos_leaderboard.csv` | out-of-sample results per group |
| `combined_leaderboard.csv` | one row per group and fold: selected indicator combination (e.g. `ADX#1 + EMA20#3`), validation selection score, out-of-sample win rate, profit factor, net P&L, trade count and fold windows; also the `combined` sheet in `leaderboards.xlsx` |
| `final_report.md` | method, counts, group table, limitations |
| `trades/` | per-strategy trade logs (Agent 1) and per-fold out-of-sample trade logs (Agent 2) |

Checkpoints and the experiment database are in `results/checkpoints.sqlite` and `results/experiments.sqlite`.

### Run time

Agent 2 is the expensive part. Each search evaluation runs two backtests (fit and validation).
Full-history runs use `search.max_evals` (default 5000) per group and fold, so expect a long run. Lower
`search.max_evals`, `search.max_iters` or the number of groups for a first pass.

## Smoke test (synthetic, not NIFTY)

```bash
python run_pipeline.py --smoke --run-id synthetic_smoke
```

This generates synthetic minute bars and runs every node with a reduced configuration. Its outputs are
labelled `SYNTHETIC` in every report. The results prove the pipeline works and carry no market meaning.

## Tests

```bash
python -m pytest
```

49 tests cover:

- hand-computed backtest cases: next-open fill, stop (including a gap through the stop), target,
  square-off, max-hold, long-only direction, session isolation, no overnight positions, cost deduction;
- indicator causality: truncating the history must not change any earlier indicator value;
- DSL: crossover semantics, `lag1`, rejection of code injection and unknown series; every catalogue
  rule parses and validates;
- walk-forward invariants: ordering, purge gaps, disjoint test windows, fit/validation disjointness, and
  rejection of invalid settings;
- combination rules: vote conflicts, threshold and fraction, AND mode, exit any versus majority,
  one-variant-per-indicator and group membership;
- SFFS search: recovers a planted signal, never selects two variants of one indicator, never lets a
  single indicator win the final choice, reports no selection when validation is not positive, and
  respects its evaluation budget;
- combined leaderboard: columns, member formatting and out-of-sample metrics per fold;
- metrics: profit-factor edge cases, Wilson intervals, the shrunk and capped objective;
- storage: round trip and idempotent fold records;
- LangGraph end to end: a full synthetic run, checkpointed resume that reuses stored folds, and refusal
  to overwrite an existing run id.

## Bugs found and fixed during testing

- **Walk-forward timestamp unit.** `build_folds` compared a `datetime64[us]` index with nanosecond
  `Timestamp.value`, which placed every fold boundary incorrectly and produced zero folds. Timestamps are
  now normalised to nanoseconds. The fold-invariant tests cover this.
- **Resume used the wrong configuration.** Resuming reloaded the default config instead of the run's
  own configuration. Each run now saves `config_used.yaml`, and resume uses that file.

## Search gating, pruning and memoization

Agent 2's SFFS search (`src/lgi/optimization/search.py`) uses these rules:

- **Dual gate.** The running best (`best_score`, `best_pf`) moves only when a candidate's fit score and its raw
  fit profit factor both strictly improve. Patience counts every iteration where either fails.
- **Pruning.** `objective_score(stats, cfg, n, min_pf)` returns `(score, raw_pf)`. It returns `-inf` when the
  trade count is below `objective.min_trades`, when the raw PF is NaN, or when `raw_pf <= min_pf`. The raw PF
  is always returned. Pruned fit windows skip their validation backtest.
- **Memoization.** Each subset (frozenset of members) is evaluated at most once per search. Memo hits and
  pruned evaluations are recorded per fold in the fold record.
- **Limits.** A profit factor is known only after the backtest runs, so pruning saves the objective arithmetic
  and the validation backtest, not the fit backtest. A pruned candidate can never be a size-best, so final
  selection only considers subsets that improved the running raw PF when evaluated. Floating rarely fires once
  pruning is active.
- **Smoke runs.** Under these gates the synthetic smoke run selects few or no combinations. That is expected for
  synthetic data and is not evidence of a fault. Judge the gates on real data.

## Weighted conviction, correlation filter, reliability and regime gates

- **Weighted entry and exit (default).** `combination.mode: weighted` computes
  `S = sum(w_i * entry_dir_i)`, which lies in [-1, 1]. A long fires when `S >= buy_threshold` (0.30) and a
  short when `S <= sell_threshold` (-0.30). `exit_mode: weighted` computes an exit conviction in [0, 1] and
  fires at `exit_threshold` (0.50). Weights are normalised to sum to 1.
- **Weight priority.** An explicit `combination.weights` entry for an indicator wins. Otherwise a
  data-driven weight applies: `max(0, PF_shrunk - 1)` from the component's standalone fit-slice result.
  If all weights are zero, every component gets equal weight.
- **Correlation filter.** Pairwise Pearson correlation of entry signals is computed on the fit slice only.
  SFFS skips any forward addition with `|rho| > search.max_correlation` (0.70) against a current member.
  The same filter also applies to same-family swaps. NaN correlations (constant signals) never exclude.
- **Wilson reliability gate.** A candidate is rejected (`LOW_WILSON_LOWER`) when the 95% Wilson lower bound
  of its win rate is missing or below `objective.min_wilson_lower` (0.40). Otherwise the score is reduced by
  `wilson_width_weight * (upper - lower)`, so tighter evidence ranks higher.
- **Regime penalty.** Each trade is tagged with three causal regimes at its entry bar: trending
  (`ADX_14 > 25`), sideways (`CHOP_14 > 61.8` and not trending), and volatile (`ATRP_14` above its trailing
  75th percentile over 750 bars). A regime is active with at least 5 trades. When more than
  `max_failing_regimes` (1) active regimes have PF < 1, the score drops by `regime_penalty` (0.10) per failing
  regime.
- **Look-ahead and leakage.** Regime flags are computed once on the full history with trailing windows only,
  then sliced per window. Fit-derived weights and the correlation matrix use the fit slice only. Validation
  and test reuse the frozen weights and never influence them.
- **Naming.** The spec's `ATR_PCT_14` is `ATRP_14` in the indicator library, and `ADX_14` and `CHOP_14` match.

**Calibration warning.** `min_wilson_lower: 0.40` gates on the win-rate lower bound, not on profit factor.
On synthetic data, 45 of 50 standalone fit-window candidates with at least 30 trades fail it, and the
smoke run selects nothing. Profitable trend-following strategies often win only 35–40% of trades. Before the
real-data run, check the threshold against the win-rate distribution of your catalogue. A relaxed run with
only `min_wilson_lower: 0.0` selected combinations in 4 of 11 synthetic folds, which exercises the rest of
the pipeline.

## Confluence and combination rules

- `combination.mode` defaults to `weighted` (see the weighted section above). `and` and `vote` remain available.
  `vote` remains available in `config/config.yaml`.
- Only combinations of at least two indicators (`MIN_COMBINATION_SIZE` in `src/lgi/optimization/search.py`)
  can be the final selection. Single indicators are still evaluated as the starting seeds for the search.
- A group with fewer than two indicators has no valid selection and is reported with status
  `fewer_indicators_than_minimum_combination`.
- With `and` confluence, trade counts fall. Many folds may have no combination with a positive validation
  score (`NO_POSITIVE_VALIDATION`). Check trade counts per fold before drawing conclusions.

## Interpretation choices

These choices were made where the source documents were ambiguous. Check them against your intent.

- **Long-only where the source lists only long rules** (for example Supertrend, EMA20 and EMA50 rules).
  Each rule's side is recorded in the catalogue.
- **Approximations for sweep and exit rules:** `PDHL_5` (previous-day high/low sweep), `PWHL_5`
  (previous-week high/low), `FIBONACCI_5` and `GAP_5`. Each is implemented as the closest causal
  equivalent of the described rule, and the catalogue `n` (note) field says so.
- **Session resets** for OBV, fractal swings and session VWAP. Each restarts at the start of a session.
- **`ADX_5` peak window** is 10 bars.
- **`KER` lookback** is 10 bars.
- **LRS slope** is reported in points per bar and is not normalised.
- **Execution:** signal at bar close, fill at the next bar's open. A stop is checked intrabar; a gap
  through the stop fills at the open.
- **Costs:** a fixed 1.5 points per completed round trip, converted to rupees at 1 INR per point.
- **Stop and target:** the stop is 0.5% of entry price and the target is 1.5R. Both are configurable.

## Catalogue status

- **Eligible:** 179 of 195 strategies.
- **Ineligible, with reasons recorded in the catalogue:**
  - `OBV_5` (divergence is not defined in the source);
  - `CUM_DELTA_1` to `CUM_DELTA_5` (requires tick or order-flow data);
  - `MARKET_PROFILE_POC_1` to `_5` and `VALUE_AREA_1` to `_5` (futures-only).
- **Out of scope:** groups F–H and the MTF Trend strategy from the earlier notebook cell.

### Strategies that never fire on synthetic data

`ATR_PCT_2`, `REL_VOL_2` and `MFI_4` produce zero entries on synthetic data. This is a property of the
synthetic series, not a code fault:

- `ATR_PCT_2` needs ATR% above 0.15. The synthetic ATR% range is about 0.03 to 0.05.
- `REL_VOL_2` needs relative volume above 2.0. The synthetic maximum is about 1.93.
- `MFI_4` needs an MFI cross above 30 after a recent dip below 20. Synthetic MFI rarely dips below 20.

Check these three against real data. If they still never fire there, review the threshold units before
drawing conclusions.

## Limitations

- **No NIFTY results have been produced.** The data was unavailable in the build environment. Every number
  in this repository comes from synthetic smoke tests and must not be read as market performance.
- Agent 2's search cost grows with the number of eligible indicators per group and with
  `max_evals`. The full-history run time has not been measured on real data.
- Interpretation choices above affect results. Changing them changes the numbers.
- Positive out-of-sample results do not guarantee future performance. Multiple-testing bias is reduced by
  the walk-forward design but not eliminated.
- Indicators are computed on the full history and then sliced. This is safe because every indicator is
  causal, and the causality test enforces that for the current library.
