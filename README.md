# Decomposing the Gains from Deep Hedging

Code, LaTeX source, and processed data for the paper:

**Decomposing the Gains from Deep Hedging: Structural Features, Stacked Risk Forecasts, and Diffusion Policies in a Simulation-First Pipeline**

Zehai Luo<sup>1</sup>, Yile Wang<sup>2</sup>, Yuefan Sun<sup>1,\*</sup>

<sup>1</sup> Business School, Beijing Technology and Business University, Beijing, China  
<sup>2</sup> School of Economics, Beijing Technology and Business University, Beijing, China  
<sup>\*</sup> Correspondence: sunyf@th.btbu.edu.cn

## Overview

The paper develops a simulation-first, three-layer pipeline for dynamic hedging of S&P 500 options and audits which layer produces the out-of-sample tail-risk reduction:

1. **Random-process layer** — Heston--jump calibration to option surfaces, structural features (Hurst exponent, jump intensity, variance risk premium), and a simulator for policy training.
2. **Stacking layer** — QLIKE-optimal combination of HAR-X, GARCH, LightGBM, LSTM, and VIX forecasts of five-day realized variance, plus VaR/ES forecasts.
3. **Policy layer** — a CVaR-trained residual policy around the Black--Scholes delta, implemented as an MLP and as a diffusion actor.

The main message is an attribution result: the tail-risk reduction comes from the CVaR-trained residual policy and its zero-shot transfer to liquid index options, not from the stacked forecast, the structural features, or the diffusion policy class.

## Key findings

- The stacked five-day realized-variance forecast has a QLIKE of **0.360**, versus 0.463 for VIX (−22%) and 0.606 for HAR (−41%); Diebold--Mariano *p* < 0.001.
- In simulation, CVaR95 falls from **5.08** (delta) to **3.91** (MLP) and **3.94** (diffusion); bootstrap *p* < 0.001.
- On real SPX end-of-day chains, January 2025--November 2026 (284 daily overlapping episodes), zero-shot MLP and diffusion reduce CVaR95 by about **7%** and **6%** relative to delta (*p* = 0.001 and 0.004).
- Replacing the stacked forecast with trailing 22-day realized variance changes real-SPX CVaR95 by only **−0.25/−0.26** points (*p* = 0.590/0.790). Diffusion is competitive with the MLP but not superior, and the estimated action distribution is unimodal.

## Repository layout

```
paper/                  LaTeX source, compiled PDF, figures, tables, MDPI class
experiments/            training/evaluation scripts, saved checkpoints, result CSVs
scripts/                data download and panel construction scripts
docs/                   data documentation and ThetaData setup notes
data/raw/               small public market data (Cboe, Treasury, Nasdaq, Shiller)
data/processed/         daily panel, model panel, option features, 5-min RV
```

## Data

The repository includes the small public market series and the processed panels used by the forecasting experiments and the SPY robustness checks:

- `data/raw/cboe/` — S&P 500, VIX complex, SKEW, VVIX, VXN, RVX daily histories.
- `data/raw/treasury/` — U.S. Treasury nominal and real curves, SOFR, EFFR.
- `data/raw/nasdaq/` — SPY daily OHLCV.
- `data/raw/shiller/` — Shiller monthly dividend yield.
- `data/raw/option_features/` — daily aggregated SPX option-surface features.
- `data/raw/manifest_market_data.json` — download manifest and coverage notes.
- `data/processed/daily_panel.parquet` — unified daily panel, 1975--2026.
- `data/processed/daily_panel_model_start2018.csv` — model sample with train/validation/test splits.
- `data/processed/option_features_daily.parquet` — daily option-surface features.
- `data/processed/rv_intraday_spy.csv` — 5-minute realized variance and jump measures.

**Raw option chains are not redistributed.** The SPY chains (Kaggle/Yahoo, 2010--2023), the Cboe SPX snapshots, and the ThetaData SPX/SPXW end-of-day chains (2023--2026) are subject to vendor terms and exceed normal GitHub repository limits. The download and processing scripts are included so that the panels can be rebuilt by users with access:

- `scripts/download_market_data.py` — Cboe, Treasury, NY Fed, Nasdaq, Shiller.
- `scripts/download_thetadata_spx.py` — ThetaData free-tier SPX/SPXW EOD chains.
- `scripts/build_spx_atm_panel.py` — ThetaData raw files to the ATM panel.
- `scripts/build_option_dataset.py`, `scripts/process_spy_options.py`, `scripts/build_option_features.py` — option-chain processing.
- `scripts/build_rv_intraday.py`, `scripts/build_daily_panel.py` — realized measures and the unified panel.

See `docs/DATA_README.md`, `docs/data_inventory.md`, `docs/THETADATA_DATA.md`, and `docs/THETADATA_SETUP.md` for sources, coverage, and licensing notes. The per-episode P&Ls and all result tables needed to check the paper's statistics are included in `experiments/` and `paper/tables/`.

## Reproduction

### Environment

The experiments use Python 3.9. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, export the following before running scripts that import both PyTorch and LightGBM:

```bash
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
export MKL_NUM_THREADS=1
```

### Build the paper

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The compiled manuscript is `paper/main.pdf`.

### Run the experiments

```bash
# Realized-variance stacking and Diebold--Mariano tests
python experiments/run_stacking_v2.py

# VaR/ES backtests
python experiments/run_var_es.py

# Heston calibration and Hurst estimation
python experiments/calibrate_heston.py

# Simulation hedging: delta, MLP, diffusion, SAC, TD3
python experiments/run_sim_hedging.py
python experiments/eval_sim_models.py
python experiments/bootstrap_sim.py

# Real SPX out-of-sample test and attribution experiments
python experiments/real_spx_thetadata.py

# SPY robustness checks
python experiments/real_daily.py
python experiments/real_two_instrument.py
python experiments/real_straddle.py
```

The SPX test requires the ThetaData ATM panel. To rebuild it, follow `docs/THETADATA_SETUP.md`, download the raw chains, and run `scripts/build_spx_atm_panel.py`.

## Citation

If you use this code or data, please cite the paper:

```bibtex
@unpublished{luo2026decomposing,
  title  = {Decomposing the Gains from Deep Hedging: Structural Features,
            Stacked Risk Forecasts, and Diffusion Policies in a
            Simulation-First Pipeline},
  author = {Luo, Zehai and Wang, Yile and Sun, Yuefan},
  year   = {2026},
  note   = {Working paper}
}
```

## License

The code is released under the MIT License; see `LICENSE`. The manuscript text, figures, and tables are © 2026 the authors. Please cite the paper when reusing them.

## Contact

Corresponding author: Yuefan Sun, sunyf@th.btbu.edu.cn.
