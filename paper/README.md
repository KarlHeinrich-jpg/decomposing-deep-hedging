# Paper build

**Title:** Decomposing the Gains from Deep Hedging: Structural Features, Stacked Risk Forecasts, and Diffusion Policies in a Simulation-First Pipeline

**Target:** MDPI *Risks* (ISSN 2227-9091). The manuscript uses the MDPI class; the copy in
`Definitions/` is a 2018 mirror of `mdpi.cls`. For submission, replace it with the latest
official template from <https://www.mdpi.com/authors/latex> and recompile.

## Build

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The compiled manuscript is `main.pdf` (29 pages).

## Before submission

1. Author block filled: Zehai Luo, Yile Wang, Yuefan Sun (corresponding author, sunyf@th.btbu.edu.cn).
2. Confirm the CRediT author contributions with the co-authors.
3. Replace the 2018 MDPI class with the current official template.
4. The draft uses author--year, which matches the *Risks* instructions.
5. Repository URL added to the Data Availability Statement (2026-12-13).

## What the paper actually finds

The manuscript's message is **layer-by-layer attribution**, not architectural superiority: a multi-layer pipeline can reduce tail risk even when two of its three headline ingredients do not contribute the hedging gain.

| Layer | Result |
|---|---|
| Heston calibration | Mean RMSE 0.345 vol points; median 0.314. |
| Stacking (5-day RV) | QLIKE **0.360** vs VIX 0.463 (−22%), HAR 0.606 (−41%); DM tests p < 0.001. Meta-weights: HAR-X 0.70, VIX 0.30. |
| **Forecast-to-hedging link** | On real SPX, replacing the stacked forecast with trailing 22-day RV changes CVaR95 by −0.25 (MLP, p=0.59) / −0.26 (diffusion, p=0.79), and CVaR99 by +0.04 (p≈0.45), although the two variance inputs differ by about 60%. Forecasting value does not translate into hedging value. |
| VaR/ES | GARCH-t passes Kupiec at 95% (4.26%, p=0.147) and 99% (1.32%, p=0.196); 90/10 stacked blend also passes. Pure quantile LightGBM over-rejects. |
| Simulation hedging | 2,000 held-out paths: Delta CVaR95 5.08 / CVaR99 7.47; MLP 3.91 / 5.47; **diffusion 3.94 / 5.29**; SAC 4.56 / 7.05; TD3 4.79 / 7.61. Diffusion has the lowest CVaR99 and turnover; MLP a marginally lower CVaR95. Path-level bootstrap vs delta: all CVaR reductions **p<0.001**. |
| Real SPY 2020–2023 (48 monthly) | Delta CVaR95 16.07; diffusion 16.78; MLP 17.47; SAC 16.28; TD3 14.39 but 64% higher turnover. Bootstrap: **no learned policy is statistically distinguishable from delta** (TD3 p=0.21). |
| Real SPY daily robustness (923 episodes) | Delta CVaR95 5.78; diffusion 5.60; MLP 5.94; month-level block bootstrap p=0.76 / 0.79. The real null is not a sample-size artefact. |
| Two-instrument real test | Delta-vega CVaR95 38.35 vs delta 37.55 (p=0.068 in the wrong direction); a second hedge instrument does not produce a real gain. |
| ThetaData SPX data | Free tier, SPX/SPXW EOD 2023-06→2026-12, 879 trading days, ~1.0M ATM contracts; IV/Greeks recomputed from EOD mid. |
| **Headline SPX result** | The simulation-trained MLP and diffusion policies significantly reduce CVaR95 on real SPX 2025–2026 (p=0.001/0.004); the fine-tuned MLP has a larger point estimate but is statistically fragile (p=0.19). |
| **Diffusion vs MLP on SPX** | Paired month-block bootstrap: zero-shot ΔCVaR95 **+1.14** (p=0.64), ΔCVaR99 +5.47 (p=0.23); fine-tuned ΔCVaR95 **+11.27** (p=0.24), ΔCVaR99 +15.57 (p=0.12). Diffusion is competitive but not superior; every point estimate favours the MLP. |
| Straddle real test (923 episodes) | Delta CVaR95 11.43; diffusion 11.77; MLP 11.77; bootstrap p=0.82 / 0.80. The real null is robust to the liability structure. |
| **Real SPX 2025–2026** (ThetaData, 284 daily episodes) | Delta CVaR95 95.27 / CVaR99 130.69. **Zero-shot MLP 88.29 / 125.51 (CVaR95 −7.3%, bootstrap p=0.001)**; **zero-shot diffusion 89.42 / 130.98 (−6.1%, p=0.004)**. Fine-tuned MLP 84.98 / 109.27 (−11.3% / −16.4%, p=0.19); fine-tuned diffusion 96.26 / 124.84 (p=0.92). |
| Real SPX snapshot 2024–2025 | The earlier 10-episode Cboe snapshot test was not significant; it is superseded by the ThetaData 2025–2026 test. |
| Feature ablation | Removing the stacked forecast is neutral in simulation and on real SPX; removing the random-process features slightly improves simulated tail performance. Neither block is the source of the hedging gain. |
| Multimodality | The estimated conditional distribution of hedge ratios is **unimodal** in every state examined (bimodality coefficient ≈0.17; std ≈0.04 under DDPM, a point mass under DDIM). The diffusion policy's gain over Gaussian baselines is not due to multimodality. |

## Experiment scripts

| Script | Purpose |
|---|---|
| `experiments/run_stacking_v2.py` | Stacking of 5-day RV forecasts (HAR, HAR-X, GARCH, LightGBM, LSTM). |
| `experiments/run_var_es.py` | VaR/ES backtests (GARCH-t, historical, quantile LightGBM, blend). |
| `experiments/calibrate_heston.py` | Heston calibration to quarterly SPY surfaces; Hurst estimation. |
| `experiments/run_sim_hedging.py` | Simulator; Delta/Delta-Gamma/MLP/Diffusion/SAC/TD3 training. |
| `experiments/eval_sim_models.py` | Deterministic evaluation of the saved simulation policies. |
| `experiments/real_backtest.py` | SPY/SPX out-of-sample backtest; zero-shot and `--suffix _ft`. |
| `experiments/real_spx_thetadata.py` | SPX ThetaData test; stack-vs-cc state ablation (Task A) and diffusion-vs-MLP paired bootstrap (Task B). |
| `experiments/finetune_real.py` | Fine-tuning on real SPY episodes (reported in Appendix D). |
| `experiments/ablation_sim.py` | Feature ablations (stacking / random-process). |
| `experiments/make_sim_figure.py` | Combined P&L and hedge-ratio figure. |
| `experiments/bootstrap_real.py` | Bootstrap confidence intervals for real CVaR differences. |

## Main limitations to address in a revision

1. **Licensed option data.** The SPX EOD sample comes from ThetaData's free tier and starts in
   June 2023; the 2018–2022 period still requires OptionMetrics/WRDS or a paid vendor. The SPY
   chains are Yahoo-derived American ETF options.
2. **Simulator richness.** The simulator is Heston--jump; a rough Bergomi/rough Heston
   simulator would test whether roughness matters beyond the Hurst feature.
3. **Real transfer is instrument-dependent.** Zero-shot policies beat delta on SPX 2025–2026
   but not on SPY 2020–2023; the larger fine-tuned MLP gain on SPX is statistically fragile.
   A licensed sample covering 2018–2022 would test whether these conclusions survive another regime.
4. **Multimodality.** The current environment does not produce multimodal optima. Fixed
   transaction costs, a discrete rebalancing choice, or two hedging instruments with
   different liquidity could generate the multimodality that motivates diffusion policies.
5. **Multi-seed ablation.** The ablation table uses one training run per variant; a multi-seed
   version would tighten the conclusions.
