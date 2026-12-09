# Predicting and Explaining Under-Five Mortality
*A Global Country-Year Analysis of Health Service Coverage, Health Financing, Environmental Conditions and Fertility, 2000–2023, with a Focus on Five East African Countries*

**DSC8203 Data Science Lifecycle · MSc Data Science, Uganda Christian University · Advent 2026**
**Group:** B38638 & B40815

**Stakeholder:** Uganda Ministry of Health – Child Health Division.
**Alignment:** SDG 3, target 3.2 (U5MR ≤ 25 per 1,000 by 2030) and SDG 6 (clean water and sanitation); Uganda's NDP IV (2025/26–2029/30), human capital development.
**Hypotheses:** H1 DPT coverage, H2 skilled birth attendance, H3 health expenditure per capita, each associated with lower U5MR.
Findings are comparative national-level evidence, not predictions for individual children, districts or facilities.

## Repository structure
```
data/
  B38638_B40815_raw.csv            structured panel from the World Bank WDI API (5,184 country-years)
  B38638_B40815_text.csv           1,846 World Bank document abstracts (Documents & Reports API)
  B38638_B40815_clean.csv          cleaned panel with engineered features (Part A:3)
  B38638_B40815_text_linked.csv    text with corrected country links (Part A:3)
  B38638_B40815_text_clustered.csv text with K-means themes (Part C, used by the app)
notebooks/
  B38638_B40815_notebook.ipynb     ALL tasks: A1 framing, A2 API collection, A3 cleaning, A4 EDA,
                                   B1-B10 statistical + ML modelling, C1-C5 NLP and decision support
src/
  statkit.py      Gamma GLM (IRLS), OLS, cluster-robust SEs, diagnostics, bootstrap, StatModel wrapper
  models.py       LogTargetModel wrapper (recommended model + conformal intervals)
  textprep.py     text cleaning, tokenisation, stop words (negations kept), lemmatisation
models/
  B38638_B40815_Stat_model.pkl         Gamma GLM with spending x OOP interaction
  B38638_B40815_ML_model.pkl           best ML model by CV (tuned Extra Trees)
  B38638_B40815_recommended_model.pkl  recommended: tuned monotone gradient boosting
app/app.py        Streamlit decision-support prototype
reports/          PDF/Word report and PowerPoint slides
requirements.txt
```

## Setup and run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                                             # open notebooks/B38638_B40815_notebook.ipynb
streamlit run app/app.py                                # decision-support prototype
```
The A2 collection cells keep their outputs from the original run (2026-12-08 10:16 UTC). Re-running them needs internet access (World Bank APIs, about 6–11 minutes) and overwrites `data/`. Everything from A3 onwards runs offline from `data/` (about 15 minutes, mostly hyperparameter tuning). The pickled models need the `src/` folder on the path (the notebooks and app add it) and the same scikit-learn version (1.9.1).

## Software environment and reproducibility
- Python 3.13; package versions in `requirements.txt`.
- Random seed **42** everywhere (`SEED`/`RNG`/`random_state`).
- Statistical models use our own NumPy/SciPy module (`src/statkit.py`), cross-checked against scikit-learn's `GammaRegressor` (max coefficient difference 1.8 × 10⁻⁷). Text preprocessing uses `src/textprep.py` (no NLTK or spaCy needed).
- Validation: time-based hold-out (train 2000–2018, test 2019–2023), with `GroupKFold(5)` by country inside the training data.

## Data sources and collection dates
| Dataset | Source | Licence | Collected |
|---|---|---|---|
| Structured panel | World Bank Indicators API v2, World Development Indicators (SH.DYN.MORT, SH.H2O.BASW.ZS, SH.IMM.IDPT, SH.IMM.MEAS, SH.STA.BASS.ZS, SH.STA.BRTC.ZS, SH.XPD.CHEX.PC.CD, SH.XPD.OOPC.CH.ZS, SP.DYN.TFRT.IN) | CC BY 4.0 | 2026-12-08 10:16 UTC |
| Text corpus | World Bank Documents & Reports API (`search.worldbank.org/api/v2/wds`) | World Bank Access to Information Policy; mostly CC BY 3.0 IGO | 2026-12-08 10:16 UTC |

The World Bank revises the WDI several times a year, so a re-run may give slightly different values.

## Privacy
The data contains national aggregate statistics and public institutional abstracts only. No personal data, credentials or API keys are stored. Author names and full documents were not collected (data minimisation), and e-mail addresses and phone numbers were masked.

## Key results (test set 2019–2023)
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Baseline (median) | 31.2 | 20.1 | −0.03 |
| Gamma GLM | 18.3 | 9.8 | 0.65 |
| Extra Trees (tuned) | 13.6 | 6.2 | 0.80 |
| **Monotone gradient boosting (recommended)** | 14.9 | 7.3 | 0.77 |
