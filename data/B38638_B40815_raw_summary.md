# Structured dataset summary - ../data/B38638_B40815_raw.csv
Collected: 2026-12-09T07:35:46+00:00 (UTC) | Source: World Bank, World Development Indicators (https://api.worldbank.org/v2)
Licence: CC BY 4.0 - cite "World Bank, World Development Indicators", with the access date.

## Volume and structure
- 5184 rows = 216 countries x 24 years (2000-2023)
- Unit of observation: country-year. Keys: Country Code (ISO3), Year
- Outcome: Under-five mortality rate (per 1,000 live births) (SH.DYN.MORT)
- 8 predictors: Population using at least basic drinking water services (%) (SH.H2O.BASW.ZS); DPT immunisation coverage (% of children ages 12–23 months) (SH.IMM.IDPT); Measles immunisation coverage (% of children ages 12–23 months) (SH.IMM.MEAS); Population using at least basic sanitation services (%) (SH.STA.BASS.ZS); Births attended by skilled health staff (% of total) (SH.STA.BRTC.ZS); Current health expenditure per capita (current US$) (SH.XPD.CHEX.PC.CD); Out-of-pocket expenditure (% of current health expenditure) (SH.XPD.OOPC.CH.ZS); Total fertility rate (births per woman) (SP.DYN.TFRT.IN)
- Countries by income group: {'High income': 85, 'Upper middle income': 59, 'Lower middle income': 47, 'Low income': 25}
- Removed: 44 aggregates (regions, income groups, World); CHI (no outcome or health data)

## Missing data (% of country-years)
Births attended by skilled health staff (% of total)               56.7
Current health expenditure per capita (current US$)                12.5
Out-of-pocket expenditure (% of current health expenditure)        12.4
Measles immunisation coverage (% of children ages 12–23 months)    11.0
DPT immunisation coverage (% of children ages 12–23 months)        11.0
Under-five mortality rate (per 1,000 live births)                   9.3
Population using at least basic sanitation services (%)             4.1
Population using at least basic drinking water services (%)         3.4
Total fertility rate (births per woman)                             0.0

## Data inconsistencies
- Skilled birth attendance is survey-based (gaps between survey years).
- Health expenditure is in current US$, so it is affected by inflation and exchange rates; consider a log transform.
- DPT and measles coverage are highly correlated (check multicollinearity).
- Small territories have little or no data for some indicators.

## Privacy
- Country-level aggregate statistics only; no personal or identifiable data. No de-identification needed.
- Data minimisation: only the 9 indicators needed for the research question were collected.
