"""
Child Survival Decision Support - Streamlit prototype (DSC8203, B38638 & B40815)

Run from the repository root:
    streamlit run app/app.py

Stakeholder: Uganda Ministry of Health - Child Health Division.
Predicts the under-5 mortality rate (U5MR) for a country-year scenario with the recommended
model (monotone gradient boosting, 95% conformal interval), compares it with the SDG 3.2 target,
and recommends which levers to prioritise, citing World Bank documents from the text dataset.
"""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))          # the pickled models need statkit / models on the path

ACCESS = "B38638_B40815"
SDG_TARGET = 25.0
FEATURES = ["log_che_pc", "oop", "water", "sanit", "sba", "sba_reported", "dpt", "measles", "tfr", "year_index", "ssa"]
# Newer survey values for skilled birth attendance that are not yet in the WDI download.
# Offered as an option in the sidebar (off by default, so results match the report).
SBA_UPDATES = {
    "UGA": (86.0, 2022, "WHO African Region country profile 2024 (UDHS 2022)"),
}
LEVERS = {   # lever -> (column, step, label, text theme)
    "Immunisation (DPT & measles)": (("dpt", "measles"), 10, "+10 points DPT and measles coverage", "immunization"),
    "Skilled birth attendance":     (("sba",), 10, "+10 points births attended by skilled staff", "maternal_birth"),
    "Basic sanitation":             (("sanit",), 10, "+10 points basic sanitation", "water_sanitation"),
    "Basic drinking water":         (("water",), 10, "+10 points basic drinking water", "water_sanitation"),
    "Health spending per capita":   (("che_pc",), 0.20, "+20% health spending per capita", "health_financing"),
    "Financial protection (OOP)":   (("oop",), -10, "-10 points out-of-pocket share", "health_financing"),
    "Family planning (fertility)":  (("tfr",), -0.5, "-0.5 births per woman", "fertility"),
}


# ------------------------------------------------------------------ data & models
def load_assets(root: Path = ROOT):
    rec = joblib.load(root / "models" / f"{ACCESS}_recommended_model.pkl")
    stat = joblib.load(root / "models" / f"{ACCESS}_Stat_model.pkl")
    clean = pd.read_csv(root / "data" / f"{ACCESS}_clean.csv")
    docs_path = root / "data" / f"{ACCESS}_text_clustered.csv"
    docs = pd.read_csv(docs_path) if docs_path.exists() else pd.DataFrame()
    return rec, stat, clean, docs


def scenario_row(base: pd.Series, **changes) -> pd.DataFrame:
    """One-row frame with model features (raw + engineered) for a scenario."""
    r = base.copy()
    for k, v in changes.items():
        r[k] = v
    for c in ["water", "sanit", "sba", "dpt", "measles", "oop"]:
        r[c] = float(np.clip(r[c], 0, 100))
    r["che_pc"] = max(float(r["che_pc"]), 1.0)
    r["log_che_pc"] = np.log(r["che_pc"])
    r["immun_index"] = (r["dpt"] + r["measles"]) / 2
    r["wash_index"] = (r["water"] + r["sanit"]) / 2
    r["sba_reported"] = 1
    return pd.DataFrame([r])


def sba_last_measured(clean: pd.DataFrame, iso3: str):
    """Year and value of the last skilled-birth-attendance survey (before carry-forward)."""
    m = clean[(clean.iso3 == iso3) & (clean.sba_reported == 1)].sort_values("year")
    return (int(m.year.iloc[-1]), float(m.sba.iloc[-1])) if len(m) else (None, None)


def predict(rec, stat, row: pd.DataFrame):
    p, lo, hi = rec.predict_interval(row)
    return {"pred": float(p[0]), "lo": float(lo[0]), "hi": float(hi[0]), "glm": float(stat.predict(row)[0])}


def lever_effects(rec, stat, row: pd.DataFrame) -> pd.DataFrame:
    """Predicted change in U5MR for a realistic improvement in each lever, both models."""
    base_rec, base_glm = rec.predict(row)[0], stat.predict(row)[0]
    out = []
    for name, (cols, step, label, theme) in LEVERS.items():
        r = row.iloc[0]
        ch = {}
        for c in cols:
            ch[c] = r[c] * (1 + step) if c == "che_pc" else r[c] + step
        new = scenario_row(r, **ch)
        d_rec, d_glm = rec.predict(new)[0] - base_rec, stat.predict(new)[0] - base_glm
        headroom = all(r[c] < 99 for c in cols if c in ["dpt", "measles", "sba", "sanit", "water"])
        out.append({"lever": name, "change": label, "theme": theme,
                    "model (deaths/1,000)": d_rec, "GLM (deaths/1,000)": d_glm,
                    "average (deaths/1,000)": (d_rec + d_glm) / 2, "headroom": headroom})
    return pd.DataFrame(out).sort_values("average (deaths/1,000)").reset_index(drop=True)


THEME_PATTERNS = {
    "immunization": r"immuni|vaccin|measles|\bdpt\b|diphtheria",
    "maternal_birth": r"maternal|birth|deliver|antenatal|obstetric|midwi|newborn|neonatal",
    "water_sanitation": r"sanitation|water|hygiene|latrine|\bwash\b",
    "health_financing": r"financ|insurance|out-of-pocket|user fee|expenditure",
    "fertility": r"fertility|family planning|contracepti|reproductive|demograph",
}


def evidence(docs: pd.DataFrame, iso3: str, theme: str, n=3) -> pd.DataFrame:
    """Most relevant documents for a lever: the theme must be central (title hits count 3x),
    own country first, then other East African countries."""
    if docs.empty:
        return docs
    pat = THEME_PATTERNS[theme]
    d = docs.copy()
    d["score"] = 3 * d.title.str.lower().str.count(pat) + d.text.str.lower().str.count(pat)
    d = d[d.score >= 4]
    own = d[d.country_code_clean == iso3].sort_values(["score", "year"], ascending=False)
    if len(own) < n:
        ea = d[d.country_code_clean.isin(["UGA", "KEN", "TZA", "RWA", "BDI"]) & (d.country_code_clean != iso3)]
        own = pd.concat([own, ea.sort_values(["score", "year"], ascending=False)])
    if len(own) < n:   # last resort: strongest matches from any country
        rest = d[~d.index.isin(own.index)].sort_values(["score", "year"], ascending=False)
        own = pd.concat([own, rest])
    return own.head(n)[["year", "country_name", "title", "url"]]


# ------------------------------------------------------------------ UI
def main():
    import streamlit as st

    st.set_page_config(page_title="Child Survival Decision Support", page_icon="👶", layout="wide")
    rec, stat, clean, docs = st.cache_resource(load_assets)()

    st.title("Child Survival Decision Support")
    st.caption("Under-5 mortality (deaths per 1,000 live births) · Prototype for the Uganda Ministry of Health – "
               "Child Health Division · National-level evidence, not predictions for children, districts or facilities · "
               "Data: World Bank WDI (CC BY 4.0)")

    # ---------------- inputs
    countries = clean.drop_duplicates("iso3").set_index("iso3")["country"].sort_values()
    with st.sidebar:
        st.header("1. Choose a country")
        iso3 = st.selectbox("Country", countries.index, index=list(countries.index).index("UGA"),
                            format_func=lambda c: countries[c])
        latest = clean[clean.iso3 == iso3].sort_values("year").ffill().iloc[-1]
        st.caption(f"Starting values: latest available data ({int(latest.year)}).")
        sba_year, sba_val = sba_last_measured(clean, iso3)
        if sba_year is not None and sba_year < int(latest.year):
            st.info(f"Skilled birth attendance was last measured in **{sba_year}** ({sba_val:.1f}%); "
                    f"later years carry that value forward.")
        if iso3 in SBA_UPDATES:
            new_val, new_year, source = SBA_UPDATES[iso3]
            if st.checkbox(f"Use the {new_year} survey value for skilled birth attendance ({new_val:.0f}%)",
                           value=False, help=f"Source: {source}. Not yet in the World Bank data."):
                latest = latest.copy()
                latest["sba"] = new_val
        st.header("2. Set a scenario")
        year = st.slider("Year", 2019, 2030, 2023)
        che = st.number_input("Health spending per capita (US$)", 1.0, 15000.0, float(round(latest.che_pc, 1)), step=5.0)
        oop = st.slider("Out-of-pocket share of health spending (%)", 0.0, 90.0, float(round(latest.oop, 1)))
        dpt = st.slider("DPT immunisation (%)", 0.0, 100.0, float(latest.dpt))
        mea = st.slider("Measles immunisation (%)", 0.0, 100.0, float(latest.measles))
        sba = st.slider("Births attended by skilled staff (%)", 0.0, 100.0,
                        float(latest.sba if pd.notna(latest.sba) else 75.0))
        wat = st.slider("Basic drinking water (%)", 0.0, 100.0, float(round(latest.water, 1)))
        san = st.slider("Basic sanitation (%)", 0.0, 100.0, float(round(latest.sanit, 1)))
        tfr = st.slider("Fertility (births per woman)", 1.0, 8.0, float(round(latest.tfr, 2)), step=0.05)

    base = latest.copy()
    row = scenario_row(base, che_pc=che, oop=oop, dpt=dpt, measles=mea, sba=sba, water=wat, sanit=san,
                       tfr=tfr, year_index=year - 2000)
    now = scenario_row(base, year_index=year - 2000)
    res, res_now = predict(rec, stat, row), predict(rec, stat, now)

    # ---------------- prediction output
    st.subheader(f"Prediction: {countries[iso3]}, {year}")
    c1, c2, c3, c4 = st.columns(4)
    change = res["pred"] - res_now["pred"]
    if abs(change) < 0.05:     # nothing moved: no arrow
        c1.metric("Predicted U5MR (scenario)", f"{res['pred']:.1f}")
        c1.caption("Same as current inputs: move a slider to compare a scenario.")
    else:
        c1.metric("Predicted U5MR (scenario)", f"{res['pred']:.1f}",
                  f"{change:+.1f} vs current inputs", delta_color="inverse")
    c2.metric("95% prediction interval", f"{res['lo']:.0f} – {res['hi']:.0f}")
    obs = clean[(clean.iso3 == iso3)].sort_values("year").iloc[-1]
    c3.metric("SDG 3.2 target", f"{SDG_TARGET:.0f}",
              f"predicted gap {res['pred'] - SDG_TARGET:+.1f}", delta_color="inverse")
    c3.caption("Predicted gap: scenario prediction minus 25.")
    c4.metric(f"Observed U5MR ({int(obs.year)})", f"{obs.u5mr:.1f}",
              f"observed gap {obs.u5mr - SDG_TARGET:+.1f}", delta_color="inverse")
    c4.caption("Observed gap: latest observed value minus 25.")
    st.caption(f"Recommended model: monotone gradient boosting. Statistical model (Gamma GLM) for comparison: "
               f"{res['glm']:.1f}. Predictions are associations learned from 196 countries, 2000–2018, not causal effects.")

    if obs.u5mr < res_now["pred"]:
        st.info(f"{countries[iso3]}'s observed U5MR ({obs.u5mr:.1f}) is below what its measured inputs predict "
                f"({res_now['pred']:.1f}): it outperforms its investments, as all five East African countries do (Part B). "
                "Use the model for the *direction and size of changes* between scenarios rather than the absolute level.")
    hist = clean[clean.iso3 == iso3][["year", "u5mr"]].set_index("year").rename(columns={"u5mr": "Observed U5MR"})
    hist["SDG target"] = SDG_TARGET
    st.line_chart(hist)

    # ---------------- recommendation panel
    st.subheader("Recommendation panel")
    eff = lever_effects(rec, stat, row)
    top = eff[eff.headroom & (eff["average (deaths/1,000)"] < 0)].head(3)
    if res["pred"] > SDG_TARGET:
        st.warning(f"The scenario is **{res['pred'] - SDG_TARGET:.1f} deaths per 1,000 above** the SDG target. "
                   "Levers with the largest predicted reduction from a realistic improvement:")
    else:
        st.success("The scenario meets the SDG 3.2 target. Priority: protect coverage against shocks "
                   "(conflict, epidemics, budget cuts) and reduce inequalities within the country.")
    for i, (_, r) in enumerate(top.iterrows(), 1):
        with st.container(border=True):
            st.markdown(f"**{i}. {r['lever']}**: {r['change']} → about "
                        f"**{abs(r['average (deaths/1,000)']):.1f} fewer deaths per 1,000** "
                        f"(ML {r['model (deaths/1,000)']:+.1f}, GLM {r['GLM (deaths/1,000)']:+.1f})")
            ev = evidence(docs, iso3, r["theme"])
            for e in ev.itertuples():
                st.markdown(f"- 📄 [{e.title}]({e.url}) — {e.country_name}, {int(e.year)}")
    if oop > 30:
        st.info(f"Out-of-pocket share is {oop:.0f}%. Part B found that health spending protects children *less* "
                "where households pay more out of pocket: pair budget increases with fee removal or insurance.")
    with st.expander("All levers (predicted change in U5MR)"):
        st.dataframe(eff.drop(columns=["theme", "headroom"]).round(2), hide_index=True)
    with st.expander("About the model and its limits"):
        st.markdown("""
- **Data:** World Bank World Development Indicators, 196 countries, 2000–2023. Text evidence: World Bank Documents & Reports (CC BY 3.0 IGO).
- **Model:** gradient boosting on log(U5MR) with monotonic constraints (more coverage or spending never raises predicted mortality). Test 2019–2023: MAE 7.3, RMSE 14.9 deaths per 1,000; 95% intervals cover 94% of test cases.
- **Limits:** associations, not causes; national averages hide district inequalities; conflict and disasters are not modelled; data lag 1–2 years.
- **Monitoring:** retrain on each annual WDI release; alert if MAE rises >20% or interval coverage falls below 90%.
""")


if __name__ == "__main__":
    main()