"""
🎓 Talaba o'zlashtirishini bashorat qilish — Dekanat va kurator uchun web-dashboard.

Ishga tushirish (loyiha ildizidan):
    streamlit run app/dashboard.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import features as F  # noqa: E402
from src import model as M  # noqa: E402

st.set_page_config(page_title="Talaba o'zlashtirishi — erta ogohlantirish", page_icon="🎓", layout="wide")

# --- Ranglar (dataviz qoidalari: holat ranglari faqat xavf darajasi uchun, doim matn bilan) ---
RISK_COLORS = {"Past": "#0aac23", "O'rta": "#fbb315", "Yuqori": "#dc3c3d"}
RISK_ICON = {"Past": "🟢", "O'rta": "🟡", "Yuqori": "🔴"}
CLASS_COLORS = {"Bitirgan": "#257de0", "Tashlab ketgan": "#f47230", "O'qishni davom ettirmoqda": "#00b894"}
GRADE_COLORS = {"Qoniqarsiz (2)": "#84b9f3", "Qoniqarli (3)": "#338ced", "Yaxshi (4)": "#1b64be", "A'lo (5)": "#0e3d7e"}
UP, DOWN = "#dc3c3d", "#257de0"   # xavfni oshiradi / kamaytiradi
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), font=dict(size=13),
                      plot_bgcolor="white", paper_bgcolor="white", legend_title_text="",
                      hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(gridcolor="#eeeeee", zerolinecolor="#cccccc")
    fig.update_yaxes(gridcolor="#eeeeee", zerolinecolor="#cccccc")
    return fig


# ---------------------------------------------------------------------------
# Yuklash (keshlanadi)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Modellar tayyorlanmoqda… (birinchi ochilishda ~1 daqiqa)")
def load_models():
    """Saqlangan modellarni ochadi. Fayl yo'q bo'lsa yoki boshqa scikit-learn versiyasida saqlangan bo'lsa
    (masalan, bulutga joylanganda), modellarni xotirada qaytadan o'qitadi."""
    import warnings
    from sklearn.exceptions import InconsistentVersionWarning
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            stage_models = {s: joblib.load(C.MODELS / f"uci_{s}.joblib") for s in C.STAGES}
            return stage_models, joblib.load(C.MODELS / "habits.joblib")
    except Exception:
        from src import train as T
        return T.fit_models()


@st.cache_data
def load_metrics():
    return json.loads((C.REPORTS / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def load_demo():
    return F.add_derived(pd.read_csv(C.ROOT / "data" / "demo_kurs.csv"))


models, habits_model = load_models()
if models is None:
    st.error("Modellar topilmadi. Avval loyiha ildizida `python -m src.train` buyrug'ini bajaring.")
    st.stop()
metrics = load_metrics()

# ---------------------------------------------------------------------------
# Yon panel
# ---------------------------------------------------------------------------
st.sidebar.title("🎓 Erta ogohlantirish")
st.sidebar.caption("Talaba o'zlashtirishini bashorat qilish · Dekanat va kurator uchun")
PAGES = ["📊 Umumiy ko'rinish", "📋 Xavf ro'yxati", "👤 Talaba kartasi", "📤 Ommaviy bashorat (CSV)",
         "🧑‍🏫 Kurator: odatlar simulyatori", "🔬 Model sifati va tahlil"]
# ?bolim=1..6 — kerakli bo'limni havola orqali to'g'ridan-to'g'ri ochish
try:
    _start = min(max(int(st.query_params.get("bolim", 1)) - 1, 0), len(PAGES) - 1)
except ValueError:
    _start = 0
page = st.sidebar.radio("Bo'lim", PAGES, index=_start, label_visibility="collapsed")

st.sidebar.divider()
stage_names = {s: v["nomi"] for s, v in C.STAGES.items()}
stage = st.sidebar.selectbox("Bashorat bosqichi", list(C.STAGES), index=2, format_func=stage_names.get,
                             help="Dekanat qaysi paytda bashorat qilyapti? Qancha erta bo'lsa — shuncha kam aniq, "
                                  "lekin aralashish uchun vaqt ko'p.")
st.sidebar.caption(C.STAGES[stage]["izoh"])
with st.sidebar.expander("⚙️ Xavf chegaralari"):
    lo = st.slider("O'rta xavf boshlanishi", 0.05, 0.60, 0.25, 0.05)
    hi = st.slider("Yuqori xavf boshlanishi", lo + 0.05, 0.95, max(0.50, lo + 0.05), 0.05)
thresholds = (lo, hi)
sm: M.StageModel = models[stage]
sm_metrics = metrics["bosqichlar"][stage]

# Ma'lumot manbai: demo kurs yoki foydalanuvchi yuklagan CSV
if "uploaded" in st.session_state and st.session_state.get("use_uploaded"):
    cohort = st.session_state["uploaded"]
    source_label = f"Yuklangan fayl ({len(cohort)} talaba)"
else:
    cohort = load_demo()
    source_label = f"Demo kurs: model ko'rmagan {len(cohort)} talaba (UCI test to'plami)"
st.sidebar.divider()
st.sidebar.caption(f"📁 {source_label}")
if "uploaded" in st.session_state:
    st.sidebar.toggle("Yuklangan fayldan foydalanish", key="use_uploaded")


@st.cache_data(show_spinner=False)
def predict_cohort(df: pd.DataFrame, stage: str, thresholds: tuple) -> pd.DataFrame:
    res = models[stage].predict(df, thresholds)
    return pd.concat([df, res], axis=1)


pred = predict_cohort(cohort, stage, thresholds)
has_truth = "holat" in pred.columns


def pct(x):
    if x >= 0.995:
        return ">99%"
    if 0 < x < 0.005:
        return "<1%"
    return f"{100 * x:.0f}%"


# ---------------------------------------------------------------------------
# 1. Umumiy ko'rinish
# ---------------------------------------------------------------------------
if page == PAGES[0]:
    st.title("📊 Umumiy ko'rinish")
    st.caption(f"Bosqich: **{stage_names[stage]}** · {source_label}")

    n = len(pred)
    cnt = pred["xavf_darajasi"].value_counts().reindex(M.RISK_LEVELS, fill_value=0)
    k = st.columns(5)
    k[0].metric("Talabalar", f"{n}")
    n_yuq, n_orta = int(cnt["Yuqori"]), int(cnt["O'rta"])
    k[1].metric(f"🔴 Yuqori xavf · {pct(n_yuq / n)}", f"{n_yuq}")
    k[2].metric(f"🟡 O'rta xavf · {pct(n_orta / n)}", f"{n_orta}")
    k[3].metric("Kutilayotgan tashlab ketishlar", f"≈ {pred['xavf_ehtimoli'].sum():.0f}",
                help="Barcha talabalar xavf ehtimollarining yig'indisi (model kalibrlangan).")
    k[4].metric("Model aniqligi (ROC-AUC)", f"{sm_metrics['test']['dropout_auc']:.2f}",
                help="Tashlab ketadigan va ketmaydigan talabani to'g'ri tartiblash ehtimoli (test to'plamida).")

    c1, c2 = st.columns([1, 1.4])
    with c1:
        d = cnt.reset_index()
        d.columns = ["Xavf darajasi", "Talabalar"]
        fig = px.bar(d, x="Xavf darajasi", y="Talabalar", color="Xavf darajasi", text="Talabalar",
                     color_discrete_map=RISK_COLORS, title="Xavf darajalari bo'yicha taqsimot")
        fig.update_traces(textposition="outside", marker_line_width=0, width=0.6)
        st.plotly_chart(style(fig).update_layout(showlegend=False), config=PLOT_CFG)
    with c2:
        g = (pred.groupby("yonalish")
             .agg(talabalar=("talaba_id", "size"), yuqori=("xavf_darajasi", lambda s: (s == "Yuqori").mean()),
                  ortacha_xavf=("xavf_ehtimoli", "mean"))
             .query("talabalar >= 5").sort_values("ortacha_xavf"))
        fig = px.bar(g.reset_index(), y="yonalish", x="ortacha_xavf", orientation="h",
                     hover_data={"talabalar": True, "yuqori": ":.0%", "ortacha_xavf": ":.0%"},
                     title="Yo'nalishlar bo'yicha o'rtacha xavf (≥5 talaba)",
                     labels={"yonalish": "", "ortacha_xavf": "O'rtacha xavf ehtimoli", "yuqori": "Yuqori xavf ulushi"})
        fig.update_traces(marker_color="#257de0")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style(fig, 420), config=PLOT_CFG)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.histogram(pred, x="xavf_ehtimoli", nbins=20, color="xavf_darajasi",
                           color_discrete_map=RISK_COLORS, category_orders={"xavf_darajasi": M.RISK_LEVELS},
                           title="Xavf ehtimoli taqsimoti", labels={"xavf_ehtimoli": "P(tashlab ketish)",
                                                                  "xavf_darajasi": "Daraja"})
        fig.update_traces(marker_line_color="white", marker_line_width=1)
        fig.update_layout(bargap=0.05, yaxis_title="Talabalar")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style(fig), config=PLOT_CFG)
    with c4:
        imp = pd.DataFrame(sm_metrics["muhimlik_test"]).head(10).iloc[::-1]
        fig = px.bar(imp, x="muhimlik", y="nomi", orientation="h", title="Bashoratga eng ko'p ta'sir qiluvchi omillar",
                     labels={"muhimlik": "Permutatsion muhimlik (log-loss o'sishi)", "nomi": ""})
        fig.update_traces(marker_color="#257de0")
        st.plotly_chart(style(fig), config=PLOT_CFG)

    if has_truth:
        st.subheader("✅ Bashorat haqiqat bilan qanchalik mos? (demo kursda haqiqiy natija ma'lum)")
        t = (pred.assign(tashladi=pred["holat"] == C.RISK_CLASS)
             .groupby("xavf_darajasi")["tashladi"].agg(["size", "mean", "sum"])
             .reindex(M.RISK_LEVELS))
        t.columns = ["Talabalar", "Haqiqatan tashlaganlar ulushi", "Tashlaganlar soni"]
        t["Barcha tashlaganlardan ulushi"] = t["Tashlaganlar soni"] / t["Tashlaganlar soni"].sum()
        st.dataframe(t.style.format({"Haqiqatan tashlaganlar ulushi": "{:.0%}", "Barcha tashlaganlardan ulushi": "{:.0%}"}),
                     width="stretch")
        y = t.loc["Yuqori"]
        st.info(f"**Xulosa:** model 🔴 yuqori xavf deb belgilagan {int(y['Talabalar'])} talabaning "
                f"**{pct(y['Haqiqatan tashlaganlar ulushi'])}** i haqiqatan o'qishni tashlagan. Bu guruh barcha "
                f"tashlab ketganlarning **{pct(y['Barcha tashlaganlardan ulushi'])}** ini qamrab oladi — dekanat "
                f"cheklangan resursni aynan shu talabalarga yo'naltirishi mumkin.")

# ---------------------------------------------------------------------------
# 2. Xavf ro'yxati
# ---------------------------------------------------------------------------
elif page == PAGES[1]:
    st.title("📋 Xavf ro'yxati")
    st.caption(f"Bosqich: **{stage_names[stage]}** · talabalar xavf ehtimoli bo'yicha saralangan")
    f1, f2, f3, f4 = st.columns([2, 1.5, 1, 1])
    yon = f1.multiselect("Yo'nalish", sorted(pred["yonalish"].unique()))
    lvl = f2.multiselect("Xavf darajasi", M.RISK_LEVELS, default=["Yuqori", "O'rta"])
    qarz = f3.checkbox("Faqat kontrakt qarzdorlari")
    qidir = f4.text_input("ID bo'yicha qidirish")
    v = pred.copy()
    if yon:
        v = v[v["yonalish"].isin(yon)]
    if lvl:
        v = v[v["xavf_darajasi"].isin(lvl)]
    if qarz:
        v = v[(v["kontrakt_tolangan"] == 0) | (v["qarzdor"] == 1)]
    if qidir:
        v = v[v["talaba_id"].astype(str).str.contains(qidir, case=False)]
    v = v.sort_values("xavf_ehtimoli", ascending=False)
    v["daraja"] = v["xavf_darajasi"].map(lambda s: f"{RISK_ICON[s]} {s}")
    v["kontrakt"] = np.where(v["kontrakt_tolangan"] == 1, "to'langan", "qarzdor")
    show_v = v.copy()
    for c in ["s1_ozlashtirish_ulushi", "s2_ozlashtirish_ulushi", "xavf_ehtimoli"]:
        show_v[c] = 100 * show_v[c]
    cols = ["talaba_id", "yonalish", "yosh", "kontrakt", "s1_ozlashtirish_ulushi", "s2_ozlashtirish_ulushi",
            "s2_ortacha_baho", "xavf_ehtimoli", "daraja", "kutilgan_holat"] + (["holat"] if has_truth else [])
    st.write(f"**{len(v)}** ta talaba")
    st.dataframe(
        show_v[cols], hide_index=True, width="stretch", height=520,
        column_config={
            "talaba_id": "ID", "yonalish": "Yo'nalish", "yosh": "Yosh", "kontrakt": "Kontrakt",
            "s1_ozlashtirish_ulushi": st.column_config.NumberColumn("1-sem o'zlasht.", format="%.0f%%"),
            "s2_ozlashtirish_ulushi": st.column_config.NumberColumn("2-sem o'zlasht.", format="%.0f%%"),
            "s2_ortacha_baho": st.column_config.NumberColumn("2-sem o'rt. baho", format="%.0f"),
            "xavf_ehtimoli": st.column_config.ProgressColumn("Xavf ehtimoli", min_value=0, max_value=100, format="%.0f%%"),
            "daraja": "Daraja", "kutilgan_holat": "Kutilgan holat", "holat": "Haqiqiy holat (demo)",
        })
    out = v[cols].drop(columns=["daraja"]).assign(xavf_darajasi=v["xavf_darajasi"])
    b1, b2 = st.columns(2)
    b1.download_button("⬇️ CSV yuklab olish", out.to_csv(index=False).encode("utf-8-sig"),
                       "xavf_royxati.csv", "text/csv")
    buf = io.BytesIO()
    out.to_excel(buf, index=False, sheet_name="Xavf ro'yxati")
    b2.download_button("⬇️ Excel yuklab olish", buf.getvalue(), "xavf_royxati.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ---------------------------------------------------------------------------
# 3. Talaba kartasi
# ---------------------------------------------------------------------------
elif page == PAGES[2]:
    st.title("👤 Talaba kartasi")
    mode = st.radio("Talaba", ["Ro'yxatdan tanlash", "Ma'lumotlarni qo'lda kiritish"], horizontal=True)

    if mode == "Ro'yxatdan tanlash":
        order = pred.sort_values("xavf_ehtimoli", ascending=False)
        labels = {i: f"{i} — {RISK_ICON[d]} {pct(p)} · {y}" for i, d, p, y in
                  zip(order["talaba_id"], order["xavf_darajasi"], order["xavf_ehtimoli"], order["yonalish"])}
        sid = st.selectbox("Talaba ID (xavf bo'yicha saralangan)", list(labels), format_func=labels.get)
        row = cohort[cohort["talaba_id"] == sid].head(1).reset_index(drop=True)
    else:
        ref = sm.reference
        with st.form("talaba_forma"):
            st.markdown("**Qabul va shaxsiy ma'lumotlar**")
            a = st.columns(4)
            yonalish = a[0].selectbox("Yo'nalish", list(C.COURSE_UZ.values()), index=list(C.COURSE_UZ.values()).index("Menejment"))
            qabul = a[1].selectbox("Qabul turi", C.ADMISSION_GROUPS[:-1])
            yosh = a[2].number_input("Yosh (qabulda)", 16, 70, 20)
            kirish = a[3].number_input("Kirish bali (0–200)", 0.0, 200.0, 125.0, 0.5)
            b = st.columns(4)
            oldingi = b[0].number_input("Oldingi ta'lim bali (0–200)", 0.0, 200.0, 130.0, 0.5)
            tanlov = b[1].number_input("Tanlov tartibi (0–9)", 0, 9, 1)
            ona = b[2].selectbox("Onasining ta'limi", C.PARENT_EDU_LEVELS)
            ota = b[3].selectbox("Otasining ta'limi", C.PARENT_EDU_LEVELS)
            c = st.columns(4)
            kontrakt = c[0].checkbox("Kontrakt o'z vaqtida to'langan", True)
            qarzdor = c[1].checkbox("Moliyaviy qarzdor", False)
            stip = c[2].checkbox("Stipendiya oladi", False)
            kunduzgi = c[3].checkbox("Kunduzgi ta'lim", True)
            d = st.columns(4)
            hudud = d[0].checkbox("Boshqa hududdan", False)
            xorijiy = d[1].checkbox("Xorijiy talaba", False)
            maxsus = d[2].checkbox("Maxsus ta'lim ehtiyoji", False)
            oilada = d[3].checkbox("Oilali (yolg'iz emas)", False)
            sem = {}
            n_sem = {"qabul": 0, "semestr1": 1, "semestr2": 2}[stage]
            for s in (1, 2):
                if s > n_sem:
                    sem.update({f"s{s}_{k}": 0 for k in C.SEM_RAW})
                    continue
                st.markdown(f"**{s}-semestr natijalari**")
                e = st.columns(6)
                sem[f"s{s}_fanlar"] = e[0].number_input("Yozilgan fanlar", 0, 30, 6, key=f"f{s}")
                sem[f"s{s}_topshirilgan"] = e[1].number_input("O'zlashtirilgan", 0, 30, 4, key=f"t{s}")
                sem[f"s{s}_imtihonlar"] = e[2].number_input("Urinishlar", 0, 50, 8, key=f"i{s}")
                sem[f"s{s}_ortacha_baho"] = e[3].number_input("O'rtacha baho (0–100)", 0.0, 100.0, 60.0, 0.5, key=f"b{s}")
                sem[f"s{s}_baholanmagan"] = e[4].number_input("Baholanmagan", 0, 30, 0, key=f"n{s}")
                sem[f"s{s}_qayta_hisoblangan"] = e[5].number_input("Qayta hisoblangan", 0, 30, 0, key=f"q{s}")
            ok = st.form_submit_button("🔮 Bashorat qilish", type="primary")
        if sem.get("s1_topshirilgan", 0) > sem.get("s1_fanlar", 0) or sem.get("s2_topshirilgan", 0) > sem.get("s2_fanlar", 0):
            st.warning("O'zlashtirilgan fanlar soni yozilgan fanlardan ko'p bo'lishi mumkin emas.")
            st.stop()
        row = pd.DataFrame([{
            "talaba_id": "Yangi", "yonalish": yonalish, "qabul_guruhi": qabul, "ona_talim_darajasi": ona,
            "ota_talim_darajasi": ota, "yosh": yosh, "kirish_bali": kirish, "oldingi_talim_bali": oldingi,
            "tanlov_tartibi": tanlov, "kunduzgi": int(kunduzgi), "boshqa_hududdan": int(hudud),
            "maxsus_ehtiyoj": int(maxsus), "qarzdor": int(qarzdor), "kontrakt_tolangan": int(kontrakt),
            "stipendiya": int(stip), "xorijiy": int(xorijiy), "oilada": int(oilada), **sem}])
        row = F.add_derived(row)

    res = sm.predict(row, thresholds).iloc[0]
    r = row.iloc[0]
    lvl = res["xavf_darajasi"]
    st.divider()
    h1, h2, h3 = st.columns([1.1, 1.3, 1.6])
    with h1:
        fig = go.Figure(go.Indicator(
            mode="gauge", value=100 * res["xavf_ehtimoli"],
            title={"text": f"Tashlab ketish xavfi<br><span style='font-size:0.9em'>{RISK_ICON[lvl]} {lvl}</span>"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#444444", "thickness": 0.3},
                   "steps": [{"range": [0, 100 * lo], "color": "#d9f2dd"},
                             {"range": [100 * lo, 100 * hi], "color": "#fdefc8"},
                             {"range": [100 * hi, 100], "color": "#f7d4d4"}]}))
        fig.add_annotation(x=0.5, y=0.08, text=pct(res["xavf_ehtimoli"]), showarrow=False, font=dict(size=40))
        st.plotly_chart(style(fig, 280), config=PLOT_CFG)
    with h2:
        pr = pd.DataFrame({"Holat": sm.classes, "Ehtimol": [res[f"p_{c}"] for c in sm.classes]})
        fig = px.bar(pr, x="Ehtimol", y="Holat", orientation="h", color="Holat", text="Ehtimol",
                     color_discrete_map=CLASS_COLORS, title="Kurs oxiridagi holat ehtimollari")
        fig.update_traces(texttemplate="%{x:.0%}", textposition="auto", marker_line_width=0, cliponaxis=False)
        fig.update_xaxes(tickformat=".0%", range=[0, 1.05])
        st.plotly_chart(style(fig, 280).update_layout(showlegend=False, yaxis_title=""), config=PLOT_CFG)
        st.markdown(f"**Kutilgan holat:** {res['kutilgan_holat']}")
        if "holat" in r and isinstance(r.get("holat"), str):
            st.caption(f"Haqiqiy holat (demo): {r['holat']}")
    with h3:
        st.markdown("**📝 Kurator va dekanat uchun tavsiyalar**")
        for tip in M.recommendations(r, stage):
            st.markdown(f"- {tip}")

    st.subheader("🔍 Nima uchun? — omillar ta'siri")
    p_cf = M.counterfactual_actionable(sm, row)
    q1, q2 = st.columns(2)
    q1.metric("Hozirgi xavf", pct(res["xavf_ehtimoli"]))
    q2.metric("Agar akademik va moliyaviy ko'rsatkichlar odatiy bo'lsa", pct(p_cf),
              f"{100 * (p_cf - res['xavf_ehtimoli']):+.0f} foiz punkt", delta_color="inverse",
              help="Semestr natijalari, kontrakt/qarzdorlik va stipendiya birdaniga odatiy talabanikiga "
                   "almashtirilgandagi xavf — aralashuvning umumiy salohiyati.")
    ex = M.explain(sm, row)
    ex["yo'nalish"] = np.where(ex["tasir"] > 0, "Xavfni oshiradi", "Xavfni kamaytiradi")
    ex["nom"] = ex["guruh"] + np.where(ex["ozgartirsa_boladi"], " ✱", "")
    fig = px.bar(ex.iloc[::-1], x="tasir", y="nom", orientation="h", color="yo'nalish",
                 color_discrete_map={"Xavfni oshiradi": UP, "Xavfni kamaytiradi": DOWN},
                 hover_data={"agar_odatiy": ":.0%", "tasir": ":+.1%", "nom": False},
                 labels={"tasir": "Xavfga ta'siri (foiz punkt)", "nom": "", "agar_odatiy": "Odatiy bo'lsa xavf"})
    fig.update_xaxes(tickformat="+.1%" if ex["tasir"].abs().max() < 0.05 else "+.0%")
    st.plotly_chart(style(fig, 380), config=PLOT_CFG)
    if res["xavf_ehtimoli"] >= 0.95 or res["xavf_ehtimoli"] <= 0.05:
        st.info("Xavf juda chekka qiymatda — bitta omilni o'zgartirish ehtimolni deyarli siljitmaydi (to'yinish). "
                "Shuning uchun yuqoridagi **birgalikdagi** ko'rsatkichga qarang.")
    st.caption("Har bir omil guruhi odatiy talabaning qiymatiga almashtirilganda xavf qanchaga o'zgarishi. "
               "✱ — dekanat/kurator ta'sir qila oladigan omillar. Bu bog'liqlik, sabab-oqibat emas.")
    with st.expander("Talabaning to'liq ma'lumotlari"):
        show = {C.FEATURE_LABELS.get(k, k): r[k] for k in sm.features if k in r}
        st.dataframe(pd.Series(show, name="Qiymat").astype(str), width="stretch")

# ---------------------------------------------------------------------------
# 4. Ommaviy bashorat
# ---------------------------------------------------------------------------
elif page == PAGES[3]:
    st.title("📤 Ommaviy bashorat (CSV)")
    st.markdown("Butun guruh yoki kurs bo'yicha CSV yuklang — har bir talaba uchun xavf ehtimoli, darajasi va "
                "kutilgan holat hisoblanadi. Fayl **andoza** bilan bir xil ustunlarga ega bo'lishi kerak.")
    andoza = (C.ROOT / "data" / "andoza_talabalar.csv").read_bytes()
    st.download_button("⬇️ CSV andozasini yuklab olish", andoza, "andoza_talabalar.csv", "text/csv")
    with st.expander("Ustunlar ta'rifi"):
        desc = [{"ustun": c, "ma'nosi": C.FEATURE_LABELS.get(c, {"talaba_id": "Talaba ID"}.get(c, c))} for c in F.FRIENDLY_COLS]
        desc += [{"ustun": "—", "ma'nosi": "Ikkilik ustunlar: 1 = ha, 0 = yo'q. Hali o'tmagan semestr ustunlariga 0 yozing."},
                 {"ustun": "yonalish", "ma'nosi": "Ruxsat etilgan qiymatlar: " + ", ".join(C.COURSE_UZ.values())},
                 {"ustun": "qabul_guruhi", "ma'nosi": ", ".join(C.ADMISSION_GROUPS)},
                 {"ustun": "ona/ota_talim_darajasi", "ma'nosi": ", ".join(C.PARENT_EDU_LEVELS)}]
        st.dataframe(pd.DataFrame(desc), hide_index=True, width="stretch")
    up = st.file_uploader("CSV fayl", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up, encoding="utf-8-sig")
        except Exception as e:  # noqa: BLE001
            st.error(f"Faylni o'qib bo'lmadi: {e}")
            st.stop()
        errs = F.validate_friendly(raw)
        if errs:
            for e in errs:
                st.error(e)
            st.stop()
        df_up = F.add_derived(raw)
        st.session_state["uploaded"] = df_up
        res = predict_cohort(df_up, stage, thresholds)
        st.success(f"{len(res)} ta talaba uchun bashorat tayyor ({stage_names[stage]}). Yon paneldagi "
                   "\"Yuklangan fayldan foydalanish\" tugmasi bilan boshqa bo'limlarni ham shu faylda ko'rishingiz mumkin.")
        cnt = res["xavf_darajasi"].value_counts().reindex(M.RISK_LEVELS, fill_value=0)
        k = st.columns(3)
        for i, L in enumerate(M.RISK_LEVELS):
            k[i].metric(f"{RISK_ICON[L]} {L} xavf", int(cnt[L]))
        out = res[["talaba_id", "yonalish", "xavf_ehtimoli", "xavf_darajasi", "kutilgan_holat"]
                  + [f"p_{c}" for c in sm.classes]].sort_values("xavf_ehtimoli", ascending=False)
        st.dataframe(out.assign(xavf_ehtimoli=100 * out["xavf_ehtimoli"]), hide_index=True, width="stretch",
                     column_config={"xavf_ehtimoli": st.column_config.ProgressColumn("Xavf", min_value=0, max_value=100, format="%.0f%%")}
                     | {f"p_{c}": st.column_config.NumberColumn(f"P({c})", format="%.2f") for c in sm.classes})
        st.download_button("⬇️ Natijani yuklab olish", out.to_csv(index=False).encode("utf-8-sig"), "bashorat.csv", "text/csv")

# ---------------------------------------------------------------------------
# 5. Kurator: odatlar simulyatori
# ---------------------------------------------------------------------------
elif page == PAGES[4]:
    hm: M.HabitsModel = habits_model
    hmet = metrics["odatlar"]
    st.title("🧑‍🏫 Kurator: odatlar simulyatori")
    st.markdown("Talabaning **kundalik odatlari** bo'yicha imtihon bahosi toifasini bashorat qiladi va "
                "**qaysi odatni o'zgartirish eng katta foyda berishini** ko'rsatadi. Model "
                f"`student_habits_performance.csv` (1000 talaba, TIU Data Analysis kursi) asosida o'qitilgan; "
                f"test macro-F1 = {hmet['macro_f1']:.2f}, ball xatosi ±{hmet['ball_mae']:.1f}.")
    st.caption("⚠️ Bu ma'lumot o'quv maqsadida tayyorlangan (sintetik) to'plam: munosabatlar ataylab sodda va kuchli. "
               "Natijani suhbat uchun yo'l-yo'riq sifatida ishlating, qat'iy hukm sifatida emas.")
    med = hmet["medianlar"]
    l, rr = st.columns([1, 1.5])
    with l:
        st.markdown("**Talabaning odatlari** (standart qiymatlar — xavf ostidagi odatiy talaba)")
        v = {
            "oqish_soati": st.slider("Kunlik mustaqil o'qish (soat)", 0.0, 8.5, 2.0, 0.1),
            "ijtimoiy_tarmoq": st.slider("Ijtimoiy tarmoq (soat/kun)", 0.0, 7.5, 3.5, 0.1),
            "netflix": st.slider("Serial/kino (soat/kun)", 0.0, 5.5, 2.5, 0.1),
            "davomat": st.slider("Davomat (%)", 50.0, 100.0, 80.0, 1.0),
            "uyqu": st.slider("Uyqu (soat/kun)", 3.0, 10.0, 5.5, 0.1),
            "sport": st.slider("Sport (marta/hafta)", 0, 6, 1),
            "ruhiy_holat": st.slider("Ruhiy holat (1–10)", 1, 10, 4),
            "yosh": st.slider("Yosh", 17, 24, 20),
        }
        c1, c2 = st.columns(2)
        v["ish"] = int(c1.checkbox("Yarim stavka ishlaydi"))
        v["togarak"] = int(c2.checkbox("To'garakda qatnashadi"))
        v["ovqat"] = float(C.ORD_LEVELS["ovqat"].index(st.select_slider("Ovqatlanish", C.ORD_LEVELS["ovqat"], "Fair", format_func=C.ORD_UZ.get)))
        v["internet"] = float(C.ORD_LEVELS["internet"].index(st.select_slider("Internet sifati", C.ORD_LEVELS["internet"], "Average", format_func=C.ORD_UZ.get)))
        v["ota_ona_talimi"] = float(C.ORD_LEVELS["ota_ona_talimi"].index(st.select_slider("Ota-ona ta'limi", C.ORD_LEVELS["ota_ona_talimi"], "High School", format_func=C.ORD_UZ.get)))
    x = pd.DataFrame([v])[F.HABITS_FEATURES]
    p = hm.predict(x).iloc[0]
    with rr:
        a, b, c = st.columns([1, 1.3, 1])
        a.metric("Taxminiy ball", f"{p['taxminiy_ball']:.0f} / 100")
        # "Qoniqarsiz (2)" -> qiymat "2", toifa nomi esa izohda (ustun tor bo'lsa ham qisqarmaydi)
        _nom, _, _raqam = str(p["kutilgan_baho"]).rpartition(" (")
        b.metric("Kutilgan baho", _raqam.rstrip(")") or p["kutilgan_baho"], delta=_nom or None, delta_color="off",
                 delta_arrow="off")
        c.metric("Qoniqarsiz olish xavfi", pct(p["xavf_ehtimoli"]))
        pr = pd.DataFrame({"Baho": C.GRADE_ORDER, "Ehtimol": [p[f"p_{g}"] for g in C.GRADE_ORDER]})
        fig = px.bar(pr, x="Baho", y="Ehtimol", color="Baho", color_discrete_map=GRADE_COLORS, text="Ehtimol",
                     title="Baho toifalari ehtimoli (86/71/55 chegaralari)")
        fig.update_traces(texttemplate="%{y:.0%}", textposition="outside", marker_line_width=0, width=0.6)
        fig.update_yaxes(tickformat=".0%", range=[0, 1.1])
        st.plotly_chart(style(fig, 300).update_layout(showlegend=False, xaxis_title=""), config=PLOT_CFG)

        # Realistik o'zgarishlar va ularning foydasi
        changes = {
            "O'qishni +1 soatga oshirish": ("oqish_soati", min(v["oqish_soati"] + 1, 8.5)),
            "Ijtimoiy tarmoqni −1 soatga kamaytirish": ("ijtimoiy_tarmoq", max(v["ijtimoiy_tarmoq"] - 1, 0)),
            "Serial/kinoni −1 soatga kamaytirish": ("netflix", max(v["netflix"] - 1, 0)),
            "Uyquni 7.5 soatgacha yetkazish": ("uyqu", max(v["uyqu"], 7.5)),
            "Davomatni +10% oshirish": ("davomat", min(v["davomat"] + 10, 100)),
            "Haftada +2 marta sport": ("sport", min(v["sport"] + 2, 6)),
            "Ruhiy holatni +2 ga yaxshilash (psixolog)": ("ruhiy_holat", min(v["ruhiy_holat"] + 2, 10)),
        }
        rows = []
        for name, (col, new) in changes.items():
            if new == v[col]:
                continue
            x2 = x.copy()
            x2[col] = new
            p2 = hm.predict(x2).iloc[0]
            rows.append({"O'zgarish": name, "Ball o'sishi": p2["taxminiy_ball"] - p["taxminiy_ball"],
                         "Yangi xavf": p2["xavf_ehtimoli"]})
        if rows:
            ch = pd.DataFrame(rows).sort_values("Ball o'sishi")
            fig = px.bar(ch, x="Ball o'sishi", y="O'zgarish", orientation="h", text="Ball o'sishi",
                         hover_data={"Yangi xavf": ":.0%"}, title="Qaysi o'zgarish eng ko'p foyda beradi?")
            fig.update_traces(marker_color="#257de0", texttemplate="%{x:+.1f}", textposition="outside")
            fig.update_layout(yaxis_title="", xaxis_title="Taxminiy ball o'zgarishi")
            st.plotly_chart(style(fig, 330), config=PLOT_CFG)
            best = ch.iloc[-1]
            nom, osish = best["O'zgarish"], best["Ball o'sishi"]
            st.success(f"💡 Suhbatda boshlash uchun eng samarali qadam: **{nom}** "
                       f"(≈ {osish:+.1f} ball, qoniqarsiz xavfi → {pct(best['Yangi xavf'])}).")

# ---------------------------------------------------------------------------
# 6. Model sifati
# ---------------------------------------------------------------------------
else:
    st.title("🔬 Model sifati va tahlil")
    st.caption("Barcha ko'rsatkichlar model o'qitishda ko'rmagan test to'plamida (885 talaba) yoki 5-fold "
               "kross-validatsiyada hisoblangan.")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["⏱️ Erta ogohlantirish", "⚖️ Modellar solishtiruvi",
                                            "🎯 Xatolar va kalibrovka", "🧭 Adolatlilik", "ℹ️ Ma'lumot va cheklovlar"])
    with tab1:
        rows = [{"Bosqich": metrics["bosqichlar"][s]["nomi"], "Belgilar": metrics["bosqichlar"][s]["belgilar_soni"],
                 "Macro-F1": metrics["bosqichlar"][s]["test"]["macro_f1"],
                 "ROC-AUC (3 sinf)": metrics["bosqichlar"][s]["test"]["roc_auc_ovr"],
                 "Tashlashni aniqlash AUC": metrics["bosqichlar"][s]["test"]["dropout_auc"],
                 "Log-loss": metrics["bosqichlar"][s]["test"]["log_loss"]} for s in C.STAGES]
        tdf = pd.DataFrame(rows)
        st.dataframe(tdf.style.format({c: "{:.3f}" for c in tdf.columns[2:]}), hide_index=True, width="stretch")
        long = tdf.melt(id_vars="Bosqich", value_vars=["Macro-F1", "Tashlashni aniqlash AUC"], var_name="Ko'rsatkich")
        fig = px.line(long, x="Bosqich", y="value", color="Ko'rsatkich", markers=True,
                      color_discrete_sequence=["#257de0", "#f47230"], title="Qancha kech — shuncha aniq",
                      labels={"value": "Qiymat", "Bosqich": ""})
        fig.update_traces(line_width=2, marker_size=9)
        st.plotly_chart(style(fig), config=PLOT_CFG)
        st.markdown("**Xulosa:** qabul paytidagi ma'lumot bilan ham model tasodifiydan ancha yaxshi (AUC ≈ 0.82), "
                    "lekin 1-semestr natijalari qo'shilganda sifat keskin oshadi (≈ 0.90). Shuning uchun amaliy tavsiya: "
                    "**1-semestr yakunidayoq** ro'yxatni shakllantirib, aralashishni boshlash.")
    with tab2:
        comp = pd.DataFrame(sm_metrics.get("solishtiruv_cv", []))
        if comp.empty:
            st.info("Solishtiruv hisoblanmagan (`python -m src.train` ni `--fast` siz ishga tushiring).")
        else:
            comp = comp.drop(columns=["vaqt_s"]).sort_values("macro_f1", ascending=False)
            comp["parametrlar"] = comp["parametrlar"].map(
                lambda d: ", ".join(f"{k}={v}" for k, v in d.items()) if isinstance(d, dict) and d else "—")
            comp = comp[["model", "qaror", "macro_f1", "balanced_accuracy", "roc_auc_ovr", "log_loss",
                         "dropout_recall", "dropout_brier", "parametrlar"]]
            comp.columns = ["Model", "Qaror qoidasi", "Macro-F1", "Balanced acc.", "ROC-AUC", "Log-loss",
                            "Tashlash recall", "Brier (tashlash)", "Sozlangan parametrlar"]
            st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns[2:-1]})
                         .highlight_max(subset=["Macro-F1", "ROC-AUC"], color="#dcebfb")
                         .highlight_min(subset=["Log-loss", "Brier (tashlash)"], color="#dcebfb"),
                         hide_index=True, width="stretch")
            st.caption("Har bir model giperparametrlari shu bosqich uchun 5-fold CV bilan sozlangan "
                       "(GridSearchCV / RandomizedSearchCV, notebook 7.1-bo'lim).")
            st.markdown("Tanlangan model — **kalibrlangan logistik regressiya**: macro-F1 bo'yicha sozlangan RF va HGB "
                        "bilan teng (farq CV shovqini ichida; qabul bosqichida daraxtlar ~0.01 yuqori), log-loss "
                        "bo'yicha esa uchala bosqichda ham eng yaxshi, ya'ni ehtimollari eng ishonchli. Bundan tashqari "
                        "u sodda va izohlanadi — dekanat uchun muhim.")
        coef = pd.DataFrame(sm_metrics["koeffitsiyentlar"]).head(14).iloc[::-1]
        coef["ta'sir"] = np.where(coef["koef"] > 0, "Xavfni oshiradi", "Xavfni kamaytiradi")

        coef["belgi"] = coef["belgi"].map(C.pretty_feature)
        fig = px.bar(coef, x="koef", y="belgi", orientation="h", color="ta'sir",
                     color_discrete_map={"Xavfni oshiradi": UP, "Xavfni kamaytiradi": DOWN},
                     hover_data={"odds_nisbati": ":.2f"}, title="Logistik regressiya koeffitsiyentlari (Tashlab ketgan sinfi)",
                     labels={"koef": "Koeffitsiyent (standartlangan belgi)", "belgi": ""})
        st.plotly_chart(style(fig, 460), config=PLOT_CFG)
    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            cm = np.array(sm_metrics["test"]["confusion"])
            cmn = cm / cm.sum(axis=1, keepdims=True)
            fig = px.imshow(cmn, x=sm.classes, y=sm.classes, color_continuous_scale=["#ffffff", "#84b9f3", "#1757ac"],
                            zmin=0, zmax=1, title="Chalkashlik matritsasi (qator bo'yicha ulush)",
                            labels={"x": "Bashorat", "y": "Haqiqat", "color": "Ulush"})
            fig.update_traces(text=[[f"{cmn[i, j]:.0%}<br>({cm[i, j]})" for j in range(3)] for i in range(3)],
                              texttemplate="%{text}")
            st.plotly_chart(style(fig, 400), config=PLOT_CFG)
        with c2:
            cal = pd.DataFrame(sm_metrics["kalibrovka_test"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#999999"),
                                     name="Ideal"))
            fig.add_trace(go.Scatter(x=cal["bashorat"], y=cal["haqiqat"], mode="lines+markers", name="Model",
                                     line=dict(color="#257de0", width=2), marker=dict(size=9),
                                     customdata=cal["soni"], hovertemplate="Bashorat %{x:.0%}<br>Haqiqat %{y:.0%}<br>n=%{customdata}"))
            fig.update_layout(title="Kalibrovka: 'xavf 70%' haqiqatan 70% mi?", xaxis_title="Bashorat qilingan xavf",
                              yaxis_title="Haqiqiy tashlash ulushi")
            fig.update_xaxes(tickformat=".0%", range=[0, 1])
            fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
            st.plotly_chart(style(fig, 400), config=PLOT_CFG)
        pc = pd.DataFrame(sm_metrics["test"]["per_class"]).T.reset_index().rename(columns={"index": "Sinf"})
        st.dataframe(pc.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}),
                     hide_index=True, width="stretch")
        thr = pd.DataFrame(sm_metrics["chegara_egri_chizigi_oof"])
        long = thr.melt(id_vars="chegara", value_vars=["precision", "recall", "belgilangan_ulush"], var_name="ko'rsatkich")
        long["ko'rsatkich"] = long["ko'rsatkich"].map({"precision": "Aniqlik (precision)", "recall": "Qamrov (recall)",
                                                     "belgilangan_ulush": "Belgilangan talabalar ulushi"})
        fig = px.line(long, x="chegara", y="value", color="ko'rsatkich", markers=True,
                      color_discrete_sequence=["#257de0", "#f47230", "#00b894"],
                      title="Chegara tanlash: aniqlik ↔ qamrov (o'quv to'plami, CV)",
                      labels={"chegara": "P(tashlab ketish) chegarasi", "value": ""})
        fig.add_vline(x=lo, line_dash="dot", line_color="#999999")
        fig.add_vline(x=hi, line_dash="dot", line_color="#999999")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(fig, 380), config=PLOT_CFG)
    with tab4:
        fair = pd.DataFrame(sm_metrics["adolat_test"])
        fair.columns = ["Belgi", "Guruh", "Soni", "Haqiqiy tashlash", "O'rtacha bashorat", "Recall (≥ O'rta)",
                        "Noto'g'ri signal (FPR)", "AUC"]
        st.dataframe(fair.style.format({c: "{:.2f}" for c in fair.columns[3:]}), hide_index=True, width="stretch")
        st.markdown("""
- Model **jinsni ishlatmaydi**: tahlilda jinsni qo'shish sifatni oshirmadi (CV macro-F1 0.713 → 0.712), shuning uchun u olib tashlandi.
- Har bir guruhda **o'rtacha bashorat haqiqiy ulushga yaqin** — ya'ni model guruhlar ichida ham kalibrlangan.
- Lekin erkaklar va 26+ yoshdagilarda tashlash darajasi yuqori bo'lgani uchun ularda **noto'g'ri signal (FPR)** ham
  yuqoriroq. Bu — kalibrovka va teng xato darajasini bir vaqtda ta'minlab bo'lmasligining klassik holati.
- **Amaliy qoida:** xavf ro'yxati — yordam taklif qilish uchun, jazolash yoki chetlatish uchun emas.
""")
    with tab5:
        st.markdown(f"""
**Asosiy ma'lumot:** UCI *Predict Students' Dropout and Academic Success* (Realinho va boshq., 2022, CC BY 4.0) —
Portugaliyadagi oliy ta'lim muassasasining {metrics['data']['jami']} talabasi, 17 ta bakalavr yo'nalishi, 2008–2019
o'quv yillari. Maqsad: normal o'qish muddati oxiridagi holat — *Bitirgan / O'qishni davom ettirmoqda / Tashlab ketgan*.

**Qo'shimcha ma'lumot (kurator moduli):** `student_habits_performance.csv` — 1000 talaba odatlari va imtihon bali,
[sarvarbek-zafar/TIU_data_analysis](https://github.com/sarvarbek-zafar/TIU_data_analysis) reposidan.

**Mahalliylashtirish:** semestr baholari 0–20 shkaladan 100 ballik shkalaga (×5) o'tkazilgan. Kurator modulidagi baho
toifalari ko'p OTMlarda qo'llangan 86 / 71 / 55 chegaralari bilan olingan; OTMingiz boshqa shkaladan foydalansa,
`src/config.py` dagi `GRADE_BINS` ni o'zgartirib, `python -m src.train` bilan qayta o'qiting.

**Cheklovlar:**
1. Model Portugaliya ma'lumotida o'qitilgan — O'zbekiston OTMida qo'llashdan oldin **mahalliy ma'lumotda qayta o'qitish va tekshirish** shart (andoza CSV aynan shu uchun).
2. "Kontrakt o'z vaqtida to'langan" belgisi qachon o'lchangani aniq emas: tashlab ketgan talaba to'lovni ham to'xtatadi, shuning uchun bu belgi qisman **natijaning oqibati** bo'lishi mumkin.
3. "O'qishni davom ettirmoqda" sinfi eng qiyin (F1 ≈ 0.5): bu talabalar oraliq holatda.
4. Natijalar bog'liqlikni ko'rsatadi, sabab-oqibatni emas.
""")
