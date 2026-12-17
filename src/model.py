"""
Model: konveyer (pipeline), bashorat, xavf darajasi, izoh va tavsiyalar.

Asosiy g'oya (tahlil natijasida tanlangan, notebook'ning 6–8-bo'limlariga qarang):
  * Model — multinomial logistik regressiya (sinf og'irliklarisiz). U kalibrlangan, ya'ni
    "xavf 70%" deganda shunday talabalarning ~70% haqiqatan o'qishni tashlagan.
  * Sinf yorlig'i "muvozanatlangan qoida" bilan tanlanadi: argmax_k p_k / pi_k
    (pi_k — o'quv to'plamidagi sinf ulushi). Bu class_weight='balanced' bilan bir xil
    macro-F1 beradi, lekin ehtimollar buzilmaydi.
  * Xavf darajasi P(Tashlab ketgan) bo'yicha: Past < 0.25 <= O'rta < 0.50 <= Yuqori.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from . import features as F

RISK_LEVELS = ["Past", "O'rta", "Yuqori"]
DEFAULT_THRESHOLDS = (0.25, 0.50)


def make_preprocessor(num, bins, cats, scale: bool = True) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), list(num)),
        ("bin", "passthrough", list(bins)),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), list(cats)),
    ])


def make_uci_pipeline(stage: str, C_reg: float = 0.25) -> Pipeline:
    num, bins, cats = F.stage_features(stage)
    return Pipeline([
        ("pre", make_preprocessor(num, bins, cats)),
        ("model", LogisticRegression(C=C_reg, max_iter=5000)),
    ])


def balanced_labels(proba: np.ndarray, classes, prior) -> np.ndarray:
    """argmax_k p_k / pi_k — kam uchraydigan sinflarni ham "ko'radigan" qaror qoidasi."""
    return np.asarray(classes)[(proba / np.asarray(prior)).argmax(axis=1)]


def risk_level(p: np.ndarray | float, thresholds=DEFAULT_THRESHOLDS):
    lo, hi = thresholds
    p = np.asarray(p, dtype=float)
    out = np.where(p >= hi, "Yuqori", np.where(p >= lo, "O'rta", "Past"))
    return out if out.ndim else str(out)


# ---------------------------------------------------------------------------
# Saqlanadigan "to'plam" (bundle): model + kerakli metama'lumotlar
# ---------------------------------------------------------------------------
@dataclass
class StageModel:
    stage: str
    pipeline: Pipeline
    classes: list
    prior: list
    reference: dict                     # "odatiy talaba" profili (izoh uchun)
    metrics: dict = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        num, bins, cats = F.stage_features(self.stage)
        return num + bins + cats

    def predict(self, df: pd.DataFrame, thresholds=DEFAULT_THRESHOLDS) -> pd.DataFrame:
        X = df[self.features]
        P = self.pipeline.predict_proba(X)
        res = pd.DataFrame(P, columns=[f"p_{c}" for c in self.classes], index=df.index)
        res["kutilgan_holat"] = balanced_labels(P, self.classes, self.prior)
        pd_ = res[f"p_{C.RISK_CLASS}"].to_numpy()
        res["xavf_ehtimoli"] = pd_
        res["xavf_darajasi"] = risk_level(pd_, thresholds)
        return res

    def risk_proba(self, X: pd.DataFrame) -> np.ndarray:
        idx = list(self.classes).index(C.RISK_CLASS)
        return self.pipeline.predict_proba(X[self.features])[:, idx]


# Izoh uchun ma'noli guruhlar (dekanat tilida)
EXPLAIN_GROUPS = {
    "1-semestr natijalari": C.STAGES["semestr1"]["num"][len(C.STAGE_BASE_NUM):],
    "2-semestr natijalari": [c for c in C.STAGES["semestr2"]["num"]
                             if c.startswith("s2_") or c in ("baho_ozgarishi", "jami_topshirilgan")],
    "Kontrakt to'lovi va qarzdorlik": ["kontrakt_tolangan", "qarzdor"],
    "Stipendiya": ["stipendiya"],
    "Kirish bali va oldingi ta'lim": ["kirish_bali", "oldingi_talim_bali"],
    "Yosh va oilaviy holat": ["yosh", "oilada"],
    "Yo'nalish va ta'lim shakli": ["yonalish", "kunduzgi"],
    "Qabul turi va tanlov tartibi": ["qabul_guruhi", "tanlov_tartibi"],
    "Ota-ona ta'limi": ["ona_talim_darajasi", "ota_talim_darajasi"],
    "Hudud, xorijiylik, maxsus ehtiyoj": ["boshqa_hududdan", "xorijiy", "maxsus_ehtiyoj"],
}
ACTIONABLE = {"1-semestr natijalari", "2-semestr natijalari", "Kontrakt to'lovi va qarzdorlik", "Stipendiya"}


def make_reference(df: pd.DataFrame, stage: str) -> dict:
    """Odatiy talaba: sonli ustunlar — median, qolganlari — moda (o'quv to'plami bo'yicha)."""
    num, bins, cats = F.stage_features(stage)
    ref = {c: float(df[c].median()) for c in num}
    ref.update({c: df[c].mode().iloc[0] for c in bins + cats})
    for c in bins:
        ref[c] = int(ref[c])
    return ref


def explain(model: StageModel, row: pd.DataFrame) -> pd.DataFrame:
    """Guruh bo'yicha "agar odatiy talabadek bo'lganda" tahlili.

    Har bir guruh qiymatlarini odatiy talabanikiga almashtirib, P(tashlab ketish) qanchaga
    o'zgarishini hisoblaydi. Musbat ta'sir = shu guruh xavfni OSHIRYAPTI.
    """
    feats = set(model.features)
    base = float(model.risk_proba(row)[0])
    rows = []
    for g, cols in EXPLAIN_GROUPS.items():
        cols = [c for c in cols if c in feats]
        if not cols:
            continue
        alt = row.copy()
        for c in cols:
            alt[c] = model.reference[c]
        p_alt = float(model.risk_proba(alt)[0])
        rows.append({"guruh": g, "tasir": base - p_alt, "agar_odatiy": p_alt,
                     "ozgartirsa_boladi": g in ACTIONABLE})
    return pd.DataFrame(rows).sort_values("tasir", ascending=False, key=np.abs).reset_index(drop=True)


def counterfactual_actionable(model: StageModel, row: pd.DataFrame) -> float:
    """Barcha "o'zgartirsa bo'ladigan" omillar birdaniga odatiy talabanikidek bo'lsa, xavf qancha bo'lardi?

    Yakka guruh almashtirish ehtimol 0 yoki 1 ga yaqin bo'lganda (to'yinish) kichik ta'sir ko'rsatadi;
    bu birgalikdagi qarshi-faktual esa aralashuvning umumiy salohiyatini ko'rsatadi.
    """
    alt = row.copy()
    for g in ACTIONABLE:
        for c in EXPLAIN_GROUPS[g]:
            if c in model.features:
                alt[c] = model.reference[c]
    return float(model.risk_proba(alt)[0])


def recommendations(r: pd.Series, stage: str) -> list[str]:
    """Kurator/dekanat uchun qoidaga asoslangan amaliy tavsiyalar."""
    tips = []
    if r.get("kontrakt_tolangan", 1) == 0:
        tips.append("💳 Kontrakt to'lovi o'z vaqtida to'lanmagan — buxgalteriya bilan bo'lib to'lash, "
                    "imtiyozli ta'lim krediti yoki ijtimoiy yordam imkoniyatini ko'rib chiqing.")
    if r.get("qarzdor", 0) == 1:
        tips.append("🧾 Talabada moliyaviy qarzdorlik qayd etilgan — moliyaviy holatini aniqlash uchun suhbat o'tkazing.")
    sems = [1] if stage == "semestr1" else ([1, 2] if stage == "semestr2" else [])
    for s in sems:
        ul = r.get(f"s{s}_ozlashtirish_ulushi")
        fan = r.get(f"s{s}_fanlar", 0)
        if fan and ul is not None and not pd.isna(ul) and ul < 0.5:
            tips.append(f"📚 {s}-semestrda {int(r[f's{s}_topshirilgan'])}/{int(fan)} fan o'zlashtirilgan — "
                        "akademik qarzdorlikni yopish jadvali, qo'shimcha konsultatsiya va tyutor biriktiring.")
        if r.get(f"s{s}_baholanmagan", 0) > 0:
            tips.append(f"🚪 {s}-semestrda {int(r[f's{s}_baholanmagan'])} ta fandan baholanmagan (imtihonga kirmagan) — "
                        "davomat va sababini aniqlash uchun shaxsiy suhbat o'tkazing.")
        if fan == 0 and r.get(f"s{s}_qayta_hisoblangan", 0) > 0:
            tips.append(f"🔁 {s}-semestr fanlari qayta hisoblangan (ko'chirish/oldingi o'qish) — individual o'quv "
                        "rejasi va akademik farqlar topshirilganini tekshiring.")
        elif fan == 0:
            tips.append(f"⚠️ {s}-semestrda birorta fanga yozilmagan — o'qishni to'xtatish ehtimoli bor, zudlik bilan bog'laning.")
    if stage == "semestr2" and r.get("baho_ozgarishi", 0) <= -10 and r.get("s2_ortacha_baho", 0) > 0:
        tips.append(f"📉 O'rtacha baho {abs(r['baho_ozgarishi']):.0f} ballga pasaygan — sababini (ish, oila, salomatlik) aniqlang.")
    if r.get("tanlov_tartibi", 0) >= 3:
        tips.append("🧭 Yo'nalish ustuvor tanlov bo'lmagan — motivatsion suhbat, kasbga yo'naltirish yoki yo'nalishni "
                    "o'zgartirish imkoniyati haqida ma'lumot bering.")
    if r.get("yosh", 0) >= 25:
        tips.append("👤 Katta yoshdagi talaba (ko'pincha ishlaydi) — moslashuvchan dars jadvali, onlayn materiallar taklif qiling.")
    if r.get("boshqa_hududdan", 0) == 1:
        tips.append("🏠 Boshqa hududdan kelgan — yotoqxona va moslashuv masalalarini so'rang.")
    if not tips:
        tips.append("✅ Jiddiy xavf belgilari aniqlanmadi — odatiy kuzatuvni davom ettiring.")
    return tips


# ---------------------------------------------------------------------------
# Odatlar modeli (kurator moduli)
# ---------------------------------------------------------------------------
def make_habits_classifier(C_reg: float = 1.0) -> Pipeline:
    return Pipeline([("sc", StandardScaler()), ("model", LogisticRegression(C=C_reg, max_iter=5000))])


def make_habits_regressor(alpha: float = 1.0) -> Pipeline:
    return Pipeline([("sc", StandardScaler()), ("model", Ridge(alpha=alpha))])


@dataclass
class HabitsModel:
    classifier: Pipeline
    regressor: Pipeline
    classes: list
    prior: list
    metrics: dict = field(default_factory=dict)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[F.HABITS_FEATURES]
        P = self.classifier.predict_proba(X)
        res = pd.DataFrame(P, columns=[f"p_{c}" for c in self.classes], index=df.index)
        res["kutilgan_baho"] = balanced_labels(P, self.classes, self.prior)
        res["taxminiy_ball"] = np.clip(self.regressor.predict(X), 0, 100)
        res["xavf_ehtimoli"] = res[f"p_{C.GRADE_ORDER[0]}"]
        return res
