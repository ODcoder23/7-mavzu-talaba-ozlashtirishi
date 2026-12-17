"""
Ma'lumotlarni yuklash, tozalash va belgilar muhandisligi (feature engineering).

Ikki bosqich:
  1) ``uci_to_friendly`` — UCI kodlarini dekanat tushunadigan "do'stona" ustunlarga aylantiradi
     (yo'nalish nomi, qabul turi guruhi, ota-ona ta'limi darajasi, 100 ballik baho ...).
     Dashboard'ga yuklanadigan CSV andozasi ham aynan shu formatda.
  2) ``add_derived`` — do'stona ustunlardan hosilaviy belgilarni hisoblaydi
     (o'zlashtirish ulushi, muvaffaqiyatsiz urinishlar, baho dinamikasi ...).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Dekanat to'ldiradigan ustunlar (CSV andozasi)
FRIENDLY_COLS = (
    ["talaba_id", "yonalish", "qabul_guruhi", "ona_talim_darajasi", "ota_talim_darajasi"]
    + C.STAGE_BASE_NUM
    + C.STAGE_BASE_BIN
    + [f"s{s}_{c}" for s in (1, 2) for c in C.SEM_RAW]
)


# ---------------------------------------------------------------------------
# UCI: Dropout & Academic Success
# ---------------------------------------------------------------------------
def load_uci_raw(path=C.UCI_CSV) -> pd.DataFrame:
    """Xom UCI faylini o'qib, ustunlarni o'zbekcha nomlaydi va maqsadni tarjima qiladi."""
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    rename = {k.strip(): v for k, v in C.UCI_RENAME.items()}
    df = df.rename(columns=rename)
    df["holat"] = df["holat"].map(C.TARGET_UZ)
    return df


def uci_to_friendly(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.insert(0, "talaba_id", [f"T{i + 1:04d}" for i in range(len(out))])
    out["yonalish"] = out["yonalish_kodi"].map(C.COURSE_UZ).fillna("Boshqa")
    out["qabul_guruhi"] = out["qabul_turi"].map(C.admission_group)
    out["ona_talim_darajasi"] = out["ona_talimi"].map(C.parent_edu_level)
    out["ota_talim_darajasi"] = out["ota_talimi"].map(C.parent_edu_level)
    out["oilada"] = (out["oilaviy_holat"] != 1).astype(int)
    for s in (1, 2):  # 0–20 shkala -> O'zbekiston OTMlaridagi kabi 100 ballik shkala
        out[f"s{s}_ortacha_baho"] = (out[f"s{s}_ortacha_baho"] * 5).round(1)
    keep = FRIENDLY_COLS + ["jins_erkak", "ishsizlik", "inflyatsiya", "yaim"]
    if "holat" in out:
        keep = keep + ["holat"]
    return out[keep]


def _safe_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    """a/b; b=0 bo'lsa NaN (fan yozilmagan semestrda ulush aniqlanmagan)."""
    a, b = a.astype(float), b.astype(float)
    return (a / b.where(b > 0)).astype(float)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for s in (1, 2):
        fan, imt, top = out[f"s{s}_fanlar"], out[f"s{s}_imtihonlar"], out[f"s{s}_topshirilgan"]
        out[f"s{s}_ozlashtirish_ulushi"] = _safe_ratio(top, fan)
        out[f"s{s}_yiqilgan_imtihon"] = (imt - top).clip(lower=0)
    out["baho_ozgarishi"] = out["s2_ortacha_baho"] - out["s1_ortacha_baho"]
    out["jami_topshirilgan"] = out["s1_topshirilgan"] + out["s2_topshirilgan"]
    return out


def load_uci(path=C.UCI_CSV) -> pd.DataFrame:
    """To'liq tayyor jadval: do'stona ustunlar + hosilaviy belgilar + maqsad (holat)."""
    return add_derived(uci_to_friendly(load_uci_raw(path)))


def validate_friendly(df: pd.DataFrame) -> list[str]:
    """Yuklangan CSV'ni tekshiradi; xatolar ro'yxatini qaytaradi (bo'sh ro'yxat = hammasi joyida)."""
    errors = []
    missing = [c for c in FRIENDLY_COLS if c not in df.columns]
    if missing:
        errors.append("Yetishmayotgan ustunlar: " + ", ".join(missing))
        return errors
    for c in C.STAGE_BASE_BIN:
        bad = ~df[c].isin([0, 1])
        if bad.any():
            errors.append(f"'{c}' ustuni faqat 0 yoki 1 bo'lishi kerak ({int(bad.sum())} ta xato qator)")
    for s in (1, 2):
        b = df[f"s{s}_ortacha_baho"]
        if ((b < 0) | (b > 100)).any():
            errors.append(f"'s{s}_ortacha_baho' 0–100 oralig'ida bo'lishi kerak")
        if (df[f"s{s}_topshirilgan"] > df[f"s{s}_fanlar"]).any():
            errors.append(f"{s}-semestr: o'zlashtirilgan fanlar yozilgan fanlardan ko'p bo'lishi mumkin emas")
    return errors


def stage_features(stage: str) -> tuple[list[str], list[str], list[str]]:
    st = C.STAGES[stage]
    return list(st["num"]), list(st["bin"]), list(st["cat"])


# ---------------------------------------------------------------------------
# Odatlar: student_habits_performance.csv (TIU kursi, sarvarbek-zafar/TIU_data_analysis)
# ---------------------------------------------------------------------------
def load_habits(path=C.HABITS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns=C.HABITS_RENAME)
    # ota_ona_talimi'dagi 91 ta bo'sh qiymat — "ma'lumot yo'q" degan alohida daraja
    df["ota_ona_talimi"] = df["ota_ona_talimi"].fillna("None")
    return df


def engineer_habits(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ekran_vaqti"] = out["ijtimoiy_tarmoq"] + out["netflix"]
    for col in C.HABITS_BIN:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = (out[col] == "Yes").astype(int)
    for col, levels in C.ORD_LEVELS.items():
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].map({v: i for i, v in enumerate(levels)}).astype(float)
    if "ball" in out:
        out["baho"] = out["ball"].map(C.grade_category)
        out["xavf"] = (out["ball"] < C.PASS_MARK).astype(int)
    return out


HABITS_FEATURES = C.HABITS_NUM + C.HABITS_BIN + C.HABITS_ORD
