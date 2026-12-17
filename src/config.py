"""
Loyiha sozlamalari: fayl yo'llari, ustun nomlari (o'zbekcha), kod -> ma'no lug'atlari.

7-mavzu: Talaba o'zlashtirishini bashorat qilish (Dekanat, kurator uchun).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

UCI_CSV = DATA_RAW / "uci_dropout_academic_success.csv"
HABITS_CSV = DATA_RAW / "student_habits_performance.csv"

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1) UCI "Predict Students' Dropout and Academic Success" (Realinho va boshq., 2022)
# ---------------------------------------------------------------------------
UCI_RENAME = {
    "Marital status": "oilaviy_holat",
    "Application mode": "qabul_turi",
    "Application order": "tanlov_tartibi",
    "Course": "yonalish_kodi",
    "Daytime/evening attendance\t": "kunduzgi",
    "Daytime/evening attendance": "kunduzgi",
    "Previous qualification": "oldingi_talim",
    "Previous qualification (grade)": "oldingi_talim_bali",
    "Nacionality": "fuqarolik",
    "Mother's qualification": "ona_talimi",
    "Father's qualification": "ota_talimi",
    "Mother's occupation": "ona_kasbi",
    "Father's occupation": "ota_kasbi",
    "Admission grade": "kirish_bali",
    "Displaced": "boshqa_hududdan",
    "Educational special needs": "maxsus_ehtiyoj",
    "Debtor": "qarzdor",
    "Tuition fees up to date": "kontrakt_tolangan",
    "Gender": "jins_erkak",
    "Scholarship holder": "stipendiya",
    "Age at enrollment": "yosh",
    "International": "xorijiy",
    "Curricular units 1st sem (credited)": "s1_qayta_hisoblangan",
    "Curricular units 1st sem (enrolled)": "s1_fanlar",
    "Curricular units 1st sem (evaluations)": "s1_imtihonlar",
    "Curricular units 1st sem (approved)": "s1_topshirilgan",
    "Curricular units 1st sem (grade)": "s1_ortacha_baho",
    "Curricular units 1st sem (without evaluations)": "s1_baholanmagan",
    "Curricular units 2nd sem (credited)": "s2_qayta_hisoblangan",
    "Curricular units 2nd sem (enrolled)": "s2_fanlar",
    "Curricular units 2nd sem (evaluations)": "s2_imtihonlar",
    "Curricular units 2nd sem (approved)": "s2_topshirilgan",
    "Curricular units 2nd sem (grade)": "s2_ortacha_baho",
    "Curricular units 2nd sem (without evaluations)": "s2_baholanmagan",
    "Unemployment rate": "ishsizlik",
    "Inflation rate": "inflyatsiya",
    "GDP": "yaim",
    "Target": "holat",
}

TARGET_UZ = {"Dropout": "Tashlab ketgan", "Enrolled": "O'qishni davom ettirmoqda", "Graduate": "Bitirgan"}
CLASSES = ["Tashlab ketgan", "O'qishni davom ettirmoqda", "Bitirgan"]  # model sinflari tartibi
RISK_CLASS = "Tashlab ketgan"

COURSE_UZ = {
    33: "Bioyoqilg'i texnologiyalari",
    171: "Animatsiya va multimedia dizayni",
    8014: "Ijtimoiy xizmat (kechki)",
    9003: "Agronomiya",
    9070: "Kommunikatsiya dizayni",
    9085: "Veterinariya hamshiraligi",
    9119: "Informatika muhandisligi",
    9130: "Otchilik (ekvinkultura)",
    9147: "Menejment",
    9238: "Ijtimoiy xizmat",
    9254: "Turizm",
    9500: "Hamshiralik ishi",
    9556: "Og'iz bo'shlig'i gigiyenasi",
    9670: "Reklama va marketing",
    9773: "Jurnalistika va kommunikatsiya",
    9853: "Boshlang'ich ta'lim",
    9991: "Menejment (kechki)",
}

# Ota-ona ta'limi: UCI kodlarini 4 darajaga guruhlaymiz (UCI kod jadvali bo'yicha)
_OLIY = {2, 3, 4, 5, 6, 40, 41, 43, 44}                    # bakalavr, magistr, doktorantura, tugallanmagan oliy
_ORTA = {1, 13, 18, 20, 22, 27, 31, 33, 39, 42}            # 12-sinf, kasb-hunar, texnik kurslar
_PAST = {9, 10, 11, 12, 14, 19, 25, 26, 29, 30, 35, 36, 37, 38}  # to'liqsiz o'rta, boshlang'ich, savodsiz
PARENT_EDU_LEVELS = ["To'liqsiz o'rta yoki past", "O'rta / o'rta-maxsus", "Oliy", "Noma'lum"]


def parent_edu_level(code: int) -> str:
    if code in _OLIY:
        return "Oliy"
    if code in _ORTA:
        return "O'rta / o'rta-maxsus"
    if code in _PAST:
        return "To'liqsiz o'rta yoki past"
    return "Noma'lum"   # 34 = Unknown va boshqalar


# Qabul turi: 18 ta kodni 5 guruhga
def admission_group(code: int) -> str:
    if code in (1, 17, 18):
        return "Umumiy tanlov"
    if code in (5, 16, 2, 10, 26, 27):
        return "Maxsus kvota / farmon"
    if code == 39:
        return "23 yoshdan katta"
    if code in (7, 44, 53):
        return "Boshqa diplom egasi"
    if code in (42, 43, 51, 57, 15):
        return "O'qishni ko'chirish / xorijiy"
    return "Boshqa"


ADMISSION_GROUPS = ["Umumiy tanlov", "Maxsus kvota / farmon", "23 yoshdan katta",
                    "Boshqa diplom egasi", "O'qishni ko'chirish / xorijiy", "Boshqa"]

# ---------------------------------------------------------------------------
# Erta ogohlantirish bosqichlari: dekanat qaysi paytda bashorat qiladi?
# ---------------------------------------------------------------------------
STAGE_BASE_NUM = ["yosh", "kirish_bali", "oldingi_talim_bali", "tanlov_tartibi"]
STAGE_BASE_BIN = ["kunduzgi", "boshqa_hududdan", "maxsus_ehtiyoj", "qarzdor",
                  "kontrakt_tolangan", "stipendiya", "xorijiy", "oilada"]
STAGE_BASE_CAT = ["yonalish", "qabul_guruhi", "ona_talim_darajasi", "ota_talim_darajasi"]

SEM_RAW = ["qayta_hisoblangan", "fanlar", "imtihonlar", "topshirilgan", "ortacha_baho", "baholanmagan"]
SEM_ENG = ["ozlashtirish_ulushi", "yiqilgan_imtihon"]  # muhandislik qilingan belgilar


def sem_cols(s: int) -> list[str]:
    return [f"s{s}_{c}" for c in SEM_RAW + SEM_ENG]


STAGES = {
    "qabul": {
        "nomi": "Qabul paytida",
        "izoh": "Faqat qabulda ma'lum bo'lgan ma'lumotlar (anketa, kirish bali, to'lov holati).",
        "num": STAGE_BASE_NUM, "bin": STAGE_BASE_BIN, "cat": STAGE_BASE_CAT,
    },
    "semestr1": {
        "nomi": "1-semestrdan keyin",
        "izoh": "Qabul ma'lumotlari + 1-semestr natijalari.",
        "num": STAGE_BASE_NUM + sem_cols(1), "bin": STAGE_BASE_BIN, "cat": STAGE_BASE_CAT,
    },
    "semestr2": {
        "nomi": "2-semestrdan keyin",
        "izoh": "Qabul + 1- va 2-semestr natijalari + o'zgarish dinamikasi.",
        "num": STAGE_BASE_NUM + sem_cols(1) + sem_cols(2) + ["baho_ozgarishi", "jami_topshirilgan"],
        "bin": STAGE_BASE_BIN, "cat": STAGE_BASE_CAT,
    },
}

# Dashboard va hisobotlarda ko'rsatiladigan chiroyli nomlar
FEATURE_LABELS = {
    "yosh": "Qabul paytidagi yosh",
    "kirish_bali": "Kirish bali (0–200)",
    "oldingi_talim_bali": "Oldingi ta'lim bali (0–200)",
    "tanlov_tartibi": "Yo'nalish tanlov tartibi (0–9, kichik = ustuvor tanlov)",
    "kunduzgi": "Kunduzgi ta'lim",
    "boshqa_hududdan": "Boshqa hududdan kelgan",
    "maxsus_ehtiyoj": "Maxsus ta'lim ehtiyoji",
    "qarzdor": "Moliyaviy qarzdor",
    "kontrakt_tolangan": "Kontrakt o'z vaqtida to'langan",
    "stipendiya": "Stipendiya oladi",
    "xorijiy": "Xorijiy talaba",
    "oilada": "Oilaviy holati: yolg'iz emas",
    "jins_erkak": "Jinsi: erkak",
    "yonalish": "Ta'lim yo'nalishi",
    "qabul_guruhi": "Qabul turi",
    "ona_talim_darajasi": "Onasining ta'limi",
    "ota_talim_darajasi": "Otasining ta'limi",
    "baho_ozgarishi": "O'rtacha baho o'zgarishi, ball (2-sem − 1-sem)",
    "jami_topshirilgan": "Jami topshirilgan fanlar (1+2 sem)",
}
for _s in (1, 2):
    FEATURE_LABELS.update({
        f"s{_s}_qayta_hisoblangan": f"{_s}-sem: qayta hisoblangan fanlar",
        f"s{_s}_fanlar": f"{_s}-sem: yozilgan fanlar soni",
        f"s{_s}_imtihonlar": f"{_s}-sem: topshirishga urinishlar",
        f"s{_s}_topshirilgan": f"{_s}-sem: o'zlashtirilgan fanlar",
        f"s{_s}_ortacha_baho": f"{_s}-sem: o'rtacha baho (100 ballik)",
        f"s{_s}_baholanmagan": f"{_s}-sem: baholanmagan fanlar",
        f"s{_s}_ozlashtirish_ulushi": f"{_s}-sem: o'zlashtirish ulushi",
        f"s{_s}_yiqilgan_imtihon": f"{_s}-sem: muvaffaqiyatsiz urinishlar",
    })

# ---------------------------------------------------------------------------
# 2) student_habits_performance.csv (o'qituvchi reposidagi TIU kursi ma'lumoti)
# ---------------------------------------------------------------------------
HABITS_RENAME = {
    "age": "yosh", "gender": "jins", "study_hours_per_day": "oqish_soati",
    "social_media_hours": "ijtimoiy_tarmoq", "netflix_hours": "netflix", "part_time_job": "ish",
    "attendance_percentage": "davomat", "sleep_hours": "uyqu", "diet_quality": "ovqat",
    "exercise_frequency": "sport", "parental_education_level": "ota_ona_talimi",
    "internet_quality": "internet", "mental_health_rating": "ruhiy_holat",
    "extracurricular_participation": "togarak", "exam_score": "ball",
}
HABITS_LABELS = {
    "oqish_soati": "Kunlik mustaqil o'qish (soat)",
    "ijtimoiy_tarmoq": "Ijtimoiy tarmoq (soat/kun)",
    "netflix": "Serial/kino (soat/kun)",
    "davomat": "Davomat (%)",
    "uyqu": "Uyqu (soat/kun)",
    "sport": "Sport (marta/hafta)",
    "ruhiy_holat": "Ruhiy holat (1–10)",
    "yosh": "Yosh",
    "ish": "Yarim stavka ishlaydi",
    "togarak": "To'garakda qatnashadi",
    "ovqat": "Ovqatlanish sifati",
    "internet": "Internet sifati",
    "ota_ona_talimi": "Ota-ona ta'limi",
    "ekran_vaqti": "Jami ekran vaqti (soat/kun)",
}
# ekran_vaqti = ijtimoiy_tarmoq + netflix (chiziqli bog'liq), shuning uchun modelga kiritilmaydi
HABITS_NUM = ["oqish_soati", "ijtimoiy_tarmoq", "netflix", "davomat", "uyqu", "sport", "ruhiy_holat", "yosh"]
HABITS_BIN = ["ish", "togarak"]
HABITS_ORD = ["ovqat", "internet", "ota_ona_talimi"]
ORD_LEVELS = {
    "ovqat": ["Poor", "Fair", "Good"],
    "internet": ["Poor", "Average", "Good"],
    "ota_ona_talimi": ["None", "High School", "Bachelor", "Master"],
}
ORD_UZ = {
    "Poor": "Yomon", "Fair": "O'rtacha", "Good": "Yaxshi", "Average": "O'rtacha",
    "None": "Ma'lumot yo'q", "High School": "O'rta maktab", "Bachelor": "Bakalavr", "Master": "Magistr",
}

# O'zbekiston OTMlarida keng qo'llanilgan 100 ballik baholash shkalasi
# (chegaralarni dashboardda o'zgartirish mumkin)
GRADE_BINS = [(86, "A'lo (5)"), (71, "Yaxshi (4)"), (55, "Qoniqarli (3)"), (0, "Qoniqarsiz (2)")]
GRADE_ORDER = ["Qoniqarsiz (2)", "Qoniqarli (3)", "Yaxshi (4)", "A'lo (5)"]
PASS_MARK = 55


def grade_category(score: float, bins=GRADE_BINS) -> str:
    for lo, name in bins:
        if score >= lo:
            return name
    return bins[-1][1]


def pretty_feature(b: str) -> str:
    """Konveyer chiqishidagi belgi nomini o'qiladigan ko'rinishga keltiradi (one-hot va indikator ustunlari bilan)."""
    for cat in STAGE_BASE_CAT:
        if b.startswith(cat + "_"):
            return f"{FEATURE_LABELS[cat]}: {b[len(cat) + 1:]}"
    if b.startswith("missingindicator_"):
        return FEATURE_LABELS.get(b[17:], b[17:]) + " (ma'lumot yo'q)"
    return FEATURE_LABELS.get(b, b)
