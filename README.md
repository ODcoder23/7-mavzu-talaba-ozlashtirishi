# 🎓 7-mavzu. Talaba o'zlashtirishini bashorat qilish

| Kim uchun | ML vazifasi | Mahsulot shakli |
|---|---|---|
| Dekanat, kurator (tyutor) | Klassifikatsiya: *Bitirgan / O'qishni davom ettirmoqda / Tashlab ketgan* + xavf darajasi | Web-dashboard (Streamlit) |

**Erta ogohlantirish tizimi:** model har bir talaba uchun o'qishni tashlab ketish ehtimolini hisoblaydi, uni
🟢 Past / 🟡 O'rta / 🔴 Yuqori darajaga ajratadi, **nima sababdan** xavf borligini tushuntiradi va kurator uchun
amaliy tavsiyalar beradi.

🌐 **Taqdimot sayti (jonli):** https://odcoder23.github.io/7-mavzu-talaba-ozlashtirishi/ — loyiha qanday
yasalgani va nimalar qo'llanilgani slaydlar ko'rinishida (`index.html`; ←/→ tugmalari bilan taqdimot rejimi).
📊 [To'liq tahlil hisoboti (HTML)](https://odcoder23.github.io/7-mavzu-talaba-ozlashtirishi/reports/7_mavzu_tahlil_hisoboti.html) ·
📓 [Jupyter notebook](notebooks/7_mavzu_talaba_ozlashtirishi.ipynb)

---

## Natijalar (test to'plami: model ko'rmagan 885 talaba)

| Bosqich (qachon bashorat qilinadi) | Macro-F1 | ROC-AUC (3 sinf) | Tashlashni aniqlash AUC | Log-loss |
|---|---|---|---|---|
| Qabul paytida | 0.540 | 0.753 | 0.819 | 0.825 |
| 1-semestrdan keyin | 0.681 | 0.858 | 0.904 | 0.638 |
| **2-semestrdan keyin** | **0.707** | **0.886** | **0.927** | **0.558** |

Xavf darajalari (2-semestr bosqichi):

| Daraja | Kursdagi ulushi | Haqiqatan tashlaganlar | Barcha tashlovchilarni qamrab olish |
|---|---|---|---|
| 🔴 Yuqori (≥ 0.50) | 27% | **89%** | **74%** |
| 🟡 O'rta (0.25–0.50) | 15% | 33% | 15% |
| 🟢 Past (< 0.25) | 58% | 6% | 11% |

**Asosiy xulosa:** 1-semestr natijalari qo'shilganda aniqlik keskin oshadi (AUC 0.82 → 0.90), shuning uchun xavf
ro'yxatini **1-semestr yakunida** tuzish tavsiya etiladi. Eng kuchli omillar: semestrdagi o'zlashtirish ulushi,
kontrakt to'lovi holati, stipendiya, yosh, yo'nalish.

Kurator moduli (odatlar → baho toifasi): macro-F1 = 0.774, "qoniqarsiz"ni aniqlash recall = 0.95,
taxminiy ball xatosi ±4.3.

---

## Nima qilindi (chuqur tahlil)

1. **GitHub tahlili.** [`sarvarbek-zafar`](https://github.com/sarvarbek-zafar) repolari ko'rib chiqildi:
   `TIU_data_analysis/student_habits_performance.csv` → kurator moduli; `Data-Analysis-with-python-study-guide-`
   (`baholar.csv`, EDA/FE/modellashtirish boblari) → jurnal formati va tahlil uslubi; `mohirdev_assignments`
   (klassifikatsiya, churn) → modellar solishtiruvi metodikasi. GitHub'dagi ochiq "student performance" loyihalari va
   ular ishlatadigan to'plamlar solishtirildi; oliy ta'lim uchun eng mosi — **UCI Dropout & Academic Success** (4424 talaba).
2. **Tozalash va mahalliylashtirish.** UCI kodlari o'zbekcha ma'noga aylantirildi (17 yo'nalish, qabul turlari,
   ota-ona ta'limi), semestr baholari 100 ballik shkalaga o'tkazildi.
3. **EDA va statistik testlar.** χ², Kruskal–Uollis, effekt o'lchamlari (Cramér V, ε²), Holm tuzatishi.
4. **Belgilar muhandisligi.** O'zlashtirish ulushi, muvaffaqiyatsiz urinishlar, baho dinamikasi.
5. **Leakage va etika.** 3 ta vaqt bosqichi; makroiqtisodiy belgilar va **jins** olib tashlandi (sifatga ta'sir qilmaydi).
6. **Giperparametrlarni sozlash va solishtiruv:** 7 model × 3 bosqich (Dummy, KNN, Qaror daraxti, Random Forest,
   Gradient Boosting, LogReg ×2), har biri har bosqich uchun `GridSearchCV` / `RandomizedSearchCV` bilan 5-fold CV'da
   sozlangan; keyin sozlangan modellar bir xil CV'da solishtirilgan.
7. **Kalibrovka.** Tanlangan model — og'irliksiz multinomial logistik regressiya + `argmax p/π` qaror qoidasi:
   macro-F1 bo'yicha eng yaxshilar bilan teng, ehtimollari esa eng ishonchli (log-loss, Brier).
8. **Chegara tanlash**, **izohlanuvchanlik** (koeffitsiyentlar, permutatsion muhimlik, lokal izoh),
   **adolatlilik** (jins, yosh, ta'lim shakli kesimida), **xatolar tahlili**.

To'liq tahlil: [`notebooks/7_mavzu_talaba_ozlashtirishi.ipynb`](notebooks/7_mavzu_talaba_ozlashtirishi.ipynb)
(yoki brauzerda: [`reports/7_mavzu_tahlil_hisoboti.html`](reports/7_mavzu_tahlil_hisoboti.html)).

---

## Bir bosishda ishga tushirish (start.bat)

**Windows:** [`start.bat`](https://odcoder23.github.io/7-mavzu-talaba-ozlashtirishi/start.bat) ni yuklab oling va ustiga
ikki marta bosing. Skript o'zi:

1. fayl yonida loyiha bo'lmasa — uni GitHub'dan yuklab oladi (Git shart emas);
2. Python 3.10+ bo'lmasa — Python 3.12 ni o'rnatadi (winget yoki python.org orqali);
3. loyiha ichidagi `.venv` virtual muhitiga kutubxonalarni o'rnatadi (faqat birinchi marta, 3–5 daqiqa);
4. dashboardni ishga tushiradi va brauzerda ochadi: http://localhost:8501

Windows "More info → Run anyway" deb ogohlantirishi mumkin — bu internetdan yuklangan har qanday skript uchun odatiy.
Keyingi safar shu faylni bosish kifoya (bir necha soniya). Qora oynani yopsangiz, dashboard to'xtaydi.

**macOS / Linux:** `bash start.sh` (Python 3.10+ kerak; macOS'da Homebrew bo'lsa, o'zi o'rnatadi).

## Ishga tushirish (istalgan kompyuterda)

Kerak bo'ladi: **Python 3.10+** (python.org; Windows'da o'rnatishda *"Add Python to PATH"* belgisini qo'ying) va **Git**.
Python 3.12 va 3.15 da toza o'rnatish bilan sinovdan o'tgan.

```bash
git clone https://github.com/ODcoder23/7-mavzu-talaba-ozlashtirishi.git
cd 7-mavzu-talaba-ozlashtirishi

python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt          # ~3 daqiqa (bir marta)

streamlit run app/dashboard.py           # dashboard brauzerda ochiladi: http://localhost:8501
```

* Tayyor modellar repoda bor, shuning uchun dashboard darhol ishlaydi. Boshqa scikit-learn versiyasi o'rnatilgan
  bo'lsa, dashboard modellarni o'zi qayta o'qitadi (birinchi ochilishda ~1 daqiqa).
* Windows PowerShell `activate` ga ruxsat bermasa, faollashtirmasdan ishlating:
  `.venv\Scripts\python -m streamlit run app/dashboard.py`
* Modellarni qayta o'qitish: `python -m src.train` (~30 s); giperparametr qidiruvi bilan: `python -m src.train --tune` (~5 daqiqa).
* Notebook: `jupyter notebook notebooks/` yoki VS Code'da oching. Qayta bajarish:
  `jupyter nbconvert --to notebook --execute --inplace notebooks/7_mavzu_talaba_ozlashtirishi.ipynb` (~6 daqiqa).
* Dashboardni to'xtatish: terminalda `Ctrl + C`.

## Dashboard bo'limlari

| Bo'lim | Kim uchun | Nima beradi |
|---|---|---|
| 📊 Umumiy ko'rinish | Dekan | KPI, xavf taqsimoti, yo'nalishlar kesimi, asosiy omillar, bashorat ↔ haqiqat |
| 📋 Xavf ro'yxati | Dekanat | Filtrlar (yo'nalish, daraja, kontrakt qarzdorligi), CSV/Excel yuklab olish |
| 👤 Talaba kartasi | Kurator | Xavf, 3 sinf ehtimoli, "nima uchun?" izohi, amaliy tavsiyalar; qo'lda kiritish formasi |
| 📤 Ommaviy bashorat | Dekanat | O'z CSV faylingizni yuklash (andoza bilan), tekshiruv, natijani yuklab olish |
| 🧑‍🏫 Kurator simulyatori | Kurator | Odatlar → baho toifasi, "qaysi o'zgarish eng ko'p foyda beradi?" |
| 🔬 Model sifati | Hammasi | Bosqichlar, modellar solishtiruvi, chalkashlik matritsasi, kalibrovka, adolatlilik, cheklovlar |

Yon paneldan **bashorat bosqichi** (qabul / 1-semestr / 2-semestr) va **xavf chegaralari** tanlanadi.

## Loyiha tuzilishi

```
7_mavzu/
├── start.bat / start.sh          # bir bosishda ishga tushirish (Windows / macOS, Linux)
├── index.html                    # taqdimot sayti (GitHub Pages)
├── assets/img/                   # sayt uchun grafiklar va dashboard skrinshotlari
├── app/dashboard.py              # Streamlit web-dashboard
├── src/
│   ├── config.py                 # ustun nomlari, kod lug'atlari, bosqichlar, baho shkalasi
│   ├── features.py               # yuklash, tozalash, belgilar muhandisligi, CSV tekshiruvi
│   ├── model.py                  # konveyer, qaror qoidasi, xavf darajasi, izoh, tavsiyalar
│   └── train.py                  # sozlash, o'qitish, baholash, solishtiruv, artefaktlarni saqlash
├── notebooks/7_mavzu_talaba_ozlashtirishi.ipynb   # chuqur tahlil (bajarilgan, natijalar bilan)
├── reports/
│   ├── 7_mavzu_tahlil_hisoboti.html               # notebookning HTML hisoboti
│   └── metrics.json                               # barcha ko'rsatkichlar
├── models/                       # uci_qabul / uci_semestr1 / uci_semestr2 / habits (.joblib)
├── data/
│   ├── raw/                      # manba fayllar (data/README.md ga qarang)
│   ├── demo_kurs.csv             # test to'plami — dashboard demo kursi
│   └── andoza_talabalar.csv      # ommaviy bashorat uchun CSV andoza
└── requirements.txt
```

## O'z OTMingiz ma'lumotida ishlatish

1. Talabalar ma'lumotini (masalan, HEMIS eksportidan) `data/andoza_talabalar.csv` ustunlari formatiga keltiring:
   yo'nalish, qabul turi, yosh, kirish bali, kontrakt/stipendiya holati va har semestr uchun
   yozilgan / o'zlashtirilgan fanlar, urinishlar, o'rtacha baho (100 ballik).
2. Faqat bashorat kerak bo'lsa — dashboard'ning **📤 Ommaviy bashorat** bo'limiga yuklang.
3. Eng to'g'ri yo'l — **o'z ma'lumotingizda qayta o'qitish**: tarixiy talabalar faylini `holat` ustuni bilan
   tayyorlab, `src/features.py` dagi yuklash funksiyasini unga yo'naltiring va `python -m src.train` ni bajaring.

## Cheklovlar

* Model Portugaliya OTMi ma'lumotida o'qitilgan — O'zbekiston OTMida qo'llashdan oldin mahalliy ma'lumotda
  qayta o'qitish va tekshirish zarur.
* "Kontrakt o'z vaqtida to'langan" belgisining o'lchangan sanasi noaniq — qisman natijaning oqibati bo'lishi mumkin.
* "O'qishni davom ettirmoqda" sinfi eng qiyin (F1 ≈ 0.51).
* Kurator moduli simulyatsiya qilingan (sintetik) ma'lumotda o'qitilgan — yo'l-yo'riq sifatida ishlating.
* Natijalar bog'liqlikni ko'rsatadi, sabab-oqibatni emas. Xavf ro'yxati — **yordam berish** uchun, jazolash uchun emas.

## Manbalar

* Realinho V., Machado J., Baptista L., Martins M.V. (2022). *Predicting Student Dropout and Academic Success.*
  Data 7(11):146. https://doi.org/10.3390/data7110146 · UCI: https://doi.org/10.24432/C5MC89 (CC BY 4.0)
* sarvarbek-zafar: [TIU_data_analysis](https://github.com/sarvarbek-zafar/TIU_data_analysis),
  [Data-Analysis-with-python-study-guide-](https://github.com/sarvarbek-zafar/Data-Analysis-with-python-study-guide-),
  [mohirdev_assignments](https://github.com/sarvarbek-zafar/mohirdev_assignments)
* Kleinberg J., Mullainathan S., Raghavan M. (2016). *Inherent Trade-Offs in the Fair Determination of Risk Scores.*
* Chouldechova A. (2017). *Fair prediction with disparate impact.* Big Data 5(2).
