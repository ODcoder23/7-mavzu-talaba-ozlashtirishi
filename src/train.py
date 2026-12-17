"""
Modellarni o'qitish, baholash va dashboard uchun artefaktlarni saqlash.

Ishga tushirish (loyiha ildizidan):
    python -m src.train            # to'liq: sozlangan parametrlar bilan modellar solishtiruvi (~30 s)
    python -m src.train --tune     # giperparametr qidiruvini ham qayta bajarish (~5 daqiqa)
    python -m src.train --fast     # solishtiruvsiz, tez

Natijalar:
    models/uci_<bosqich>.joblib, models/habits.joblib
    reports/metrics.json
    data/demo_kurs.csv        — test to'plami (model ko'rmagan 885 talaba) dashboard uchun
    data/andoza_talabalar.csv — ommaviy bashorat uchun CSV andoza
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, classification_report,
                             confusion_matrix, f1_score, log_loss, mean_absolute_error, r2_score,
                             roc_auc_score, roc_curve, precision_recall_curve, average_precision_score)
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import make_scorer
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from . import features as F
from . import model as M

warnings.filterwarnings("ignore")
CV = StratifiedKFold(5, shuffle=True, random_state=C.RANDOM_STATE)


def split_uci(df: pd.DataFrame):
    return train_test_split(df, test_size=0.2, stratify=df["holat"], random_state=C.RANDOM_STATE)


# ---------------------------------------------------------------------------
# Baholash yordamchilari
# ---------------------------------------------------------------------------
def multiclass_metrics(y, P, classes, prior) -> dict:
    lab = M.balanced_labels(P, classes, prior)
    d = list(classes).index(C.RISK_CLASS)
    yd = (np.asarray(y) == C.RISK_CLASS).astype(int)
    rep = classification_report(y, lab, labels=classes, output_dict=True, zero_division=0)
    return {
        "macro_f1": f1_score(y, lab, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y, lab),
        "accuracy": float((lab == np.asarray(y)).mean()),
        "roc_auc_ovr": roc_auc_score(y, P, multi_class="ovr", labels=classes),
        "log_loss": log_loss(y, P, labels=classes),
        "dropout_auc": roc_auc_score(yd, P[:, d]),
        "dropout_ap": average_precision_score(yd, P[:, d]),
        "dropout_brier": brier_score_loss(yd, P[:, d]),
        "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in classes},
        "confusion": confusion_matrix(y, lab, labels=classes).tolist(),
    }


def risk_table(y, p_drop, thresholds=M.DEFAULT_THRESHOLDS) -> list[dict]:
    """Har bir xavf darajasida: nechta talaba, ulardan nechtasi haqiqatan tashlab ketgan."""
    lvl = M.risk_level(p_drop, thresholds)
    yd = (np.asarray(y) == C.RISK_CLASS).astype(int)
    out = []
    for L in M.RISK_LEVELS:
        m = lvl == L
        out.append({"daraja": L, "soni": int(m.sum()), "ulush": float(m.mean()),
                    "haqiqiy_tashlash_ulushi": float(yd[m].mean()) if m.any() else None,
                    "qamrab_olingan_tashlovchilar": float(yd[m].sum() / yd.sum())})
    return out


def threshold_curve(y, p_drop) -> list[dict]:
    yd = (np.asarray(y) == C.RISK_CLASS).astype(int)
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        sel = p_drop >= t
        rows.append({"chegara": float(t), "belgilangan_ulush": float(sel.mean()),
                     "precision": float(yd[sel].mean()) if sel.any() else None,
                     "recall": float(yd[sel].sum() / yd.sum())})
    return rows


def calibration_bins(y, p_drop, n=10) -> list[dict]:
    yd = (np.asarray(y) == C.RISK_CLASS).astype(int)
    edges = np.linspace(0, 1, n + 1)
    idx = np.clip(np.digitize(p_drop, edges) - 1, 0, n - 1)
    out = []
    for i in range(n):
        m = idx == i
        if m.any():
            out.append({"oraliq": f"{edges[i]:.1f}–{edges[i+1]:.1f}", "soni": int(m.sum()),
                        "bashorat": float(p_drop[m].mean()), "haqiqat": float(yd[m].mean())})
    return out


def fairness_table(test: pd.DataFrame, p_drop, thresholds=M.DEFAULT_THRESHOLDS) -> list[dict]:
    """Model jinsni ishlatmaydi; shunga qaramay guruhlar bo'yicha xatolar teng taqsimlanganmi?"""
    yd = (test["holat"] == C.RISK_CLASS).astype(int).to_numpy()
    flag = p_drop >= thresholds[0]          # "O'rta" yoki "Yuqori" — e'tibor kerak
    groups = {
        "Jins": test["jins_erkak"].map({1: "Erkak", 0: "Ayol"}),
        "Yosh guruhi": pd.cut(test["yosh"], [0, 20, 25, 100], labels=["≤20", "21–25", "26+"]).astype(str),
        "Ta'lim shakli": test["kunduzgi"].map({1: "Kunduzgi", 0: "Kechki"}),
    }
    rows = []
    for gname, g in groups.items():
        for val in sorted(g.unique()):
            m = (g == val).to_numpy()
            pos, neg = yd[m] == 1, yd[m] == 0
            rows.append({
                "belgi": gname, "guruh": val, "soni": int(m.sum()),
                "haqiqiy_tashlash": float(yd[m].mean()), "ortacha_bashorat": float(p_drop[m].mean()),
                "recall": float(flag[m][pos].mean()) if pos.any() else None,
                "fpr": float(flag[m][neg].mean()) if neg.any() else None,
                "auc": float(roc_auc_score(yd[m], p_drop[m])) if 0 < yd[m].sum() < m.sum() else None,
            })
    return rows


# ---------------------------------------------------------------------------
# Giperparametrlarni sozlash (5-fold CV, faqat o'quv to'plamida)
# ---------------------------------------------------------------------------
def _balanced_macro_f1(y_true, proba):
    """Muvozanatlangan qoida (argmax p/pi) bilan olingan yorliqlarning macro-F1 si."""
    y_true = np.asarray(y_true)
    classes = np.sort(pd.unique(y_true))
    prior = pd.Series(y_true).value_counts(normalize=True).reindex(classes).to_numpy()
    return f1_score(y_true, M.balanced_labels(proba, classes, prior), average="macro")


BALANCED_F1 = make_scorer(_balanced_macro_f1, response_method="predict_proba")

C_GRID = [0.01, 0.03, 0.1, 0.25, 0.5, 1.0, 3.0, 10.0]


def model_specs() -> dict:
    """Solishtiriladigan modellar: baza estimator, qaror qoidasi va qidiruv fazosi.

    qaror = "argmax"            -> model sinf og'irliklari bilan o'qitiladi, sozlash mezoni macro-F1;
    qaror = "muvozanat qoidasi" -> og'irliksiz model + argmax p/pi, sozlash mezoni shu qoidadagi macro-F1
                                   (asosiy model uchun — log-loss, chunki uning ehtimollari mahsulotning o'zi).
    n_iter=None -> to'liq to'r (GridSearchCV), aks holda tasodifiy qidiruv (RandomizedSearchCV).
    """
    rs = C.RANDOM_STATE
    return {
        "Dummy (eng ko'p sinf)": dict(est=DummyClassifier(strategy="most_frequent"), scale=True,
                                      qaror="argmax", space=None, n_iter=None),
        "KNN": dict(est=KNeighborsClassifier(), scale=True, qaror="muvozanat qoidasi",
                    space={"model__n_neighbors": [5, 11, 15, 25, 35, 51, 75],
                           "model__weights": ["uniform", "distance"]}, n_iter=None),
        "Qaror daraxti": dict(est=DecisionTreeClassifier(class_weight="balanced", random_state=rs), scale=False,
                              qaror="argmax",
                              space={"model__max_depth": [3, 4, 5, 6, 8, 10, None],
                                     "model__min_samples_leaf": [1, 5, 10, 20, 40]}, n_iter=None),
        "Random Forest": dict(est=RandomForestClassifier(class_weight="balanced_subsample", random_state=rs, n_jobs=1),
                              scale=False, qaror="argmax",
                              space={"model__n_estimators": [200, 400],
                                     "model__max_depth": [6, 8, 10, 14, None],
                                     "model__min_samples_leaf": randint(1, 15),
                                     "model__max_features": ["sqrt", 0.3, 0.5]}, n_iter=25),
        "Gradient Boosting (HGB)": dict(est=HistGradientBoostingClassifier(class_weight="balanced", random_state=rs),
                                        scale=False, qaror="argmax",
                                        space={"model__learning_rate": loguniform(0.01, 0.2),
                                               "model__max_iter": randint(80, 500),
                                               "model__max_depth": [2, 3, 4, 5, None],
                                               "model__min_samples_leaf": randint(10, 80),
                                               "model__l2_regularization": loguniform(1e-3, 10),
                                               "model__max_features": uniform(0.4, 0.6)}, n_iter=25),
        "LogReg (class_weight=balanced)": dict(est=LogisticRegression(max_iter=5000, class_weight="balanced"),
                                               scale=True, qaror="argmax",
                                               space={"model__C": C_GRID}, n_iter=None),
        # Dashboard'dagi asosiy model: ehtimollari ishlatilgani uchun C log-loss bo'yicha tanlanadi
        "LogReg (kalibrlangan) ✔": dict(est=LogisticRegression(max_iter=5000), scale=True, qaror="muvozanat qoidasi",
                                        space={"model__C": C_GRID}, n_iter=None, scoring="neg_log_loss"),
    }


def _pipe(spec, num, bins, cats):
    return Pipeline([("pre", M.make_preprocessor(num, bins, cats, spec["scale"])), ("model", clone(spec["est"]))])


def tune_models(train: pd.DataFrame, stage: str, verbose: bool = True):
    """Har bir model uchun giperparametr qidiruvi. Qaytaradi: (xulosa jadvali, {model: cv_results DataFrame})."""
    num, bins, cats = F.stage_features(stage)
    X, y = train[num + bins + cats], train["holat"]
    rows, details = [], {}
    for name, spec in model_specs().items():
        if spec["space"] is None:
            continue
        t = time.time()
        scoring = spec.get("scoring") or ("f1_macro" if spec["qaror"] == "argmax" else BALANCED_F1)
        mezon = {"f1_macro": "macro-F1", "neg_log_loss": "−log-loss"}.get(scoring, "macro-F1 (p/π qoidasi)")
        pipe = _pipe(spec, num, bins, cats)
        if spec["n_iter"] is None:
            search = GridSearchCV(pipe, spec["space"], scoring=scoring, cv=CV, n_jobs=-1)
        else:
            search = RandomizedSearchCV(pipe, spec["space"], n_iter=spec["n_iter"], scoring=scoring, cv=CV,
                                        random_state=C.RANDOM_STATE, n_jobs=-1)
        search.fit(X, y)
        best = {k.replace("model__", ""): (round(float(v), 4) if isinstance(v, (float, np.floating)) else
                                            (int(v) if isinstance(v, (np.integer,)) else v))
                for k, v in search.best_params_.items()}
        res = pd.DataFrame(search.cv_results_)
        details[name] = res
        rows.append({"model": name, "qidiruv": "to'r (grid)" if spec["n_iter"] is None else f"tasodifiy ({spec['n_iter']})",
                     "sinovlar": len(res), "mezon": mezon, "eng_yaxshi_ball": search.best_score_,
                     "std": float(res.loc[search.best_index_, "std_test_score"]),
                     "eng_yaxshi_parametrlar": best, "vaqt_s": round(time.time() - t, 1)})
        if verbose:
            print(f"[{stage}] {name:32s} {mezon}={search.best_score_:.4f}  {best}  ({time.time() - t:.0f}s)")
    return pd.DataFrame(rows), details


# Sozlash natijalari: tune_models() chiqishi (random_state=42 bilan takrorlanadi).
# Notebookning 7.1-bo'limi qidiruvni qayta bajaradi va shu qiymatlar bilan mosligini tekshiradi;
# `python -m src.train --tune` esa qidiruvni qayta bajarib, yangi natijadan foydalanadi.
TUNED_PARAMS: dict[str, dict[str, dict]] = {
    "qabul": {
        "KNN": {"n_neighbors": 25, "weights": "uniform"},
        "Qaror daraxti": {"max_depth": 10, "min_samples_leaf": 40},
        "Random Forest": {"max_depth": None, "max_features": 0.3, "min_samples_leaf": 9, "n_estimators": 400},
        "Gradient Boosting (HGB)": {"l2_regularization": 0.4014, "learning_rate": 0.0118, "max_depth": 5,
                                    "max_features": 0.9631, "max_iter": 465, "min_samples_leaf": 73},
        "LogReg (class_weight=balanced)": {"C": 3.0},
        "LogReg (kalibrlangan) ✔": {"C": 0.25},
    },
    "semestr1": {
        "KNN": {"n_neighbors": 25, "weights": "distance"},
        "Qaror daraxti": {"max_depth": 5, "min_samples_leaf": 20},
        "Random Forest": {"max_depth": 8, "max_features": 0.3, "min_samples_leaf": 4, "n_estimators": 400},
        "Gradient Boosting (HGB)": {"l2_regularization": 0.4468, "learning_rate": 0.0254, "max_depth": 3,
                                    "max_features": 0.7406, "max_iter": 270, "min_samples_leaf": 27},
        "LogReg (class_weight=balanced)": {"C": 0.1},
        "LogReg (kalibrlangan) ✔": {"C": 0.5},
    },
    "semestr2": {
        "KNN": {"n_neighbors": 11, "weights": "distance"},
        "Qaror daraxti": {"max_depth": 6, "min_samples_leaf": 20},
        "Random Forest": {"max_depth": None, "max_features": "sqrt", "min_samples_leaf": 7, "n_estimators": 400},
        "Gradient Boosting (HGB)": {"l2_regularization": 0.012, "learning_rate": 0.0208, "max_depth": 4,
                                    "max_features": 0.5939, "max_iter": 175, "min_samples_leaf": 61},
        "LogReg (class_weight=balanced)": {"C": 0.5},
        "LogReg (kalibrlangan) ✔": {"C": 0.25},
    },
}


# ---------------------------------------------------------------------------
# Modellar solishtiruvi (5-fold CV, o'quv to'plamida, sozlangan parametrlar bilan)
# ---------------------------------------------------------------------------
def compare_models(train: pd.DataFrame, stage: str, params: dict | None = None) -> list[dict]:
    num, bins, cats = F.stage_features(stage)
    X, y = train[num + bins + cats], train["holat"]
    classes = sorted(y.unique())
    prior = y.value_counts(normalize=True).reindex(classes).to_numpy()
    params = params if params is not None else TUNED_PARAMS.get(stage, {})
    rows = []
    for name, spec in model_specs().items():
        t = time.time()
        pipe = _pipe(spec, num, bins, cats)
        pipe.set_params(**{f"model__{k}": v for k, v in params.get(name, {}).items()})
        P = cross_val_predict(pipe, X, y, cv=CV, method="predict_proba", n_jobs=-1)
        rule = spec["qaror"]
        lab = np.asarray(classes)[P.argmax(1)] if rule == "argmax" else M.balanced_labels(P, classes, prior)
        d = classes.index(C.RISK_CLASS)
        rows.append({
            "model": name, "qaror": rule, "parametrlar": params.get(name, {}),
            "macro_f1": f1_score(y, lab, average="macro"),
            "balanced_accuracy": balanced_accuracy_score(y, lab),
            "roc_auc_ovr": roc_auc_score(y, P, multi_class="ovr"),
            "log_loss": log_loss(y, np.clip(P, 1e-6, 1)),
            "dropout_recall": float(((lab == C.RISK_CLASS) & (y == C.RISK_CLASS)).sum() / (y == C.RISK_CLASS).sum()),
            "dropout_brier": brier_score_loss((y == C.RISK_CLASS).astype(int), P[:, d]),
            "vaqt_s": round(time.time() - t, 1),
        })
    return rows


# ---------------------------------------------------------------------------
# Asosiy o'qitish
# ---------------------------------------------------------------------------
def train_stage(train: pd.DataFrame, test: pd.DataFrame, stage: str, compare: bool,
                params: dict | None = None) -> M.StageModel:
    num, bins, cats = F.stage_features(stage)
    feats = num + bins + cats
    Xtr, ytr, Xte, yte = train[feats], train["holat"], test[feats], test["holat"]

    gs = GridSearchCV(M.make_uci_pipeline(stage), {"model__C": C_GRID},
                      scoring="neg_log_loss", cv=CV, n_jobs=-1).fit(Xtr, ytr)
    best_C = gs.best_params_["model__C"]
    pipe = M.make_uci_pipeline(stage, best_C)

    classes = sorted(ytr.unique())
    prior = ytr.value_counts(normalize=True).reindex(classes).to_numpy()
    d = classes.index(C.RISK_CLASS)

    P_oof = cross_val_predict(pipe, Xtr, ytr, cv=CV, method="predict_proba", n_jobs=-1)
    pipe.fit(Xtr, ytr)
    P_te = pipe.predict_proba(Xte)
    assert list(pipe.classes_) == classes

    pi = permutation_importance(pipe, Xte, yte, scoring="neg_log_loss", n_repeats=10,
                                random_state=C.RANDOM_STATE, n_jobs=-1)
    imp = sorted([{"belgi": f, "nomi": C.FEATURE_LABELS.get(f, f), "muhimlik": float(m), "std": float(s)}
                  for f, m, s in zip(feats, pi.importances_mean, pi.importances_std)],
                 key=lambda r: -r["muhimlik"])

    # Logistik regressiya koeffitsiyentlari (Tashlab ketgan sinfi uchun, standartlangan belgilar)
    names = pipe.named_steps["pre"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_[d]
    coefs = sorted([{"belgi": n.split("__", 1)[1], "koef": float(c), "odds_nisbati": float(np.exp(c))}
                    for n, c in zip(names, coef)], key=lambda r: -abs(r["koef"]))

    yd_te = (yte == C.RISK_CLASS).astype(int)
    fpr, tpr, _ = roc_curve(yd_te, P_te[:, d])
    prec, rec, _ = precision_recall_curve(yd_te, P_te[:, d])
    step_r = max(1, len(fpr) // 120)
    step_p = max(1, len(prec) // 120)

    metrics = {
        "bosqich": stage, "nomi": C.STAGES[stage]["nomi"], "izoh": C.STAGES[stage]["izoh"],
        "belgilar_soni": len(feats), "C": best_C,
        "train_n": int(len(train)), "test_n": int(len(test)),
        "cv_oof": multiclass_metrics(ytr, P_oof, classes, prior),
        "test": multiclass_metrics(yte, P_te, classes, prior),
        "xavf_jadvali_test": risk_table(yte, P_te[:, d]),
        "chegara_egri_chizigi_oof": threshold_curve(ytr, P_oof[:, d]),
        "kalibrovka_test": calibration_bins(yte, P_te[:, d]),
        "adolat_test": fairness_table(test, P_te[:, d]),
        "muhimlik_test": imp,
        "koeffitsiyentlar": coefs,
        "roc_test": {"fpr": fpr[::step_r].tolist(), "tpr": tpr[::step_r].tolist()},
        "pr_test": {"precision": prec[::step_p].tolist(), "recall": rec[::step_p].tolist()},
    }
    if compare:
        metrics["solishtiruv_cv"] = compare_models(train, stage, params)
    return M.StageModel(stage=stage, pipeline=pipe, classes=classes, prior=prior.tolist(),
                        reference=M.make_reference(train, stage), metrics=metrics)


def train_habits() -> M.HabitsModel:
    h = F.engineer_habits(F.load_habits())
    tr, te = train_test_split(h, test_size=0.2, stratify=h["baho"], random_state=C.RANDOM_STATE)
    X, Xte = tr[F.HABITS_FEATURES], te[F.HABITS_FEATURES]
    gs = GridSearchCV(M.make_habits_classifier(), {"model__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
                      scoring="neg_log_loss", cv=CV, n_jobs=-1).fit(X, tr["baho"])
    clf = M.make_habits_classifier(gs.best_params_["model__C"]).fit(X, tr["baho"])
    reg = M.make_habits_regressor().fit(X, tr["ball"])
    classes = list(clf.classes_)
    prior = tr["baho"].value_counts(normalize=True).reindex(classes).to_numpy()
    P = clf.predict_proba(Xte)
    lab = M.balanced_labels(P, classes, prior)
    q = classes.index(C.GRADE_ORDER[0])
    yq = (te["baho"] == C.GRADE_ORDER[0]).astype(int)
    pred_ball = reg.predict(Xte)
    coefs = reg.named_steps["model"].coef_
    rep = classification_report(te["baho"], lab, labels=C.GRADE_ORDER, output_dict=True, zero_division=0)
    metrics = {
        "train_n": int(len(tr)), "test_n": int(len(te)), "C": gs.best_params_["model__C"],
        "macro_f1": f1_score(te["baho"], lab, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(te["baho"], lab),
        "roc_auc_ovr": roc_auc_score(te["baho"], P, multi_class="ovr", labels=classes),
        "qoniqarsiz_auc": roc_auc_score(yq, P[:, q]),
        "qoniqarsiz_recall": float(((lab == C.GRADE_ORDER[0]) & (yq == 1)).sum() / yq.sum()),
        "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in C.GRADE_ORDER},
        "confusion": confusion_matrix(te["baho"], lab, labels=C.GRADE_ORDER).tolist(),
        "ball_mae": mean_absolute_error(te["ball"], pred_ball),
        "ball_r2": r2_score(te["ball"], pred_ball),
        # "1 birlik o'zgarsa ball qanchaga o'zgaradi" (standartlashtirishni qaytarib)
        "ball_tasiri": sorted([{"belgi": f, "nomi": C.HABITS_LABELS.get(f, f),
                                "bir_birlikka": float(c / s)}
                               for f, c, s in zip(F.HABITS_FEATURES, coefs, reg.named_steps["sc"].scale_)],
                              key=lambda r: -abs(r["bir_birlikka"])),
        "medianlar": {f: float(h[f].median()) for f in F.HABITS_FEATURES},
    }
    return M.HabitsModel(classifier=clf, regressor=reg, classes=classes, prior=prior.tolist(), metrics=metrics)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def fit_models() -> tuple[dict[str, M.StageModel], M.HabitsModel]:
    """Modellarni fayl yozmasdan, xotirada o'qitish (dashboard saqlangan modelni ocholmasa ishlatadi)."""
    train, test = split_uci(F.load_uci())
    return {s: train_stage(train, test, s, compare=False) for s in C.STAGES}, train_habits()


def main(compare: bool = True, tune: bool = False):
    t0 = time.time()
    C.MODELS.mkdir(exist_ok=True)
    C.REPORTS.mkdir(exist_ok=True)
    df = F.load_uci()
    train, test = split_uci(df)
    report = {"data": {"jami": int(len(df)), "sinflar": df["holat"].value_counts().to_dict()}, "bosqichlar": {}}
    tuning = {}
    for stage in C.STAGES:
        t = time.time()
        params = None
        if tune:
            summary, _ = tune_models(train, stage)
            params = {r["model"]: r["eng_yaxshi_parametrlar"] for _, r in summary.iterrows()}
            tuning[stage] = summary.drop(columns=["vaqt_s"]).to_dict("records")
        sm = train_stage(train, test, stage, compare, params)
        joblib.dump(sm, C.MODELS / f"uci_{stage}.joblib")
        report["bosqichlar"][stage] = sm.metrics
        m = sm.metrics["test"]
        print(f"[{stage:9s}] C={sm.metrics['C']:<5} test macro-F1={m['macro_f1']:.3f}  ROC-AUC={m['roc_auc_ovr']:.3f}  "
              f"tashlash AUC={m['dropout_auc']:.3f}  log-loss={m['log_loss']:.3f}  ({time.time() - t:.0f}s)")
    hm = train_habits()
    joblib.dump(hm, C.MODELS / "habits.joblib")
    report["odatlar"] = hm.metrics
    print(f"[odatlar  ] test macro-F1={hm.metrics['macro_f1']:.3f}  ROC-AUC={hm.metrics['roc_auc_ovr']:.3f}  "
          f"ball MAE={hm.metrics['ball_mae']:.2f}")

    if tuning:
        (C.REPORTS / "tuning.json").write_text(json.dumps(_jsonable(tuning), ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    (C.REPORTS / "metrics.json").write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=1), encoding="utf-8")
    demo = test.drop(columns=["ishsizlik", "inflyatsiya", "yaim"]).sort_values("talaba_id")
    demo.to_csv(C.ROOT / "data" / "demo_kurs.csv", index=False, encoding="utf-8-sig")
    demo[F.FRIENDLY_COLS].head(25).to_csv(C.ROOT / "data" / "andoza_talabalar.csv", index=False, encoding="utf-8-sig")
    print(f"Tayyor: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="modellar solishtiruvisiz")
    ap.add_argument("--tune", action="store_true", help="giperparametr qidiruvini qayta bajarish (~5 daqiqa)")
    args = ap.parse_args()
    main(compare=not args.fast, tune=args.tune)
