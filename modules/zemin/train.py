# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

PARAMETRELER = {
    "lojistik": {"C": 1.0, "class_weight": "balanced", "max_iter": 1000},
    "rastgele_orman": {"n_estimators": 250, "max_depth": 8, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced"},
    "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.9},
}

MODUL = "zemin"
X, y, gruplar = veri_yukle(MODUL)

sayi = X.columns.tolist()
on_isleme = ColumnTransformer([
    ("sayi", StandardScaler(), sayi),
])

adaylar = {
    "Lojistik Regresyon": Pipeline([("on", on_isleme), ("model", LogisticRegression(**PARAMETRELER["lojistik"], random_state=42))]),
    "Rastgele Orman": Pipeline([("on", on_isleme), ("model", RandomForestClassifier(**PARAMETRELER["rastgele_orman"], random_state=42))]),
    "Gradient Boosting": Pipeline([("on", on_isleme), ("model", GradientBoostingClassifier(**PARAMETRELER["gradient_boosting"], random_state=42))]),
}

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {ad: cv_olc(MODUL, m, X, y, gruplar) for ad, m in adaylar.items()}
gecerli = [a for a in sonuclar if sonuclar[a]["recall_pozitif"] >= 0.65] or list(sonuclar)
secilen = max(gecerli, key=lambda a: (sonuclar[a]["accuracy"], sonuclar[a]["recall_pozitif"]))
model = adaylar[secilen].fit(X, y)

model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={"on_isleme": "StandardScaler", **PARAMETRELER},
    sinirlar=[
        "Model yalnızca standart penetrasyon (SPT) ve temel gerilme parametrelerini kullanır; kil içeriği ve plastisite indisi gibi detayları içermez.",
        "Yeraltı su seviyesinin mevsimsel olarak hızlı değiştiği veya tabakalı heterojen zemin profillerinde tahmin güvenilirliği azalır.",
    ],
)
