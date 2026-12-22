# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

PARAMETRELER = {
    "lojistik": {"C": 1.0, "max_iter": 1000},
    "rastgele_orman": {"n_estimators": 250, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
    "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.9},
}

MODUL = "hasar"
X, y, gruplar = veri_yukle(MODUL)

kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

adaylar = {
    "Lojistik Regresyon": Pipeline([("on", on_isleme), ("model", LogisticRegression(**PARAMETRELER["lojistik"], random_state=42))]),
    "Rastgele Orman": Pipeline([("on", on_isleme), ("model", RandomForestClassifier(**PARAMETRELER["rastgele_orman"], random_state=42))]),
    "Gradient Boosting": Pipeline([("on", on_isleme), ("model", GradientBoostingClassifier(**PARAMETRELER["gradient_boosting"], random_state=42))]),
}

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {ad: cv_olc(MODUL, m, X, y, gruplar) for ad, m in adaylar.items()}
secilen = max(sonuclar, key=lambda a: sonuclar[a]["accuracy"])
model = adaylar[secilen].fit(X, y)

model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={"on_isleme": "OneHotEncoder + StandardScaler", **PARAMETRELER},
    sinirlar=[
        "Yalnızca dış yüzey çatlak yoğunluğu ve genel yapı parametrelerine dayanır; taşıyıcı sistemdeki iç donatı korozyonunu göremez.",
        "Birbirine komşu hasar seviyeleri arasındaki sınır değerlerde (örneğin orta ve ağır hasar geçişinde) sınıflandırma hatası oluşabilir.",
    ],
)
