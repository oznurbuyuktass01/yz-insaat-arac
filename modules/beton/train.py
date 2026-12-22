# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

PARAMETRELER = {
    "ridge_alpha": 1.0,
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.9, "min_samples_leaf": 2},
    "mlp": {"hidden_layer_sizes": (32, 16), "alpha": 0.01, "learning_rate_init": 0.005, "max_iter": 1000, "early_stopping": True, "random_state": 42},
}

MODUL = "beton"
X, y, gruplar = veri_yukle(MODUL)

sayi = X.columns.tolist()
on_isleme = ColumnTransformer([
    ("sayi", StandardScaler(), sayi),
])

adaylar = {
    "Ridge": Pipeline([("on", on_isleme), ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"]))]),
    "Rastgele Orman": Pipeline([("on", on_isleme), ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=42))]),
    "Gradient Boosting": Pipeline([("on", on_isleme), ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42))]),
    "Yapay Sinir Ağı (MLP)": TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme), ("model", MLPRegressor(**PARAMETRELER["mlp"]))]),
        transformer=StandardScaler()
    ),
}

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {ad: cv_olc(MODUL, m, X, y, gruplar) for ad, m in adaylar.items()}
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
model = adaylar[secilen].fit(X, y)

model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={"on_isleme": "StandardScaler", **PARAMETRELER},
    sinirlar=[
        "Kür sıcaklığı, ortam nemi ve agrega granülometrisi gibi şantiye koşulları veri setinde yer almadığından saha dayanımı farklılık gösterebilir.",
        "Eğitim veri setindeki bağlayıcı oranlarının ve numune yaşının dışındaki özel karışımlarda tahmin hatası artabilir.",
    ],
)
