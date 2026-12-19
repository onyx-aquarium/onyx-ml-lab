"""Собирает данные задачи 01 из исходного набора объявлений.

Исходник: Russia Real Estate 2018-2021 (Daniilak), часть 0000.parquet с Hugging Face,
лицензия AGPL-3.0 (страница набора на Kaggle). Положи файл в _build/source/ этой задачи и запусти из корня репозитория:
    uv run python tasks/01-flat-price/_build/make_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")  # консоль Windows по умолчанию не печатает кириллицу
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data"
CENTER = 55.7539, 37.6208  # Красная площадь
RADIUS_KM, YEAR, ROWS, SEED = 17, "2019", 20_000, 7


def dist_km(lat, lon):
    return np.hypot((lat - CENTER[0]) * 111.2, (lon - CENTER[1]) * 111.2 * np.cos(np.radians(CENTER[0])))


d = pd.read_parquet(HERE / "source" / "0000.parquet")
d["dist_km"] = dist_km(d.geo_lat, d.geo_lon).round(2)
m = d[(d.dist_km < RADIUS_KM) & (d.date.str[:4] == YEAR)].copy()
raw = len(m)

# Явный мусор ввода на сайтах. Каждое правило записано, чтобы его можно было оспорить.
m = m[m.price.between(1_500_000, 300_000_000)]          # отрицательные и «за 1 рубль»
m = m[m.area.between(12, 400)]                           # «квартиры» на 1 м² и на 5200 м²
m = m[(m.kitchen_area >= 2) & (m.kitchen_area < m.area * 0.6)]
m = m[m.rooms >= -1]                                     # -1 студия, -2 не описано в наборе
m = m[(m.level >= 1) & (m.level <= m.levels)]
ppm = m.price / m.area
m = m[ppm.between(50_000, 3_000_000)]                    # цена за метр вне разумного
m = m.drop_duplicates(subset=["price", "area", "level", "levels", "geo_lat", "geo_lon"])
clean = len(m)

m["new_building"] = (m.object_type != 1).astype(int)    # в наборе 1 вторичка, 11 новостройка
cols = ["price", "area", "kitchen_area", "rooms", "level", "levels", "building_type", "new_building", "geo_lat", "geo_lon", "dist_km"]
m = m[cols].sample(n=ROWS, random_state=SEED).reset_index(drop=True)
hidden = m.sample(frac=0.2, random_state=SEED)
train = m.drop(hidden.index)

OUT.mkdir(parents=True, exist_ok=True)
train.to_csv(OUT / "train.csv", index=False)
hidden.to_csv(OUT / "hidden.csv", index=False)
print(f"Москва {YEAR}, до {RADIUS_KM} км от центра: {raw} объявлений, после чистки {clean}, взяли {ROWS}")
print(f"train {len(train)}, hidden {len(hidden)}, медиана цены {m.price.median():,.0f} ₽")
