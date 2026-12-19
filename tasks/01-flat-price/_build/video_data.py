"""Числа и кривые для ролика flat-price. Пишет JSON рядом с роликом.
    uv run python tasks/01-flat-price/_build/video_data.py <путь к out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

sys.stdout.reconfigure(encoding="utf-8")
T = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(T.parents[1]))
from lab.check import mape  # noqa: E402

train, hidden = pd.read_csv(T / "data/train.csv"), pd.read_csv(T / "data/hidden.csv")
ALL = ["area", "kitchen_area", "rooms", "level", "levels", "building_type", "new_building", "geo_lat", "geo_lon", "dist_km"]
fit, valid = train_test_split(train, test_size=0.2, random_state=0)  # как в task.ipynb

line = LinearRegression().fit(fit[["area"]], fit.price)
sample = valid.sample(60, random_state=1)  # те же 60 точек, что на графике ноутбука

# Ошибки на скрытых данных: модели учатся на всём train, как при сдаче check()
scores = {}
models = {
    "прямая": (LinearRegression(), ["area"]),
    "дерево": (DecisionTreeRegressor(max_depth=10, random_state=0), ALL),
    "соседи": (make_pipeline(StandardScaler(), KNeighborsRegressor(10)), ALL),
    "лес": (RandomForestRegressor(200, n_jobs=-1, random_state=0), ALL),
    "бустинг": (HistGradientBoostingRegressor(random_state=0), ALL),
}
for name, (m, F) in models.items():
    m.fit(train[F], train.price)
    scores[name] = round(mape(hidden.price, m.predict(hidden[F])), 1)
flat = pd.DataFrame([dict(area=50.0, kitchen_area=8.0, rooms=2, level=6, levels=12, building_type=1, new_building=0,
                          geo_lat=55.676949, geo_lon=37.693252, dist_km=9.68)])
tree_flat = float(models["дерево"][0].predict(flat[ALL])[0])
# Путь двушки по зачтённому дереву: признак, порог, куда пошли, сколько квартир train осталось после ответа
tr, node, path = models["дерево"][0].tree_, 0, []
while tr.children_left[node] != -1:
    f, th = ALL[tr.feature[node]], float(tr.threshold[node])
    left = float(flat.iloc[0][f]) <= th
    node = tr.children_left[node] if left else tr.children_right[node]
    path.append({"f": f, "th": th, "le": bool(left), "n": int(tr.n_node_samples[node]), "mean": float(tr.value[node][0][0])})

# Для картинки: модели по двум признакам (площадь, расстояние), кривая цены по площади на двух расстояниях.
# В ролике подписано «упрощённо»: таблица ошибок выше считается по всем признакам.
grid = np.arange(14, 151, 1.0)
def curves(m, dists=(3.0, 14.0)):
    m.fit(train[["area", "dist_km"]], train.price)
    return {str(d): [round(float(v)) for v in m.predict(pd.DataFrame({"area": grid, "dist_km": d}))] for d in dists}
pic = {
    "дерево3": curves(DecisionTreeRegressor(max_depth=3, random_state=0)),
    "соседи": curves(make_pipeline(StandardScaler(), KNeighborsRegressor(30))),
    "лес": curves(RandomForestRegressor(200, max_depth=8, n_jobs=-1, random_state=0)),
    "бустинг": curves(HistGradientBoostingRegressor(random_state=0)),
}
ppm = train.price / train.area
out = {
    "line": {"a": float(line.intercept_), "b": float(line.coef_[0])},
    "sample": [[float(r.area), float(r.price), float(line.predict(pd.DataFrame({"area": [r.area]}))[0])] for r in sample.itertuples()],
    "scores_hidden": scores,
    "tree_flat": tree_flat, "path": path,
    "ppm_center": float(ppm[train.dist_km < 3].median()), "ppm_edge": float(ppm[train.dist_km >= 14].median()),
    "grid": grid.tolist(), "curves": pic,
}
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(scores, "дерево для двушки", round(tree_flat / 1e6, 2), "млн", "метр", round(out["ppm_center"]), round(out["ppm_edge"]))
