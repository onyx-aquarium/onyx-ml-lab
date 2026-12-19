"""Собирает task.ipynb и solution.ipynb задачи 01 из ячеек ниже. Правь здесь, не в ноутбуке.
    uv run python tasks/01-flat-price/_build/build_notebooks.py
"""
import sys
from pathlib import Path

import nbformat as nbf

sys.stdout.reconfigure(encoding="utf-8")
TASK = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

FLAT = """# Объявление, которого модель не видела: двушка в панельке, ~10 км от центра
flat = pd.DataFrame([dict(area=50.0, kitchen_area=8.0, rooms=2, level=6, levels=12, building_type=1,
                          new_building=0, geo_lat=55.676949, geo_lon=37.693252, dist_km=9.68)])
ASKING = 11_800_000
print(f"Продавец просит {ASKING/1e6:.1f} млн ₽")"""

head = [
    md("""# Задача 01. Сколько стоит квартира

**Заказ.** Агентство недвижимости: «Продавцы называют цену на глаз. Нужна модель, которая оценит квартиру по описанию. Ошибка в среднем больше 18 % — клиенты не поверят».

Запускай ячейки сверху вниз: **Shift+Enter**. Уровни:
- 🟢 **Запусти** — всё готово, меняй числа и смотри;
- 🟡 **Допиши** — ячейки с `# TODO`;
- 🔴 **Бонус** — обгони случайный лес.

Данные: объявления Москвы за 2019 год, подробно в `data/SOURCE.md`."""),
    code("""import sys; sys.path.insert(0, "../..")  # чтобы найти папку lab
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from lab import check, mape
from lab.plot import style, ACCENT, INK, MUTED
style()

data = pd.read_csv("data/train.csv")
data.head()"""),
    md("""## 🟢 1. Посмотри на данные

Каждая точка — одно объявление. По горизонтали площадь, по вертикали цена. Цвет — расстояние до центра."""),
    code("""fig, ax = plt.subplots()
from matplotlib.colors import LinearSegmentedColormap
near_far = LinearSegmentedColormap.from_list("near_far", [ACCENT, "#5fb3ff"])  # жёлтый центр, голубая окраина
sc = ax.scatter(data.area, data.price / 1e6, c=data.dist_km, cmap=near_far, s=4, alpha=.6)
fig.colorbar(sc, label="км до центра")
ax.set(xlabel="площадь, м²", ylabel="цена, млн ₽", xlim=(0, 200), ylim=(0, 80))
plt.show()"""),
    md("""Одна и та же площадь стоит очень по-разному: жёлтые точки (центр) выше голубых (окраина). Запомни это.

Модель учится на одной части данных, а проверяем её на другой. Иначе она может просто запомнить ответы."""),
    code("""fit_part, valid_part = train_test_split(data, test_size=0.2, random_state=0)
print(f"учим на {len(fit_part)}, проверяем на {len(valid_part)}")"""),
    md("""## 🟢 2. Первая модель: прямая по площади

Самая простая модель: цена = a + b × площадь. Компьютер сам подбирает a и b так, чтобы прямая прошла как можно ближе ко всем точкам."""),
    code("""line = LinearRegression().fit(fit_part[["area"]], fit_part.price)
a, b = line.intercept_, line.coef_[0]
print(f"цена = {a/1e6:.2f} млн + {b/1e3:.0f} тыс. × площадь")

x = np.linspace(10, 200, 100)
fig, ax = plt.subplots()
ax.scatter(data.area, data.price / 1e6, s=4, alpha=.25, color=MUTED)
ax.plot(x, (a + b * x) / 1e6, color=ACCENT, lw=3)
ax.set(xlabel="площадь, м²", ylabel="цена, млн ₽", xlim=(0, 200), ylim=(-10, 80))
plt.show()"""),
    code(FLAT + """
print(f"Прямая говорит: {line.predict(flat[['area']])[0]/1e6:.1f} млн ₽")"""),
    md("""🟢 **Поиграй.** Поменяй площадь и посмотри, что скажет прямая. Особенно на маленькой студии."""),
    code("""area = 20  # ← поменяй
print(f"{area} м² по прямой: {(a + b * area)/1e6:.2f} млн ₽")"""),
    md("""## 🟢 3. Насколько она ошибается

Для каждой квартиры из проверочной части считаем, насколько промахнулась модель, в процентах от настоящей цены, и берём среднее."""),
    code("""pred = line.predict(valid_part[["area"]])
print(f"средняя ошибка: {mape(valid_part.price, pred):.1f} %   (заказчик ждёт ≤ 18 %)")

fig, ax = plt.subplots()
s = valid_part.sample(60, random_state=1)
p = line.predict(s[["area"]])
ax.vlines(s.area, s.price / 1e6, p / 1e6, color="#ff6a5c", lw=1.5)
ax.scatter(s.area, s.price / 1e6, s=18, color=INK, zorder=3)
ax.plot(x, (a + b * x) / 1e6, color=ACCENT, lw=3)
ax.set(xlabel="площадь, м²", ylabel="цена, млн ₽", xlim=(0, 150), ylim=(-5, 50), title="красное — ошибка на каждой квартире")
plt.show()"""),
    md("""**Проблема.** Прямая знает только площадь и ничего не знает о том, *где* квартира. А ещё она уходит в минус на маленьких площадях: студия у неё стоит меньше нуля.

## 🟡 4. Допиши: сделай модель лучше

Две вещи можно поменять:
1. **Признаки** — какие столбцы видит модель. Список: `area, kitchen_area, rooms, level, levels, building_type, new_building, geo_lat, geo_lon, dist_km`.
2. **Алгоритм** — вместо прямой можно взять дерево решений: `from sklearn.tree import DecisionTreeRegressor`."""),
]

todo = [
    code("""FEATURES = ["area"]  # TODO: добавь признаки, которые, по-твоему, влияют на цену

def prepare(df):
    return df[FEATURES]

model = LinearRegression()  # TODO: попробуй DecisionTreeRegressor(max_depth=10, random_state=0)
model.fit(prepare(fit_part), fit_part.price)
print(f"средняя ошибка: {mape(valid_part.price, model.predict(prepare(valid_part))):.1f} %")"""),
]
solution = [
    code("""from sklearn.tree import DecisionTreeRegressor
FEATURES = ["area", "kitchen_area", "rooms", "level", "levels", "building_type", "new_building", "geo_lat", "geo_lon", "dist_km"]

def prepare(df):
    return df[FEATURES]

model = DecisionTreeRegressor(max_depth=10, random_state=0)
model.fit(prepare(fit_part), fit_part.price)
print(f"средняя ошибка: {mape(valid_part.price, model.predict(prepare(valid_part))):.1f} %")"""),
    md("""Прямая с теми же признаками упирается примерно в 20 %: цена метра падает с расстоянием до центра не по прямой. Дерево делит квартиры на группы (ближе или дальше, больше или меньше) и в каждой берёт свою цену, поэтому ему не нужна прямая.

На проверочной части у дерева выходит около 18 %, а при сдаче его учат на всех данных, и на скрытых ошибка меньше. Больше примеров — точнее модель."""),
]

tail = [
    md("""## ✅ 5. Сдай заказчику

`check()` берёт 4000 объявлений, которых модель не видела (`data/hidden.csv`, не подглядывай), и сравнивает с допуском."""),
    code("""model.fit(prepare(data), data.price)  # перед сдачей учим на всех данных
check(model, prepare);"""),
    code("""print(f"Продавец просит {ASKING/1e6:.1f} млн, твоя модель говорит {model.predict(prepare(flat))[0]/1e6:.1f} млн")"""),
    md("""## 🔴 Бонус

Случайный лес из блока ниже ошибается на скрытых данных примерно на 12,6 %. Обгонишь его? Можно менять признаки, придумывать новые (например, цену метра рядом), подбирать настройки.

## 🔭 Забегая вперёд

Вот как с той же задачей справляются другие алгоритмы. Каждый разберём в своей задаче, а пока просто посмотри на таблицу. Алгоритм меняется одной строкой."""),
    code("""import time
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALL = ["area", "kitchen_area", "rooms", "level", "levels", "building_type", "new_building", "geo_lat", "geo_lon", "dist_km"]
others = {
    "прямая (эта задача)": LinearRegression(),
    "дерево решений (разберём дальше)": DecisionTreeRegressor(max_depth=10, random_state=0),
    "k ближайших соседей (разберём дальше)": make_pipeline(StandardScaler(), KNeighborsRegressor(10)),
    "случайный лес (разберём дальше)": RandomForestRegressor(200, n_jobs=-1, random_state=0),
    "градиентный бустинг (разберём дальше)": HistGradientBoostingRegressor(random_state=0),
}
rows = []
for name, m in others.items():
    t0 = time.time(); m.fit(fit_part[ALL], fit_part.price)
    rows.append((name, mape(valid_part.price, m.predict(valid_part[ALL])), time.time() - t0))
pd.DataFrame(rows, columns=["алгоритм", "ошибка, %", "обучение, с"]).round(1)"""),
]

for name, body in [("task.ipynb", head + todo + tail), ("solution.ipynb", head + solution + tail)]:
    nb = nbf.v4.new_notebook(cells=body, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}})
    nbf.write(nb, TASK / name)
    print("записан", name)
