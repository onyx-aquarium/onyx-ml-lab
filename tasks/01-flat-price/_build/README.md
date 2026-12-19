# Сборка задачи (для авторов)

Зрителю эта папка не нужна. Команды из корня репозитория:

- `uv run python tasks/01-flat-price/_build/make_data.py` — данные из исходника `source/0000.parquet` (скачать с Hugging Face, ссылка в `../data/SOURCE.md`)
- `uv run python tasks/01-flat-price/_build/build_notebooks.py` — `task.ipynb` и `solution.ipynb`
- `uv run python tasks/01-flat-price/_build/explore.py` — замеры всех алгоритмов
