"""Проверка решения: модель предсказывает данные, которых ты не видел, и мы сравниваем с порогом заказчика.

«Скрытые» данные лежат в папке задачи открыто. Это не защита, а честное слово: не подглядывай,
иначе проверка покажет то, чего модель не умеет.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


def load_task(task_dir: str | Path = ".") -> dict:
    return json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8"))


def load_hidden(task_dir: str | Path = ".") -> pd.DataFrame:
    return pd.read_csv(Path(task_dir) / "data" / "hidden.csv")


def mape(y_true, y_pred) -> float:
    """Средняя ошибка в процентах от настоящей цены."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_pred - y_true) / y_true) * 100)


def check(model, prepare: Callable[[pd.DataFrame], pd.DataFrame], task_dir: str | Path = ".") -> float:
    """model: обученная модель sklearn с методом predict.
    prepare: та же функция, которой ты готовил признаки для обучения.
    Печатает вердикт заказчика и возвращает ошибку в процентах."""
    task = load_task(task_dir)
    hidden = load_hidden(task_dir)
    y = hidden[task["target"]]
    try:
        pred = model.predict(prepare(hidden.drop(columns=[task["target"]])))
    except Exception as e:  # понятное сообщение вместо стены трейсбека
        print(f"❌ Модель не смогла предсказать скрытые данные: {e}")
        print("   Проверь, что prepare() делает с новыми данными то же, что при обучении.")
        raise
    err = mape(y, pred)
    limit = task["limit_mape"]
    if err <= limit:
        print(f"✅ Зачтено. Ошибка {err:.1f}% при допуске {limit}%. {task['ok']}")
    else:
        print(f"🟡 Пока нет. Ошибка {err:.1f}%, заказчик ждёт не больше {limit}%.")
        for hint in task["hints"]:
            print(f"   • {hint}")
    return err
