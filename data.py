"""Датасеты GluonTS и хронологическое разбиение, без перемешивания будущего."""
import copy
import json
from itertools import islice

import numpy as np
import torch
from gluonts.dataset.repository.datasets import get_dataset
from gluonts.dataset.loader import TrainDataLoader
from gluonts.dataset.split import OffsetSplitter
from gluonts.time_feature import time_features_from_frequency_str
from gluonts.torch.batchify import batchify
from gluonts.transform import (Chain, AsNumpyArray, AddObservedValuesIndicator, AddTimeFeatures)

from model import ForecastModel  # добавляет author_code в путь импорта
from settings import ROOT
from tsflow.utils.util import ConcatDataset, create_splitter
from tsflow.utils.variables import get_lags_for_freq


def load_data(config, model):
    dataset = get_dataset(config["dataset_name"], path=ROOT / "data")
    horizon = model.net.prediction_length
    if dataset.metadata.prediction_length != horizon:
        raise ValueError("Горизонт датасета не совпадает с конфигом")
    all_train = list(dataset.train)
    rolls = len(dataset.test) // len(all_train)
    if rolls < 1 or len(dataset.test) % len(all_train):
        raise ValueError("Неожиданное число rolling test windows")
    limit = config["train_series_limit"]
    past = max(model.net.context_length + max(model.net.lags_seq), model.net.prior_context_length)
    fixed_history = config.get("fixed_history")
    if fixed_history and past != fixed_history:
        raise ValueError("Контекст модели не совпадает с фиксированной предысторией")
    # Первые ряды M4 бывают короче lag-контекста. Для smoke выбираем первые
    # подходящие ряды, а не уменьшаем контекст авторской модели.
    if fixed_history:
        selected = [entry for entry in all_train
                    if len(entry["target"]) >= past + horizon * (rolls + 1)]
        if limit:
            selected = selected[:limit]
    elif limit:
        # Один и тот же поднабор для всех prior, режимов и абляций.
        # Иначе no_lags мог бы оцениваться на других коротких рядах M4.
        freq = config["model"]["frequency"]
        selection_past = max(past, horizon + max(get_lags_for_freq(freq)),
                             336 if freq == "H" else 210, 7 * horizon)
        selected = [entry for entry in all_train
                    if len(entry["target"]) >= selection_past + horizon * (rolls + 1)][:limit]
    else:
        selected = all_train
    train_split, validation = OffsetSplitter(offset=-horizon * rolls).split(selected)
    train = list(train_split)
    val = list(ConcatDataset(validation.generate_instances(horizon, rolls)))

    def key(entry):
        value = entry.get("item_id", entry.get("feat_static_cat", [None])[0])
        return str(value)

    scale_by_key = {}
    for i, entry in enumerate(train):
        scale = max(float(np.nanmean(entry["target"])), 0.01)
        if not np.isfinite(scale):
            raise ValueError("В обучающем ряду нет наблюдений")
        scale_by_key[key(entry)] = scale

    transform = Chain([
        AsNumpyArray(field="target", expected_ndim=1),
        AddObservedValuesIndicator(target_field="target", output_field="observed_values"),
        AddTimeFeatures(start_field="start", target_field="target", output_field="time_feat",
                        time_features=time_features_from_frequency_str(dataset.metadata.freq),
                        pred_length=horizon),
    ])

    def prepare(entries, is_train=False, max_items=None):
        prepared = []
        for entry in entries:
            entry = copy.deepcopy(entry)
            k = key(entry)
            if k not in scale_by_key:
                # В старых NIPS-архивах ID тестовых окон нумеруются сквозным образом.
                if k.isdigit():
                    k = key(all_train[int(k) % len(all_train)])
                if k not in scale_by_key:
                    if limit or fixed_history:
                        continue
                    raise ValueError(f"Не удалось найти train scale для ряда {key(entry)}")
            entry["mean"] = np.array([scale_by_key[k]], dtype=np.float32)
            prepared.append(entry)
            if max_items is not None and len(prepared) >= max_items:
                break
        return list(transform.apply(prepared, is_train=is_train))

    eval_limit = config["evaluation"]["limit"]
    train, val, test = (prepare(train, True), prepare(val, max_items=eval_limit),
                        prepare(dataset.test, max_items=eval_limit))
    eligible = [entry for entry in train if len(entry["target"]) >= past + horizon]
    if not eligible or not val or not test:
        raise ValueError("Нет подходящих рядов: проверь длину контекста и ограничения smoke")
    metadata = {"dataset": config["dataset_name"], "train_series": len(train),
                "eligible_train_series": len(eligible), "validation_windows": len(val),
                "test_windows": len(test), "rolling_windows": rolls,
                "past_length": past, "horizon": horizon,
                "fixed_history": fixed_history,
                "train_ids": [key(entry) for entry in eligible],
                "test_ids": [key(entry) for entry in test],
                "scale": ("local context mean (network); training-prefix mean is stored but unused"
                          if fixed_history else "mean of training prefix only, clipped at 0.01")}
    return eligible, val, test, metadata


def train_loader(data, config, model):
    past = max(model.net.context_length + max(model.net.lags_seq), model.net.prior_context_length)
    return TrainDataLoader(
        data, batch_size=config["training"]["batch_size"],
        stack_fn=batchify,
        transform=create_splitter(past, model.net.prediction_length, "train"),
        num_batches_per_epoch=config["training"]["batches"], shuffle_buffer_length=1000,
    )


def evaluation_batches(data, model, batch_size):
    past = max(model.net.context_length + max(model.net.lags_seq), model.net.prior_context_length)
    splitter = create_splitter(past, model.net.prediction_length, "val")
    iterator = iter(splitter.apply(data, is_train=False))
    while True:
        entries = list(islice(iterator, batch_size))
        if not entries:
            break
        yield to_device(batchify(entries), model.net.device)


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def checkpoint_validation(data, config):
    """Равномерно распределённые фиксированные окна; test сюда не попадает."""
    limit = config["evaluation"].get("checkpoint_val_limit")
    if limit and len(data) > limit:
        return [data[i] for i in np.linspace(0, len(data) - 1, limit, dtype=int)]
    return data


def restrict_history(entries, length, horizon):
    """Оставить последние L наблюдений перед метками H, сохранив даты и признаки."""
    result = []
    for entry in entries:
        cut = max(0, len(entry["target"]) - length - horizon)
        e = dict(entry)
        e["start"] = entry["start"] + cut
        for key in ["target", "observed_values", "time_feat", "feat_dynamic_real"]:
            if key in entry:
                e[key] = entry[key][..., cut:]
        result.append(e)
    return result
