# Детектор сгенерированного веб-текста

Классификатор определяет, написан веб-текст человеком (`0`) или LLM (`1`). Вход: UTF-8 JSONL с полями `id` и `text` (или parquet с теми же колонками). Выход: CSV `id,score,pred`. Колонка `score` содержит сырой скор решения без калибровки вероятности (может быть отрицательным; на `public` значения лежат от -8.85 до 5.13): чем выше `score`, тем сильнее сигнал генерации. Метка `pred = 1` ставится при `score >= threshold` по порогу, сохраненному в `weights/detector.joblib` (около `0.10656`, точное значение `0.10656109528563723`).

Основные материалы: [отчет](REPORT.md), [карточка данных](DATA_CARD.md), [таблица долей Common Crawl](cc_share.csv), [задание](https://docs.google.com/document/d/1b9TwmlMdw-5nM6za_UOgJqbkq5CmkgUEwfKeB8PyVLo/edit), [исходная раздача](https://drive.google.com/drive/folders/1ZUaKYoCDNjFp4iaxyY7tbgSiGPFEnSTo).

## Разметка закрытой выборки

Для инференса нужны Python 3.11, CPU (GPU и CUDA не требуются) и 4 ГБ свободной RAM (фактический пик памяти 1318-1785 МиБ). Интернет нужен только для установки пакетов и скачивания весов, внешние API при разметке не вызываются.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

На Linux при желании можно сначала поставить CPU-сборку PyTorch:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
```

### Веса

Каталог `weights/` (около 470 МБ) исключен из git и приложен к релизу `v1.0.0` архивом `weights.zip`. Внутри лежат `weights/detector.joblib` и замороженный энкодер [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) в `weights/e5/`. При запуске модель читается только с диска.

Прямая ссылка: <https://github.com/veseluhha/web-text-detector/releases/download/v1.0.0/weights.zip>

Скачивание при публичном доступе:

```bash
curl -L -o weights.zip https://github.com/veseluhha/web-text-detector/releases/download/v1.0.0/weights.zip
```

Или из приватного репозитория при наличии доступа:

```bash
gh release download v1.0.0 --repo veseluhha/web-text-detector --pattern weights.zip
```

Распаковка и проверка файлов из корня репозитория:

```bash
unzip weights.zip
ls weights/detector.joblib weights/e5/model.safetensors
```

В офлайн-архиве `Veselova_VS_NLP_web_text_detector.zip` каталог `weights/` уже лежит рядом с кодом. Оттуда же его можно скопировать в клон:

```bash
unzip Veselova_VS_NLP_web_text_detector.zip 'web_text_detector/weights/*' -d scratch/wtd
cp -R scratch/wtd/web_text_detector/weights ./weights
```

### Запуск и проверка

Команды выполняются из корня репозитория:

```bash
python predict.py --input input.jsonl --output predictions.csv
```

Самопроверка на примере курса и на публичной выборке:

```bash
python predict.py --input data/sample_input.jsonl --output sample.csv
python predict.py --input data/public.parquet --output predictions.csv
python evaluate.py --labels data/public.parquet --predictions predictions.csv
```

Стенд времени, памяти, порядка строк и крайних случаев вынесен в [runtime.ipynb](runtime.ipynb); результаты замеров на Linux и macOS приведены в [отчете](REPORT.md) и файлах [runtime.json](results/runtime.json), [runtime_mac.json](results/runtime_mac.json).

## Ноутбуки и воспроизведение

Все этапы подготовки данных, обучения и анализа оформлены как шесть ноутбуков в корне репозитория. Для консольного запуска нужны `nbclient` и `ipykernel`:

```bash
python -m pip install nbclient ipykernel
jupyter execute --inplace data.ipynb features.ipynb train.ipynb runtime.ipynb experiments.ipynb common_crawl.ipynb
```

В стандартном режиме (`Run All` без смены флагов) все шесть ноутбуков работают на CPU без интернета и GPU. Первые четыре ([data.ipynb](data.ipynb), [features.ipynb](features.ipynb), [train.ipynb](train.ipynb) и [runtime.ipynb](runtime.ipynb)) по умолчанию ничего не перезаписывают и только проверяют сохраненные данные, веса и замеры (`data/*.parquet`, `results/features/*.npz`, `data/splits.csv`, `weights/detector.joblib`, `results/runtime*.json`). Два исследовательских ноутбука заново пересчитывают и перезаписывают свои выходные файлы из сохраненных входов в `data/`, `weights/` и `results/`: [experiments.ipynb](experiments.ipynb) пишет 16 таблиц метрик и разборов в `results/`, а [common_crawl.ipynb](common_crawl.ipynb) записывает `cc_share.csv`, `results/cc_diagnostics.csv`, `results/historical_controls.csv` и график `results/cc_trends.png`.

Полный пересчет включается флагами внутри ноутбуков (по умолчанию все `False`):

- [data.ipynb](data.ipynb): `rebuild_history` (интернет, обходы Common Crawl 2018-2026, пишет `data/cc_sample.parquet`, `data/cc_input.jsonl`, `data/cc_provenance.json`, временный кеш в `scratch/cc`), `rebuild_sources` (интернет и `data/cc_sample.parquet`, пишет `data/sources.parquet`, кеш в `scratch/sources`), `rebuild_pairs` (с готовым `data/generations.parquet` пересобирает `data/pairs.parquet` и `data/variants.parquet` на CPU; для новой генерации нужны GPU и заранее скачанные в локальный кеш Hugging Face три модели из `MODELS`), `rebuild_sites` (интернет для трех WET-файлов `CC-MAIN-2019-35` и локальный сервер `llama.cpp` на `127.0.0.1:18239` с `qwen2.5-3b-instruct-q4_k_m.gguf`, пишет `data/sites_generations.parquet` и `data/sites.parquet`).
- [features.ipynb](features.ipynb): `rebuild_features` (GPU, пересчет `results/features/{public,pairs,variants}.npz` по `data/{public,pairs,variants}.parquet`; веса E5 берутся из `weights/e5/` или локального кеша Hugging Face, для судьи нужна заранее скачанная в локальный кеш модель `Qwen/Qwen2.5-1.5B-Instruct` ревизии `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`).
- [train.ipynb](train.ipynb): `retrain` (CPU, переобучение ансамбля по `data/public.parquet` и `data/pairs.parquet` и шести прогонов leave-one-generator-out с seed 42; кеш эмбеддингов в `scratch/emb`, новые веса и предсказания пишутся в `scratch/retrain/`, не трогая `weights/detector.joblib`). Для полного переобучения нужен больший запас памяти, чем для инференса (желательно от 8 ГБ свободной RAM под матрицы TF-IDF, символьные признаки и прогоны LOGO).
- [runtime.ipynb](runtime.ipynb): `run_benchmark` (CPU, офлайн-прогон `predict.py` на 3000 и 4113 документах, проверка порядка строк, `data/sample_input.jsonl` и крайних случаев до 650000 символов с записью в `scratch/runtime_check.json`).

Разметка исторической выборки перед запуском [common_crawl.ipynb](common_crawl.ipynb):

```bash
python predict.py --input data/cc_sample.parquet --output results/cc_predictions.csv
```

## Структура

| Путь | Назначение |
|---|---|
| `predict.py`, `evaluate.py` | Разметка закрытой выборки и официальная оценка курса |
| `data.ipynb`, `features.ipynb` | Подготовка корпусов и извлечение признаков E5 и LLM-судьи |
| `train.ipynb`, `runtime.ipynb` | Обучение ансамбля с LOGO и стенд скорости/памяти |
| `experiments.ipynb`, `common_crawl.ipynb` | Сравнение методов, устойчивость и оценки доли Common Crawl |
| `data/`, `results/`, `weights/` | Данные, сохраненные метрики/таблицы и веса |
