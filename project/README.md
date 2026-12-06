# Финальный проект. 

## Решение

**Ник на Kaggle:** `Андрей Белый`.


### Запуск

Из этой директории, Python 3.13. Скачайте данные со вкладки **Data** соревнования,
распакуйте шесть файлов в `ir-project-data/` (список в [инструкции](report/reproduction.md)).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python solution.py --output artifacts/submission_reproduced.csv
```

`solution.py` по умолчанию использует [финальный конфиг](configs/final_blend_bge.json),
строит недостающие кэши и скачивает [открытые веса BGE](https://huggingface.co/BAAI/bge-reranker-v2-m3)
фиксированной ревизии. Первый запуск: ориентир **1,5–2 ч**, рекомендуется NVIDIA GPU
с **8 ГБ VRAM**, **16 ГБ RAM** и **30 ГБ свободного диска** после установки окружения.
CPU допустим, но заметно медленнее; с готовыми кэшами полный пересчёт CSV занял **41 с на CPU**.

| Где | Что находится |
|---|---|
| `solution.py`, `vkmarco/`, `configs/` | Точка входа, обработка данных, признаки, нейрореранкер и финальные параметры |
| `experiments/`, `tests/` | Эксперименты, построение графиков и тесты |
| [`report/report.md`](report/report.md), [`report/defense.md`](report/defense.md), [`report/slides.md`](report/slides.md) | Полный анализ, сценарий на 5–7 минут и слайды |
| [`report/reproduction.md`](report/reproduction.md), [`report/checklist.md`](report/checklist.md) | Воспроизведение и статус сдачи |
| [`submissions/submission_ltr_bge.csv`](submissions/submission_ltr_bge.csv) | Эталонный локальный CSV для сверки |

- Начните с BM25F из ДЗ2. Это и признак для модели, и бейзлайн, с которым сравнивается всё остальное.
- Сразу отложите валидационные запросы и считайте на них nDCG@10 для каждого варианта. Таблицу вариантов удобно вести с первого дня, по ней оценивается анализ метрик.
- Нейросетевой переранжировщик работает медленно. Прежде чем строить на нём решение, проверьте, сколько времени займёт `solution.py`.
- Вопросы пишите в чат курса.
