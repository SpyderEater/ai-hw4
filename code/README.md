# HW4 — код і результати

Звіт: `../report.md` (GitHub Pages). Тут — відтворюваний код, передбачення й таблиці.

## Ukrainian school math with a small LM (AI 2026)

MamayLM-Gemma-3-4B розв'язує задачі з математики 5 класу українською: модель пише короткий план і програму на Python, програма виконується, її змінна `answer` нормалізується до формату змагання (`1220`, `17.7`, `9/10`). Нормалізація лише форматує відповідь; обчислює модель.

## Структура

| Шлях | Що це |
|---|---|
| `notebooks/01_main_pipeline.ipynb` | промптинг Gemma і MamayLM на val (3 стратегії), дистиляція з Qwen3-4B (розв'язки-програми, перевірені виконанням), LoRA SFT MamayLM, оцінка на val, передбачення на test, публікація на HF |
| `notebooks/02_self_consistency.ipynb` | діагностика помилок і self-consistency (k=5 + greedy, голосування) для слабких навичок на val і test |
| `notebooks/03_synthetic_data.ipynb` | бонус: власні генератори синтетичних задач, розв'язки вчителя, новий адаптер, ефект на val |
| `notebooks/04_analysis.ipynb` | таблиці й графіки зі збережених передбачень (CPU, виконаний) |
| `preds/` | передбачення кожного прогону на val (`pred`, `gold`, сирий вихід моделі, помилка виконання) |
| `results/` | `results.json` (точності), `val_ids.csv` (спліт), навчальні дані вчителя й синтетичні задачі, підсумкові таблиці |
| `../images/` | графіки з `04_analysis.ipynb` (використовуються у звіті) |
| `MODEL_CARD.md` | картка моделі для Hugging Face |

## Результати

Val — стратифіковані 20% `train.csv` (306 задач, seed 42), однакові для всіх порівнянь.

| Модель | Стратегія | Val |
|---|---|---|
| Gemma-3-4B-it | zero-shot, лише число | 0.650 |
| Gemma-3-4B-it | zero-shot chain-of-thought | 0.820 |
| Gemma-3-4B-it | few-shot tool use (код) | 0.912 |
| MamayLM-4B | zero-shot, лише число | 0.572 |
| MamayLM-4B | zero-shot chain-of-thought | 0.827 |
| MamayLM-4B | few-shot tool use (код) | 0.899 |
| MamayLM-4B + LoRA | zero-shot tool use, greedy + retry | 0.964 |
| MamayLM-4B + LoRA | + self-consistency k=5 на слабких навичках | **0.967** |
| MamayLM-4B + LoRA + синтетика | zero-shot tool use, greedy + retry | 0.954 |

Kaggle (public): `submission_ft.csv` 0.97846, `submission_ft_sc_weak.csv` 0.98127, `submission_ft_sc_all.csv` 0.98127. Фінальні сабміти: `submission_ft_sc_all.csv` і `submission_ft_sc_weak.csv`.

Модель: <https://huggingface.co/НІК/mamaylm-4b-ukr-math-pot-lora> *(заміни НІК)*

## Як відтворити

Потрібно: Google Colab з GPU **T4**, Hugging Face токен із правом write у Colab Secrets як `HF_TOKEN`, прийняті ліцензії `google/gemma-3-4b-it` і `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`, дані змагання (zip) у `MyDrive/hw4_math/data/`.

1. `01_main_pipeline.ipynb` — усі клітинки підряд (≈2.5–3 год на T4). Результати пишуться в `MyDrive/hw4_math`: `preds/`, `results.json`, `sft_teacher.jsonl`, адаптер `lora/`, `submission_ft.csv`.
2. `02_self_consistency.ipynb` — бере `lora/` і передбачення з кроку 1 (≈40 хв), створює `submission_ft_sc_weak.csv`; останні дві клітинки — друга хвиля SC і `submission_ft_sc_all.csv`.
3. `03_synthetic_data.ipynb` — необов'язково (бонус, ≈35 хв): адаптер `lora_synth/` і порівняння на val.
4. `04_analysis.ipynb` — локально без GPU: `pip install pandas matplotlib`, покласти `train.csv` у `data/`, запустити з папки `notebooks/`.

Перезапуск сесії між розділами безпечний: кожен розділ читає попередні результати з Drive. Після переривання клітинки під час генерації чи навчання роби *Runtime → Restart session*, інакше GPU-пам'ять лишається зайнятою.

## Правила змагання

Відповіді на test дає лише MamayLM (база + наш LoRA). Qwen3-4B-Instruct-2507 використовувалась тільки як вчитель для навчальних даних на train (val і test не бачила). Закриті моделі не використовувались для даних чи розв'язків. Синтетичні задачі згенеровано власним кодом (`03_synthetic_data.ipynb`), не генераторами датасету.
