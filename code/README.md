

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



## Правила змагання

Відповіді на test дає лише MamayLM (база + наш LoRA). Qwen3-4B-Instruct-2507 використовувалась тільки як вчитель для навчальних даних на train (val і test не бачила). Закриті моделі не використовувались для даних чи розв'язків. Синтетичні задачі згенеровано власним кодом (`03_synthetic_data.ipynb`), не генераторами датасету.
