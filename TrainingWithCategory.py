import json
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)
import math # Добавьте это в самый верх файла к остальным импортам


# --- 1. Загрузка новых "умных" данных ---
print("Загрузка данных...")
file_path = "final_smart_training.json"  # Берем наш новый объединенный датасет с категориями

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)
dataset = Dataset.from_pandas(df)

# Разделяем данные: 90% на обучение, 10% на проверку (eval)
dataset = dataset.train_test_split(test_size=0.1, seed=42)

# --- 2. Инициализация модели и токенизатора ---
model_name = "cointegrated/rut5-base"
print("Загрузка модели и токенизатора...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)


# --- 3. Токенизация и предобработка данных ---
def preprocess_function(examples):
    # ВНИМАНИЕ: Блок с replace удален!
    # Входные данные (examples["input"]) уже идеально сформированы в merge_datasets.py

    # Токенизируем входные данные
    model_inputs = tokenizer(examples["input"],  max_length=25, truncation=True)

    # Токенизируем целевые вопросы
    labels = tokenizer(text_target=examples["target"], max_length=64, truncation=True)

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


print("Токенизация датасета...")
tokenized_datasets = dataset.map(preprocess_function, batched=True)
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# --- 4. Настройка параметров обучения ---
training_args = Seq2SeqTrainingArguments(
    output_dir="./rut5-smart-qg",
    eval_strategy="epoch",
    learning_rate=3e-4,
    per_device_train_batch_size=4,  # Оставляем 4, чтобы не перегружать память
    per_device_eval_batch_size=4,
    weight_decay=0.01,
    save_total_limit=2,
    num_train_epochs=15,  # 15 эпох отлично подойдут для датасета ~200 примеров
    predict_with_generate=True,
    logging_steps=10,
    fp16=torch.cuda.is_available(),  # Автоматически использует GPU, если доступно
)

# --- 5. Обучение ---
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    processing_class=tokenizer,
    data_collator=data_collator,
)

print("Старт обучения...")
trainer.train()

# Сохраняем готовую модель в новую папку!
trainer.save_model("./my_smart_qg_model_2.1")
tokenizer.save_pretrained("./my_smart_qg_model_2.1")

# --- 6. Проверка ---
print("\n--- Проверка модели ---")
# Проверяем модель с учетом НОВОЙ структуры (с Категорией)
test_input = "Сгенерируй вопрос: Категория: НАУКА_И_ИСКУССТВО, Предикат: запустить, Агент: Илон Маск, Пациент: ракету Falcon Heavy, Время: в 2018 году"

inputs = tokenizer(test_input, return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs,
    max_length=64,
    num_beams=4,
    do_sample=True,          # Включаем разнообразие
    temperature=0.7,         # Добавляем "креативности"
    top_p=0.9,               # Отсекаем бред
    repetition_penalty=1.2,  # Штраф за повторы слов
    early_stopping=True,
    return_dict_in_generate=True,
    output_scores=True
)
# 2. Получаем сгенерированные токены (слова)
generated_tokens = outputs.sequences

# 3. Декодируем текст
generated_question = tokenizer.decode(generated_tokens[0], skip_special_tokens=True)

# 4. ВЫЧИСЛЕНИЕ УВЕРЕННОСТИ (Точности)
# Вытаскиваем логарифмы вероятностей (transition scores)
transition_scores = model.compute_transition_scores(
    generated_tokens, outputs.scores, outputs.beam_indices, normalize_logits=True
)

# Берем скоры первого (и единственного) сгенерированного предложения
seq_scores = transition_scores[0]
# Убираем токены padding/eos (если они есть), у которых score может быть бесконечностью
valid_scores = seq_scores[seq_scores != -math.inf]

# Считаем средний логарифм вероятности на слово и переводим обратно в проценты
if len(valid_scores) > 0:
    avg_log_prob = valid_scores.sum().item() / len(valid_scores)
    confidence_score = math.exp(avg_log_prob) * 100 # Формула e^(avg_log_prob) * 100
else:
    confidence_score = 0.0

print(f"Входные данные: {test_input}")
print(f"Сгенерированный вопрос: {generated_question}")
print(f"Уверенность модели: {confidence_score:.2f}%")