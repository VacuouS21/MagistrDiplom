import math
import torch
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from trash.withSituation6 import extract_resolved_frames

# =====================================================================
# 1. ЗАГРУЗКА МОДЕЛИ (Выполняется один раз при запуске скрипта)
# =====================================================================
print("Загрузка обученной модели генерации вопросов...")
# Укажите путь к папке, куда вы сохранили модель на предыдущем шаге
MODEL_PATH = "./my_smart_qg_model_2.1"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model_qg = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
# Если есть видеокарта, переносим модель на нее для скорости
device = "cuda" if torch.cuda.is_available() else "cpu"
model_qg.to(device)


# =====================================================================
# 2. ГЛАВНЫЙ МЕТОД ГЕНЕРАЦИИ
# =====================================================================
def generate_best_questions(text: str, num_questions: int) -> list:
    """
    Разбивает текст на фреймы, генерирует вопросы и возвращает топ N лучших.
    """
    # 1. Извлекаем все ситуации из текста (используем вашу готовую функцию)
    print("Извлечение фреймов из текста...")
    frames = extract_resolved_frames(text)

    # Отфильтруем "пустые" фреймы, где есть только глагол, но нет ни Агента, ни Пациента
    valid_frames = [f for f in frames if f.агент or f.пациент]

    generated_results = []

    print(f"Найдено {len(valid_frames)} подходящих фактов. Генерация вопросов...")

    # СОЗДАЕМ СЛОВАРЬ ФРЕЙМОВ ПО ID ДЛЯ БЫСТРОГО ПОИСКА СВЯЗЕЙ
    frames_dict_by_id = {f.id: f for f in frames}

    for frame in valid_frames:
        # Формируем базовый контекст
        context_parts = [f"Категория: {frame.категория}", f"Предикат: {frame.предикат}"]
        if frame.агент: context_parts.append(f"Агент: {frame.агент}")
        if frame.пациент: context_parts.append(f"Пациент: {frame.пациент}")
        if frame.место: context_parts.append(f"Место: {frame.место}")
        if frame.время: context_parts.append(f"Время: {frame.время}")
        if frame.инструмент: context_parts.append(f"Инструмент: {frame.инструмент}")
        if frame.образ_действия: context_parts.append(f"Как: {frame.образ_действия}")

        # ==========================================
        # НОВАЯ МАГИЯ: ДОБАВЛЯЕМ ПРИЧИННО-СЛЕДСТВЕННЫЕ СВЯЗИ
        # ==========================================
        linked_answer_text = None  # Сюда сохраним текст причины/следствия для умного ответа

        if frame.следствие_из:  # Если у этого действия есть причина
            cause_id = frame.следствие_из[0]
            if cause_id in frames_dict_by_id:
                cause_frame = frames_dict_by_id[cause_id]
                # Формируем человекочитаемый текст причины
                cause_text = f"{cause_frame.агент if cause_frame.агент else ''} {cause_frame.предикат} {cause_frame.пациент if cause_frame.пациент else ''}".strip()
                context_parts.append(f"Причина: {cause_text}")
                linked_answer_text = cause_text  # Это станет ожидаемым ответом

        elif frame.причина_для:  # Если это действие привело к чему-то
            effect_id = frame.причина_для[0]
            if effect_id in frames_dict_by_id:
                effect_frame = frames_dict_by_id[effect_id]
                effect_text = f"{effect_frame.агент if effect_frame.агент else ''} {effect_frame.предикат} {effect_frame.пациент if effect_frame.пациент else ''}".strip()
                context_parts.append(f"Следствие: {effect_text}")
                linked_answer_text = effect_text

        input_str = "Сгенерируй вопрос: " + ", ".join(context_parts)

        # Генерация
        inputs = tokenizer(input_str, return_tensors="pt").to(device)
        outputs = model_qg.generate(
            **inputs,
            max_length=64,
            num_beams=5,  # Увеличим лучи до 5 для лучшего поиска связей
            no_repeat_ngram_size=2,  # Запрещаем повторять одни и те же фразы подряд
            early_stopping=True,
            return_dict_in_generate=True,
            output_scores=True
        )

        generated_tokens = outputs.sequences
        question_text = tokenizer.decode(generated_tokens[0], skip_special_tokens=True).strip()

        # Расчет уверенности
        transition_scores = model_qg.compute_transition_scores(
            generated_tokens, outputs.scores, outputs.beam_indices, normalize_logits=True
        )
        seq_scores = transition_scores[0]
        valid_scores = seq_scores[seq_scores != -math.inf]

        confidence = math.exp(valid_scores.sum().item() / len(valid_scores)) * 100 if len(valid_scores) > 0 else 0.0

        # ==========================================
        # 1. УМНЫЙ ВЫБОР ОЖИДАЕМОГО ОТВЕТА
        # ==========================================
        q_lower = question_text.lower()
        expected_answer = "Ответ не найден"

        # НОВЫЙ БЛОК ДЛЯ СВЯЗНЫХ ФРЕЙМОВ
        if any(q_lower.startswith(w) for w in ["почему", "из-за чего", "зачем", "по какой причине"]):
            expected_answer = linked_answer_text if linked_answer_text else "Скрытый мотив в тексте"
        elif any(q_lower.startswith(w) for w in ["к чему привело", "что стало следствием", "каков итог"]):
            expected_answer = linked_answer_text if linked_answer_text else "Скрытое следствие"

        # Старые проверки
        elif any(q_lower.startswith(w) for w in ["кто", "кем", "кому", "на кого"]):
            expected_answer = frame.агент if frame.агент else "Нет явного агента"
        elif any(q_lower.startswith(w) for w in ["где", "куда", "откуда", "в каком месте"]):
            expected_answer = frame.место if frame.место else frame.пациент
        elif any(q_lower.startswith(w) for w in ["когда", "в каком году"]):
            expected_answer = frame.время if frame.время else "Время не указано"
        elif any(q_lower.startswith(w) for w in ["как", "каким образом"]):
            expected_answer = frame.образ_действия if frame.образ_действия else frame.инструмент
        else:
            expected_answer = frame.пациент if frame.пациент else frame.агент

            # ==========================================
            # 2. ЖЕСТКИЙ АНТИ-ГАЛЛЮЦИНАТОР
            # ==========================================
            question_words = set(w.lower() for w in re.findall(r'\b[а-яА-ЯёЁ]{4,}\b', question_text))

            # ВАЖНО: берем слова из переменной 'text' (оригинальный текст абзаца), а не из input_str!
            context_words = set(w.lower() for w in re.findall(r'\b[а-яА-ЯёЁ]{4,}\b', text))

            # Расширенный список разрешенных слов (чтобы не блокировал нормальные вопросы)
            safe_words = {
                "какое", "какую", "какой", "какие", "когда", "почему", "зачем",
                "сколько", "кого", "кому", "именно", "совершил", "сделал", "произошло",
                "каком", "каким", "событие", "действие", "стало", "стали", "было",
                "были", "привело", "следствием", "итог", "кого", "чего"
            }

            hallucinated_words = [w for w in question_words if w not in context_words and w not in safe_words]

            # Если есть выдумка (космос, ракета, застой) -> ПРОПУСКАЕМ ЭТОТ ФРЕЙМ ПОЛНОСТЬЮ
            if len(hallucinated_words) > 0:
                # print(f"🚫 Заблокировано: {hallucinated_words} в вопросе '{question_text}'")
                continue

                # Добавляем только чистые вопросы с уверенностью выше 50%
            if confidence > 50.0:
                generated_results.append({
                    "question": question_text,
                    "confidence": round(confidence, 2),
                    "expected_answer": expected_answer,
                    "frame_id": frame.id
                })

        # Добавляем только вопросы с хорошей уверенностью
        if confidence > 60.0:
            generated_results.append({
                "question": question_text,
                "confidence": round(confidence, 2),
                "expected_answer": expected_answer,
                "frame_id": frame.id
            })

    # 3. Сортируем результаты по убыванию уверенности нейросети
    generated_results.sort(key=lambda x: x["confidence"], reverse=True)

    # 4. Возвращаем только запрошенное количество (если их сгенерировалось меньше, вернет сколько есть)
    top_questions = generated_results[:num_questions]

    return top_questions


# =====================================================================
# 3. ТЕСТОВЫЙ ЗАПУСК
# =====================================================================
if __name__ == "__main__":
    test_text = """1 марта 1881 года император Александр Второй, вошедший в историю как царь-реформатор, выехал из Зимнего дворца. Он направлялся в Михайловский манеж, желая присутствовать на разводе войск. В это время члены тайной организации «Народная воля», заранее подготовив план покушения, затаились на набережной Екатерининского канала. Руководила засадой Софья Перовская, поручив метальщикам занять боевые позиции.
     Когда императорский экипаж приблизился к мосту, студент Николай Рысаков бросил под лошадей первую бомбу. Прогремел оглушительный взрыв, повредивший карету, однако сам правитель чудом не пострадал. Выбравшись из разрушенного экипажа, Александр подошел к схваченному террористу, чтобы посмотреть преступнику в лицо. В этот момент оставшийся незамеченным Игнатий Гриневицкий, воспользовавшись суматохой охраны, метнул вторую бомбу прямо под ноги государю.
     Тяжело раненного Александра спешно отвезли в Зимний дворец. Несмотря на отчаянные усилия лейб-медиков, спустя несколько часов император скончался, так и не придя в сознание. Узнав о трагической смерти монарха, полиция Санкт-Петербурга начала массовые аресты. В результате облав большинство руководителей «Народной воли» оказались в тюрьме, а позже суд приговорил заговорщиков к смертной казни, полностью уничтожив ядро террористической ячейки."""

    # Запрашиваем 3 самых качественных вопроса
    best_questions = generate_best_questions(text=test_text, num_questions=20)

    print("\n" + "=" * 50)
    print(f"🏆 ТОП-{len(best_questions)} ЛУЧШИХ ВОПРОСОВ ДЛЯ КОНТРОЛЬНОЙ:")
    print("=" * 50)

    for i, q in enumerate(best_questions, 1):
        print(f"\n{i}. Вопрос: {q['question']}")
        print(f"   Ожидаемый ответ: {q['expected_answer']}")
        print(f"   Точность генерации: {q['confidence']}%")
        print(f"   [Основано на фрейме ID {q['frame_id']}]")