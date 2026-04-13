import torch
import stanza
import spacy
from dataclasses import dataclass, field
from typing import Optional, List
from stanza.models.coref.config import Config
from natasha import MorphVocab, DatesExtractor
from collections import defaultdict

from trash.generateJson import generate_lively_dataset

@dataclass
class SituationFrame:
    id: int
    предикат: str
    агент: Optional[str] = None
    пациент: Optional[str] = None
    инструмент: Optional[str] = None
    место: Optional[str] = None
    цель: Optional[str] = None
    время: Optional[str] = None
    образ_действия: Optional[str] = None

    категория: Optional[str] = "ОБЩЕЕ ДЕЙСТВИЕ"

    причина_для: List[int] = field(default_factory=list)
    следствие_из: List[int] = field(default_factory=list)



    sentenceIndex: int = -1
    sentenceText: Optional[str] = None


# Инициализация моделей (остается прежней)
torch.serialization.add_safe_globals([Config])
nlp_stanza = stanza.Pipeline('ru', processors='tokenize,coref', verbose=False)
nlp_spacy = spacy.load("ru_core_news_lg")
morph_vocab = MorphVocab()
dates_extractor = DatesExtractor(morph_vocab)


def assign_scenario_category(predicate_lemma: str) -> str:
    """Определяет категорию ситуации по глаголу (онтология фреймов)"""

    SCENARIOS = {
        "ВОЕННЫЙ_КОНФЛИКТ": {
            "вторгнуться", "разбить", "победить", "командовать", "окружить",
            "взять", "подавить", "воевать", "атаковать", "отступать",
            "защищать", "оборонять", "капитулировать", "сдаться", "захватить",
            "освободить", "отразить", "вооружиться", "стянуть"
        },
        "НАУКА_И_ИСКУССТВО": {
            "создать", "написать", "открыть", "изобрести", "разработать",
            "сочинить", "доказать", "изучать", "исследовать", "обосновать",
            "построить", "спроектировать", "опубликовать", "сформулировать",
            "вывести", "нарисовать", "сыграть"
        },
        "ПОЛИТИКА_И_РЕФОРМЫ": {
            "основать", "отменить", "отречься", "объявить", "возглавить",
            "стать", "инициировать", "реформировать", "подписать", "править",
            "управлять", "избрать", "назначить", "короновать", "утвердить",
            "принять", "постановить", "сместить", "присягнуть"
        },
        "КРИМИНАЛ_И_ПОКУШЕНИЯ": {
            "убить", "ранить", "бросить", "метнуть", "затаиться",
            "арестовать", "приговорить", "уничтожить", "пострадать", "отравить",
            "казнить", "расстрелять", "покушаться", "запереть", "схватить", "скончаться"
        },
        "ПЕРЕМЕЩЕНИЕ": {
            "полететь", "перейти", "выехать", "направляться",
            "приблизиться", "подойти", "вернуться", "совершить",
            "прибыть", "уехать", "сбежать", "переплыть", "отправиться",
            "двинуться", "разъехаться", "выйти", "явиться"
        },
        "КОММУНИКАЦИЯ_И_ПРИКАЗЫ": {
            "сказать", "приказать", "поручить", "убедить", "доложить",
            "сообщить", "попросить", "договориться", "отдать", "выступить",
            "предложить", "запретить", "разрешить"
        },
        "НАМЕРЕНИЯ_И_СОСТОЯНИЯ": {
            "желать", "хотеть", "планировать", "решить", "испугаться",
            "надеяться", "опасаться", "потерять", "выясниться", "оказаться",
            "остаться", "готовиться", "попытаться", "произойти", "ухудшаться"
        },
        "ЭКОНОМИКА_И_ОБЩЕСТВО": {
            "купить", "продать", "торговать", "произвести", "обложить",
            "организовать", "присоединиться", "восстать", "собраться"
        }
    }

    # Предикат может быть составным ("решить поднять", "отдать приказ").
    predicate_words = set(predicate_lemma.split())

    for category, verbs in SCENARIOS.items():
        # Если хотя бы одно слово из составного глагола есть в категории
        if predicate_words.intersection(verbs):
            return category

    return "ОБЩЕЕ ДЕЙСТВИЕ"

def get_canonical_name(mentions_texts, nlp_spacy):
    """Ищет строгие Имена Собственные, игнорируя мусор"""
    propn_chunks = []
    for text in mentions_texts:
        doc = nlp_spacy(text)
        chunk = []
        has_propn = False
        for t in doc:
            # Берем имена собственные, а также прилагательные с большой буквы (Александр Второй)
            if t.pos_ == "PROPN":
                chunk.append(t.lemma_.capitalize())
                has_propn = True
            elif t.pos_ in ("ADJ", "NUM") and t.text[0].isupper():
                chunk.append(t.lemma_.capitalize())
            else:
                if chunk and has_propn:
                    propn_chunks.append(" ".join(chunk))
                chunk = []
                has_propn = False
        if chunk and has_propn:
            propn_chunks.append(" ".join(chunk))

    # Если нашли Имена Собственные - возвращаем самое полное (Александр Второй)
    if propn_chunks:
        return max(set(propn_chunks), key=len)

    # Если это обычные люди (заговорщики, члены), берем самое короткое упоминание
    valid_texts = [text for text in mentions_texts if not all(t.pos_ in ("PRON", "DET") for t in nlp_spacy(text))]
    if not valid_texts: return mentions_texts[0]

    best_text = min(valid_texts, key=len)
    doc = nlp_spacy(best_text)

    # Лемматизируем только если это одно слово (заговорщиков -> заговорщик)
    roots = [t for t in doc if t.dep_ == "ROOT"]
    if len(doc) == 1 and roots and roots[0].pos_ == "NOUN":
        return roots[0].lemma_.lower()

    return " ".join([t.text for t in doc if t.pos_ != "PUNCT"]).strip()


def get_entity_name(token, coref_map):
    # 1. Если Stanza знает кто это — берем каноническое имя
    for (m_start, m_end), canon_name in coref_map.items():
        if m_start <= token.idx and (token.idx + len(token.text)) <= m_end:
            return canon_name

    # 2. Если нет — жестко отсекаем глаголы (причастия), наречия и пунктуацию
    def collect_clean(node):
        if node.pos_ in ("VERB", "ADV", "PUNCT", "SCONJ", "CCONJ"): return []
        # Оставили только acl и relcl, чтобы не обрезать фамилии!
        if node.dep_ in ("acl", "relcl"): return []
        res = [node]
        for child in node.children:
            res.extend(collect_clean(child))
        return res

    clean_tokens = sorted(collect_clean(token), key=lambda x: x.i)
    if not clean_tokens: return token.text
    return " ".join([t.text for t in clean_tokens]).strip()

def build_coref_mapping(doc_stanza):
    mapping = {}
    for chain in doc_stanza.coref:
        mentions_info = []
        mentions_texts = []
        for mention in chain.mentions:
            first_word = doc_stanza.sentences[mention.sentence].words[mention.start_word]
            last_word = doc_stanza.sentences[mention.sentence].words[mention.end_word - 1]
            start_char = getattr(first_word, 'start_char', first_word.parent.start_char)
            end_char = getattr(last_word, 'end_char', last_word.parent.end_char)
            text = " ".join([doc_stanza.sentences[mention.sentence].words[w].text for w in
                             range(mention.start_word, mention.end_word)])

            mentions_info.append({"start": start_char, "end": end_char, "text": text})
            mentions_texts.append(text)

        # Вызываем наш новый умный чистильщик
        canon_text = get_canonical_name(mentions_texts, nlp_spacy)

        for m in mentions_info:
            mapping[(m["start"], m["end"])] = canon_text
    return mapping


def get_resolved_span_text(token, coref_map, role=None):
    """Берет текст, отсекая мусорные обороты для Агентов и Пациентов"""

    def collect_valid_tokens(node):
        tokens = [node]
        for child in node.children:
            # Для главных ролей (кто делает и над кем) отсекаем длинные обороты и запятые
            if role in ("агент", "пациент"):
                if child.dep_ in ("acl", "relcl", "appos"): continue
                if child.dep_ == "amod" and "VerbForm=Part" in str(child.morph): continue
                if child.pos_ == "PUNCT": continue
            tokens.extend(collect_valid_tokens(child))
        return tokens

    # Собираем только разрешенные токены
    subtree_tokens = sorted(collect_valid_tokens(token), key=lambda x: x.i)
    if not subtree_tokens: return ""

    # Склейка дефисов (остается без изменений)
    doc = token.doc
    last_tok = subtree_tokens[-1]
    while last_tok.i + 2 < len(doc) and doc[last_tok.i + 1].text == "-":
        if doc[last_tok.i + 1] not in subtree_tokens: subtree_tokens.append(doc[last_tok.i + 1])
        if doc[last_tok.i + 2] not in subtree_tokens: subtree_tokens.append(doc[last_tok.i + 2])
        last_tok = doc[last_tok.i + 2]

    subtree_tokens = sorted(list(set(subtree_tokens)), key=lambda x: x.i)

    words = []
    for t in subtree_tokens:
        canon_name = None
        for (m_start, m_end), canon in coref_map.items():
            if m_start <= t.idx and (t.idx + len(t.text)) <= m_end:
                canon_name = canon
                break

        if canon_name and t.pos_ in ("PRON", "DET"):
            if role == "агент" and t.pos_ == "PRON":
                words.append(canon_name)
            else:
                words.append(f"{t.text} ({canon_name})")
        else:
            words.append(t.text)

    return ' '.join(words).replace(" - ", "-")


def find_implicit_subject(verb, coref_map):
    current = verb
    while current.dep_ != "ROOT" and current.head != current:
        head = current.head
        for child in head.children:
            if child.dep_ == "nsubj":
                return get_resolved_span_text(child, coref_map, role="агент")
        current = head
    return None


def deduplicate_spans(spans: List[str]) -> List[str]:
    sorted_spans = sorted(list(set(spans)), key=len, reverse=True)
    result = []
    for s in sorted_spans:
        if not any(s in r for r in result): result.append(s)
    return result


def determine_role(token, span_text, parent_verb):
    if token.pos_ == "PUNCT": return None

    #определяем пассивный залог
    is_passive = (
            any(c.dep_ in ("nsubj:pass", "nsubjpass", "aux:pass", "pass") for c in parent_verb.children) or
            "Variant=Short" in str(parent_verb.morph) or
            "Voice=Pass" in str(parent_verb.morph)
    )

    # Смотрим, есть ли предлог
    prep = None
    for child in token.children:
        if child.dep_ == "case":
            prep = child.text.lower()
            break

    morph_str = str(token.morph)

    if not prep:
        # именительный падеж (Кто? Что?)
        if "Case=Nom" in morph_str or token.dep_ in ("nsubj", "nsubj:pass", "nsubjpass"):
            return "пациент" if is_passive else "агент"

        # (Кем? Чем?) ->
        if "Case=Ins" in morph_str:
            # Если пассивный залог и это одушевленное/имя (Петром) -> Агент
            if is_passive and token.pos_ in ("NOUN", "PROPN", "PRON"):
                return "агент"
            # Если просто существительное в творительном -> Инструмент
            elif token.pos_ in ("NOUN", "PROPN"):
                return "инструмент"

        # кого, чего
        if "Case=Acc" in morph_str and token.dep_ in ("obj", "iobj"):
            return "пациент"


    if token.dep_ == "advmod": return "образ_действия"
    if list(dates_extractor(span_text)): return "время"

    if prep:
        time_lemmas = {"год", "месяц", "день", "век", "неделя", "сутки", "утро", "вечер", "ночь", "наступление",
                       "начало", "конец"}
        if token.lemma_.lower() in time_lemmas or any(c.lemma_.lower() in time_lemmas for c in token.children):
            return "время"

        if prep in ("в", "на", "во"):
            if any(ch.isdigit() for ch in span_text):
                return "время"
            else:
                return "место"

        if prep in ["до", "после", "накануне", "спустя", "во время", "в течение"]: return "время"

        if prep == "из":
            weapons = {"пистолет", "ружье", "револьвер", "винтовка", "пушка", "орудие", "автомат", "бомба"}
            if token.lemma_.lower() in weapons:
                return "инструмент"
            return "место"

        if prep in ["под", "над", "за", "у", "от", "между", "перед", "через", "около", "возле", "вдоль"]: return "место"
        if prep in ["к", "для", "ради"]: return "цель"
        if prep in ["о", "об", "про"]: return "пациент"
        if prep in ["с", "без", "при"]: return "инструмент"

    # Резервный поиск пациента
    if token.dep_ in ("obj", "iobj") and not is_passive: return "пациент"

    return None


def find_implicit_subject(verb, coref_map):
    """Ищет скрытое подлежащее, поднимаясь по дереву"""
    current = verb
    while current.dep_ != "ROOT" and current.head != current:
        head = current.head
        for child in head.children:
            # Ищем скрытого агента тоже по Именительному падежу
            if child.dep_ == "nsubj" or ("Case=Nom" in str(child.morph) and child.pos_ in ("NOUN", "PROPN", "PRON")):
                return get_resolved_span_text(child, coref_map, role="агент")
        current = head
    return None


def collect_arguments(token, temp_frame, coref_map):
    for child in token.children:
        if child.pos_ == "VERB": continue

        raw_span_text = ' '.join([t.text for t in child.subtree])
        role = determine_role(child, raw_span_text, token)

        if role:
            # ТЕПЕРЬ ОЧИЩАЮТСЯ ВСЕ АРГУМЕНТЫ (и взрывы, и бомбы)
            span_text = get_entity_name(child, coref_map)
            if span_text not in temp_frame[role]:
                temp_frame[role].append(span_text)


def find_implicit_subject(verb, coref_map):
    current = verb
    while current.dep_ != "ROOT" and current.head != current:
        head = current.head
        for child in head.children:
            if child.dep_ == "nsubj" or ("Case=Nom" in str(child.morph) and child.pos_ in ("NOUN", "PROPN", "PRON")):
                return get_entity_name(child, coref_map)  # Используем новую функцию!
        current = head
    return None


# --- 3. ИЗВЛЕЧЕНИЕ ФРЕЙМОВ И СВЯЗЫВАНИЕ ---
def extract_resolved_frames(text):
    print("Анализ текста...")
    doc_stanza = nlp_stanza(text)
    coref_mapping = build_coref_mapping(doc_stanza)
    doc_spacy = nlp_spacy(text)

    # Словарь для хранения фреймов по индексу главного глагола
    frames_dict = {}
    frame_counter = 1

    # Создаем все фреймы
    for sent_idx, sent in enumerate(doc_spacy.sents):
        verbs = []
        for token in sent:
            if token.pos_ == "VERB":
                #  Игнорируем причастия-прилагательные ("восставшие", "уцелевшие")
                if token.dep_ in ("amod", "nsubj", "nsubj:pass"):
                    continue
                verbs.append(token)

        skip_verbs = set()

        for verb in verbs:
            if verb in skip_verbs: continue
            temp_args = {k: [] for k in ["агент", "пациент", "инструмент", "место", "цель", "время", "образ_действия"]}

            xcomp_verb = None
            for child in verb.children:
                if child.dep_ == "xcomp" and child.pos_ == "VERB":
                    xcomp_verb = child
                    break

            predicate_name = f"{verb.lemma_} {xcomp_verb.lemma_}" if xcomp_verb else verb.lemma_
            if xcomp_verb: skip_verbs.add(xcomp_verb)

            collect_arguments(verb, temp_args, coref_mapping)
            if xcomp_verb: collect_arguments(xcomp_verb, temp_args, coref_mapping)

            # Определяем, пассивный ли это глагол ("ранен", "убит")
            is_verb_passive = "Variant=Short" in str(verb.morph) or "Voice=Pass" in str(verb.morph) or any(
                c.dep_ in ("nsubj:pass", "nsubjpass", "aux:pass") for c in verb.children)

            # Ищем скрытое подлежащее по дереву вверх
            implicit_subj = find_implicit_subject(verb, coref_mapping)

            if implicit_subj:
                if is_verb_passive:
                    # Если глагол пассивный, то скрытое подлежащее - это объект действия (Пациент)
                    if not temp_args["пациент"]: temp_args["пациент"].append(implicit_subj)
                else:
                    # Если активный, то это Агент
                    if not temp_args["агент"]: temp_args["агент"].append(implicit_subj)

            for role in temp_args:
                temp_args[role] = deduplicate_spans(temp_args[role])

            if any(v for k, v in temp_args.items() if v):
                frame_obj = SituationFrame(
                    id=frame_counter,
                    предикат=predicate_name,
                    агент=", ".join(temp_args["агент"]) if temp_args["агент"] else None,
                    пациент=", ".join(temp_args["пациент"]) if temp_args["пациент"] else None,
                    инструмент=", ".join(temp_args["инструмент"]) if temp_args["инструмент"] else None,
                    место=", ".join(temp_args["место"]) if temp_args["место"] else None,
                    цель=", ".join(temp_args["цель"]) if temp_args["цель"] else None,
                    время=", ".join(temp_args["время"]) if temp_args["время"] else None,
                    образ_действия=", ".join(temp_args["образ_действия"]) if temp_args["образ_действия"] else None,

                    категория=assign_scenario_category(predicate_name), # <--- ПРИСВАИВАЕМ КАТЕГОРИЮ

                    sentenceIndex=sent_idx,
                    sentenceText=sent.text.strip()
                )
                frames_dict[verb.i] = frame_obj
                frame_counter += 1
    # Строим причинно-следственные связи
    for verb_i, frame in frames_dict.items():
        verb_token = doc_spacy[verb_i]
        head_token = verb_token.head

        # Если этот глагол зависит от другого глагола (является обстоятельственным придаточным - advcl)
        if head_token.i in frames_dict and verb_token.dep_ == "advcl":
            head_frame = frames_dict[head_token.i]

            # 1. Если это деепричастие (VerbForm=Conv) -> обычно это ПРИЧИНА или предшествующее действие
            if "VerbForm=Conv" in str(verb_token.morph):
                frame.причина_для.append(head_frame.id)
                head_frame.следствие_из.append(frame.id)
            else:
                # 2. Ищем союзы (mark)
                markers = [c.lemma_.lower() for c in verb_token.children if c.dep_ == "mark"]
                cause_markers = {"так", "потому", "поскольку", "ибо"}
                effect_markers = {"чтобы", "дабы"}

                if any(m in effect_markers for m in markers):
                    # Главный глагол вызвал этот (Цель/Следствие)
                    head_frame.причина_для.append(frame.id)
                    frame.следствие_из.append(head_frame.id)
                elif any(m in cause_markers for m in markers):
                    # Этот глагол является причиной главного
                    frame.причина_для.append(head_frame.id)
                    head_frame.следствие_из.append(frame.id)

    return list(frames_dict.values())



if __name__ == "__main__":
#     text = """Утром 14 декабря 1825 года в Санкт-Петербурге произошло событие, навсегда изменившее историю Российской империи. Воспользовавшись периодом междуцарствия, члены тайного Северного общества решили поднять вооруженное восстание. Офицеры планировали вывести верные им полки на Сенатскую площадь, чтобы помешать государственному Сенату принести присягу новому императору Николаю Павловичу. Своим диктатором заговорщики назначили князя Сергея Трубецкого, поручив ему детальное руководство операцией.
#
# Около 11 часов утра на заснеженную площадь вышел лейб-гвардии Московский полк. Позже к нему присоединились моряки Гвардейского экипажа и солдаты Гренадерского полка. Окружив памятник Петру Первому, восставшие выстроились в боевое каре. Однако вскоре выяснилось, что сенаторы присягнули Николаю рано утром и благополучно разъехались по домам. Ситуация стремительно ухудшалась, так как Трубецкой, испугавшись кровопролития, не явился к своим товарищам, оставив их на площади без командования.
#
# Узнав о вооруженном мятеже, Николай Первый спешно стянул к центру столицы верные правительству войска. Желая решить дело миром, он отправил к бунтовщикам героя Отечественной войны генерала Михаила Милорадовича. Выехав к каре, прославленный полководец попытался убедить солдат вернуться в казармы, но внезапно был смертельно ранен Петром Каховским из пистолета. Потеряв надежду на мирный исход, император отдал приказ пустить в ход тяжелую артиллерию. К наступлению ночи восстание было жестоко подавлено, а его уцелевшие участники оказались заперты в камерах Петропавловской крепости."""
#     text = """1 марта 1881 года император Александр Второй, вошедший в историю как царь-реформатор, выехал из Зимнего дворца. Он направлялся в Михайловский манеж, желая присутствовать на разводе войск. В это время члены тайной организации «Народная воля», заранее подготовив план покушения, затаились на набережной Екатерининского канала. Руководила засадой Софья Перовская, поручив метальщикам занять боевые позиции.
#
#     Когда императорский экипаж приблизился к мосту, студент Николай Рысаков бросил под лошадей первую бомбу. Прогремел оглушительный взрыв, повредивший карету, однако сам правитель чудом не пострадал. Выбравшись из разрушенного экипажа, Александр подошел к схваченному террористу, чтобы посмотреть преступнику в лицо. В этот момент оставшийся незамеченным Игнатий Гриневицкий, воспользовавшись суматохой охраны, метнул вторую бомбу прямо под ноги государю.
#
#     Тяжело раненного Александра спешно отвезли в Зимний дворец. Несмотря на отчаянные усилия лейб-медиков, спустя несколько часов император скончался, так и не придя в сознание. Узнав о трагической смерти монарха, полиция Санкт-Петербурга начала массовые аресты. В результате облав большинство руководителей «Народной воли» оказались в тюрьме, а позже суд приговорил заговорщиков к смертной казни, полностью уничтожив ядро террористической ячейки."""
#     text = """В 1697 году молодой царь Пётр Первый, желая модернизировать страну, отправился с Великим посольством в Европу. Вернувшись в Россию, правитель немедленно инициировал масштабные реформы и приказал знатным боярам сбрить бороды. Чтобы получить выход к Балтийскому морю, император решил начать войну со Швецией. В 1703 году на берегах Невы Пётр основал новую столицу — Санкт-Петербург, поручив лучшим инженерам спроектировать неприступную крепость.
#
# Спустя несколько лет русская армия под личным командованием государя наголову разбила шведов в Полтавской битве. Шведский король Карл Двенадцатый испугался полного разгрома и спешно отступил на юг. Одержав блестящую победу, Пётр Великий продолжил строить могучий флот и открыл Академию наук. Однако вскоре внутри страны вспыхнуло восстание недовольных стрельцов. Разгневанный монарх жестоко подавил мятеж, а затем суд приговорил главных зачинщиков к смертной казни."""
    text="Выехав к каре, прославленный полководец попытался убедить солдат вернуться, но внезапно был смертельно ранен Петром Каховским из пистолета"
    frames = extract_resolved_frames(text)
    generate_lively_dataset(frames)

    from collections import defaultdict

    raw_agent_groups = defaultdict(list)
    for frame in frames:
        agent_key = frame.агент if frame.агент else "Без явного агента"
        raw_agent_groups[agent_key].append(frame)

    merged_groups = defaultdict(list)
    sorted_keys = sorted(raw_agent_groups.keys(), key=len, reverse=True)

    for key in sorted_keys:
        if key == "Без явного агента":
            merged_groups[key].extend(raw_agent_groups[key])
            continue

        key_words = set(key.lower().replace("-", " ").split())
        found = False

        for m_key in merged_groups.keys():
            if m_key == "Без явного агента": continue
            m_key_words = set(m_key.lower().replace("-", " ").split())

            # Если имя полностью входит в другое убираем
            if key_words.issubset(m_key_words):
                merged_groups[m_key].extend(raw_agent_groups[key])
                found = True
                break

        if not found:
            merged_groups[key].extend(raw_agent_groups[key])

    for agent, agent_frames in merged_groups.items():
        print(f"\n👤 АГЕНТ: {agent.upper()}")
        print("-" * 60)

        for frame in sorted(agent_frames, key=lambda x: x.id):
            print(f"  [{frame.категория}] Действие [ID: {frame.id}]: {frame.предикат.upper()}")
            if frame.пациент: print(f"      ├─ Над кем/чем: {frame.пациент}")
            if frame.цель: print(f"      ├─ Цель: {frame.цель}")
            if frame.место: print(f"      ├─ Место: {frame.место}")
            if frame.время: print(f"      ├─ Время: {frame.время}")
            if frame.инструмент: print(f"      ├─ Инструмент: {frame.инструмент}")
            if frame.образ_действия: print(f"      ├─ Как: {frame.образ_действия}")
            if frame.следствие_из: print(f"      └─ 🔗 Произошло из-за: {frame.следствие_из}")
            if frame.причина_для: print(f"      └─ 🔗 Вызвало событие: {frame.причина_для}")


