from __future__ import annotations

from collections import Counter

import numpy as np

from .recognition import STOP, stops


def summarize(labels, predictions):
    actual = {r["id"]: r for r in labels}
    observed = {r["id"]: r for r in predictions}
    if (
        len(actual) != len(labels)
        or len(observed) != len(predictions)
        or actual.keys() != observed.keys()
    ):
        raise ValueError("Mismatch in keyword IDs")
    counts = Counter()
    times = []
    for key, ref in actual.items():
        row = observed[key]
        kw, text, eos = (row.get(x) for x in ("keyword_s", "text_s", "eos_s"))
        if eos and text and float(text) < float(eos):
            counts["inversions"] += 1
        target = ref["keyword"] in STOP
        counts["positive" if target else "negative"] += 1
        if not stops(row.get("keywords") or row["text"]):
            continue
        category = "correct" if target else "false"
        counts[category] += 1
        if not kw:
            counts[category + "_untimed"] += 1
            continue
        when = float(kw)
        if not np.isfinite(when) or when < 0:
            raise ValueError("Invalid interrupt time")
        if eos and when < float(eos):
            counts[category + "_early"] += 1
        if text and when == float(text):
            counts[category + "_at_text"] += 1
        if target and ref["speech_end_s"]:
            times.append(when - float(ref["speech_end_s"]))
    keys = ["positive", "negative", "correct", "false", "inversions"]
    keys.extend(
        k + "_" + s
        for k in ("correct", "false")
        for s in ("early", "at_text", "untimed")
    )
    return {
        **{k: counts[k] for k in keys},
        "latency_n": len(times),
        "median_ms": round(float(np.median(times)) * 1000, 1) if times else None,
    }


def table(data):
    previous, current = (
        ("v15", "v16")
        if "v16" in data
        else ("v14", "v15")
        if "v15" in data
        else ("v13", "v14")
        if "v14" in data
        else ("v12", "v13")
    )
    headings = [
        ("Правильные срабатывания", "correct"),
        ("Из них раньше eos_s всей записи", "correct_early"),
        ("Из них одновременно с текстом", "correct_at_text"),
        ("Ложные срабатывания", "false"),
        ("Из них раньше eos_s всей записи", "false_early"),
        ("Задержка найденных команд, медиана, мс", "median_ms"),
        ("Время текста раньше решения о конце речи", "inversions"),
    ]
    rows = "".join(
        f"<tr><td>{label}</td><td>{data[previous][k]}</td><td>{data[current][k]}</td></tr>"
        for label, k in headings
    )
    return (
        '<div class="chapter"><h2>Когда робот реагирует на остановку</h2>'
        "<p>В выборке 72 записи с командой и 626 без неё. Здесь сопоставлены колонки CSV по целым файлам. Команда из первой фразы может предшествовать концу второй даже при выдаче вместе с текстом первой. Действительно ранние сигналы проверены отдельно по журналу той же реплики. Официальное требование 400 мс относится к тексту.</p>"
        f'<div class="table"><table><thead><tr><th>Команды на test</th><th>{previous}</th><th>{current}</th></tr></thead><tbody>'
        + rows
        + "</tbody></table></div><p>Начиная с v13 отметки готовности текста и решения о конце речи относятся к последнему сегменту с текстом. При пустом ответе из этих двух времён сохраняется только время решения.</p></div>"
    )


def coverage_table(data):
    names = {
        "unsupported": "Нет подтверждения слова",
        "neighbor": "Текст у соседней реплики",
        "no_segment": "Нет сопоставленного сегмента",
        "empty_decode": "Пустой результат ASR",
        "duplex": "Подавление фона",
        "reference": "Совпадение с опорой",
        "playback": "Проверка динамика",
        "presence": "Проверка речевой активности",
        "unconfirmed": "Начало речи не подтверждено",
    }
    rows = ""
    for record in data["unmatched"]:
        name = " + ".join(names[k] for k in record["reason"].split("+"))
        overlap = "Да" if record["group"] == "over_robot" else "Нет"
        rows += f"<tr><td>{name}</td><td>{overlap}</td><td>{record['turns']}</td><td>{record['words']}</td></tr>"
    return (
        "<h2>Реплики без сопоставленного текста</h2><p>Для каждого пустого окна показан этап, на котором исчезли ближайшие кандидаты. Временное совпадение не доказывает, что фильтр удалил именно нужные слова. Каждая реплика посчитана один раз.</p>"
        '<div class="table"><table><thead><tr><th>Наблюдение</th><th>Поверх робота</th><th>Реплики</th><th>Слова</th></tr></thead><tbody>'
        + rows
        + "</tbody></table></div>"
    )


def same_turn(labels, predictions, events):
    ref = {r["id"]: r for r in labels}
    if (
        set(ref) != set(events)
        or set(ref) != {p["id"] for p in predictions}
        or len(labels) != len(predictions)
        or len(labels) != len(ref)
    ):
        raise ValueError("Unpaired interrupt data")
    counts = Counter()
    leads = []
    for p in predictions:
        issued = [e for e in events[p["id"]] if e.get("issued_s") is not None]
        if not issued:
            if p["keyword_s"]:
                raise ValueError("Missing keyword event")
            continue
        first = min(issued, key=lambda e: e["issued_s"])
        if not p["keyword_s"] or round(first["issued_s"], 5) != float(p["keyword_s"]):
            raise ValueError("Inconsistent first keyword time")
        row = ref[p["id"]]
        correct = row["keyword"] in STOP
        label = "correct" if correct else "false"
        counts[label] += 1
        if first.get("eos_s") is None:
            counts["unpaired"] += 1
            continue
        dt = first["eos_s"] - first["issued_s"]
        if dt > 0:
            counts[label + "_early"] += 1
            if correct:
                leads.append(dt * 1000)
                if row["condition"] == "echo80":
                    counts["early_echo80"] += 1
        if first["issued_s"] == first["text_s"]:
            counts[label + "_at_text"] += 1
    return {
        **{
            k: counts[k]
            for k in (
                "correct",
                "false",
                "correct_early",
                "false_early",
                "correct_at_text",
                "false_at_text",
                "unpaired",
                "early_echo80",
            )
        },
        "median_lead_ms": round(float(np.median(leads)), 1) if leads else None,
    }


def endpoint_selection(labels, predictions, events):
    ref = {r["id"]: r for r in labels}
    if (
        set(ref) != set(events)
        or set(ref) != {p["id"] for p in predictions}
        or len(labels) != len(predictions)
        or len(labels) != len(ref)
    ):
        raise ValueError("Unpaired endpoint data")
    n = changed = legacy = current = 0
    for p in predictions:
        r = ref[p["id"]]
        if r["addressed"] != "yes" or not r["speech_end_s"] or not p["eos_s"]:
            continue
        turns = [e for e in events[p["id"]] if "eos_s" in e]
        if not turns:
            raise ValueError("Missing endpoint trace")
        last = round(turns[-1]["eos_s"], 5)
        reported = float(p["eos_s"])
        end = float(r["speech_end_s"])
        changed += last != reported
        current += reported - end < -0.1
        legacy += last - end < -0.1
        n += 1
    return {
        "evaluated": n,
        "different_segment": changed,
        "early_reported": current,
        "early_if_last_including_empty": legacy,
    }


def experiments():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "validation/v13"
    if not all(
        (root / n).is_file()
        for n in ("stress.json", "stress_no_guard.json", "decoders.json")
    ):
        return ""

    def load(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    ordinary = load("stress.json")["summary"]
    relaxed = load("stress_no_guard.json")["summary"]
    decoders = load("decoders.json")["groups"]
    rows = ""
    for name, title in [
        ("quiet", "Тихая запись"),
        ("playback", "Голос робота на 80%"),
        ("minus6", "Человек тише на 6 дБ"),
        ("minus12", "Человек тише на 12 дБ"),
    ]:
        a = ordinary[name]
        b = relaxed[name]
        if a["words"] != b["words"] or a["items"] != b["items"]:
            raise ValueError("Unpaired dev mixes")
        rows += (
            f"<tr><td>{title}</td><td>{a['errors']} / {a['words']}</td><td>{b['errors']} / {b['words']}</td>"
            f"<td>{a['stage/text']} / {b['stage/text']}</td><td>{a['hits']} / {a['positives']}</td></tr>"
        )

    def wer(lang, key):
        record = decoders[lang][key]
        return f"{100 * record['errors'] / record['words']:.1f}%".replace(".", ",")

    return (
        '<div class="chapter"><small>DEV · ДИАГНОСТИКА</small><h2>Что меняется при ослаблении голоса человека</h2>'
        "<p>Для 42 тихих фраз созданы цифровые смеси с одной и той же записью робота в каждой паре. Два прохода отличаются проверкой воспроизведения PlaybackGuard. Другие фильтры включены. Вся таблица относится к эксперименту на dev.</p>"
        '<div class="table"><table><thead><tr><th>Условие</th><th>Ошибки / слова</th><th>Без фильтра</th><th>Окна с текстом, с / без</th><th>Стоп, с фильтром</th></tr></thead><tbody>'
        + rows
        + "</tbody></table></div><p>Отключение фильтра вернуло часть фраз, но существенно не снизило число ошибочных слов. Команды оценивались лишь на пяти записях.</p>"
        "<details><summary>Прямая проверка потоковых моделей</summary>"
        f"<p>На 162 примерах dev с заданными языком и интервалом речи WER Zipformer RU составил {wer('ru', 'online')}, GigaAM с адаптером — {wer('ru', 'adapted')}. Для FastConformer EN получено {wer('en', 'online')}, для Parakeet TDT — {wer('en', 'base')}. Эти отдельные модели проверялись без каскада финальных классификаторов.</p></details></div>"
    )
