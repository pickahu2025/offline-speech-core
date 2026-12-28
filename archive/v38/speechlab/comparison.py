from __future__ import annotations

import hashlib
import html
import json
import zipfile
from collections import Counter

from .common import read_rows, save_json
from .recognition import stops

PUBLIC = ("metrics.json", "diagnostics.json", "profile.json")
WER_KEYS = (
    "ru",
    "en_accented",
    "ru/teen",
    "en_children",
    "kind/command",
    "kind/sentence",
    "cond/echo80",
    "cond/expo",
)
COLUMNS = [
    ("ru", "WER RU", "pct"),
    ("en_accented", "WER EN с акцентом", "pct"),
    ("ru/teen", "WER RU подростки", "pct"),
    ("en_children", "WER EN дети", "pct"),
    ("kind/command", "WER команд", "pct"),
    ("kind/sentence", "WER предложений", "pct"),
    ("cond/echo80", "WER на фоне робота 80%", "pct"),
    ("cond/expo", "WER при шуме выставки", "pct"),
    ("language", "Язык", "pct"),
    ("hits", "Прерывания из 28", "n"),
    ("echo_hits", "Прерывания при 80% из 7", "n"),
    ("false", "Ложные из 186", "n"),
    ("phantom", "Ложный текст из 31", "n"),
    ("cut", "Обрезано раньше конца", "pct"),
    ("p90", "До текста, p90", "ms"),
    ("kw90", "До прерывания, p90", "ms"),
    ("rtf", "RTF", "ratio"),
    ("memory", "Пик памяти, МиБ", "n"),
]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(folder):
    m, d, p = [load(folder / f) for f in PUBLIC]
    if (m["n_labels"], m["n_pred"], m["missing"]) != (214, 214, 0):
        raise ValueError(f"{folder}: expected all 214 dev predictions")
    clips = d["clips"]
    kw = m["keywords"]["stop"]
    echo = kw["recall"]["echo80"]
    if (
        clips["positive"],
        clips["negative"],
        echo["n"],
        m["phantom_text"]["items"],
    ) != (28, 186, 7, 31):
        raise ValueError("Unexpected validation groups")
    out = {k: m["wer"][k]["wer"] for k in WER_KEYS}
    out.update(
        hits=round(kw["recall"]["all"]["recall"] * 28),
        echo_hits=round(echo["recall"] * 7),
        false=kw["false_alarms"]["all"]["count"],
        fa100=kw["false_alarms_per_100_items"]["all"],
        phantom=m["phantom_text"]["with_text"],
        language=m["language"]["accuracy"],
        p90=m["endpoint"]["text_p90_s"],
        kw90=kw.get("latency_after_word_end_s", {}).get("p90"),
        cut=m["endpoint"]["cut_early_over_0.1s"] / max(1, m["endpoint"]["eos_n"]),
        rtf=p["rtf"],
        memory=round(p["hardware"]["peak_mib"]),
        detector=p["detector"],
        sentence_detector=p.get("sentence_detector"),
        short_model=p.get("short_model"),
        split=p.get("split_sha256"),
    )
    return out


def changes(folder, baseline):
    def predictions(path):
        rows = read_rows(path / "predictions.csv")
        lookup = {r["id"]: r for r in rows}
        if len(lookup) != 214 or len(rows) != 214:
            raise ValueError("Duplicate or missing dev IDs")
        return lookup

    original = predictions(baseline)
    current = predictions(folder)
    if current.keys() != original.keys():
        raise ValueError("Not the same recordings")
    result = Counter()
    for key, row in current.items():
        old = original[key]
        for field in ("text", "lang"):
            result[field + "_changed"] += int(row[field] != old[field])
        before, after = [bool(stops(r["keywords"] or r["text"])) for r in (old, row)]
        result["interrupt_added"] += int(after and not before)
        result["interrupt_lost"] += int(before and not after)
    return dict(result)


def compare(records):
    base = records["base"]
    reasons = {}
    for name, row in records.items():
        if row.get("split") != base.get("split"):
            raise ValueError("Incompatible validation partitions")
        reasons[name] = [
            msg
            for flag, msg in [
                (row["hits"] < base["hits"], "меньше прерываний"),
                (row["echo_hits"] < base["echo_hits"], "хуже прерывания поверх робота"),
                (
                    row["fa100"] > 1 or row["false"] > base["false"],
                    "больше ложных прерываний",
                ),
                (row["phantom"] > base["phantom"], "больше ложного текста"),
                (row["ru"] > base["ru"], "выше WER RU"),
                (row["en_accented"] > base["en_accented"], "выше WER EN с акцентом"),
                (row["p90"] is None, "нет времени до текста"),
            ]
            if flag
        ]
    allowed = [key for key, why in reasons.items() if not why]

    def order(name):
        r = records[name]
        return (sum(r[k] for k in WER_KEYS[:4]), -r["echo_hits"], -r["hits"], r["p90"])

    winner = min(allowed, key=order) if allowed else None
    return {"selected": winner, "excluded_for": reasons, "dev": records}


def display(value, fmt):
    if value is None:
        return "—"
    if fmt == "pct":
        return f"{100 * value:.2f}%".replace(".", ",")
    if fmt == "ms":
        return f"{value * 1000:.0f} мс"
    if fmt == "ratio":
        return f"{value:.3f}".replace(".", ",")
    return str(value)


def render(result):
    rows = result["dev"]
    columns = "".join(f"<th>{html.escape(n)}</th>" for n in rows)
    body = []
    for key, label, fmt in COLUMNS:
        values = [r[key] for r in rows.values() if r[key] is not None]
        best = (max if key in {"language", "hits", "echo_hits"} else min)(
            values, default=None
        )
        cells = []
        for r in rows.values():
            css = "best" if r[key] == best and best is not None else ""
            cells.append(f'<td class="{css}">{display(r[key], fmt)}</td>')
        body.append(f"<tr><td>{label}</td>{''.join(cells)}</tr>")
    reasons = "".join(
        f"<li><b>{html.escape(name)}</b> — {', '.join(why) if why else 'прошёл фильтр сравнения'}</li>"
        for name, why in result["excluded_for"].items()
    )
    choice = html.escape(result["selected"] or "нет")
    winner = rows.get(result["selected"], {})
    changes = winner.get("versus_base", {})
    paired = f"По сравнению с base добавлено прерываний — {changes.get('interrupt_added', 0)}, потеряно — {changes.get('interrupt_lost', 0)}. Изменений текста — {changes.get('text_changed', 0)}."
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SpeechLab · Сравнение на dev</title><style>
body{{font:16px/1.5 system-ui;color:#162f40;margin:0;background:#f2f6f7}}main{{max-width:1160px;margin:auto;padding:3vw}}
header,section{{border-radius:16px;padding:24px;margin-top:16px;background:white}}header{{background:#113749;color:white}}small{{color:#8edbc8;letter-spacing:.07em}}
h1{{line-height:1.15}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{white-space:nowrap;border-bottom:1px solid #dfe6ea;padding:9px;text-align:right}}td:first-child,th:first-child{{text-align:left}}.best{{color:#006750;background:#e6f7f0;font-weight:650}}
div{{overflow:auto}}li{{margin:7px 0}}</style><main><header><small>SPEECHLAB V4 · DEV · 214 ЗАПИСЕЙ</small>
<h1>Выбор для следующей проверки — {choice}</h1>
<p>Контрольная версия base использует исходные веса. Зелёный показывает лучшее значение в строке. Нормативы задания и результаты отдельных проверок находятся в metrics.json каждого варианта.</p><p>{paired}</p></header>
<section><div><table><thead><tr><th>Метрика</th>{columns}</tr></thead><tbody>{"".join(body)}</tbody></table></div></section>
<section><h2>Обозначения</h2><p>short добавляет классификатор коротких команд, dual подключает вторую GRU для предложений. Профиль v4 объединяет эти изменения. sensitive распознаёт более раннее начало, aligned оставляет командам предысторию первичной сети. Время зависит от нагрузки на процессор.</p></section>
<section><h2>Как выбран вариант</h2><ul>{reasons}</ul>
<p>Сначала исключаем ухудшения относительно base по прерываниям, ложным тревогам, ложному тексту и двум основным WER. Из оставшихся берём минимальную сумму четырёх WER. Возрастные группы пересекаются с языковыми. Это рабочий критерий для dev.</p>
<p>В группе 80% одна команда меняет результат на 14,3 п. п. Время реакции посчитано только для найденных команд. Скорость на компьютере требует отдельной проверки на ARM. Полный тест и живые сеансы здесь не запускались.</p></section></main></html>"""


def archive(out, folders):
    records = {name: summarize(folder) for name, folder in folders.items()}
    for name, folder in folders.items():
        records[name]["versus_base"] = changes(folder, folders["base"])
    result = compare(records)
    save_json(out / "comparison.json", result)
    (out / "report.html").write_text(render(result), encoding="utf-8")
    tmp = out / "summary.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, folder in folders.items():
            for f in PUBLIC:
                z.write(folder / f, f"{name}/{f}")
        for f in ("comparison.json", "report.html"):
            z.write(out / f, f)
    tmp.replace(out / "summary.zip")
    return result


def partition_id(rows):
    ids = sorted(row["id"] for row in rows)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate validation ID")
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()
