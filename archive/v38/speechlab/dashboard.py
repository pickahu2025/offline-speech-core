from __future__ import annotations

from pathlib import Path

SERIES = {
    "vad_f1": ("F1 речи", "#57d5bb"),
    "double_recall": ("Речь поверх робота", "#f0ae63"),
    "lid": ("Язык", "#c3a4ff"),
    "recall": ("Команды", "#61bdff"),
}


def chart(history):
    layers = []
    legend = []
    for percent in (0, 25, 50, 75, 100):
        y = 232 - 2 * percent
        layers.append(
            f'<path d="M58 {y} H938" stroke="#314454"/><text x="8" y="{y + 5}">{percent}%</text>'
        )
    for key, (label, color) in SERIES.items():
        points = []
        for i, row in enumerate(history):
            x = 58 + i * 880 / max(1, len(history) - 1)
            y = 232 - 200 * row[key]
            points.append(f"{x:.2f},{y:.2f}")
            layers.append(
                f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"><title>{label} · эпоха {row["epoch"]} · {row[key]:.1%}</title></circle>'
            )
        layers.append(
            f'<polyline points="{" ".join(points)}" stroke="{color}" stroke-width="2.5" fill="none"/>'
        )
        legend.append(f'<span style="color:{color}">● {label}</span>')
    return f'<div class="legend">{"".join(legend)}</div><svg viewBox="0 0 960 260" role="img" aria-label="Изменение показателей по эпохам">{"".join(layers)}</svg>'


def render(run: Path, history: list[dict], best_epoch: int):
    columns = {
        "epoch": "Эпоха",
        "loss": "Ошибка",
        "vad_f1": "F1 речи",
        "double_recall": "Оба",
        "lid": "Язык",
        "hits": "Найдено",
        "false_alarms": "Ложные",
        "threshold": "Порог",
        "score": "Балл",
        "seconds": "Время, с",
    }
    if "gpu_peak_mib" in history[-1]:
        columns["gpu_peak_mib"] = "GPU, МиБ"
    rows = []
    for row in reversed(history):
        cells = []
        for key in columns:
            if key == "hits":
                val = f"{row[key]}/{row['positives']}"
            elif key == "false_alarms":
                val = f"{row[key]}/{row['negatives']}"
            elif key in SERIES:
                val = f"{row[key]:.1%}"
            else:
                val = f"{row[key]:.4g}"
            cells.append(f"<td>{val}</td>")
        rows.append(
            f"<tr class={'best' if row['epoch'] == best_epoch else 'epoch'}>{''.join(cells)}</tr>"
        )
    head = "".join(f"<th>{key}</th>" for key in columns.values())
    best = next(r for r in history if r["epoch"] == best_epoch)
    path = run / "dashboard.html"
    temp = path.with_suffix(".tmp")
    temp.write_text(
        f"""<!doctype html><html lang="ru"><meta charset=utf-8><meta http-equiv=refresh content=15>
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>SpeechLab · обучение</title>
    <style>body{{background:#0e1e2b;color:#eff5fb;font:16px system-ui;margin:4vw auto;max-width:1080px;padding:0 18px}}
    svg{{width:100%;fill:#b5c9d8;font-size:14px}}div{{overflow:auto}}table{{width:100%;border-collapse:collapse}}
    th,td{{padding:11px;text-align:right;border-bottom:1px solid #284353;white-space:nowrap;font-variant-numeric:tabular-nums}}
    th,p{{color:#b5c9d8}}.best{{color:#7ef2cf;font-weight:bold;background:#183338}}.legend{{display:flex;gap:24px;flex-wrap:wrap}}</style>
    <h1>SpeechLab · обучение</h1><p>Валидация на dev · эпох {len(history)} · лучшая эпоха {best_epoch} · балл {best["score"]:.4f}</p>
    {chart(history)}<div><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
    <p>«Оба» показывает полноту распознавания человеческой речи во время воспроизведения робота. Команды и ложные тревоги подсчитаны по записям без участия ASR. Обновление каждые 15 секунд.</p></html>""",
        encoding="utf-8",
    )
    temp.replace(path)
