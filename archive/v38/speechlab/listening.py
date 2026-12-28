from __future__ import annotations

import hashlib
import html
from pathlib import Path

from .synthesis import prompts


def audio_id(out, key):
    return hashlib.sha256((out / "tts_out" / (key + ".wav")).read_bytes()).hexdigest()


def create_page(task: Path, out: Path):
    rows = prompts(task)
    fragments = []
    for key, (_, row) in rows.items():
        text = html.escape(row["text"])
        check = html.escape(row["check"])
        digest = audio_id(out, key)
        fragments.append(f"""
        <article data-sha="{digest}" data-id="{key}">
          <section><small>{key.upper()}</small><h2>{text}</h2><p>{check}</p></section>
          <audio controls preload="none" src="tts_out/{key}.wav"></audio>
          <fieldset aria-label="Оценка {key}">
            <label><input type="radio" name="{key}" value="yes"> Верно</label>
            <label><input type="radio" name="{key}" value="no"> Ошибка</label>
          </fieldset>
        </article>""")
    template = Path(__file__).with_name("listen.html").read_text(encoding="utf-8")
    (out / "listen.html").write_text(
        template.replace("<!--ROWS-->", "".join(fragments)), encoding="utf-8"
    )
