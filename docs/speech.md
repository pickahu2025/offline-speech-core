# Как распознать и озвучить речь

[Главная](../README.md) · [English](../README.en.md) · [Обработка эха](usage.md) · [Метрики](metrics.md)

## Подготовка

В Windows открой Ubuntu в WSL2 и работай в каталоге проекта в домашней папке Linux. Примеры проверены на Linux x86-64, Python 3.12. [Установка Git и создание окружения](usage.md).

```bash
source .venv/bin/activate
python -m pip install -r requirements-speech.txt
python -m speechcore.assets fetch
python -m speechcore.assets verify
```

Команда `fetch` скачивает две компактные модели Vosk, два голоса и их настройки в каталог `models`. Общий объём загрузки около 214 МБ. [Загрузчик](../speechcore/assets.py) сверяет размер и SHA-256 с [перечнем файлов](../speechcore/assets.json). Для Vosk он извлекает только перечисленные файлы и проверяет каждый из них. Команда `verify` работает без сети. При ошибке существующего файла проверь путь и попробуй загрузку в новую папку. Не отключай проверку.

Опционально можно выбрать одну задачу и язык. Параметр `--models` должен указывать на одну папку при скачивании, проверке и запуске.

```bash
python -m speechcore.assets fetch --group asr --lang ru --models models-ru
python -m speechcore.assets verify --group asr --lang ru --models models-ru
python -m speechcore transcribe ru.wav --lang ru --models models-ru
```

## Распознавание

```bash
python -m speechcore transcribe ru.wav --lang auto
python -m speechcore transcribe en.wav --lang en
```

[Обработчик WAV](../speechcore/recognition/local.py) принимает моно, 16 кГц, 16-битный PCM. Для шестиканальной записи с синхронной копией сигнала динамика сначала выполни `python -m speechcore clean array.wav mono.wav --auto-align`, затем передай `mono.wav` распознавателю. Для обычного стерео можно отдельно использовать установленный FFmpeg.

```bash
ffmpeg -n -i stereo.wav -ac 1 -ar 16000 -c:a pcm_s16le mono.wav
python -m speechcore transcribe mono.wav --lang auto
```

В режиме `auto` каждый блок длительностью до 100 мс обрабатывают два декодера. Для каждого варианта вычисляется средняя уверенность слов с весом по длительности, умноженная на квадратный корень из доли записи, покрытой словами. Это эвристика. Оценки разных моделей могут различаться по шкале. Один файл получает один язык. Для смешанной речи раздели запись на реплики.

В ответе `language` равно `none`, если обе строки пусты. Массив `candidates` содержит расшифровки и оценки, `keywords` — слова остановки в выбранной строке. Для управления воспроизведением приложение должно само обработать событие. Команда обработки WAV выводит результат после чтения файла.

## Синтез и отмена

```bash
python -m speechcore say --text "Доброе утро!" --lang ru --output greeting.wav
python -m speechcore say --text "Good morning!" --lang en --output greeting-en.wav
```

[Нормализация](../speechcore/synthesis/normalizer.py) убирает лишние пробелы и кавычки, раскрывает сокращение и делит текст на части. Правила, привязанные к закрытым фразам, исключены. [Адаптер Piper](../speechcore/synthesis/piper.py) запускает отдельный процесс для каждой части и передаёт текст через стандартный ввод. Он получает PCM, приводит частоту к 16 кГц и передаёт результат [движку выдачи](../speechcore/synthesis/engine.py). Движок сокращает начальную тишину и добавляет паузы.

```python
from contextlib import closing
from pathlib import Path
from speechcore.synthesis import SpeechSynthesizer, SynthesisCancelled

voice = SpeechSynthesizer(Path("models"))
try:
    with closing(voice.stream("Доброе утро! Как дела?", "ru")) as blocks:
        with open("example.pcm", "xb") as sink:
            for block in blocks:
                sink.write(block.tobytes())
except SynthesisCancelled:
    print("Синтез остановлен")
```

После готовности очередной части итератор выдаёт до 320 отсчётов на блок (20 мс). Пример пишет сырой PCM без заголовка. Для WAV используй `voice.say("Добрый день", "ru", Path("day.wav"))`. При записи WAV выход появляется после завершения синтеза. Существующий файл сохраняется. Файловая система должна поддерживать жёсткие ссылки.

Один экземпляр обслуживает один запрос. Чтобы остановить его из другого потока, вызови `voice.cancel()`. Очередь уже переданных блоков очищает проигрыватель. Если потребитель завершает чтение раньше, закрой итератор.

## Исследовательский режим v39

[Фабрика](../speechcore/recognition/factory.py) собирает [двуязычный распознаватель](../speechcore/recognition/bilingual.py). Потоковый Zipformer даёт предварительный русский текст. [Маршрутизатор](../speechcore/recognition/router.py) использует признаки GigaAM для оценки языка и коротких команд. Для английской речи доступны два декодера Parakeet. [Правила](../speechcore/recognition/routing.py) согласуют варианты и проверяют команды.

Следующий пример предназначен для владельца подготовленного совместимого хранилища. Загружай только доверенные модели.

```bash
python -m pip install -r requirements-research.txt
python -m speechcore transcribe ru.wav --backend v39 --models ~/models-v39
```

| Файлы или каталог в хранилище | Роль |
|---|---|
| `giga_features.onnx`, `english_v8.onnx` | Подготовленные графы русского и английского распознавания |
| `router.npz`, `lid_06.npz`, `intents.npz`, `commands.npz`, `russian.npz`, `preview.npz` | Обученные параметры выбора языка, команд, русского декодирования и предварительной оценки |
| `sherpa-onnx-streaming-zipformer-small-ru-vosk-int8-2025-08-16` | Потоковый декодер и токены |
| `sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8` | Файл tokens.txt |
| `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` | Второй английский декодер, внешние веса и токены |

Эти параметры не скачиваются через `assets fetch`. Для проверки порта с локальным хранилищем использованы первые две демонстрационные записи из README. Обе распознаны верно. Здесь передаётся уже выделенная реплика целиком, без дополнительных оценок от многоканального детектора. Полный эксперимент v39 на dev требует исходного окружения и данных.

## Сторонние компоненты

| Компонент | Источник и условия |
|---|---|
| Vosk small-ru-0.22 и small-en-us-0.15 | В [каталоге Vosk](https://alphacephei.com/vosk/models) обе модели помечены Apache-2.0 |
| Piper CLI 1.9.2 | Устанавливается отдельно через pip. [Страница пакета и лицензия GPL-3.0-or-later](https://pypi.org/project/piper-tts/1.9.2/) |
| Русский голос Denis medium | [Карточка модели](https://huggingface.co/rhasspy/piper-voices/blob/main/ru/ru_RU/denis/medium/MODEL_CARD) указывает CC0 для исходного набора |
| Английский голос LJ Speech medium | [Карточка модели](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/ljspeech/medium/MODEL_CARD) указывает public domain для исходного набора |

Условия исходного набора сами по себе не подтверждают право на коммерческое распространение конкретных весов. Перед включением голосов, движков или других моделей в продукт проверь условия каждой версии отдельно. В Git хранятся код, адреса загрузки и контрольные суммы публичных ресурсов.
