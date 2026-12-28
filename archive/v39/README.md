# SpeechLab Speech Pipeline

> **Архив исходного проекта.** Инструкция и цифры ниже относятся к полной локальной поставке. В публичном Git отсутствуют параметры из ограниченных обучающих смесей и файлы задания. Команды для полного профиля требуют этих ресурсов. [Состав публикации](../README.md) · [Запуск публичной версии](../../README.md)

Локальный русско-английский речевой интерфейс для робота с шестиканальным микрофонным массивом. Распознаёт речь во время воспроизведения, выдаёт событие прерывания, определяет язык и обращение к роботу. Синтезирует ответы на русском и английском через Piper.

**Статус 0.39.0** — инженерная версия для проверки на Linux. В стандартном режиме сохранены ответы исходного unified27 на 214 контрольных записях dev. На x86 пока не достигнуты целевые WER в трёх группах и обе цели задержки. Финальные test, live и исполнение на Raspberry Pi 5 ещё не проверены.

## Архитектура

```mermaid
flowchart TD
    source["WAV, FLAC, PCM или микрофон"] --> front["Фильтрация эха и шума"]
    front --> detectors["Два детектора речи"]
    detectors --> segments["Границы и контекст реплики"]
    segments --> interrupt["Раннее подтверждение STOP"]
    segments --> decoder["Выбор языка и декодирование"]
    decoder --> gate["Проверка обращения"]
    gate --> events["События для контроллера"]
    interrupt --> events
    events --> controller["Внешний контроллер"]
    controller --> voice["Синтез ответа"]
```

[Устройство программы](docs/architecture.md) · [Вход и акустика](docs/audio_processing.md) · [Распознавание](docs/recognition.md) · [STOP](docs/stop_detection.md) · [Синтез](docs/synthesis.md)

## Запуск полной конфигурации при наличии локальных весов

Проверено на Linux x86-64 и Python 3.12. В Windows используйте Ubuntu 24.04 под WSL2. Из распакованной папки проекта установите системные библиотеки и окружение. Интернет нужен для установки и подготовки внешних моделей. Собственные малые веса и их контрольные суммы уже в проекте.

```bash
sudo apt install python3.12-venv libseccomp2 libsndfile1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[prepare]'
python scripts/prepare_models.py --profile default
python -m speechlab doctor
```

Для уже подготовленного компьютера доступны отдельные команды проверки `python scripts/verify_models.py --profile default` и `python -m speechlab doctor`. Профиль dev дополнительно загружает список разрешённых источников. Веса имеют фиксированные контрольные суммы. Недостающие файлы не загружаются в процессе распознавания.

```bash
python -m speechlab say --lang ru --text "Проверка звука." --output answer.wav
python -m speechlab transcribe --input example.wav --output runs/example --events
python -m speechlab stream --input stdin --format pcm16 < input.pcm
```

Для второй команды подставьте путь к шестиканальной записи 16 кГц PCM16. Для третьей нужен поток тех же отсчётов без контейнера. Монофонический результат синтеза не подходит в качестве такого входа. Папка результата должна быть новой. Без --events трассировка по умолчанию не записывается. В stdout поступают JSON-объекты, в stderr — ошибки. Для микрофона установите PortAudio, `python -m pip install -e '.[microphone]'` и выберите `python -m speechlab stream --input microphone`. Реальное устройство здесь не тестировалось.

## Использование из Python

```python
from speechlab import SpeechEngine
from speechlab.audio import WavSource

engine = SpeechEngine.from_config("configs/default.toml")
with engine.new_session() as session:
    for event in session.process(WavSource("example.wav")):
        if event.type == "interrupt":
            print(event.words, event.time)
        elif event.type == "final" and event.addressed:
            print(event.language, event.text)
```

Для воспроизведения файла в реальном темпе используйте `engine.process("example.wav", realtime=True)`. Движок накладывает ограничения CPU и seccomp. Встраивайте его в выделенный процесс Linux. Сетевые задачи, управление роботом и воспроизведение остаются у внешнего контроллера.

## Измерения

| Контроль dev | До переноса | После переноса |
|---|---:|---:|
| Ошибки на 725 словах | 135 | 135 |
| Общий WER | 18,62% | 18,62% |
| STOP в условиях echo80 | 7/7 | 7/7 |
| F1 обращений | 0,9547 | 0,9547 |
| Задержка текста p90 | 1331 мс | 1240 мс |
| Решение о завершении p90 | 782 мс | 780 мс |
| Пик памяти одного процесса | 1545 МиБ | 1505 МиБ |

Три процесса по два логических CPU, каждый обрабатывает свой поток. Контроль получен раньше, внешняя нагрузка менялась. Разница времени сама по себе не доказывает ускорения. Сводка и методика доступны в [измерениях](docs/benchmarks.md) и [журнале](docs/experiments.md).

## Проверка и разработка

```bash
python -m pip install -e '.[dev,prepare]'
ruff check .
ruff format --check .
mypy
python -m pytest -m 'not dataset and not models and not arm'
python -m pytest -m 'models and not dataset and not arm'
```

Для закрытой проверки задайте TASK как путь к исходной папке speechlab-speech-test. Не размещайте её внутри репозитория. Для трёх процессов нужно не менее шести доступных логических CPU. На меньшей машине используйте --jobs 1.

```bash
python scripts/prepare_models.py --profile dev
python -m evaluation benchmark --split dev --task "$TASK" --output runs/dev --jobs 3
```

Проверка установки из отдельного окружения выполняется командой `python scripts/verify_installation.py`. Сборка для Raspberry Pi описана в [инструкции развёртывания](docs/deployment.md). Зависимости для обучения или исследований на роботе не нужны.

## Решения и ограничения

Основной профиль один. Контекст переносится только в пределах сеанса, STOP может поступить раньше итогового текста, а проверка обращения не подменяет человеческую расшифровку для непрерывного сеанса. В профиль не включены экспериментальные декодеры. Их влияние на детские фразы, тишину, команды и задержку предстоит проверить отдельно. Далее по плану идут асинхронное распознавание, доработка синтеза и итоговый замер с замороженными настройками.

[Ограничения и дальнейшие этапы](docs/limitations.md) · [Происхождение моделей](docs/model_licenses.md) · [Изменения](CHANGELOG.md) · [Условия передачи](LICENSE)
