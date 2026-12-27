# Запуск на Ubuntu, WSL и Windows

[Задача](task.md) · [История экспериментов](history.md) · [Описание модулей](../DESIGN.md)

## 1. Установка

Для повторения эксперимента используй Python 3.12. Дальше выполняй команды из корня репозитория. Для скачивания исходников и зависимостей нужен интернет.

**Ubuntu 24.04 или Ubuntu внутри WSL2.** Если ты в PowerShell и уже установил Ubuntu 24.04, сначала выполни `wsl -d Ubuntu-24.04`. Следующий блок вводи в Ubuntu.

```bash
sudo apt update
sudo apt install -y git python3.12-venv
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/pickahu2025/offline-speech-core.git
cd offline-speech-core
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

При повторном запуске в новом окне достаточно перейти в папку и активировать окружение.

```bash
cd ~/projects/offline-speech-core
source .venv/bin/activate
```

**Windows без WSL.** Если Git и Python 3.12 уже установлены, команды для PowerShell можно выполнять без изменения политики запуска сценариев.

```powershell
git clone https://github.com/pickahu2025/offline-speech-core.git
Set-Location offline-speech-core
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m speechcore demo
```

В остальных командах под Windows подставляй `.\.venv\Scripts\python.exe` вместо `python`. Путь Windows приведён для удобства. Контрольные измерения выполнены на Linux.

## 2. Быстрая проверка

```bash
python -m unittest discover -s tests -v
python -m speechcore demo
python -m speechcore demo --delay-ms 80
python -m speechcore demo --strength 0
```

Тесты должны закончиться строкой `OK`. Команда `demo` печатает JSON. По умолчанию задержка составляет 20 мс, а затухание эха в первой части опыта примерно 19 дБ. При 80 мс базовый фильтр почти не помогает. При нулевой силе обработки результат совпадает со входом.

| Поле | Что означает |
|---|---|
| `echo_only_reduction_db` | Снижение энергии микрофонного сигнала, когда локальный источник молчит. |
| `overlap_input_snr_db` | Отношение энергии локального сигнала к энергии ошибки до фильтрации. |
| `overlap_output_snr_db` | Та же оценка после фильтрации. Чем больше значение, тем меньше ошибка. |

У синтетического опыта известен отдельный локальный сигнал. Этого эталона обычно нет у собственного WAV, поэтому утилита очистки не выводит вымышленные показатели.

## 3. Свой звук

Подойдёт короткий шестиканальный WAV 16 кГц PCM16 с синхронным опорным сигналом. Проверь разрешение на его обработку. Храни записи вне репозитория.

```bash
python -m speechcore clean ~/audio/input.wav ~/audio/cleaned.wav --strength 0.8
```

Цифра 0 означает пропуск без подавления, 1 — полную силу алгоритма. Выходной файл монофонический, 16 кГц PCM16. Перед повтором выбери новое имя. Команда обрабатывает запись целиком в памяти.

## 4. Если результат неожиданный

| Симптом | Что проверить |
|---|---|
| `No module named speechcore` | Текущая папка должна содержать README.md и каталог speechcore. |
| `No module named numpy` | Активируй окружение и повтори установку зависимостей этим же Python. |
| Ошибка формата | Стерео и моно не содержат шести нужных каналов. Простое дублирование каналов не создаёт опорный сигнал. |
| Выход совпадает со входом | Проверь громкость канала 5, длительность от 300 мс, задержку и параметр силы. |
| Уже существует выходной файл | Укажи свободный путь в существующем каталоге. |
| Нет текста | Команда clean возвращает аудио. Для декодирования текста требуется отдельная акустическая модель. |
