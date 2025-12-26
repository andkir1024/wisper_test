@echo off
echo Установка локального распознавания речи Whisper
echo ==============================================

REM Проверка Python
python --version >nul 2>&1
if errorlevel 1 (
    echo Ошибка: Python не установлен или не добавлен в PATH
    echo Скачайте Python с https://python.org
    pause
    exit /b 1
)

REM Создание виртуального окружения
echo Создание виртуального окружения...
python -m venv whisper_venv
if errorlevel 1 (
    echo Ошибка создания виртуального окружения
    pause
    exit /b 1
)

REM Активация виртуального окружения
echo Активация виртуального окружения...
call whisper_venv\Scripts\activate.bat

REM Установка зависимостей
echo Установка зависимостей...
pip install --upgrade pip
pip install openai-whisper
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install sounddevice numpy
pip install colorama

echo.
echo ==============================================
echo Установка завершена!
echo.
echo Для запуска программы:
echo 1. Активируйте виртуальное окружение:
echo    whisper_venv\Scripts\activate.bat
echo 2. Запустите программу:
echo    python whisper_local.py
echo.
pause