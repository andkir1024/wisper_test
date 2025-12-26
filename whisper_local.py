#!/usr/bin/env python3
"""
Локальное распознавание речи в реальном времени с выбором модели
"""

import whisper
import torch
import numpy as np
import sounddevice as sd
import queue
import threading
import sys
import os
from datetime import datetime
from pathlib import Path
import argparse
import warnings
import json
import time
from typing import Optional, Dict, List

warnings.filterwarnings("ignore")

class LocalWhisperApp:
    def __init__(self, config_file="whisper_config.json"):
        """
        Инициализация приложения для локального распознавания речи
        
        Args:
            config_file: файл для сохранения настроек
        """
        self.config_file = config_file
        self.settings = self.load_config()
        
        # Состояние приложения
        self.is_recording = False
        self.is_paused = False
        self.current_model = None
        self.audio_queue = queue.Queue()
        
        # Параметры аудио
        self.sample_rate = 16000  # Whisper работает на 16kHz
        self.audio_buffer = []
        self.chunk_size_seconds = 3  # размер чанка в секундах
        
        # Цвета для вывода
        self.COLORS = {
            "RESET": "\033[0m",
            "RED": "\033[91m",
            "GREEN": "\033[92m",
            "YELLOW": "\033[93m",
            "BLUE": "\033[94m",
            "MAGENTA": "\033[95m",
            "CYAN": "\033[96m",
            "WHITE": "\033[97m",
            "GRAY": "\033[90m"
        }
        
        # Информация о доступных моделях
        self.MODELS_INFO = {
            "tiny": {
                "size": "~75 MB",
                "speed": "Самый быстрый",
                "accuracy": "Низкая",
                "recommended": "для CPU, тестирование",
                "ram": "~1 GB",
                "vram": "~1 GB"
            },
            "base": {
                "size": "~142 MB",
                "speed": "Быстрая",
                "accuracy": "Средняя",
                "recommended": "для CPU, общее использование",
                "ram": "~1.5 GB",
                "vram": "~1.5 GB"
            },
            "small": {
                "size": "~466 MB",
                "speed": "Средняя",
                "accuracy": "Хорошая",
                "recommended": "для GPU (или мощного CPU)",
                "ram": "~2.5 GB",
                "vram": "~2 GB"
            },
            "medium": {
                "size": "~1.5 GB",
                "speed": "Медленная",
                "accuracy": "Отличная",
                "recommended": "только для GPU",
                "ram": "~5 GB",
                "vram": "~4 GB"
            },
            "large": {
                "size": "~2.9 GB",
                "speed": "Очень медленная",
                "accuracy": "Лучшая",
                "recommended": "только для мощного GPU",
                "ram": "~10 GB",
                "vram": "~8 GB"
            }
        }
        
    def load_config(self) -> Dict:
        """Загрузка настроек из файла"""
        default_config = {
            "last_model": "base",
            "language": "ru",
            "device": "auto",
            "chunk_size": 3,
            "save_transcriptions": False,
            "output_dir": "transcriptions"
        }
        
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    # Объединяем с дефолтными настройками
                    for key in default_config:
                        if key not in config:
                            config[key] = default_config[key]
                    return config
        except Exception as e:
            print(f"Ошибка загрузки настроек: {e}")
        
        return default_config
    
    def save_config(self):
        """Сохранение настроек в файл"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.settings, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Ошибка сохранения настроек: {e}")
    
    def clear_screen(self):
        """Очистка экрана терминала"""
        os.system('cls' if os.name == 'nt' else 'clear')
    
    def print_header(self):
        """Вывод заголовка"""
        self.clear_screen()
        print(f"{self.COLORS['CYAN']}{'='*60}")
        print("          ЛОКАЛЬНОЕ РАСПОЗНАВАНИЕ РЕЧИ WHISPER")
        print('='*60)
        print(f"{self.COLORS['RESET']}")
        
        # Информация о системе
        print(f"{self.COLORS['YELLOW']}Системная информация:")
        print(f"  Платформа: {sys.platform}")
        print(f"  Python: {sys.version.split()[0]}")
        print(f"  PyTorch: {torch.__version__}")
        print(f"  CUDA доступно: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"{self.COLORS['RESET']}")
    
    def print_model_info(self):
        """Вывод информации о моделях"""
        print(f"{self.COLORS['GREEN']}Доступные модели:")
        print("-" * 80)
        print(f"{'Модель':<10} {'Размер':<10} {'Скорость':<15} {'Точность':<12} {'Рекомендация':<20} {'ОЗУ':<10} {'VRAM':<10}")
        print("-" * 80)
        
        for model, info in self.MODELS_INFO.items():
            color = self.COLORS['GREEN'] if model == "tiny" else \
                   self.COLORS['CYAN'] if model == "base" else \
                   self.COLORS['YELLOW'] if model == "small" else \
                   self.COLORS['MAGENTA'] if model == "medium" else \
                   self.COLORS['RED']
            
            print(f"{color}{model:<10} {info['size']:<10} {info['speed']:<15} "
                  f"{info['accuracy']:<12} {info['recommended']:<20} "
                  f"{info['ram']:<10} {info['vram']:<10}{self.COLORS['RESET']}")
        
        print("-" * 80)
        print()
    
    def select_model_interactive(self):
        """Интерактивный выбор модели"""
        self.print_header()
        self.print_model_info()
        
        print(f"{self.COLORS['WHITE']}Выберите модель:")
        print("  [1] tiny    - самая быстрая, низкая точность")
        print("  [2] base    - быстрая, средняя точность (рекомендуется для CPU)")
        print("  [3] small   - средняя скорость, хорошая точность")
        print("  [4] medium  - медленная, отличная точность (требует GPU)")
        print("  [5] large   - очень медленная, лучшая точность")
        print("  [6] Загрузить собственную модель")
        print("  [0] Выход")
        print()
        
        while True:
            choice = input(f"{self.COLORS['YELLOW']}Выберите опцию (1-6 или 0): {self.COLORS['RESET']}").strip()
            
            if choice == "0":
                return None
            
            model_map = {
                "1": "tiny",
                "2": "base", 
                "3": "small",
                "4": "medium",
                "5": "large"
            }
            
            if choice in model_map:
                selected = model_map[choice]
                print(f"\n{self.COLORS['GREEN']}Выбрана модель: {selected}{self.COLORS['RESET']}")
                time.sleep(1)
                return selected
            
            elif choice == "6":
                custom_model = input(f"{self.COLORS['YELLOW']}Введите путь к модели: {self.COLORS['RESET']}").strip()
                if os.path.exists(custom_model):
                    return custom_model
                else:
                    print(f"{self.COLORS['RED']}Файл не найден!{self.COLORS['RESET']}")
            
            else:
                print(f"{self.COLORS['RED']}Неверный выбор!{self.COLORS['RESET']}")
    
    def select_device(self):
        """Выбор устройства (CPU/GPU)"""
        if not torch.cuda.is_available():
            print(f"{self.COLORS['YELLOW']}CUDA не доступна. Используется CPU.{self.COLORS['RESET']}")
            return "cpu"
        
        print(f"\n{self.COLORS['WHITE']}Выберите устройство:")
        print("  [1] CPU (стабильно, медленнее)")
        print("  [2] GPU (быстрее, требует видеопамяти)")
        print("  [3] Автовыбор")
        print()
        
        while True:
            choice = input(f"{self.COLORS['YELLOW']}Выберите опцию (1-3): {self.COLORS['RESET']}").strip()
            
            if choice == "1":
                return "cpu"
            elif choice == "2":
                return "cuda"
            elif choice == "3":
                return "auto"
            else:
                print(f"{self.COLORS['RED']}Неверный выбор!{self.COLORS['RESET']}")
    
    def load_model(self, model_name: str, device: str = "auto"):
        """
        Загрузка модели Whisper
        
        Args:
            model_name: имя модели или путь к файлу
            device: устройство для загрузки
        """
        print(f"\n{self.COLORS['BLUE']}Загрузка модели {model_name}...{self.COLORS['RESET']}")
        
        try:
            # Определение устройства
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            print(f"Используется устройство: {device.upper()}")
            
            # Загрузка модели
            start_time = time.time()
            
            if os.path.exists(model_name):
                # Загрузка пользовательской модели
                model = whisper.load_model(model_name, device=device)
            else:
                # Загрузка стандартной модели
                model = whisper.load_model(model_name, device=device)
            
            load_time = time.time() - start_time
            print(f"{self.COLORS['GREEN']}Модель загружена за {load_time:.1f} секунд{self.COLORS['RESET']}")
            
            # Проверка памяти
            if device == "cuda":
                vram_used = torch.cuda.memory_allocated() / 1024**3
                print(f"Используется VRAM: {vram_used:.1f} GB")
            
            return model
            
        except Exception as e:
            print(f"{self.COLORS['RED']}Ошибка загрузки модели: {e}{self.COLORS['RESET']}")
            print(f"{self.COLORS['YELLOW']}Попробуйте выбрать меньшую модель.{self.COLORS['RESET']}")
            return None
    
    def audio_callback(self, indata, frames, time_info, status):
        """Callback для захвата аудио"""
        if status:
            print(f"{self.COLORS['RED']}Аудио статус: {status}{self.COLORS['RESET']}")
        
        if self.is_recording and not self.is_paused:
            self.audio_queue.put(indata.copy())
    
    def transcribe_audio(self, audio_data: np.ndarray) -> str:
        """Транскрибация аудио"""
        try:
            # Нормализация аудио
            if np.abs(audio_data).max() > 0:
                audio_data = audio_data / np.abs(audio_data).max()
            
            # Транскрибация
            result = self.current_model.transcribe(
                audio_data,
                language="ru",
                task="transcribe",
                fp16=(self.settings['device'] == "cuda"),
                temperature=0.0,
                best_of=5,
                beam_size=5
            )
            
            return result["text"].strip()
            
        except Exception as e:
            print(f"{self.COLORS['RED']}Ошибка транскрибации: {e}{self.COLORS['RESET']}")
            return ""
    
    def process_audio_stream(self):
        """Обработка аудиопотока"""
        self.audio_buffer = []
        
        while self.is_recording:
            try:
                # Получение аудио данных из очереди
                audio_chunk = self.audio_queue.get(timeout=0.5)
                self.audio_buffer.append(audio_chunk)
                
                # Когда набрали достаточно данных
                total_samples = sum([chunk.shape[0] for chunk in self.audio_buffer])
                if total_samples >= self.sample_rate * self.chunk_size_seconds:
                    # Конкатенация аудио
                    audio_np = np.concatenate(self.audio_buffer, axis=0)
                    audio_np = audio_np.flatten().astype(np.float32)
                    
                    # Транскрибация в отдельном потоке
                    if len(audio_np) > self.sample_rate * 0.5:  # минимум 0.5 секунды
                        threading.Thread(
                            target=self.process_transcription,
                            args=(audio_np.copy(),),
                            daemon=True
                        ).start()
                    
                    # Очистка буфера
                    self.audio_buffer = []
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"{self.COLORS['RED']}Ошибка обработки аудио: {e}{self.COLORS['RESET']}")
    
    def process_transcription(self, audio_data: np.ndarray):
        """Обработка транскрибации"""
        try:
            text = self.transcribe_audio(audio_data)
            if text and len(text) > 2:  # Игнорируем слишком короткие результаты
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"{self.COLORS['GREEN']}[{timestamp}]{self.COLORS['RESET']} {text}")
                sys.stdout.flush()
                
                # Сохранение в файл если нужно
                if self.settings.get('save_transcriptions', False):
                    self.save_transcription(text, timestamp)
        except Exception as e:
            print(f"{self.COLORS['RED']}Ошибка: {e}{self.COLORS['RESET']}")
    
    def save_transcription(self, text: str, timestamp: str):
        """Сохранение транскрибации в файл"""
        try:
            output_dir = self.settings.get('output_dir', 'transcriptions')
            os.makedirs(output_dir, exist_ok=True)
            
            filename = os.path.join(output_dir, f"transcript_{datetime.now().strftime('%Y%m%d')}.txt")
            
            with open(filename, 'a', encoding='utf-8') as f:
                f.write(f"[{timestamp}] {text}\n")
                
        except Exception as e:
            print(f"{self.COLORS['RED']}Ошибка сохранения: {e}{self.COLORS['RESET']}")
    
    def list_audio_devices(self):
        """Вывод списка аудио устройств"""
        print(f"\n{self.COLORS['WHITE']}Доступные аудио устройства:{self.COLORS['RESET']}")
        try:
            devices = sd.query_devices()
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    print(f"  [{i}] {device['name']} (входные каналы: {device['max_input_channels']})")
        except Exception as e:
            print(f"{self.COLORS['RED']}Ошибка получения устройств: {e}{self.COLORS['RESET']}")
        print()
    
    def start_recording(self):
        """Запуск записи и распознавания"""
        self.print_header()
        print(f"{self.COLORS['GREEN']}Начало записи...{self.COLORS['RESET']}")
        print(f"{self.COLORS['YELLOW']}Управление:")
        print("  Нажмите [P] для паузы/продолжения")
        print("  Нажмите [S] для остановки и сохранения")
        print("  Нажмите [Ctrl+C] для экстренной остановки")
        print(f"{self.COLORS['RESET']}{'='*60}\n")
        
        self.is_recording = True
        self.is_paused = False
        
        # Запуск потока обработки аудио
        process_thread = threading.Thread(target=self.process_audio_stream, daemon=True)
        process_thread.start()
        
        try:
            # Настройка аудио потока
            with sd.InputStream(
                callback=self.audio_callback,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=int(self.sample_rate * 0.5),  # 0.5 секундные блоки
                dtype=np.float32
            ):
                # Обработка клавиш управления
                import select
                import tty
                import termios
                
                # Сохраняем настройки терминала
                old_settings = termios.tcgetattr(sys.stdin)
                
                try:
                    tty.setraw(sys.stdin.fileno())
                    
                    while self.is_recording:
                        # Проверка ввода с клавиатуры
                        if select.select([sys.stdin], [], [], 0.1)[0]:
                            key = sys.stdin.read(1).lower()
                            
                            if key == 'p':  # Пауза
                                self.is_paused = not self.is_paused
                                status = "ПАУЗА" if self.is_paused else "ЗАПИСЬ"
                                color = self.COLORS['YELLOW'] if self.is_paused else self.COLORS['GREEN']
                                print(f"\n{color}Статус: {status}{self.COLORS['RESET']}")
                                
                            elif key == 's':  # Стоп
                                print(f"\n{self.COLORS['YELLOW']}Остановка записи...{self.COLORS['RESET']}")
                                self.is_recording = False
                                break
                                
                finally:
                    # Восстанавливаем настройки терминала
                    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                    
        except KeyboardInterrupt:
            print(f"\n{self.COLORS['YELLOW']}Запись прервана пользователем.{self.COLORS['RESET']}")
        except Exception as e:
            print(f"{self.COLORS['RED']}Ошибка: {e}{self.COLORS['RESET']}")
        finally:
            self.is_recording = False
            print(f"\n{self.COLORS['GREEN']}Запись завершена.{self.COLORS['RESET']}")
    
    def run(self):
        """Основной цикл приложения"""
        try:
            while True:
                self.print_header()
                
                print(f"{self.COLORS['WHITE']}Главное меню:")
                print("  [1] Выбрать модель и начать запись")
                print("  [2] Быстрый старт (использовать последние настройки)")
                print("  [3] Настройки")
                print("  [4] Просмотр сохраненных транскрипций")
                print("  [5] Тест микрофона")
                print("  [0] Выход")
                print()
                
                choice = input(f"{self.COLORS['YELLOW']}Выберите опцию (0-5): {self.COLORS['RESET']}").strip()
                
                if choice == "0":
                    print(f"{self.COLORS['GREEN']}Выход из программы.{self.COLORS['RESET']}")
                    break
                    
                elif choice == "1":
                    # Выбор модели
                    model_name = self.select_model_interactive()
                    if model_name is None:
                        continue
                    
                    # Выбор устройства
                    device = self.select_device()
                    
                    # Загрузка модели
                    self.current_model = self.load_model(model_name, device)
                    if self.current_model is None:
                        input(f"\n{self.COLORS['RED']}Нажмите Enter для продолжения...{self.COLORS['RESET']}")
                        continue
                    
                    # Обновление настроек
                    self.settings['last_model'] = model_name
                    self.settings['device'] = device
                    self.save_config()
                    
                    # Список аудио устройств
                    self.list_audio_devices()
                    
                    # Запуск записи
                    self.start_recording()
                    
                    input(f"\n{self.COLORS['YELLOW']}Нажмите Enter для возврата в меню...{self.COLORS['RESET']}")
                
                elif choice == "2":
                    # Быстрый старт с последними настройками
                    model_name = self.settings.get('last_model', 'base')
                    device = self.settings.get('device', 'auto')
                    
                    print(f"\n{self.COLORS['GREEN']}Быстрый старт с моделью: {model_name}{self.COLORS['RESET']}")
                    
                    self.current_model = self.load_model(model_name, device)
                    if self.current_model is None:
                        input(f"\n{self.COLORS['RED']}Нажмите Enter для продолжения...{self.COLORS['RESET']}")
                        continue
                    
                    self.start_recording()
                    input(f"\n{self.COLORS['YELLOW']}Нажмите Enter для возврата в меню...{self.COLORS['RESET']}")
                
                elif choice == "3":
                    self.settings_menu()
                
                elif choice == "4":
                    self.view_transcriptions()
                
                elif choice == "5":
                    self.test_microphone()
                
                else:
                    print(f"{self.COLORS['RED']}Неверный выбор!{self.COLORS['RESET']}")
                    time.sleep(1)
                    
        except KeyboardInterrupt:
            print(f"\n{self.COLORS['GREEN']}Программа завершена.{self.COLORS['RESET']}")
        except Exception as e:
            print(f"{self.COLORS['RED']}Критическая ошибка: {e}{self.COLORS['RESET']}")
    
    def settings_menu(self):
        """Меню настроек"""
        while True:
            self.print_header()
            print(f"{self.COLORS['WHITE']}Настройки:{self.COLORS['RESET']}")
            print(f"  1. Язык распознавания: {self.settings.get('language', 'ru')}")
            print(f"  2. Размер чанка (сек): {self.settings.get('chunk_size', 3)}")
            print(f"  3. Сохранять транскрипции: {'Да' if self.settings.get('save_transcriptions') else 'Нет'}")
            print(f"  4. Папка для сохранения: {self.settings.get('output_dir', 'transcriptions')}")
            print(f"  5. Сбросить настройки")
            print(f"  0. Назад")
            print()
            
            choice = input(f"{self.COLORS['YELLOW']}Выберите опцию (0-5): {self.COLORS['RESET']}").strip()
            
            if choice == "0":
                break
            elif choice == "1":
                lang = input(f"{self.COLORS['YELLOW']}Введите код языка (ru/en/de/fr/es): {self.COLORS['RESET']}").strip()
                if lang in ["ru", "en", "de", "fr", "es"]:
                    self.settings['language'] = lang
                    self.save_config()
            elif choice == "2":
                try:
                    chunk = int(input(f"{self.COLORS['YELLOW']}Введите размер чанка (1-10 сек): {self.COLORS['RESET']}"))
                    if 1 <= chunk <= 10:
                        self.settings['chunk_size'] = chunk
                        self.chunk_size_seconds = chunk
                        self.save_config()
                except:
                    pass
            elif choice == "3":
                self.settings['save_transcriptions'] = not self.settings.get('save_transcriptions', False)
                self.save_config()
            elif choice == "4":
                folder = input(f"{self.COLORS['YELLOW']}Введите путь к папке: {self.COLORS['RESET']}").strip()
                if folder:
                    self.settings['output_dir'] = folder
                    self.save_config()
            elif choice == "5":
                confirm = input(f"{self.COLORS['RED']}Вы уверены? (y/n): {self.COLORS['RESET']}").lower()
                if confirm == 'y':
                    self.settings = {
                        "last_model": "base",
                        "language": "ru",
                        "device": "auto",
                        "chunk_size": 3,
                        "save_transcriptions": False,
                        "output_dir": "transcriptions"
                    }
                    self.save_config()
                    print(f"{self.COLORS['GREEN']}Настройки сброшены.{self.COLORS['RESET']}")
                    time.sleep(1)
    
    def view_transcriptions(self):
        """Просмотр сохраненных транскрипций"""
        output_dir = self.settings.get('output_dir', 'transcriptions')
        
        if not os.path.exists(output_dir):
            print(f"{self.COLORS['YELLOW']}Папка с транскрипциями не найдена.{self.COLORS['RESET']}")
            time.sleep(2)
            return
        
        files = [f for f in os.listdir(output_dir) if f.endswith('.txt')]
        
        if not files:
            print(f"{self.COLORS['YELLOW']}Нет сохраненных транскрипций.{self.COLORS['RESET']}")
            time.sleep(2)
            return
        
        self.print_header()
        print(f"{self.COLORS['WHITE']}Сохраненные транскрипции:{self.COLORS['RESET']}")
        
        for i, file in enumerate(sorted(files, reverse=True)[:10]):  # Последние 10 файлов
            filepath = os.path.join(output_dir, file)
            size = os.path.getsize(filepath)
            print(f"  [{i+1}] {file} ({size} bytes)")
        
        print(f"\n  [0] Назад")
        
        choice = input(f"\n{self.COLORS['YELLOW']}Выберите файл для просмотра (0 для выхода): {self.COLORS['RESET']}").strip()
        
        if choice == "0":
            return
        
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(files):
                filepath = os.path.join(output_dir, files[idx])
                self.clear_screen()
                print(f"{self.COLORS['CYAN']}Содержимое файла: {files[idx]}{self.COLORS['RESET']}")
                print("-" * 60)
                
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                    print(content)
                
                print("-" * 60)
                input(f"\n{self.COLORS['YELLOW']}Нажмите Enter для продолжения...{self.COLORS['RESET']}")
        except:
            pass
    
    def test_microphone(self):
        """Тест микрофона"""
        self.print_header()
        print(f"{self.COLORS['WHITE']}Тест микрофона:{self.COLORS['RESET']}")
        print("Говорите в микрофон. Вы должны видеть уровень звука.")
        print("Нажмите Ctrl+C для остановки.\n")
        
        duration = 5  # секунд
        print("Начинаю запись через 3 секунды...")
        time.sleep(3)
        
        try:
            # Запись аудио
            recording = sd.rec(
                int(duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=1,
                dtype=np.float32
            )
            
            # Отображение прогресса
            for i in range(duration):
                print(f"Запись... {i+1}/{duration} сек")
                time.sleep(1)
            
            sd.wait()
            
            # Анализ записи
            audio_data = recording.flatten()
            max_amplitude = np.abs(audio_data).max()
            rms = np.sqrt(np.mean(audio_data**2))
            
            print(f"\n{self.COLORS['GREEN']}Тест завершен!{self.COLORS['RESET']}")
            print(f"Максимальная амплитуда: {max_amplitude:.4f}")
            print(f"Среднеквадратичное значение: {rms:.4f}")
            
            if max_amplitude < 0.01:
                print(f"{self.COLORS['RED']}Внимание: Уровень сигнала очень низкий! Проверьте микрофон.{self.COLORS['RESET']}")
            elif max_amplitude > 0.9:
                print(f"{self.COLORS['YELLOW']}Внимание: Возможно клиппирование (слишком громко).{self.COLORS['RESET']}")
            else:
                print(f"{self.COLORS['GREEN']}Микрофон работает нормально.{self.COLORS['RESET']}")
            
        except Exception as e:
            print(f"{self.COLORS['RED']}Ошибка теста микрофона: {e}{self.COLORS['RESET']}")
        
        input(f"\n{self.COLORS['YELLOW']}Нажмите Enter для продолжения...{self.COLORS['RESET']}")

def main():
    """Точка входа в программу"""
    parser = argparse.ArgumentParser(description='Локальное распознавание речи Whisper')
    parser.add_argument('--model', type=str, help='Модель для использования (tiny, base, small, medium, large)')
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda', 'auto'], help='Устройство для вычислений')
    parser.add_argument('--language', type=str, default='ru', help='Язык для распознавания')
    parser.add_argument('--chunk', type=int, default=3, help='Размер чанка в секундах')
    parser.add_argument('--config', type=str, default='whisper_config.json', help='Файл конфигурации')
    
    args = parser.parse_args()
    
    app = LocalWhisperApp(config_file=args.config)
    
    # Если переданы аргументы командной строки, используем их
    if args.model:
        app.settings['last_model'] = args.model
    
    if args.device:
        app.settings['device'] = args.device
    
    if args.language:
        app.settings['language'] = args.language
    
    if args.chunk:
        app.settings['chunk_size'] = args.chunk
        app.chunk_size_seconds = args.chunk
    
    app.save_config()
    
    # Запуск приложения
    app.run()

if __name__ == "__main__":
    main()