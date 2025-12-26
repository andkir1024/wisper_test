#!/usr/bin/env python3
"""
Простая версия для быстрого запуска
"""

import whisper
import sounddevice as sd
import numpy as np
import sys
import time

def simple_whisper():
    """Простое распознавание речи в реальном времени"""
    print("=" * 50)
    print("ПРОСТОЕ РАСПОЗНАВАНИЕ РЕЧИ WHISPER")
    print("=" * 50)
    print()
    
    # Выбор модели
    print("Выберите модель:")
    print("  1. tiny (быстро, низкая точность)")
    print("  2. base (рекомендуется)")
    print("  3. small (медленнее, лучше точность)")
    
    choice = input("Ваш выбор (1-3): ").strip()
    
    model_map = {"1": "tiny", "2": "base", "3": "small"}
    model_name = model_map.get(choice, "base")
    
    print(f"\nЗагрузка модели {model_name}...")
    model = whisper.load_model(model_name)
    print("Модель загружена!")
    
    # Параметры аудио
    sample_rate = 16000
    chunk_duration = 3  # секунд
    audio_buffer = []
    
    def audio_callback(indata, frames, time_info, status):
        audio_buffer.append(indata.copy())
    
    print("\n" + "=" * 50)
    print("Говорите в микрофон...")
    print("Нажмите Ctrl+C для остановки")
    print("=" * 50 + "\n")
    
    try:
        with sd.InputStream(
            callback=audio_callback,
            channels=1,
            samplerate=sample_rate,
            blocksize=int(sample_rate * 0.5),
            dtype=np.float32
        ):
            while True:
                time.sleep(chunk_duration)
                
                if len(audio_buffer) > 0:
                    # Объединяем аудио
                    audio_np = np.concatenate(audio_buffer, axis=0)
                    audio_np = audio_np.flatten().astype(np.float32)
                    
                    if np.abs(audio_np).max() > 0:
                        audio_np = audio_np / np.abs(audio_np).max()
                    
                    # Транскрибация
                    result = model.transcribe(audio_np, language="ru")
                    text = result["text"].strip()
                    
                    if text:
                        print(f"📝 {text}")
                    
                    # Очистка буфера
                    audio_buffer.clear()
                    
    except KeyboardInterrupt:
        print("\n\nЗавершение работы...")
    except Exception as e:
        print(f"\nОшибка: {e}")

if __name__ == "__main__":
    simple_whisper()