"""Запуск CEDR с контролем температуры ядра NVIDIA под WSL."""

import math
import os
import signal
import subprocess
import sys
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

import requests

CORE_LIMIT = 79.0
SENSOR_TIMEOUT = 4
SENSOR_MISSES = 3
MODEL = "qwen2.5:14b-instruct-q4_K_M"
OLLAMA = "http://localhost:11434"


def forward_readings(output, readings):
    for line in output:
        readings.put(line.strip())
    readings.put(None)


def core_temperature(readings):
    for miss in range(1, SENSOR_MISSES + 1):
        try:
            reading = readings.get(timeout=SENSOR_TIMEOUT)
            break
        except Empty:
            print(f"Датчик не ответил за {SENSOR_TIMEOUT} с ({miss}/{SENSOR_MISSES}).", flush=True)
    else:
        raise ValueError(f"Нет показаний датчика {SENSOR_TIMEOUT * SENSOR_MISSES} секунд подряд")
    if reading is None:
        raise ValueError("nvidia-smi завершил опрос")
    temperature = float(reading)
    if not math.isfinite(temperature):
        raise ValueError(f"Некорректная температура: {reading}")
    return temperature


def loaded_models():
    response = requests.get(f"{OLLAMA}/api/ps", timeout=5)
    response.raise_for_status()
    return [model["name"] for model in response.json()["models"]]


def run_worker(readings):
    try:
        highest = core_temperature(readings)
    except ValueError as error:
        raise SystemExit(f"Старт отменён: {error}") from error
    if highest >= CORE_LIMIT:
        raise SystemExit(f"Старт отменён: ядро уже {highest:.1f} °C")

    print(f"Старт при {highest:.1f} °C. Остановка при {CORE_LIMIT:.0f} °C по ядру.", flush=True)
    print(f"Остановка из WSL: kill -INT {os.getpid()}", flush=True)
    runner = Path(__file__).with_name("run_cedr_full.py")
    worker = subprocess.Popen([sys.executable, "-u", str(runner), *sys.argv[1:]], start_new_session=True)
    try:
        while worker.poll() is None:
            temperature = core_temperature(readings)
            highest = max(highest, temperature)
            if temperature >= CORE_LIMIT:
                print(f"Ядро достигло {temperature:.1f} °C. Останавливаю генерацию.", flush=True)
                break
    except KeyboardInterrupt:
        print("Получен запрос остановки.", flush=True)
    except (subprocess.SubprocessError, ValueError) as error:
        print(f"Телеметрия недоступна. Останавливаю генерацию: {error}", flush=True)
    finally:
        if worker.poll() is None:
            worker.send_signal(signal.SIGINT)
            try:
                worker.wait(timeout=40)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
                if MODEL in loaded_models():
                    requests.post(f"{OLLAMA}/api/generate", json={"model": MODEL, "keep_alive": 0},
                                  timeout=30).raise_for_status()
        print(f"Максимальная измеренная температура ядра: {highest:.1f} °C.", flush=True)
        print("Модели в памяти:", loaded_models(), flush=True)
    return worker.returncode


def main():
    sensor = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits", "--loop-ms=1000"],
        stdout=subprocess.PIPE, text=True, start_new_session=True,
    )
    readings = Queue()
    Thread(target=forward_readings, args=(sensor.stdout, readings), daemon=True).start()
    try:
        return run_worker(readings)
    finally:
        sensor.terminate()
        sensor.wait()


if __name__ == "__main__":
    sys.exit(main())
