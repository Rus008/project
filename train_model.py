"""
Обучение своей модели детекции продуктов для MediaPipe.

Как использовать:
1. Установить Python 3.9-3.11
2. pip install mediapipe-model-maker
3. Подготовить датасет (см. структуру ниже)
4. Запустить: python train_model.py
5. На выходе: custom_products.tflite — скопировать в assets/ проекта
"""

import os
import numpy as np
from mediapipe_model_maker import object_detector

# ──────────────────────────────────────────
# 1. ПОДГОТОВКА ДАТАСЕТА
# ──────────────────────────────────────────
# Структура папок:
#
# dataset/
# ├── images/
# │   ├── train/       ← фото для обучения (например, 100-500 шт)
# │   │   ├── img_001.jpg
# │   │   ├── img_002.jpg
# │   │   └── ...
# │   └── validation/  ← фото для проверки (20% от train)
# │       ├── img_101.jpg
# │       └── ...
# └── annotations/
#     ├── train.json   ← разметка в COCO формате
#     └── validation.json
#
# Формат COCO JSON (один объект):
# {
#   "images": [{"id": 1, "file_name": "img_001.jpg", "width": 1920, "height": 1080}],
#   "annotations": [
#     {
#       "id": 1,
#       "image_id": 1,
#       "category_id": 1,
#       "bbox": [x_min, y_min, width, height],  # в пикселях
#       "area": width * height,
#       "iscrowd": 0
#     }
#   ],
#   "categories": [
#     {"id": 1, "name": "tomato"},
#     {"id": 2, "name": "milk"},
#     {"id": 3, "name": "banana"},
#     {"id": 4, "name": "egg"},
#     {"id": 5, "name": "meat"},
#     {"id": 6, "name": "broccoli"}
#   ]
# }
#
# Инструменты для разметки:
# - labelImg (бесплатно, просто): pip install labelImg
# - CVAT (онлайн, для больших проектов)
# - Roboflow (удобно, экспорт в COCO)

DATA_DIR = "dataset"

# ──────────────────────────────────────────
# 2. ЗАГРУЗКА ДАТАСЕТА
# ──────────────────────────────────────────
print("Загрузка датасета...")
train_data = object_detector.Dataset.from_coco_folder(
    os.path.join(DATA_DIR, "images/train"),
    os.path.join(DATA_DIR, "annotations/train.json")
)
val_data = object_detector.Dataset.from_coco_folder(
    os.path.join(DATA_DIR, "images/validation"),
    os.path.join(DATA_DIR, "annotations/validation.json")
)

print(f"  train: {train_data.dataset_size} изображений")
print(f"  val:   {val_data.dataset_size} изображений")

# ──────────────────────────────────────────
# 3. НАСТРОЙКА МОДЕЛИ
# ──────────────────────────────────────────
spec = object_detector.SupportedModels.EFFICIENTDET_LITE2

config = object_detector.ObjectDetectorOptions(
    model_name=spec,
    # Количество эпох (чем больше, тем точнее, но дольше)
    epochs=50,
    batch_size=8,
    # Скорость обучения
    learning_rate=0.01,
    # Что делать с логами — summary writer
    # lr_decay = 0.95  # опционально
)

# ──────────────────────────────────────────
# 4. ЗАПУСК ОБУЧЕНИЯ
# ──────────────────────────────────────────
print("Старт обучения (может занять 1-3 часа на CPU)...")
print("  Рекомендуется GPU (Colab или локальный CUDA)")
print()

model = object_detector.create(
    train_data=train_data,
    validation_data=val_data,
    options=config
)

# ──────────────────────────────────────────
# 5. ЭКСПОРТ МОДЕЛИ
# ──────────────────────────────────────────
model.export(export_dir="output/")
print()
print("✅ Готово! Модель сохранена:")
print(f"   {os.path.abspath('output/custom_products.tflite')}")
print()
print("📌 Скопируй файл в Android проект:")
print("   cp output/custom_products.tflite /путь/к/app/src/main/assets/")
print()
print("📌 В ObjectDetectorHelper.kt замени имя модели:")
print("   .setModelAssetPath(\"custom_products.tflite\")")
