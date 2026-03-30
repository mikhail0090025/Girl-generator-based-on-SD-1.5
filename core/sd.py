import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from diffusers import StableDiffusionPipeline
from peft import PeftModel, LoraConfig, get_peft_model
import os

import torch
import os
from diffusers import StableDiffusionPipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "runwayml/stable-diffusion-v1-5"
local_dir = "./sd15-model"

print(f"🖥️ Устройство: {device}")
print(f"📦 Начинаю умную загрузку SD 1.5...")

# Используем from_pretrained — это самый надежный способ
# variant="fp16" заставит его искать файлы типа pytorch_model.fp16.bin
pipeline = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float32, # Оставляем float32 для стабильности обучения, как мы решили
    variant="fp16",            # А качаем только легкие веса
    safety_checker=None,
    use_safetensors=False      # Если хочешь именно .bin файлы
)

# Сохраняем локально, чтобы потом не качать заново
pipeline.save_pretrained(local_dir)

pipeline.to(device)

print(f"✅ Модель сохранена в {local_dir} и готова к работе!")
print(f"📊 Тип данных в UNet: {pipeline.unet.dtype}")