# 1. Базовый образ
FROM my-girl-base:latest

# 5. Слой зависимостей из requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. СЛОЙ ЗАГРУЗКИ МОДЕЛИ (Кэшируем саму модель в образе)
# Мы создаем временный скрипт прямо здесь, чтобы "запечь" веса в слой
# Включаем логирование ошибок в консоль при сборке

RUN apt-get update && apt-get install -y ca-certificates && update-ca-certificates

# Аргумент, который можно передать при сборке
ARG HF_TOKEN
ENV HF_TOKEN=$HF_TOKEN

RUN echo "import os\n\
from huggingface_hub import login\n\
from diffusers import StableDiffusionPipeline\n\
import torch\n\
\n\
token = '$HF_TOKEN'\n\
print(f'TOKEN found: {bool(token)}')\n\
if token:\n\
    login(token=token)\n\
\n\
print('🚀 Starting download...')\n\
pipe = StableDiffusionPipeline.from_pretrained(\n\
    'runwayml/stable-diffusion-v1-5',\n\
    torch_dtype=torch.float16,\n\
    variant='fp16',\n\
    safety_checker=None\n\
)\n\
pipe.save_pretrained('./sd15-model')\n\
print('✅ Model saved successfully!')" > download_model.py

# Запускаем созданный файл
RUN python download_model.py && rm download_model.py

RUN pip install --no-cache-dir peft==0.7.1 accelerate==0.25.0

# 7. Слой приложения (копируем скрипты)
# Этот слой будет пересобираться быстрее всего
COPY . .

# Открываем порт для FastAPI
EXPOSE 8000

# Запуск приложения
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]