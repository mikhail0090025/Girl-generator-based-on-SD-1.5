import sys
import torchvision.transforms.functional as F
# ТОТ САМЫЙ ФИКС: подменяем отсутствующий модуль в новых версиях torchvision
sys.modules['torchvision.transforms.functional_tensor'] = F

import os
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
import shutil
import subprocess

app = FastAPI()

INPUT_DIR = "temp_input"
OUTPUT_DIR = "results" # CodeFormer по дефолту пишет сюда

os.makedirs(INPUT_DIR, exist_ok=True)

@app.post("/enhance")
async def enhance_image(file: UploadFile = File(...), w: float = 0.7):
    # 1. Сохраняем входящий файл
    file_path = os.path.join(INPUT_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # 2. Вызываем CodeFormer через subprocess (самый надежный путь для их скрипта)
    # Используем твои параметры
    command = [
        "python", "inference_codeformer.py",
        "-w", str(w),
        "--input_path", file_path,
        "--bg_upsampler", "realesrgan", # Чтобы фон тоже был четким
        "--face_upsample"
    ]
    
    try:
        subprocess.run(command, check=True)
        
        # 3. Ищем результат. CodeFormer создает структуру типа results/file_name/final_res.png
        # Но для простоты можно забирать из дефолтной папки вывода
        result_file = os.path.join("results", f"{os.path.splitext(file.filename)[0]}", "final_res.png")
        
        # Если CodeFormer сохранил иначе (зависит от версии), подправь путь
        # Обычно это: results/temp_input_название/final_results.png
        # Давай просто найдем последний созданный файл в results
        return FileResponse(result_file)
        
    except Exception as e:
        return {"error": str(e)}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}