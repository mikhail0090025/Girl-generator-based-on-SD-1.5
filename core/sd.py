import numpy as np
import torch
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
from peft import PeftModel, LoraConfig, get_peft_model
import os
import requests
import shutil

# Глобальный статус для API
generation_status = {
    "is_running": False,
    "current_step": 0,
    "total_steps": 0,
    "stage": "idle", # idle, base, refining, done
}

# 1. Определяем устройство
device = "cuda" if torch.cuda.is_available() else "cpu"
# Путь к модели внутри Docker-контейнера
model_path = "./sd15-model"

def load_pipeline():
    print(f"🖥️ Инициализация на устройстве: {device.upper()}")
    
    # Определяем точность в зависимости от устройства
    # На CPU float16 часто выдает ошибки или работает медленнее, поэтому ставим float32
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Ошибка: Папка {model_path} не найдена в образе!")

    print(f"📦 Загрузка модели из локальной папки: {model_path}...")
    
    # Загружаем СТРОГО локально
    pipe = StableDiffusionPipeline.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        local_files_only=True, # ГАРАНТИЯ: никакого интернета
        use_safetensors=True,  # Мы сохраняли в safetensors (это быстрее и безопаснее)
        safety_checker=None
    )
    
    pipe.to(device)
    
    # Оптимизация для CPU (если мы не на видюхе)
    if device == "cpu":
        # Это немного ускорит генерацию на процессоре
        pipe.enable_attention_slicing()
        # pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead")
    
    print(f"✅ SD 1.5 готова! Точность: {torch_dtype}")
    return pipe

# Инициализируем пайплайн при импорте модуля (Singleton)
# Чтобы при каждом запросе модель не грузилась заново в память
try:
    pipeline = load_pipeline()
except Exception as e:
    print(f"🚨 Критическая ошибка при загрузке SD: {e}")
    pipeline = None

my_lora_file = "./lora/pure_lora_weights.pt"

def load_my_lora(model, path, device="cuda"):
    if not os.path.exists(path):
        print("❌ Файл не найден!")
        return

    # 1. Загружаем сохраненный словарь
    saved_state_dict = torch.load(path, map_location=device)

    # 2. Получаем текущий словарь модели (уже обернутой в get_peft_model)
    current_model_dict = model.state_dict()

    # 3. Сопоставляем ключи.
    # Даже если префиксы (типа base_model.model) отличаются,
    # мы ищем совпадение по окончанию имени.
    cleaned_state_dict = {}
    for saved_key, saved_tensor in saved_state_dict.items():
        # Ищем, какой ключ в текущей модели заканчивается так же, как сохраненный
        found = False
        for current_key in current_model_dict.keys():
            if current_key.endswith(saved_key.replace("base_model.model.", "")):
                cleaned_state_dict[current_key] = saved_tensor
                found = True
                break

    # 4. Загружаем
    model.load_state_dict(cleaned_state_dict, strict=False)
    print(f"🔥 Насильно загружено {len(cleaned_state_dict)} тензоров из {len(saved_state_dict)}")

lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["to_q", "to_v", "to_k", "to_out.0"],
    lora_dropout=0.05,
    bias="none",
)

pipeline.unet = get_peft_model(pipeline.unet, lora_config)

# Теперь загружаем нашим методом
load_my_lora(pipeline.unet, my_lora_file, device=device)

# Проверяем сумму
final_sum = sum(p.sum().item() for n, p in pipeline.unet.named_parameters() if "lora" in n)
print(f"📊 Итоговая сумма после жесткой загрузки: {final_sum:.6f}")

def progress_callback(pipe, step_index, timestep, callback_kwargs):
    global generation_status
    # Мы прибавляем текущий шаг к общему счетчику
    generation_status["current_step"] += 1
    # Можно выводить в консоль для отладки
    # print(f"Stage: {generation_status['stage']} | Step: {generation_status['current_step']}/{generation_status['total_steps']}")
    return callback_kwargs

negative_prompt = (
    "cartoon, illustration, painting, deformed, disfigured, distorted face, " # Общее
    "bad anatomy, bad eyes, crossed eyes, disfigured teeth, extra teeth, open mouth, asian" # Детали лица
    "plastic skin, airbrushed, glossy, low resolution, blurry, double face, " # Качество
    "horror, creepy, unhuman" # Атмосфера
)

additional_prompt = "portrait photography, high resolution, masterpiece, best quality, photo-realistic"

def modify_prompt(base_prompt, additional):
    # Replace "Lora" with token SD 1.5 expects
    base_prompt = base_prompt.replace("Lora", "sks_girl")
    # Prompt improvement
    if additional.strip() == "":
        return base_prompt
    return f"{base_prompt}, {additional}"

def generate_image(user_prompt, negative_prompt="", num_inference_steps=50, guidance_scale=7.5):
    prompt = modify_prompt(user_prompt, additional_prompt)
    with torch.inference_mode():
        image = pipeline(
            prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            # eta=0.7
            # cross_attention_kwargs={"scale": 0.9} # Раскомментируй, если лора слишком сильно "ломает" картинку
        ).images[0]
    return image

def get_refine_pipeline():
    if not pipeline: return None
    print("🧼 Инициализация Refine Pipeline (Img2Img)...")
    refine_pipe = StableDiffusionImg2ImgPipeline(
        vae=pipeline.vae,
        text_encoder=pipeline.text_encoder,
        tokenizer=pipeline.tokenizer,
        unet=pipeline.unet,
        scheduler=pipeline.scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False
    ).to(device)
    return refine_pipe

refine_pipeline = get_refine_pipeline()

def refine_image(image, prompt, negative_prompt="", steps=30, strength=0.3, guidance=7.5):
    """
    Метод для шлифовки. 
    Рассчитываем шаги так, чтобы получить именно столько итераций, сколько заказали.
    """
    if not refine_pipeline: return image
    
    # Математика: чтобы получить 'steps' реальных шагов при 'strength', 
    # передаем в модель большее число.
    actual_steps = int(steps / strength)
    
    print(f"🧼 Шлифовка: запрашивали {steps} шагов, запускаем {actual_steps} (strength {strength})")
    
    final_prompt = modify_prompt(prompt) # Добавляем токены лоры и качество
    
    with torch.inference_mode():
        # Используем autocast для ускорения, если мы на CUDA
        context = torch.autocast("cuda") if device == "cuda" else torch.inference_mode()
        with context:
            refined_img = refine_pipeline(
                prompt=final_prompt,
                negative_prompt=negative_prompt,
                image=image.convert("RGB"),
                strength=strength,
                num_inference_steps=actual_steps,
                guidance_scale=guidance,
            ).images[0]
            
    return refined_img

def request_face_fix(image_path, fidelity=0.6):
    global generation_status
    generation_status["stage"] = "codeformer"
    print("🧠 Отправка на CodeFormer...")

    # В Docker-сети мы обращаемся по имени сервиса
    url = f"http://code_former:8001/process?w={fidelity}"
    
    try:
        with open(image_path, "rb") as f:
            files = {"image": ("img.png", f, "image/png")}
            # Ставим таймаут побольше, так как модель тяжелая
            response = requests.post(url, files=files, timeout=120)
        
        if response.status_code == 200:
            final_path = image_path.replace("_refined.png", "_final.png")
            with open(final_path, "wb") as f:
                f.write(response.content)
            return final_path
        else:
            print(f"❌ Ошибка CodeFormer: {response.status_code}")
            return image_path
    except Exception as e:
        print(f"🚨 Ошибка связи с CodeFormer: {e}")
        return image_path

def run_dual_pipeline(user_prompt, base_steps=25, refine_steps=30, strength=0.3, guidance=7.5):
    global generation_status
    
    # 0. Приводим к int на всякий случай
    base_steps = int(base_steps)
    refine_steps = int(refine_steps)
    
    # Считаем общее кол-во шагов корректно
    total_expected = base_steps + refine_steps + 1
    
    generation_status.update({
        "is_running": True,
        "current_step": 0,
        "total_steps": total_expected,
        "stage": "base"
    })
    
    try:
        # --- ЭТАП 1: ГЕНЕРАЦИЯ RAW ---
        print(f"🚀 Старт базы: {base_steps} шагов")
        prompt = modify_prompt(user_prompt, additional_prompt)
        
        with torch.inference_mode():
            raw_image = pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=base_steps,
                guidance_scale=guidance,
                callback_on_step_end=progress_callback 
            ).images[0]
        
        raw_path = "static/results/last_raw.png"
        raw_image.save(raw_path)

        # Подготавливаем пути заранее
        refined_path = "static/results/last_refined.png"

        # --- ЭТАП 2: ШЛИФОВКА (Только если шагов > 0) ---
        if refine_steps > 0:
            generation_status["stage"] = "refining"
            # Предотвращаем деление на ноль в strength (хотя strength обычно > 0)
            safe_strength = max(strength, 0.01)
            actual_refine_steps = int(refine_steps / safe_strength)
            
            print(f"🧼 Старт шлифовки: {refine_steps} шагов")
            
            with torch.inference_mode():
                context = torch.autocast("cuda") if device == "cuda" else torch.inference_mode()
                with context:
                    refined_image = refine_pipeline(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        image=raw_image.convert("RGB"),
                        strength=safe_strength,
                        num_inference_steps=actual_refine_steps,
                        guidance_scale=guidance,
                        callback_on_step_end=progress_callback
                    ).images[0]
            refined_image.save(refined_path)
        else:
            print("⏩ Шлифовка пропущена (refine_steps = 0)")
            # Если шлифовки нет, "подшлифованная" картинка — это просто копия базы
            # Это нужно, чтобы CodeFormer и фронтенд не сломались
            shutil.copyfile(raw_path, refined_path)
            # Прибавляем пропущенные шаги в счетчик, чтобы прогресс-бар не завис
            generation_status["current_step"] += refine_steps

        # --- ЭТАП 3: КОРРЕКЦИЯ ЛИЦА ---
        generation_status["stage"] = "face_fixing" 
        generation_status["current_step"] += 1
        
        # Теперь CodeFormer всегда берет файл last_refined.png
        final_img_path = request_face_fix(refined_path, fidelity=0.6)

        generation_status["stage"] = "done"
        print("✅ Цикл завершен успешно!")
        
        return {
            "raw": f"/{raw_path}",
            "polished": f"/{refined_path}",
            "final": f"/{final_img_path}"
        }

    except Exception as e:
        print(f"🚨 Критическая ошибка в пайплайне: {e}")
        generation_status["stage"] = "error"
        return None
    finally:
        generation_status["is_running"] = False