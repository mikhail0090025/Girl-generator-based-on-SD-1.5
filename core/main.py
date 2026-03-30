from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse

app = FastAPI()

# Монтируем статику (стили, картинки, JS)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Указываем путь к папке с шаблонами
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """
    Эндпоинт для отображения главной страницы.
    Jinja2 ищет файл index.html внутри папки templates.
    """
    return templates.TemplateResponse(
        request=request, 
        name="index.html", 
        context={} # Если нужны доп. переменные, пиши их сюда
    )

@app.get("/health")
async def health_check():
    return {"status": "healthy"}