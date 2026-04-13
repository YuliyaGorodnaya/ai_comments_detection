import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import logging

from .inference import predict_all

# 1. Логгирование
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)

# 2. FastAPI приложение
app = FastAPI(
    title="AI Comment Detection Service",
    description="Сервис инференса трёх моделей: TF-IDF+LogReg, TF-IDF+SVM, RuBERT",
    version="1.0.0",
)

# 3. CORS (на будущее)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # можно ограничить домены
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 4. Pydantic модели

class PredictRequest(BaseModel):
    text: str
    user_id: Optional[str] = None


class PredictResponse(BaseModel):
    input_text: str
    models: list


# 5. Healthcheck (для Docker и Airflow)
@app.get("/ping")
def ping():
    return {"status": "ok"}


# 6. Основной эндпоинт
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """
    Основной эндпоинт инференса.
    """
    logger.info(f"Получен запрос от user_id={req.user_id}")

    if not req.text or req.text.strip() == "":
        raise HTTPException(status_code=400, detail="Текст не может быть пустым")

    try:
        result = predict_all(req.text)
        logger.info("Инференс успешно выполнен")

        # !!! Это мы раскомментим, когда доберёмся до БД !!!
        # save_request(req, result)

        return result

    except Exception as e:
        logger.error(f"Ошибка инференса: {e}")
        raise HTTPException(status_code=500, detail="Ошибка при обработке текста")


# 7. Запуск (для локального режима)
if __name__ == "__main__":
    uvicorn.run(
        "app.ml_service.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
