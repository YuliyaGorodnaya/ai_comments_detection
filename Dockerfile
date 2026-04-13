FROM python:3.10-slim-bullseye

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Устанавливаем torch из локального файла
COPY torch-2.0.1-cpu-linux.whl /tmp/torch.whl
RUN pip install --no-cache-dir /tmp/torch.whl

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app /app/app

RUN python -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('DeepPavlov/rubert-base-cased'); AutoModel.from_pretrained('DeepPavlov/rubert-base-cased')"

CMD ["uvicorn", "app.ml_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
