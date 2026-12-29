FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /ml
COPY requirements.txt requirements.lock ./
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt -c requirements.lock
COPY simplay_ml ./simplay_ml
COPY configs ./configs
ENV PYTHONPATH=/ml
EXPOSE 8080
ENTRYPOINT ["python", "-m", "simplay_ml"]
