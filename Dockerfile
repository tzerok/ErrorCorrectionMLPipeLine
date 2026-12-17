# Debian 12: Debian 11 (bullseye) is out of support and its package servers are gone
FROM python:3.9-bookworm

WORKDIR /app

COPY requirements.txt .

# Spark 3.3 runs on Java 8, 11 or 17; bookworm ships Java 17
RUN apt-get update && \
    apt-get install -y --no-install-recommends openjdk-17-jdk-headless wget curl && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip

RUN pip install --no-cache-dir -r requirements.txt

ENV PYTHONUNBUFFERED=1
ENV SPARK_VERSION=3.3

COPY ./app .

CMD ["python", "main.py"]
