# One image for the master and both workers: the cluster is the same software
# everywhere, only the entry command differs (see docker-compose.yml).
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      openjdk-17-jre-headless procps curl bash \
 && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64

WORKDIR /opt/cinescale
COPY requirements.txt ./
RUN pip install -r requirements.txt

ENV SPARK_HOME=/usr/local/lib/python3.11/site-packages/pyspark \
    PATH=/usr/local/lib/python3.11/site-packages/pyspark/bin:$PATH \
    PYSPARK_PYTHON=python3

COPY . .

EXPOSE 8080 7077 4040
CMD ["/bin/bash"]
