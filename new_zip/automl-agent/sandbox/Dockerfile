FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl \
    HOME=/tmp PYTHONPATH=/opt/harness
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --default-timeout=100 --retries 8 -r /tmp/requirements.txt && rm /tmp/requirements.txt
COPY harness.py /opt/harness/harness.py
USER nobody
WORKDIR /work
