# Image de l'agent (pod « autoscaler-agent »). Versions figées (ENF-07).
FROM python:3.11.9-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY agent/ agent/
COPY sim/ sim/
COPY eval/ eval/
COPY loadgen/ loadgen/
COPY configs/ configs/
COPY models/ models/
RUN useradd -u 10001 -m agent && chown -R agent /app
USER 10001
EXPOSE 8000
ENTRYPOINT ["python", "-m", "agent"]
CMD ["serve", "--config", "configs/k8s.yaml", "--arm", "hybride", "--in-cluster"]
