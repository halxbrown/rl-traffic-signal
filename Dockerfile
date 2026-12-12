# Container for the live 3D demo (Cloud Run). Only the demo's runtime files are copied in.
FROM python:3.13-slim

WORKDIR /app
COPY demo/requirements.txt demo/requirements.txt
RUN pip install --no-cache-dir -r demo/requirements.txt

# The project's own simulator and agents, plus the final model's saved Q-tables
COPY traffic_env.py agent.py ./
COPY results/config_exp3_mixed.json results/q_table_exp3_mixed_seed0.npy results/q_table_exp3_mixed_seed1.npy results/q_table_exp3_mixed_seed2.npy results/
COPY demo/ demo/

# Cloud Run tells the container which port to listen on through $PORT
ENV PORT=8080
CMD exec uvicorn demo.app:app --host 0.0.0.0 --port ${PORT}