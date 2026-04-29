FROM node:20-bookworm

WORKDIR /app

RUN apt-get update \
  && apt-get install -y --no-install-recommends python3 python3-pip python3-venv \
  && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN python3 -m venv /opt/maif-venv \
  && /opt/maif-venv/bin/pip install --no-cache-dir --upgrade pip \
  && /opt/maif-venv/bin/pip install --no-cache-dir -r requirements.txt

COPY site/package*.json ./site/
RUN cd site && npm ci

COPY . .
RUN cd site && npm run build

ENV HOST=0.0.0.0
ENV PORT=4321
ENV MAIF_PYTHON=/opt/maif-venv/bin/python
ENV MAIF_RUNS_DIR=/data/maif-runs
ENV NODE_ENV=production

VOLUME ["/data"]
EXPOSE 4321

CMD ["node", "site/dist/server/entry.mjs"]
