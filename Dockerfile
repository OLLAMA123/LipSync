FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libegl1 libgles2 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src src
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir '.[reader]'
ENV LIPREADING_CACHE=/cache
VOLUME /cache
ENTRYPOINT ["lipreading-mcp"]
