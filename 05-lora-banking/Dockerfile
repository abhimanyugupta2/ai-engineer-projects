# Step 1: make the small model. This needs PyTorch and about 2 GB of memory, but only while building.
FROM python:3.13-slim AS shrink
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
COPY requirements.txt requirements-shrink.txt ./
# The CPU-only build of PyTorch is several gigabytes smaller.
RUN pip install "$(grep ^torch== requirements-shrink.txt)" --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-shrink.txt
COPY adapter adapter
COPY app app
COPY train/__init__.py train/shrink.py train/
RUN python -m train.shrink

# Step 2: the app itself, without PyTorch. It fits in 512 MB of memory.
FROM python:3.13-slim
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
ENV PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user --from=shrink /build/model model
COPY --chown=user app app
RUN python -c "from app.main import Classifier; print(Classifier()('Where is my card?'))"
EXPOSE 7860
HEALTHCHECK --start-period=60s CMD python -c "import os,urllib.request as u; u.urlopen(f'http://localhost:{os.getenv(\"PORT\",\"7860\")}/health')"
CMD ["sh", "-c", "exec uvicorn --factory app.main:create_app --host 0.0.0.0 --port ${PORT:-7860}"]
