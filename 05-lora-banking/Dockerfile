FROM python:3.13-slim
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
ENV PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/models PYTHONUNBUFFERED=1
COPY --chown=user requirements.txt .
# The CPU-only build of PyTorch is several gigabytes smaller.
RUN pip install --no-cache-dir --user "$(grep ^torch== requirements.txt)" --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user app app
COPY --chown=user adapter adapter
RUN python -c "from app.main import Classifier; print(Classifier()('Where is my card?'))"
ENV HF_HUB_OFFLINE=1
EXPOSE 7860
HEALTHCHECK --start-period=60s CMD python -c "import os,urllib.request as u; u.urlopen(f'http://localhost:{os.getenv(\"PORT\",\"7860\")}/health')"
CMD ["sh", "-c", "exec uvicorn --factory app.main:create_app --host 0.0.0.0 --port ${PORT:-7860}"]
