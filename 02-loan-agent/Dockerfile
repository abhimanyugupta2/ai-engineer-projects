FROM python:3.13-slim
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
ENV PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 DATA_DIR=/home/user/data
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user app app
EXPOSE 7860
HEALTHCHECK --start-period=20s CMD python -c "import os,urllib.request as u; u.urlopen(f'http://localhost:{os.getenv(\"PORT\",\"7860\")}/health')"
CMD ["sh", "-c", "exec uvicorn --factory app.main:create_app --host 0.0.0.0 --port ${PORT:-7860}"]
