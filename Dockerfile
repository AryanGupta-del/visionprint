FROM python:3.11-slim
WORKDIR /code
# CPU-only torch keeps the image small
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir $(grep -vE '^(#|torch)' requirements.txt)
COPY app app
COPY static static
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
