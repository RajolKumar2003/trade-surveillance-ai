FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY surveillance ./surveillance
COPY static ./static
COPY results ./results
ENV DB_PATH=/app/data/surveillance.db
EXPOSE 8000
CMD ["uvicorn", "surveillance.api:app", "--host", "0.0.0.0", "--port", "8000"]
