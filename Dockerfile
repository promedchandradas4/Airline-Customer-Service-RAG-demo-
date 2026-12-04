FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir numpy scikit-learn fastapi uvicorn
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "airline_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
