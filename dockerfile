# 1. Use the official lightweight Python base image
FROM python:3.14-slim

# 2. Set working directory inside the container
WORKDIR /app

# 3. Copy only dependency file first (for Docker caching)
COPY requirements.txt .

# 4. Install Python dependencies (add curl if you use MLflow local tracking URI)
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# 5. Copy the project, including the saved MLflow model and feature metadata
COPY . .

# Ensure logs are shown in real-time and the project root is importable.
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# 6. Expose FastAPI port
EXPOSE 8000

# 7. Run the FastAPI app using uvicorn
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]