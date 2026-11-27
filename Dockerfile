FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Expose port for REST API
EXPOSE 8000

# Default command: run REST API
CMD ["python3", "api.py"]
