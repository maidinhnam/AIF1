# Use cross-platform base image
FROM python:3.9-slim

# Working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    wget \
    build-essential \
    && rm -rf /var/lib/apt/lists/*



# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy Gradio source code
COPY src/web/gradio_app.py ./

# Expose port
EXPOSE 7860

# Run Gradio
CMD ["python", "gradio_app.py"]
