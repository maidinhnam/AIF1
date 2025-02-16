# Use cross-platform base image
FROM python:3.9-slim


# Working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    wget \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch (cross-platform)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src ./src

# Download model 
RUN gdown https://drive.google.com/drive/folders/1I5Zm0OMygEneRCHSs3VwBAJCc0729GCe -O ./asset --folder

# Expose port
EXPOSE 5000

# Run API
CMD ["python", "src/api/api.py"]
