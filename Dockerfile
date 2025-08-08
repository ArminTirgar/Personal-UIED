FROM python:3.9-slim

# نصب ابزارهای مورد نیاز
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    build-essential \
    cmake \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# ارتقای pip
RUN pip install --upgrade pip

# نصب numpy دقیقاً نسخه‌ای که با opencv سازگاره
RUN pip install numpy==1.24.4

# نصب opencv بدون اینکه numpy جدید نصب بشه
RUN pip install --no-deps opencv-python==4.6.0.66

# نصب PaddlePaddle و PaddleOCR
RUN pip install paddlepaddle==2.6.1 paddleocr==2.6.1.3

# کپی پروژه
COPY . /app
WORKDIR /app
