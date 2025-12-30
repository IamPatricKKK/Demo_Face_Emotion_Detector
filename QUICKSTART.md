# 🚀 Quick Start Guide

Hướng dẫn nhanh để chạy dự án Customer Emotion Detection.

## ⚡ Cách nhanh nhất (3 bước)

### 1. Clone repository

```bash
git clone <repository-url>
cd Demo
```

### 2. Cài đặt dependencies

```bash
# Tạo virtual environment (khuyến nghị)
python -m venv venv

# Kích hoạt virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Cài đặt packages
pip install -r requirements.txt
```

**Hoặc dùng script setup tự động:**
```bash
python setup.py
```

### 3. Chạy ứng dụng

```bash
streamlit run app/streamlit_app.py
```

Ứng dụng sẽ mở tự động tại `http://localhost:8501`

## 📦 Dataset và Weights

### Dataset đã có sẵn

Dataset `Customer_Emotion.tar` đã được bao gồm trong repository. Nếu muốn extract để training:

```bash
python extract_dataset.py datasets/Customer_Emotion.tar
```

### Model Weights

- **Nếu có weights file**: Model sẽ tự động load từ `weights/emotion_resnet.pt`
- **Nếu chưa có**: App sẽ chạy ở chế độ demo với random weights (kết quả không chính xác)

Để train model từ dataset:

```bash
python train.py --data_dir data --epochs 20
```

## 🎯 Sử dụng nhanh

1. Mở Streamlit app: `streamlit run app/streamlit_app.py`
2. Upload ảnh có khuôn mặt
3. Chọn detector (MTCNN khuyến nghị)
4. Click "Run Emotion Detection"
5. Xem kết quả!

## ⚠️ Troubleshooting

### Lỗi import module
- Đảm bảo đang ở thư mục gốc của project
- Kiểm tra đã cài đặt tất cả dependencies: `pip install -r requirements.txt`

### MTCNN không hoạt động
- App sẽ tự động fallback về OpenCV detector
- Hoặc cài đặt: `pip install facenet-pytorch`

### GPU không được sử dụng
- Kiểm tra CUDA đã cài đặt: `python -c "import torch; print(torch.cuda.is_available())"`
- Nếu False, app sẽ tự động dùng CPU

## 📚 Chi tiết hơn

Xem [README.md](README.md) để biết thêm chi tiết về:
- Cấu trúc dự án
- Training model
- Cấu hình nâng cao
- Known limitations

