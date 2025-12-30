# Customer Emotion Detection

Hệ thống phát hiện và phân loại cảm xúc khách hàng từ ảnh sử dụng Deep Learning.

## ⚡ Quick Start

```bash
# 1. Clone repository
git clone <repository-url>
cd Demo

# 2. Cài đặt dependencies
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt

# 3. Chạy ứng dụng
streamlit run app/streamlit_app.py
```

**Hoặc dùng script setup tự động:**
```bash
python setup.py
streamlit run app/streamlit_app.py
```

Xem [QUICKSTART.md](QUICKSTART.md) để biết thêm chi tiết.

**Lưu ý về kích thước repository:**
- Dataset `Customer_Emotion.tar` và model weights có thể rất lớn
- Nếu file > 100MB, GitHub có thể từ chối. Có thể dùng Git LFS hoặc chia nhỏ file
- Repository đã được cấu hình để commit cả dataset và weights

## 🎯 Tính năng

- **Phát hiện nhiều khuôn mặt**: Tự động phát hiện tất cả khuôn mặt trong ảnh
- **Phân loại cảm xúc**: Dự đoán 6 loại cảm xúc (Happy, Neutral, Angry, Sad, Surprise, Disgust)
- **Giao diện trực quan**: Streamlit UI dễ sử dụng
- **Hỗ trợ GPU**: Chạy trên CPU hoặc CUDA (nếu có)

## 📋 Yêu cầu

- Python 3.8+
- pip

## 🚀 Cài đặt

### 1. Tạo môi trường ảo (khuyến nghị)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

## 💻 Chạy Demo

```bash
streamlit run app/streamlit_app.py
```

Ứng dụng sẽ mở tự động trong trình duyệt tại `http://localhost:8501`

## 📁 Cấu trúc Dự án

```
.
├── app/                      # UI demo
│   ├── streamlit_app.py      # Streamlit main app
│   └── ui_utils.py           # UI utilities
├── src/
│   ├── detectors/            # Face detection
│   │   ├── mtcnn_detector.py # MTCNN detector
│   │   └── opencv_detector.py # OpenCV fallback
│   ├── models/               # Emotion models
│   │   ├── emotion_resnet.py # ResNet architecture
│   │   └── model_loader.py   # Model loading
│   ├── pipeline/             # Processing pipeline
│   │   ├── preprocess.py     # Image preprocessing
│   │   ├── inference.py      # Inference logic
│   │   └── visualize.py      # Visualization
│   └── utils/                # Utilities
│       ├── config.py         # Configuration
│       └── io.py             # I/O functions
├── weights/                  # Model weights (user adds here)
│   └── emotion_resnet.pt     # Fine-tuned weights
├── datasets/                 # Dataset files (user adds here)
│   └── Customer_Emotion.tar  # Dataset tar file
├── data/                     # Extracted dataset (created after extraction)
├── sample_images/            # Sample images for testing
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## 🔧 Sử dụng Model Weights

### Định dạng Weights

Để sử dụng model đã fine-tune, đặt file weights vào `weights/emotion_resnet.pt`.

**Kiến trúc model:**
- Base: ResNet18 (hoặc ResNet50) pretrained trên ImageNet
- Final layer: Fully connected layer với 6 output classes
- Input size: 224x224 RGB images
- Normalization: ImageNet mean/std

**Format state_dict:**
```python
# Có thể là một trong các format sau:
# 1. Trực tiếp state_dict
torch.save(model.state_dict(), 'weights/emotion_resnet.pt')

# 2. Hoặc checkpoint dictionary
checkpoint = {
    'model_state_dict': model.state_dict(),
    'epoch': epoch,
    'optimizer_state_dict': optimizer.state_dict(),
    # ...
}
torch.save(checkpoint, 'weights/emotion_resnet.pt')
```

### Cách thêm Weights

1. Đặt file `emotion_resnet.pt` vào thư mục `weights/`
2. Reload ứng dụng Streamlit
3. Hệ thống sẽ tự động load weights nếu tìm thấy

**Lưu ý:** Nếu không có weights file, hệ thống sẽ chạy ở chế độ demo với random weights (kết quả không chính xác).

## 🎓 Training Model từ Dataset

Nếu bạn có file dataset đã gán nhãn (ví dụ: `Customer_Emotion.tar`), bạn có thể train model từ đầu:

### Bước 0: Đặt file Dataset

**Đặt file `Customer_Emotion.tar` vào một trong các vị trí sau:**

1. **Thư mục `datasets/` (khuyến nghị):**
   ```
   Demo/
   └── datasets/
       └── Customer_Emotion.tar
   ```

2. **Thư mục gốc của project:**
   ```
   Demo/
   └── Customer_Emotion.tar
   ```

3. **Hoặc bất kỳ đâu, chỉ cần chỉ định đường dẫn khi chạy script**

### Bước 1: Giải nén Dataset

**Nếu file ở thư mục `datasets/`:**
```bash
python extract_dataset.py datasets/Customer_Emotion.tar
```

**Nếu file ở thư mục gốc:**
```bash
python extract_dataset.py Customer_Emotion.tar
```

**Hoặc chỉ định đường dẫn đầy đủ:**
```bash
python extract_dataset.py "C:/path/to/Customer_Emotion.tar"
```

Script này sẽ:
- Giải nén dataset vào thư mục `data/`
- Kiểm tra và hiển thị cấu trúc dataset
- Thống kê số lượng ảnh theo từng lớp cảm xúc

**Cấu trúc dataset mong đợi:**
```
data/
├── train/
│   ├── Happy/
│   │   ├── image1.jpg
│   │   └── ...
│   ├── Neutral/
│   ├── Angry/
│   ├── Sad/
│   ├── Surprise/
│   └── Disgust/
└── val/          # (optional)
    ├── Happy/
    └── ...
```

Hoặc cấu trúc phẳng (flat):
```
data/
├── Happy/
├── Neutral/
├── Angry/
├── Sad/
├── Surprise/
└── Disgust/
```

### Bước 2: Training Model

```bash
python train.py --data_dir data --epochs 20 --batch_size 32
```

**Các tham số training:**
- `--data_dir`: Thư mục dataset (mặc định: `data`)
- `--epochs`: Số epochs (mặc định: 20)
- `--batch_size`: Batch size (mặc định: 32)
- `--lr`: Learning rate (mặc định: 0.001)
- `--model`: Kiến trúc model - `resnet18` hoặc `resnet50` (mặc định: `resnet18`)
- `--device`: Device - `cpu` hoặc `cuda` (tự động phát hiện nếu không chỉ định)
- `--output`: Đường dẫn lưu weights (mặc định: `weights/emotion_resnet.pt`)

**Ví dụ training với GPU:**
```bash
python train.py --data_dir data --epochs 30 --batch_size 64 --model resnet50 --device cuda
```

**Quá trình training sẽ:**
1. Load dataset từ `data/train/` và `data/val/` (nếu có)
2. Áp dụng data augmentation cho training set
3. Train model với ResNet pretrained trên ImageNet
4. Validate trên validation set (nếu có)
5. Lưu model tốt nhất vào `weights/emotion_resnet.pt`

**Lưu ý:**
- Nếu không có validation set, model sẽ chỉ train và lưu model cuối cùng
- Training có thể mất nhiều thời gian tùy vào kích thước dataset và hardware
- Khuyến nghị sử dụng GPU (CUDA) để training nhanh hơn

### Bước 3: Sử dụng Model đã Train

Sau khi training xong, model sẽ được lưu vào `weights/emotion_resnet.pt`. 
Bạn chỉ cần reload Streamlit app và model sẽ tự động được load!

```bash
streamlit run app/streamlit_app.py
```

## 🎨 Cách sử dụng UI

1. **Upload ảnh**: Chọn file ảnh (JPG/PNG) từ máy tính
2. **Chọn detector**: 
   - **MTCNN**: Chính xác hơn, khuyến nghị sử dụng
   - **OpenCV**: Fallback option, dễ cài đặt hơn
3. **Chọn device**: CPU hoặc CUDA (nếu có GPU)
4. **Chạy detection**: Click nút "Run Emotion Detection"
5. **Xem kết quả**: 
   - Ảnh với bounding boxes và labels
   - Bảng chi tiết từng khuôn mặt
   - Biểu đồ phân bố cảm xúc

## 📊 Output Format

Mỗi khuôn mặt được phát hiện sẽ có:
- **Bounding box**: Tọa độ (x1, y1, x2, y2)
- **Emotion label**: Một trong 6 cảm xúc
- **Confidence score**: Độ tin cậy (0-1)
- **Probabilities**: Xác suất cho tất cả các lớp

## ⚠️ Known Limitations

1. **OpenCV Haar Cascade**: 
   - Độ chính xác thấp hơn MTCNN
   - Có thể bỏ sót một số khuôn mặt
   - Khuyến nghị sử dụng MTCNN khi có thể

2. **Random Weights Mode**:
   - Kết quả không chính xác nếu chưa có weights fine-tuned
   - Chỉ dùng để test pipeline, không dùng cho production

3. **Image Quality**:
   - Ảnh mờ, thiếu sáng có thể ảnh hưởng đến độ chính xác
   - Khuôn mặt quá nhỏ (< 40px) có thể không được phát hiện

4. **Performance**:
   - Inference trên CPU có thể chậm với nhiều khuôn mặt
   - Khuyến nghị dùng GPU (CUDA) cho tốc độ tốt hơn

## 🔬 Pipeline Chi tiết

1. **Face Detection**: 
   - Phát hiện tất cả khuôn mặt trong ảnh
   - Trả về bounding boxes

2. **Face Cropping**:
   - Cắt từng khuôn mặt theo bounding box
   - Resize về 224x224

3. **Preprocessing**:
   - Normalize theo ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
   - Convert sang tensor

4. **Emotion Classification**:
   - Đưa vào ResNet model
   - Dự đoán cảm xúc với softmax probabilities

5. **Visualization**:
   - Vẽ bounding boxes
   - Ghi nhãn cảm xúc và confidence
   - Hiển thị kết quả

## 🛠️ Development

### Chạy tests (nếu có)

```bash
pytest tests/
```

### Cấu trúc code

- **Type hints**: Tất cả hàm chính có type hints
- **Docstrings**: Mỗi module và hàm quan trọng có docstring
- **Error handling**: Xử lý lỗi cơ bản cho các trường hợp edge cases

## 📦 Repository Setup

### Commit lên Git

Repository đã được cấu hình để commit:
- ✅ Dataset: `datasets/Customer_Emotion.tar`
- ✅ Model weights: `weights/emotion_resnet.pt` (nếu có)
- ✅ Tất cả source code
- ❌ Extracted data: `data/` (có thể regenerate từ .tar)
- ❌ Virtual environment: `venv/`

**Lưu ý về kích thước file:**
- Nếu file > 100MB, GitHub có thể từ chối commit
- Giải pháp: Sử dụng Git LFS hoặc chia nhỏ file
- Để dùng Git LFS: uncomment trong `.gitattributes` và chạy `git lfs install`

### Clone và chạy ngay

Sau khi clone, người dùng chỉ cần:
1. `pip install -r requirements.txt` (hoặc `python setup.py`)
2. `streamlit run app/streamlit_app.py`

Dataset và weights đã có sẵn trong repository!

## 📝 License

Dự án demo cho mục đích học tập và nghiên cứu.

## 🤝 Contributing

Nếu bạn muốn cải thiện dự án:
1. Fork repository
2. Tạo feature branch
3. Commit changes
4. Push và tạo Pull Request

## 📧 Contact

Nếu có câu hỏi hoặc vấn đề, vui lòng tạo issue trên repository.

---

**Lưu ý**: Đây là dự án demo. Để sử dụng trong production, cần:
- Model weights đã được fine-tune trên dataset phù hợp
- Validation và testing kỹ lưỡng
- Tối ưu hóa performance
- Xử lý edge cases đầy đủ

From:
Nguyễn Hoàng Gia Khiêm
Phạm Xuâ Trường
Nguyễn Minh Quang