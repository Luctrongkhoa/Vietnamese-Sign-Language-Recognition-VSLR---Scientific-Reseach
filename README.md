# Vietnamese Sign Language Recognition (V-SPOTER)

Hệ thống nhận diện ngôn ngữ ký hiệu tiếng Việt (VSL) và tiếng Anh (WLASL) dựa trên dữ liệu khung xương (Pose-based Skeleton) sử dụng kiến trúc Transformer **SPOTER** (*Sign Pose-based Transformer*).

---

## 1. Cấu trúc thư mục dự án

```text
vietnamese-sign-language-recognition-v-spoter-main/
├── augmentations/          # Các module tăng cường dữ liệu khung xương
├── data/                   # Thư mục chứa bộ dữ liệu tiếng Anh (WLASL100)
├── data_structurization/   # Xử lý và định dạng cấu trúc dữ liệu đầu vào
├── datasets/               # Trình nạp dữ liệu (Dataset loaders) cho PyTorch
├── normalization/          # Chuẩn hóa tọa độ các điểm khớp (keypoints)
├── out-checkpoints/        # Thư mục lưu trọng số mô hình (checkpoints) sau khi huấn luyện
├── out-img/                # Thư mục lưu biểu đồ đánh giá (Loss, Accuracy, Confusion Matrix...)
├── spoter/                 # Kiến trúc lõi của mô hình SPOTER Transformer
├── vsl_data/               # Thư mục dữ liệu ngôn ngữ ký hiệu tiếng Việt (VSL)
│   ├── data/               # Các file dữ liệu đã trích xuất (.pkl)
│   └── videos/             # Video đầu vào thô dùng để trích xuất dữ liệu
├── build_data.py           # Script trích xuất tọa độ khung xương từ video
├── augmentation.py         # Script tăng cường dữ liệu chuỗi tọa độ
├── frame_augmentation.py   # Script tăng cường dữ liệu theo từng khung hình (frame)
├── train.py                # Script huấn luyện mô hình
├── testCHECKPOINT.py       # Script đánh giá và kiểm thử mô hình từ checkpoint
└── requirements.txt        # Danh sách các thư viện Python cần thiết
```

---

## 2. Cài đặt môi trường

### Bước 1: Cài đặt các thư viện phụ thuộc

```bash
pip install -r requirements.txt
```

### Bước 2: Cài đặt CUDA & PyTorch hỗ trợ GPU (Khuyên dùng nếu có card NVIDIA)

* Tải và cài đặt bộ công cụ CUDA Toolkit tại: [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads)
* Cài đặt PyTorch phiên bản tương thích với CUDA 11.8:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## 3. Chuẩn bị dữ liệu (Dataset)

Do kích thước các tập dữ liệu lớn (\~431 MB), toàn bộ dữ liệu đã được lưu trữ trên Google Drive. Vui lòng tải về và đặt đúng vào hai thư mục tương ứng:

* **Link tải dữ liệu:** Tải bộ dữ liệu từ Google Drive
* [vsl_data](https://drive.google.com/drive/folders/1zJ-sT8eZgSdByyQWvBxH7vxpt2TWGrbZ?usp=sharing)
* [data](https://drive.google.com/drive/folders/1VNVcDuK_rzNkg5E6Vw6iEYm06hN26SuK?usp=sharing)

Sau khi tải về và giải nén, sắp xếp các file theo đúng đường dẫn sau:

1. **Dữ liệu Ngôn ngữ ký hiệu Tiếng Việt (VSL):** Đặt các file (`vsl_train_final_augmented.pkl`, `vsl_val.pkl`, `vsl_test.pkl`,...) vào thư mục:

   ```text
   vsl_data/data/
   ```
2. **Dữ liệu Ngôn ngữ ký hiệu Tiếng Anh (WLASL100):** Đặt các file (`WLASL100_train_25fps.pkl`, `WLASL100_val_25fps.pkl`, `WLASL100_test_25fps.pkl`, `train.pkl`,...) vào thư mục:

   ```text
   data/
   ```

*(Tùy chọn) Nếu tự xây dựng và tăng cường dữ liệu từ đầu thông qua video gốc trong `vsl_data/videos/`, chạy lần lượt các lệnh sau:*

```bash
# 1. Trích xuất dữ liệu khung xương từ video đầu vào
python build_data.py

# 2. Tăng cường dữ liệu (Data Augmentation)
python augmentation.py

# 3. Tăng cường dữ liệu cấp độ khung hình (Frame Augmentation)
python frame_augmentation.py
```

---

## 4. Huấn luyện mô hình (Training)

Các file trọng số sau khi huấn luyện sẽ được lưu tự động vào thư mục `out-checkpoints/`.

### A. Huấn luyện trên GPU (`--device cuda`)

**1. Huấn luyện với bộ dữ liệu Tiếng Việt (VSL - 3.315 lớp):**

```bash
python -m train --experiment_name "my_vsl_experiment" --epochs 200 --lr 0.001 --training_set_path "vsl_data/data/vsl_train_final_augmented.pkl" --validation_set_path "vsl_data/data/vsl_val.pkl" --testing_set_path "vsl_data/data/vsl_test.pkl" --num_classes 3315 --device cuda
```

**2. Huấn luyện với bộ dữ liệu Tiếng Anh (WLASL100 - 100 lớp):**

* Bản tiêu chuẩn (25fps):

```bash
python -m train --experiment_name "my_experiment" --epochs 200 --lr 0.001 --training_set_path "data/WLASL100_train_25fps.pkl" --validation_set_path "data/WLASL100_val_25fps.pkl" --testing_set_path "data/WLASL100_test_25fps.pkl" --num_classes 100 --device cuda
```

* Bản có tăng cường theo thời gian (Temporal Augment):

```bash
python -m train --experiment_name "my_experiment" --epochs 200 --lr 0.001 --training_set_path "data/WLASL100_train_25fps_TemporalAugment.pkl" --validation_set_path "data/WLASL100_val_25fps.pkl" --testing_set_path "data/WLASL100_test_25fps.pkl" --num_classes 100 --device cuda
```

**3. Huấn luyện với các tập dữ liệu tùy chỉnh khác trong thư mục `data/`:**

* Sử dụng tập `train.pkl`, `test1.pkl`, `test2.pkl`:

```bash
python -m train --experiment_name "my_experiment" --epochs 200 --lr 0.001 --training_set_path "data/train.pkl" --validation_set_path "data/test1.pkl" --testing_set_path "data/test2.pkl" --num_classes 100 --device cuda
```

* Sử dụng tập `train_final.pkl` và `test1.csv`:

```bash
python -m train --experiment_name "gpu_experiment" --epochs 200 --training_set_path "data/train_final.pkl" --validation_set_path "data/test1.csv" --num_classes 100 --device cuda
```

* Sử dụng tập dữ liệu CSV đã tăng cường khung hình (`train_augment_frame.csv`):

```bash
python -m train --experiment_name "gpu_experiment" --epochs 200 --training_set_path "data/train_augment_frame.csv" --validation_set_path "data/test1.csv" --num_classes 100 --device cuda
```

### B. Huấn luyện trên CPU (`--device cpu`)

Dành cho trường hợp máy không có GPU rời:

```bash
python -m train --experiment_name "cpu_experiment" --epochs 200 --training_set_path "data/train_augment_frame.csv" --validation_set_path "data/test1.csv" --num_classes 100 --device cpu
```

---

## 5. Kiểm thử mô hình (Testing)

Sau khi huấn luyện xong và có file trọng số trong `out-checkpoints/`, chạy lệnh sau để đánh giá độ chính xác của mô hình trên tập kiểm thử:

```bash
python testCHECKPOINT.py
```
