# Sign Language Recognition (VSL & WLASL)

Dự án nhận diện ngôn ngữ ký hiệu (hỗ trợ bộ dữ liệu VSL và WLASL100), bao gồm quy trình trích xuất dữ liệu từ video, tăng cường dữ liệu (data/frame augmentation), huấn luyện trên GPU/CPU và đánh giá mô hình.

---

## 1. Cài đặt môi trường (Installation)

### Cài đặt các thư viện cần thiết

```bash
pip install -r requirements.txt
```

### Cài đặt PyTorch hỗ trợ GPU (Tùy chọn - dành cho card đồ họa NVIDIA)

Nếu sử dụng GPU để tăng tốc quá trình huấn luyện, hãy cài đặt [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) hoặc cài đặt trực tiếp PyTorch bản hỗ trợ CUDA 11.8:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## 2. Chuẩn bị & Tăng cường dữ liệu (Data Preparation)

Thực hiện lần lượt các bước dưới đây để xây dựng tập dữ liệu từ video đầu vào và áp dụng các kỹ thuật tăng cường dữ liệu:

1. **Trích xuất dữ liệu từ video đầu vào:**

   ```bash
   python build_data.py
   ```

2. **Tăng cường dữ liệu (Data Augmentation):**

   ```bash
   python augmentation.py
   ```

3. **Tăng cường khung hình (Frame Augmentation):**

   ```bash
   python frame_augmentation.py
   ```

---

## 3. Huấn luyện mô hình (Training)

Bạn có thể lựa chọn cấu hình huấn luyện phù hợp với bộ dữ liệu (VSL hoặc WLASL100) và phần cứng hiện có (GPU hoặc CPU).

### Huấn luyện bằng GPU (`--device cuda`)

* **Bộ dữ liệu VSL (3315 lớp):**

  ```bash
  python -m train --experiment_name "my_vsl_experiment" --epochs 200 --lr 0.001 --training_set_path "vsl_data/data/vsl_train_final_augmented.pkl" --validation_set_path "vsl_data/data/vsl_val.pkl" --testing_set_path "vsl_data/data/vsl_test.pkl" --num_classes 3315 --device cuda
  ```

* **Bộ dữ liệu WLASL100 (25 FPS):**

  ```bash
  python -m train --experiment_name "my_experiment" --epochs 200 --lr 0.001 --training_set_path "data/WLASL100_train_25fps.pkl" --validation_set_path "data/WLASL100_val_25fps.pkl" --testing_set_path "data/WLASL100_test_25fps.pkl" --num_classes 100 --device cuda
  ```

* **Bộ dữ liệu WLASL100 (25 FPS + Temporal Augmentation):**

  ```bash
  python -m train --experiment_name "my_experiment" --epochs 200 --lr 0.001 --training_set_path "data/WLASL100_train_25fps_TemporalAugment.pkl" --validation_set_path "data/WLASL100_val_25fps.pkl" --testing_set_path "data/WLASL100_test_25fps.pkl" --num_classes 100 --device cuda
  ```

* **Huấn luyện với các tập dữ liệu tùy chỉnh khác (100 lớp):**

  * Sử dụng file `.pkl` đầy đủ tập train/val/test:

    ```bash
    python -m train --experiment_name "my_experiment" --epochs 200 --lr 0.001 --training_set_path "data/train.pkl" --validation_set_path "data/test1.pkl" --testing_set_path "data/test2.pkl" --num_classes 100 --device cuda
    ```
  * Sử dụng `train_final.pkl` và tập validation dạng `.csv`:

    ```bash
    python -m train --experiment_name "gpu_experiment" --epochs 200 --training_set_path "data/train_final.pkl" --validation_set_path "data/test1.csv" --num_classes 100 --device cuda
    ```
  * Sử dụng dữ liệu đã tăng cường khung hình (`train_augment_frame.csv`):

    ```bash
    python -m train --experiment_name "gpu_experiment" --epochs 200 --training_set_path "data/train_augment_frame.csv" --validation_set_path "data/test1.csv" --num_classes 100 --device cuda
    ```

### Huấn luyện bằng CPU (`--device cpu`)

Sử dụng lệnh sau nếu máy tính không có GPU rời hỗ trợ CUDA:

```bash
python -m train --experiment_name "cpu_experiment" --epochs 200 --training_set_path "data/train_augment_frame.csv" --validation_set_path "data/test1.csv" --num_classes 100 --device cpu
```

---

## 4. Đánh giá và Kiểm thử (Testing)

Chạy script kiểm thử trên checkpoint đã huấn luyện:

```bash
python testCHECKPOINT.py
```