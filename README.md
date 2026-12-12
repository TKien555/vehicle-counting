# Vehicle Counting – Đếm phương tiện giao thông

Ứng dụng Computer Vision sử dụng YOLOv8n để phát hiện phương tiện và DeepSORT để theo dõi đối tượng qua các khung hình video. OpenCV đọc, vẽ thông tin và xuất video kết quả.

## Chức năng

- Phát hiện ô tô, xe buýt, xe tải, xe máy và xe đạp.
- Gán ID theo dõi và đếm mỗi ID một lần.
- Hiển thị bounding box, ID, loại phương tiện và tổng số đếm trên video.

Luồng xử lý: Video → YOLOv8 → DeepSORT → Đếm ID → Video kết quả.

## Cài đặt (Windows PowerShell, Python 3.10/3.11 đề xuất)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Chạy chương trình

Đặt video vào `data/video1.mp4`, sau đó chạy từ thư mục gốc:

```powershell
.\.venv\Scripts\python.exe main.py
```

Hoặc chỉ định đường dẫn:

```powershell
.\.venv\Scripts\python.exe main.py --input data/video1.mp4 --output outputs/result.mp4 --conf 0.4
```

YOLOv8n có thể tự tải trọng số ở lần chạy đầu (cần Internet). Video kết quả mặc định nằm tại `outputs/output_video1.mp4`.

## Cấu trúc

```text
Vehicle_Counting/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
├── outputs/
└── notebooks/
    └── Dem_phuong_tien.ipynb
```

Notebook Colab gốc được giữ lại, bỏ output đã lưu để giảm dung lượng. Video, trọng số và môi trường ảo không được đưa vào Git.

## Giới hạn

Phương pháp đếm theo ID duy nhất trong toàn bộ video, không phải đếm qua vạch hoặc theo hướng di chuyển. Nếu mất dấu và gán ID mới, một phương tiện có thể bị đếm lại. Chưa kiểm thử thực tế trên video vì không có video đầu vào đi kèm notebook.
