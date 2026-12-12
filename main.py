from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import cv2
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Đếm phương tiện bằng YOLOv8 và DeepSORT")
    parser.add_argument("--input", default="data/video1.mp4")
    parser.add_argument("--output", default="outputs/output_video1.mp4")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf phải nằm trong [0, 1]")
    if not Path(args.input).is_file():
        parser.error(f"Không tìm thấy video: {args.input}")
    if Path(args.input).resolve() == Path(args.output).resolve():
        parser.error("Video đầu vào và đầu ra phải khác nhau")
    # Khởi tạo mô hình YOLO + DeepSORT
    model = YOLO(args.weights)
    tracker = DeepSort(max_age=30)

    # Các lớp phương tiện cần đếm
    vehicle_classes = ["car", "bus", "truck", "motorcycle", "bicycle"]

    # Đường dẫn video
    input_video = args.input
    output_video = args.output
    Path(output_video).parent.mkdir(parents=True, exist_ok=True)

    # Đọc video vào
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {input_video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Không tạo được video: {output_video}")

    # Biến đếm
    counts = {cls: 0 for cls in vehicle_classes}
    counted_ids = set()

    # Vòng lặp xử lý từng khung hình
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Phát hiện bằng YOLO
        results = model(frame, conf=args.conf, verbose=False)[0]
        detections = []

        # Thu thập các phát hiện thuộc nhóm phương tiện
        for box in results.boxes:
            cls = model.names[int(box.cls)]
            if cls in vehicle_classes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                detections.append(([x1, y1, x2 - x1, y2 - y1], float(box.conf), cls))

        # Cập nhật theo dõi DeepSORT
        tracks = tracker.update_tracks(detections, frame=frame)

        # Xử lý từng đối tượng theo dõi
        for track in tracks:
            if not track.is_confirmed() or track.time_since_update != 0:
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()
            cls = track.get_det_class()
            x1, y1, x2, y2 = map(int, ltrb)

            # Vẽ khung
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"{cls}-{track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            # Đếm mỗi ID 1 lần duy nhất
            if track_id not in counted_ids:
                counted_ids.add(track_id)
                if cls in counts:
                    counts[cls] += 1

        # Hiển thị tổng đếm
        y0 = 30
        for c, v in counts.items():
            cv2.putText(frame, f"{c}: {v}", (10, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            y0 += 30

        out.write(frame)

    cap.release()
    out.release()

    # In kết quả
    print("✅ Đếm hoàn tất:", counts)

if __name__ == "__main__":
    main()
