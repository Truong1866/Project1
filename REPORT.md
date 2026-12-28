# BÁO CÁO DỰ ÁN: SMART VISION — HỆ THỐNG CAMERA GIÁM SÁT THÔNG MINH

---

## 1. Giới thiệu chung (Introduction)

### 1.1. Tổng quan về dự án
**Smart Vision** là ứng dụng giám sát video thông minh đa nền tảng (Linux / Windows) viết bằng Python, được thiết kế để phân tích đồng thời nhiều luồng hình ảnh thời gian thực (Webcam máy tính, Camera IP qua RTSP/HTTP và tệp video cục bộ MP4/AVI/MKV). Hệ thống tự động phát hiện chuyển động có lọc nhiễu, phát hiện người, theo dõi đối tượng liên khung hình, nhận diện khuôn mặt người quen/người lạ, bám theo mục tiêu bằng camera ảo (Focus), lưu trữ nhật ký sự kiện và gửi cảnh báo tức thì qua **Discord** hoặc **Telegram Bot**.

Điểm đặc biệt của dự án là khả năng **tối ưu hóa sâu cho phần cứng phổ thông sử dụng đồ họa tích hợp Intel iGPU (Iris Xe)** thông qua **OpenVINO Native** mà không yêu cầu GPU rời NVIDIA/CUDA, đồng thời vẫn duy trì trải nghiệm giao diện desktop mượt mà (60 FPS) ngay cả khi xử lý nhiều luồng video cùng lúc.

### 1.2. Tiêu chí sau cùng (Design Goals)
Dự án được xây dựng hướng tới 7 tiêu chí cốt lõi sau:

| STT | Tiêu chí | Giải pháp đáp ứng trong hệ thống |
| :-: | :--- | :--- |
| 1 | **Hiển thị mượt, không phụ thuộc tốc độ AI** | Tách biệt hoàn toàn luồng đọc khung hình (đúng FPS gốc), luồng phát hiện chuyển động, luồng suy luận AI và luồng vẽ giao diện (60 FPS). |
| 2 | **Tiết kiệm tài nguyên & chống báo động giả** | Dùng bộ lọc chuyển động 5 tầng kết hợp bản đồ nhiễu tự học (*Clutter Map*) để chỉ "đánh thức" AI khi có khả năng là người, bỏ qua cây rung, bóng đổ, đổi sáng. |
| 3 | **Hỗ trợ đa nguồn & đa ô hiển thị** | Hỗ trợ đồng thời Webcam (tự bật/tắt khi chuyển chế độ), nhiều Camera mạng (RTSP-TCP tự kết nối lại) và kéo thả nhiều file Video; tự động chia lưới 1 ô / 2×2 và phân trang (4 ô/trang). |
| 4 | **Phát lại video đã qua AI trong RAM** | Đệm khung hình video bằng nén JPEG nhẹ trong RAM (giới hạn cấu hình, mặc định 512 MB); vẽ trực tiếp box & nhãn tiếng Việt của AI lưu vào frame trong RAM, hỗ trợ Pause, kéo thanh thời gian tua tức thì mà không cần chạy lại AI. |
| 5 | **Bám theo mục tiêu thông minh (Focus)** | Hai chế độ *Tiết kiệm* (chỉ quét ROI động quanh mục tiêu) và *Toàn bộ* (mở ô phóng to riêng); chuyển động phóng to mượt bằng bộ lọc Kalman + camera ảo giảm chấn tới hạn. |
| 6 | **Nhận diện & cảnh báo chính xác, ít nhiễu** | Cơ chế bỏ phiếu khuôn mặt đa khung hình, theo dõi vòng đời xuất hiện (*vào / ra / bị che khuất*, gom đợt khởi động) và hỗ trợ bật/tắt cảnh báo đa kênh (**Discord** & **Telegram Bot**) trực tiếp trên giao diện. |
| 7 | **Kiến trúc phân tầng, dễ mở rộng & kiểm thử** | Tách rạch ròi `PresentLayer` – `BusinessLayer` – `DataLayer` – `Utils`; toàn bộ lõi nghiệp vụ không phụ thuộc Qt nên có thể chạy kiểm thử tự động độc lập. |

### 1.3. Công nghệ sử dụng (Tech Stack)

| Nhóm công nghệ | Thư viện / Nền tảng | Vai trò cụ thể trong dự án |
| :--- | :--- | :--- |
| **Ngôn ngữ & Runtime** | Python 3.11 / 3.12 | Ngôn ngữ triển khai toàn bộ hệ thống và bộ kiểm thử `unittest`. |
| **Suy luận AI tăng tốc** | **OpenVINO** (`openvino==2026.4.1`), **ONNX Runtime OpenVINO EP** (`onnxruntime-openvino==1.24.1`) | Chạy YOLO thuần OpenVINO (không cần PyTorch/Ultralytics khi vận hành) và chạy InsightFace trên Intel iGPU (`GPU_FP16`) với cơ chế tự rơi về CPU khi cần. |
| **Mô hình Thị giác AI** | **YOLOv8n / YOLOv8s** (OpenVINO IR FP16), **InsightFace `buffalo_s`** (SCRFD-500M + MobileFaceNet) | Phát hiện người (class `person`) linh hoạt theo tốc độ/độ chuẩn và phát hiện/trích xuất đặc trưng khuôn mặt 512 chiều. |
| **Xử lý ảnh & Tracking** | **OpenCV** (`4.11`), **NumPy** (`1.26`), **SciPy** (`1.17`), **Pillow** (`12.3`) | Đọc luồng RTSP/File, MOG2 trừ nền, ghép nối Hungarian trong ByteTrack, bộ lọc Kalman, mã hóa JPEG đệm RAM và vẽ nhãn Unicode tiếng Việt lên khung hình. |
| **Giao diện Desktop** | **PySide6** (`6.11`, Qt6) | Giao diện tối hiện đại, vẽ khung hình/overlay bằng `QPainter`, bảng cài đặt nổi, lưới video phân trang, thanh thời gian tương tác & công tắc thông báo. |
| **Lưu trữ dữ liệu** | **SQLite3**, **JSON + NPZ** (NumPy binary) | Lưu lịch sử sự kiện & ảnh chụp (`events.db`), lưu cơ sở dữ liệu vector khuôn mặt chuẩn hóa (`known_faces.json` + `.npz`, tương thích ngược `.pkl`). |
| **Cấu hình & Cảnh báo** | **PyYAML**, **`urllib.request`** (chuẩn Python) | Phân tách `config.yaml` (chung) và `config.local.yaml` (cục bộ chứa token, bỏ qua trên Git); gửi HTTP bất đồng bộ tới Discord Webhook & Telegram Bot API. |

---

## 2. Pipeline hoạt động chính của dự án

### 2.1. Kiến trúc đa luồng bất đồng bộ
Thay vì chạy tuần tự *Đọc khung → Chạy AI → Hiển thị* (dễ gây giật hình khi AI mất 30–80 ms), [pipeline.py](BusinessLayer/pipeline.py) tách hệ thống thành 4 nhóm luồng độc lập giao tiếp qua bộ nhớ dùng chung an toàn luồng và hàng đợi có kiểm soát:

```mermaid
flowchart LR
    subgraph Input["1. Luồng đọc đầu vào (1 thread / nguồn)"]
        CAM["Webcam / RTSP / Video File"] --> IM["InputManager"]
        IM <--> RAM["RamVideoBuffer (JPEG trong RAM cho Video)"]
    end

    subgraph Motion["2. Luồng Chuyển động (MotionLoop ~15 Hz)"]
        IM -- "clean_frame" --> MD["MotionDetector (MOG2 + 5 lớp lọc)"]
        MD --> GATE{"Cổng AI (IDLE / ACTIVE)"}
    end

    subgraph AI["3. Luồng Suy luận AI (1 AILoop / iGPU)"]
        Q["Queue (tối đa 1 việc chờ / nguồn)"] --> ENG["InferenceEngine"]
        ENG --> YOLO["YOLOv8n / YOLOv8s OpenVINO"]
        YOLO --> BT["ByteTracker (Kalman XYAH)"]
        BT --> FACE["InsightFace buffalo_s + FaceDatabase"]
        FACE --> DRAW["Vẽ box + nhãn tiếng Việt -> Lưu vào RamVideoBuffer"]
    end

    subgraph Out["4. Sự kiện, Cảnh báo & Giao diện"]
        FACE --> BUS["EventBus"]
        BUS --> DB["SQLite EventRepository + Snapshot"]
        BUS --> NM["NotificationManager (Discord & Telegram Bot)"]
        BUS --> UI["MainWindow / VideoGrid (PySide6 60 FPS)"]
        IM -- "display_frame + metadata" --> UI
    end

    GATE -- "Đủ điều kiện nhịp AI" --> Q
```

### 2.2. Diễn giải chi tiết từng giai đoạn

1. **Thu nhận nguồn & Bộ đệm Video trong RAM** ([input_manager.py](BusinessLayer/input_manager.py), [video_buffer.py](BusinessLayer/video_buffer.py)):
   - **Camera / RTSP**: Đọc liên tục để luôn giữ khung hình mới nhất; dùng `rtsp_transport;tcp` giảm vỡ hình và tự động kết nối lại sau `reconnect_delay` nếu mất tín hiệu.
   - **Tệp Video (MP4/AVI/MKV...)**: Phát đúng FPS gốc và lưu từng frame vào `RamVideoBuffer` dưới dạng nén JPEG (mặc định chất lượng `85`, giới hạn `512 MB/video`, tự giải phóng byte cũ nhất khi vượt ngưỡng nhưng vẫn giữ metadata).
   - **Lưu kết quả AI vào video trong RAM**: Khi luồng AI quét xong khung `vidx`, hệ thống lấy khung gốc sạch từ vòng đệm `_recent_raw`, vẽ trực tiếp khung người, khung mặt nét đứt và nhãn tiếng Việt (`draw_tracks_on_frame` với cache bitmap từ Pillow) rồi ghi đè vào bộ đệm RAM và đánh dấu `processed = True`. Khi người dùng **Pause**, **tua thanh thời gian (Seek)** hoặc **phát lại từ đầu**, các khung đã xử lý được phát thẳng từ RAM mà **không chạy lại AI** và **không phát trùng thông báo**.

2. **Cổng AI (AI Gate) & Bộ lọc chuyển động** ([motion_detector.py](BusinessLayer/motion_detector.py), [state_machine.py](BusinessLayer/state_machine.py)):
   - Luồng `MotionLoop` chạy nhẹ ở `15 FPS` trên ảnh thu nhỏ rộng `320 px` (chỉ vài ms/khung).
   - Khi phát hiện chuyển động hợp lệ liên tiếp `confirm_frames = 3` lần, cổng chuyển từ `IDLE` sang `ACTIVE` để đẩy khung vào hàng đợi AI (`ai_fps = 10`).
   - Nếu có người đứng yên (không còn chuyển động), AI giảm xuống `idle_ai_fps = 2` để tiếp tục bám dõi tiết kiệm tài nguyên.
   - Nếu quá `no_person_timeout = 1.5s` không thấy người: đóng cổng về `IDLE`. Nếu cả đợt mở cổng không thấy người nào, pipeline gọi `motion.report_false_alarm()` để cộng điểm vùng đó vào **Clutter Map** (học vùng nhiễu như tán cây/quạt).

3. **Suy luận AI, Tracking & Nhận diện khuôn mặt** ([inference_engine.py](BusinessLayer/Inference/inference_engine.py), [tracker.py](BusinessLayer/Inference/tracker.py)):
   - Chỉ có **1 luồng AI duy nhất** phục vụ luân phiên tất cả các nguồn đang mở cổng, mỗi nguồn tối đa 1 tác vụ chờ (`ctx.ai_pending`) để tránh dồn ứ độ trễ.
   - YOLO phát hiện các khung người (`person_conf = 0.30`), chuyển cho **ByteTracker** gán `track_id` ổn định xuyên suốt các khung hình.
   - Với các track chưa chốt danh tính (tối đa `max_per_run = 2` người/lượt, ưu tiên người lâu chưa kiểm tra), hệ thống cắt 60% phía trên khung người (`head_ratio = 0.60`), đưa qua InsightFace và so khớp với `FaceDatabase`. Cơ chế bỏ phiếu yêu cầu `confirm_known = 2` lần khớp liên tiếp để chốt *Người quen*, hoặc `confirm_unknown = 3` lần không khớp để chốt *Người lạ*.

4. **Chế độ Focus bám mục tiêu** ([focus.py](BusinessLayer/focus.py)):
   - Khi người dùng kích hoạt Focus vào một người (`🎯 Focus` hoặc `Ctrl + Nhấp`):
     - **Chế độ Tiết kiệm (`eco`)**: Bỏ qua cổng chuyển động và ByteTrack; chỉ quét vùng **ROI động** xung quanh vị trí dự đoán bởi bộ lọc Kalman (ROI tự thu nhỏ khi đứng yên, tự nới rộng theo vận tốc/gia tốc hoặc nhân `×1.6` khi quét hụt), đồng thời ô video chính phóng to mượt theo mục tiêu bằng camera ảo.
     - **Chế độ Toàn bộ (`full`)**: Vẫn quét cả khung + ByteTrack bình thường và hiển thị khung phóng to mục tiêu ở cửa sổ phụ `FocusPane` bên cạnh.

```mermaid
stateDiagram-v2
    direction LR
    state "AI Gate (Cổng AI)" as G {
        [*] --> IDLE
        IDLE --> ACTIVE : "Chuyển động hợp lệ >= 3 khung (hoặc Video mới mở)"
        ACTIVE --> IDLE : "Không thấy người > 1.5s (học nhiễu nếu báo giả)"
    }
    state "FocusController (Bám mục tiêu)" as F {
        [*] --> F_IDLE
        F_IDLE --> ACQUIRE : "Người dùng chọn mục tiêu"
        ACQUIRE --> TRACK : "Xác nhận đủ 3 lượt (zoom dần)"
        TRACK --> LOST : "Hụt >= 4 lượt hoặc quá 1.5s"
        LOST --> ACQUIRE : "Tìm lại bằng định danh / HSV Re-ID"
        ACQUIRE --> F_IDLE : "Huỷ (Esc)"
        TRACK --> F_IDLE : "Huỷ (Esc)"
        LOST --> F_IDLE : "Huỷ (Esc)"
    }
```

5. **Theo dõi vòng đời xuất hiện (Presence Tracking), Lưu trữ & Cảnh báo** ([event_bus.py](Utils/event_bus.py), [notification_manager.py](BusinessLayer/notification_manager.py)):
   - Khi người mới xuất hiện: gom các sự kiện trong cửa sổ khởi động `2.5s` (*startup burst*) thành 1 tin nhắn nhiều dòng; sau đó mỗi track mới chỉ thông báo **vào** đúng 1 lần.
   - Khi track biến mất khỏi ByteTracker: dựa vào tọa độ cuối cùng và vận tốc `(vx, vy)` của bộ lọc Kalman để ngoại suy xem đối tượng đã vượt ra ngoài biên khung hình (**ra**) hay vẫn còn nằm bên trong khung (**bị che khuất**).
   - Tin nhắn chuẩn dạng `#HH:MM:SS #<track_id> [#Tên] <trạng thái>` được phát qua `EventBus` tới:
     - **SQLite (`EventRepository`)** + lưu ảnh crop snapshot vào `Data/snapshots/`.
     - **NotificationManager**: gửi độc lập bất đồng bộ tới **Discord Webhook** và/hoặc **Telegram Bot** tùy cấu hình bật/tắt trên giao diện (có giãn cách `min_interval_sec` và xử lý HTTP 429).
     - **EventList** trên giao diện chính.

---

## 3. Các Model AI sử dụng và Phân tích chuyên sâu

### 3.1. Mô hình phát hiện người: YOLO OpenVINO (`yolov8n_640` / `yolov8s_640`)

#### Kiến trúc triển khai OpenVINO Native
Thay vì gọi qua wrapper PyTorch/Ultralytics nặng nề (chiếm nhiều RAM và khó khai thác Intel iGPU), dự án tự triển khai bộ suy luận thuần trong [yolo_native.py](BusinessLayer/Inference/yolo_native.py):
- Tiền xử lý `LetterBox` + chuẩn hóa NCHW FP32 bằng OpenCV/NumPy.
- Biên dịch đồ thị OpenVINO IR (`.xml`/`.bin` đã lượng tử hóa **FP16**) trực tiếp lên `GPU` với `PERFORMANCE_HINT = LATENCY` và lưu cache kernel tại `.ov_cache` để khởi động nhanh ở các lần sau.
- Hậu xử lý hỗ trợ đầy đủ đầu ra *one-to-many* `(1, 4+nc, anchors)` của YOLOv8 (chạy Greedy NMS viết bằng NumPy) cũng như *end-to-end NMS-free* `(1, 300, 6)`. Lọc cứng `classes=[0]` (chỉ lớp `person`).

#### Bảng đánh giá thực nghiệm 12 biến thể YOLO (từ [Models/evuluation.txt](Tools/benchmark/evuluation.txt))
Các mô hình được đánh giá đồng nhất trên tập dữ liệu `coco128.yaml` bằng công cụ [evaluation.py](Tools/benchmark/evaluation.py) (`conf=0.5`, `iou=0.4`, thiết bị CPU ổn định để đo độ chính xác và thời gian tổng thể):

| Model OpenVINO IR | Kích thước đĩa | `imgsz` | mAP@.5 (All) | mAP@.5:.95 (All) | **P-mAP@.5 (Person)** | **P-mAP@.5:.95** | Precision | Recall | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolov8n_320_openvino_model` *(ROI Focus)* | 6.4 MB | 320 | 0.2602 | 0.2205 | 0.3624 | 0.2930 | 0.6633 | 0.2629 | 5.8 |
| **`yolov8n_640_openvino_model` *(Mặc định)*** | **6.4 MB** | **640** | **0.3529** | **0.2995** | **0.5002** | **0.3948** | **0.7616** | **0.3630** | **6.9** |
| `yolov26n_320_openvino_model` | 5.1 MB | 320 | 0.2793 | 0.2302 | 0.3310 | 0.2727 | 0.7010 | 0.2888 | 4.4 |
| `yolov26n_640_openvino_model` | 5.2 MB | 640 | 0.3849 | 0.3289 | 0.4707 | 0.3868 | 0.7358 | 0.3931 | 7.4 |
| `yolov8s_320_openvino_model` | 22 MB | 320 | 0.4425 | 0.3812 | 0.4528 | 0.3747 | 0.8007 | 0.4486 | 9.2 |
| **`yolov8s_640_openvino_model` *(Độ chuẩn cao)*** | **22 MB** | **640** | **0.5301** | **0.4410** | **0.5983** | **0.5021** | **0.8610** | **0.5391** | **12.2** |
| `yolov26s_320_openvino_model` | 19 MB | 320 | 0.3851 | 0.3244 | 0.4428 | 0.3811 | 0.7511 | 0.4052 | 49.7 |
| `yolov26s_640_openvino_model` | 19 MB | 640 | 0.5271 | 0.4403 | 0.5515 | 0.4561 | 0.8253 | 0.5409 | 50.9 |
| `yolov8m_320_openvino_model` | 50 MB | 320 | 0.4943 | 0.4228 | 0.4820 | 0.4108 | 0.8265 | 0.5017 | 10.9 |
| `yolov8m_640_openvino_model` | 50 MB | 640 | 0.5698 | 0.4787 | 0.6104 | 0.5111 | 0.8547 | 0.5797 | 12.2 |
| `yolov8l_320_openvino_model` | 84 MB | 320 | 0.5349 | 0.4548 | 0.5241 | 0.4420 | 0.8893 | 0.5396 | 10.6 |
| `yolov8l_640_openvino_model` | 84 MB | 640 | 0.6016 | 0.5203 | 0.6224 | 0.5363 | 0.8765 | 0.6120 | 19.0 |

#### Phân tích sâu: Vì sao chọn họ YOLOv8 (`yolov8n_640` / `yolov8s_640`) thay vì YOLO26?
Dựa trên số liệu thực nghiệm trong [Models/evuluation.txt](Tools/benchmark/evuluation.txt), việc cấu hình cặp mô hình **`yolov8n_640_openvino_model`** (mặc định) và **`yolov8s_640_openvino_model`** (tuỳ chọn chính xác cao) trong [config.yaml](config.yaml) xuất phát từ 4 lý do kỹ thuật trực tiếp:

1. **YOLOv8 vượt trội YOLO26 cả về tốc độ lẫn độ chính xác riêng cho lớp Người (và vùng mặt người)**:
   - Hệ thống giám sát chỉ lọc duy nhất lớp `person` (`classes=[0]`) rồi cắt 60% phía trên khung người (`head_ratio = 0.60`) đưa sang InsightFace. Do đó, **chỉ số `P-mAP` (Person) và độ chặt của bounding box (`P-mAP@.5:.95`)** quyết định trực tiếp chất lượng đầu vào cho bài toán phát hiện & nhận diện khuôn mặt — quan trọng hơn `mAP (All)` trên 80 lớp COCO.
   - **Phân khúc Nano (`yolov8n_640` vs `yolov26n_640`)**:
     - Tốc độ nhanh hơn: **`6.9s`** so với `7.4s` (**nhanh hơn ~7%**).
     - Bắt người chuẩn hơn hẳn: **`P-mAP@.5 = 0.5002`** vs `0.4707` (**+6.3%**), **`P-mAP@.5:.95 = 0.3948`** vs `0.3868` (**+2.1%**) và **Precision = `0.7616`** vs `0.7358` (giảm khung giả đưa vào nhận diện mặt).
   - **Phân khúc Small (`yolov8s_640` vs `yolov26s_640`)**:
     - Tốc độ vượt trội tuyệt đối: **`12.2s`** so với `50.9s` (**nhanh gấp 4.17 lần**; `yolov26s` gặp điểm nghẽn nghiêm trọng trên backend OpenVINO).
     - Độ chuẩn lớp người cao hơn rõ rệt: **`P-mAP@.5 = 0.5983`** vs `0.5515` (**+8.5%**), **`P-mAP@.5:.95 = 0.5021`** vs `0.4561` (**+10.1%**) và **Precision = `0.8610`** vs `0.8253`.

2. **Chiến lược chọn lựa giữa `yolov8n_640` và `yolov8s_640` theo nhu cầu thực tế**:
   - **`yolov8n_640_openvino_model` *(Mặc định — 6.4 MB, 6.9s, P-mAP@.5 = 0.5002)***:
     - Có tốc độ nhanh nhất phân khúc `640` và trọng số gọn nhẹ, giúp tiết kiệm tối đa tài nguyên tính toán và bộ nhớ iGPU.
     - **Ưu thế cốt lõi**: Dành dư tài nguyên để hệ thống có thể **kết hợp với các mô hình trích xuất đặc trưng khuôn mặt tốt hơn / nặng hơn** (như `hyprid` hoặc `buffalo_m` sử dụng backbone ResNet50 `w600k_r50.onnx`, hoặc chạy đồng thời nhiều luồng camera 4 ô/trang cùng `buffalo_s`) mà vẫn giữ độ trễ thấp và giao diện mượt mà.
   - **`yolov8s_640_openvino_model` *(Tùy chọn chính xác cao — 22 MB, 12.2s, P-mAP@.5 = 0.5983)***:
     - Phù hợp trong trường hợp cần **phát hiện người và vùng mặt người chuẩn xác hơn** (camera góc rộng, người ở xa, ánh sáng phức tạp hoặc nhiều người đứng gần nhau).
     - So với `yolov8n_640`, `P-mAP@.5` tăng mạnh **+19.6%** (`0.5002 → 0.5983`), `P-mAP@.5:.95` tăng **+27.2%** (`0.3948 → 0.5021`), Precision đạt **`0.8610`** và Recall đạt **`0.5391`** — giúp khung bao người khít hơn, cắt vùng đầu/mặt chính xác hơn cho InsightFace, trong khi thời gian chạy `12.2s` vẫn rất tốt trên Intel iGPU.
   - Ngoài ra, `yolo_roi_path` được cấu hình sang **`yolov8n_320_openvino_model`** (`5.8s`) để tăng tốc các lượt quét ROI nhỏ quanh mục tiêu khi bật chế độ *Focus Tiết kiệm (`eco`)*.

3. **Bước nhảy giữa độ phân giải `640` so với `320`**:
   - Với `yolov8n`: nâng `320 → 640` tăng `P-mAP@.5` thêm **+38.0%** (`0.3624 → 0.5002`) trong khi thời gian chỉ tăng `1.1s` (`5.8s → 6.9s`).
   - Với `yolov8s`: nâng `320 → 640` tăng `P-mAP@.5` thêm **+32.1%** (`0.4528 → 0.5983`) và `P-mAP@.5:.95` thêm **+34.0%** (`0.3747 → 0.5021`). Do đó `640` là lựa chọn bắt buộc cho quét toàn khung.

4. **Lý do không dùng mặc định các model nặng hơn (`yolov8m_640`, `yolov8l_640`)**:
   - So với `yolov8s_640` (`22 MB`, `P-mAP@.5 = 0.5983`), `yolov8m_640` (`50 MB`) và `yolov8l_640` (`84 MB`, `19.0s`) chỉ tăng thêm `+1.2%` đến `+2.4%` ở `P-mAP@.5`, nhưng dung lượng phình gấp **2.3× – 3.8×** và dễ gây nghẽn băng thông khi chia sẻ chung 1 iGPU với InsightFace và nhiều luồng video.

> [!NOTE]
> Các giá trị mAP trong [Models/evuluation.txt](Tools/benchmark/evuluation.txt) được đo ở ngưỡng khắc nghiệt `conf = 0.50` trên `coco128` (nhằm phản ánh khả năng phát hiện sắc nét ở độ tin cậy cao). Khi vận hành thực tế, pipeline đặt `person_conf = 0.30` kết hợp ByteTrack nên tỉ lệ bắt người thực tế cao hơn đáng kể. Người dùng có thể chuyển đổi giữa `yolov8n_640_openvino_model` và `yolov8s_640_openvino_model` chỉ bằng 1 dòng `models.yolo_path` trong [config.yaml](config.yaml) hoặc `config.local.yaml`.

---

### 3.2. Mô hình phát hiện & nhận diện khuôn mặt: InsightFace (`buffalo_s` / `buffalo_m` / `hyprid`) + Cosine Vector DB

Được đóng gói trong [face_recognizer.py](BusinessLayer/Inference/face_recognizer.py) và [vector_db.py](DataLayer/vector_db.py), hệ thống chỉ nạp đúng 2 module cần thiết (`allowed_modules=["detection", "recognition"]`), loại bỏ hoàn toàn các module thừa (3D/2D landmarks, giới tính/tuổi), nhờ đó riêng `buffalo_s` giảm bộ nhớ nạp từ **159 MB xuống còn 15.39 MB (~90%)**:
- **`buffalo_s` *(Mặc định — 15.39 MB)***: `det_500m.onnx` (SCRFD-500M, 2.5 MB) + `w600k_mbf.onnx` (MobileFaceNet, 13 MB).
- **`buffalo_m` *(169.44 MB)***: `det_2.5g.onnx` (SCRFD-2.5G, 3.2 MB) + `w600k_r50.onnx` (ResNet50, 167 MB).
- **`hyprid` *(168.71 MB)***: Lai giữa detector siêu nhẹ `det_500m.onnx` (2.5 MB) và model trích xuất mạnh `w600k_r50.onnx` (ResNet50, 167 MB).

#### Bảng đánh giá thực nghiệm 3 model khuôn mặt trên phần cứng thực tế (từ [Models/face_evaluation.csv](Models/face_evaluation.csv))
- **Phần cứng thực thi**: CPU `13th Gen Intel(R) Core(TM) i7-1355U` + iGPU `Intel(R) Iris(R) Xe Graphics` (YOLO chạy `OpenVINO GPU`, InsightFace chạy `ONNX Runtime OpenVINO EP GPU_FP16`).
- **Bộ dữ liệu chuẩn dùng chung**: **LFW (*Labeled Faces in the Wild*)** — tập con cố định gồm **50 người × 10 ảnh/người = 500 ảnh thật** (124,750 cặp xác minh gồm 2,250 cặp cùng người và 122,500 cặp khác người) đa dạng góc nghiêng, ánh sáng, kính mắt, biểu cảm và hậu cảnh, thực thi bằng [evaluate_face_models.py](Tools/benchmark/evaluate_face_models.py).

| Face Model | Chế độ YOLO | Kích thước (MB) | Face Detect (%) | Avg Det Score | **ROC-AUC** | **EER (%)** | **TAR@FAR=0.1%** | **$d'$** | **Rank-1 (%)** | **E2E Rank-1 (%)** | YOLO (ms) | Face Det (ms) | Face Rec (ms) | **Pipeline (ms)** | **Tổng TG (s)** | **FPS** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`buffalo_s`** | `none` *(riêng 2 model mặt)* | **15.39** | 100.0 | 0.7662 | 0.9879 | 2.12 | 97.87 | 5.64 | 99.60 | **99.60** | 0.00 | 7.69 | **7.06** | **16.27** | **8.14** | **61.5** |
| `buffalo_m` | `none` *(riêng 2 model mặt)* | 169.44 | 100.0 | 0.7906 | 0.9760 | 5.31 | 94.27 | 4.88 | 98.40 | 98.40 | 0.00 | 16.60 | 24.55 | 46.19 | 23.10 | 21.7 |
| **`hyprid`** | `none` *(riêng 2 model mặt)* | 168.71 | 100.0 | 0.7662 | **0.9886** | **2.12** | **97.87** | **6.54** | **99.60** | **99.60** | 0.00 | **4.63** | 22.85 | 32.06 | 16.03 | 31.2 |
| **`buffalo_s`** | **`yolov8n_640`** *(Mặc định)* | **21.75** | 99.4 | 0.7577 | 0.9924 | 1.13 | 98.88 | 6.18 | 99.80 | 99.20 | **13.16** | **6.02** | **6.87** | **26.98** | **13.49** | **37.1** |
| `buffalo_m` | `yolov8n_640` | 175.80 | 99.4 | 0.7737 | 0.9897 | 1.92 | 98.07 | 6.67 | 99.40 | 98.80 | 15.56 | 18.04 | 26.70 | 63.44 | 31.72 | 15.8 |
| **`hyprid`** | `yolov8n_640` | 175.07 | 99.4 | 0.7577 | **0.9940** | **1.11** | **98.88** | **7.51** | **99.80** | **99.20** | 15.20 | 6.32 | 26.89 | 51.72 | 25.86 | 19.3 |
| **`buffalo_s`** | `yolov8s_640` | 37.01 | 99.4 | 0.7570 | 0.9953 | 0.72 | 99.28 | 6.47 | **100.00** | **99.40** | 29.60 | 6.39 | **7.93** | **44.90** | **22.45** | **22.3** |
| `buffalo_m` | `yolov8s_640` | 191.07 | 99.4 | 0.7724 | 0.9854 | 2.35 | 97.57 | 6.23 | 99.80 | 99.20 | 27.69 | 15.39 | 25.92 | 71.69 | 35.85 | 14.0 |
| **`hyprid`** | **`yolov8s_640`** *(Chuẩn nhất)* | 190.33 | 99.4 | 0.7570 | **0.9972** | **0.71** | **99.28** | **8.04** | **100.00** | **99.40** | 23.67 | **4.73** | 22.55 | 53.46 | 26.73 | 18.7 |

#### Phân tích sâu kết quả đánh giá khuôn mặt
1. **Hiệu quả nổi bật của `buffalo_s` (Cấu hình mặc định)**:
   - Nhanh gấp **2.84×** so với `buffalo_m` (`16.27 ms` vs `46.19 ms` khi đánh giá riêng; `26.98 ms / 37.1 FPS` khi chạy trọn luồng cùng `yolov8n_640`) và chỉ tốn **15.39 MB** bộ nhớ model.
   - Dù nhẹ gấp 11 lần, `buffalo_s` vẫn đạt độ chính xác định danh **Rank-1 = 99.60% – 100.00%** (`ROC-AUC = 0.9879 – 0.9953`, `EER` giảm xuống chỉ còn **`0.72%`** khi đi cùng `yolov8s_640`), đặc biệt phù hợp khi chạy đồng thời nhiều camera (lưới 2×2) trên 1 iGPU.
2. **`hyprid` vượt trội hoàn toàn `buffalo_m` ở cả tốc độ lẫn độ chính xác**:
   - Nhờ thay `det_2.5g.onnx` (`15.4 – 18.0 ms`) bằng `det_500m.onnx` (`4.6 – 6.3 ms`) kết hợp backbone mạnh `w600k_r50.onnx`, **`hyprid` nhanh hơn `buffalo_m` từ 25% đến 44%** (`32.06 ms` vs `46.19 ms` không YOLO; `53.46 ms` vs `71.69 ms` với `yolov8s`).
   - Đồng thời `hyprid` đạt khả năng phân tách người quen / người lạ ($d'$) cao nhất toàn bảng (**`d' = 7.51`** với `yolov8n` và **`8.04`** với `yolov8s`, `ROC-AUC = 0.9972`, `EER = 0.71%`).
   - Khi ghép **`yolov8n_640` + `hyprid`**, nhờ `yolov8n` nhẹ (~15 ms), tổng luồng chỉ mất `51.72 ms` (**19.3 FPS**), hiện thực hóa đúng chiến lược *"dùng YOLOv8n để dành tài nguyên cho mô hình trích xuất khuôn mặt mạnh hơn"*.
3. **Vai trò lọc nhiễu hậu cảnh của bước tiền xử lý YOLO**:
   - So với chạy trực tiếp (`none`), việc khoanh vùng đúng chủ thể bằng `yolov8n_640` hoặc `yolov8s_640` trước khi đưa vào InsightFace giúp loại bỏ khuôn mặt phụ ở nền sau, làm **giảm `EER` từ 2× đến 3×** (`buffalo_s`: `2.12% → 0.72%`; `hyprid`: `2.12% → 0.71%`) và nâng **Rank-1 lên 100.00%** (trên 497/500 ảnh bắt được mặt).
4. **Phát hiện và khắc phục lỗi thư viện trong quá trình đánh giá**:
   - Quá trình đánh giá thực nghiệm đã phát hiện lỗi tương thích của gói `insightface==2.0` với `scikit-image>=0.26` trong `face_align.estimate_norm` (`tform.from_estimate` không gán lại biến trả về khiến ma trận biến đổi luôn là ma trận đơn vị). Bản vá tự động `_patch_insightface_align()` đã được tích hợp trực tiếp vào [face_recognizer.py](BusinessLayer/Inference/face_recognizer.py), khôi phục toàn bộ độ chính xác nhận diện từ mức lỗi (~11% Rank-1) lên chuẩn thực tế (**99.6% – 100% Rank-1**).
5. **Tối ưu tốc độ & độ chính xác khi vận hành thực tế**:
   - **Tăng tốc phần cứng**: Chạy `OpenVINOExecutionProvider (GPU_FP16)` có hậu kiểm `_check_real_providers()` và `warmup()` biên dịch sẵn kernel GPU.
   - **Thu hẹp vùng tìm kiếm & bỏ phiếu đa khung**: Chỉ quét 60% phần trên của khung người toàn thân (`head_ratio = 0.60`), bỏ mặt nhỏ `< 36 px`, tối đa `2 mặt / lượt AI` (`max_per_run = 2`), so khớp Cosine ma trận NumPy (`threshold = 0.45` — đạt `99.86% – 99.97%` accuracy với `FAR < 0.1%` trên LFW, lưu tối đa `8 mẫu`/người dạng JSON+NPZ) và bỏ phiếu xác nhận (`confirm_known = 2`, `confirm_unknown = 3`).

---

### 3.3. Các thuật toán Thị giác máy tính & Theo dõi bổ trợ

| Thành phần | Tệp mã nguồn | Kỹ thuật cốt lõi & Tác dụng |
| :--- | :--- | :--- |
| **MotionDetector** | [motion_detector.py](BusinessLayer/motion_detector.py) | Trừ nền **MOG2** (loại bỏ bóng đổ giá trị `127`), lọc hình thái Open/Close, lọc diện tích tối thiểu (`0.3%`), độ đặc `solidity >= 0.30` (loại lá rung), tỉ lệ khung `max_aspect <= 4.0` (loại vệt sáng/bóng dài), chặn đổi sáng toàn cục (`> 45%` khung) và **Clutter Map tự học** có phản hồi hai chiều với YOLO. |
| **ByteTracker** | [tracker.py](BusinessLayer/Inference/tracker.py) | Theo dõi đa đối tượng thuần NumPy/SciPy (Kalman Filter 8 chiều `XYAH` + ghép nối Hungarian 2 vòng: High-score `>= 0.50` rồi Low-score `0.10..0.50` để cứu box che khuất nhẹ); đồng thời lưu `last_seen_vx/vy` phục vụ phân loại sự kiện `ra` vs `bị che khuất`. |
| **FocusController** | [focus.py](BusinessLayer/focus.py) | Bộ lọc **Kalman gia tốc không đổi** (vị trí, vận tốc, gia tốc) điều khiển **ROI động** cho chế độ `eco`, kết hợp **biểu đồ màu HSV thân trên/dưới** (Bhattacharyya Re-ID, ngưỡng `0.72`) để tìm lại mục tiêu sau khi mất dấu, và mô phỏng **camera ảo lò xo giảm chấn tới hạn** chạy ở 60 FPS giúp phóng to êm, không rung giật. |

---

## 4. Cấu trúc dự án

Dự án được tổ chức theo mô hình **Kiến trúc Phân tầng (Layered Architecture)** kết hợp mô hình **Event-Driven (EventBus)** để giảm phụ thuộc chéo giữa giao diện, nghiệp vụ AI và lưu trữ dữ liệu:

```text
Project1/
├── main.py                              # Điểm khởi chạy ứng dụng desktop (nạp OpenVINO, Config, DB, Pipeline, NotificationManager, UI)
├── config.yaml                          # Cấu hình mặc định toàn hệ thống (models, detection, motion, tracker, face, focus, video RAM, discord/telegram)
├── config.local.yaml                    # Cấu hình cục bộ ghi đè (chứa Webhook/Token cá nhân, được .gitignore loại trừ)
├── requirements.txt / pyproject.toml    # Danh sách thư viện phụ thuộc
│
├── PresentLayer/                        # TẦNG GIAO DIỆN (PySide6 / Qt6) — chỉ hiển thị & nhận tương tác người dùng
│   ├── main_window.py                   # Cửa sổ chính, thanh công cụ trên cùng, điều phối Focus, phím tắt (Space/Esc), kéo thả file
│   └── Component/
│       ├── video_grid.py                # Lưới video động (1 ô / 2×2 / phân trang 4 ô) và bố cục Focus (eco / full)
│       ├── video_tile.py                # Ô hiển thị video (QPainter), không vẽ trùng ảnh RAM đã gắn nhãn, thanh thời gian & nút Pause (VideoControlBar)
│       ├── focus_pane.py                # Ô phóng to mục tiêu riêng cho chế độ Focus "Toàn bộ"
│       ├── settings_panel.py            # Bảng cài đặt nổi góc trên trái (5 tab: Nguồn, Phát hiện, Khuôn mặt, Focus, Thông báo)
│       ├── focus_settings.py            # Tab cấu hình chế độ Focus & độ mượt camera ảo
│       ├── notify_settings.py           # Tab Thông báo với công tắc bật/tắt Discord & Telegram Bot, vùng điền thông tin ẩn/hiện & nút Gửi thử
│       ├── target_list.py               # Bảng danh sách mục tiêu đang xuất hiện trên màn hình (nhấp để Focus)
│       └── event_list.py                # Bảng nhật ký sự kiện thời gian thực (Vào / Ra / Bị che khuất / Người quen / Người lạ)
│
├── BusinessLayer/                       # TẦNG NGHIỆP VỤ (thuần Python/OpenCV/NumPy/OpenVINO, KHÔNG phụ thuộc Qt)
│   ├── pipeline.py                      # Điều phối trung tâm: MotionLoop, AILoop, AI Gate, Presence Tracking, đồng bộ video RAM
│   ├── input_manager.py                 # Đọc đa nguồn (Webcam/RTSP/File), điều khiển Pause/Seek/Replay từ RAM
│   ├── video_buffer.py                  # Bộ đệm video JPEG trong RAM (RamVideoBuffer) + bộ vẽ box & nhãn tiếng Việt (Pillow/OpenCV)
│   ├── motion_detector.py               # Phát hiện chuyển động 5 tầng lọc + Clutter Map tự học
│   ├── focus.py                         # FocusController: Kalman gia tốc không đổi, ROI động, HSV Re-ID, camera ảo
│   ├── state_machine.py                 # Định nghĩa máy trạng thái chuẩn hóa (GateState, FocusState, AIRunMode)
│   ├── notification_manager.py          # Quản lý đa kênh thông báo, áp dụng nóng và lưu cấu hình vào config.local.yaml
│   ├── discord_notifier.py              # Worker gửi cảnh báo bất đồng bộ tới Discord Webhook (xử lý HTTP 429)
│   ├── telegram_notifier.py             # Worker gửi cảnh báo bất đồng bộ tới Telegram Bot API (xử lý HTTP 429)
│   └── Inference/
│       ├── inference_engine.py          # Facade đóng gói YOLO + YOLO-ROI + FaceRecognizer với khoá suy luận dùng chung
│       ├── yolo_native.py               # Bộ suy luận YOLO thuần OpenVINO (không cần PyTorch/Ultralytics)
│       ├── face_recognizer.py           # Wrapper InsightFace buffalo_s chạy OpenVINO EP (GPU_FP16)
│       └── tracker.py                   # ByteTracker (Kalman XYAH + ghép nối 2 vòng Hungarian)
│
├── DataLayer/                           # TẦNG DỮ LIỆU (Persistence)
│   ├── vector_db.py                     # FaceDatabase: quản lý embedding 512-d (JSON + NPZ, tương thích ngược PKL) và tìm kiếm Cosine
│   ├── sqlite_db.py                     # Kết nối SQLite an toàn đa luồng (bảng events + index theo thời gian)
│   └── Repositories/
│       └── event_repository.py          # Repository thêm/truy vấn lịch sử sự kiện
│
├── Utils/                               # TIỆN ÍCH DÙNG CHUNG
│   ├── config.py                        # Nạp merge config.yaml + config.local.yaml và ghi cập nhật cục bộ an toàn (atomic write)
│   ├── event_bus.py                     # Trạm Pub/Sub liên luồng tách rời nhà sản xuất sự kiện và nơi tiêu thụ
│   └── logger.py                        # Ghi log ra console & xoay vòng tệp logs/app.log
│
├── Models/                              # Trọng số mô hình OpenVINO IR, InsightFace ONNX & kết quả đánh giá (evuluation.txt)
├── Tools/                               # Công cụ CLI: setup_models.py, register_face.py, test_models.py & thư mục benchmark/
└── Tests/                               # Bộ kiểm thử tự động (35 unit & integration tests)
    ├── test_focus_motion.py             # Kiểm thử FocusController & MotionEstimator
    ├── test_vector_db.py                # Kiểm thử FaceDatabase (JSON/NPZ/PKL, cosine, giới hạn mẫu)
    ├── test_ram_video_playback.py       # Kiểm thử RamVideoBuffer, vẽ tiếng Việt, Pause/Seek/Replay & UI thanh thời gian
    └── test_notifications.py            # Kiểm thử Discord, Telegram Bot, NotificationManager & giao diện bật/tắt
```

### Nguyên tắc phân tách kiến trúc
- **Luồng phụ thuộc một chiều**: `PresentLayer → BusinessLayer → DataLayer` và tất cả cùng dùng `Utils`.
- **Giao tiếp bất đồng bộ qua `EventBus` & Snapshot**: Giao diện chỉ đọc ảnh chụp trạng thái bất biến (`SourceView`), không bao giờ khóa trực tiếp luồng AI; sự kiện từ luồng AI/mạng đi qua `Qt Signal` (`_Bridge`) để đảm bảo an toàn luồng tuyệt đối cho Qt.

---

## 5. Kết luận

### 5.1. Kết quả đạt được
Dự án **Smart Vision** đã hoàn thiện một hệ thống giám sát thông minh khép kín từ thu nhận đa nguồn, phân tích thị giác máy tính tăng tốc phần cứng, theo dõi mục tiêu nâng cao đến cảnh báo đa kênh và giao diện desktop hoàn chỉnh:
- **Hiệu quả trên phần cứng phổ thông**: Chạy mượt mà trên Intel Iris Xe iGPU bằng OpenVINO Native với cặp lựa chọn **`yolov8n_640_openvino_model` (6.4 MB — nhanh, dành tài nguyên cho trích xuất mặt mạnh hơn)** hoặc **`yolov8s_640_openvino_model` (22 MB — phát hiện người/mặt chuẩn xác hơn)** kết hợp **`buffalo_s` tinh gọn (15.5 MB)**, loại bỏ hoàn toàn sự phụ thuộc vào GPU NVIDIA/CUDA lúc vận hành.
- **Giảm tải tính toán và nhiễu thực tế**: Sự kết hợp giữa `MotionDetector` tự học nhiễu, `ByteTracker` 2 vòng, chế độ `Focus Eco` quét ROI động và `RamVideoBuffer` lưu sẵn kết quả AI giúp hệ thống tối ưu cả CPU/iGPU lẫn trải nghiệm xem lại/tua video.
- **Trải nghiệm người dùng linh hoạt**: Hỗ trợ kéo thả nhiều video với thanh thời gian & nút Pause/Play riêng cho ô đang focus, bám mục tiêu mượt mà và cấu hình bật/tắt trực tiếp kênh thông báo **Discord** / **Telegram Bot** kèm kiểm tra kết nối ngay trên giao diện.
- **Độ tin cậy kỹ thuật**: Toàn bộ các thành phần lõi và giao diện đều được bao phủ và kiểm chứng vượt qua **35/35** bài kiểm thử tự động (`unittest`).

### 5.2. Hạn chế và hướng phát triển tiếp theo
1. **Xuất tệp video đã qua AI ra đĩa**: Hiện kết quả AI được vẽ và phát trực tiếp từ bộ đệm RAM; có thể bổ sung nút *"Xuất video (.mp4)"* để ghi thẳng các khung hình đã xử lý trong `RamVideoBuffer` ra ổ cứng.
2. **Định nghĩa vùng giám sát tùy chỉnh (Polygon ROI / Line Crossing)**: Cho phép người dùng vẽ đa giác vùng cấm trực tiếp trên ô camera để chỉ cảnh báo khi có người xâm nhập khu vực nhạy cảm.
3. **Tối ưu lượng tử hóa INT8 & Batch Inference**: Áp dụng NNCF INT8 cho YOLO và xử lý gộp batch khi mở đồng thời trên 4 luồng camera RTSP nhằm tăng thông lượng tối đa trên iGPU/NPU thế hệ mới.
4. **Đính kèm ảnh snapshot khi gửi cảnh báo**: Nâng cấp `DiscordNotifier` và `TelegramNotifier` (`sendPhoto`) để gửi kèm ảnh cắt khuôn mặt/người lạ ngay trong tin nhắn cảnh báo.
