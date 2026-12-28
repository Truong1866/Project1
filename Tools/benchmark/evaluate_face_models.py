#!/usr/bin/env python3
"""Đánh giá chuẩn các model phát hiện & trích xuất khuôn mặt (buffalo_s, buffalo_m, hyprid)
trên cùng 1 bộ dữ liệu đa điều kiện (LFW - Labeled Faces in the Wild), với 3 cấu hình:
  1. Không dùng YOLO (chỉ chạy 2 model detect mặt + trích xuất đặc trưng)
  2. Đi cùng YOLOv8n (yolov8n_640_openvino_model)
  3. Đi cùng YOLOv8s (yolov8s_640_openvino_model)

Xuất kết quả chi tiết ra: Models/face_evaluation.csv
"""
from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

try:  # nạp OpenVINO TRƯỚC cv2 / onnxruntime
    import openvino as ov
except ImportError:
    ov = None

import cv2
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = _SCRIPT_DIR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from BusinessLayer.Inference.face_recognizer import FaceRecognizer  # noqa: E402
from BusinessLayer.Inference.yolo_native import YOLOOpenVINO        # noqa: E402
from Utils.config import Config                                     # noqa: E402

MODELS_DIR = ROOT / "Models"
FACE_ROOT = MODELS_DIR / "face_models"
DEFAULT_DATASET_DIR = ROOT / "datasets" / "lfw_eval"
DEFAULT_OUT_CSV = MODELS_DIR / "face_evaluation.csv"

FACE_MODELS = ["buffalo_s", "buffalo_m", "hyprid"]
YOLO_MODES = [
    "none",
    "yolov8n_640_openvino_model",
    "yolov8s_640_openvino_model",
]

# File thực tế được nạp cho từng gói model khi allowed_modules=["detection", "recognition"]
MODEL_META = {
    "buffalo_s": ("det_500m.onnx", "w600k_mbf.onnx"),
    "buffalo_m": ("det_2.5g.onnx", "w600k_r50.onnx"),
    "hyprid": ("det_500m.onnx", "w600k_r50.onnx"),
}


class NamedFaceRecognizer(FaceRecognizer):
    """Mở rộng FaceRecognizer của dự án để nạp linh hoạt buffalo_s / buffalo_m / hyprid."""

    def __init__(self, model_name: str, **kwargs):
        self._model_name = model_name
        super().__init__(**kwargs)

    def _build_app(self, providers: list, provider_options):
        from insightface.app import FaceAnalysis

        kwargs = dict(
            name=self._model_name,
            root=self.face_model_dir,
            providers=providers,
            allowed_modules=["detection", "recognition"],
        )
        if provider_options is not None:
            kwargs["provider_options"] = provider_options
        app = FaceAnalysis(**kwargs)
        app.prepare(ctx_id=0, det_size=self.det_size, det_thresh=self.det_thresh)
        return app


class StageTimer:
    """Đo chính xác thời gian suy luận riêng của từng model con (detection & recognition)."""

    def __init__(self):
        self.det_ms: list[float] = []
        self.rec_ms: list[float] = []

    def wrap(self, app) -> None:
        det = app.models.get("detection")
        rec = app.models.get("recognition")
        if det is not None:
            orig_detect = det.detect

            def det_wrap(*a, **k):
                t0 = time.perf_counter()
                try:
                    return orig_detect(*a, **k)
                finally:
                    self.det_ms.append((time.perf_counter() - t0) * 1e3)

            det.detect = det_wrap
        if rec is not None:
            orig_get = rec.get

            def rec_wrap(*a, **k):
                t0 = time.perf_counter()
                try:
                    return orig_get(*a, **k)
                finally:
                    self.rec_ms.append((time.perf_counter() - t0) * 1e3)

            rec.get = rec_wrap

    def clear(self) -> None:
        self.det_ms.clear()
        self.rec_ms.clear()


def _model_size_mb(face_model: str, yolo_mode: str) -> float:
    total_bytes = 0
    det_f, rec_f = MODEL_META.get(face_model, ("", ""))
    fdir = FACE_ROOT / "models" / face_model
    for fn in (det_f, rec_f):
        p = fdir / fn
        if p.exists():
            total_bytes += p.stat().st_size
    if yolo_mode != "none":
        ydir = MODELS_DIR / yolo_mode
        if ydir.is_dir():
            for f in ydir.iterdir():
                if f.is_file() and f.suffix in (".xml", ".bin"):
                    total_bytes += f.stat().st_size
    return round(total_bytes / (1024.0 * 1024.0), 2)


def _load_dataset(dataset_dir: Path) -> list[tuple[str, str, np.ndarray]]:
    """Đọc toàn bộ ảnh đánh giá vào RAM trước để đo thời gian suy luận thuần, không lẫn I/O ổ đĩa."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {dataset_dir}")
    samples: list[tuple[str, str, np.ndarray]] = []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for person_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue
            img = cv2.imread(str(img_path))
            if img is not None:
                samples.append((person_dir.name, img_path.name, img))
    if not samples:
        raise RuntimeError(f"Dataset rỗng tại: {dataset_dir}")
    return samples


def _compute_recognition_metrics(
    embs: list[np.ndarray],
    labels: list[str],
    total_images: int,
    cfg_threshold: float = 0.45,
) -> dict:
    """Tính đầy đủ các chỉ số đánh giá sinh trắc học chuẩn cho model trích xuất đặc trưng."""
    n = len(embs)
    if n < 4 or len(set(labels)) < 2:
        return dict(
            sim_same_mean=0.0, sim_diff_mean=0.0, d_prime=0.0,
            roc_auc=0.0, eer_pct=100.0, tar_at_far_1e3_pct=0.0, tar_at_far_1e2_pct=0.0,
            acc_at_cfg_thr_pct=0.0, best_threshold=0.0, best_accuracy_pct=0.0,
            rank1_accuracy_pct=0.0, e2e_rank1_accuracy_pct=0.0,
        )

    E = np.vstack(embs).astype(np.float32)
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    E = E / norms
    L = np.asarray(labels)

    # Ma trận tương đồng cosine (N x N)
    S = E @ E.T
    iu = np.triu_indices(n, k=1)
    same = (L[:, None] == L[None, :])[iu]
    sims = S[iu]
    gen = sims[same]
    imp = sims[~same]

    sim_same_mean = float(gen.mean()) if len(gen) else 0.0
    sim_diff_mean = float(imp.mean()) if len(imp) else 0.0
    d_prime = float(
        (sim_same_mean - sim_diff_mean)
        / np.sqrt(0.5 * (float(gen.var()) + float(imp.var())) + 1e-9)
    )

    # Quét ngưỡng dày đặc để tính ROC-AUC, EER, TAR@FAR và Best Accuracy
    ths = np.linspace(-0.3, 1.0, 1301)
    gen_sorted = np.sort(gen)
    imp_sorted = np.sort(imp)
    n_gen, n_imp = len(gen_sorted), len(imp_sorted)

    # Số phần tử >= th bằng binary search (cực nhanh ngay cả với >100k cặp)
    tars = (n_gen - np.searchsorted(gen_sorted, ths, side="left")) / float(n_gen)
    fars = (n_imp - np.searchsorted(imp_sorted, ths, side="left")) / float(n_imp)
    frrs = 1.0 - tars

    # ROC-AUC theo quy tắc hình thang (sắp tăng dần theo FAR)
    order = np.argsort(fars)
    roc_auc = float(np.trapz(tars[order], fars[order]))

    # EER: điểm |FAR - FRR| nhỏ nhất
    eer_idx = int(np.argmin(np.abs(fars - frrs)))
    eer_pct = float(0.5 * (fars[eer_idx] + frrs[eer_idx]) * 100.0)

    # TAR @ FAR <= 1e-3 (0.1%) và FAR <= 1e-2 (1%)
    def _tar_at_far(target_far: float) -> float:
        ok = np.where(fars <= target_far)[0]
        return float(tars[ok].max() * 100.0) if len(ok) else 0.0

    tar_1e3 = _tar_at_far(1e-3)
    tar_1e2 = _tar_at_far(1e-2)

    # Verification Accuracy tại ngưỡng config.yaml và ngưỡng tối ưu
    accs = ((tars * n_gen) + ((1.0 - fars) * n_imp)) / float(n_gen + n_imp)
    best_idx = int(np.argmax(accs))
    best_thr = float(ths[best_idx])
    best_acc_pct = float(accs[best_idx] * 100.0)

    cfg_tp = int((gen >= cfg_threshold).sum())
    cfg_tn = int((imp < cfg_threshold).sum())
    acc_cfg_pct = float((cfg_tp + cfg_tn) / float(n_gen + n_imp) * 100.0)

    # 1:N Rank-1 Identification (Leave-One-Out, đúng cách FaceDatabase hoạt động)
    S_loo = S.copy()
    np.fill_diagonal(S_loo, -2.0)
    nn = S_loo.argmax(axis=1)
    correct_rank1 = int((L[nn] == L).sum())
    rank1_pct = float(correct_rank1 / float(n) * 100.0)
    e2e_rank1_pct = float(correct_rank1 / float(max(1, total_images)) * 100.0)

    return dict(
        sim_same_mean=round(sim_same_mean, 4),
        sim_diff_mean=round(sim_diff_mean, 4),
        d_prime=round(d_prime, 3),
        roc_auc=round(roc_auc, 5),
        eer_pct=round(eer_pct, 3),
        tar_at_far_1e3_pct=round(tar_1e3, 2),
        tar_at_far_1e2_pct=round(tar_1e2, 2),
        acc_at_cfg_thr_pct=round(acc_cfg_pct, 2),
        best_threshold=round(best_thr, 3),
        best_accuracy_pct=round(best_acc_pct, 2),
        rank1_accuracy_pct=round(rank1_pct, 2),
        e2e_rank1_accuracy_pct=round(e2e_rank1_pct, 2),
    )


def _build_yolo(yolo_mode: str, cfg: Config) -> tuple[YOLOOpenVINO | None, str]:
    if yolo_mode == "none":
        return None, "-"
    model_dir = MODELS_DIR / yolo_mode
    if not model_dir.exists():
        raise FileNotFoundError(f"Không thấy model YOLO: {model_dir}")
    device = str(cfg.get("models.device", "GPU"))
    imgsz = int(cfg.get("models.imgsz", 640))
    conf = float(cfg.get("detection.person_conf", 0.30))
    iou = float(cfg.get("detection.person_iou", 0.45))
    try:
        yolo = YOLOOpenVINO(
            model_dir, device=device, imgsz=imgsz, conf=conf, iou=iou,
            classes=[0], cache_dir=str(MODELS_DIR / ".ov_cache"), performance_hint="LATENCY",
        )
        return yolo, device
    except Exception as e:
        if device.upper() == "CPU":
            raise
        print(f"  [Cảnh báo] YOLO không chạy được trên {device} ({e}) -> chuyển sang CPU")
        yolo = YOLOOpenVINO(
            model_dir, device="CPU", imgsz=imgsz, conf=conf, iou=iou,
            classes=[0], cache_dir=str(MODELS_DIR / ".ov_cache"), performance_hint="LATENCY",
        )
        return yolo, "CPU"


def evaluate_combo(
    face_model: str,
    yolo_mode: str,
    samples: list[tuple[str, str, np.ndarray]],
    cfg: Config,
) -> dict:
    fc = cfg.section("face")
    det_size = tuple(fc.get("det_size", (320, 320)))
    det_thresh = float(fc.get("det_thresh", 0.50))
    head_ratio = float(fc.get("head_ratio", 0.60))
    min_face_px = int(fc.get("min_face_px", 36))
    face_dev_type = str(fc.get("device_type", "GPU_FP16"))
    face_thr = float(fc.get("threshold", 0.45))

    print(f"\n{'=' * 78}")
    print(f"  ĐÁNH GIÁ: face_model={face_model}  |  yolo_model={yolo_mode}")
    print(f"{'=' * 78}")

    t_load0 = time.perf_counter()
    yolo, yolo_dev = _build_yolo(yolo_mode, cfg)
    fr = NamedFaceRecognizer(
        face_model,
        face_model_dir=FACE_ROOT,
        det_size=det_size,
        det_thresh=det_thresh,
        head_ratio=head_ratio,
        min_face_px=min_face_px,
        device_type=face_dev_type,
    )
    timer = StageTimer()
    timer.wrap(fr.app)

    # Warm-up 5 ảnh thật đầu tiên để GPU biên dịch xong toàn bộ kernel trước khi bấm giờ
    for _, _, wimg in samples[:5]:
        if yolo is not None:
            det = yolo(wimg)
            if len(det.boxes):
                box = det.boxes[0]
                fr.extract(wimg, box, head_only=False)
        else:
            fr.extract(wimg, None, head_only=False)
    timer.clear()
    load_warmup_s = time.perf_counter() - t_load0

    total_images = len(samples)
    total_people = len({p for p, _, _ in samples})
    yolo_detected = 0
    face_detected = 0
    det_scores: list[float] = []
    embs: list[np.ndarray] = []
    emb_labels: list[str] = []

    yolo_ms_list: list[float] = []
    pipeline_ms_list: list[float] = []

    for person_name, _, img in samples:
        t_pipe0 = time.perf_counter()

        person_box = None
        if yolo is not None:
            t_y0 = time.perf_counter()
            det = yolo(img)
            yolo_ms_list.append((time.perf_counter() - t_y0) * 1e3)
            if len(det.boxes) > 0:
                # Chọn box người có diện tích lớn nhất (giống InferenceEngine.largest_face)
                areas = (det.boxes[:, 2] - det.boxes[:, 0]) * (det.boxes[:, 3] - det.boxes[:, 1])
                best_i = int(np.argmax(areas))
                b = det.boxes[best_i]
                if (b[2] - b[0]) >= 8 and (b[3] - b[1]) >= 16:
                    person_box = [int(v) for v in b]
                    yolo_detected += 1

        if yolo is not None and person_box is None:
            # YOLO không phát hiện được người -> không chạy trích xuất mặt ở lượt này
            pipeline_ms_list.append((time.perf_counter() - t_pipe0) * 1e3)
            continue

        # Với ảnh chân dung (h/w < 1.6) giữ nguyên box người, chỉ cắt head_ratio=0.60 với box toàn thân cao
        use_head_only = False
        if person_box is not None:
            bw = max(1, person_box[2] - person_box[0])
            bh = max(1, person_box[3] - person_box[1])
            use_head_only = (bh / float(bw)) >= 1.6

        faces = fr.extract(img, person_box, head_only=use_head_only)
        pipeline_ms_list.append((time.perf_counter() - t_pipe0) * 1e3)

        if faces:
            best_f = max(
                faces,
                key=lambda f: (f["abs_box"][2] - f["abs_box"][0]) * (f["abs_box"][3] - f["abs_box"][1]),
            )
            face_detected += 1
            det_scores.append(float(best_f["det_score"]))
            embs.append(np.asarray(best_f["embedding"], dtype=np.float32))
            emb_labels.append(person_name)

    rec_metrics = _compute_recognition_metrics(embs, emb_labels, total_images=total_images, cfg_threshold=face_thr)

    yolo_avg_ms = float(np.mean(yolo_ms_list)) if yolo_ms_list else 0.0
    face_det_avg_ms = float(np.mean(timer.det_ms)) if timer.det_ms else 0.0
    face_rec_avg_ms = float(np.mean(timer.rec_ms)) if timer.rec_ms else 0.0
    pipe_avg_ms = float(np.mean(pipeline_ms_list)) if pipeline_ms_list else 0.0
    pipe_p50_ms = float(np.percentile(pipeline_ms_list, 50)) if pipeline_ms_list else 0.0
    pipe_p95_ms = float(np.percentile(pipeline_ms_list, 95)) if pipeline_ms_list else 0.0
    pipe_total_s = float(np.sum(pipeline_ms_list) / 1000.0)
    pipe_fps = 1000.0 / pipe_avg_ms if pipe_avg_ms > 0 else 0.0

    det_mod, rec_mod = MODEL_META.get(face_model, ("", ""))
    row = {
        "face_model": face_model,
        "yolo_model": yolo_mode,
        "det_module": det_mod,
        "rec_module": rec_mod,
        "device_yolo": yolo_dev,
        "device_face": fr.device_label,
        "model_size_mb": _model_size_mb(face_model, yolo_mode),
        "dataset_images": total_images,
        "dataset_people": total_people,
        "yolo_person_detected": yolo_detected if yolo is not None else total_images,
        "yolo_person_rate_pct": round((yolo_detected / total_images * 100.0), 2) if yolo is not None else 100.0,
        "face_detected": face_detected,
        "face_detect_rate_pct": round(face_detected / total_images * 100.0, 2),
        "avg_det_score": round(float(np.mean(det_scores)), 4) if det_scores else 0.0,
        **rec_metrics,
        "yolo_avg_ms": round(yolo_avg_ms, 2),
        "face_det_avg_ms": round(face_det_avg_ms, 2),
        "face_rec_avg_ms": round(face_rec_avg_ms, 2),
        "pipeline_avg_ms": round(pipe_avg_ms, 2),
        "pipeline_p50_ms": round(pipe_p50_ms, 2),
        "pipeline_p95_ms": round(pipe_p95_ms, 2),
        "pipeline_total_s": round(pipe_total_s, 3),
        "pipeline_fps": round(pipe_fps, 2),
        "load_warmup_s": round(load_warmup_s, 2),
    }

    print(
        f"  Dev(YOLO={row['device_yolo']}, Face={row['device_face']}) | Size={row['model_size_mb']} MB\n"
        f"  Detect : YOLO={row['yolo_person_rate_pct']:.1f}% | Face={row['face_detect_rate_pct']:.1f}% "
        f"(det_score={row['avg_det_score']:.3f})\n"
        f"  Recog  : ROC-AUC={row['roc_auc']:.4f} | EER={row['eer_pct']:.2f}% | "
        f"TAR@1e-3={row['tar_at_far_1e3_pct']:.1f}% | d'={row['d_prime']:.2f} | "
        f"Rank-1={row['rank1_accuracy_pct']:.2f}% (E2E={row['e2e_rank1_accuracy_pct']:.2f}%)\n"
        f"  Timing : YOLO={row['yolo_avg_ms']:.2f}ms | Det={row['face_det_avg_ms']:.2f}ms | "
        f"Rec={row['face_rec_avg_ms']:.2f}ms | Pipeline={row['pipeline_avg_ms']:.2f}ms "
        f"(p95={row['pipeline_p95_ms']:.2f}ms, {row['pipeline_fps']:.1f} FPS, total={row['pipeline_total_s']:.2f}s)"
    )

    del yolo, fr
    gc.collect()
    time.sleep(0.5)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="Đánh giá 3 model InsightFace (buffalo_s, buffalo_m, hyprid) kèm/không kèm YOLOv8n & YOLOv8s")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    ap.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    args = ap.parse_args()

    cfg = Config.load(ROOT)
    print("=== THÔNG TIN PHẦN CỨNG THỰC THI ===")
    if ov is not None:
        core = ov.Core()
        for dev in core.available_devices:
            try:
                print(f"  OpenVINO {dev}: {core.get_property(dev, 'FULL_DEVICE_NAME')}")
            except Exception:
                print(f"  OpenVINO {dev}")

    samples = _load_dataset(args.dataset)
    print(f"\nĐã nạp dataset chuẩn vào RAM: {len(samples)} ảnh, {len({p for p, _, _ in samples})} người ({args.dataset})")

    rows: list[dict] = []
    for yolo_mode in YOLO_MODES:
        for face_model in FACE_MODELS:
            rows.append(evaluate_combo(face_model, yolo_mode, samples, cfg))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(args.out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'=' * 116}")
    print(f"  BẢNG TỔNG HỢP KẾT QUẢ ĐÁNH GIÁ 3 MODEL KHUÔN MẶT (Xuất tại: {args.out_csv})")
    print(f"{'=' * 116}")
    print(
        f"{'FaceModel':<11}{'YOLOMode':<28}{'Dev(Y/F)':<14}{'Face%':>7}{'AUC':>8}{'EER%':>7}"
        f"{'d′':>6}{'Rk1%':>7}{'E2E%':>7}{'Det ms':>8}{'Rec ms':>8}{'Pipe ms':>9}{'Tot(s)':>8}"
    )
    print("-" * 116)
    for r in rows:
        dev_str = f"{r['device_yolo']}/{r['device_face']}"
        print(
            f"{r['face_model']:<11}{r['yolo_model']:<28}{dev_str:<14}"
            f"{r['face_detect_rate_pct']:>7.1f}{r['roc_auc']:>8.4f}{r['eer_pct']:>7.2f}"
            f"{r['d_prime']:>6.2f}{r['rank1_accuracy_pct']:>7.2f}{r['e2e_rank1_accuracy_pct']:>7.2f}"
            f"{r['face_det_avg_ms']:>8.2f}{r['face_rec_avg_ms']:>8.2f}"
            f"{r['pipeline_avg_ms']:>9.2f}{r['pipeline_total_s']:>8.2f}"
        )
    print("=" * 116)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
