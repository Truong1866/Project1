"""Tải và chuẩn bị bộ dữ liệu khuôn mặt chuẩn LFW (Labeled Faces in the Wild) phục vụ đánh giá.

Trích xuất tập con cố định, có thể tái lập (mặc định 50 người × 10 ảnh/người = 500 ảnh thật 250×250)
với đa dạng điều kiện ánh sáng, góc nghiêng, biểu cảm, kính mắt và hậu cảnh vào `datasets/lfw_eval/`.
"""
from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = ROOT / "datasets" / "lfw_cache"
EVAL_DIR = ROOT / "datasets" / "lfw_eval"

# Mirror chính thức của LFW (giống scikit-learn sklearn.datasets.fetch_lfw_people)
LFW_URLS = [
    "https://ndownloader.figshare.com/files/5976018",
    "http://vis-www.cs.umass.edu/lfw/lfw.tgz",
]


def download_lfw_tgz(tgz_path: Path) -> None:
    tgz_path.parent.mkdir(parents=True, exist_ok=True)
    if tgz_path.exists() and tgz_path.stat().st_size > 100_000_000:
        print(f"Đã có sẵn archive: {tgz_path} ({tgz_path.stat().st_size / 1e6:.1f} MB)")
        return
    last_err = None
    for url in LFW_URLS:
        print(f"Đang tải LFW từ: {url}")
        tmp = tgz_path.with_suffix(".tgz.part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SmartVision-Eval/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                print(f"Tải xong {done / 1e6:.1f} MB" + (f" / {total / 1e6:.1f} MB" if total else ""))
            tmp.replace(tgz_path)
            return
        except Exception as e:
            last_err = e
            print(f"  Thất bại ({type(e).__name__}: {e})")
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"Không tải được LFW dataset: {last_err}")


def build_eval_subset(tgz_path: Path, eval_dir: Path, num_people: int = 50, images_per_person: int = 10) -> None:
    if eval_dir.exists():
        existing_people = [p for p in eval_dir.iterdir() if p.is_dir()]
        existing_imgs = sum(len(list(p.glob("*.jpg"))) for p in existing_people)
        if len(existing_people) == num_people and existing_imgs == num_people * images_per_person:
            print(f"Bộ dữ liệu chuẩn đã sẵn sàng tại {eval_dir}: {len(existing_people)} người, {existing_imgs} ảnh.")
            return
        shutil.rmtree(eval_dir)

    print("Đang đọc danh sách ảnh từ lfw.tgz...")
    by_person: dict[str, list[tarfile.TarInfo]] = {}
    with tarfile.open(tgz_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.lower().endswith(".jpg"):
                continue
            parts = Path(m.name).parts
            if len(parts) < 3:
                continue
            person = parts[-2]
            by_person.setdefault(person, []).append(m)

        # Chọn những người có >= images_per_person ảnh, sắp xếp theo tên (ổn định & đa dạng nhiều đối tượng)
        eligible = sorted(
            [(p, sorted(ms, key=lambda x: x.name)) for p, ms in by_person.items() if len(ms) >= images_per_person],
            key=lambda kv: (-len(kv[1]), kv[0]),
        )
        # Trải đều trên danh sách eligible thay vì chỉ lấy toàn người nổi tiếng nhiều ảnh nhất, giúp đa dạng sắc tộc/giới tính/điều kiện
        if len(eligible) < num_people:
            raise RuntimeError(f"Chỉ có {len(eligible)} người đủ {images_per_person} ảnh (cần {num_people}).")
        step = len(eligible) / float(num_people)
        chosen = [eligible[int(i * step)] for i in range(num_people)]

        eval_dir.mkdir(parents=True, exist_ok=True)
        total_written = 0
        for person, members in chosen:
            pdir = eval_dir / person
            pdir.mkdir(parents=True, exist_ok=True)
            # Lấy đều khắp các ảnh của người đó (đại diện nhiều sự kiện/ánh sáng/góc chụp khác nhau)
            m_step = len(members) / float(images_per_person)
            picked = [members[int(j * m_step)] for j in range(images_per_person)]
            for m in picked:
                src = tf.extractfile(m)
                if src is None:
                    continue
                dst = pdir / Path(m.name).name
                dst.write_bytes(src.read())
                total_written += 1

    print(f"Đã tạo bộ dữ liệu đánh giá chuẩn LFW tại {eval_dir}: {num_people} người × {images_per_person} ảnh = {total_written} ảnh.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", type=int, default=50)
    ap.add_argument("--per-person", type=int, default=10)
    args = ap.parse_args()

    tgz_path = CACHE_DIR / "lfw.tgz"
    download_lfw_tgz(tgz_path)
    build_eval_subset(tgz_path, EVAL_DIR, num_people=args.people, images_per_person=args.per_person)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
