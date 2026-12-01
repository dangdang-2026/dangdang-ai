"""이미 만든 split 에 새 음식 클래스를 train·val 양쪽에 추가한다.

돈가스·고로케처럼 AIHub 베이스에 없는 음식을 실사 크롭만으로 새로 넣을 때 쓴다.
train_timm 은 train/ 과 val/ 의 폴더 이름(정렬 순서)으로 클래스 인덱스를 정하므로,
두 폴더에 똑같은 클래스가 있어야 인덱스가 안 꼬인다. 그래서 크롭 일부를 val 로 떼어 둔다.
새 클래스 폴더의 사진은 사람이 직접 모아 둔 것이라 IMG_ 든 이름을 바꿨든 전부 쓴다.

    uv run python -m training.add_new_classes \
      --split ~/04_Dev/dangdang/aihub-food/split150-hecto-v2 \
      --review ~/04_Dev/dangdang/aihub-food/review-hecto \
      --names 돈가스 고로케 --val-holdout 3
"""

import argparse
import unicodedata
from pathlib import Path

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src.resolve())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)  # 이미 만든 split (train/ val/)
    parser.add_argument("--review", type=Path, required=True)  # review-hecto
    parser.add_argument("--names", nargs="+", required=True)  # 추가할 클래스 폴더 이름들
    parser.add_argument("--val-holdout", type=int, default=3)  # 클래스당 val 로 뺄 장수
    args = parser.parse_args()

    for raw in args.names:
        name = nfc(raw)
        folder = next(
            (p for p in args.review.iterdir() if p.is_dir() and nfc(p.name) == name), None
        )
        if folder is None:
            print(f"⚠️ {name}: review 에 폴더 없음, 건너뜀")
            continue
        photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
        if len(photos) < 2:
            print(f"⚠️ {name}: 사진 {len(photos)}장뿐, 건너뜀")
            continue
        # 최소 1장은 train 에 남기고, 나머지에서 val 로 떼기
        val_n = min(args.val_holdout, len(photos) - 1)
        val_photos, train_photos = photos[:val_n], photos[val_n:]
        for i, ph in enumerate(val_photos):
            link(ph, args.split / "val" / name / f"n_{name}_{i}{ph.suffix.lower()}")
        for i, ph in enumerate(train_photos):
            link(ph, args.split / "train" / name / f"n_{name}_{i}{ph.suffix.lower()}")
        print(f"+ {name}: train {len(train_photos)} / val {len(val_photos)}")

    print(f"→ {args.split}")


if __name__ == "__main__":
    main()
