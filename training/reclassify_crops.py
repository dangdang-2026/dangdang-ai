"""재학습한 새 모델로 「아직 안 본」 그릇 조각을 다시 분류해 폴더를 다시 나눈다.

능동학습 2차: 1차 검수로 모델을 키운 뒤, 남은 조각을 새 모델로 다시 돌리면
식혜·누룽지 같은 데 덜 몰려서 다음 검수가 가벼워진다. 조각은 이미 잘려 있어
OWL-ViT 없이 food 모델만 다시 씌우면 된다(조각당 ~100ms).

「안 본 것」만 건드린다 = 이름이 IMG_ 인 파일(미확정) + _나중에 폴더 전부.
이름이 음식명으로 바뀐 파일(확정)과 _검수완료 장부의 폴더는 그대로 둔다.

    uv run python -m training.reclassify_crops \
      --dir ~/04_Dev/dangdang/aihub-food/review-hecto \
      --model ~/04_Dev/dangdang/models-hecto-v1/food.onnx \
      --labels ~/04_Dev/dangdang/models-hecto-v1/labels.json
"""

import argparse
import shutil
import unicodedata
from collections import Counter
from pathlib import Path

from app.food.predictor import FoodPredictor, NotAnImageError, open_image

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
PARK = "_나중에"


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def safe(name: str) -> str:
    return nfc(name).replace("/", "_").replace(" ", "")


def to_review(dir: Path, ledger: set[str]) -> list[Path]:
    """다시 분류할 「안 본」 조각들: IMG_(미확정) + _나중에 전부."""
    out: list[Path] = []
    for folder in sorted(p for p in dir.iterdir() if p.is_dir()):
        name = nfc(folder.name)
        if name in ledger:
            continue  # 확정 폴더는 그대로
        is_park = name == PARK
        if name.startswith("_") and not is_park:
            continue  # _버림 등은 그대로
        for photo in folder.iterdir():
            if photo.suffix.lower() not in PHOTO_SUFFIXES:
                continue
            if is_park or photo.name.startswith("IMG"):
                out.append(photo)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)  # 새 food.onnx
    parser.add_argument("--labels", type=Path, required=True)  # 새 labels.json
    parser.add_argument("--out", type=Path, default=None)  # 기본: 같은 dir 안에서 재배치
    args = parser.parse_args()
    out_root = args.out or args.dir

    ledger_file = args.dir / "_검수완료.txt"
    ledger = (
        {
            nfc(ln.strip())
            for ln in ledger_file.read_text("utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        }
        if ledger_file.exists()
        else set()
    )

    predictor = FoodPredictor(args.model, args.labels)
    crops = to_review(args.dir, ledger)
    print(f"다시 분류할 조각 {len(crops)}개")

    per_label: Counter = Counter()
    moved = 0
    for n, photo in enumerate(crops, 1):
        try:
            cands = predictor.predict_image(open_image(photo.read_bytes()))
        except NotAnImageError:
            continue
        top = cands[0]
        label = safe(top.name)
        # 원본 조각 이름(IMG_...__bN)만 남기고 새 확신도를 붙인다
        base = photo.name.split("__")[0] if photo.name.startswith("IMG") else photo.stem
        dest_dir = out_root / label
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{base}__{top.confidence:.2f}{photo.suffix.lower()}"
        i = 1
        while dest.exists():
            dest = dest_dir / f"{base}__{top.confidence:.2f}__{i}{photo.suffix.lower()}"
            i += 1
        shutil.move(str(photo), str(dest))
        moved += 1
        per_label[label] += 1
        if n % 500 == 0:
            print(f"  …{n}/{len(crops)}")

    print(f"\n다시 분류 {moved}개. 새로 몰린 상위 15종:")
    for label, c in per_label.most_common(15):
        print(f"  {c:4d}  {label}")


if __name__ == "__main__":
    main()
