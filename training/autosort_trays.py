"""식판(한상) 사진을 그릇별로 잘라 150종 모델로 1차 분류해 음식명 폴더에 모은다.

실제 사진으로 정확도 올리던 흐름(review 셋)에 식판 사진을 넣기 위한 앞 단계다.
식판은 한 장에 밥·국·반찬이 같이 있어 「한 폴더 = 한 음식」 review 셋에 바로 못 넣는다.
그래서 서버와 같은 그릇 찾기(DishDetector)로 그릇 자리를 잘라 내고,
잘린 조각을 서버와 같은 분류기(FoodPredictor)로 이름 후보를 매겨 폴더로 뿌린다.

여기서 나온 폴더는 「1차 추측」일 뿐이다. README 기록대로 잘라 낸 그릇의 이름은 덜 맞으니,
사람이 폴더를 훑어 틀린 조각을 옮기고(= 정답 만들기) 난 뒤에야 review 셋에 넣는다.

    uv run --group train python -m training.autosort_trays \
      --photos ~/Downloads/헥토채움 \
      --out ~/04_Dev/dangdang/aihub-food/review-hecto \
      --limit 24          # 먼저 몇 장만 (0 이면 전부)
"""

import argparse
import csv
import unicodedata
from collections import Counter
from pathlib import Path

from app.core.config import settings
from app.food.detector import DishDetector
from app.food.predictor import FoodPredictor, NotAnImageError, open_image

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
NOBOX_DIR = "_그릇못찾음"  # 그릇 자리를 못 찾은 사진은 통째로 여기 (검수)
ODD_DIR = "_이상한크롭"  # 테두리·젓가락처럼 길쭉하게 잘린 조각 (버리기 전 확인용)
MANIFEST = "_매니페스트.csv"
MAX_ASPECT = 3.5  # 가로:세로(또는 반대)가 이보다 길면 그릇이 아니라 테두리로 봄


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)  # 맥에서 풀어 쓴 한글을 모아 쓴 글자로


def iter_photos(root: Path, limit: int):
    photos = sorted(p for p in root.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
    return photos[:limit] if limit else photos


def crop(image, box, width: int, height: int):
    left = max(0, round(box.x * width))
    top = max(0, round(box.y * height))
    right = min(width, round((box.x + box.width) * width))
    bottom = min(height, round((box.y + box.height) * height))
    return image.crop((left, top, right, bottom))


def safe_name(name: str) -> str:
    return nfc(name).replace("/", "_").replace(" ", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--photos", type=Path, required=True)  # 식판 사진이 든 폴더
    parser.add_argument("--out", type=Path, required=True)  # 음식명 폴더를 만들 곳
    parser.add_argument("--limit", type=int, default=0)  # 0 이면 전부, 아니면 앞 N장만
    parser.add_argument("--min-conf", type=float, default=0.5)  # 이보다 낮으면 검수 필요로 셈
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    detector = DishDetector(Path(settings.dish_model_path), Path(settings.dish_config_path))
    predictor = FoodPredictor(Path(settings.food_model_path), Path(settings.food_labels_path))

    photos = iter_photos(args.photos, args.limit)
    rows: list[dict] = []
    per_label: Counter = Counter()
    trays = crops = nobox = low_conf = odd = 0

    for n, photo in enumerate(photos, 1):
        try:
            image = open_image(photo.read_bytes())
        except NotAnImageError:
            print(f"건너뜀(열 수 없음): {photo.name}")
            continue
        trays += 1
        width, height = image.size
        boxes = detector.detect(image)

        if not boxes:
            dest = args.out / NOBOX_DIR
            dest.mkdir(exist_ok=True)
            image.save(dest / f"{photo.stem}.jpg", quality=92)
            nobox += 1
        for i, box in enumerate(boxes):
            piece = crop(image, box, width, height)
            pw, ph = piece.size
            if pw and ph and max(pw / ph, ph / pw) > MAX_ASPECT:
                dest = args.out / ODD_DIR
                dest.mkdir(exist_ok=True)
                piece.save(dest / f"{photo.stem}__b{i}.jpg", quality=92)
                odd += 1
                continue
            cands = predictor.predict_image(piece)
            top = cands[0]
            label = safe_name(top.name)
            dest = args.out / label
            dest.mkdir(exist_ok=True)
            piece.save(dest / f"{photo.stem}__b{i}__{top.confidence:.2f}.jpg", quality=92)
            crops += 1
            per_label[label] += 1
            if top.confidence < args.min_conf:
                low_conf += 1
            rows.append(
                {
                    "원본": photo.name,
                    "그릇": i,
                    "x": box.x,
                    "y": box.y,
                    "w": box.width,
                    "h": box.height,
                    "1순위": nfc(cands[0].name),
                    "확신도1": cands[0].confidence,
                    "2순위": nfc(cands[1].name) if len(cands) > 1 else "",
                    "확신도2": cands[1].confidence if len(cands) > 1 else "",
                    "3순위": nfc(cands[2].name) if len(cands) > 2 else "",
                    "확신도3": cands[2].confidence if len(cands) > 2 else "",
                }
            )
        if n % 25 == 0:
            print(f"  …{n}/{len(photos)}장")

    manifest = args.out / MANIFEST
    with manifest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "원본",
                "그릇",
                "x",
                "y",
                "w",
                "h",
                "1순위",
                "확신도1",
                "2순위",
                "확신도2",
                "3순위",
                "확신도3",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n식판 {trays}장 → 그릇 조각 {crops}개 (그릇 못 찾은 사진 {nobox}장은 {NOBOX_DIR}/)")
    print(f"길쭉해서 버린 조각 {odd}개는 {ODD_DIR}/")
    print(f"확신도 {args.min_conf} 미만(검수 필요) {low_conf}개 / {crops}개")
    print(f"매니페스트: {manifest}")
    print("1차 분류 많은 음식 20종:")
    for label, count in per_label.most_common(20):
        print(f"  {count:4d}  {label}")


if __name__ == "__main__":
    main()
