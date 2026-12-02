"""기존 split(kfood150)에 검수한 실사 조각을 train 쪽에 얹어 새 split 을 만든다.

review300 때와 같은 방식: val 은 AI Hub 그대로 두고(지표 비교용), 실사는 전부 train 에 더해
실제 사진에 강해지게 한다. 150종 안의 폴더만, 그중에서도 「확정된」 조각만 넣는다.
확정 = 이름이 음식명으로 바뀐 파일 전부 + 「검수완료 장부」에 있는 폴더의 IMG_ 파일.
기타_○○, _나중에 같은 폴더와, 장부에 없는 폴더의 IMG_(아직 안 본 것)는 넣지 않는다.

    uv run python -m training.build_review_split \
      --base ~/04_Dev/dangdang/aihub-food/split150 \
      --review ~/04_Dev/dangdang/aihub-food/review-hecto \
      --dst ~/04_Dev/dangdang/aihub-food/split150-hecto
"""

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src.resolve())


def confirmed_crops(folder: Path, in_ledger: bool) -> list[Path]:
    photos = [p for p in folder.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES]
    if in_ledger:
        return photos  # 통째로 확인된 폴더: IMG_ 포함 전부 정답
    return [p for p in photos if not p.name.startswith("IMG")]  # 이름 바꾼 것만


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)  # split150 (train/ val/)
    parser.add_argument("--review", type=Path, required=True)  # review-hecto
    parser.add_argument("--dst", type=Path, required=True)  # 새 split 폴더
    parser.add_argument("--labels", type=Path, default=Path("models/labels.json"))
    args = parser.parse_args()

    labels = {nfc(x) for x in json.loads(args.labels.read_text("utf-8"))}
    ledger_file = args.review / "_검수완료.txt"
    ledger = (
        {
            nfc(ln.strip())
            for ln in ledger_file.read_text("utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        }
        if ledger_file.exists()
        else set()
    )

    # 1) 베이스(kfood150) 그대로 심링크
    base_n = Counter()
    for part in ("train", "val"):
        for photo in (args.base / part).glob("*/*"):
            if photo.suffix.lower() in PHOTO_SUFFIXES:
                link(photo, args.dst / part / photo.parent.name / photo.name)
                base_n[part] += 1

    # 2) 검수한 실사를 train 에 얹기 (150종 폴더만)
    added = Counter()
    skipped_etc = 0
    for folder in sorted(p for p in args.review.iterdir() if p.is_dir()):
        name = nfc(folder.name)
        if name.startswith("_") or name not in labels:
            if not name.startswith("_"):
                skipped_etc += 1
            continue
        for i, photo in enumerate(confirmed_crops(folder, name in ledger)):
            dst = args.dst / "train" / name / f"h_{name}_{i}{photo.suffix.lower()}"
            link(photo, dst)
            added[name] += 1

    print(f"베이스: train {base_n['train']} / val {base_n['val']} (심링크)")
    print(f"실사 얹음: {sum(added.values())}개 {len(added)}종 (150종 밖 {skipped_etc}개 제외)")
    for name, c in added.most_common(15):
        print(f"  +{c:4d}  {name}")
    print(f"→ {args.dst}")


if __name__ == "__main__":
    main()
