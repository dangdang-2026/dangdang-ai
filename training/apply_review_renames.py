"""검수하며 파일 이름을 「정답 음식명」으로 바꿔 둔 것을 읽어 그 음식 폴더로 옮긴다.

autosort_trays.py 가 뿌린 1차 분류를 사람이 Finder 에서 고치는 방법.
틀린 조각의 파일 이름을 통째로 정답 음식명으로 바꿔 두면(끝에 중복 번호 2·3 붙어도 됨),
이 스크립트가 그 이름을 보고 해당 음식 폴더로 옮긴다. 아직 IMG_ 로 시작하는 파일은
안 본 것이라 두고 간다. 버릴 것은 Finder 에서 바로 지우거나 이름을 「버림」으로.

    된장국.jpg, 된장국2.jpg → 된장국/ 으로
    IMG_1980__b0__0.34.jpg → 그대로 (아직 안 봄)

먼저 미리보기(기본), 확인되면 --apply 로 실제 이동.

    uv run python -m training.apply_review_renames --dir ~/04_Dev/dangdang/aihub-food/review-hecto
    uv run python -m training.apply_review_renames \
      --dir ~/04_Dev/dangdang/aihub-food/review-hecto --apply
"""

import argparse
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path

# 이 중 하나로 시작하면 아직 안 본 1차 분류 파일 → 건드리지 않는다
STEM_STARTS = ("IMG", "draft", "mid", "output")
TRAIL_NUM = re.compile(r"[ _]?\d+$")  # 끝의 중복 번호 (고로케2, 깍두기 3)
TRASH_LABELS = {"버림", "삭제", "쓰레기"}
TRASH_DIR = "_버림"


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def label_of(name: str) -> str | None:
    """'고로케2.jpg' → '고로케'. 아직 안 본(IMG_…) 파일이면 None."""
    stem = Path(name).stem
    if stem.startswith(STEM_STARTS):
        return None  # 아직 안 봄
    label = nfc(TRAIL_NUM.sub("", stem).strip())
    return label or None


def unique_path(dest_dir: Path, name: str) -> Path:
    target = dest_dir / name
    i = 1
    while target.exists():
        target = dest_dir / f"{Path(name).stem}__dup{i}{Path(name).suffix}"
        i += 1
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)  # review-hecto 루트
    parser.add_argument("--apply", action="store_true")  # 없으면 미리보기만
    args = parser.parse_args()
    root = args.dir

    moves: list[tuple[Path, Path]] = []
    to_counts: Counter = Counter()
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if folder.name == TRASH_DIR:
            continue  # 버리는 곳만 제외 (_그릇못찾음·_이상한크롭도 검수 대상)
        for photo in sorted(folder.iterdir()):
            if not photo.is_file() or photo.name.startswith("."):
                continue
            label = label_of(photo.name)
            if label is None:
                continue  # 아직 IMG_ 그대로 = 안 본 것
            target_label = TRASH_DIR if label in TRASH_LABELS else label
            if nfc(folder.name) == target_label:
                continue  # 이미 맞는 폴더
            dest_dir = root / target_label
            moves.append((photo, unique_path(dest_dir, photo.name)))
            to_counts[target_label] += 1

    if not moves:
        print(
            "옮길 파일이 없어요. (음식명으로 바뀐 파일이 안 보임: 아직 IMG_ 그대로거나 이미 제자리)"
        )
        return

    print(f"{'옮김' if args.apply else '[미리보기] 옮길'} 파일 {len(moves)}개:")
    for label, count in to_counts.most_common():
        print(f"  {count:4d} → {label}")
    print("\n예시 5개:")
    for src, dst in moves[:5]:
        print(f"  {src.parent.name}/{src.name}  →  {dst.parent.name}/{dst.name}")

    if not args.apply:
        print("\n확인되면 똑같이 치고 뒤에 --apply 붙이면 실제로 옮겨요.")
        return

    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    print(f"\n완료: {len(moves)}개 이동.")


if __name__ == "__main__":
    main()
