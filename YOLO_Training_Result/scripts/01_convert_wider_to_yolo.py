from pathlib import Path
from PIL import Image
from tqdm import tqdm
import shutil
import argparse


WIDER_ROOT = Path("WIDER_FACE")

TRAIN_ANNOTATION = WIDER_ROOT / "wider_face_split" / "wider_face_train_bbx_gt.txt"
VAL_ANNOTATION = WIDER_ROOT / "wider_face_split" / "wider_face_val_bbx_gt.txt"

TRAIN_IMAGE_ROOT = WIDER_ROOT / "WIDER_train" / "images"
VAL_IMAGE_ROOT = WIDER_ROOT / "WIDER_val" / "images"

OUTPUT_ROOT = Path("face_dataset")


def reset_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def is_dummy_zero_line(line: str) -> bool:
    parts = line.strip().split()

    if len(parts) != 10:
        return False

    try:
        values = [float(x) for x in parts]
        return all(v == 0 for v in values)
    except ValueError:
        return False


def wider_to_yolo(x, y, w, h, img_w, img_h):
    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    box_w = w / img_w
    box_h = h / img_h

    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    box_w = max(0.0, min(1.0, box_w))
    box_h = max(0.0, min(1.0, box_h))

    return x_center, y_center, box_w, box_h


def convert_split(annotation_file: Path, image_root: Path, split_name: str, max_images=None):
    output_image_dir = OUTPUT_ROOT / "images" / split_name
    output_label_dir = OUTPUT_ROOT / "labels" / split_name

    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_label_dir.mkdir(parents=True, exist_ok=True)

    with open(annotation_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    idx = 0
    image_count = 0
    face_count = 0
    skipped_images = 0

    pbar = tqdm(total=len(lines), desc=f"Converting {split_name}")

    while idx < len(lines):
        if max_images is not None and image_count >= max_images:
            break

        image_relative_path = lines[idx].strip()
        idx += 1
        pbar.update(1)

        if idx >= len(lines):
            break

        try:
            num_faces = int(lines[idx].strip())
        except ValueError:
            print(f"Invalid face count near line {idx}: {lines[idx]}")
            break

        idx += 1
        pbar.update(1)

        image_path = image_root / image_relative_path

        if num_faces == 0:
            if idx < len(lines) and is_dummy_zero_line(lines[idx]):
                idx += 1
                pbar.update(1)

            if not image_path.exists():
                skipped_images += 1
                continue

            safe_name = image_relative_path.replace("/", "__").replace("\\", "__")
            output_image_path = output_image_dir / safe_name
            output_label_path = output_label_dir / f"{Path(safe_name).stem}.txt"

            shutil.copy2(image_path, output_image_path)
            output_label_path.write_text("", encoding="utf-8")

            image_count += 1
            continue

        if not image_path.exists():
            idx += num_faces
            pbar.update(num_faces)
            skipped_images += 1
            continue

        try:
            with Image.open(image_path) as img:
                img_w, img_h = img.size
        except Exception as e:
            print(f"Cannot open image: {image_path}, error: {e}")
            idx += num_faces
            pbar.update(num_faces)
            skipped_images += 1
            continue

        safe_name = image_relative_path.replace("/", "__").replace("\\", "__")
        output_image_path = output_image_dir / safe_name
        output_label_path = output_label_dir / f"{Path(safe_name).stem}.txt"

        yolo_lines = []

        for _ in range(num_faces):
            parts = lines[idx].strip().split()
            idx += 1
            pbar.update(1)

            if len(parts) < 10:
                continue

            x = float(parts[0])
            y = float(parts[1])
            w = float(parts[2])
            h = float(parts[3])

            invalid = int(parts[7])

            if invalid == 1:
                continue

            if w <= 1 or h <= 1:
                continue

            x = max(0, min(x, img_w - 1))
            y = max(0, min(y, img_h - 1))
            w = max(1, min(w, img_w - x))
            h = max(1, min(h, img_h - y))

            x_center, y_center, box_w, box_h = wider_to_yolo(
                x, y, w, h, img_w, img_h
            )

            yolo_lines.append(
                f"0 {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}"
            )

        shutil.copy2(image_path, output_image_path)

        with open(output_label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines))

        image_count += 1
        face_count += len(yolo_lines)

    pbar.close()

    print(f"\n{split_name} conversion completed.")
    print(f"Images converted: {image_count}")
    print(f"Faces converted: {face_count}")
    print(f"Skipped images: {skipped_images}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    args = parser.parse_args()

    if not WIDER_ROOT.exists():
        raise FileNotFoundError("WIDER_FACE folder not found.")

    if not TRAIN_ANNOTATION.exists():
        raise FileNotFoundError("wider_face_train_bbx_gt.txt not found.")

    if not VAL_ANNOTATION.exists():
        raise FileNotFoundError("wider_face_val_bbx_gt.txt not found.")

    reset_dir(OUTPUT_ROOT / "images" / "train")
    reset_dir(OUTPUT_ROOT / "images" / "val")
    reset_dir(OUTPUT_ROOT / "labels" / "train")
    reset_dir(OUTPUT_ROOT / "labels" / "val")

    print("Starting WIDER FACE to YOLO conversion...\n")

    convert_split(
        annotation_file=TRAIN_ANNOTATION,
        image_root=TRAIN_IMAGE_ROOT,
        split_name="train",
        max_images=args.max_train
    )

    convert_split(
        annotation_file=VAL_ANNOTATION,
        image_root=VAL_IMAGE_ROOT,
        split_name="val",
        max_images=args.max_val
    )

    print("\nAll conversion finished.")
    print("YOLO dataset created at: face_dataset/")


if __name__ == "__main__":
    main()