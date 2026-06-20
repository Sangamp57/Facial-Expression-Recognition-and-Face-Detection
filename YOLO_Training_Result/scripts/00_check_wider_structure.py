from pathlib import Path

WIDER_ROOT = Path("WIDER_FACE")

required_paths = [
    WIDER_ROOT,
    WIDER_ROOT / "WIDER_train",
    WIDER_ROOT / "WIDER_train" / "images",
    WIDER_ROOT / "WIDER_val",
    WIDER_ROOT / "WIDER_val" / "images",
    WIDER_ROOT / "wider_face_split",
    WIDER_ROOT / "wider_face_split" / "wider_face_train_bbx_gt.txt",
    WIDER_ROOT / "wider_face_split" / "wider_face_val_bbx_gt.txt",
]

print("Checking WIDER FACE folder structure...\n")

all_ok = True

for path in required_paths:
    if path.exists():
        print(f"OK: {path}")
    else:
        print(f"MISSING: {path}")
        all_ok = False

print("\n--------------------------------------")

if all_ok:
    print("All required WIDER FACE files/folders exist.")
    print("You can continue to conversion.")
else:
    print("Some files/folders are missing.")
    print("Fix the folder structure before running conversion.")