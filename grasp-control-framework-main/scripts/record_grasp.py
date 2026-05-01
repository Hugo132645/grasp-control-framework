import argparse
import csv
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

POSES_DIR = Path(__file__).parent.parent / "grasps" / "poses"


def main():
    # captures a teleop pose from the hand tracker quant csv as a new grasp yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--from-csv", required=True)
    ap.add_argument("--description", default="")
    args = ap.parse_args()

    last_row = None
    with open(args.from_csv) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            last_row = row
    if last_row is None:
        raise SystemExit("CSV has no data rows")

    # quant csv column order, time, wrist pitch servo, wrist roll servo, thumb, index, middle, ring, pinky
    pose = {
        "THUMB":  int(float(last_row[3])),
        "INDEX":  int(float(last_row[4])),
        "MIDDLE": int(float(last_row[5])),
        "RING":   int(float(last_row[6])),
        "PINKY":  int(float(last_row[7])),
        "WRIST_ROLL":  int(float(last_row[2])),
        "WRIST_PITCH": int(float(last_row[1])),
    }

    out = {
        "name": args.name,
        "description": args.description,
        "pose": pose,
        "meta": {},
    }

    out_path = POSES_DIR / f"{args.name}.yaml"
    with open(out_path, "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
