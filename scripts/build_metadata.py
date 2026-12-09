"""Write the USB RF logger's build metadata header."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--field-inference", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    site = json.loads((root / "config/site_config.json").read_text())
    info = {
        "project": "wifi-rloc",
        "log_version": 1,
        "coordinate_frame_id": site["coordinate_frame_id"],
    }
    if args.field_inference:
        model = root / "common/model/field/field_rbf.h"
        info.update(
            coordinate_frame_id=2,  # Output frame of the field model.
            feature_contract="field_rbf_50",
            model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        )
    encoded = json.dumps(info, separators=(",", ":"))
    header = (
        "#pragma once\nnamespace cps {\n"
        f"constexpr char BUILD_METADATA[] = {json.dumps(encoded)};\n"
        "}\n"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists() or args.output.read_text() != header:
        args.output.write_text(header)


if __name__ == "__main__":
    main()
