#!/usr/bin/env python3
import json
from pathlib import Path

s = json.loads(Path("config/site_config.json").read_text())
channels = s["channels"]
anchors = s["anchors"]
slots = s["slot_us"]
assert s["frame"] == "ENU" and s["frame_us"] == 25000 and 1 <= len(anchors) <= 8
assert (
    len(channels) > 0
    and len(set(channels)) == len(channels)
    and all(1 <= c <= 11 for c in channels)
)
assert (
    len(slots) == 8 and all(2000 <= x < 24500 for x in slots) and sorted(slots) == slots
)
h = "#pragma once\nnamespace cps {\n"
h += f"constexpr unsigned SITE_FRAME={s['coordinate_frame_id']};\n"
h += "constexpr unsigned CHANNELS[]={" + ",".join(map(str, channels)) + "};\n"
h += "constexpr unsigned SLOTS[]={" + ",".join(map(str, slots)) + "};\n"
h += (
    "constexpr float ANCHORS[8][3]={"
    + ",".join(
        "{" + ",".join(str(float(v)) + "f" for v in xyz) + "}"
        for xyz in anchors + [[0, 0, 0]] * (8 - len(anchors))
    )
    + "};\n"
)
h += f"constexpr unsigned ANCHOR_COUNT={len(anchors)};\n}}\n"
Path("config/site_generated.h").write_text(h)
