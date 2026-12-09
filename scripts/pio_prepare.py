Import("env")
import os
from pathlib import Path
import subprocess
import sys

target = env.subst("$PIOENV")
root = Path(env.subst("$PROJECT_DIR"))
if target == "rtcm_base_relay":
    if os.environ.get("RLOC_RELAY_INCLUDE"):
        env.Append(CPPPATH=[os.environ["RLOC_RELAY_INCLUDE"]])
elif target != "usb_bench":
    subprocess.run([sys.executable, "scripts/configure.py"], check=True, cwd=root)
    if target.startswith("rover_usb_"):
        generated = Path(env.subst("$BUILD_DIR")) / "generated"
        command = [sys.executable, "scripts/build_metadata.py", generated / "rf_build_metadata.h"]
        if target == "rover_usb_da_park_inference":
            command.append("--field-inference")
        subprocess.run(command, check=True, cwd=root)
        env.Prepend(CPPPATH=[str(generated)])
