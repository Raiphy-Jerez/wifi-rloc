import ctypes, subprocess
import pytest


@pytest.fixture(scope="session")
def bridge(tmp_path_factory):
    out = tmp_path_factory.mktemp("cpp") / "bridge.so"
    subprocess.run(
        [
            "g++",
            "-shared",
            "-fPIC",
            "-O2",
            "-std=c++17",
            "-I.",
            "tests/host_bridge.cpp",
            "-o",
            str(out),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(out))
    lib.timepulse_epoch.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    lib.timepulse_epoch.restype = ctypes.c_int64
    lib.extract_features.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.extract_meta.argtypes = [ctypes.c_void_p] * 2
    lib.extract_sensor.argtypes = [ctypes.c_void_p] * 3
    lib.parse_epoch.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    lib.beacon_valid.argtypes = [ctypes.c_void_p]
    lib.nmea_sequence.argtypes = [ctypes.c_char_p] * 3 + [ctypes.c_void_p]
    lib.relay_survey.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p,
                                 ctypes.c_uint, ctypes.c_void_p]
    lib.relay_survey.restype = None
    lib.motion_accumulate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.extract_features_channel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    return lib
