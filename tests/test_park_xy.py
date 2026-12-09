import pytest

from common.protocol.inspect import inspect
from common.protocol.records import PARK_XY, decode_park_xy, encode_record


def test_park_usb_record_inspection(tmp_path):
    payload = PARK_XY.pack(1, 40, 0, 2, 123, 2.25, -1.5, 2600, 3)
    (tmp_path / "usb.bin").write_bytes(encode_record(10, 400, 200, payload))
    summary = inspect(tmp_path)
    assert summary["park_xy_last"] == dict(frame=123, coordinate_frame_id=2, site_x_m=2.25,
            site_y_m=-1.5, history_frames=40, inference_us=2600, input_drops=3)
    assert summary["park_feature_and_inference_us"]["p95"] == 2600
    with pytest.raises(ValueError, match="header"):
        decode_park_xy(bytes([2]) + payload[1:])
