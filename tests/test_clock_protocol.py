import ctypes
from datetime import date, timedelta
import numpy as np
import pytest
from common.pps.clock import Clock, parse_rmc, frame_of, channel_of, slot_of
from common.protocol.records import *


def rmc(t="235959.00", day=0, status="A"):
    # Generate a synthetic calendar rollover for the protocol parser.
    date_field = (date.fromordinal(1) + timedelta(days=day)).strftime("%d%m%y")
    body = f"GNRMC,{t},{status},0000.000,N,00000.000,E,1.0,90.0,{date_field},,,A"
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"${body}*{c:02X}"


def test_pps_scale_offset_loss_recovery(bridge):
    c = Clock()
    base = 8000000
    for i in range(12):
        assert c.add(1000000 + i * 1000020, base + i * 1000000)
    assert c.locked(12000220)
    assert abs(c.scale - 1 / 1.00002) < 1e-9
    assert abs(c.utc(6500110) - (base + 5500000)) < 2
    assert not c.locked(15000000)
    assert not c.add(12000220, base + 11000000)
    assert c.add(20000000, base + 19000000)
    assert not c.locked(20000000)
    for i in range(1, 5):
        assert c.add(20000000 + i * 1000020, base + 19000000 + i * 1000000)
    assert c.locked(24000080)
    assert bridge.clock_checks() == 1


def test_association_and_midnight(bridge):
    a = parse_rmc(rmc())
    b = parse_rmc(rmc("000000.00", 1))
    assert b["epoch_us"] - a["epoch_us"] == 1000000
    c = Clock()
    assert c.associate(a, 1000000, 1200000)
    assert c.utc(1000000) == a["epoch_us"]
    assert not c.associate(b, 2000000, 3000000)
    for line in [rmc(), rmc("000000.20", 1), rmc(status="V")]:
        epoch = ctypes.c_int64()
        assert bridge.parse_epoch(line.encode(), ctypes.byref(epoch))
        assert epoch.value == parse_rmc(line)["epoch_us"]
    assert not bridge.parse_epoch(
        rmc().replace("*", "*00").encode(), ctypes.byref(epoch)
    )
    with pytest.raises(ValueError):
        parse_rmc(rmc()[:-2] + "00")


def test_ubx_timepulse_gps_grid_and_checksum(bridge):
    body = struct.pack("<BBHIIiHBB", 0x0D, 1, 16, 0, 0, -800, 1024, 0, 0)
    a = b = 0
    for byte in body:
        a = (a + byte) & 0xFF
        b = (b + a) & 0xFF
    packet = b"\xb5\x62" + body + bytes((a, b))
    stream = b"$GPRMC,000000.00,A\r\n" + packet
    expect = (315964800 + 604800 * 1024 - 18) * 1000000
    assert bridge.timepulse_epoch(stream, len(stream)) == expect
    corrupt = packet[:-1] + bytes((b ^ 0xFF,))
    assert bridge.timepulse_epoch(corrupt, len(corrupt)) == 0


@pytest.mark.parametrize("f", range(33))
def test_tdma(f):
    assert frame_of(f * 25000 + 24999) == f
    assert channel_of(f) == f % 11 + 1
    assert [slot_of(i) for i in range(4)] == [3000, 6000, 9000, 12000]
    assert 11 * 25000 == 275000


def test_wire_crc_and_repeat_capture(tmp_path, bridge):
    b = Beacon(3, frame=10, channel=11, position=(0, 20, 0))
    encoded = b.pack()
    assert bridge.beacon_valid(encoded)
    assert Beacon.unpack(encoded).anchor == 3
    bad = bytearray(encoded)
    bad[10] ^= 1
    with pytest.raises(ValueError):
        Beacon.unpack(bad)
    qi = np.arange(256, dtype=np.uint8).view(np.int8)
    body = pack_rf(b, qi, first_invalid=1)
    bb, m, raw = decode_rf(body)
    assert bb.frame == 10 and m["first_invalid"] == 1
    np.testing.assert_array_equal(qi, raw)
    path = tmp_path / "rf.bin"
    path.write_bytes(
        encode_record(1, 120, 1000, body) + encode_record(1, 130, 1010, body, 1)
    )
    assert len(list(read_records(path))) == 2
    data = path.read_bytes()
    path.write_bytes(data[:-3])
    with pytest.raises(ValueError):
        list(read_records(path))
    assert len(list(read_records(path, False))) == 1
    path.write_bytes(data[:50] + bytes([data[50] ^ 1]) + data[51:])
    assert len(list(read_records(path, False))) == 1
    with pytest.raises(ValueError):
        list(read_records(path))


def test_frame_channel_reject():
    b = Beacon(frame=1, channel=1)
    with pytest.raises(ValueError, match="association"):
        decode_rf(pack_rf(b, np.zeros(256, np.int8)))


def sentence(body):
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"${body}*{c:02X}".encode()


def test_external_rtk_quality_epoch(bridge):
    r = rmc("000000.00", 1).encode()
    g = sentence("GNGGA,000000.00,0000.000,N,00000.000,E,4,14,0.8,100.2,M,30.0,M,,")
    s = sentence("GNGST,000000.00,0.1,0.02,0.02,0,0.03,0.04,0.08")
    out = ctypes.create_string_buffer(GNSS.size)
    assert bridge.nmea_sequence(r, g, s, out)
    v = GNSS.unpack(out.raw)
    assert v[0] == parse_rmc(r.decode())["epoch_us"]
    assert v[10:] == (1, 4, 1, 1)
    np.testing.assert_allclose(v[7:10], [0.04, 0.03, 0.08])


def test_exact_callback_join_identity(bridge):
    assert bridge.association_checks()
