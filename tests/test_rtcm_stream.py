from common.protocol.rtcm3 import Rtcm3Filter, crc24q


def frame(payload):
    body = b"\xd3" + len(payload).to_bytes(2, "big") + payload
    return body + crc24q(body).to_bytes(3, "big")


def test_checksums_and_stream_recovery():
    assert crc24q(b"123456789") == 0xcde703
    source = Rtcm3Filter()
    first = frame(b"radio")
    second = frame(bytes(range(256)) * 3)
    damaged = first[:-1] + bytes([first[-1] ^ 1])
    data = b"NMEA\r\n\xd3\xff\xff" + damaged + first + second
    output = b"".join(source.feed(bytes([x])) for x in data)
    assert output == first + second
    assert source.stats.valid_frames == 2 and source.stats.crc_failures == 1
    assert source.stats.skipped_bytes == len(data) - len(output)
    assert source.feed(first[:4]) == b""
    source.reset_source()
    assert source.stats.source_reset_discarded_bytes == 4
    assert source.feed(first) == first
