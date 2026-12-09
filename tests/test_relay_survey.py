import ctypes


def sentence(validity):
    body = f"PQTMSVINSTATUS,1,100,{validity},,01,1,2,0,0,0,1"
    checksum = 0
    for byte in body.encode():
        checksum ^= byte
    return f"${body}*{checksum:02X}\r\n".encode()


def test_relay_led_follows_receiver_status(bridge):
    pending = sentence(1)
    complete = sentence(2)
    corrupt = complete.replace(b"100", b"101")
    chunks = [
        (700, b"\xd3\x00\x13\x00$" + pending[:18]),
        (750, pending[18:]),
        (800, corrupt),
        (900, complete),
        (5700, b""),
        (5900, b""),
        (6100, complete),
        (6750, sentence(0)),
        (6800, sentence(3)),
    ]
    count = len(chunks)
    sizes = (ctypes.c_uint * count)(*(len(data) for _, data in chunks))
    times = (ctypes.c_uint32 * count)(*(time for time, _ in chunks))
    result = (ctypes.c_uint8 * (2 * count))()
    bridge.relay_survey(b"".join(data for _, data in chunks), sizes, times, count, result)
    assert list(zip(result[::2], result[1::2])) == [
        (0, 0), (2, 0), (2, 0), (3, 1), (3, 1), (0, 0), (3, 1), (1, 0), (1, 0),
    ]
