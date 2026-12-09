"""Frame RTCM version 3 correction traffic from a mixed serial byte stream."""
from types import SimpleNamespace


def _crc_entry(byte):
    remainder = byte << 16
    for bit in range(8):
        remainder <<= 1
        if remainder & (1 << 24):
            remainder ^= 0x1864CFB
    return remainder


_CRC24Q = tuple(map(_crc_entry, range(256)))
_SYNC = b"\xd3"


def crc24q(data):
    """CRC-24Q with zero initial state and no final XOR."""
    remainder = 0
    for byte in data:
        index = byte ^ (remainder >> 16)
        remainder = ((remainder << 8) & 0xffffff) ^ _CRC24Q[index]
    return remainder


class Rtcm3Filter:
    def __init__(self):
        self._pending = b""
        self.stats = SimpleNamespace(input_bytes=0, output_bytes=0, valid_frames=0,
                                     crc_failures=0, skipped_bytes=0,
                                     source_reset_discarded_bytes=0)

    def reset_source(self):
        """Drop an incomplete frame before accepting a new serial source."""
        self.stats.source_reset_discarded_bytes += len(self._pending)
        self._pending = b""

    def feed(self, data):
        self.stats.input_bytes += len(data)
        stream = self._pending + data
        frames = []
        cursor = 0
        while cursor < len(stream):
            start = stream.find(_SYNC, cursor)
            if start < 0:
                cursor = len(stream)
                break
            cursor = start
            if len(stream) - start < 3:
                break
            length = int.from_bytes(stream[start + 1:start + 3], "big")
            if length > 1023:  # the six reserved header bits must be zero
                cursor += 1
                continue
            end = start + 6 + length
            if end > len(stream):
                break
            candidate = stream[start:end]
            if crc24q(candidate) == 0:
                frames.append(candidate)
                cursor = end
            else:
                self.stats.crc_failures += 1
                cursor += 1
        self._pending = stream[cursor:]
        result = b"".join(frames)
        self.stats.valid_frames += len(frames)
        self.stats.output_bytes += len(result)
        self.stats.skipped_bytes += cursor - len(result)
        return result
