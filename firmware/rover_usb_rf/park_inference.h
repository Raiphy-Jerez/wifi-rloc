#pragma once
#include "common/protocol/wire.h"

namespace cps {
void start_park_inference();
void queue_park_packet(const RfRecord &rf, uint64_t callback_us);
}
