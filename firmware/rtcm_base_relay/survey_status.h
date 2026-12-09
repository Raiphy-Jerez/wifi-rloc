#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace cps {

enum class SurveyState { Unknown, Invalid, InProgress, Valid };

// Read PQTMSVINSTATUS alongside the binary RTCM stream without changing the
// bytes sent to the laptop. Validity comes from the receiver's status field.
class SurveyStatus {
 public:
    void feed(const uint8_t *bytes, size_t count, uint32_t now_ms) {
        for (size_t i = 0; i < count; ++i) {
            const uint8_t byte = bytes[i];
            if (byte == '$') {
                length_ = 1;
                sentence_[0] = '$';
            } else if (length_ && byte == '\n') {
                decode(now_ms);
                length_ = 0;
            } else if (length_) {
                if (length_ == sizeof(sentence_) || (byte != '\r' && (byte < 32 || byte > 126)))
                    length_ = 0;
                else
                    sentence_[length_++] = static_cast<char>(byte);
            }
        }
    }

    SurveyState state(uint32_t now_ms) const {
        return now_ms - last_status_ms_ < 5000 ? state_ : SurveyState::Unknown;
    }

    bool orange(uint32_t now_ms) const {
        return state(now_ms) == SurveyState::Valid || now_ms % 1000 < 500;
    }

 private:
    static int hex_digit(char c) {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'A' && c <= 'F')
            return c - 'A' + 10;
        if (c >= 'a' && c <= 'f')
            return c - 'a' + 10;
        return -1;
    }

    void decode(uint32_t now_ms) {
        std::string_view line(sentence_, length_);
        if (line.back() == '\r')
            line.remove_suffix(1);
        constexpr std::string_view prefix = "$PQTMSVINSTATUS,1,";
        if (line.substr(0, prefix.size()) != prefix)
            return;
        const size_t star = line.find('*', prefix.size());
        if (star == line.npos || line.size() - star != 3)
            return;
        const int high = hex_digit(line[star + 1]);
        const int low = hex_digit(line[star + 2]);
        if (high < 0 || low < 0)
            return;
        uint8_t checksum = 0;
        unsigned commas = 0;
        for (size_t i = 1; i < star; ++i) {
            checksum ^= line[i];
            commas += line[i] == ',';
        }
        if (checksum != (high * 16 + low) || commas != 11)
            return;

        // The validity field comes after message version and GNSS time-of-week.
        const size_t tow_end = line.find(',', prefix.size());
        if (tow_end == line.npos || tow_end + 2 >= star || line[tow_end + 2] != ',')
            return;
        const char validity = line[tow_end + 1];
        if (validity < '0' || validity > '2')
            return;
        constexpr SurveyState states[] = {SurveyState::Invalid, SurveyState::InProgress,
                                          SurveyState::Valid};
        state_ = states[validity - '0'];
        last_status_ms_ = now_ms;
    }

    char sentence_[160] = {};
    size_t length_ = 0;
    SurveyState state_ = SurveyState::Unknown;
    uint32_t last_status_ms_ = 0;
};
} // namespace cps
