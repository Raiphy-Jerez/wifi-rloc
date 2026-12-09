#include "park_fingerprint.h"

#include <algorithm>
#include <cmath>

namespace cps {
namespace park {
namespace {

float quantile(const float* sorted, unsigned n, float q) {
    const float at = (n - 1) * q;
    const unsigned i = static_cast<unsigned>(at);
    return sorted[i] + (at - i) * (sorted[std::min(i + 1, n - 1)] - sorted[i]);
}

void packet_shape(const int8_t* qi, float* result) {
    float shared[2][51];
    float shared_mean[2] = {};
    for (int block = 0; block < 2; ++block) {
        const int edge = block ? 28 : 26;
        float mags[56], real[56], imag[56];
        int ks[56];
        unsigned n = 0, sn = 0;
        float total = 0;
        for (int k = -edge; k <= edge; ++k) {
            if (k == 0 || (!block && k == 1)) continue;
            const unsigned p = 2 * (64 * block + (k + 64) % 64);
            const float re = qi[p+1], im = qi[p];
            const float mag = std::sqrt(re * re + im * im);
            mags[n] = mag;
            ks[n] = k;
            real[n] = re / std::max(mag, 1.0f);
            imag[n] = im / std::max(mag, 1.0f);
            total += mag;
            if (std::abs(k) <= 26 && k != 1) {
                shared[block][sn++] = mag;
                shared_mean[block] += mag;
            }
            ++n;
        }
        shared_mean[block] = std::max(shared_mean[block]/sn, 1.0f);
        const float average = std::max(total / n, 1.0f);
        float mean = 0, tilt = 0, curve = 0, rough[55];
        unsigned pairs = 0, triples = 0;
        for (unsigned i = 0; i < n; ++i) {
            mags[i] = std::log(std::max(mags[i] / average, .02f));
            mean += mags[i];
            tilt += mags[i] * ks[i];
            if (i && ks[i] == ks[i-1] + 1) {
                rough[pairs++] = std::abs(mags[i]-mags[i-1]);
            }
            if (i >= 2 && ks[i] == ks[i-2] + 2) {
                // u[k] * u[k-2] * conjugate(u[k-1]) squared on the middle term.
                const float r = real[i]*real[i-2] - imag[i]*imag[i-2];
                const float j = real[i]*imag[i-2] + imag[i]*real[i-2];
                const float mr = real[i-1]*real[i-1] - imag[i-1]*imag[i-1];
                const float mj = -2 * real[i-1]*imag[i-1];
                const float dr = 1 - (r*mr - j*mj);
                const float dj = r*mj + j*mr;
                curve += std::sqrt(dr*dr + dj*dj);
                ++triples;
            }
        }
        mean /= n;
        float variance = 0;
        for (unsigned i = 0; i < n; ++i) {
            const float d = mags[i]-mean;
            variance += d*d;
        }
        std::sort(rough,rough+pairs);
        result[4*block] = std::sqrt(variance/n);
        result[4*block+1] = tilt/(28*n);
        result[4*block+2] = quantile(rough,pairs,.5f);
        result[4*block+3] = curve/triples;
    }
    float difference = 0;
    for (unsigned i=0; i<51; ++i) {
        difference += std::abs(shared[0][i]/shared_mean[0] - shared[1][i]/shared_mean[1]);
    }
    result[8] = difference/51;
}

} // namespace

void Fingerprint::advance(uint64_t frame) {
    if (count_ && frame == frame_) return;
    if (!count_ || frame < frame_ || frame - frame_ > 16) {
        count_ = 1;
        history_[frame % Frames] = {};
    } else {
        const auto gap = static_cast<unsigned>(frame - frame_);
        for (unsigned j=1; j<=gap; ++j) history_[(frame_+j)%Frames] = {};
        count_ = std::min<unsigned>(Frames, count_+gap);
    }
    frame_ = frame;
}

bool Fingerprint::observe(unsigned anchor, int8_t rssi, const int8_t* qi, size_t bytes) {
    if (!count_ || anchor >= Anchors || !qi || bytes != 256) return false;
    auto& obs = history_[frame_%Frames].obs[anchor];
    packet_shape(qi, obs.shape);
    obs.rssi = rssi;
    obs.valid = true;
    return true;
}

bool Fingerprint::extract(float f[Features]) const {
    if (count_ < 16) return false;
    float values[Frames];
    float sum_middle = 0, sum_upper = 0;
    for (unsigned a=0; a<Anchors; ++a) {
        const Observation* samples[Frames];
        unsigned n = 0;
        for (unsigned d=0; d<count_; ++d) {
            const auto& obs = history_[(frame_ - d) % Frames].obs[a];
            if (obs.valid) {
                values[n] = obs.rssi;
                samples[n++] = &obs;
            }
        }
        if (!n) return false;
        std::sort(values,values+n);
        f[a] = quantile(values,n,.5f);
        f[5+a] = quantile(values,n,.85f);
        f[10+a] = f[5+a] - quantile(values,n,.15f);
        sum_middle += f[a];
        sum_upper += f[5+a];
        for (unsigned j=0; j<Descriptors; ++j) {
            for (unsigned i=0; i<n; ++i) values[i] = samples[i]->shape[j];
            std::sort(values,values+n);
            f[14+a*Descriptors+j] = quantile(values,n,.5f);
        }
    }
    f[4] = .4f*sum_middle/Anchors;
    f[9] = .4f*sum_upper/Anchors;
    for (unsigned a=0; a<Anchors; ++a) {
        f[a] -= sum_middle/Anchors;
        f[5+a] -= sum_upper/Anchors;
    }
    return true;
}

bool Fingerprint::predict(const Model& m, float xy[2]) const {
    float f[Features];
    if (!extract(f)) return false;
    for (unsigned j=0; j<Features; ++j) {
        float v = (f[j]-m.centers[j])*m.inverse_scales[j];
        if (j>=5) v=std::max(-6.f,std::min(6.f,v));
        f[j]=v*m.feature_weights[j];
    }
    xy[0]=m.trend[0];
    xy[1]=m.trend[1];
    float compensation[2] = {};
    for (size_t i=0; i<m.templates; ++i) {
        float d2=0;
        for (unsigned j=0;j<Features;++j) {
            const float d=f[j]-m.vectors[i*Features+j];
            d2+=d*d;
        }
        const float k=std::exp(-d2*m.inverse_two_width_squared);
        for (unsigned axis = 0; axis < 2; ++axis) {
            const float add = k*m.weights[2*i+axis] - compensation[axis];
            const float next = xy[axis] + add;
            compensation[axis] = (next - xy[axis]) - add;
            xy[axis] = next;
        }
    }
    return true;
}

} // namespace park
} // namespace cps
