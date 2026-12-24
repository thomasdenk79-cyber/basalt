// src/core/cbo03_ewma.cpp - pure host-only CBO-03 passive completed-event EWMA.
#include "basalt/core/cbo03_ewma.hpp"

#include <cmath>
#include <limits>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo03-passive-ewma-v1";

bool fail(std::string& err, const char* message) {
    err = message;
    return false;
}

bool finite_nonneg(double value) { return std::isfinite(value) && value >= 0.0; }

// Lazy exponential decay factor for elapsed monotonic nanoseconds. elapsed == 0
// yields exact 1.0; very large elapsed underflows to 0.0 (conservative unknown).
double decay_factor(uint64_t elapsed_ns, uint64_t half_life_ns) {
    if (elapsed_ns == 0) return 1.0;
    const double exponent =
        -static_cast<double>(elapsed_ns) / static_cast<double>(half_life_ns);
    const double factor = std::exp2(exponent);
    return std::isfinite(factor) && factor >= 0.0 ? factor : 0.0;
}

}  // namespace

const char* cbo03_ewma_schema_version() { return kSchema; }

bool Cbo03EwmaAccumulator::configure(const Cbo03EwmaConfig& config, std::string& err) {
    err.clear();
    if (config.half_life_ns == 0) {
        return fail(err, "EWMA half_life_ns must be > 0");
    }
    configured_ = true;
    half_life_ns_ = config.half_life_ns;
    have_floor_ = false;
    last_seen_ns_ = 0;
    have_sample_ = false;
    last_sample_ns_ = 0;
    sample_count_ = 0;
    weight_ = 0.0;
    mean_ns_ = 0.0;
    return true;
}

bool Cbo03EwmaAccumulator::observe(uint64_t observed_ns, double duration_ns,
                                   double sample_weight, std::string& err) {
    err.clear();
    if (!configured_) return fail(err, "EWMA accumulator is not configured");
    if (!finite_nonneg(duration_ns)) {
        return fail(err, "EWMA duration_ns must be finite and >= 0");
    }
    if (!std::isfinite(sample_weight) || sample_weight <= 0.0) {
        return fail(err, "EWMA sample_weight must be finite and > 0");
    }
    if (have_floor_ && observed_ns < last_seen_ns_) {
        return fail(err, "EWMA observed_ns moved backwards");
    }
    if (!have_sample_) {
        // First sample: no decay terms to apply.
        weight_ = sample_weight;
        mean_ns_ = duration_ns;
        have_sample_ = true;
        have_floor_ = true;
        last_seen_ns_ = observed_ns;
        last_sample_ns_ = observed_ns;
        sample_count_ = 1;
        return true;
    }
    const double factor = decay_factor(observed_ns - last_sample_ns_, half_life_ns_);
    const double decayed_weight = weight_ * factor;
    if (!std::isfinite(decayed_weight) || decayed_weight < 0.0) {
        return fail(err, "EWMA derived decayed weight is non-finite");
    }
    const double new_weight = decayed_weight + sample_weight;
    if (!std::isfinite(new_weight) || new_weight <= 0.0) {
        return fail(err, "EWMA derived weight is non-finite");
    }
    const double weighted_sum =
        decayed_weight * mean_ns_ + sample_weight * duration_ns;
    if (!std::isfinite(weighted_sum)) {
        return fail(err, "EWMA derived weighted sum is non-finite");
    }
    const double new_mean = weighted_sum / new_weight;
    if (!std::isfinite(new_mean)) {
        return fail(err, "EWMA derived mean is non-finite");
    }
    weight_ = new_weight;
    mean_ns_ = new_mean;
    have_floor_ = true;
    last_seen_ns_ = observed_ns;
    last_sample_ns_ = observed_ns;
    ++sample_count_;
    return true;
}

bool Cbo03EwmaAccumulator::snapshot(uint64_t now_ns, Cbo03EwmaSnapshot& out,
                                    std::string& err) const {
    out = Cbo03EwmaSnapshot{};
    err.clear();
    if (!configured_) return fail(err, "EWMA accumulator is not configured");
    if (have_floor_ && now_ns < last_seen_ns_) {
        return fail(err, "EWMA snapshot now_ns moved backwards");
    }
    if (!have_sample_) return true;
    const double factor = decay_factor(now_ns - last_sample_ns_, half_life_ns_);
    const double effective_weight = weight_ * factor;
    if (!std::isfinite(effective_weight) || effective_weight < 0.0) {
        return fail(err, "EWMA snapshot effective weight is non-finite");
    }
    Cbo03EwmaSnapshot result;
    result.sample_count = sample_count_;
    result.last_observed_ns = last_sample_ns_;
    if (effective_weight > 0.0) {
        if (!std::isfinite(mean_ns_)) {
            return fail(err, "EWMA snapshot mean is non-finite");
        }
        result.valid = true;
        result.effective_weight = effective_weight;
        result.mean_duration_ns = mean_ns_;
    }
    out = result;
    return true;
}

void Cbo03EwmaAccumulator::invalidate() {
    have_sample_ = false;
    last_sample_ns_ = 0;
    sample_count_ = 0;
    weight_ = 0.0;
    mean_ns_ = 0.0;
}

}  // namespace basalt::core
