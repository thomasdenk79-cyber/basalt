// src/model/start.cpp - ModelAdapter::start, the start every session model runs (adapter.hpp).  Its own translation unit:
// only a program that starts a model (and links core, which places the bytes) pulls it in.
#include "basalt/core/load_progress.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace basalt::model {

Result ModelAdapter::start(const LoadRequest& req, Started& out) const {
    std::unique_ptr<LoadedModel> m = make_model();
    if (!m) return {Status::NotImplemented, std::string(arch()) + ": this model runs its own start"};
    std::string err;
    // Bench-only: cap parallel load streams for small packs so preallocate_staging
    // does not reserve 8 slots' worth of pinned staging for a tiny model.
    int load_streams = req.load_streams;
    {
        uint64_t total_bytes = 0;
        for (const auto& p : req.paths) {
            uint64_t sz = 0;
            if (basalt::platform::file_size(p, sz)) total_bytes += sz;
        }
        if (total_bytes > 0 && total_bytes < (1ull << 30)) {
            load_streams = std::min(load_streams, 2);
            if (load_streams < 1) load_streams = 1;
        }
    }
    core::Loader loader(load_streams);
    // its copy streams on the main card (the current device) before the plan sizes anything there; a tier card's come with
    // its experts, after its slots are sized
    if (!loader.prepare({-1}, err)) return {Status::Error, std::string(arch()) + ": " + err};
    if constexpr (platform::kBoundHostRegistration) {
        // Pre-allocate pinned file-read staging before m->plan() consumes the adapter's shared-memory budget.
        if (std::string stage_err; !loader.preallocate_staging(stage_err)) {
            basalt::log::warn("basalt loader", "preallocating pinned file read staging declined (%s); will allocate on demand",
                              stage_err.c_str());
        }
    }
    core::LoadPlan reads;
    std::vector<std::unique_ptr<ModelSession>> sessions;
    // destroyed before the model and the sessions: a start that left GPU work unconfirmed ends here, before their CUDA
    // teardown waits for that work
    const core::GpuLeftRunningExit left_running;
    core::LoadProgress::planning();
    if (Result r = m->plan(req, reads, sessions); !r.ok()) return r;
    if (!core::place_start(loader, reads, err)) return {Status::Error, std::string(arch()) + ": reading the model failed: " + err};
    if (Result r = m->attach(req, sessions); !r.ok()) return r;
    // a model whose slots fill the memory left may make fewer than asked, never none or more
    if (sessions.empty() || sessions.size() > (size_t) std::max(req.sessions, 1))
        return {Status::Error, std::string(arch()) + ": the start made " + std::to_string(sessions.size()) + " sessions"};
    core::LoadProgress::complete();
    out.model = std::move(m);
    out.sessions = std::move(sessions);
    return {};
}

}  // namespace basalt::model
