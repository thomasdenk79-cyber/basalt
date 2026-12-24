// tests/core/residency_read_adapter_test.cpp - host-only checks for CBO-09 common
// residency read adapter. Pure CPU, synthetic and owner-parity projection
// fixtures; no CUDA device, owner mutation, runtime hook or I/O.
#include "basalt/core/residency_read_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        ++g_run;                                                              \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

static ResidencyOwnerProjection base_projection(ResidencyOwnerKind kind) {
    ResidencyOwnerProjection p;
    p.owner_kind = kind;
    p.device_id = "GPU-synthetic-0001";
    p.model_id = "model.synth-1";
    p.layout_id = "layout.synth-1";
    p.placement_generation = 7;
    p.expected_placement_generation = 7;
    p.layers = 2;
    p.experts = 2;
    p.max_rows = 8;
    p.expected_model_id = "model.synth-1";
    p.expected_layout_id = "layout.synth-1";
    return p;
}

static ResidencyRowProjection row_of(uint32_t layer, uint32_t expert, int32_t owner_slot,
                                     int32_t ram_slot) {
    ResidencyRowProjection r;
    r.layer = layer;
    r.expert = expert;
    r.owner_slot = owner_slot;
    r.ram_slot = ram_slot;
    return r;
}

static const ResidencyRow* find_row(const ResidencyView& v, uint32_t layer, uint32_t expert) {
    for (const ResidencyRow& r : v.rows)
        if (r.layer_id == layer && r.expert_id == expert) return &r;
    return nullptr;
}

static bool same_row(const ResidencyRow& a, const ResidencyRow& b) {
    return a.layer_id == b.layer_id && a.expert_id == b.expert_id && a.tier == b.tier &&
           a.resident == b.resident && a.owner_slot == b.owner_slot && a.state == b.state;
}

static bool same_view(const ResidencyView& a, const ResidencyView& b) {
    if (a.owner_kind != b.owner_kind || a.model_id != b.model_id || a.layout_id != b.layout_id ||
        a.device_id != b.device_id || a.placement_generation != b.placement_generation ||
        a.generation_known != b.generation_known || a.row_count != b.row_count ||
        a.truncated != b.truncated || a.rows.size() != b.rows.size())
        return false;
    for (size_t i = 0; i < a.rows.size(); ++i)
        if (!same_row(a.rows[i], b.rows[i])) return false;
    return true;
}

static bool same_projection(const ResidencyOwnerProjection& a, const ResidencyOwnerProjection& b) {
    if (a.owner_kind != b.owner_kind || a.device_id != b.device_id || a.model_id != b.model_id ||
        a.layout_id != b.layout_id || a.placement_generation != b.placement_generation ||
        a.layers != b.layers || a.experts != b.experts || a.max_rows != b.max_rows ||
        a.expected_model_id != b.expected_model_id ||
        a.expected_layout_id != b.expected_layout_id ||
        a.expected_placement_generation != b.expected_placement_generation ||
        a.cache_role != b.cache_role || a.tier_failed != b.tier_failed ||
        a.rows.size() != b.rows.size())
        return false;
    for (size_t i = 0; i < a.rows.size(); ++i) {
        const ResidencyRowProjection& x = a.rows[i];
        const ResidencyRowProjection& y = b.rows[i];
        if (x.layer != y.layer || x.expert != y.expert || x.owner_slot != y.owner_slot ||
            x.ram_slot != y.ram_slot || x.source_dev != y.source_dev ||
            x.source_peer != y.source_peer || x.source_pinned != y.source_pinned)
            return false;
    }
    return true;
}

static ResidencyView sentinel_view() {
    ResidencyView v;
    v.owner_kind = ResidencyOwnerKind::peer_experts;
    v.model_id = "stale-model";
    v.layout_id = "stale-layout";
    v.device_id = "stale-device";
    v.placement_generation = 99;
    v.generation_known = true;
    v.row_count = 1;
    v.truncated = true;
    ResidencyRow r;
    r.layer_id = 9;
    r.expert_id = 9;
    r.tier = ResidencyTier::disk;
    r.resident = true;
    r.owner_slot = 42;
    r.state = ResidencyState::ready;
    v.rows.push_back(r);
    return v;
}

static bool failed_clean(const ResidencyOwnerProjection& p, const char* expected_fragment) {
    ResidencyView out = sentinel_view();
    std::string err;
    const bool ok = build_residency_view(p, out, err);
    if (ok) return false;
    if (out.owner_kind != ResidencyOwnerKind::unknown || !out.model_id.empty() ||
        !out.layout_id.empty() || !out.device_id.empty() || out.placement_generation != 0 ||
        out.generation_known || out.row_count != 0 || out.truncated || !out.rows.empty())
        return false;
    return !err.empty() && err.find(expected_fragment) != std::string::npos;
}

static void validation_and_owner_tokens() {
    CHECK(std::string(residency_owner_kind_token(ResidencyOwnerKind::expert_tier)) == "expert_tier");
    CHECK(std::string(residency_owner_kind_token(ResidencyOwnerKind::peer_experts)) == "peer_experts");
    CHECK(std::string(residency_owner_kind_token(ResidencyOwnerKind::expert_cache)) == "expert_cache");
    CHECK(std::string(residency_owner_kind_token(ResidencyOwnerKind::unknown)) == "unknown");
    CHECK(std::string(residency_owner_kind_token(static_cast<ResidencyOwnerKind>(99))) == "invalid");
    CHECK(std::string(residency_cache_role_token(ResidencyCacheRole::gpu)) == "gpu");
    CHECK(std::string(residency_cache_role_token(ResidencyCacheRole::peer)) == "peer");
    CHECK(std::string(residency_cache_role_token(ResidencyCacheRole::host_pinned)) == "host_pinned");
    CHECK(std::string(residency_cache_role_token(static_cast<ResidencyCacheRole>(99))) == "invalid");
    CHECK(std::string(residency_tier_token(ResidencyTier::gpu)) == "gpu");
    CHECK(std::string(residency_tier_token(ResidencyTier::peer)) == "peer");
    CHECK(std::string(residency_tier_token(ResidencyTier::host_pinned)) == "host_pinned");
    CHECK(std::string(residency_tier_token(ResidencyTier::disk)) == "disk");
    CHECK(std::string(residency_tier_token(ResidencyTier::unknown)) == "unknown");
    CHECK(std::string(residency_tier_token(static_cast<ResidencyTier>(99))) == "invalid");
    CHECK(std::string(residency_state_token(ResidencyState::ready)) == "ready");
    CHECK(std::string(residency_state_token(ResidencyState::unknown)) == "unknown");
    CHECK(std::string(residency_state_token(static_cast<ResidencyState>(99))) == "invalid");

    ResidencyOwnerProjection p = base_projection(ResidencyOwnerKind::expert_tier);
    p.rows.push_back(row_of(0, 0, 1, -1));
    ResidencyView out = sentinel_view();
    std::string err = "stale";
    CHECK(build_residency_view(p, out, err));
    CHECK(err.empty());
    CHECK(out.row_count == 1 && out.rows.size() == 1 && !out.truncated);
    CHECK(out.generation_known);

    ResidencyOwnerProjection bad = p;
    bad.owner_kind = ResidencyOwnerKind::unknown;
    CHECK(failed_clean(bad, "owner_kind"));
    bad.owner_kind = static_cast<ResidencyOwnerKind>(99);
    CHECK(failed_clean(bad, "owner_kind"));

    bad = p;
    bad.device_id.clear();
    CHECK(failed_clean(bad, "device_id"));
    bad.device_id = "bad device";
    CHECK(failed_clean(bad, "device_id"));
    bad.device_id = std::string(129, 'a');
    CHECK(failed_clean(bad, "device_id"));
    bad = p;
    bad.model_id = "bad/model";
    CHECK(failed_clean(bad, "model_id"));
    bad = p;
    bad.layout_id = "";
    CHECK(failed_clean(bad, "layout_id"));
    bad = p;
    bad.layers = 0;
    CHECK(failed_clean(bad, "layers and experts"));
    bad = p;
    bad.experts = 0;
    CHECK(failed_clean(bad, "layers and experts"));
    bad = p;
    bad.max_rows = 0;
    CHECK(failed_clean(bad, "max_rows"));
    bad = p;
    bad.max_rows = 1;
    bad.rows.push_back(row_of(0, 1, 2, -1));
    CHECK(failed_clean(bad, "max_rows"));
    bad = p;
    bad.rows.clear();
    CHECK(failed_clean(bad, "rows must not be empty"));
    bad = p;
    bad.expected_placement_generation = 8;
    CHECK(failed_clean(bad, "generation mismatch"));
    bad = p;
    bad.expected_model_id = "bad model";
    CHECK(failed_clean(bad, "expected_model_id must be a safe token"));
    bad = p;
    bad.expected_model_id = "other.model";
    CHECK(failed_clean(bad, "does not match"));
    bad = p;
    bad.expected_layout_id = "other.layout";
    CHECK(failed_clean(bad, "does not match"));
    bad = p;
    bad.expected_layout_id = "bad layout";
    CHECK(failed_clean(bad, "expected_layout_id must be a safe token"));

    ResidencyOwnerProjection stale = p;
    stale.rows[0].layer = 2;
    CHECK(failed_clean(stale, "out of range"));
    stale = p;
    stale.rows[0].expert = 2;
    CHECK(failed_clean(stale, "out of range"));
    stale = p;
    stale.rows[0].owner_slot = -2;
    CHECK(failed_clean(stale, "owner_slot"));
    stale = p;
    stale.rows[0].ram_slot = -2;
    CHECK(failed_clean(stale, "ram_slot"));
    stale = p;
    stale.rows.push_back(row_of(0, 0, 2, -1));
    CHECK(failed_clean(stale, "duplicate"));
}

static void tier_resident_parity() {
    ResidencyOwnerProjection p = base_projection(ResidencyOwnerKind::expert_tier);
    ResidencyRowProjection r00 = row_of(0, 0, 5, -1);
    r00.source_dev = true;
    ResidencyRowProjection r01 = row_of(0, 1, 3, 7);
    r01.source_peer = true;
    ResidencyRowProjection r10 = row_of(1, 0, 7, 7);
    r10.source_pinned = true;
    ResidencyRowProjection r11 = row_of(1, 1, -1, -1);
    p.rows = {r00, r01, r10, r11};
    ResidencyView out;
    std::string err;
    CHECK(build_residency_view(p, out, err));
    const ResidencyRow* a = find_row(out, 0, 0);
    const ResidencyRow* b = find_row(out, 0, 1);
    const ResidencyRow* c = find_row(out, 1, 0);
    const ResidencyRow* d = find_row(out, 1, 1);
    CHECK(a && a->tier == ResidencyTier::gpu && a->resident && a->owner_slot == 5 &&
          a->state == ResidencyState::ready);
    CHECK(b && b->tier == ResidencyTier::peer && b->resident && b->owner_slot == 3 &&
          b->state == ResidencyState::ready);
    CHECK(c && c->tier == ResidencyTier::host_pinned && c->resident && c->owner_slot == 7 &&
          c->state == ResidencyState::ready);
    CHECK(d && d->tier == ResidencyTier::disk && !d->resident && d->owner_slot == -1 &&
          d->state == ResidencyState::unknown);

    // Presence without a matching place handle derives the tier but proves no residency.
    ResidencyOwnerProjection q = base_projection(ResidencyOwnerKind::expert_tier);
    ResidencyRowProjection u00 = row_of(0, 0, -1, -1);
    u00.source_dev = true;
    ResidencyRowProjection u01 = row_of(0, 1, 4, 2);
    u01.source_peer = true;
    ResidencyRowProjection u10 = row_of(1, 0, 4, 2);
    ResidencyRowProjection u11 = row_of(1, 1, 2, 2);
    q.rows = {u00, u01, u10, u11};
    CHECK(build_residency_view(q, out, err));
    a = find_row(out, 0, 0);
    b = find_row(out, 0, 1);
    c = find_row(out, 1, 0);
    d = find_row(out, 1, 1);
    CHECK(a && a->tier == ResidencyTier::gpu && !a->resident && a->owner_slot == -1 &&
          a->state == ResidencyState::unknown);
    CHECK(b && b->tier == ResidencyTier::peer && b->resident && b->owner_slot == 4);
    CHECK(c && c->tier == ResidencyTier::host_pinned && !c->resident && c->owner_slot == -1 &&
          c->state == ResidencyState::unknown);
    CHECK(d && d->tier == ResidencyTier::host_pinned && d->resident && d->owner_slot == 2 &&
          d->state == ResidencyState::ready);

    // ram_slot alone never proves residency and a mismatched owner_slot is not echoed.
    ResidencyOwnerProjection alone = base_projection(ResidencyOwnerKind::expert_tier);
    alone.rows = {row_of(0, 0, -1, 3)};
    CHECK(build_residency_view(alone, out, err));
    a = find_row(out, 0, 0);
    CHECK(a && a->tier == ResidencyTier::host_pinned && !a->resident && a->owner_slot == -1 &&
          a->state == ResidencyState::unknown);
    alone.rows = {row_of(0, 0, 4, 3)};
    CHECK(build_residency_view(alone, out, err));
    a = find_row(out, 0, 0);
    CHECK(a && a->tier == ResidencyTier::host_pinned && !a->resident && a->owner_slot == -1 &&
          a->state == ResidencyState::unknown);

    // tier_failed: only a pinned copy can prove a home; otherwise unknown, never disk.
    ResidencyOwnerProjection failed = base_projection(ResidencyOwnerKind::expert_tier);
    failed.tier_failed = true;
    ResidencyRowProjection f00 = row_of(0, 0, 2, 2);
    f00.source_pinned = true;
    ResidencyRowProjection f01 = row_of(0, 1, 1, -1);
    f01.source_dev = true;
    ResidencyRowProjection f10 = row_of(1, 0, -1, -1);
    ResidencyRowProjection f11 = row_of(1, 1, -1, 4);
    failed.rows = {f00, f01, f10, f11};
    CHECK(build_residency_view(failed, out, err));
    a = find_row(out, 0, 0);
    b = find_row(out, 0, 1);
    c = find_row(out, 1, 0);
    d = find_row(out, 1, 1);
    CHECK(a && a->tier == ResidencyTier::host_pinned && a->resident && a->owner_slot == 2 &&
          a->state == ResidencyState::ready);
    CHECK(b && b->tier == ResidencyTier::unknown && !b->resident && b->owner_slot == -1 &&
          b->state == ResidencyState::unknown);
    CHECK(c && c->tier == ResidencyTier::unknown && !c->resident && c->owner_slot == -1);
    CHECK(d && d->tier == ResidencyTier::host_pinned && !d->resident && d->owner_slot == -1 &&
          d->state == ResidencyState::unknown);

    // Unasserted identity withholds disk from non-resident rows.
    ResidencyOwnerProjection unasserted = base_projection(ResidencyOwnerKind::expert_tier);
    unasserted.expected_model_id.clear();
    unasserted.expected_layout_id.clear();
    unasserted.rows = {row_of(0, 0, -1, -1)};
    CHECK(build_residency_view(unasserted, out, err));
    a = find_row(out, 0, 0);
    CHECK(a && a->tier == ResidencyTier::unknown && !a->resident && a->owner_slot == -1 &&
          a->state == ResidencyState::unknown);

    // PeerExperts projection: resident peer slot or unknown (no disk proof).
    ResidencyOwnerProjection peer = base_projection(ResidencyOwnerKind::peer_experts);
    peer.rows = {row_of(0, 0, 1, -1), row_of(0, 1, -1, -1)};
    CHECK(build_residency_view(peer, out, err));
    a = find_row(out, 0, 0);
    b = find_row(out, 0, 1);
    CHECK(a && a->tier == ResidencyTier::peer && a->resident && a->owner_slot == 1 &&
          a->state == ResidencyState::ready);
    CHECK(b && b->tier == ResidencyTier::unknown && !b->resident && b->owner_slot == -1 &&
          b->state == ResidencyState::unknown);

    // ExpertCache projection: explicit gpu/peer role only; missing slot is unknown.
    for (const ResidencyCacheRole role :
         {ResidencyCacheRole::gpu, ResidencyCacheRole::peer}) {
        ResidencyOwnerProjection cache = base_projection(ResidencyOwnerKind::expert_cache);
        cache.cache_role = role;
        cache.rows = {row_of(0, 0, 2, -1), row_of(0, 1, -1, -1)};
        CHECK(build_residency_view(cache, out, err));
        a = find_row(out, 0, 0);
        b = find_row(out, 0, 1);
        const ResidencyTier want = role == ResidencyCacheRole::gpu ? ResidencyTier::gpu
                                                                   : ResidencyTier::peer;
        CHECK(a && a->tier == want && a->resident && a->owner_slot == 2 &&
              a->state == ResidencyState::ready);
        CHECK(b && b->tier == ResidencyTier::unknown && !b->resident && b->owner_slot == -1 &&
              b->state == ResidencyState::unknown);
    }
}

static void expert_cache_cache_role_and_source_flags() {
    ResidencyOwnerProjection cache = base_projection(ResidencyOwnerKind::expert_cache);
    cache.rows = {row_of(0, 0, 1, -1)};
    // Missing/default unknown role is rejected fail-closed.
    CHECK(failed_clean(cache, "cache_role"));
    cache.cache_role = ResidencyCacheRole::host_pinned;
    CHECK(failed_clean(cache, "cache_role"));
    cache.cache_role = static_cast<ResidencyCacheRole>(99);
    CHECK(failed_clean(cache, "cache_role"));

    ResidencyOwnerProjection p = base_projection(ResidencyOwnerKind::expert_tier);
    p.rows = {row_of(0, 0, 1, 2)};
    p.rows[0].source_dev = true;
    p.rows[0].source_peer = true;
    CHECK(failed_clean(p, "mutually exclusive"));
    p.rows[0].source_peer = false;
    p.rows[0].source_pinned = true;
    CHECK(failed_clean(p, "mutually exclusive"));

    ResidencyOwnerProjection peer = base_projection(ResidencyOwnerKind::peer_experts);
    peer.rows = {row_of(0, 0, 1, -1)};
    peer.rows[0].source_dev = true;
    CHECK(failed_clean(peer, "only valid for expert_tier"));
    peer.rows[0].source_dev = false;
    peer.rows[0].ram_slot = 0;
    CHECK(failed_clean(peer, "ram_slot must be -1"));

    ResidencyOwnerProjection cache_flag = base_projection(ResidencyOwnerKind::expert_cache);
    cache_flag.cache_role = ResidencyCacheRole::gpu;
    cache_flag.rows = {row_of(0, 0, 1, -1)};
    cache_flag.rows[0].source_pinned = true;
    CHECK(failed_clean(cache_flag, "only valid for expert_tier"));
}

static void disk_catalog_guard() {
    ResidencyOwnerProjection p = base_projection(ResidencyOwnerKind::expert_tier);
    p.rows = {row_of(0, 0, -1, -1), row_of(0, 1, -1, -1), row_of(1, 0, -1, -1),
              row_of(1, 1, -1, -1)};
    ResidencyView out;
    std::string err;
    CHECK(build_residency_view(p, out, err));
    for (const ResidencyRow& r : out.rows)
        CHECK(r.tier == ResidencyTier::disk && !r.resident && r.owner_slot == -1 &&
              r.state == ResidencyState::unknown);

    // Sparse grid (3 of 4 rows) accepts present rows but withholds disk.
    ResidencyOwnerProjection sparse = p;
    sparse.rows.resize(3);
    CHECK(build_residency_view(sparse, out, err));
    CHECK(out.row_count == 3);
    for (const ResidencyRow& r : out.rows) CHECK(r.tier == ResidencyTier::unknown);

    // Unasserted or partially asserted identity withholds disk.
    for (int mode = 0; mode < 4; ++mode) {
        ResidencyOwnerProjection q = p;
        if (mode == 0) q.expected_model_id.clear();
        if (mode == 1) q.expected_layout_id.clear();
        if (mode == 2) q.expected_model_id = "unknown";
        if (mode == 3) q.expected_layout_id = "unknown";
        CHECK(build_residency_view(q, out, err));
        for (const ResidencyRow& r : out.rows) CHECK(r.tier == ResidencyTier::unknown);
    }

    // Unknown literal and empty on one token are unasserted, not mismatches.
    ResidencyOwnerProjection unknown_expected = p;
    unknown_expected.expected_model_id = "unknown";
    unknown_expected.expected_layout_id.clear();
    CHECK(build_residency_view(unknown_expected, out, err));
    for (const ResidencyRow& r : out.rows) CHECK(r.tier == ResidencyTier::unknown);

    // Mismatch is rejected fail-closed even with a full grid.
    ResidencyOwnerProjection mismatch_model = p;
    mismatch_model.expected_model_id = "model.other";
    CHECK(failed_clean(mismatch_model, "does not match"));
    ResidencyOwnerProjection mismatch_layout = p;
    mismatch_layout.expected_layout_id = "layout.other";
    CHECK(failed_clean(mismatch_layout, "does not match"));

    // One-by-one full grid proves disk.
    ResidencyOwnerProjection one = base_projection(ResidencyOwnerKind::expert_tier);
    one.layers = 1;
    one.experts = 1;
    one.max_rows = 1;
    one.rows = {row_of(0, 0, -1, -1)};
    CHECK(build_residency_view(one, out, err));
    CHECK(out.row_count == 1 && out.rows[0].tier == ResidencyTier::disk);

    // max_rows exact boundary accepts; one-under rejects with no partial output.
    ResidencyOwnerProjection exact = p;
    exact.max_rows = 4;
    CHECK(build_residency_view(exact, out, err));
    CHECK(out.row_count == 4);
    ResidencyOwnerProjection under = p;
    under.max_rows = 3;
    CHECK(failed_clean(under, "max_rows"));

    // Duplicate key and out-of-range reject even within max_rows.
    ResidencyOwnerProjection dup = p;
    dup.rows[3] = row_of(1, 0, -1, -1);
    CHECK(failed_clean(dup, "duplicate"));
    ResidencyOwnerProjection out_of_range = p;
    out_of_range.rows[0].layer = 2;
    CHECK(failed_clean(out_of_range, "out of range"));
}

static void generation_binding_and_staleness() {
    ResidencyOwnerProjection p = base_projection(ResidencyOwnerKind::peer_experts);
    p.rows = {row_of(0, 0, 1, -1)};
    ResidencyView out;
    std::string err;

    CHECK(build_residency_view(p, out, err));
    CHECK(out.generation_known && out.placement_generation == 7);

    p.expected_placement_generation = 0;
    CHECK(build_residency_view(p, out, err));
    CHECK(!out.generation_known && out.placement_generation == 7);

    p.placement_generation = 0;
    p.expected_placement_generation = 7;
    CHECK(build_residency_view(p, out, err));
    CHECK(!out.generation_known && out.placement_generation == 0);

    p.expected_placement_generation = 0;
    CHECK(build_residency_view(p, out, err));
    CHECK(!out.generation_known);

    p.placement_generation = 7;
    p.expected_placement_generation = 8;
    CHECK(failed_clean(p, "generation mismatch"));

    p.placement_generation = 1;
    p.expected_placement_generation = 1;
    CHECK(build_residency_view(p, out, err));
    CHECK(out.generation_known && out.placement_generation == 1);
}

static void row_order_and_view_echo() {
    ResidencyOwnerProjection p = base_projection(ResidencyOwnerKind::expert_tier);
    ResidencyRowProjection a = row_of(1, 1, -1, -1);
    ResidencyRowProjection b = row_of(0, 1, 4, -1);
    b.source_peer = true;
    ResidencyRowProjection c = row_of(1, 0, 2, -1);
    c.source_dev = true;
    ResidencyRowProjection d = row_of(0, 0, 1, 3);
    d.source_dev = true;
    p.rows = {a, b, c, d};
    const ResidencyOwnerProjection before = p;
    ResidencyView out;
    std::string err;
    CHECK(build_residency_view(p, out, err));
    CHECK(same_projection(p, before));
    CHECK(out.owner_kind == ResidencyOwnerKind::expert_tier);
    CHECK(out.model_id == p.model_id && out.layout_id == p.layout_id &&
          out.device_id == p.device_id);
    CHECK(out.placement_generation == 7 && out.generation_known);
    CHECK(out.row_count == 4 && out.rows.size() == 4 && !out.truncated);
    CHECK(out.rows.size() == 4 && out.rows[0].layer_id == 0 && out.rows[0].expert_id == 0 &&
          out.rows[1].layer_id == 0 && out.rows[1].expert_id == 1 &&
          out.rows[2].layer_id == 1 && out.rows[2].expert_id == 0 &&
          out.rows[3].layer_id == 1 && out.rows[3].expert_id == 1);
    ResidencyView again;
    CHECK(build_residency_view(p, again, err));
    CHECK(same_view(out, again));
    CHECK(same_projection(p, before));

    // Failure resets a previously filled output and leaves the projection untouched.
    ResidencyOwnerProjection bad = p;
    bad.expected_model_id = "model.other";
    const ResidencyOwnerProjection bad_before = bad;
    ResidencyView stale = sentinel_view();
    CHECK(!build_residency_view(bad, stale, err));
    CHECK(same_projection(bad, bad_before));
    CHECK(stale.owner_kind == ResidencyOwnerKind::unknown && stale.rows.empty() &&
          stale.row_count == 0 && !stale.generation_known && !stale.truncated);
    CHECK(!err.empty());
}

// Synthetic owner-parity fixture: derives the projection exactly like public
// ExpertTier getters (residency_table/ram_table/layer-peer residency/locate),
// then checks the adapter against an independent priority oracle on every row.
static void expert_tier_owner_fixture(bool tier_failed) {
    const uint32_t layers = 3, experts = 4;
    const std::vector<int32_t> main_res = {5, -1, -1, 2, -1, 0, -1, -1, -1, -1, 3, -1};
    const std::vector<int32_t> peer_res = {1, 2, -1, -1, -1, -1, 0, -1, -1, -1, -1, 4};
    const std::vector<int32_t> ram_res = {7, -1, 2, -1, 3, -1, -1, 0, 4, -1, -1, 1};
    ResidencyOwnerProjection p = base_projection(ResidencyOwnerKind::expert_tier);
    p.layers = layers;
    p.experts = experts;
    p.max_rows = layers * experts + 4;
    p.tier_failed = tier_failed;
    ResidencyView out;
    std::string err;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint32_t expert = 0; expert < experts; ++expert) {
            const size_t idx = static_cast<size_t>(layer) * experts + expert;
            ResidencyRowProjection r = row_of(layer, expert, -1, ram_res[idx]);
            if (tier_failed) {
                if (ram_res[idx] >= 0) {
                    r.source_pinned = true;
                    r.owner_slot = ram_res[idx];
                }
            } else if (main_res[idx] >= 0) {
                r.source_dev = true;
                r.owner_slot = main_res[idx];
            } else if (peer_res[idx] >= 0) {
                r.source_peer = true;
                r.owner_slot = peer_res[idx];
            } else if (ram_res[idx] >= 0) {
                r.source_pinned = true;
                r.owner_slot = ram_res[idx];
            }
            p.rows.push_back(r);
        }
    }
    CHECK(build_residency_view(p, out, err));
    CHECK(out.row_count == layers * experts);
    for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint32_t expert = 0; expert < experts; ++expert) {
            const size_t idx = static_cast<size_t>(layer) * experts + expert;
            const ResidencyRow* got = find_row(out, layer, expert);
            CHECK(got != nullptr);
            if (!got) continue;
            ResidencyTier want_tier = ResidencyTier::unknown;
            int32_t want_slot = -1;
            bool want_resident = false;
            if (tier_failed) {
                if (ram_res[idx] >= 0) {
                    want_tier = ResidencyTier::host_pinned;
                    want_resident = true;
                    want_slot = ram_res[idx];
                }
            } else if (main_res[idx] >= 0) {
                want_tier = ResidencyTier::gpu;
                want_resident = true;
                want_slot = main_res[idx];
            } else if (peer_res[idx] >= 0) {
                want_tier = ResidencyTier::peer;
                want_resident = true;
                want_slot = peer_res[idx];
            } else if (ram_res[idx] >= 0) {
                want_tier = ResidencyTier::host_pinned;
                want_resident = true;
                want_slot = ram_res[idx];
            } else {
                want_tier = ResidencyTier::disk;
            }
            CHECK(got->tier == want_tier && got->resident == want_resident &&
                  got->owner_slot == want_slot &&
                  got->state == (want_resident ? ResidencyState::ready : ResidencyState::unknown));
        }
    }
}

static void peer_and_cache_owner_fixtures() {
    const uint32_t layers = 2, experts = 3;
    const std::vector<int32_t> slots = {0, -1, 2, -1, 5, -1};
    ResidencyOwnerProjection peer = base_projection(ResidencyOwnerKind::peer_experts);
    peer.layers = layers;
    peer.experts = experts;
    peer.max_rows = layers * experts;
    for (uint32_t layer = 0; layer < layers; ++layer)
        for (uint32_t expert = 0; expert < experts; ++expert)
            peer.rows.push_back(row_of(layer, expert, slots[static_cast<size_t>(layer) * experts + expert], -1));
    ResidencyView out;
    std::string err;
    CHECK(build_residency_view(peer, out, err));
    CHECK(out.row_count == layers * experts);
    for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint32_t expert = 0; expert < experts; ++expert) {
            const int32_t slot = slots[static_cast<size_t>(layer) * experts + expert];
            const ResidencyRow* got = find_row(out, layer, expert);
            CHECK(got != nullptr);
            if (!got) continue;
            CHECK(got->tier == (slot >= 0 ? ResidencyTier::peer : ResidencyTier::unknown));
            CHECK(got->resident == (slot >= 0) && got->owner_slot == slot);
            CHECK(got->state == (slot >= 0 ? ResidencyState::ready : ResidencyState::unknown));
        }
    }

    for (const ResidencyCacheRole role : {ResidencyCacheRole::gpu, ResidencyCacheRole::peer}) {
        ResidencyOwnerProjection cache = base_projection(ResidencyOwnerKind::expert_cache);
        cache.cache_role = role;
        cache.layers = layers;
        cache.experts = experts;
        cache.max_rows = layers * experts;
        for (uint32_t layer = 0; layer < layers; ++layer)
            for (uint32_t expert = 0; expert < experts; ++expert)
                cache.rows.push_back(row_of(layer, expert,
                                            slots[static_cast<size_t>(layer) * experts + expert], -1));
        CHECK(build_residency_view(cache, out, err));
        const ResidencyTier want = role == ResidencyCacheRole::gpu ? ResidencyTier::gpu
                                                                   : ResidencyTier::peer;
        for (uint32_t layer = 0; layer < layers; ++layer) {
            for (uint32_t expert = 0; expert < experts; ++expert) {
                const int32_t slot = slots[static_cast<size_t>(layer) * experts + expert];
                const ResidencyRow* got = find_row(out, layer, expert);
                CHECK(got != nullptr);
                if (!got) continue;
                CHECK(got->tier == (slot >= 0 ? want : ResidencyTier::unknown));
                CHECK(got->resident == (slot >= 0) && got->owner_slot == slot);
            }
        }
    }
}

int main() {
    validation_and_owner_tokens();
    tier_resident_parity();
    expert_cache_cache_role_and_source_flags();
    disk_catalog_guard();
    generation_binding_and_staleness();
    row_order_and_view_echo();
    expert_tier_owner_fixture(false);
    expert_tier_owner_fixture(true);
    peer_and_cache_owner_fixtures();
    if (g_fail != 0) {
        std::fprintf(stderr, "residency_read_adapter_test: %d/%d checks failed\n", g_fail, g_run);
        return 1;
    }
    std::printf("residency_read_adapter_test: all %d checks passed\n", g_run);
    return 0;
}
