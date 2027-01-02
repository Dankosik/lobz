//! Deterministic pure-integer MDL context clustering for static rANS tables.
//!
//! Merges sparse context histograms whose Jensen-Shannon divergence cost in
//! bits is smaller than the model-description savings of sharing a quantized
//! probability table, selects a per-family default cluster so unlisted contexts
//! take zero map bytes, and extracts high-mass single-symbol contexts into
//! zero-bit constant mappings.

/// Fixed-point Q16 table of `round(log2(1 + i / 64) * 65536)` for `i in 0..=64`.
const LOG2_Q16_LUT: [u64; 65] = [
    0, 1466, 2909, 4331, 5732, 7112, 8473, 9814, 11136, 12440, 13727, 14996, 16248, 17484, 18704,
    19909, 21098, 22272, 23433, 24579, 25711, 26830, 27936, 29029, 30109, 31178, 32234, 33279,
    34312, 35334, 36346, 37346, 38336, 39316, 40286, 41246, 42196, 43137, 44068, 44990, 45904,
    46809, 47705, 48593, 49472, 50344, 51207, 52063, 52911, 53751, 54584, 55410, 56229, 57040,
    57845, 58643, 59434, 60219, 60997, 61769, 62534, 63294, 64047, 64794, 65536,
];

/// Deterministic fixed-point `log2(x) * 65536` for `x >= 1` (max error < 5e-5 bits).
#[inline]
const fn log2_q16(x: u64) -> u64 {
    debug_assert!(x >= 1);
    let e = x.ilog2();
    let norm = if e >= 16 {
        x >> (e - 16)
    } else {
        x << (16 - e)
    };
    let frac = norm & 0xFFFF;
    let idx = (frac >> 10) as usize;
    let rem = frac & 0x3FF;
    let lo = LOG2_Q16_LUT[idx];
    let hi = LOG2_Q16_LUT[idx + 1];
    ((e as u64) << 16) + lo + (((hi - lo) * rem) >> 10)
}

#[inline]
fn xlog2x_q16(x: u64) -> i128 {
    // The same small counts recur throughout sparse merges. The lookup is
    // bit-identical to the fixed-point expression below.
    static SMALL: [u32; 1024] = {
        let mut entries = [0; 1024];
        let mut i = 1;
        while i < entries.len() {
            entries[i] = (i as u64 * log2_q16(i as u64)) as u32;
            i += 1;
        }
        entries
    };
    if x < SMALL.len() as u64 {
        i128::from(SMALL[x as usize])
    } else {
        i128::from(x) * i128::from(log2_q16(x))
    }
}

/// Default context mapping for one family when a context ID is omitted from the
/// sparse `active_deltas` / `active_map` table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DefaultMapping {
    None,
    Cluster(u16),
    Const(u8),
}

pub(crate) struct ClusterResult {
    /// Sparse context overrides only (contexts matching their family's default
    /// mapping are omitted and set to `u16::MAX` here).
    pub(crate) exceptions: Vec<(usize, u16)>,
    /// Per-family default mapping encoded in wire representation:
    /// `< n_clusters` -> cluster ID, `n_clusters..n_clusters+256` -> const sym,
    /// `u16::MAX` -> none.
    pub(crate) default_clusters: [u16; 3],
    pub(crate) cluster_counts: Vec<Vec<u32>>,
}

pub(crate) struct FamilyClusters {
    pub(crate) mapped: Vec<(usize, u16)>,
    pub(crate) clusters: Vec<Vec<u32>>,
    pub(crate) consts: Vec<(usize, u8)>,
    pub(crate) default: DefaultMapping,
}

struct SparseCtx {
    id: usize,
    total: u64,
    entries: Vec<(u8, u32)>,
}

struct Cluster {
    counts: Vec<u32>,
    total: u64,
    nz: usize,
}

#[inline]
fn merge_delta_q16(ctx: &SparseCtx, cl: &Cluster) -> (i128, usize) {
    let new_tot = ctx.total + cl.total;
    let mut delta = xlog2x_q16(new_tot) - xlog2x_q16(ctx.total) - xlog2x_q16(cl.total);
    let mut added_nz = 0usize;
    for &(sym, c) in &ctx.entries {
        let m = cl.counts[usize::from(sym)];
        if m == 0 {
            added_nz += 1;
        } else {
            let c64 = u64::from(c);
            let m64 = u64::from(m);
            delta -= xlog2x_q16(c64 + m64) - xlog2x_q16(c64) - xlog2x_q16(m64);
        }
    }
    (delta.max(0), added_nz)
}

#[inline]
fn merge_singleton_delta_q16(sym: u8, cnt: u32, cl: &Cluster) -> (i128, usize) {
    let c64 = u64::from(cnt);
    let new_tot = cl.total + c64;
    let mut delta = xlog2x_q16(new_tot) - xlog2x_q16(c64) - xlog2x_q16(cl.total);
    let m = cl.counts[usize::from(sym)];
    let added_nz = if m == 0 {
        1
    } else {
        let m64 = u64::from(m);
        delta -= xlog2x_q16(c64 + m64) - xlog2x_q16(c64) - xlog2x_q16(m64);
        0
    };
    (delta.max(0), added_nz)
}

#[inline]
fn cluster_pair_delta_q16(a: &Cluster, b: &Cluster) -> (i128, usize) {
    let new_tot = a.total + b.total;
    let mut delta = xlog2x_q16(new_tot) - xlog2x_q16(a.total) - xlog2x_q16(b.total);
    let mut overlap = 0usize;
    for (&ca, &cb) in a.counts.iter().zip(&b.counts) {
        if ca > 0 && cb > 0 {
            overlap += 1;
            let a64 = u64::from(ca);
            let b64 = u64::from(cb);
            delta -= xlog2x_q16(a64 + b64) - xlog2x_q16(a64) - xlog2x_q16(b64);
        }
    }
    (delta.max(0), overlap)
}

/// Exact change in total Shannon bits (Q16) plus symbol-table cost change when
/// moving `ctx` out of `from` and into `to`.
/// Returns `None` if removing `ctx` from `from` would leave `from` non-empty
/// with fewer than 2 active symbols.
fn move_ctx_cost_q16(
    ctx: &SparseCtx,
    from: &Cluster,
    to: &Cluster,
    c0_q16: i128,
    c1_q16: i128,
    from_becomes_empty: bool,
) -> Option<i128> {
    let mut removed_nz = 0usize;
    for &(sym, c) in &ctx.entries {
        if from.counts[usize::from(sym)] == c {
            removed_nz += 1;
        }
    }
    if !from_becomes_empty && from.nz - removed_nz < 2 {
        return None;
    }

    // H(cl) = xlog2x(total) - sum_s xlog2x(c_s)
    // Delta H(from) = [xlog2x(from.tot - ctx.tot) - xlog2x(from.tot)]
    //               - sum_s [xlog2x(f_s - c_s) - xlog2x(f_s)]
    let mut dh = xlog2x_q16(from.total - ctx.total) - xlog2x_q16(from.total)
        + xlog2x_q16(to.total + ctx.total)
        - xlog2x_q16(to.total);
    let mut added_nz = 0usize;
    for &(sym, c) in &ctx.entries {
        let s = usize::from(sym);
        let f = u64::from(from.counts[s]);
        let t = u64::from(to.counts[s]);
        let c64 = u64::from(c);
        if t == 0 {
            added_nz += 1;
        }
        dh -= xlog2x_q16(f - c64) - xlog2x_q16(f);
        dh -= xlog2x_q16(t + c64) - xlog2x_q16(t);
    }

    let mut cost = dh + ((added_nz as i128) - (removed_nz as i128)) * c1_q16;
    if from_becomes_empty {
        cost -= c0_q16;
    }
    Some(cost)
}

/// Clusters sparse `(ctx_id, [(sym, count)])` histograms for one context family
/// using pure-integer MDL criteria with a per-family default cluster:
/// - `c0_bits`: fixed table cost per cluster
/// - `c1_bits`: cost per active symbol in a cluster
/// - `map_bits`: cost of listing one non-default context override in the map
pub(crate) fn cluster_histograms(
    sparse_in: Vec<(usize, Vec<(u8, u32)>)>,
    alpha: usize,
    max_clusters: usize,
    c0_bits: u32,
    c1_bits: u32,
    map_bits: u32,
    base_cluster_id: usize,
) -> FamilyClusters {
    let c0_q16 = i128::from(c0_bits) << 16;
    let c1_q16 = i128::from(c1_bits) << 16;
    let map_q16 = i128::from(map_bits) << 16;

    let mut singletons = Vec::<(usize, u8, u32)>::new();
    let mut active = Vec::<SparseCtx>::with_capacity(sparse_in.len());

    for (id, entries) in sparse_in {
        if entries.is_empty() {
            continue;
        }
        if entries.len() == 1 {
            singletons.push((id, entries[0].0, entries[0].1));
            continue;
        }
        let total: u64 = entries.iter().map(|&(_, c)| u64::from(c)).sum();
        active.push(SparseCtx { id, total, entries });
    }

    if active.is_empty() {
        if singletons.is_empty() {
            return FamilyClusters {
                mapped: Vec::new(),
                clusters: Vec::new(),
                consts: Vec::new(),
                default: DefaultMapping::None,
            };
        }
        let sym0 = singletons[0].1;
        if singletons.iter().all(|&(_, s, _)| s == sym0) {
            return FamilyClusters {
                mapped: Vec::new(),
                clusters: Vec::new(),
                consts: Vec::new(),
                default: DefaultMapping::Const(sym0),
            };
        }
        // Multiple distinct singleton symbols with no multi-symbol context:
        // compare making the most common singleton symbol the default const
        // vs pooling rare singletons into one default cluster.
        let mut sym_ctx_counts = vec![0usize; alpha];
        for &(_, sym, _) in &singletons {
            sym_ctx_counts[usize::from(sym)] += 1;
        }
        let best_sym = sym_ctx_counts
            .iter()
            .enumerate()
            .max_by_key(|&(s, &c)| (c, usize::MAX - s))
            .map_or(sym0, |(s, _)| s as u8);
        let const_default_cost =
            i128::from((singletons.len() - sym_ctx_counts[usize::from(best_sym)]) as u64) * map_q16;

        let mut pooled = vec![0u32; alpha];
        let mut pooled_tot = 0u64;
        let mut pooled_nz = 0usize;
        for &(_, sym, cnt) in &singletons {
            if pooled[usize::from(sym)] == 0 {
                pooled_nz += 1;
            }
            pooled[usize::from(sym)] += cnt;
            pooled_tot += u64::from(cnt);
        }
        let mut pooled_h = xlog2x_q16(pooled_tot);
        for &c in &pooled {
            if c > 0 {
                pooled_h -= xlog2x_q16(u64::from(c));
            }
        }
        let pool_cost = c0_q16 + (pooled_nz as i128) * c1_q16 + pooled_h;
        if pool_cost < const_default_cost {
            while pooled.last() == Some(&0) {
                pooled.pop();
            }
            return FamilyClusters {
                mapped: Vec::new(),
                clusters: vec![pooled],
                consts: Vec::new(),
                default: DefaultMapping::Cluster(base_cluster_id as u16),
            };
        }
        let consts = singletons
            .into_iter()
            .filter(|&(_, s, _)| s != best_sym)
            .map(|(id, s, _)| (id, s))
            .collect();
        return FamilyClusters {
            mapped: Vec::new(),
            clusters: Vec::new(),
            consts,
            default: DefaultMapping::Const(best_sym),
        };
    }

    active.sort_unstable_by(|a, b| b.total.cmp(&a.total).then_with(|| a.id.cmp(&b.id)));

    let mut clusters: Vec<Cluster> = Vec::with_capacity(max_clusters.min(active.len()));
    let mut assign: Vec<usize> = Vec::with_capacity(active.len());

    for ctx in &active {
        let mut best_j = usize::MAX;
        let mut best_save = i128::MIN;
        let mut best_delta = i128::MAX;
        let ctx_nz = ctx.entries.len();

        for (j, cl) in clusters.iter().enumerate() {
            let (delta_q16, added_nz) = merge_delta_q16(ctx, cl);
            let shared_nz = ctx_nz - added_nz;
            let save = c0_q16 + c1_q16 * (shared_nz as i128) - delta_q16;
            if save > best_save || (save == best_save && delta_q16 < best_delta) {
                best_save = save;
                best_delta = delta_q16;
                best_j = j;
            }
        }

        if best_j != usize::MAX && (best_save > 0 || clusters.len() >= max_clusters) {
            let cl = &mut clusters[best_j];
            for &(sym, c) in &ctx.entries {
                if cl.counts[usize::from(sym)] == 0 {
                    cl.nz += 1;
                }
                cl.counts[usize::from(sym)] += c;
            }
            cl.total += ctx.total;
            assign.push(best_j);
        } else {
            let mut counts = vec![0u32; alpha];
            for &(sym, c) in &ctx.entries {
                counts[usize::from(sym)] = c;
            }
            let j = clusters.len();
            clusters.push(Cluster {
                counts,
                total: ctx.total,
                nz: ctx.entries.len(),
            });
            assign.push(j);
        }
    }

    let k_init = clusters.len();
    let mut alive = vec![true; k_init];
    let mut parent: Vec<usize> = (0..k_init).collect();
    if (2..=512).contains(&k_init) {
        loop {
            let mut best_pair = (0usize, 0usize);
            let mut best_save = 0i128;
            for i in 0..k_init {
                if !alive[i] {
                    continue;
                }
                for j in (i + 1)..k_init {
                    if !alive[j] {
                        continue;
                    }
                    let (delta, overlap) = cluster_pair_delta_q16(&clusters[i], &clusters[j]);
                    let save = c0_q16 + c1_q16 * (overlap as i128) - delta;
                    if save > best_save {
                        best_save = save;
                        best_pair = (i, j);
                    }
                }
            }
            if best_save <= 0 {
                break;
            }
            let (a, b) = best_pair;
            let b_counts = std::mem::take(&mut clusters[b].counts);
            let b_tot = clusters[b].total;
            let cl_a = &mut clusters[a];
            for (dst, src) in cl_a.counts.iter_mut().zip(b_counts) {
                if *dst == 0 && src > 0 {
                    cl_a.nz += 1;
                }
                *dst += src;
            }
            cl_a.total += b_tot;
            alive[b] = false;
            for p in &mut parent {
                if *p == b {
                    *p = a;
                }
            }
        }
    }

    // Resolve assignments through `parent` and count contexts per cluster.
    let mut ctx_counts = vec![0usize; k_init];
    for cl_idx in &mut assign {
        *cl_idx = parent[*cl_idx];
        ctx_counts[*cl_idx] += 1;
    }

    // Choose the per-family default cluster: maximizes omitted map entries,
    // tie-broken by total mass and cluster index.
    let def_idx = (0..k_init)
        .filter(|&i| alive[i])
        .max_by_key(|&i| (ctx_counts[i], clusters[i].total, usize::MAX - i))
        .unwrap_or(0);

    // Fold rare singletons into the default cluster whenever doing so is
    // cheaper than paying `map_bits` to list an explicit constant override.
    singletons.sort_unstable_by_key(|&(id, _, cnt)| (cnt, id));
    let mut consts = Vec::new();
    for (id, sym, cnt) in singletons {
        let (delta_q16, added_nz) = merge_singleton_delta_q16(sym, cnt, &clusters[def_idx]);
        if delta_q16 + (added_nz as i128) * c1_q16 < map_q16 {
            let def = &mut clusters[def_idx];
            if def.counts[usize::from(sym)] == 0 {
                def.nz += 1;
            }
            def.counts[usize::from(sym)] += cnt;
            def.total += u64::from(cnt);
        } else {
            consts.push((id, sym));
        }
    }

    // Merge whole non-default clusters into `def_idx` whenever the saved
    // cluster header + shared symbols + omitted `map_bits * ctx_count` beat JSD.
    loop {
        let mut best_j = usize::MAX;
        let mut best_save = 0i128;
        for j in 0..k_init {
            if !alive[j] || j == def_idx {
                continue;
            }
            let (delta, overlap) = cluster_pair_delta_q16(&clusters[def_idx], &clusters[j]);
            let save =
                c0_q16 + c1_q16 * (overlap as i128) + map_q16 * (ctx_counts[j] as i128) - delta;
            if save > best_save {
                best_save = save;
                best_j = j;
            }
        }
        if best_j == usize::MAX {
            break;
        }
        let b_counts = std::mem::take(&mut clusters[best_j].counts);
        let b_tot = clusters[best_j].total;
        let def = &mut clusters[def_idx];
        for (dst, src) in def.counts.iter_mut().zip(b_counts) {
            if *dst == 0 && src > 0 {
                def.nz += 1;
            }
            *dst += src;
        }
        def.total += b_tot;
        alive[best_j] = false;
        ctx_counts[def_idx] += ctx_counts[best_j];
        ctx_counts[best_j] = 0;
        for cl_idx in &mut assign {
            if *cl_idx == best_j {
                *cl_idx = def_idx;
            }
        }
    }

    // Absorb individual low-mass contexts into `def_idx` when saving `map_bits`
    // outweighs their cross-entropy penalty against the default distribution.
    for (idx, ctx) in active.iter().enumerate() {
        let j = assign[idx];
        if j == def_idx || ctx.total > 64 {
            continue;
        }
        let becomes_empty = ctx_counts[j] == 1;
        let Some(cost) = move_ctx_cost_q16(
            ctx,
            &clusters[j],
            &clusters[def_idx],
            c0_q16,
            c1_q16,
            becomes_empty,
        ) else {
            continue;
        };
        if cost < map_q16 {
            for &(sym, c) in &ctx.entries {
                let s = usize::from(sym);
                clusters[j].counts[s] -= c;
                if clusters[j].counts[s] == 0 {
                    clusters[j].nz -= 1;
                }
                if clusters[def_idx].counts[s] == 0 {
                    clusters[def_idx].nz += 1;
                }
                clusters[def_idx].counts[s] += c;
            }
            clusters[j].total -= ctx.total;
            clusters[def_idx].total += ctx.total;
            ctx_counts[j] -= 1;
            ctx_counts[def_idx] += 1;
            assign[idx] = def_idx;
            if becomes_empty {
                alive[j] = false;
            }
        }
    }

    let mut remap = vec![0usize; k_init];
    let mut out_clusters = Vec::new();
    for i in 0..k_init {
        if alive[i] {
            remap[i] = base_cluster_id + out_clusters.len();
            let mut c = std::mem::take(&mut clusters[i].counts);
            while c.last() == Some(&0) {
                c.pop();
            }
            out_clusters.push(c);
        }
    }

    // Omit every context assigned to `def_idx` from the sparse exception list!
    let mut mapped = Vec::new();
    for (ctx, &j) in active.iter().zip(&assign) {
        if j != def_idx {
            mapped.push((ctx.id, remap[j] as u16));
        }
    }

    FamilyClusters {
        mapped,
        clusters: out_clusters,
        consts,
        default: DefaultMapping::Cluster(remap[def_idx] as u16),
    }
}

pub(crate) fn finish_cluster_result(families: [FamilyClusters; 3]) -> ClusterResult {
    let mut all_clusters = Vec::new();
    let mut all_mapped = Vec::new();
    let mut all_consts = Vec::new();
    let mut raw_defaults = [DefaultMapping::None; 3];

    for (fi, fam) in families.into_iter().enumerate() {
        raw_defaults[fi] = fam.default;
        all_mapped.extend(fam.mapped);
        all_clusters.extend(fam.clusters);
        all_consts.extend(fam.consts);
    }

    let n_clusters = all_clusters.len() as u16;
    let mut default_clusters = [u16::MAX; 3];
    for (fi, def) in raw_defaults.into_iter().enumerate() {
        default_clusters[fi] = match def {
            DefaultMapping::None => u16::MAX,
            DefaultMapping::Cluster(cid) => cid,
            DefaultMapping::Const(sym) => n_clusters + u16::from(sym),
        };
    }

    let mut exceptions = Vec::with_capacity(all_mapped.len() + all_consts.len());
    exceptions.extend(all_mapped);
    for (id, sym) in all_consts {
        exceptions.push((id, n_clusters + u16::from(sym)));
    }
    exceptions.sort_unstable_by_key(|&(id, _)| id);

    ClusterResult {
        exceptions,
        default_clusters,
        cluster_counts: all_clusters,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log2_q16_matches_exact_powers_and_stays_monotone() {
        for p in 0..32u32 {
            assert_eq!(log2_q16(1u64 << p), u64::from(p) << 16);
        }
        let mut prev = 0u64;
        for x in 1..=2048u64 {
            let cur = log2_q16(x);
            assert!(cur >= prev, "log2_q16 regressed at x={x}");
            prev = cur;
        }
    }

    #[test]
    fn identical_distributions_merge_default_omits_map_and_heavy_singleton_stays_const() {
        let sparse = vec![
            (0usize, vec![(5u8, 400u32)]),
            (1, vec![(0, 100), (1, 300)]),
            (2, vec![(0, 200), (1, 600)]),
            (3, vec![(0, 5000), (1, 10)]),
            (4, vec![(1, 1)]), // 1-hit singleton should fold into default!
        ];
        let fam = cluster_histograms(sparse, 8, 16, 16, 10, 18, 0);
        // Heavy singleton ctx 0 (400 hits of sym 5) stays explicit const.
        // Rare 1-hit singleton ctx 4 (1 hit of sym 1) folds into default cluster!
        assert_eq!(fam.consts, vec![(0, 5)]);
        assert_eq!(fam.clusters.len(), 2);
        // Contexts 1 and 2 merged into the default cluster -> omitted from `mapped`!
        // Only ctx 3 (vastly different 5000:10 distribution) remains in `mapped`.
        assert_eq!(fam.mapped.len(), 1);
        assert_eq!(fam.mapped[0].0, 3);
        let res = finish_cluster_result([
            fam,
            FamilyClusters {
                mapped: Vec::new(),
                clusters: Vec::new(),
                consts: Vec::new(),
                default: DefaultMapping::None,
            },
            FamilyClusters {
                mapped: Vec::new(),
                clusters: Vec::new(),
                consts: Vec::new(),
                default: DefaultMapping::None,
            },
        ]);
        assert!(res.default_clusters[0] < 2);
        assert_eq!(res.default_clusters[1], u16::MAX);
        assert_eq!(res.default_clusters[2], u16::MAX);
        assert_eq!(res.exceptions.len(), 2); // ctx 0 (const) and ctx 3 (cluster)
    }
}
