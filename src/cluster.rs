//! Deterministic pure-integer MDL context clustering for static rANS tables.
//!
//! Merges sparse context histograms whose Jensen-Shannon divergence cost in
//! bits is smaller than the model-description savings of sharing a quantized
//! probability table, and extracts single-symbol contexts into zero-bit
//! constant mappings.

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
fn log2_q16(x: u64) -> u64 {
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
    (u64::from(e) << 16) + lo + (((hi - lo) * rem) >> 10)
}

#[inline]
fn xlog2x_q16(x: u64) -> i128 {
    if x <= 1 {
        0
    } else {
        i128::from(x) * i128::from(log2_q16(x))
    }
}

pub(crate) struct ClusterResult {
    pub(crate) ctx_map: Vec<u16>,
    pub(crate) cluster_counts: Vec<Vec<u32>>,
}

pub(crate) struct FamilyClusters {
    pub(crate) mapped: Vec<(usize, u16)>,
    pub(crate) clusters: Vec<Vec<u32>>,
    pub(crate) consts: Vec<(usize, u8)>,
}

struct SparseCtx {
    id: usize,
    total: u64,
    entries: Vec<(u8, u32)>,
}

struct Cluster {
    counts: Vec<u32>,
    total: u64,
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

/// Clusters sparse `(ctx_id, [(sym, count)])` histograms for one context family
/// using pure-integer MDL criteria (`c0_bits` fixed table cost + `c1_bits` per
/// shared non-zero symbol).
///
/// Returns `(mapped_contexts, cluster_histograms, single_symbol_consts)`.
pub(crate) fn cluster_histograms(
    sparse_in: Vec<(usize, Vec<(u8, u32)>)>,
    alpha: usize,
    max_clusters: usize,
    c0_bits: u32,
    c1_bits: u32,
    base_cluster_id: usize,
) -> FamilyClusters {
    let c0_q16 = i128::from(c0_bits) << 16;
    let c1_q16 = i128::from(c1_bits) << 16;
    let mut consts = Vec::<(usize, u8)>::new();
    let mut active = Vec::<SparseCtx>::with_capacity(sparse_in.len());

    for (id, entries) in sparse_in {
        if entries.is_empty() {
            continue;
        }
        if entries.len() == 1 {
            consts.push((id, entries[0].0));
            continue;
        }
        let total: u64 = entries.iter().map(|&(_, c)| u64::from(c)).sum();
        active.push(SparseCtx { id, total, entries });
    }

    active.sort_unstable_by(|a, b| b.total.cmp(&a.total).then_with(|| a.id.cmp(&b.id)));

    let mut clusters: Vec<Cluster> = Vec::with_capacity(max_clusters.min(active.len()));
    let mut assign: Vec<(usize, usize)> = Vec::with_capacity(active.len());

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
                cl.counts[usize::from(sym)] += c;
            }
            cl.total += ctx.total;
            assign.push((ctx.id, best_j));
        } else {
            let mut counts = vec![0u32; alpha];
            for &(sym, c) in &ctx.entries {
                counts[usize::from(sym)] = c;
            }
            let j = clusters.len();
            clusters.push(Cluster {
                counts,
                total: ctx.total,
            });
            assign.push((ctx.id, j));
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
    let mapped: Vec<(usize, u16)> = assign
        .into_iter()
        .map(|(ctx_id, old_j)| (ctx_id, remap[parent[old_j]] as u16))
        .collect();
    FamilyClusters {
        mapped,
        clusters: out_clusters,
        consts,
    }
}

pub(crate) fn finish_cluster_result(
    n_total_ctx: usize,
    all_mapped: Vec<(usize, u16)>,
    all_clusters: Vec<Vec<u32>>,
    all_consts: Vec<(usize, u8)>,
) -> ClusterResult {
    let n_clusters = all_clusters.len() as u16;
    let mut ctx_map = vec![u16::MAX; n_total_ctx];
    for (id, cl) in all_mapped {
        ctx_map[id] = cl;
    }
    for (id, sym) in all_consts {
        ctx_map[id] = n_clusters + u16::from(sym);
    }
    ClusterResult {
        ctx_map,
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
    fn identical_distributions_merge_and_singletons_become_const() {
        let sparse = vec![
            (0usize, vec![(5u8, 400u32)]),
            (1, vec![(0, 100), (1, 300)]),
            (2, vec![(0, 200), (1, 600)]),
            (3, vec![(0, 5000), (1, 10)]),
        ];
        let fam = cluster_histograms(sparse, 8, 16, 10, 5, 0);
        assert_eq!(fam.consts, vec![(0, 5)]);
        // Contexts 1 and 2 have identical ratios (1:3) and zero JSD -> must merge.
        // Context 3 has vastly different ratio (500:1) and high mass -> must stay separate.
        assert_eq!(fam.clusters.len(), 2);
        let res = finish_cluster_result(4, fam.mapped, fam.clusters, fam.consts);
        assert_eq!(res.ctx_map[0], 2 + 5);
        assert_eq!(res.ctx_map[1], res.ctx_map[2]);
        assert_ne!(res.ctx_map[1], res.ctx_map[3]);
    }
}
