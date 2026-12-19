//! Continental-scale 50%-memory compact `f32` graph and solver (`CompactGraph` + `CompactWorkspace`):
//! - **8 bytes per CSR arc** (`u64` SWAR-packed `(weight_bits_32 << 32) | dest_u32` vs. 16-byte `Edge`),
//!   doubling L2/L3 cache capacity and halving memory bandwidth.
//! - **4 bytes per vertex distance** (`f32`) with runtime-dispatched 256-bit `AVX-512` / `AVX2`
//!   (8-wide `u32 -> f32` write-out + `BMI1/BMI2` solver codegen) and 128-bit `SSE2` / `NEON`.
//! - **`Radix16F32`**: 64-bit packed `(key_u32 << 32) | v_u32` entries across 128 buckets tracked in
//!   just two 64-bit registers (`occ: [u64; 2]`), paired with sublinear/dense `Dial2` on exact-integer graphs.

use crate::error::BpathError;
use crate::graph::{CsrGraph, NO_NODE};
use crate::queue::{dial_ring_size_for, Dial2, K_SIMD128};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::queue::{K_AVX2, K_AVX512};
use crate::solver::{max_supported_tier, Executor, SolveResult};
use crate::workspace::GenStamp;
use alloc::{boxed::Box, vec, vec::Vec};

const MAX_EXACT_F32_INT: f32 = 16_777_216.0; // 2^24

#[inline(always)]
fn is_exact_int_f32(x: f32) -> bool {
    let a = f32::from_bits(x.to_bits() & 0x7FFF_FFFF);
    x.is_finite() && (a >= MAX_EXACT_F32_INT || ((a as u32) as f32 == a))
}

#[inline(always)]
fn canon_zero_f32(x: f32) -> f32 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

#[cold]
#[inline(never)]
fn push_grow_u64(v: &mut Vec<u64>, item: u64) {
    v.reserve(v.len().max(16));
    v.push(item);
}

#[inline(always)]
fn fast_push_u64(v: &mut Vec<u64>, item: u64) {
    let len = v.len();
    if len < v.capacity() {
        unsafe {
            v.as_mut_ptr().add(len).write(item);
            v.set_len(len + 1);
        }
    } else {
        push_grow_u64(v, item);
    }
}

struct Radix16F32 {
    last: u32,
    occ: [u64; 2],
    b0: Vec<u64>,
    buckets: Box<[Vec<u64>; 128]>,
}

impl Default for Radix16F32 {
    fn default() -> Self {
        let v: Vec<Vec<u64>> = (0..128).map(|_| Vec::new()).collect();
        let buckets: Box<[Vec<u64>; 128]> = match v.into_boxed_slice().try_into() {
            Ok(b) => b,
            Err(_) => unreachable!(),
        };
        Self {
            last: 0,
            occ: [0; 2],
            b0: Vec::new(),
            buckets,
        }
    }
}

impl Radix16F32 {
    fn clear(&mut self, init_last: u32) {
        self.b0.clear();
        for w in 0..2 {
            let mut m = self.occ[w];
            self.occ[w] = 0;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                self.buckets[(w << 6) | bit].clear();
            }
        }
        self.last = init_last;
    }

    #[inline(always)]
    fn push(&mut self, key: u32, v: u32) {
        debug_assert!(key >= self.last);
        let packed = ((key as u64) << 32) | (v as u64);
        if key == self.last {
            fast_push_u64(&mut self.b0, packed);
            return;
        }
        let bsr = 31 - (key ^ self.last).leading_zeros();
        let lvl = ((bsr >> 2) as usize) & 7;
        let dig = ((key >> (lvl << 2)) & 0xF) as usize;
        let bidx = (lvl << 4) | dig;
        unsafe {
            *self.occ.get_unchecked_mut(bidx >> 6) |= 1u64 << (bidx & 63);
            fast_push_u64(self.buckets.get_unchecked_mut(bidx), packed);
        }
    }

    #[inline(always)]
    fn pop_next_bucket_idx(&mut self) -> Option<usize> {
        if self.occ[0] != 0 {
            let b = self.occ[0].trailing_zeros() as usize;
            self.occ[0] &= self.occ[0] - 1;
            return Some(b);
        }
        if self.occ[1] != 0 {
            let b = self.occ[1].trailing_zeros() as usize;
            self.occ[1] &= self.occ[1] - 1;
            return Some(64 | b);
        }
        None
    }

    #[inline(always)]
    fn pop_live(&mut self, mut cur_key_of: impl FnMut(u32) -> u32) -> Option<(u32, u32)> {
        while let Some(e) = self.b0.pop() {
            let ek = (e >> 32) as u32;
            let ev = e as u32;
            if ek == cur_key_of(ev) {
                return Some((ek, ev));
            }
        }
        while let Some(bidx) = self.pop_next_bucket_idx() {
            let len = unsafe { self.buckets.get_unchecked(bidx).len() };
            if len == 0 {
                continue;
            }
            if len == 1 {
                let e = unsafe {
                    self.buckets
                        .get_unchecked_mut(bidx)
                        .pop()
                        .unwrap_unchecked()
                };
                let ek = (e >> 32) as u32;
                let ev = e as u32;
                if ek == cur_key_of(ev) {
                    self.last = ek;
                    return Some((ek, ev));
                }
                continue;
            }
            let (min_k, max_k, min_idx, live) = unsafe {
                let bk = self.buckets.get_unchecked_mut(bidx);
                let ptr = bk.as_mut_ptr();
                let mut min_k = u32::MAX;
                let mut max_k = 0u32;
                let mut min_idx = 0usize;
                let mut live = 0usize;
                let mut i = 0usize;
                while i + 2 <= len {
                    let e0 = *ptr.add(i);
                    let e1 = *ptr.add(i + 1);
                    let k0 = (e0 >> 32) as u32;
                    let k1 = (e1 >> 32) as u32;
                    if k0 == cur_key_of(e0 as u32) {
                        *ptr.add(live) = e0;
                        if k0 < min_k {
                            min_k = k0;
                            min_idx = live;
                        }
                        if k0 > max_k {
                            max_k = k0;
                        }
                        live += 1;
                    }
                    if k1 == cur_key_of(e1 as u32) {
                        *ptr.add(live) = e1;
                        if k1 < min_k {
                            min_k = k1;
                            min_idx = live;
                        }
                        if k1 > max_k {
                            max_k = k1;
                        }
                        live += 1;
                    }
                    i += 2;
                }
                while i < len {
                    let e = *ptr.add(i);
                    let ek = (e >> 32) as u32;
                    if ek == cur_key_of(e as u32) {
                        *ptr.add(live) = e;
                        if ek < min_k {
                            min_k = ek;
                            min_idx = live;
                        }
                        if ek > max_k {
                            max_k = ek;
                        }
                        live += 1;
                    }
                    i += 1;
                }
                bk.set_len(0);
                (min_k, max_k, min_idx, live)
            };
            if live == 0 {
                continue;
            }
            self.last = min_k;
            let chosen_v =
                unsafe { *self.buckets.get_unchecked(bidx).as_ptr().add(min_idx) as u32 };
            if live > 1 {
                let rem = live - 1;
                unsafe {
                    let ptr = self.buckets.get_unchecked_mut(bidx).as_mut_ptr();
                    *ptr.add(min_idx) = *ptr.add(rem);
                    if min_k == max_k {
                        let slice = core::slice::from_raw_parts(ptr, rem);
                        self.b0.extend_from_slice(slice);
                    } else {
                        for j in 0..rem {
                            let e = *ptr.add(j);
                            let ek = (e >> 32) as u32;
                            if ek == min_k {
                                fast_push_u64(&mut self.b0, e);
                            } else {
                                let bsr = 31 - (ek ^ min_k).leading_zeros();
                                let lvl = ((bsr >> 2) as usize) & 7;
                                let dig = ((ek >> (lvl << 2)) & 0xF) as usize;
                                let nb = (lvl << 4) | dig;
                                *self.occ.get_unchecked_mut(nb >> 6) |= 1u64 << (nb & 63);
                                fast_push_u64(self.buckets.get_unchecked_mut(nb), e);
                            }
                        }
                    }
                }
            }
            return Some((min_k, chosen_v));
        }
        None
    }
}

/// Settled vertex record emitted by [`driving_distance_compact`] and [`voronoi_compact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactSettledEntry {
    pub v: u32,
    pub pr: u32,
    pub root: u32,
    pub d: f32,
}

/// 8-byte-per-arc SWAR-packed `f32` Compressed Sparse Row graph (`50%` less arc RAM than [`CsrGraph`]).
#[derive(Debug, Clone)]
pub struct CompactGraph {
    n: u32,
    offset: Vec<u32>,
    arcs: Vec<u64>,
    max_w: f32,
    all_int: bool,
    int_packed: bool,
    dial_ring_ok: bool,
    dial_ring_size: usize,
}

impl CompactGraph {
    fn build_from_parts(
        n: u32,
        offset: Vec<u32>,
        raw_vw: Vec<(u32, f32)>,
    ) -> Result<Self, BpathError> {
        let mut max_w = 0.0_f32;
        let mut all_int = true;
        for &(v, w) in &raw_vw {
            if v >= n {
                return Err(BpathError::VertexOutOfBounds);
            }
            if !w.is_finite() || w < 0.0 {
                return Err(BpathError::InvalidWeight);
            }
            if w > max_w {
                max_w = w;
            }
            if all_int && !is_exact_int_f32(w) {
                all_int = false;
            }
        }
        let int_packed = all_int && max_w <= MAX_EXACT_F32_INT;
        let arcs: Vec<u64> = if int_packed {
            raw_vw
                .into_iter()
                .map(|(v, w)| ((w as u32 as u64) << 32) | (v as u64))
                .collect()
        } else {
            raw_vw
                .into_iter()
                .map(|(v, w)| ((canon_zero_f32(w).to_bits() as u64) << 32) | (v as u64))
                .collect()
        };

        let (dial_ring_ok, dial_ring_size) = if int_packed {
            match dial_ring_size_for(max_w as f64, 1) {
                Some(rs) => (true, rs),
                None => (false, 0),
            }
        } else {
            (false, 0)
        };

        Ok(Self {
            n,
            offset,
            arcs,
            max_w,
            all_int,
            int_packed,
            dial_ring_ok,
            dial_ring_size,
        })
    }

    /// Build a [`CompactGraph`] from directed `(u, v, weight_f32)` arcs.
    pub fn from_directed<I: IntoIterator<Item = (u32, u32, f32)>>(
        n: u32,
        arcs: I,
    ) -> Result<Self, BpathError> {
        if n == u32::MAX {
            return Err(BpathError::VertexOutOfBounds);
        }
        let iter = arcs.into_iter();
        let mut raw = Vec::with_capacity(iter.size_hint().0);
        let mut deg = vec![0u32; n as usize];
        for (u, v, w) in iter {
            if u >= n || v >= n {
                return Err(BpathError::VertexOutOfBounds);
            }
            if !w.is_finite() || w < 0.0 {
                return Err(BpathError::InvalidWeight);
            }
            deg[u as usize] = deg[u as usize]
                .checked_add(1)
                .ok_or(BpathError::VertexOutOfBounds)?;
            raw.push((u, v, w));
        }
        if raw.len() >= u32::MAX as usize {
            return Err(BpathError::VertexOutOfBounds);
        }
        let mut offset = Vec::with_capacity(n as usize + 1);
        offset.push(0);
        let mut acc = 0u32;
        for d in deg {
            acc = acc.checked_add(d).ok_or(BpathError::VertexOutOfBounds)?;
            offset.push(acc);
        }
        let mut ordered = vec![(0u32, 0.0_f32); raw.len()];
        let mut cursor = offset[..n as usize].to_vec();
        for (u, v, w) in raw {
            let pos = cursor[u as usize] as usize;
            cursor[u as usize] += 1;
            ordered[pos] = (v, w);
        }
        Self::build_from_parts(n, offset, ordered)
    }

    /// Build a [`CompactGraph`] from undirected `(u, v, weight_f32)` edges.
    pub fn from_undirected<I: IntoIterator<Item = (u32, u32, f32)>>(
        n: u32,
        edges: I,
    ) -> Result<Self, BpathError> {
        Self::from_directed(
            n,
            edges
                .into_iter()
                .flat_map(|(u, v, w)| [(u, v, w), (v, u, w)]),
        )
    }

    /// Convert an existing [`CsrGraph`] (`f64` weights) into an 8-byte/arc [`CompactGraph`] (`f32` weights).
    pub fn from_csr(g: &CsrGraph) -> Result<Self, BpathError> {
        let mut raw_vw = Vec::with_capacity(g.edges.len());
        for &e in &g.edges {
            let wf = e.w as f32;
            if !wf.is_finite() || wf < 0.0 {
                return Err(BpathError::InvalidWeight);
            }
            raw_vw.push((e.v, wf));
        }
        Self::build_from_parts(g.n, g.offset.clone(), raw_vw)
    }

    #[must_use]
    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.n
    }

    #[must_use]
    #[inline]
    pub fn num_arcs(&self) -> usize {
        self.arcs.len()
    }

    #[must_use]
    #[inline]
    pub fn offsets(&self) -> &[u32] {
        &self.offset
    }

    #[must_use]
    #[inline]
    pub fn packed_arcs(&self) -> &[u64] {
        &self.arcs
    }

    #[must_use]
    #[inline]
    pub fn arc_range(&self, u: u32) -> core::ops::Range<usize> {
        (self.offset[u as usize] as usize)..(self.offset[u as usize + 1] as usize)
    }

    /// Decode `(dest_vertex, weight_f32)` for CSR arc `arc_idx`.
    #[must_use]
    #[inline]
    pub fn arc(&self, arc_idx: usize) -> (u32, f32) {
        let p = self.arcs[arc_idx];
        let v = p as u32;
        let hi = (p >> 32) as u32;
        let w = if self.int_packed {
            hi as f32
        } else {
            f32::from_bits(hi)
        };
        (v, w)
    }

    #[must_use]
    #[inline]
    pub fn max_weight(&self) -> f32 {
        self.max_w
    }

    #[must_use]
    #[inline]
    pub fn all_integer_weights(&self) -> bool {
        self.all_int
    }

    /// Total heap bytes occupied by `offset` (`4 * (n + 1)`) and `arcs` (`8 * m`).
    #[must_use]
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.offset.len() * core::mem::size_of::<u32>()
            + self.arcs.len() * core::mem::size_of::<u64>()
    }
}

#[derive(Default)]
struct SparseBuffersF32 {
    gen: u32,
    int_mode: bool,
    single_root: Option<u32>,
    stamp: Vec<u32>,
    d_bits: Vec<u32>,
    pr: Vec<u32>,
    root: Vec<u32>,
}

impl SparseBuffersF32 {
    fn clear_for_cap(&mut self) {
        self.gen = 0;
        self.int_mode = false;
        self.single_root = None;
        self.stamp.clear();
        self.d_bits.clear();
        self.pr.clear();
        self.root.clear();
    }

    fn next_gen(&mut self, n: usize, int_mode: bool, single_root: Option<u32>) -> u32 {
        if self.stamp.len() < n {
            self.stamp.fill(0);
            self.stamp.resize(n, 0);
            self.d_bits.resize(n, u32::MAX);
            self.pr.resize(n, NO_NODE);
            self.gen = 0;
        }
        if single_root.is_none() && self.root.len() < n {
            self.root.resize(n, NO_NODE);
        }
        self.int_mode = int_mode;
        self.single_root = single_root;
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.stamp.fill(0);
            self.gen = 1;
        }
        self.gen
    }
}

/// Reusable compact `f32` workspace (`Radix16F32`, `Dial2`, and 4-byte `f32` sparse generation buffers).
#[derive(Default)]
pub struct CompactWorkspace {
    cap_n: usize,
    seed: GenStamp,
    sp: SparseBuffersF32,
    dist_u32: Vec<u32>,
    dial2: Dial2,
    radix16: Radix16F32,
}

impl CompactWorkspace {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_capacity(num_nodes: usize) -> Self {
        let mut ws = Self::default();
        ws.ensure_capacity(num_nodes);
        ws
    }

    #[inline]
    fn ensure_capacity(&mut self, n: usize) {
        if n > self.cap_n {
            self.cap_n = n;
            self.seed = GenStamp::default();
            self.sp.clear_for_cap();
        }
    }

    /// Return `(dist_f32, predecessor, root)` for vertex `v` from the latest
    /// [`shortest_path_compact`], [`driving_distance_compact`], or [`voronoi_compact`] query, if reached.
    #[must_use]
    #[inline]
    pub fn sparse_node(&self, v: u32) -> Option<(f32, u32, u32)> {
        let vi = v as usize;
        let st = *self.sp.stamp.get(vi)?;
        (self.sp.gen != 0 && st == self.sp.gen).then(|| unsafe {
            let raw = *self.sp.d_bits.get_unchecked(vi);
            let dist = if self.sp.int_mode {
                raw as f32
            } else {
                f32::from_bits(raw)
            };
            let rt = match self.sp.single_root {
                Some(r) => r,
                None => *self.sp.root.get_unchecked(vi),
            };
            (dist, *self.sp.pr.get_unchecked(vi), rt)
        })
    }
}

fn validate_compact_seeds(
    ws: &mut CompactWorkspace,
    n: u32,
    seeds: &[u32],
) -> Result<(), BpathError> {
    if seeds.is_empty() {
        return Err(BpathError::NoSeeds);
    }
    let nu = n as usize;
    ws.ensure_capacity(nu);
    if seeds.len() == 1 {
        if seeds[0] >= n {
            return Err(BpathError::BadSource(seeds[0]));
        }
    } else {
        let seed_gen = ws.seed.next(nu);
        for &s in seeds {
            if s >= n {
                return Err(BpathError::BadSource(s));
            }
            let si = s as usize;
            if ws.seed.stamp[si] == seed_gen {
                return Err(BpathError::DuplicateSeed(s));
            }
            ws.seed.stamp[si] = seed_gen;
        }
    }
    Ok(())
}

/// Multi-source shortest-path solver over an 8-byte/arc [`CompactGraph`] (`f32` distances) with
/// runtime SIMD auto-detection (`AVX-512` / `AVX2` -> `SSE2` / `NEON` -> `SWAR`).
pub fn solve_compact(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    dist_out: &mut [f32],
    mut pr_out: Option<&mut [u32]>,
) -> Result<SolveResult, BpathError> {
    let n = g.num_nodes();
    let nu = n as usize;
    if dist_out.len() < nu {
        return Err(BpathError::VertexOutOfBounds);
    }
    if let Some(ref pr) = pr_out {
        if pr.len() < nu {
            return Err(BpathError::VertexOutOfBounds);
        }
    }
    validate_compact_seeds(ws, n, seeds)?;

    if let Some(ref mut pr) = pr_out {
        pr[..nu].fill(NO_NODE);
    }

    let _tier = max_supported_tier();

    if g.int_packed
        && g.dial_ring_ok
        && (nu as u64).saturating_mul(g.max_w as u64) < (i32::MAX as u64)
    {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if _tier == K_AVX512 {
            // SAFETY: CPUID + OSXSAVE verified AVX-512 (F+CD+DQ+VL) + AVX2 + BMI1/BMI2 support.
            return Ok(unsafe { solve_compact_dial_int_avx512(ws, g, seeds, dist_out, pr_out) });
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if _tier == K_AVX2 {
            // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
            return Ok(unsafe { solve_compact_dial_int_avx2(ws, g, seeds, dist_out, pr_out) });
        }
        return Ok(solve_compact_dial_int_base(ws, g, seeds, dist_out, pr_out));
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if _tier == K_AVX512 {
        // SAFETY: CPUID + OSXSAVE verified AVX-512 (F+CD+DQ+VL) + AVX2 + BMI1/BMI2 support.
        return Ok(unsafe { solve_compact_radix16_avx512(ws, g, seeds, dist_out, pr_out) });
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if _tier == K_AVX2 {
        // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
        return Ok(unsafe { solve_compact_radix16_avx2(ws, g, seeds, dist_out, pr_out) });
    }
    Ok(solve_compact_radix16_base(ws, g, seeds, dist_out, pr_out))
}

/// Convenience single-source `f32` wrapper around [`solve_compact`].
#[inline]
pub fn sssp_compact(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    source: u32,
    dist_out: &mut [f32],
    pr_out: Option<&mut [u32]>,
) -> Result<SolveResult, BpathError> {
    solve_compact(ws, g, core::slice::from_ref(&source), dist_out, pr_out)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512vl,avx2,bmi1,bmi2")]
unsafe fn solve_compact_dial_int_avx512(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    dist_out: &mut [f32],
    pr_out: Option<&mut [u32]>,
) -> SolveResult {
    let res = if pr_out.is_some() {
        solve_compact_dial_int_core::<K_AVX512, true>(ws, g, seeds, pr_out)
    } else {
        solve_compact_dial_int_core::<K_AVX512, false>(ws, g, seeds, None)
    };
    let nu = g.n as usize;
    unsafe {
        use core::arch::x86_64::*;
        let unreach = _mm256_set1_epi32(-1);
        let inf = _mm256_set1_ps(f32::INFINITY);
        let sp = ws.dist_u32.as_ptr();
        let dp = dist_out.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= nu {
            let v = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let reach_mask = _mm256_cmpneq_epi32_mask(v, unreach);
            let out = _mm256_mask_cvtepi32_ps(inf, reach_mask, v);
            _mm256_storeu_ps(dp.add(i), out);
            i += 8;
        }
        while i < nu {
            let d = *sp.add(i);
            *dp.add(i) = if d == u32::MAX {
                f32::INFINITY
            } else {
                d as f32
            };
            i += 1;
        }
    }
    res
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn solve_compact_dial_int_avx2(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    dist_out: &mut [f32],
    pr_out: Option<&mut [u32]>,
) -> SolveResult {
    let res = if pr_out.is_some() {
        solve_compact_dial_int_core::<K_AVX2, true>(ws, g, seeds, pr_out)
    } else {
        solve_compact_dial_int_core::<K_AVX2, false>(ws, g, seeds, None)
    };
    let nu = g.n as usize;
    unsafe {
        use core::arch::x86_64::*;
        let unreach = _mm256_set1_epi32(-1);
        let inf = _mm256_set1_ps(f32::INFINITY);
        let sp = ws.dist_u32.as_ptr();
        let dp = dist_out.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= nu {
            let v = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let eq = _mm256_cmpeq_epi32(v, unreach);
            let cvt = _mm256_cvtepi32_ps(v);
            let out = _mm256_blendv_ps(cvt, inf, _mm256_castsi256_ps(eq));
            _mm256_storeu_ps(dp.add(i), out);
            i += 8;
        }
        while i < nu {
            let d = *sp.add(i);
            *dp.add(i) = if d == u32::MAX {
                f32::INFINITY
            } else {
                d as f32
            };
            i += 1;
        }
    }
    res
}

fn solve_compact_dial_int_base(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    dist_out: &mut [f32],
    pr_out: Option<&mut [u32]>,
) -> SolveResult {
    let res = if pr_out.is_some() {
        solve_compact_dial_int_core::<K_SIMD128, true>(ws, g, seeds, pr_out)
    } else {
        solve_compact_dial_int_core::<K_SIMD128, false>(ws, g, seeds, None)
    };
    let nu = g.n as usize;
    write_u32_to_f32_simd128(&ws.dist_u32[..nu], &mut dist_out[..nu]);
    res
}

#[inline(always)]
fn solve_compact_dial_int_core<const K: u8, const HAS_PR: bool>(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    mut pr_out: Option<&mut [u32]>,
) -> SolveResult {
    const UNREACH: u32 = u32::MAX;
    let nu = g.n as usize;
    let CompactWorkspace {
        dist_u32, dial2, ..
    } = ws;
    if dist_u32.len() < nu {
        dist_u32.resize(nu, UNREACH);
    }
    let dist = &mut dist_u32[..nu];
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if K == K_AVX2 || K == K_AVX512 {
        unsafe {
            use core::arch::x86_64::*;
            let v_ff = _mm256_set1_epi32(-1);
            let p = dist.as_mut_ptr();
            let mut i = 0usize;
            while i + 8 <= nu {
                _mm256_storeu_si256(p.add(i) as *mut __m256i, v_ff);
                i += 8;
            }
            while i < nu {
                *p.add(i) = UNREACH;
                i += 1;
            }
        }
    } else {
        dist.fill(UNREACH);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    dist.fill(UNREACH);

    dial2.prepare(g.dial_ring_size, nu.clamp(4096, 1 << 18));
    dial2.cur_q = 0;
    for &s in seeds {
        dist[s as usize] = 0;
        dial2.push_unchecked(s, 0);
    }

    let ring_mask = dial2.ring_mask();
    let mut settled_count = 0u32;
    let mut cur_q = 0u64;

    loop {
        let slot = (cur_q as usize) & ring_mask;
        let du = cur_q as u32;
        while let Some(u) = dial2.pop_slot(slot) {
            let ui = u as usize;
            unsafe {
                if *dist.get_unchecked(ui) != du {
                    continue;
                }
                settled_count += 1;

                let mut ei = *g.offset.get_unchecked(ui) as usize;
                let e_end = *g.offset.get_unchecked(ui + 1) as usize;
                macro_rules! relax_int {
                    ($arc:expr) => {{
                        let a = $arc;
                        let (v, nd) = (a as u32, du + ((a >> 32) as u32));
                        if nd < *dist.get_unchecked(v as usize) {
                            *dist.get_unchecked_mut(v as usize) = nd;
                            if HAS_PR {
                                if let Some(pr) = &mut pr_out {
                                    *pr.get_unchecked_mut(v as usize) = u;
                                }
                            }
                            dial2.push_unchecked(v, nd as u64);
                        }
                    }};
                }
                while ei + 4 <= e_end {
                    let a0 = *g.arcs.get_unchecked(ei);
                    let a1 = *g.arcs.get_unchecked(ei + 1);
                    let a2 = *g.arcs.get_unchecked(ei + 2);
                    let a3 = *g.arcs.get_unchecked(ei + 3);
                    relax_int!(a0);
                    relax_int!(a1);
                    relax_int!(a2);
                    relax_int!(a3);
                    ei += 4;
                }
                while ei < e_end {
                    relax_int!(*g.arcs.get_unchecked(ei));
                    ei += 1;
                }
            }
        }
        dial2.clear_slot_occ(slot);
        match dial2.next_occupied_q::<K>(slot) {
            Some(nq) => {
                cur_q = nq;
                dial2.cur_q = nq;
            }
            None => break,
        }
    }

    SolveResult {
        settled_count,
        boundary: cur_q as f64,
        executor_used: Executor::Dial2,
        early_stopped: false,
    }
}

fn write_u32_to_f32_simd128(src: &[u32], dst: &mut [f32]) {
    let n = src.len();
    let mut i = 0usize;
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        unsafe {
            let unreach = _mm_set1_epi32(-1);
            let inf = _mm_set1_ps(f32::INFINITY);
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            while i + 4 <= n {
                let v = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let eq = _mm_cmpeq_epi32(v, unreach);
                let cvt = _mm_cvtepi32_ps(v);
                let eq_ps = _mm_castsi128_ps(eq);
                let out = _mm_or_ps(_mm_andnot_ps(eq_ps, cvt), _mm_and_ps(eq_ps, inf));
                _mm_storeu_ps(dp.add(i), out);
                i += 4;
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        unsafe {
            let unreach = vdupq_n_u32(u32::MAX);
            let inf = vdupq_n_f32(f32::INFINITY);
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            while i + 4 <= n {
                let v = vld1q_u32(sp.add(i));
                let eq = vceqq_u32(v, unreach);
                let cvt = vcvtq_f32_u32(v);
                let out = vbslq_f32(eq, inf, cvt);
                vst1q_f32(dp.add(i), out);
                i += 4;
            }
        }
    }
    while i < n {
        let d = src[i];
        dst[i] = if d == u32::MAX {
            f32::INFINITY
        } else {
            d as f32
        };
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512vl,avx2,bmi1,bmi2")]
unsafe fn solve_compact_radix16_avx512(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    dist_out: &mut [f32],
    pr_out: Option<&mut [u32]>,
) -> SolveResult {
    if pr_out.is_some() {
        solve_compact_radix16_core::<true>(ws, g, seeds, dist_out, pr_out)
    } else {
        solve_compact_radix16_core::<false>(ws, g, seeds, dist_out, None)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn solve_compact_radix16_avx2(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    dist_out: &mut [f32],
    pr_out: Option<&mut [u32]>,
) -> SolveResult {
    if pr_out.is_some() {
        solve_compact_radix16_core::<true>(ws, g, seeds, dist_out, pr_out)
    } else {
        solve_compact_radix16_core::<false>(ws, g, seeds, dist_out, None)
    }
}

fn solve_compact_radix16_base(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    dist_out: &mut [f32],
    pr_out: Option<&mut [u32]>,
) -> SolveResult {
    if pr_out.is_some() {
        solve_compact_radix16_core::<true>(ws, g, seeds, dist_out, pr_out)
    } else {
        solve_compact_radix16_core::<false>(ws, g, seeds, dist_out, None)
    }
}

#[inline(always)]
fn solve_compact_radix16_core<const HAS_PR: bool>(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    dist_out: &mut [f32],
    mut pr_out: Option<&mut [u32]>,
) -> SolveResult {
    let nu = g.n as usize;
    let dist = &mut dist_out[..nu];
    dist.fill(f32::INFINITY);
    let radix16 = &mut ws.radix16;
    radix16.clear(0);
    for &s in seeds {
        dist[s as usize] = 0.0;
        radix16.push(0, s);
    }

    let int_packed = g.int_packed;
    let mut settled_count = 0u32;
    let mut boundary = 0.0_f64;

    while let Some((cur_k, u)) =
        radix16.pop_live(|v| unsafe { (*dist.get_unchecked(v as usize)).to_bits() })
    {
        let ui = u as usize;
        settled_count += 1;
        let du = f32::from_bits(cur_k);
        boundary = du as f64;

        unsafe {
            let mut ei = *g.offset.get_unchecked(ui) as usize;
            let e_end = *g.offset.get_unchecked(ui + 1) as usize;
            if !int_packed {
                macro_rules! relax_f32 {
                    ($arc:expr) => {{
                        let a = $arc;
                        let (v, nd) = (a as u32, du + f32::from_bits((a >> 32) as u32));
                        if nd < *dist.get_unchecked(v as usize) {
                            *dist.get_unchecked_mut(v as usize) = nd;
                            if HAS_PR {
                                if let Some(pr) = &mut pr_out {
                                    *pr.get_unchecked_mut(v as usize) = u;
                                }
                            }
                            radix16.push(nd.to_bits().max(cur_k), v);
                        }
                    }};
                }
                while ei + 4 <= e_end {
                    let a0 = *g.arcs.get_unchecked(ei);
                    let a1 = *g.arcs.get_unchecked(ei + 1);
                    let a2 = *g.arcs.get_unchecked(ei + 2);
                    let a3 = *g.arcs.get_unchecked(ei + 3);
                    relax_f32!(a0);
                    relax_f32!(a1);
                    relax_f32!(a2);
                    relax_f32!(a3);
                    ei += 4;
                }
            }
            while ei < e_end {
                let a = *g.arcs.get_unchecked(ei);
                let v = a as u32;
                let hi = (a >> 32) as u32;
                let w = if int_packed {
                    hi as f32
                } else {
                    f32::from_bits(hi)
                };
                let nd = du + w;
                if nd < *dist.get_unchecked(v as usize) {
                    *dist.get_unchecked_mut(v as usize) = nd;
                    if HAS_PR {
                        if let Some(pr) = &mut pr_out {
                            *pr.get_unchecked_mut(v as usize) = u;
                        }
                    }
                    radix16.push(nd.to_bits().max(cur_k), v);
                }
                ei += 1;
            }
        }
    }

    SolveResult {
        settled_count,
        boundary,
        executor_used: Executor::Radix16,
        early_stopped: false,
    }
}

/// Sublinear `O(|V_B| + |E_B|)` generation-stamped bounded multi-source driving-distance /
/// isochrone solver over an 8-byte/arc [`CompactGraph`] (`f32` distances) with runtime SIMD dispatch.
pub fn driving_distance_compact(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    budget: f32,
    out: &mut Vec<CompactSettledEntry>,
) -> Result<SolveResult, BpathError> {
    out.clear();
    if budget.is_nan() {
        return Err(BpathError::BadBudget);
    }
    let n = g.num_nodes();
    let nu = n as usize;
    validate_compact_seeds(ws, n, seeds)?;

    let use_dial = g.int_packed
        && g.dial_ring_ok
        && (!budget.is_finite() || budget <= MAX_EXACT_F32_INT)
        && (nu as u64).saturating_mul(g.max_w as u64) < (i32::MAX as u64);

    if budget < 0.0 {
        let _ = ws.sp.next_gen(nu, use_dial, None);
        return Ok(SolveResult {
            settled_count: 0,
            boundary: budget as f64,
            executor_used: if use_dial {
                Executor::Dial2
            } else {
                Executor::Radix16
            },
            early_stopped: false,
        });
    }

    let _tier = max_supported_tier();

    if use_dial {
        let budget_u32 = if budget.is_finite() {
            budget as u32
        } else {
            u32::MAX
        };
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if _tier == K_AVX512 || _tier == K_AVX2 {
            // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
            return Ok(unsafe { dd_compact_dial_avx2(ws, g, seeds, budget, budget_u32, out) });
        }
        return Ok(if seeds.len() == 1 {
            dd_compact_dial_core::<K_SIMD128, false>(ws, g, seeds, budget, budget_u32, out)
        } else {
            dd_compact_dial_core::<K_SIMD128, true>(ws, g, seeds, budget, budget_u32, out)
        });
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if _tier == K_AVX512 || _tier == K_AVX2 {
        // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
        return Ok(unsafe { dd_compact_radix16_avx2(ws, g, seeds, budget, out) });
    }
    Ok(if seeds.len() == 1 {
        dd_compact_radix16_core::<false>(ws, g, seeds, budget, out)
    } else {
        dd_compact_radix16_core::<true>(ws, g, seeds, budget, out)
    })
}

/// Sublinear `O(|V_B| + |E_B|)` multi-source network Voronoi partition over an 8-byte/arc
/// [`CompactGraph`] (`f32` distances).
#[inline]
pub fn voronoi_compact(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    max_cost: f32,
    out: &mut Vec<CompactSettledEntry>,
) -> Result<SolveResult, BpathError> {
    driving_distance_compact(ws, g, seeds, max_cost, out)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn dd_compact_dial_avx2(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    budget: f32,
    budget_u32: u32,
    out: &mut Vec<CompactSettledEntry>,
) -> SolveResult {
    if seeds.len() == 1 {
        dd_compact_dial_core::<K_AVX2, false>(ws, g, seeds, budget, budget_u32, out)
    } else {
        dd_compact_dial_core::<K_AVX2, true>(ws, g, seeds, budget, budget_u32, out)
    }
}

#[inline(always)]
fn dd_compact_dial_core<const K: u8, const MULTI: bool>(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    budget: f32,
    budget_u32: u32,
    out: &mut Vec<CompactSettledEntry>,
) -> SolveResult {
    let nu = g.n as usize;
    let single_root = (!MULTI).then_some(seeds[0]);
    let CompactWorkspace { sp, dial2, .. } = ws;
    let sp_gen = sp.next_gen(nu, true, single_root);
    dial2.prepare(g.dial_ring_size, 4096);
    dial2.cur_q = 0;

    for &s in seeds {
        let si = s as usize;
        sp.stamp[si] = sp_gen;
        sp.d_bits[si] = 0;
        sp.pr[si] = NO_NODE;
        if MULTI {
            sp.root[si] = s;
        }
        dial2.push_unchecked(s, 0);
    }

    let seed0 = seeds[0];
    let mask = dial2.ring_mask();
    let mut cur_q = 0u64;
    let mut settled_count = 0u32;

    loop {
        let slot = (cur_q as usize) & mask;
        let du = cur_q as u32;
        while let Some(u) = dial2.pop_slot(slot) {
            let ui = u as usize;
            unsafe {
                if *sp.d_bits.get_unchecked(ui) != du {
                    continue;
                }
                let u_root = if MULTI {
                    *sp.root.get_unchecked(ui)
                } else {
                    seed0
                };
                out.push(CompactSettledEntry {
                    v: u,
                    pr: *sp.pr.get_unchecked(ui),
                    root: u_root,
                    d: du as f32,
                });
                settled_count += 1;

                let mut ei = *g.offset.get_unchecked(ui) as usize;
                let e_end = *g.offset.get_unchecked(ui + 1) as usize;
                while ei < e_end {
                    let a = *g.arcs.get_unchecked(ei);
                    let (v, nd) = (a as u32, du + ((a >> 32) as u32));
                    if nd <= budget_u32 {
                        let vi = v as usize;
                        if *sp.stamp.get_unchecked(vi) != sp_gen
                            || nd < *sp.d_bits.get_unchecked(vi)
                        {
                            *sp.stamp.get_unchecked_mut(vi) = sp_gen;
                            *sp.d_bits.get_unchecked_mut(vi) = nd;
                            *sp.pr.get_unchecked_mut(vi) = u;
                            if MULTI {
                                *sp.root.get_unchecked_mut(vi) = u_root;
                            }
                            dial2.push_unchecked(v, nd as u64);
                        }
                    }
                    ei += 1;
                }
            }
        }
        dial2.clear_slot_occ(slot);
        match dial2.next_occupied_q::<K>(slot) {
            Some(nq) => {
                cur_q = nq;
                dial2.cur_q = nq;
            }
            None => break,
        }
    }

    SolveResult {
        settled_count,
        boundary: budget as f64,
        executor_used: Executor::Dial2,
        early_stopped: false,
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn dd_compact_radix16_avx2(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    budget: f32,
    out: &mut Vec<CompactSettledEntry>,
) -> SolveResult {
    if seeds.len() == 1 {
        dd_compact_radix16_core::<false>(ws, g, seeds, budget, out)
    } else {
        dd_compact_radix16_core::<true>(ws, g, seeds, budget, out)
    }
}

#[inline(always)]
fn dd_compact_radix16_core<const MULTI: bool>(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    seeds: &[u32],
    budget: f32,
    out: &mut Vec<CompactSettledEntry>,
) -> SolveResult {
    let nu = g.n as usize;
    let single_root = (!MULTI).then_some(seeds[0]);
    let budget_bits = canon_zero_f32(budget).to_bits();
    let CompactWorkspace { sp, radix16, .. } = ws;
    let sp_gen = sp.next_gen(nu, false, single_root);
    radix16.clear(0);

    for &s in seeds {
        let si = s as usize;
        sp.stamp[si] = sp_gen;
        sp.d_bits[si] = 0;
        sp.pr[si] = NO_NODE;
        if MULTI {
            sp.root[si] = s;
        }
        radix16.push(0, s);
    }

    let seed0 = seeds[0];
    let int_packed = g.int_packed;
    let mut settled_count = 0u32;

    while let Some((cur_k, u)) = radix16.pop_live(|v| unsafe {
        let vi = v as usize;
        if *sp.stamp.get_unchecked(vi) == sp_gen {
            *sp.d_bits.get_unchecked(vi)
        } else {
            u32::MAX
        }
    }) {
        let ui = u as usize;
        let du = f32::from_bits(cur_k);
        unsafe {
            let u_root = if MULTI {
                *sp.root.get_unchecked(ui)
            } else {
                seed0
            };
            out.push(CompactSettledEntry {
                v: u,
                pr: *sp.pr.get_unchecked(ui),
                root: u_root,
                d: du,
            });
            settled_count += 1;

            let mut ei = *g.offset.get_unchecked(ui) as usize;
            let e_end = *g.offset.get_unchecked(ui + 1) as usize;
            while ei < e_end {
                let a = *g.arcs.get_unchecked(ei);
                let v = a as u32;
                let hi = (a >> 32) as u32;
                let w = if int_packed {
                    hi as f32
                } else {
                    f32::from_bits(hi)
                };
                let nd_bits = (du + w).to_bits();
                if nd_bits <= budget_bits {
                    let vi = v as usize;
                    if *sp.stamp.get_unchecked(vi) != sp_gen
                        || nd_bits < *sp.d_bits.get_unchecked(vi)
                    {
                        *sp.stamp.get_unchecked_mut(vi) = sp_gen;
                        *sp.d_bits.get_unchecked_mut(vi) = nd_bits;
                        *sp.pr.get_unchecked_mut(vi) = u;
                        if MULTI {
                            *sp.root.get_unchecked_mut(vi) = u_root;
                        }
                        radix16.push(nd_bits.max(cur_k), v);
                    }
                }
                ei += 1;
            }
        }
    }

    SolveResult {
        settled_count,
        boundary: budget as f64,
        executor_used: Executor::Radix16,
        early_stopped: false,
    }
}

/// Sublinear `O(|V_visited| + |E_visited|)` generation-stamped point-to-point shortest path over
/// [`CompactGraph`] (`f32` distances, 8 bytes/arc) with runtime SIMD dispatch.
pub fn shortest_path_compact(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    start: u32,
    goal: u32,
) -> Result<Option<(f32, Vec<u32>)>, BpathError> {
    let n = g.num_nodes();
    if start >= n {
        return Err(BpathError::BadSource(start));
    }
    if goal >= n {
        return Err(BpathError::BadTarget(goal));
    }
    if start == goal {
        return Ok(Some((0.0, vec![start])));
    }

    let nu = n as usize;
    ws.ensure_capacity(nu);
    let _tier = max_supported_tier();

    if g.int_packed
        && g.dial_ring_ok
        && (nu as u64).saturating_mul(g.max_w as u64) < (i32::MAX as u64)
    {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if _tier == K_AVX512 || _tier == K_AVX2 {
            // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
            return Ok(unsafe { sp_compact_dial_avx2(ws, g, start, goal) });
        }
        return Ok(sp_compact_dial_core::<K_SIMD128>(ws, g, start, goal));
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if _tier == K_AVX512 || _tier == K_AVX2 {
        // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
        return Ok(unsafe { sp_compact_radix16_avx2(ws, g, start, goal) });
    }
    Ok(sp_compact_radix16_core(ws, g, start, goal))
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn sp_compact_dial_avx2(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    start: u32,
    goal: u32,
) -> Option<(f32, Vec<u32>)> {
    sp_compact_dial_core::<K_AVX2>(ws, g, start, goal)
}

#[inline(always)]
fn sp_compact_dial_core<const K: u8>(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    start: u32,
    goal: u32,
) -> Option<(f32, Vec<u32>)> {
    let nu = g.n as usize;
    let CompactWorkspace { sp, dial2, .. } = ws;
    let sp_gen = sp.next_gen(nu, true, Some(start));
    dial2.prepare(g.dial_ring_size, 4096);

    let si = start as usize;
    sp.stamp[si] = sp_gen;
    sp.d_bits[si] = 0;
    sp.pr[si] = NO_NODE;
    dial2.cur_q = 0;
    dial2.push_unchecked(start, 0);

    let mask = dial2.ring_mask();
    let mut cur_q = 0u64;
    let mut found: Option<u32> = None;

    'outer: loop {
        let slot = (cur_q as usize) & mask;
        let du = cur_q as u32;
        while let Some(u) = dial2.pop_slot(slot) {
            let ui = u as usize;
            unsafe {
                if *sp.d_bits.get_unchecked(ui) != du {
                    continue;
                }
                if u == goal {
                    found = Some(du);
                    break 'outer;
                }
                let mut ei = *g.offset.get_unchecked(ui) as usize;
                let e_end = *g.offset.get_unchecked(ui + 1) as usize;
                while ei < e_end {
                    let a = *g.arcs.get_unchecked(ei);
                    let (v, nd) = (a as u32, du + ((a >> 32) as u32));
                    let vi = v as usize;
                    if *sp.stamp.get_unchecked(vi) != sp_gen || nd < *sp.d_bits.get_unchecked(vi) {
                        *sp.stamp.get_unchecked_mut(vi) = sp_gen;
                        *sp.d_bits.get_unchecked_mut(vi) = nd;
                        *sp.pr.get_unchecked_mut(vi) = u;
                        dial2.push_unchecked(v, nd as u64);
                    }
                    ei += 1;
                }
            }
        }
        dial2.clear_slot_occ(slot);
        match dial2.next_occupied_q::<K>(slot) {
            Some(nq) => {
                cur_q = nq;
                dial2.cur_q = nq;
            }
            None => break,
        }
    }

    dial2.cleanup();
    let total = found?;
    Some((total as f32, reconstruct_sp_path(&sp.pr, start, goal)))
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn sp_compact_radix16_avx2(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    start: u32,
    goal: u32,
) -> Option<(f32, Vec<u32>)> {
    sp_compact_radix16_core(ws, g, start, goal)
}

#[inline(always)]
fn sp_compact_radix16_core(
    ws: &mut CompactWorkspace,
    g: &CompactGraph,
    start: u32,
    goal: u32,
) -> Option<(f32, Vec<u32>)> {
    let nu = g.n as usize;
    let CompactWorkspace { sp, radix16, .. } = ws;
    let sp_gen = sp.next_gen(nu, false, Some(start));

    let si = start as usize;
    sp.stamp[si] = sp_gen;
    sp.d_bits[si] = 0;
    sp.pr[si] = NO_NODE;

    radix16.clear(0);
    radix16.push(0, start);

    let int_packed = g.int_packed;

    while let Some((cur_k, u)) = radix16.pop_live(|v| unsafe {
        let vi = v as usize;
        if *sp.stamp.get_unchecked(vi) == sp_gen {
            *sp.d_bits.get_unchecked(vi)
        } else {
            u32::MAX
        }
    }) {
        let du = f32::from_bits(cur_k);
        if u == goal {
            return Some((du, reconstruct_sp_path(&sp.pr, start, goal)));
        }

        let ui = u as usize;
        unsafe {
            let mut ei = *g.offset.get_unchecked(ui) as usize;
            let e_end = *g.offset.get_unchecked(ui + 1) as usize;
            while ei < e_end {
                let a = *g.arcs.get_unchecked(ei);
                let v = a as u32;
                let vi = v as usize;
                let hi = (a >> 32) as u32;
                let w = if int_packed {
                    hi as f32
                } else {
                    f32::from_bits(hi)
                };
                let nd_bits = (du + w).to_bits();
                if *sp.stamp.get_unchecked(vi) != sp_gen || nd_bits < *sp.d_bits.get_unchecked(vi) {
                    *sp.stamp.get_unchecked_mut(vi) = sp_gen;
                    *sp.d_bits.get_unchecked_mut(vi) = nd_bits;
                    *sp.pr.get_unchecked_mut(vi) = u;
                    radix16.push(nd_bits.max(cur_k), v);
                }
                ei += 1;
            }
        }
    }
    None
}

fn reconstruct_sp_path(pr: &[u32], start: u32, goal: u32) -> Vec<u32> {
    let mut path = Vec::new();
    let mut cur = goal;
    loop {
        path.push(cur);
        if cur == start {
            break;
        }
        cur = pr[cur as usize];
        if cur == NO_NODE {
            break;
        }
    }
    path.reverse();
    path
}
