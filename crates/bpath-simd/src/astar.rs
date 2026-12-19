//! Goal-directed point-to-point shortest-path solvers:
//! - [`BiCsrGraph`]: forward + transposed reverse CSR graph (`O(n + m)` construction).
//! - [`Landmarks`]: ALT (A\*, Landmarks, and Triangle inequality) precomputation with
//!   zero-allocation stack-resident query state (`k <= 32`) and runtime-dispatched 256-bit
//!   `AVX2` / `AVX-512` (`_mm256_max_pd`) and 128-bit `SSE2` / `NEON` lower-bound reductions.
//! - [`shortest_path_astar`]: consistent monotone-queue A\* over `Radix16`.
//! - [`shortest_path_bidirectional`]: sublinear generation-stamped bidirectional Dijkstra.
//! - [`shortest_path_alt`] & [`shortest_path_bidirectional_alt`]: unidirectional and
//!   full-strength front-to-end bidirectional ALT.

use crate::error::BpathError;
use crate::graph::{CsrGraph, Edge, NO_NODE};
use crate::queue::{Dial2, Radix16, K_SIMD128};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::queue::{K_AVX2, K_AVX512};
use crate::solver::{max_supported_tier, solve, Options};
use crate::workspace::Workspace;
use alloc::{boxed::Box, vec, vec::Vec};

#[inline(always)]
fn pos_to_ord64(x: f64) -> u64 {
    (x + 0.0).to_bits()
}

#[inline(always)]
fn ord64_to_pos(k: u64) -> f64 {
    f64::from_bits(k)
}

const STACK_LM_CAP: usize = 32;

/// Bidirectional Compressed Sparse Row graph pairing `forward` and transposed `reverse` adjacency.
#[derive(Debug, Clone)]
pub struct BiCsrGraph {
    fwd: CsrGraph,
    rev: CsrGraph,
}

impl BiCsrGraph {
    pub fn from_directed<I: IntoIterator<Item = (u32, u32, f64)>>(
        n: u32,
        arcs: I,
    ) -> Result<Self, BpathError> {
        let fwd = CsrGraph::from_directed(n, arcs)?;
        Ok(Self::from_csr(fwd))
    }

    pub fn from_undirected<I: IntoIterator<Item = (u32, u32, f64)>>(
        n: u32,
        edges: I,
    ) -> Result<Self, BpathError> {
        let fwd = CsrGraph::from_undirected(n, edges)?;
        let rev = fwd.clone();
        Ok(Self { fwd, rev })
    }

    pub fn from_csr(fwd: CsrGraph) -> Self {
        let n = fwd.n as usize;
        let m = fwd.edges.len();
        let mut in_deg = vec![0u32; n];
        for &e in &fwd.edges {
            in_deg[e.v as usize] += 1;
        }
        let mut rev_offset = Vec::with_capacity(n + 1);
        rev_offset.push(0);
        let mut acc = 0u32;
        for d in in_deg {
            acc += d;
            rev_offset.push(acc);
        }
        let mut rev_edges = vec![Edge { w: 0.0, v: 0 }; m];
        let mut cursor = rev_offset[..n].to_vec();
        for u in 0..n {
            let start = fwd.offset[u] as usize;
            let end = fwd.offset[u + 1] as usize;
            for &e in &fwd.edges[start..end] {
                let pos = cursor[e.v as usize] as usize;
                cursor[e.v as usize] += 1;
                rev_edges[pos] = Edge {
                    w: e.w,
                    v: u as u32,
                };
            }
        }
        let rev_nbr_vw = if !fwd.nbr_vw.is_empty() {
            rev_edges
                .iter()
                .map(|e| ((e.w as u32 as u64) << 32) | (e.v as u64))
                .collect()
        } else {
            Vec::new()
        };
        let rev = CsrGraph {
            n: fwd.n,
            offset: rev_offset,
            edges: rev_edges,
            nbr_vw: rev_nbr_vw,
            max_w: fwd.max_w,
            min_pos_w: fwd.min_pos_w,
            mean_weight: fwd.mean_weight,
            all_int: fwd.all_int,
            dial_ring_ok: fwd.dial_ring_ok,
            dial_scale: fwd.dial_scale,
            dial_ring_size: fwd.dial_ring_size,
        };
        Self { fwd, rev }
    }

    #[must_use]
    #[inline]
    pub fn forward(&self) -> &CsrGraph {
        &self.fwd
    }

    #[must_use]
    #[inline]
    pub fn reverse(&self) -> &CsrGraph {
        &self.rev
    }

    #[must_use]
    #[inline]
    pub fn into_parts(self) -> (CsrGraph, CsrGraph) {
        (self.fwd, self.rev)
    }

    #[must_use]
    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.fwd.n
    }

    #[must_use]
    #[inline]
    pub fn num_arcs(&self) -> usize {
        self.fwd.edges.len()
    }
}

/// Precomputed ALT (A\*, Landmarks, and Triangle inequality) distance tables stored in
/// cache-local vertex-major `[v * k + l]` layout for branchless 256-bit SIMD lower-bound reductions.
#[derive(Debug, Clone)]
pub struct Landmarks {
    n: u32,
    k: usize,
    selected: Vec<u32>,
    from_l: Vec<f64>,
    to_l: Vec<f64>,
    max_from: Vec<f64>,
    max_to: Vec<f64>,
}

impl Landmarks {
    pub fn build(ws: &mut Workspace, g: &BiCsrGraph, k: usize) -> Result<Self, BpathError> {
        let n = g.num_nodes();
        let nu = n as usize;
        let k = k.min(nu);
        if nu == 0 || k == 0 {
            return Ok(Self {
                n,
                k: 0,
                selected: Vec::new(),
                from_l: Vec::new(),
                to_l: Vec::new(),
                max_from: Vec::new(),
                max_to: Vec::new(),
            });
        }

        let opts = Options::default();
        let mut d_from = vec![f64::INFINITY; nu];
        let mut d_to = vec![f64::INFINITY; nu];

        solve(ws, g.forward(), &[0], None, &opts, &mut d_from, None, None)?;
        let mut first_lm = 0usize;
        let mut best_d0 = -1.0_f64;
        for (v, &dv) in d_from.iter().enumerate() {
            if dv.is_finite() && dv > best_d0 {
                best_d0 = dv;
                first_lm = v;
            }
        }

        let mut selected = Vec::with_capacity(k);
        let mut chosen = vec![false; nu];
        let mut min_score = vec![f64::INFINITY; nu];
        let mut from_l = vec![f64::INFINITY; nu * k];
        let mut to_l = vec![f64::INFINITY; nu * k];
        let mut max_from = vec![0.0_f64; k];
        let mut max_to = vec![0.0_f64; k];

        for idx in 0..k {
            let lm = if idx == 0 {
                first_lm
            } else {
                let mut best_v = 0usize;
                let mut best_finite = -1.0_f64;
                let mut unreached_v = None;
                for v in 0..nu {
                    if chosen[v] {
                        continue;
                    }
                    let sc = min_score[v];
                    if sc.is_finite() {
                        if sc > best_finite {
                            best_finite = sc;
                            best_v = v;
                        }
                    } else if unreached_v.is_none() {
                        unreached_v = Some(v);
                    }
                }
                if best_finite >= 0.0 {
                    best_v
                } else {
                    unreached_v.unwrap_or(0)
                }
            };

            chosen[lm] = true;
            selected.push(lm as u32);

            solve(
                ws,
                g.forward(),
                &[lm as u32],
                None,
                &opts,
                &mut d_from,
                None,
                None,
            )?;
            solve(
                ws,
                g.reverse(),
                &[lm as u32],
                None,
                &opts,
                &mut d_to,
                None,
                None,
            )?;

            let mut mf = 0.0_f64;
            let mut mt = 0.0_f64;
            for v in 0..nu {
                let df = d_from[v];
                let dt = d_to[v];
                from_l[v * k + idx] = df;
                to_l[v * k + idx] = dt;
                if df.is_finite() && df > mf {
                    mf = df;
                }
                if dt.is_finite() && dt > mt {
                    mt = dt;
                }
                let reach = match (df.is_finite(), dt.is_finite()) {
                    (true, true) => df.min(dt),
                    (true, false) => df,
                    (false, true) => dt,
                    (false, false) => f64::INFINITY,
                };
                if reach < min_score[v] {
                    min_score[v] = reach;
                }
            }
            max_from[idx] = mf;
            max_to[idx] = mt;
        }

        Ok(Self {
            n,
            k,
            selected,
            from_l,
            to_l,
            max_from,
            max_to,
        })
    }

    #[must_use]
    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.n
    }

    #[must_use]
    #[inline]
    pub fn num_landmarks(&self) -> usize {
        self.k
    }

    #[must_use]
    #[inline]
    pub fn selected(&self) -> &[u32] {
        &self.selected
    }

    #[must_use]
    #[inline]
    pub fn heuristic_forward(&self, u: u32, goal: u32) -> f64 {
        if self.k == 0 || u >= self.n || goal >= self.n || u == goal {
            return 0.0;
        }
        let k = self.k;
        let u_base = (u as usize) * k;
        let t_base = (goal as usize) * k;
        eval_alt_pair(
            &self.from_l[u_base..u_base + k],
            &self.to_l[u_base..u_base + k],
            &self.from_l[t_base..t_base + k],
            &self.to_l[t_base..t_base + k],
            &self.max_to,
        )
    }

    #[must_use]
    #[inline]
    pub fn heuristic_backward(&self, start: u32, u: u32) -> f64 {
        self.heuristic_forward(start, u)
    }
}

#[allow(clippy::large_enum_variant)]
enum LmVec {
    Stack([f64; STACK_LM_CAP]),
    Heap(Vec<f64>),
}

impl LmVec {
    #[inline(always)]
    fn as_ptr(&self) -> *const f64 {
        match self {
            Self::Stack(a) => a.as_ptr(),
            Self::Heap(v) => v.as_ptr(),
        }
    }
}

struct PreparedGoal<'a> {
    k: usize,
    #[cfg_attr(
        not(all(target_arch = "x86_64", target_feature = "sse2")),
        allow(dead_code)
    )]
    use_avx2: bool,
    from_l: &'a [f64],
    to_l: &'a [f64],
    max_to: &'a [f64],
    tf: LmVec,
    tt: LmVec,
}

impl<'a> PreparedGoal<'a> {
    #[inline]
    fn new(lm: &'a Landmarks, goal: u32, use_avx2: bool) -> Self {
        let k = lm.k;
        let base = (goal as usize) * k;
        let (tf, tt) = if k <= STACK_LM_CAP {
            let mut a_tf = [0.0_f64; STACK_LM_CAP];
            let mut a_tt = [0.0_f64; STACK_LM_CAP];
            for i in 0..k {
                let df = lm.from_l[base + i];
                a_tf[i] = if df.is_finite() { df } else { 0.0 };
                a_tt[i] = lm.to_l[base + i];
            }
            (LmVec::Stack(a_tf), LmVec::Stack(a_tt))
        } else {
            let mut v_tf = Vec::with_capacity(k);
            let mut v_tt = Vec::with_capacity(k);
            for i in 0..k {
                let df = lm.from_l[base + i];
                v_tf.push(if df.is_finite() { df } else { 0.0 });
                v_tt.push(lm.to_l[base + i]);
            }
            (LmVec::Heap(v_tf), LmVec::Heap(v_tt))
        };
        Self {
            k,
            use_avx2,
            from_l: &lm.from_l,
            to_l: &lm.to_l,
            max_to: &lm.max_to,
            tf,
            tt,
        }
    }

    #[inline(always)]
    fn eval_fwd(&self, u: u32) -> f64 {
        let k = self.k;
        if k == 0 {
            return 0.0;
        }
        let base = (u as usize) * k;
        unsafe {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if self.use_avx2 {
                return eval_prepared_avx2(
                    k,
                    self.from_l.as_ptr().add(base),
                    self.to_l.as_ptr().add(base),
                    self.max_to.as_ptr(),
                    self.tf.as_ptr(),
                    self.tt.as_ptr(),
                );
            }
            eval_prepared_simd128(
                k,
                self.from_l.as_ptr().add(base),
                self.to_l.as_ptr().add(base),
                self.max_to.as_ptr(),
                self.tf.as_ptr(),
                self.tt.as_ptr(),
            )
        }
    }
}

#[inline]
fn prepare_start_vecs(lm: &Landmarks, start: u32) -> (LmVec, LmVec) {
    let k = lm.k;
    let base = (start as usize) * k;
    if k <= STACK_LM_CAP {
        let mut a_sf = [0.0_f64; STACK_LM_CAP];
        let mut a_st = [0.0_f64; STACK_LM_CAP];
        for i in 0..k {
            a_sf[i] = lm.from_l[base + i];
            let dt = lm.to_l[base + i];
            a_st[i] = if dt.is_finite() { dt } else { 0.0 };
        }
        (LmVec::Stack(a_sf), LmVec::Stack(a_st))
    } else {
        let mut v_sf = Vec::with_capacity(k);
        let mut v_st = Vec::with_capacity(k);
        for i in 0..k {
            v_sf.push(lm.from_l[base + i]);
            let dt = lm.to_l[base + i];
            v_st.push(if dt.is_finite() { dt } else { 0.0 });
        }
        (LmVec::Heap(v_sf), LmVec::Heap(v_st))
    }
}

/// Single-pass 256-bit AVX2 fused `(h_f(u), h_b(u))` evaluator loading `from_l[u]` and `to_l[u]` only ONCE.
struct PreparedBi<'a> {
    k: usize,
    #[cfg_attr(
        not(all(target_arch = "x86_64", target_feature = "sse2")),
        allow(dead_code)
    )]
    use_avx2: bool,
    from_l: &'a [f64],
    to_l: &'a [f64],
    max_from: &'a [f64],
    max_to: &'a [f64],
    tf: LmVec,
    tt: LmVec,
    sf: LmVec,
    st: LmVec,
}

impl<'a> PreparedBi<'a> {
    #[inline]
    fn new(lm: &'a Landmarks, start: u32, goal: u32, use_avx2: bool) -> Self {
        let g = PreparedGoal::new(lm, goal, use_avx2);
        let (sf, st) = prepare_start_vecs(lm, start);
        Self {
            k: lm.k,
            use_avx2: g.use_avx2,
            from_l: &lm.from_l,
            to_l: &lm.to_l,
            max_from: &lm.max_from,
            max_to: &lm.max_to,
            tf: g.tf,
            tt: g.tt,
            sf,
            st,
        }
    }

    #[inline(always)]
    fn eval_both(&self, u: u32) -> (f64, f64) {
        let k = self.k;
        if k == 0 {
            return (0.0, 0.0);
        }
        let base = (u as usize) * k;
        unsafe {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if self.use_avx2 {
                return eval_both_avx2(
                    k,
                    self.from_l.as_ptr().add(base),
                    self.to_l.as_ptr().add(base),
                    self.max_from.as_ptr(),
                    self.max_to.as_ptr(),
                    self.tf.as_ptr(),
                    self.tt.as_ptr(),
                    self.sf.as_ptr(),
                    self.st.as_ptr(),
                );
            }
            eval_both_simd128(
                k,
                self.from_l.as_ptr().add(base),
                self.to_l.as_ptr().add(base),
                self.max_from.as_ptr(),
                self.max_to.as_ptr(),
                self.tf.as_ptr(),
                self.tt.as_ptr(),
                self.sf.as_ptr(),
                self.st.as_ptr(),
            )
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_both_avx2(
    k: usize,
    from_u: *const f64,
    to_u: *const f64,
    max_from: *const f64,
    max_to: *const f64,
    tf: *const f64,
    tt: *const f64,
    sf: *const f64,
    st: *const f64,
) -> (f64, f64) {
    use core::arch::x86_64::*;
    unsafe {
        let mut best_f256 = _mm256_setzero_pd();
        let mut best_b256 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 4 <= k {
            let fu = _mm256_loadu_pd(from_u.add(i));
            let tu = _mm256_loadu_pd(to_u.add(i));
            let b1_f = _mm256_sub_pd(_mm256_loadu_pd(tf.add(i)), fu);
            let b2_f = _mm256_sub_pd(
                _mm256_min_pd(tu, _mm256_loadu_pd(max_to.add(i))),
                _mm256_loadu_pd(tt.add(i)),
            );
            best_f256 = _mm256_max_pd(best_f256, _mm256_max_pd(b1_f, b2_f));

            let b1_b = _mm256_sub_pd(
                _mm256_min_pd(fu, _mm256_loadu_pd(max_from.add(i))),
                _mm256_loadu_pd(sf.add(i)),
            );
            let b2_b = _mm256_sub_pd(_mm256_loadu_pd(st.add(i)), tu);
            best_b256 = _mm256_max_pd(best_b256, _mm256_max_pd(b1_b, b2_b));
            i += 4;
        }
        let mut bf128 = _mm_max_pd(
            _mm256_castpd256_pd128(best_f256),
            _mm256_extractf128_pd::<1>(best_f256),
        );
        let mut bb128 = _mm_max_pd(
            _mm256_castpd256_pd128(best_b256),
            _mm256_extractf128_pd::<1>(best_b256),
        );
        if i + 2 <= k {
            let fu = _mm_loadu_pd(from_u.add(i));
            let tu = _mm_loadu_pd(to_u.add(i));
            let b1_f = _mm_sub_pd(_mm_loadu_pd(tf.add(i)), fu);
            let b2_f = _mm_sub_pd(
                _mm_min_pd(tu, _mm_loadu_pd(max_to.add(i))),
                _mm_loadu_pd(tt.add(i)),
            );
            bf128 = _mm_max_pd(bf128, _mm_max_pd(b1_f, b2_f));

            let b1_b = _mm_sub_pd(
                _mm_min_pd(fu, _mm_loadu_pd(max_from.add(i))),
                _mm_loadu_pd(sf.add(i)),
            );
            let b2_b = _mm_sub_pd(_mm_loadu_pd(st.add(i)), tu);
            bb128 = _mm_max_pd(bb128, _mm_max_pd(b1_b, b2_b));
            i += 2;
        }
        let mut acc_f = _mm_cvtsd_f64(_mm_max_sd(bf128, _mm_unpackhi_pd(bf128, bf128)));
        let mut acc_b = _mm_cvtsd_f64(_mm_max_sd(bb128, _mm_unpackhi_pd(bb128, bb128)));
        if i < k {
            let fu = *from_u.add(i);
            let tu = *to_u.add(i);
            let b1_f = *tf.add(i) - fu;
            let b2_f = tu.min(*max_to.add(i)) - *tt.add(i);
            if b1_f > acc_f {
                acc_f = b1_f;
            }
            if b2_f > acc_f {
                acc_f = b2_f;
            }
            let b1_b = fu.min(*max_from.add(i)) - *sf.add(i);
            let b2_b = *st.add(i) - tu;
            if b1_b > acc_b {
                acc_b = b1_b;
            }
            if b2_b > acc_b {
                acc_b = b2_b;
            }
        }
        (acc_f, acc_b)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_both_simd128(
    k: usize,
    from_u: *const f64,
    to_u: *const f64,
    max_from: *const f64,
    max_to: *const f64,
    tf: *const f64,
    tt: *const f64,
    sf: *const f64,
    st: *const f64,
) -> (f64, f64) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        unsafe {
            let mut best_f = _mm_setzero_pd();
            let mut best_b = _mm_setzero_pd();
            let mut i = 0usize;
            while i + 2 <= k {
                let fu = _mm_loadu_pd(from_u.add(i));
                let tu = _mm_loadu_pd(to_u.add(i));
                let b1_f = _mm_sub_pd(_mm_loadu_pd(tf.add(i)), fu);
                let b2_f = _mm_sub_pd(
                    _mm_min_pd(tu, _mm_loadu_pd(max_to.add(i))),
                    _mm_loadu_pd(tt.add(i)),
                );
                best_f = _mm_max_pd(best_f, _mm_max_pd(b1_f, b2_f));

                let b1_b = _mm_sub_pd(
                    _mm_min_pd(fu, _mm_loadu_pd(max_from.add(i))),
                    _mm_loadu_pd(sf.add(i)),
                );
                let b2_b = _mm_sub_pd(_mm_loadu_pd(st.add(i)), tu);
                best_b = _mm_max_pd(best_b, _mm_max_pd(b1_b, b2_b));
                i += 2;
            }
            let mut acc_f = _mm_cvtsd_f64(_mm_max_sd(best_f, _mm_unpackhi_pd(best_f, best_f)));
            let mut acc_b = _mm_cvtsd_f64(_mm_max_sd(best_b, _mm_unpackhi_pd(best_b, best_b)));
            while i < k {
                let fu = *from_u.add(i);
                let tu = *to_u.add(i);
                let b1_f = *tf.add(i) - fu;
                let b2_f = tu.min(*max_to.add(i)) - *tt.add(i);
                if b1_f > acc_f {
                    acc_f = b1_f;
                }
                if b2_f > acc_f {
                    acc_f = b2_f;
                }
                let b1_b = fu.min(*max_from.add(i)) - *sf.add(i);
                let b2_b = *st.add(i) - tu;
                if b1_b > acc_b {
                    acc_b = b1_b;
                }
                if b2_b > acc_b {
                    acc_b = b2_b;
                }
                i += 1;
            }
            return (acc_f, acc_b);
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        unsafe {
            let mut best_f = vdupq_n_f64(0.0);
            let mut best_b = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 2 <= k {
                let fu = vld1q_f64(from_u.add(i));
                let tu = vld1q_f64(to_u.add(i));
                let b1_f = vsubq_f64(vld1q_f64(tf.add(i)), fu);
                let b2_f = vsubq_f64(
                    vminq_f64(tu, vld1q_f64(max_to.add(i))),
                    vld1q_f64(tt.add(i)),
                );
                best_f = vmaxq_f64(best_f, vmaxq_f64(b1_f, b2_f));

                let b1_b = vsubq_f64(
                    vminq_f64(fu, vld1q_f64(max_from.add(i))),
                    vld1q_f64(sf.add(i)),
                );
                let b2_b = vsubq_f64(vld1q_f64(st.add(i)), tu);
                best_b = vmaxq_f64(best_b, vmaxq_f64(b1_b, b2_b));
                i += 2;
            }
            let mut acc_f = vmaxvq_f64(best_f);
            let mut acc_b = vmaxvq_f64(best_b);
            while i < k {
                let fu = *from_u.add(i);
                let tu = *to_u.add(i);
                let b1_f = *tf.add(i) - fu;
                let b2_f = tu.min(*max_to.add(i)) - *tt.add(i);
                if b1_f > acc_f {
                    acc_f = b1_f;
                }
                if b2_f > acc_f {
                    acc_f = b2_f;
                }
                let b1_b = fu.min(*max_from.add(i)) - *sf.add(i);
                let b2_b = *st.add(i) - tu;
                if b1_b > acc_b {
                    acc_b = b1_b;
                }
                if b2_b > acc_b {
                    acc_b = b2_b;
                }
                i += 1;
            }
            return (acc_f, acc_b);
        }
    }
    #[allow(unreachable_code)]
    unsafe {
        let mut acc_f = 0.0_f64;
        let mut acc_b = 0.0_f64;
        for i in 0..k {
            let fu = *from_u.add(i);
            let tu = *to_u.add(i);
            let b1_f = *tf.add(i) - fu;
            let b2_f = tu.min(*max_to.add(i)) - *tt.add(i);
            if b1_f > acc_f {
                acc_f = b1_f;
            }
            if b2_f > acc_f {
                acc_f = b2_f;
            }
            let b1_b = fu.min(*max_from.add(i)) - *sf.add(i);
            let b2_b = *st.add(i) - tu;
            if b1_b > acc_b {
                acc_b = b1_b;
            }
            if b2_b > acc_b {
                acc_b = b2_b;
            }
        }
        (acc_f, acc_b)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn eval_prepared_avx2(
    k: usize,
    neg_u: *const f64,
    pos_u: *const f64,
    cap_pos: *const f64,
    fin_ref: *const f64,
    any_ref: *const f64,
) -> f64 {
    use core::arch::x86_64::*;
    unsafe {
        let mut best256 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 4 <= k {
            let nu = _mm256_loadu_pd(neg_u.add(i));
            let pu = _mm256_min_pd(
                _mm256_loadu_pd(pos_u.add(i)),
                _mm256_loadu_pd(cap_pos.add(i)),
            );
            let b1 = _mm256_sub_pd(_mm256_loadu_pd(fin_ref.add(i)), nu);
            let b2 = _mm256_sub_pd(pu, _mm256_loadu_pd(any_ref.add(i)));
            best256 = _mm256_max_pd(best256, _mm256_max_pd(b1, b2));
            i += 4;
        }
        let lo = _mm256_castpd256_pd128(best256);
        let hi = _mm256_extractf128_pd::<1>(best256);
        let mut best128 = _mm_max_pd(lo, hi);
        if i + 2 <= k {
            let nu = _mm_loadu_pd(neg_u.add(i));
            let pu = _mm_min_pd(_mm_loadu_pd(pos_u.add(i)), _mm_loadu_pd(cap_pos.add(i)));
            let b1 = _mm_sub_pd(_mm_loadu_pd(fin_ref.add(i)), nu);
            let b2 = _mm_sub_pd(pu, _mm_loadu_pd(any_ref.add(i)));
            best128 = _mm_max_pd(best128, _mm_max_pd(b1, b2));
            i += 2;
        }
        let shuf = _mm_unpackhi_pd(best128, best128);
        let mut acc = _mm_cvtsd_f64(_mm_max_sd(best128, shuf));
        if i < k {
            let b1 = *fin_ref.add(i) - *neg_u.add(i);
            let b2 = (*pos_u.add(i)).min(*cap_pos.add(i)) - *any_ref.add(i);
            if b1 > acc {
                acc = b1;
            }
            if b2 > acc {
                acc = b2;
            }
        }
        acc
    }
}

#[inline(always)]
unsafe fn eval_prepared_simd128(
    k: usize,
    neg_u: *const f64,
    pos_u: *const f64,
    cap_pos: *const f64,
    fin_ref: *const f64,
    any_ref: *const f64,
) -> f64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        unsafe {
            let zero = _mm_setzero_pd();
            let mut best = zero;
            let mut i = 0usize;
            while i + 2 <= k {
                let nu = _mm_loadu_pd(neg_u.add(i));
                let pu = _mm_min_pd(_mm_loadu_pd(pos_u.add(i)), _mm_loadu_pd(cap_pos.add(i)));
                let b1 = _mm_sub_pd(_mm_loadu_pd(fin_ref.add(i)), nu);
                let b2 = _mm_sub_pd(pu, _mm_loadu_pd(any_ref.add(i)));
                best = _mm_max_pd(best, _mm_max_pd(b1, b2));
                i += 2;
            }
            let hi = _mm_unpackhi_pd(best, best);
            let mut acc = _mm_cvtsd_f64(_mm_max_sd(best, hi));
            while i < k {
                let b1 = *fin_ref.add(i) - *neg_u.add(i);
                let b2 = (*pos_u.add(i)).min(*cap_pos.add(i)) - *any_ref.add(i);
                if b1 > acc {
                    acc = b1;
                }
                if b2 > acc {
                    acc = b2;
                }
                i += 1;
            }
            return acc;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        unsafe {
            let mut best = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 2 <= k {
                let nu = vld1q_f64(neg_u.add(i));
                let pu = vminq_f64(vld1q_f64(pos_u.add(i)), vld1q_f64(cap_pos.add(i)));
                let b1 = vsubq_f64(vld1q_f64(fin_ref.add(i)), nu);
                let b2 = vsubq_f64(pu, vld1q_f64(any_ref.add(i)));
                best = vmaxq_f64(best, vmaxq_f64(b1, b2));
                i += 2;
            }
            let mut acc = vmaxvq_f64(best);
            while i < k {
                let b1 = *fin_ref.add(i) - *neg_u.add(i);
                let b2 = (*pos_u.add(i)).min(*cap_pos.add(i)) - *any_ref.add(i);
                if b1 > acc {
                    acc = b1;
                }
                if b2 > acc {
                    acc = b2;
                }
                i += 1;
            }
            return acc;
        }
    }
    #[allow(unreachable_code)]
    unsafe {
        let mut acc = 0.0_f64;
        for i in 0..k {
            let b1 = *fin_ref.add(i) - *neg_u.add(i);
            let b2 = (*pos_u.add(i)).min(*cap_pos.add(i)) - *any_ref.add(i);
            if b1 > acc {
                acc = b1;
            }
            if b2 > acc {
                acc = b2;
            }
        }
        acc
    }
}

#[inline]
fn eval_alt_pair(
    from_u: &[f64],
    to_u: &[f64],
    from_t: &[f64],
    to_t: &[f64],
    max_to: &[f64],
) -> f64 {
    let mut acc = 0.0_f64;
    for i in 0..from_u.len() {
        let tf = if from_t[i].is_finite() {
            from_t[i]
        } else {
            0.0
        };
        let b1 = tf - from_u[i];
        let b2 = to_u[i].min(max_to[i]) - to_t[i];
        if b1 > acc {
            acc = b1;
        }
        if b2 > acc {
            acc = b2;
        }
    }
    acc
}

/// Goal-directed A\* point-to-point shortest path over `Radix16` + sublinear generation-stamped
/// workspace buffers.
pub fn shortest_path_astar(
    ws: &mut Workspace,
    g: &CsrGraph,
    start: u32,
    goal: u32,
    heuristic: impl FnMut(u32) -> f64,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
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
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        let tier = max_supported_tier();
        if tier == K_AVX512 || tier == K_AVX2 {
            // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
            return unsafe { astar_avx2(ws, g, start, goal, heuristic) };
        }
    }
    astar_core(ws, g, start, goal, heuristic)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn astar_avx2(
    ws: &mut Workspace,
    g: &CsrGraph,
    start: u32,
    goal: u32,
    heuristic: impl FnMut(u32) -> f64,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    astar_core(ws, g, start, goal, heuristic)
}

#[inline(always)]
fn astar_core(
    ws: &mut Workspace,
    g: &CsrGraph,
    start: u32,
    goal: u32,
    mut heuristic: impl FnMut(u32) -> f64,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    let nu = g.num_nodes() as usize;
    ws.ensure_capacity(nu);
    let sp_gen = ws.sp.next_gen(nu);
    let s_gen = ws.settled.next(nu);

    let h0 = sanitize_h(heuristic(start));
    let k0 = pos_to_ord64(h0);
    let si = start as usize;
    ws.sp.stamp[si] = sp_gen;
    ws.sp.d[si] = 0.0;
    ws.sp.pr[si] = NO_NODE;
    ws.sp.root[si] = start;

    ws.radix16.clear(k0);
    ws.radix16.push(k0, start);

    let s_ptr = ws.settled.stamp.as_mut_ptr();
    let st_ptr = ws.sp.stamp.as_mut_ptr();
    let d_ptr = ws.sp.d.as_mut_ptr();
    let pr_ptr = ws.sp.pr.as_mut_ptr();
    let off_ptr = g.offset.as_ptr();
    let edg_ptr = g.edges.as_ptr();

    while let Some((cur_k, u)) = ws
        .radix16
        .pop_unsettled(|v| unsafe { *s_ptr.add(v as usize) != s_gen })
    {
        let ui = u as usize;
        unsafe {
            *s_ptr.add(ui) = s_gen;
            let gu = *d_ptr.add(ui);
            if u == goal {
                return Ok(Some((gu, reconstruct_forward(&ws.sp.pr, start, goal))));
            }
            let mut ei = *off_ptr.add(ui) as usize;
            let e_end = *off_ptr.add(ui + 1) as usize;
            while ei < e_end {
                let e = *edg_ptr.add(ei);
                let vi = e.v as usize;
                if *s_ptr.add(vi) != s_gen {
                    let nd = gu + e.w;
                    let unvis = *st_ptr.add(vi) != sp_gen;
                    if unvis || nd < *d_ptr.add(vi) {
                        *st_ptr.add(vi) = sp_gen;
                        *d_ptr.add(vi) = nd;
                        *pr_ptr.add(vi) = u;
                        let hv = if e.v == goal {
                            0.0
                        } else {
                            sanitize_h(heuristic(e.v))
                        };
                        let fk = pos_to_ord64(nd + hv).max(cur_k);
                        ws.radix16.push(fk, e.v);
                    }
                }
                ei += 1;
            }
        }
    }
    Ok(None)
}

/// Unidirectional ALT point-to-point shortest path using precomputed [`Landmarks`].
pub fn shortest_path_alt(
    ws: &mut Workspace,
    g: &CsrGraph,
    landmarks: &Landmarks,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    if landmarks.num_landmarks() == 0 || landmarks.num_nodes() != g.num_nodes() {
        return shortest_path_astar(ws, g, start, goal, |_| 0.0);
    }
    let n = g.num_nodes();
    if start >= n {
        return Err(BpathError::BadSource(start));
    }
    if goal >= n {
        return Err(BpathError::BadTarget(goal));
    }
    let _tier = max_supported_tier();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    let use_avx2 = _tier == K_AVX2 || _tier == K_AVX512;
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    let use_avx2 = false;
    let prep = PreparedGoal::new(landmarks, goal, use_avx2);
    shortest_path_astar(ws, g, start, goal, |v| prep.eval_fwd(v))
}

/// Sublinear generation-stamped bidirectional Dijkstra over [`BiCsrGraph`].
pub fn shortest_path_bidirectional(
    ws: &mut Workspace,
    g: &BiCsrGraph,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    bidirectional_dispatch::<false>(ws, g, None, start, goal)
}

/// Full-strength front-to-end bidirectional ALT point-to-point shortest path over
/// [`BiCsrGraph`] + [`Landmarks`].
pub fn shortest_path_bidirectional_alt(
    ws: &mut Workspace,
    g: &BiCsrGraph,
    landmarks: &Landmarks,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    if landmarks.num_landmarks() == 0 || landmarks.num_nodes() != g.num_nodes() {
        return bidirectional_dispatch::<false>(ws, g, None, start, goal);
    }
    bidirectional_dispatch::<true>(ws, g, Some(landmarks), start, goal)
}

fn bidirectional_dispatch<const USE_ALT: bool>(
    ws: &mut Workspace,
    g: &BiCsrGraph,
    landmarks: Option<&Landmarks>,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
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
    let _tier = max_supported_tier();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if _tier == K_AVX512 || _tier == K_AVX2 {
        // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
        return unsafe { bidirectional_avx2::<USE_ALT>(ws, g, landmarks, start, goal, true) };
    }
    bidirectional_core::<USE_ALT>(ws, g, landmarks, start, goal, false)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn bidirectional_avx2<const USE_ALT: bool>(
    ws: &mut Workspace,
    g: &BiCsrGraph,
    landmarks: Option<&Landmarks>,
    start: u32,
    goal: u32,
    use_avx2: bool,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    bidirectional_core::<USE_ALT>(ws, g, landmarks, start, goal, use_avx2)
}

#[inline(always)]
fn bidirectional_core<const USE_ALT: bool>(
    ws: &mut Workspace,
    g: &BiCsrGraph,
    landmarks: Option<&Landmarks>,
    start: u32,
    goal: u32,
    use_avx2: bool,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    let nu = g.num_nodes() as usize;
    if !USE_ALT
        && g.fwd.all_int
        && g.fwd.dial_ring_ok
        && g.fwd.dial_scale == 1
        && !g.fwd.nbr_vw.is_empty()
        && !g.rev.nbr_vw.is_empty()
        && (nu as u64).saturating_mul(g.fwd.max_w as u64) < (u32::MAX as u64)
    {
        return Ok(bidirectional_dial_int(ws, g, start, goal));
    }

    ws.ensure_capacity(nu);
    let f_gen = ws.sp.next_gen(nu);
    let b_gen = ws.bi_sp.next_gen(nu);
    let f_sgen = ws.settled.next(nu);
    let b_sgen = ws.bi_settled.next(nu);
    if ws.bi_radix16.is_none() {
        ws.bi_radix16 = Some(Box::new(Radix16::default()));
    }

    let prep_bi = if USE_ALT {
        landmarks.map(|lm| PreparedBi::new(lm, start, goal, use_avx2))
    } else {
        None
    };

    let (pf_start, pb_goal) = if USE_ALT {
        let pb = unsafe { prep_bi.as_ref().unwrap_unchecked() };
        let (hf_s, hb_s) = pb.eval_both(start);
        let (hf_t, hb_t) = pb.eval_both(goal);
        (0.5 * (hf_s - hb_s), 0.5 * (hb_t - hf_t))
    } else {
        (0.0, 0.0)
    };
    let cf = (-pf_start).max(0.0);
    let cb = (-pb_goal).max(0.0);
    let kf0 = pos_to_ord64((pf_start + cf).max(0.0));
    let kb0 = pos_to_ord64((pb_goal + cb).max(0.0));

    let si = start as usize;
    ws.sp.stamp[si] = f_gen;
    ws.sp.d[si] = 0.0;
    ws.sp.pr[si] = NO_NODE;

    let ti = goal as usize;
    ws.bi_sp.stamp[ti] = b_gen;
    ws.bi_sp.d[ti] = 0.0;
    ws.bi_sp.pr[ti] = NO_NODE;

    ws.radix16.clear(kf0);
    ws.radix16.push(kf0, start);

    let bi_q = ws.bi_radix16.as_mut().unwrap();
    bi_q.clear(kb0);
    bi_q.push(kb0, goal);

    let fs_ptr = ws.settled.stamp.as_mut_ptr();
    let bs_ptr = ws.bi_settled.stamp.as_mut_ptr();
    let fst_ptr = ws.sp.stamp.as_mut_ptr();
    let bst_ptr = ws.bi_sp.stamp.as_mut_ptr();
    let fd_ptr = ws.sp.d.as_mut_ptr();
    let bd_ptr = ws.bi_sp.d.as_mut_ptr();
    let fpr_ptr = ws.sp.pr.as_mut_ptr();
    let bpr_ptr = ws.bi_sp.pr.as_mut_ptr();

    let fwd_off = g.fwd.offset.as_ptr();
    let fwd_edg = g.fwd.edges.as_ptr();
    let rev_off = g.rev.offset.as_ptr();
    let rev_edg = g.rev.edges.as_ptr();

    let mut mu = f64::INFINITY;
    let mut meet = NO_NODE;
    let mut cur_f: Option<(u64, u32)> = None;
    let mut cur_b: Option<(u64, u32)> = None;

    loop {
        if cur_f.is_none() {
            cur_f = ws
                .radix16
                .pop_unsettled(|v| unsafe { *fs_ptr.add(v as usize) != f_sgen });
            if cur_f.is_none() {
                break;
            }
        }
        if cur_b.is_none() {
            cur_b = bi_q.pop_unsettled(|v| unsafe { *bs_ptr.add(v as usize) != b_sgen });
            if cur_b.is_none() {
                break;
            }
        }

        let (kf, _) = unsafe { cur_f.unwrap_unchecked() };
        let (kb, _) = unsafe { cur_b.unwrap_unchecked() };

        if mu.is_finite() {
            let top_sum = (ord64_to_pos(kf) - cf) + (ord64_to_pos(kb) - cb);
            let thresh = if USE_ALT {
                mu - (mu.abs() * 1e-12 + 1e-12)
            } else {
                mu
            };
            if top_sum >= thresh {
                break;
            }
        }

        if kf <= kb {
            let (cur_k, u) = unsafe { cur_f.take().unwrap_unchecked() };
            let ui = u as usize;
            unsafe {
                *fs_ptr.add(ui) = f_sgen;
                let gu = *fd_ptr.add(ui);
                if *bst_ptr.add(ui) == b_gen {
                    let cand = gu + *bd_ptr.add(ui);
                    if cand < mu {
                        mu = cand;
                        meet = u;
                    }
                }
                let mut ei = *fwd_off.add(ui) as usize;
                let e_end = *fwd_off.add(ui + 1) as usize;
                while ei < e_end {
                    let e = *fwd_edg.add(ei);
                    let vi = e.v as usize;
                    if *fs_ptr.add(vi) != f_sgen {
                        let nd = gu + e.w;
                        if nd < mu {
                            let unvis = *fst_ptr.add(vi) != f_gen;
                            if unvis || nd < *fd_ptr.add(vi) {
                                *fst_ptr.add(vi) = f_gen;
                                *fd_ptr.add(vi) = nd;
                                *fpr_ptr.add(vi) = u;
                                if *bst_ptr.add(vi) == b_gen {
                                    let cand = nd + *bd_ptr.add(vi);
                                    if cand < mu {
                                        mu = cand;
                                        meet = e.v;
                                    }
                                }
                                let key_f = if USE_ALT {
                                    let (hf, hb) =
                                        prep_bi.as_ref().unwrap_unchecked().eval_both(e.v);
                                    if mu.is_finite() && nd + hf > mu + (mu.abs() * 1e-12 + 1e-12) {
                                        ei += 1;
                                        continue;
                                    }
                                    let p = 0.5 * (hf - hb);
                                    pos_to_ord64((nd + p + cf).max(0.0)).max(cur_k)
                                } else {
                                    pos_to_ord64(nd).max(cur_k)
                                };
                                ws.radix16.push(key_f, e.v);
                            }
                        }
                    }
                    ei += 1;
                }
            }
        } else {
            let (cur_k, u) = unsafe { cur_b.take().unwrap_unchecked() };
            let ui = u as usize;
            unsafe {
                *bs_ptr.add(ui) = b_sgen;
                let gu = *bd_ptr.add(ui);
                if *fst_ptr.add(ui) == f_gen {
                    let cand = *fd_ptr.add(ui) + gu;
                    if cand < mu {
                        mu = cand;
                        meet = u;
                    }
                }
                let mut ei = *rev_off.add(ui) as usize;
                let e_end = *rev_off.add(ui + 1) as usize;
                while ei < e_end {
                    let e = *rev_edg.add(ei);
                    let vi = e.v as usize;
                    if *bs_ptr.add(vi) != b_sgen {
                        let nd = gu + e.w;
                        if nd < mu {
                            let unvis = *bst_ptr.add(vi) != b_gen;
                            if unvis || nd < *bd_ptr.add(vi) {
                                *bst_ptr.add(vi) = b_gen;
                                *bd_ptr.add(vi) = nd;
                                *bpr_ptr.add(vi) = u;
                                if *fst_ptr.add(vi) == f_gen {
                                    let cand = *fd_ptr.add(vi) + nd;
                                    if cand < mu {
                                        mu = cand;
                                        meet = e.v;
                                    }
                                }
                                let key_b = if USE_ALT {
                                    let (hf, hb) =
                                        prep_bi.as_ref().unwrap_unchecked().eval_both(e.v);
                                    if mu.is_finite() && nd + hb > mu + (mu.abs() * 1e-12 + 1e-12) {
                                        ei += 1;
                                        continue;
                                    }
                                    let p = 0.5 * (hb - hf);
                                    pos_to_ord64((nd + p + cb).max(0.0)).max(cur_k)
                                } else {
                                    pos_to_ord64(nd).max(cur_k)
                                };
                                bi_q.push(key_b, e.v);
                            }
                        }
                    }
                    ei += 1;
                }
            }
        }
    }

    if meet == NO_NODE {
        return Ok(None);
    }

    let mut path = reconstruct_forward(&ws.sp.pr, start, meet);
    let mut cur = ws.bi_sp.pr[meet as usize];
    while cur != NO_NODE {
        path.push(cur);
        cur = ws.bi_sp.pr[cur as usize];
    }
    Ok(Some((mu, path)))
}

#[inline(always)]
fn bidirectional_dial_int(
    ws: &mut Workspace,
    g: &BiCsrGraph,
    start: u32,
    goal: u32,
) -> Option<(f64, Vec<u32>)> {
    let nu = g.num_nodes() as usize;
    ws.ensure_capacity(nu);
    if ws.bi_dial2.is_none() {
        ws.bi_dial2 = Some(Box::new(Dial2::default()));
    }
    let Workspace {
        sp,
        bi_sp,
        dial2,
        bi_dial2,
        ..
    } = ws;
    let bi_d2 = bi_dial2.as_mut().unwrap();

    let f_gen = sp.next_gen(nu);
    let b_gen = bi_sp.next_gen(nu);
    dial2.prepare(g.fwd.dial_ring_size, 4096);
    bi_d2.prepare(g.rev.dial_ring_size, 4096);

    let si = start as usize;
    sp.stamp[si] = f_gen;
    sp.root[si] = 0;
    sp.pr[si] = NO_NODE;
    dial2.cur_q = 0;
    dial2.push_unchecked(start, 0);

    let ti = goal as usize;
    bi_sp.stamp[ti] = b_gen;
    bi_sp.root[ti] = 0;
    bi_sp.pr[ti] = NO_NODE;
    bi_d2.cur_q = 0;
    bi_d2.push_unchecked(goal, 0);

    let f_mask = dial2.ring_mask();
    let b_mask = bi_d2.ring_mask();
    let mut qf = 0u64;
    let mut qb = 0u64;
    let mut mu = u32::MAX;
    let mut meet = NO_NODE;

    loop {
        if qf + qb >= mu as u64 {
            break;
        }
        let expand_fwd = qf < qb || (qf == qb && dial2.live <= bi_d2.live);
        if expand_fwd {
            let slot = (qf as usize) & f_mask;
            let du = qf as u32;
            while let Some(u) = dial2.pop_slot(slot) {
                let ui = u as usize;
                unsafe {
                    if *sp.root.get_unchecked(ui) != du {
                        continue;
                    }
                    if *bi_sp.stamp.get_unchecked(ui) == b_gen {
                        let cand = du.saturating_add(*bi_sp.root.get_unchecked(ui));
                        if cand < mu {
                            mu = cand;
                            meet = u;
                        }
                    }
                    let mut ei = *g.fwd.offset.get_unchecked(ui) as usize;
                    let e_end = *g.fwd.offset.get_unchecked(ui + 1) as usize;
                    while ei < e_end {
                        let vw = *g.fwd.nbr_vw.get_unchecked(ei);
                        let (v, nd) = (vw as u32, du + (vw >> 32) as u32);
                        if nd < mu {
                            let vi = v as usize;
                            if *sp.stamp.get_unchecked(vi) != f_gen
                                || nd < *sp.root.get_unchecked(vi)
                            {
                                *sp.stamp.get_unchecked_mut(vi) = f_gen;
                                *sp.root.get_unchecked_mut(vi) = nd;
                                *sp.pr.get_unchecked_mut(vi) = u;
                                if *bi_sp.stamp.get_unchecked(vi) == b_gen {
                                    let cand = nd.saturating_add(*bi_sp.root.get_unchecked(vi));
                                    if cand < mu {
                                        mu = cand;
                                        meet = v;
                                    }
                                }
                                dial2.push_unchecked(v, nd as u64);
                            }
                        }
                        ei += 1;
                    }
                }
            }
            dial2.clear_slot_occ(slot);
            match dial2.next_occupied_q::<K_SIMD128>(slot) {
                Some(nq) => {
                    qf = nq;
                    dial2.cur_q = nq;
                }
                None => break,
            }
        } else {
            let slot = (qb as usize) & b_mask;
            let du = qb as u32;
            while let Some(u) = bi_d2.pop_slot(slot) {
                let ui = u as usize;
                unsafe {
                    if *bi_sp.root.get_unchecked(ui) != du {
                        continue;
                    }
                    if *sp.stamp.get_unchecked(ui) == f_gen {
                        let cand = (*sp.root.get_unchecked(ui)).saturating_add(du);
                        if cand < mu {
                            mu = cand;
                            meet = u;
                        }
                    }
                    let mut ei = *g.rev.offset.get_unchecked(ui) as usize;
                    let e_end = *g.rev.offset.get_unchecked(ui + 1) as usize;
                    while ei < e_end {
                        let vw = *g.rev.nbr_vw.get_unchecked(ei);
                        let (v, nd) = (vw as u32, du + (vw >> 32) as u32);
                        if nd < mu {
                            let vi = v as usize;
                            if *bi_sp.stamp.get_unchecked(vi) != b_gen
                                || nd < *bi_sp.root.get_unchecked(vi)
                            {
                                *bi_sp.stamp.get_unchecked_mut(vi) = b_gen;
                                *bi_sp.root.get_unchecked_mut(vi) = nd;
                                *bi_sp.pr.get_unchecked_mut(vi) = u;
                                if *sp.stamp.get_unchecked(vi) == f_gen {
                                    let cand = (*sp.root.get_unchecked(vi)).saturating_add(nd);
                                    if cand < mu {
                                        mu = cand;
                                        meet = v;
                                    }
                                }
                                bi_d2.push_unchecked(v, nd as u64);
                            }
                        }
                        ei += 1;
                    }
                }
            }
            bi_d2.clear_slot_occ(slot);
            match bi_d2.next_occupied_q::<K_SIMD128>(slot) {
                Some(nq) => {
                    qb = nq;
                    bi_d2.cur_q = nq;
                }
                None => break,
            }
        }
    }

    dial2.cleanup();
    bi_d2.cleanup();
    let _ = sp.next_gen(nu);

    if meet == NO_NODE {
        return None;
    }
    let mut path = reconstruct_forward(&sp.pr, start, meet);
    let mut cur = bi_sp.pr[meet as usize];
    while cur != NO_NODE {
        path.push(cur);
        cur = bi_sp.pr[cur as usize];
    }
    Some((mu as f64, path))
}

#[inline(always)]
fn sanitize_h(h: f64) -> f64 {
    if h > 0.0 && h.is_finite() {
        h
    } else {
        0.0
    }
}

fn reconstruct_forward(pr: &[u32], start: u32, target: u32) -> Vec<u32> {
    let mut path = Vec::new();
    let mut cur = target;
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
