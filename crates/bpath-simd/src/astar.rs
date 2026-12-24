use crate::error::BpathError;
use crate::graph::{reconstruct_path, CsrGraph, Edge, NO_NODE};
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

/// Forward and transposed reverse CSR adjacency for bidirectional search.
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
        Ok(Self::from_csr(CsrGraph::from_directed(n, arcs)?))
    }

    pub fn from_undirected<I: IntoIterator<Item = (u32, u32, f64)>>(
        n: u32,
        edges: I,
    ) -> Result<Self, BpathError> {
        let fwd = CsrGraph::from_undirected(n, edges)?;
        let rev = fwd.clone();
        Ok(Self { fwd, rev })
    }

    #[must_use]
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
            for &e in &fwd.edges[(fwd.offset[u] as usize)..(fwd.offset[u + 1] as usize)] {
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

/// Precomputed ALT landmark distance tables in vertex-major `[v * k + l]` layout.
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
    /// Selects up to `k` landmarks via farthest-point sampling and precomputes forward/reverse trees.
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

            let (mut mf, mut mt) = (0.0_f64, 0.0_f64);
            for v in 0..nu {
                let (df, dt) = (d_from[v], d_to[v]);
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
        let (ub, tb) = ((u as usize) * k, (goal as usize) * k);
        let mut acc = 0.0_f64;
        for i in 0..k {
            let tf = if self.from_l[tb + i].is_finite() {
                self.from_l[tb + i]
            } else {
                0.0
            };
            acc = acc
                .max(tf - self.from_l[ub + i])
                .max(self.to_l[ub + i].min(self.max_to[i]) - self.to_l[tb + i]);
        }
        acc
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
    #[inline]
    fn from_fn(k: usize, mut f: impl FnMut(usize) -> f64) -> Self {
        if k <= STACK_LM_CAP {
            let mut a = [0.0_f64; STACK_LM_CAP];
            for (i, slot) in a.iter_mut().take(k).enumerate() {
                *slot = f(i);
            }
            Self::Stack(a)
        } else {
            Self::Heap((0..k).map(f).collect())
        }
    }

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
        let tf = LmVec::from_fn(k, |i| {
            let df = lm.from_l[base + i];
            if df.is_finite() {
                df
            } else {
                0.0
            }
        });
        let tt = LmVec::from_fn(k, |i| lm.to_l[base + i]);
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
        let k = lm.k;
        let sb = (start as usize) * k;
        let sf = LmVec::from_fn(k, |i| lm.from_l[sb + i]);
        let st = LmVec::from_fn(k, |i| {
            let dt = lm.to_l[sb + i];
            if dt.is_finite() {
                dt
            } else {
                0.0
            }
        });
        Self {
            k,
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

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_both_tail(
    mut i: usize,
    k: usize,
    mut acc_f: f64,
    mut acc_b: f64,
    from_u: *const f64,
    to_u: *const f64,
    max_from: *const f64,
    max_to: *const f64,
    tf: *const f64,
    tt: *const f64,
    sf: *const f64,
    st: *const f64,
) -> (f64, f64) {
    unsafe {
        while i < k {
            let (fu, tu) = (*from_u.add(i), *to_u.add(i));
            acc_f = acc_f
                .max(*tf.add(i) - fu)
                .max(tu.min(*max_to.add(i)) - *tt.add(i));
            acc_b = acc_b
                .max(fu.min(*max_from.add(i)) - *sf.add(i))
                .max(*st.add(i) - tu);
            i += 1;
        }
        (acc_f, acc_b)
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
        let (mut best_f256, mut best_b256) = (_mm256_setzero_pd(), _mm256_setzero_pd());
        let mut i = 0usize;
        while i + 4 <= k {
            let (fu, tu) = (_mm256_loadu_pd(from_u.add(i)), _mm256_loadu_pd(to_u.add(i)));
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
            let (fu, tu) = (_mm_loadu_pd(from_u.add(i)), _mm_loadu_pd(to_u.add(i)));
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
        let acc_f = _mm_cvtsd_f64(_mm_max_sd(bf128, _mm_unpackhi_pd(bf128, bf128)));
        let acc_b = _mm_cvtsd_f64(_mm_max_sd(bb128, _mm_unpackhi_pd(bb128, bb128)));
        eval_both_tail(
            i, k, acc_f, acc_b, from_u, to_u, max_from, max_to, tf, tt, sf, st,
        )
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
            let (mut best_f, mut best_b) = (_mm_setzero_pd(), _mm_setzero_pd());
            let mut i = 0usize;
            while i + 2 <= k {
                let (fu, tu) = (_mm_loadu_pd(from_u.add(i)), _mm_loadu_pd(to_u.add(i)));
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
            let acc_f = _mm_cvtsd_f64(_mm_max_sd(best_f, _mm_unpackhi_pd(best_f, best_f)));
            let acc_b = _mm_cvtsd_f64(_mm_max_sd(best_b, _mm_unpackhi_pd(best_b, best_b)));
            return eval_both_tail(
                i, k, acc_f, acc_b, from_u, to_u, max_from, max_to, tf, tt, sf, st,
            );
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        unsafe {
            let (mut best_f, mut best_b) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
            let mut i = 0usize;
            while i + 2 <= k {
                let (fu, tu) = (vld1q_f64(from_u.add(i)), vld1q_f64(to_u.add(i)));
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
            return eval_both_tail(
                i,
                k,
                vmaxvq_f64(best_f),
                vmaxvq_f64(best_b),
                from_u,
                to_u,
                max_from,
                max_to,
                tf,
                tt,
                sf,
                st,
            );
        }
    }
    #[allow(unreachable_code)]
    unsafe {
        eval_both_tail(
            0, k, 0.0, 0.0, from_u, to_u, max_from, max_to, tf, tt, sf, st,
        )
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
        let mut best128 = _mm_max_pd(
            _mm256_castpd256_pd128(best256),
            _mm256_extractf128_pd::<1>(best256),
        );
        if i + 2 <= k {
            let nu = _mm_loadu_pd(neg_u.add(i));
            let pu = _mm_min_pd(_mm_loadu_pd(pos_u.add(i)), _mm_loadu_pd(cap_pos.add(i)));
            let b1 = _mm_sub_pd(_mm_loadu_pd(fin_ref.add(i)), nu);
            let b2 = _mm_sub_pd(pu, _mm_loadu_pd(any_ref.add(i)));
            best128 = _mm_max_pd(best128, _mm_max_pd(b1, b2));
            i += 2;
        }
        let mut acc = _mm_cvtsd_f64(_mm_max_sd(best128, _mm_unpackhi_pd(best128, best128)));
        if i < k {
            acc = acc
                .max(*fin_ref.add(i) - *neg_u.add(i))
                .max((*pos_u.add(i)).min(*cap_pos.add(i)) - *any_ref.add(i));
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
            let mut best = _mm_setzero_pd();
            let mut i = 0usize;
            while i + 2 <= k {
                let nu = _mm_loadu_pd(neg_u.add(i));
                let pu = _mm_min_pd(_mm_loadu_pd(pos_u.add(i)), _mm_loadu_pd(cap_pos.add(i)));
                let b1 = _mm_sub_pd(_mm_loadu_pd(fin_ref.add(i)), nu);
                let b2 = _mm_sub_pd(pu, _mm_loadu_pd(any_ref.add(i)));
                best = _mm_max_pd(best, _mm_max_pd(b1, b2));
                i += 2;
            }
            let mut acc = _mm_cvtsd_f64(_mm_max_sd(best, _mm_unpackhi_pd(best, best)));
            while i < k {
                acc = acc
                    .max(*fin_ref.add(i) - *neg_u.add(i))
                    .max((*pos_u.add(i)).min(*cap_pos.add(i)) - *any_ref.add(i));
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
                acc = acc
                    .max(*fin_ref.add(i) - *neg_u.add(i))
                    .max((*pos_u.add(i)).min(*cap_pos.add(i)) - *any_ref.add(i));
                i += 1;
            }
            return acc;
        }
    }
    #[allow(unreachable_code)]
    unsafe {
        let mut acc = 0.0_f64;
        for i in 0..k {
            acc = acc
                .max(*fin_ref.add(i) - *neg_u.add(i))
                .max((*pos_u.add(i)).min(*cap_pos.add(i)) - *any_ref.add(i));
        }
        acc
    }
}

/// Goal-directed A\* shortest path assuming a consistent `heuristic`.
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

    let k0 = pos_to_ord64(sanitize_h(heuristic(start)));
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
                return Ok(Some((gu, reconstruct_path(&ws.sp.pr, start, goal))));
            }
            let mut ei = *off_ptr.add(ui) as usize;
            let e_end = *off_ptr.add(ui + 1) as usize;
            while ei < e_end {
                let e = *edg_ptr.add(ei);
                let vi = e.v as usize;
                if *s_ptr.add(vi) != s_gen {
                    let nd = gu + e.w;
                    if *st_ptr.add(vi) != sp_gen || nd < *d_ptr.add(vi) {
                        *st_ptr.add(vi) = sp_gen;
                        *d_ptr.add(vi) = nd;
                        *pr_ptr.add(vi) = u;
                        let hv = if e.v == goal {
                            0.0
                        } else {
                            sanitize_h(heuristic(e.v))
                        };
                        ws.radix16.push(pos_to_ord64(nd + hv).max(cur_k), e.v);
                    }
                }
                ei += 1;
            }
        }
    }
    Ok(None)
}

/// Unidirectional ALT shortest path using precomputed [`Landmarks`].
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

/// Bidirectional shortest path over [`BiCsrGraph`].
pub fn shortest_path_bidirectional(
    ws: &mut Workspace,
    g: &BiCsrGraph,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    bidirectional_dispatch::<false>(ws, g, None, start, goal)
}

/// Bidirectional ALT shortest path using symmetric Goldberg-Harrelson landmark potentials
/// and full-strength lower-bound branch pruning.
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
    let (cf, cb) = ((-pf_start).max(0.0), (-pb_goal).max(0.0));
    let kf0 = pos_to_ord64((pf_start + cf).max(0.0));
    let kb0 = pos_to_ord64((pb_goal + cb).max(0.0));

    let (si, ti) = (start as usize, goal as usize);
    ws.sp.stamp[si] = f_gen;
    ws.sp.d[si] = 0.0;
    ws.sp.pr[si] = NO_NODE;
    ws.bi_sp.stamp[ti] = b_gen;
    ws.bi_sp.d[ti] = 0.0;
    ws.bi_sp.pr[ti] = NO_NODE;

    ws.radix16.clear(kf0);
    ws.radix16.push(kf0, start);
    let bi_q = ws.bi_radix16.as_mut().unwrap();
    bi_q.clear(kb0);
    bi_q.push(kb0, goal);

    let (fs_ptr, bs_ptr) = (
        ws.settled.stamp.as_mut_ptr(),
        ws.bi_settled.stamp.as_mut_ptr(),
    );
    let (fst_ptr, bst_ptr) = (ws.sp.stamp.as_mut_ptr(), ws.bi_sp.stamp.as_mut_ptr());
    let (fd_ptr, bd_ptr) = (ws.sp.d.as_mut_ptr(), ws.bi_sp.d.as_mut_ptr());
    let (fpr_ptr, bpr_ptr) = (ws.sp.pr.as_mut_ptr(), ws.bi_sp.pr.as_mut_ptr());
    let (fwd_off, fwd_edg) = (g.fwd.offset.as_ptr(), g.fwd.edges.as_ptr());
    let (rev_off, rev_edg) = (g.rev.offset.as_ptr(), g.rev.edges.as_ptr());

    let mut mu = f64::INFINITY;
    let mut meet = NO_NODE;
    let (mut cur_f, mut cur_b) = (None, None);

    macro_rules! step_side {
        ($cur_k:expr, $u:expr, $s_ptr:expr, $sgen:expr, $st_ptr:expr, $gen:expr, $d_ptr:expr, $pr_ptr:expr, $o_st:expr, $o_gen:expr, $o_d:expr, $off:expr, $edg:expr, $q:expr, $c_off:expr, $is_fwd:expr) => {{
            let (cur_k, u) = ($cur_k, $u);
            let ui = u as usize;
            unsafe {
                *$s_ptr.add(ui) = $sgen;
                let gu = *$d_ptr.add(ui);
                if *$o_st.add(ui) == $o_gen {
                    let cand = gu + *$o_d.add(ui);
                    if cand < mu {
                        mu = cand;
                        meet = u;
                    }
                }
                let mut ei = *$off.add(ui) as usize;
                let e_end = *$off.add(ui + 1) as usize;
                while ei < e_end {
                    let e = *$edg.add(ei);
                    let vi = e.v as usize;
                    if *$s_ptr.add(vi) != $sgen {
                        let nd = gu + e.w;
                        if nd < mu && (*$st_ptr.add(vi) != $gen || nd < *$d_ptr.add(vi)) {
                            *$st_ptr.add(vi) = $gen;
                            *$d_ptr.add(vi) = nd;
                            *$pr_ptr.add(vi) = u;
                            if *$o_st.add(vi) == $o_gen {
                                let cand = nd + *$o_d.add(vi);
                                if cand < mu {
                                    mu = cand;
                                    meet = e.v;
                                }
                            }
                            let key = if USE_ALT {
                                let (hf, hb) = prep_bi.as_ref().unwrap_unchecked().eval_both(e.v);
                                let (h_dir, p) = if $is_fwd {
                                    (hf, 0.5 * (hf - hb))
                                } else {
                                    (hb, 0.5 * (hb - hf))
                                };
                                if mu.is_finite() && nd + h_dir > mu + (mu.abs() * 1e-12 + 1e-12) {
                                    ei += 1;
                                    continue;
                                }
                                pos_to_ord64((nd + p + $c_off).max(0.0)).max(cur_k)
                            } else {
                                pos_to_ord64(nd).max(cur_k)
                            };
                            $q.push(key, e.v);
                        }
                    }
                    ei += 1;
                }
            }
        }};
    }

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
            step_side!(
                cur_k, u, fs_ptr, f_sgen, fst_ptr, f_gen, fd_ptr, fpr_ptr, bst_ptr, b_gen, bd_ptr,
                fwd_off, fwd_edg, ws.radix16, cf, true
            );
        } else {
            let (cur_k, u) = unsafe { cur_b.take().unwrap_unchecked() };
            step_side!(
                cur_k, u, bs_ptr, b_sgen, bst_ptr, b_gen, bd_ptr, bpr_ptr, fst_ptr, f_gen, fd_ptr,
                rev_off, rev_edg, bi_q, cb, false
            );
        }
    }

    if meet == NO_NODE {
        return Ok(None);
    }

    let mut path = reconstruct_path(&ws.sp.pr, start, meet);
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

    let (f_gen, b_gen) = (sp.next_gen(nu), bi_sp.next_gen(nu));
    dial2.prepare(g.fwd.dial_ring_size, 4096);
    bi_d2.prepare(g.rev.dial_ring_size, 4096);

    let (si, ti) = (start as usize, goal as usize);
    sp.stamp[si] = f_gen;
    sp.root[si] = 0;
    sp.pr[si] = NO_NODE;
    dial2.cur_q = 0;
    dial2.push_unchecked(start, 0);

    bi_sp.stamp[ti] = b_gen;
    bi_sp.root[ti] = 0;
    bi_sp.pr[ti] = NO_NODE;
    bi_d2.cur_q = 0;
    bi_d2.push_unchecked(goal, 0);

    let (f_mask, b_mask) = (dial2.ring_mask(), bi_d2.ring_mask());
    let (mut qf, mut qb) = (0u64, 0u64);
    let mut mu = u32::MAX;
    let mut meet = NO_NODE;

    macro_rules! step_dial {
        ($q:ident, $mask:expr, $d2:expr, $own:expr, $ogen:expr, $oth:expr, $tgen:expr, $gr:expr) => {{
            let slot = ($q as usize) & $mask;
            let du = $q as u32;
            while let Some(u) = $d2.pop_slot(slot) {
                let ui = u as usize;
                unsafe {
                    if *$own.root.get_unchecked(ui) != du {
                        continue;
                    }
                    if *$oth.stamp.get_unchecked(ui) == $tgen {
                        let cand = du.saturating_add(*$oth.root.get_unchecked(ui));
                        if cand < mu {
                            mu = cand;
                            meet = u;
                        }
                    }
                    let mut ei = *$gr.offset.get_unchecked(ui) as usize;
                    let e_end = *$gr.offset.get_unchecked(ui + 1) as usize;
                    while ei < e_end {
                        let vw = *$gr.nbr_vw.get_unchecked(ei);
                        let (v, nd) = (vw as u32, du + (vw >> 32) as u32);
                        if nd < mu {
                            let vi = v as usize;
                            if *$own.stamp.get_unchecked(vi) != $ogen
                                || nd < *$own.root.get_unchecked(vi)
                            {
                                *$own.stamp.get_unchecked_mut(vi) = $ogen;
                                *$own.root.get_unchecked_mut(vi) = nd;
                                *$own.pr.get_unchecked_mut(vi) = u;
                                if *$oth.stamp.get_unchecked(vi) == $tgen {
                                    let cand = nd.saturating_add(*$oth.root.get_unchecked(vi));
                                    if cand < mu {
                                        mu = cand;
                                        meet = v;
                                    }
                                }
                                $d2.push_unchecked(v, nd as u64);
                            }
                        }
                        ei += 1;
                    }
                }
            }
            $d2.clear_slot_occ(slot);
            match $d2.next_occupied_q::<K_SIMD128>(slot) {
                Some(nq) => {
                    $q = nq;
                    $d2.cur_q = nq;
                }
                None => break,
            }
        }};
    }

    loop {
        if qf + qb >= mu as u64 {
            break;
        }
        if qf < qb || (qf == qb && dial2.live <= bi_d2.live) {
            step_dial!(qf, f_mask, dial2, sp, f_gen, bi_sp, b_gen, g.fwd);
        } else {
            step_dial!(qb, b_mask, bi_d2, bi_sp, b_gen, sp, f_gen, g.rev);
        }
    }

    dial2.cleanup();
    bi_d2.cleanup();
    // Advance sp.gen so sparse_node ignores temporary u32 distances written to sp.root.
    let _ = sp.next_gen(nu);

    if meet == NO_NODE {
        return None;
    }
    let mut path = reconstruct_path(&sp.pr, start, meet);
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
