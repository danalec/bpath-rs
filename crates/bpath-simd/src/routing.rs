//! Real-world road-network routing extensions over monotone `Radix16` with runtime `BMI1/BMI2`
//! whole-solver codegen dispatch:
//! - **FIFO Time-Dependent Routing**: [`PiecewiseLinearProfile`], [`solve_time_dependent`], and
//!   [`shortest_path_time_dependent`] for exact earliest-arrival paths under rush-hour / periodic
//!   congestion schedules satisfying the non-overtaking (FIFO) property.
//! - **Edge-Based Turn Restrictions & Penalties**: [`TurnRule`], [`TurnTable`], and
//!   [`shortest_path_with_turns`] solving directly over CSR arc states `0..m` with zero line-graph
//!   memory blowup and sublinear `O(|E_visited|)` generation-stamped workspace buffers.

use crate::error::BpathError;
use crate::graph::{CsrGraph, NO_NODE};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::queue::{K_AVX2, K_AVX512};
use crate::solver::{max_supported_tier, Executor, SolveResult};
use crate::workspace::Workspace;
use alloc::{vec, vec::Vec};

const TWO_POW_52: f64 = 4_503_599_627_370_496.0;

#[inline(always)]
fn pos_to_ord64(x: f64) -> u64 {
    (x + 0.0).to_bits()
}

/// Pure-`core` (`#![no_std]`, zero `libm`/`fmod`) modulo `t mod period` into `[0.0, period)`.
#[inline(always)]
fn rem_period(t: f64, period: f64) -> f64 {
    let q = t / period;
    if (0.0..TWO_POW_52).contains(&q) {
        let k = (q as u64) as f64;
        let mut r = t - k * period;
        if r >= period {
            r -= period;
        } else if r < 0.0 {
            r = 0.0;
        }
        r
    } else if (-TWO_POW_52..0.0).contains(&q) {
        let k = (q as i64) as f64;
        let mut r = t - k * period;
        if r < 0.0 {
            r += period;
            if r >= period {
                r = 0.0;
            }
        }
        r
    } else {
        0.0
    }
}

/// Validated FIFO (First-In-First-Out / non-overtaking) piecewise-linear travel-time profile
/// `tau(t)` with optional periodic wrap-around (e.g., `period = Some(86_400.0)` for 24-hour traffic).
#[derive(Debug, Clone, PartialEq)]
pub struct PiecewiseLinearProfile {
    pts: Vec<(f64, f64)>,
    period: Option<f64>,
}

impl PiecewiseLinearProfile {
    /// Construct and validate a [`PiecewiseLinearProfile`] from `(timestamp, travel_time)` breakpoints.
    pub fn new<I: IntoIterator<Item = (f64, f64)>>(
        points: I,
        period: Option<f64>,
    ) -> Result<Self, BpathError> {
        if let Some(p) = period {
            if !p.is_finite() || p <= 0.0 {
                return Err(BpathError::InvalidWeight);
            }
        }
        let mut pts: Vec<(f64, f64)> = points.into_iter().collect();
        if pts.is_empty() {
            return Err(BpathError::InvalidWeight);
        }
        for &(t, w) in &pts {
            if !t.is_finite() || !w.is_finite() || w < 0.0 {
                return Err(BpathError::InvalidWeight);
            }
            if let Some(p) = period {
                if t < 0.0 || t > p {
                    return Err(BpathError::InvalidWeight);
                }
            }
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        for pair in pts.windows(2) {
            let (t0, w0) = pair[0];
            let (t1, w1) = pair[1];
            let dt = t1 - t0;
            if dt <= 0.0 {
                return Err(BpathError::InvalidWeight);
            }
            if (w1 - w0) + dt < -1e-12 * dt.max(1.0) {
                return Err(BpathError::InvalidWeight);
            }
        }
        if let Some(p) = period {
            let (t_first, w_first) = pts[0];
            let (t_last, w_last) = pts[pts.len() - 1];
            let wrap_dt = (p - t_last) + t_first;
            if (w_first - w_last) + wrap_dt < -1e-12 * wrap_dt.max(1.0) {
                return Err(BpathError::InvalidWeight);
            }
        }
        Ok(Self { pts, period })
    }

    #[must_use]
    #[inline]
    pub fn breakpoints(&self) -> &[(f64, f64)] {
        &self.pts
    }

    #[must_use]
    #[inline]
    pub fn period(&self) -> Option<f64> {
        self.period
    }

    /// Evaluate travel time `tau(depart_t)` at departure timestamp `depart_t`.
    #[must_use]
    #[inline]
    pub fn eval(&self, depart_t: f64) -> f64 {
        let len = self.pts.len();
        if len == 1 {
            return self.pts[0].1;
        }
        if let Some(p) = self.period {
            let t = rem_period(depart_t, p);
            let (t_first, w_first) = self.pts[0];
            let (t_last, w_last) = self.pts[len - 1];
            if t >= t_last || t < t_first {
                let wrap_dt = (p - t_last) + t_first;
                if wrap_dt <= 0.0 {
                    return w_first;
                }
                let elapsed = if t >= t_last {
                    t - t_last
                } else {
                    (p - t_last) + t
                };
                return (w_last + (w_first - w_last) * (elapsed / wrap_dt)).max(0.0);
            }
            let idx = self.pts.partition_point(|&(pt, _)| pt <= t);
            if idx == 0 {
                return w_first;
            }
            if idx >= len {
                return w_last;
            }
            let (t0, w0) = self.pts[idx - 1];
            let (t1, w1) = self.pts[idx];
            (w0 + (w1 - w0) * ((t - t0) / (t1 - t0))).max(0.0)
        } else {
            if depart_t <= self.pts[0].0 {
                return self.pts[0].1;
            }
            let last = self.pts[len - 1];
            if depart_t >= last.0 {
                return last.1;
            }
            let idx = self.pts.partition_point(|&(pt, _)| pt <= depart_t);
            let (t0, w0) = self.pts[idx - 1];
            let (t1, w1) = self.pts[idx];
            (w0 + (w1 - w0) * ((depart_t - t0) / (t1 - t0))).max(0.0)
        }
    }
}

/// Multi-source FIFO time-dependent earliest-arrival solver over `Radix16`.
pub fn solve_time_dependent(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    departure_time: f64,
    travel_time_fn: impl FnMut(usize, f64) -> f64,
    arrival_out: &mut [f64],
    pr_out: Option<&mut [u32]>,
) -> Result<SolveResult, BpathError> {
    let _tier = max_supported_tier();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if _tier == K_AVX512 || _tier == K_AVX2 {
        // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
        return unsafe {
            solve_td_avx2(
                ws,
                g,
                seeds,
                departure_time,
                travel_time_fn,
                arrival_out,
                pr_out,
            )
        };
    }
    solve_td_core(
        ws,
        g,
        seeds,
        departure_time,
        travel_time_fn,
        arrival_out,
        pr_out,
    )
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn solve_td_avx2(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    departure_time: f64,
    travel_time_fn: impl FnMut(usize, f64) -> f64,
    arrival_out: &mut [f64],
    pr_out: Option<&mut [u32]>,
) -> Result<SolveResult, BpathError> {
    solve_td_core(
        ws,
        g,
        seeds,
        departure_time,
        travel_time_fn,
        arrival_out,
        pr_out,
    )
}

#[inline(always)]
fn solve_td_core(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    departure_time: f64,
    mut travel_time_fn: impl FnMut(usize, f64) -> f64,
    arrival_out: &mut [f64],
    mut pr_out: Option<&mut [u32]>,
) -> Result<SolveResult, BpathError> {
    if seeds.is_empty() {
        return Err(BpathError::NoSeeds);
    }
    if !departure_time.is_finite() || departure_time < 0.0 {
        return Err(BpathError::InvalidSeedPotentials);
    }
    let n = g.num_nodes();
    let nu = n as usize;
    if arrival_out.len() < nu {
        return Err(BpathError::VertexOutOfBounds);
    }
    if let Some(ref pr) = pr_out {
        if pr.len() < nu {
            return Err(BpathError::VertexOutOfBounds);
        }
    }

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

    arrival_out[..nu].fill(f64::INFINITY);
    if let Some(ref mut pr) = pr_out {
        pr[..nu].fill(NO_NODE);
    }

    let s_gen = ws.settled.next(nu);
    let k0 = pos_to_ord64(departure_time);
    ws.radix16.clear(k0);
    for &s in seeds {
        arrival_out[s as usize] = departure_time;
        ws.radix16.push(k0, s);
    }

    let mut settled_count = 0u32;
    let mut boundary = departure_time;
    let s_ptr = ws.settled.stamp.as_mut_ptr();
    let off_ptr = g.offset.as_ptr();
    let edg_ptr = g.edges.as_ptr();

    while let Some((cur_k, u)) = ws
        .radix16
        .pop_unsettled(|v| unsafe { *s_ptr.add(v as usize) != s_gen })
    {
        let ui = u as usize;
        unsafe {
            *s_ptr.add(ui) = s_gen;
            settled_count += 1;
            let arr_u = *arrival_out.get_unchecked(ui);
            boundary = arr_u;

            let mut ei = *off_ptr.add(ui) as usize;
            let e_end = *off_ptr.add(ui + 1) as usize;
            while ei < e_end {
                let e = *edg_ptr.add(ei);
                let vi = e.v as usize;
                if *s_ptr.add(vi) != s_gen {
                    let tt = travel_time_fn(ei, arr_u);
                    if tt.is_nan() || tt < 0.0 {
                        return Err(BpathError::InvalidWeight);
                    }
                    if tt.is_finite() {
                        let arr_v = arr_u + tt;
                        if arr_v < *arrival_out.get_unchecked(vi) {
                            *arrival_out.get_unchecked_mut(vi) = arr_v;
                            if let Some(ref mut pr) = pr_out {
                                *pr.get_unchecked_mut(vi) = u;
                            }
                            let kv = pos_to_ord64(arr_v).max(cur_k);
                            ws.radix16.push(kv, e.v);
                        }
                    }
                }
                ei += 1;
            }
        }
    }

    Ok(SolveResult {
        settled_count,
        boundary,
        executor_used: Executor::Radix16,
        early_stopped: false,
    })
}

/// Sublinear generation-stamped point-to-point FIFO time-dependent earliest-arrival path.
pub fn shortest_path_time_dependent(
    ws: &mut Workspace,
    g: &CsrGraph,
    start: u32,
    goal: u32,
    departure_time: f64,
    travel_time_fn: impl FnMut(usize, f64) -> f64,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    let _tier = max_supported_tier();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if _tier == K_AVX512 || _tier == K_AVX2 {
        // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
        return unsafe { sp_td_avx2(ws, g, start, goal, departure_time, travel_time_fn) };
    }
    sp_td_core(ws, g, start, goal, departure_time, travel_time_fn)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn sp_td_avx2(
    ws: &mut Workspace,
    g: &CsrGraph,
    start: u32,
    goal: u32,
    departure_time: f64,
    travel_time_fn: impl FnMut(usize, f64) -> f64,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    sp_td_core(ws, g, start, goal, departure_time, travel_time_fn)
}

#[inline(always)]
fn sp_td_core(
    ws: &mut Workspace,
    g: &CsrGraph,
    start: u32,
    goal: u32,
    departure_time: f64,
    mut travel_time_fn: impl FnMut(usize, f64) -> f64,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    let n = g.num_nodes();
    if start >= n {
        return Err(BpathError::BadSource(start));
    }
    if goal >= n {
        return Err(BpathError::BadTarget(goal));
    }
    if !departure_time.is_finite() || departure_time < 0.0 {
        return Err(BpathError::InvalidSeedPotentials);
    }
    if start == goal {
        return Ok(Some((departure_time, vec![start])));
    }

    let nu = n as usize;
    ws.ensure_capacity(nu);
    let sp_gen = ws.sp.next_gen(nu);
    let s_gen = ws.settled.next(nu);

    let k0 = pos_to_ord64(departure_time);
    let si = start as usize;
    ws.sp.stamp[si] = sp_gen;
    ws.sp.d[si] = departure_time;
    ws.sp.pr[si] = NO_NODE;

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
            let arr_u = *d_ptr.add(ui);
            if u == goal {
                let mut path = Vec::new();
                let mut cur = goal;
                loop {
                    path.push(cur);
                    if cur == start {
                        break;
                    }
                    cur = *pr_ptr.add(cur as usize);
                    if cur == NO_NODE {
                        break;
                    }
                }
                path.reverse();
                return Ok(Some((arr_u, path)));
            }

            let mut ei = *off_ptr.add(ui) as usize;
            let e_end = *off_ptr.add(ui + 1) as usize;
            while ei < e_end {
                let e = *edg_ptr.add(ei);
                let vi = e.v as usize;
                if *s_ptr.add(vi) != s_gen {
                    let tt = travel_time_fn(ei, arr_u);
                    if tt.is_nan() || tt < 0.0 {
                        return Err(BpathError::InvalidWeight);
                    }
                    if tt.is_finite() {
                        let arr_v = arr_u + tt;
                        let unvis = *st_ptr.add(vi) != sp_gen;
                        if unvis || arr_v < *d_ptr.add(vi) {
                            *st_ptr.add(vi) = sp_gen;
                            *d_ptr.add(vi) = arr_v;
                            *pr_ptr.add(vi) = u;
                            let kv = pos_to_ord64(arr_v).max(cur_k);
                            ws.radix16.push(kv, e.v);
                        }
                    }
                }
                ei += 1;
            }
        }
    }
    Ok(None)
}

/// Vertex-triple `(u -> v -> w)` intersection turn rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnRule {
    pub u: u32,
    pub v: u32,
    pub w: u32,
    pub penalty: f64,
}

impl TurnRule {
    #[must_use]
    #[inline]
    pub const fn forbidden(u: u32, v: u32, w: u32) -> Self {
        Self {
            u,
            v,
            w,
            penalty: f64::INFINITY,
        }
    }

    #[must_use]
    #[inline]
    pub const fn penalty(u: u32, v: u32, w: u32, penalty: f64) -> Self {
        Self { u, v, w, penalty }
    }
}

/// Compact sorted table of intersection [`TurnRule`]s plus an optional global U-turn `(u -> v -> u)` penalty.
#[derive(Debug, Clone)]
pub struct TurnTable {
    rules: Vec<TurnRule>,
    u_turn_penalty: f64,
}

impl TurnTable {
    pub fn new<I: IntoIterator<Item = TurnRule>>(
        rules: I,
        u_turn_penalty: f64,
    ) -> Result<Self, BpathError> {
        if u_turn_penalty.is_nan() || u_turn_penalty < 0.0 {
            return Err(BpathError::InvalidWeight);
        }
        let mut raw: Vec<TurnRule> = rules.into_iter().collect();
        for r in &raw {
            if r.penalty.is_nan() || r.penalty < 0.0 {
                return Err(BpathError::InvalidWeight);
            }
        }
        raw.sort_by_key(|r| (r.u, r.v, r.w));
        let mut dedup: Vec<TurnRule> = Vec::with_capacity(raw.len());
        for r in raw {
            if let Some(last) = dedup.last_mut() {
                if (last.u, last.v, last.w) == (r.u, r.v, r.w) {
                    if r.penalty > last.penalty {
                        last.penalty = r.penalty;
                    }
                    continue;
                }
            }
            dedup.push(r);
        }
        Ok(Self {
            rules: dedup,
            u_turn_penalty,
        })
    }

    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    #[must_use]
    #[inline]
    pub fn u_turn_penalty(&self) -> f64 {
        self.u_turn_penalty
    }

    #[must_use]
    #[inline]
    pub fn penalty(&self, u: u32, v: u32, w: u32) -> f64 {
        let key = (u, v, w);
        if let Ok(idx) = self.rules.binary_search_by_key(&key, |r| (r.u, r.v, r.w)) {
            return self.rules[idx].penalty;
        }
        if u == w {
            self.u_turn_penalty
        } else {
            0.0
        }
    }
}

/// Edge-based (arc-state) point-to-point shortest path honoring [`TurnTable`] restrictions and
/// penalties directly over `g`'s `m` CSR arcs without materializing an `O(m * deg)` line graph.
pub fn shortest_path_with_turns(
    ws: &mut Workspace,
    g: &CsrGraph,
    turns: &TurnTable,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    let _tier = max_supported_tier();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if _tier == K_AVX512 || _tier == K_AVX2 {
        // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
        return unsafe { sp_turns_avx2(ws, g, turns, start, goal) };
    }
    sp_turns_core(ws, g, turns, start, goal)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn sp_turns_avx2(
    ws: &mut Workspace,
    g: &CsrGraph,
    turns: &TurnTable,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    sp_turns_core(ws, g, turns, start, goal)
}

#[inline(always)]
fn sp_turns_core(
    ws: &mut Workspace,
    g: &CsrGraph,
    turns: &TurnTable,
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
    let m = g.num_arcs();
    if m == 0 {
        return Ok(None);
    }

    let b_gen = ws.bi_sp.next_gen(m);
    let s_gen = ws.bi_settled.next(m);
    ws.radix16.clear(0);

    let init_range = g.arc_range(start);
    if init_range.is_empty() {
        return Ok(None);
    }
    for ei in init_range {
        let e = g.edges[ei];
        ws.bi_sp.stamp[ei] = b_gen;
        ws.bi_sp.d[ei] = e.w;
        ws.bi_sp.pr[ei] = NO_NODE;
        ws.bi_sp.root[ei] = start;
        ws.radix16.push(pos_to_ord64(e.w), ei as u32);
    }

    let s_ptr = ws.bi_settled.stamp.as_mut_ptr();
    let st_ptr = ws.bi_sp.stamp.as_mut_ptr();
    let d_ptr = ws.bi_sp.d.as_mut_ptr();
    let pr_ptr = ws.bi_sp.pr.as_mut_ptr();
    let tail_ptr = ws.bi_sp.root.as_mut_ptr();
    let off_ptr = g.offset.as_ptr();
    let edg_ptr = g.edges.as_ptr();

    while let Some((cur_k, e_in_u32)) = ws
        .radix16
        .pop_unsettled(|ei| unsafe { *s_ptr.add(ei as usize) != s_gen })
    {
        let e_in = e_in_u32 as usize;
        unsafe {
            *s_ptr.add(e_in) = s_gen;
            let cost_in = *d_ptr.add(e_in);
            let v = (*edg_ptr.add(e_in)).v;
            if v == goal {
                let mut path = Vec::new();
                path.push(goal);
                let mut cur_e = e_in_u32;
                while cur_e != NO_NODE {
                    let ci = cur_e as usize;
                    path.push(*tail_ptr.add(ci));
                    cur_e = *pr_ptr.add(ci);
                }
                path.reverse();
                return Ok(Some((cost_in, path)));
            }

            let u = *tail_ptr.add(e_in);
            let vi = v as usize;
            let mut e_out = *off_ptr.add(vi) as usize;
            let e_end = *off_ptr.add(vi + 1) as usize;
            while e_out < e_end {
                if *s_ptr.add(e_out) != s_gen {
                    let edge_out = *edg_ptr.add(e_out);
                    let pen = turns.penalty(u, v, edge_out.v);
                    if pen.is_finite() {
                        let nd = cost_in + pen + edge_out.w;
                        let unvis = *st_ptr.add(e_out) != b_gen;
                        if unvis || nd < *d_ptr.add(e_out) {
                            *st_ptr.add(e_out) = b_gen;
                            *d_ptr.add(e_out) = nd;
                            *pr_ptr.add(e_out) = e_in_u32;
                            *tail_ptr.add(e_out) = v;
                            let k_out = pos_to_ord64(nd).max(cur_k);
                            ws.radix16.push(k_out, e_out as u32);
                        }
                    }
                }
                e_out += 1;
            }
        }
    }
    Ok(None)
}
