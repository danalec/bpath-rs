use crate::error::BpathError;
use crate::graph::{is_exact_int, CsrGraph, NO_NODE};
use crate::queue::{
    f64_to_ord64, ord64_to_f64, K_AVX2, K_AVX512, K_SCALAR, K_SIMD128, K_SWAR, K_SWAR_PIPE,
};
use crate::workspace::{SparseBuffers, Workspace};
use alloc::{vec, vec::Vec};
use core::sync::atomic::{AtomicU8, Ordering};

const SMALL_N_CUTOFF: u32 = 2048;
const SMALL_K_CUTOFF: u32 = 64;
const RADIX2_N_CUTOFF: u32 = 2_000_000;
const TWO_POW_50: f64 = 1_125_899_906_842_624.0;
const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Executor {
    #[default]
    Auto,
    Heap4,
    Dial2,
    Radix16,
    Radix2,
}

impl Executor {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Heap4 => "heap4",
            Self::Dial2 => "dial2",
            Self::Radix16 => "radix16",
            Self::Radix2 => "radix2",
        }
    }
}

const TIER_UNINIT: u8 = 0xFF;
static DETECTED_TIER: AtomicU8 = AtomicU8::new(TIER_UNINIT);

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(feature = "std")))]
#[target_feature(enable = "xsave")]
unsafe fn x86_read_xcr0() -> u64 {
    // SAFETY: caller verified CPUID.01H:ECX.OSXSAVE[bit 27] == 1.
    unsafe { core::arch::x86_64::_xgetbv(0) }
}

#[cold]
#[inline(never)]
fn detect_tier_slow() -> u8 {
    let tier = {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            #[cfg(feature = "std")]
            {
                let bmi =
                    std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2");
                let avx2 = bmi && std::is_x86_feature_detected!("avx2");
                let avx512 = avx2
                    && std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512cd")
                    && std::is_x86_feature_detected!("avx512dq")
                    && std::is_x86_feature_detected!("avx512vl");
                if avx512 {
                    K_AVX512
                } else if avx2 {
                    K_AVX2
                } else {
                    K_SIMD128
                }
            }
            #[cfg(not(feature = "std"))]
            {
                // Pure-core (#![no_std]) architectural CPUID + OSXSAVE + XGETBV(0) detection.
                use core::arch::x86_64::{__cpuid, __cpuid_count};
                // SAFETY: x86_64 always supports CPUID; _xgetbv(0) is guarded by OSXSAVE (ECX bit 27).
                unsafe {
                    let leaf0 = __cpuid(0);
                    let leaf1 = __cpuid(1);
                    let osxsave = (leaf1.ecx & (1 << 27)) != 0;
                    let avx_bit = (leaf1.ecx & (1 << 28)) != 0;
                    if leaf0.eax >= 7 && osxsave && avx_bit {
                        let xcr0 = x86_read_xcr0();
                        let os_ymm = (xcr0 & 0b0110) == 0b0110;
                        let os_zmm = (xcr0 & 0b1110_0110) == 0b1110_0110;
                        let ebx = __cpuid_count(7, 0).ebx;
                        let has_avx2_bmi = os_ymm
                            && (ebx & (1 << 3)) != 0
                            && (ebx & (1 << 5)) != 0
                            && (ebx & (1 << 8)) != 0;
                        let has_512 = has_avx2_bmi
                            && os_zmm
                            && (ebx & (1 << 16)) != 0
                            && (ebx & (1 << 17)) != 0
                            && (ebx & (1 << 28)) != 0
                            && (ebx & (1 << 31)) != 0;
                        if has_512 {
                            K_AVX512
                        } else if has_avx2_bmi {
                            K_AVX2
                        } else {
                            K_SIMD128
                        }
                    } else {
                        K_SIMD128
                    }
                }
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            K_SIMD128
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            K_SWAR_PIPE
        }
    };
    DETECTED_TIER.store(tier, Ordering::Relaxed);
    tier
}

#[inline(always)]
pub(crate) fn max_supported_tier() -> u8 {
    let t = DETECTED_TIER.load(Ordering::Relaxed);
    if t != TIER_UNINIT {
        t
    } else {
        detect_tier_slow()
    }
}

/// Returns the highest execution [`Kernel`] supported natively by the current CPU,
/// cached in a 1-cycle `AtomicU8` after the first probe (`Avx512` -> `Avx2` -> `Simd128` -> `SwarPipe`).
#[inline]
pub fn detected_kernel() -> Kernel {
    match max_supported_tier() {
        K_AVX512 => Kernel::Avx512,
        K_AVX2 => Kernel::Avx2,
        K_SIMD128 => Kernel::Simd128,
        _ => Kernel::SwarPipe,
    }
}

/// Low-level execution kernel strategy (all bit-exact across every queue executor).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kernel {
    /// Automatically detects the highest SIMD tier supported by the host CPU at runtime
    /// (`Avx512` -> `Avx2` -> `Simd128` -> `SwarPipe`) via cached 1-cycle `AtomicU8` dispatch.
    #[default]
    Auto,
    /// Pure scalar C99-style baseline (1-by-1 edge relaxation and scalar bucket scans).
    Scalar,
    /// Portable 64-bit register SWAR (packed 8-byte integer arcs, 64-bit packed free-list
    /// links, 4-word 256-bucket register bitmaps, branchless 4-way heap tournament).
    Swar,
    /// SWAR + 2-way software-pipelined edge & bucket loops for Memory-Level Parallelism (MLP).
    SwarPipe,
    /// 128-bit baseline SIMD (SSE2 on `x86_64`, NEON on `aarch64`, SWAR fallback elsewhere)
    /// for contiguous 4-ary heap minima and `u32 -> f64` distance write-out.
    Simd128,
    /// 256-bit `AVX2 + BMI1/BMI2` kernel (1-load `Heap4` min, 256-bit `Dial2` bitmap scan,
    /// 4-way MLP + `tzcnt`/`lzcnt`/`blsr`/`shlx`, 32B vector fills, 8-wide `u32 -> f64` write-out).
    Avx2,
    /// Zero-downclock 256-bit EVEX `AVX-512 (F + CD + DQ + VL) + BMI1/BMI2` kernel
    /// (`vcvtudq2pd` hardware unsigned `u32 -> f64`, `vplzcntq`/`vpsrlvq` vectorized `Radix16`
    /// re-bucketing, hardware `k`-mask `Heap4` & `Dial2`, 32-register EVEX + 4-way MLP).
    Avx512,
}

impl Kernel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Scalar => "scalar",
            Self::Swar => "swar",
            Self::SwarPipe => "swar-pipe",
            Self::Simd128 => "simd128",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }

    /// Returns `true` if the requested kernel runs natively on the current CPU without fallback.
    #[inline]
    pub fn is_supported(self) -> bool {
        match self {
            Self::Auto | Self::Scalar | Self::Swar | Self::SwarPipe => true,
            Self::Simd128 => max_supported_tier() >= K_SIMD128,
            Self::Avx2 => max_supported_tier() >= K_AVX2,
            Self::Avx512 => max_supported_tier() >= K_AVX512,
        }
    }

    #[inline(always)]
    fn resolve(self) -> u8 {
        match self {
            Self::Scalar => K_SCALAR,
            Self::Swar => K_SWAR,
            Self::SwarPipe => K_SWAR_PIPE,
            Self::Simd128 => K_SIMD128.min(max_supported_tier()),
            Self::Avx2 => K_AVX2.min(max_supported_tier()),
            Self::Avx512 | Self::Auto => max_supported_tier(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoundMode {
    #[default]
    Inclusive,
    Exclusive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TargetStop {
    #[default]
    None,
    Any,
    All,
}

#[derive(Debug, Clone, Copy)]
pub struct Options<'a> {
    pub budget: f64,
    pub bound_mode: BoundMode,
    pub max_settled: u32,
    pub targets: &'a [u32],
    pub target_stop: TargetStop,
    pub executor: Executor,
    pub kernel: Kernel,
}

impl Default for Options<'static> {
    fn default() -> Self {
        Self {
            budget: f64::INFINITY,
            bound_mode: BoundMode::Inclusive,
            max_settled: 0,
            targets: &[],
            target_stop: TargetStop::None,
            executor: Executor::Auto,
            kernel: Kernel::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveResult {
    pub settled_count: u32,
    pub boundary: f64,
    pub executor_used: Executor,
    pub early_stopped: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SettledEntry {
    pub v: u32,
    pub pr: u32,
    pub root: u32,
    pub d: f64,
}

#[inline(always)]
fn in_budget(x: f64, budget: f64, bounded: bool, exclusive: bool) -> bool {
    !bounded || if exclusive { x < budget } else { x <= budget }
}

#[inline(always)]
fn canon_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

#[inline(always)]
fn label_quant_ok(x: f64, scale: u64) -> bool {
    let q = x * (scale as f64) + 0.5;
    (0.0..TWO_POW_64).contains(&q)
}

#[inline(always)]
fn mk_res(
    settled_count: u32,
    boundary: f64,
    executor_used: Executor,
    early_stopped: bool,
) -> SolveResult {
    SolveResult {
        settled_count,
        boundary,
        executor_used,
        early_stopped,
    }
}

struct Cfg {
    exec: Executor,
    kernel_id: u8,
    ring_size: usize,
    scale: u64,
    dial_exact_u32: bool,
    min_seed_d: f64,
    any_neg_seed: bool,
    bounded: bool,
    exclusive: bool,
    remaining_targets: u32,
    tgt_gen: u32,
}

fn validate_and_select(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    is_sparse: bool,
) -> Result<Cfg, BpathError> {
    if seeds.is_empty() {
        return Err(BpathError::NoSeeds);
    }
    if opts.budget.is_nan() {
        return Err(BpathError::BadBudget);
    }
    if matches!(seed_d, Some(sd) if sd.len() != seeds.len()) {
        return Err(BpathError::InvalidSeedPotentials);
    }

    let n = g.num_nodes();
    ws.ensure_capacity(n as usize);

    let (mut min_seed_d, mut max_seed_d, mut any_neg_seed, mut all_int_seeds) =
        (f64::INFINITY, 0.0_f64, false, true);
    let mut dial_seeds_ok = g.dial_ring_ok;
    let scale = g.dial_scale;

    // Fast O(1) single-seed path (avoids allocating/touching a 2+ MiB seed.stamp buffer on SSSP!).
    if seeds.len() == 1 {
        let s = seeds[0];
        if s >= n {
            return Err(BpathError::BadSource(s));
        }
        let d0 = seed_d.map_or(0.0, |sd| sd[0]);
        if d0.is_nan() || d0 == f64::NEG_INFINITY {
            return Err(BpathError::InvalidSeedPotentials);
        }
        if d0.is_finite() {
            min_seed_d = d0;
            if d0 > max_seed_d {
                max_seed_d = d0;
            }
            if d0 < 0.0 {
                any_neg_seed = true;
                dial_seeds_ok = false;
                all_int_seeds = false;
            } else {
                all_int_seeds = is_exact_int(d0);
                if dial_seeds_ok && !label_quant_ok(d0, scale) {
                    dial_seeds_ok = false;
                }
            }
        }
    } else {
        let sgen = ws.seed.next(n as usize);
        for (i, &s) in seeds.iter().enumerate() {
            if s >= n {
                return Err(BpathError::BadSource(s));
            }
            let si = s as usize;
            if ws.seed.stamp[si] == sgen {
                return Err(BpathError::DuplicateSeed(s));
            }
            ws.seed.stamp[si] = sgen;
            let d0 = seed_d.map_or(0.0, |sd| sd[i]);
            if d0.is_nan() || d0 == f64::NEG_INFINITY {
                return Err(BpathError::InvalidSeedPotentials);
            }
            if d0.is_finite() {
                if d0 < min_seed_d {
                    min_seed_d = d0;
                }
                if d0 > max_seed_d {
                    max_seed_d = d0;
                }
                if d0 < 0.0 {
                    any_neg_seed = true;
                    dial_seeds_ok = false;
                    all_int_seeds = false;
                } else {
                    all_int_seeds &= is_exact_int(d0);
                    if dial_seeds_ok && !label_quant_ok(d0, scale) {
                        dial_seeds_ok = false;
                    }
                }
            }
        }
    }

    let (mut remaining_targets, mut tgt_gen) = (0u32, 0u32);
    if !opts.targets.is_empty() && opts.target_stop != TargetStop::None {
        tgt_gen = ws.tgt.next(n as usize);
        for &t in opts.targets {
            if t >= n {
                return Err(BpathError::BadTarget(t));
            }
            if ws.tgt.stamp[t as usize] != tgt_gen {
                ws.tgt.stamp[t as usize] = tgt_gen;
                remaining_targets += 1;
            }
        }
    }

    let (bounded, exclusive) = (
        opts.budget.is_finite(),
        opts.bound_mode == BoundMode::Exclusive,
    );
    let has_stop = opts.max_settled > 0 || remaining_targets > 0;

    let worst_reach = {
        let w = max_seed_d + (n as f64) * g.max_w;
        if bounded && opts.budget < w {
            opts.budget
        } else {
            w
        }
    };
    let prod = worst_reach * (scale as f64);
    if dial_seeds_ok && (!prod.is_finite() || prod >= TWO_POW_50) {
        dial_seeds_ok = false;
    }

    let dial_exact_order = dial_seeds_ok && g.all_int && all_int_seeds && scale == 1;
    let dial_exact_u32 =
        dial_exact_order && !g.nbr_vw.is_empty() && worst_reach < (u32::MAX - 1) as f64;

    let exec = match opts.executor {
        Executor::Heap4 => Executor::Heap4,
        Executor::Radix16 => Executor::Radix16,
        Executor::Radix2 => Executor::Radix2,
        Executor::Dial2 => {
            if dial_seeds_ok && ((!is_sparse && !has_stop) || dial_exact_order) {
                Executor::Dial2
            } else {
                Executor::Radix16
            }
        }
        Executor::Auto => {
            if opts.max_settled > 0 && opts.max_settled <= SMALL_K_CUTOFF {
                Executor::Heap4
            } else if is_sparse || has_stop {
                if dial_exact_order && n > 256 {
                    Executor::Dial2
                } else if n <= SMALL_N_CUTOFF {
                    Executor::Heap4
                } else if n >= RADIX2_N_CUTOFF && g.min_pos_w > 0.0 && g.max_w / g.min_pos_w >= 1e6
                {
                    Executor::Radix2
                } else {
                    Executor::Radix16
                }
            } else if dial_exact_order {
                Executor::Dial2
            } else if n <= SMALL_N_CUTOFF {
                Executor::Heap4
            } else if n >= RADIX2_N_CUTOFF && g.min_pos_w > 0.0 && g.max_w / g.min_pos_w >= 1e6 {
                Executor::Radix2
            } else {
                Executor::Radix16
            }
        }
    };

    Ok(Cfg {
        exec,
        kernel_id: opts.kernel.resolve(),
        ring_size: g.dial_ring_size,
        scale,
        dial_exact_u32,
        min_seed_d,
        any_neg_seed,
        bounded,
        exclusive,
        remaining_targets,
        tgt_gen,
    })
}

// ============================================================================
// Dense / Sparse State Abstraction (SoA SparseBuffers + Zero-Copy DenseState)
// ============================================================================

trait State {
    fn reset(&mut self, n: usize);
    fn init_seed(&mut self, si: usize, s: u32, d0: f64);
    fn cur_dist(&self, ui: usize) -> f64;
    fn cur_key<const SIGNED: bool>(&self, ui: usize) -> u64;
    fn relax_dist(&self, vi: usize) -> f64;
    fn on_settle(&mut self, u: u32, du: f64);
    fn set_relaxed(&mut self, vi: usize, nd: f64, pr: u32, root: u32);
    fn root_of(&self, ui: usize) -> u32;
}

struct DenseState<'a, const HAS_PR: bool, const HAS_RT: bool> {
    d: &'a mut [f64],
    pr: Option<&'a mut [u32]>,
    rt: Option<&'a mut [u32]>,
}

impl<const HAS_PR: bool, const HAS_RT: bool> State for DenseState<'_, HAS_PR, HAS_RT> {
    #[inline(always)]
    fn reset(&mut self, n: usize) {
        self.d[..n].fill(f64::INFINITY);
        if HAS_PR {
            if let Some(pr) = &mut self.pr {
                pr[..n].fill(NO_NODE);
            }
        }
        if HAS_RT {
            if let Some(rt) = &mut self.rt {
                rt[..n].fill(NO_NODE);
            }
        }
    }
    #[inline(always)]
    fn init_seed(&mut self, si: usize, s: u32, d0: f64) {
        self.d[si] = d0;
        if HAS_PR {
            if let Some(p) = &mut self.pr {
                p[si] = NO_NODE;
            }
        }
        if HAS_RT {
            if let Some(r) = &mut self.rt {
                r[si] = s;
            }
        }
    }
    // SAFETY: callers validate ui, vi < g.n <= d.len() (and pr/rt.len() when Some).
    #[inline(always)]
    fn cur_dist(&self, ui: usize) -> f64 {
        unsafe { *self.d.get_unchecked(ui) }
    }
    #[inline(always)]
    fn cur_key<const SIGNED: bool>(&self, ui: usize) -> u64 {
        if SIGNED {
            f64_to_ord64(unsafe { *self.d.get_unchecked(ui) })
        } else {
            // Direct 64-bit integer load into GP register (avoids XMM load + movq bypass stall).
            unsafe { *(self.d.as_ptr().add(ui) as *const u64) }
        }
    }
    #[inline(always)]
    fn relax_dist(&self, vi: usize) -> f64 {
        unsafe { *self.d.get_unchecked(vi) }
    }
    #[inline(always)]
    fn on_settle(&mut self, _u: u32, _du: f64) {}
    #[inline(always)]
    fn set_relaxed(&mut self, vi: usize, nd: f64, pr: u32, root: u32) {
        unsafe { *self.d.get_unchecked_mut(vi) = nd };
        if HAS_PR {
            if let Some(p) = &mut self.pr {
                unsafe { *p.get_unchecked_mut(vi) = pr };
            }
        }
        if HAS_RT {
            if let Some(r) = &mut self.rt {
                unsafe { *r.get_unchecked_mut(vi) = root };
            }
        }
    }
    #[inline(always)]
    fn root_of(&self, ui: usize) -> u32 {
        if HAS_RT {
            self.rt
                .as_ref()
                .map_or(NO_NODE, |r| unsafe { *r.get_unchecked(ui) })
        } else {
            NO_NODE
        }
    }
}

struct SparseState<'a> {
    sp: &'a mut SparseBuffers,
    gen: u32,
    out: Option<&'a mut Vec<SettledEntry>>,
}

impl State for SparseState<'_> {
    #[inline(always)]
    fn reset(&mut self, _n: usize) {}
    #[inline(always)]
    fn init_seed(&mut self, si: usize, s: u32, d0: f64) {
        // SAFETY: si < n <= sp arrays length after next_gen(n).
        unsafe {
            *self.sp.stamp.get_unchecked_mut(si) = self.gen;
            *self.sp.d.get_unchecked_mut(si) = d0;
            *self.sp.pr.get_unchecked_mut(si) = NO_NODE;
            *self.sp.root.get_unchecked_mut(si) = s;
        }
    }
    #[inline(always)]
    fn cur_dist(&self, ui: usize) -> f64 {
        unsafe {
            if *self.sp.stamp.get_unchecked(ui) == self.gen {
                *self.sp.d.get_unchecked(ui)
            } else {
                f64::INFINITY
            }
        }
    }
    #[inline(always)]
    fn cur_key<const SIGNED: bool>(&self, ui: usize) -> u64 {
        unsafe {
            if *self.sp.stamp.get_unchecked(ui) == self.gen {
                if SIGNED {
                    f64_to_ord64(*self.sp.d.get_unchecked(ui))
                } else {
                    *(self.sp.d.as_ptr().add(ui) as *const u64)
                }
            } else {
                enc::<SIGNED>(f64::INFINITY)
            }
        }
    }
    #[inline(always)]
    fn relax_dist(&self, vi: usize) -> f64 {
        unsafe {
            if *self.sp.stamp.get_unchecked(vi) == self.gen {
                *self.sp.d.get_unchecked(vi)
            } else {
                f64::INFINITY
            }
        }
    }
    #[inline(always)]
    fn on_settle(&mut self, u: u32, du: f64) {
        if let Some(out) = &mut self.out {
            let ui = u as usize;
            unsafe {
                out.push(SettledEntry {
                    v: u,
                    pr: *self.sp.pr.get_unchecked(ui),
                    root: *self.sp.root.get_unchecked(ui),
                    d: du,
                });
            }
        }
    }
    #[inline(always)]
    fn set_relaxed(&mut self, vi: usize, nd: f64, pr: u32, root: u32) {
        unsafe {
            *self.sp.stamp.get_unchecked_mut(vi) = self.gen;
            *self.sp.d.get_unchecked_mut(vi) = nd;
            *self.sp.pr.get_unchecked_mut(vi) = pr;
            *self.sp.root.get_unchecked_mut(vi) = root;
        }
    }
    #[inline(always)]
    fn root_of(&self, ui: usize) -> u32 {
        unsafe { *self.sp.root.get_unchecked(ui) }
    }
}

/// Zero-overhead IEEE-754 key encoding:
/// - When `SIGNED == false` (all non-negative distances, `-0.0` canonicalized at seed load),
///   `x >= +0.0` always, so IEEE-754 bit pattern order IS exact numerical order (`x.to_bits()`)!
/// - When `SIGNED == true`, uses branchless 3-op `f64_to_ord64`.
#[inline(always)]
fn enc<const SIGNED: bool>(x: f64) -> u64 {
    if SIGNED {
        f64_to_ord64(x)
    } else {
        x.to_bits()
    }
}

#[inline(always)]
fn dec<const SIGNED: bool>(k: u64) -> f64 {
    if SIGNED {
        ord64_to_f64(k)
    } else {
        f64::from_bits(k)
    }
}

// ============================================================================
// Pure-u32 Integer Dial2 Dense Fast Path (`Swar`, `SwarPipe`, `Simd128`)
// ============================================================================
//
// Operates on 4-byte `dist_u32[..n]` (half the L2/L3 footprint of `f64`) and
// 8-byte SWAR-packed `nbr_vw` arcs `(w_u32 << 32) | v_u32` (half the bandwidth
// of 16-byte `Edge`), with zero floating-point operations during traversal and
// a single sequential (or 128-bit SIMD) `u32 -> f64` write-out at the end.

#[inline(always)]
fn convert_u32_to_f64_out<const K: u8>(src: &[u32], dst: &mut [f64], n: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if K == K_AVX512 {
        use core::arch::x86_64::*;
        // SAFETY: invoked only from #[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512vl,...")];
        // uses pure 256-bit AVX-512VL `vcvtudq2pd ymm, xmm` (zero 512-bit ZMM clock-license penalty!).
        unsafe {
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let neg1 = _mm256_set1_epi32(-1);
            let inf = _mm256_set1_pd(f64::INFINITY);
            let mut i = 0usize;
            while i + 8 <= n {
                let raw = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                let valid = _mm256_cmpneq_epi32_mask(raw, neg1);
                let lo4 = _mm256_castsi256_si128(raw);
                let hi4 = _mm256_extracti128_si256::<1>(raw);
                let out_lo = _mm256_mask_cvtepu32_pd(inf, valid & 0xF, lo4);
                let out_hi = _mm256_mask_cvtepu32_pd(inf, valid >> 4, hi4);
                _mm256_storeu_pd(dp.add(i), out_lo);
                _mm256_storeu_pd(dp.add(i + 4), out_hi);
                i += 8;
            }
            while i < n {
                let s = *sp.add(i);
                *dp.add(i) = if s == u32::MAX {
                    f64::INFINITY
                } else {
                    s as f64
                };
                i += 1;
            }
        }
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if K == K_AVX2 {
        use core::arch::x86_64::*;
        // SAFETY: invoked only from #[target_feature(enable = "avx2,...")]; loops stay within [0..n].
        unsafe {
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let neg1 = _mm256_set1_epi32(-1);
            let sign_flip = _mm256_set1_epi32(i32::MIN);
            let bias = _mm256_set1_pd(2_147_483_648.0);
            let inf = _mm256_set1_pd(f64::INFINITY);
            let mut i = 0usize;
            while i + 8 <= n {
                let raw = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                let is_inf = _mm256_cmpeq_epi32(raw, neg1);
                let biased = _mm256_xor_si256(raw, sign_flip);
                let f_lo = _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(biased)), bias);
                let f_hi = _mm256_add_pd(
                    _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(biased)),
                    bias,
                );
                let m_lo =
                    _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(is_inf)));
                let m_hi = _mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                    _mm256_extracti128_si256::<1>(is_inf),
                ));
                _mm256_storeu_pd(dp.add(i), _mm256_blendv_pd(f_lo, inf, m_lo));
                _mm256_storeu_pd(dp.add(i + 4), _mm256_blendv_pd(f_hi, inf, m_hi));
                i += 8;
            }
            while i < n {
                let s = *sp.add(i);
                *dp.add(i) = if s == u32::MAX {
                    f64::INFINITY
                } else {
                    s as f64
                };
                i += 1;
            }
        }
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if K == K_SIMD128 {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is baseline x86_64 (no AVX2). Loops stay within [0..n] bounds.
        unsafe {
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let neg1 = _mm_set1_epi32(-1);
            let inf = _mm_set1_pd(f64::INFINITY);
            let sign_flip = _mm_set1_epi32(i32::MIN);
            let bias = _mm_set1_pd(2_147_483_648.0);
            let mut i = 0usize;
            while i + 4 <= n {
                let raw = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let is_inf = _mm_cmpeq_epi32(raw, neg1);
                // Unsigned u32 -> f64 in pure SSE2: flip sign bit, cvtepi32_pd, add 2^31.
                let biased = _mm_xor_si128(raw, sign_flip);
                let f_lo = _mm_add_pd(_mm_cvtepi32_pd(biased), bias);
                let f_hi = _mm_add_pd(_mm_cvtepi32_pd(_mm_srli_si128::<8>(biased)), bias);

                let m_lo = _mm_castsi128_pd(_mm_unpacklo_epi32(is_inf, is_inf));
                let m_hi = _mm_castsi128_pd(_mm_unpackhi_epi32(is_inf, is_inf));
                let out_lo = _mm_or_pd(_mm_andnot_pd(m_lo, f_lo), _mm_and_pd(m_lo, inf));
                let out_hi = _mm_or_pd(_mm_andnot_pd(m_hi, f_hi), _mm_and_pd(m_hi, inf));
                _mm_storeu_pd(dp.add(i), out_lo);
                _mm_storeu_pd(dp.add(i + 2), out_hi);
                i += 4;
            }
            while i < n {
                let s = *sp.add(i);
                *dp.add(i) = if s == u32::MAX {
                    f64::INFINITY
                } else {
                    s as f64
                };
                i += 1;
            }
        }
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if K == K_SIMD128 {
        use core::arch::aarch64::*;
        // SAFETY: NEON is baseline aarch64. Loops stay within [0..n] bounds.
        unsafe {
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let max_u64 = vdupq_n_u64(u32::MAX as u64);
            let inf = vdupq_n_f64(f64::INFINITY);
            let mut i = 0usize;
            while i + 4 <= n {
                let raw = vld1q_u32(sp.add(i));
                let lo64 = vmovl_u32(vget_low_u32(raw));
                let hi64 = vmovl_u32(vget_high_u32(raw));
                let f_lo = vcvtq_f64_u64(lo64);
                let f_hi = vcvtq_f64_u64(hi64);
                let out_lo = vbslq_f64(vceqq_u64(lo64, max_u64), inf, f_lo);
                let out_hi = vbslq_f64(vceqq_u64(hi64, max_u64), inf, f_hi);
                vst1q_f64(dp.add(i), out_lo);
                vst1q_f64(dp.add(i + 2), out_hi);
                i += 4;
            }
            while i < n {
                let s = *sp.add(i);
                *dp.add(i) = if s == u32::MAX {
                    f64::INFINITY
                } else {
                    s as f64
                };
                i += 1;
            }
        }
        return;
    }

    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d = if s == u32::MAX {
            f64::INFINITY
        } else {
            s as f64
        };
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_dial_u32_dense<const K: u8, const HAS_PR: bool, const HAS_RT: bool>(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    cfg: &Cfg,
    d_out: &mut [f64],
    mut pr_out: Option<&mut [u32]>,
    mut root_out: Option<&mut [u32]>,
) -> SolveResult {
    let n = g.num_nodes() as usize;
    if ws.dist_u32.len() < n {
        ws.dist_u32.resize(n, u32::MAX);
    }
    let dist = &mut ws.dist_u32[..n];
    dist.fill(u32::MAX);
    if HAS_PR {
        if let Some(pr) = &mut pr_out {
            pr[..n].fill(NO_NODE);
        }
    }
    if HAS_RT {
        if let Some(rt) = &mut root_out {
            rt[..n].fill(NO_NODE);
        }
    }

    ws.dial2.prepare(cfg.ring_size, n.clamp(4096, 1 << 18));
    ws.seed_buf.clear();
    for (i, &s) in seeds.iter().enumerate() {
        let d0 = seed_d.map_or(0.0, |sd| sd[i]);
        if d0.is_finite() {
            let q0 = d0 as u32;
            let si = s as usize;
            dist[si] = q0;
            if HAS_RT {
                if let Some(rt) = &mut root_out {
                    rt[si] = s;
                }
            }
            ws.seed_buf.push((q0 as u64, s));
        }
    }
    if ws.seed_buf.is_empty() {
        convert_u32_to_f64_out::<K>(dist, d_out, n);
        return mk_res(0, f64::INFINITY, Executor::Dial2, false);
    }
    if ws.seed_buf.len() > 1 {
        ws.seed_buf.sort_unstable_by_key(|e| e.0);
    }

    let mut cur = ws.seed_buf[0].0;
    ws.dial2.cur_q = cur;
    let mut si = 0usize;
    while si < ws.seed_buf.len() && ws.seed_buf[si].0 == cur {
        ws.dial2.push_unchecked(ws.seed_buf[si].1, cur);
        si += 1;
    }

    let mask = ws.dial2.ring_mask();
    let mut settled = 0u32;

    loop {
        let b = (cur as usize) & mask;
        let du = cur as u32;
        while let Some(u) = ws.dial2.pop_slot(b) {
            let ui = u as usize;
            // SAFETY: ui < n == dist.len() and offset.len() == n + 1.
            if unsafe { *dist.get_unchecked(ui) } != du {
                continue;
            }
            settled += 1;
            let rt_u = if HAS_RT {
                root_out
                    .as_ref()
                    .map_or(NO_NODE, |rt| unsafe { *rt.get_unchecked(ui) })
            } else {
                NO_NODE
            };
            let (start, end) = unsafe {
                (
                    *g.offset.get_unchecked(ui) as usize,
                    *g.offset.get_unchecked(ui + 1) as usize,
                )
            };
            let mut i = start;
            if K == K_AVX2 || K == K_AVX512 {
                // 4-way software-pipelined MLP under AVX2/AVX-512+BMI1+BMI2 (unrolls degree-4 grids in 1 pass,
                // feeding all 3 hardware AGU pipes simultaneously without microcoded gather stalls).
                macro_rules! relax_vw {
                    ($vw:expr) => {{
                        let vw = $vw;
                        let (v, nd) = (vw as u32, du + (vw >> 32) as u32);
                        if nd < *dist.get_unchecked(v as usize) {
                            *dist.get_unchecked_mut(v as usize) = nd;
                            if HAS_PR {
                                if let Some(pr) = &mut pr_out {
                                    *pr.get_unchecked_mut(v as usize) = u;
                                }
                            }
                            if HAS_RT {
                                if let Some(rt) = &mut root_out {
                                    *rt.get_unchecked_mut(v as usize) = rt_u;
                                }
                            }
                            ws.dial2.push_unchecked(v, nd as u64);
                        }
                    }};
                }
                while i + 4 <= end {
                    unsafe {
                        let vw0 = *g.nbr_vw.get_unchecked(i);
                        let vw1 = *g.nbr_vw.get_unchecked(i + 1);
                        let vw2 = *g.nbr_vw.get_unchecked(i + 2);
                        let vw3 = *g.nbr_vw.get_unchecked(i + 3);
                        relax_vw!(vw0);
                        relax_vw!(vw1);
                        relax_vw!(vw2);
                        relax_vw!(vw3);
                    }
                    i += 4;
                }
            }
            if K == K_SWAR_PIPE || K == K_SIMD128 || K == K_AVX2 || K == K_AVX512 {
                // 2-way software-pipelined MLP relaxation
                while i + 2 <= end {
                    unsafe {
                        let vw0 = *g.nbr_vw.get_unchecked(i);
                        let vw1 = *g.nbr_vw.get_unchecked(i + 1);
                        let (v0, nd0) = (vw0 as u32, du + (vw0 >> 32) as u32);
                        let (v1, nd1) = (vw1 as u32, du + (vw1 >> 32) as u32);
                        let dv0 = *dist.get_unchecked(v0 as usize);
                        let dv1 = *dist.get_unchecked(v1 as usize);
                        if nd0 < dv0 {
                            *dist.get_unchecked_mut(v0 as usize) = nd0;
                            if HAS_PR {
                                if let Some(pr) = &mut pr_out {
                                    *pr.get_unchecked_mut(v0 as usize) = u;
                                }
                            }
                            if HAS_RT {
                                if let Some(rt) = &mut root_out {
                                    *rt.get_unchecked_mut(v0 as usize) = rt_u;
                                }
                            }
                            ws.dial2.push_unchecked(v0, nd0 as u64);
                        }
                        // Re-read dist[v1] only when v1 == v0 so parallel arcs stay exact!
                        let cur_dv1 = if v1 == v0 {
                            *dist.get_unchecked(v1 as usize)
                        } else {
                            dv1
                        };
                        if nd1 < cur_dv1 {
                            *dist.get_unchecked_mut(v1 as usize) = nd1;
                            if HAS_PR {
                                if let Some(pr) = &mut pr_out {
                                    *pr.get_unchecked_mut(v1 as usize) = u;
                                }
                            }
                            if HAS_RT {
                                if let Some(rt) = &mut root_out {
                                    *rt.get_unchecked_mut(v1 as usize) = rt_u;
                                }
                            }
                            ws.dial2.push_unchecked(v1, nd1 as u64);
                        }
                    }
                    i += 2;
                }
            }
            while i < end {
                unsafe {
                    let vw = *g.nbr_vw.get_unchecked(i);
                    let (v, nd) = (vw as u32, du + (vw >> 32) as u32);
                    if nd < *dist.get_unchecked(v as usize) {
                        *dist.get_unchecked_mut(v as usize) = nd;
                        if HAS_PR {
                            if let Some(pr) = &mut pr_out {
                                *pr.get_unchecked_mut(v as usize) = u;
                            }
                        }
                        if HAS_RT {
                            if let Some(rt) = &mut root_out {
                                *rt.get_unchecked_mut(v as usize) = rt_u;
                            }
                        }
                        ws.dial2.push_unchecked(v, nd as u64);
                    }
                }
                i += 1;
            }
        }

        ws.dial2.clear_slot_occ(b);
        if ws.dial2.live == 0 && si >= ws.seed_buf.len() {
            break;
        }
        let mut nq = ws.dial2.next_occupied_q::<K>(b).unwrap_or(u64::MAX);
        if si < ws.seed_buf.len() && ws.seed_buf[si].0 < nq {
            nq = ws.seed_buf[si].0;
        }
        if nq == u64::MAX {
            break;
        }
        cur = nq;
        ws.dial2.cur_q = cur;
        while si < ws.seed_buf.len() && ws.seed_buf[si].0 <= cur {
            ws.dial2
                .push_unchecked(ws.seed_buf[si].1, ws.seed_buf[si].0);
            si += 1;
        }
    }

    convert_u32_to_f64_out::<K>(dist, d_out, n);
    mk_res(settled, f64::INFINITY, Executor::Dial2, false)
}

// ============================================================================
// Generalized Monomorphized Engine (Dense & Sparse, All 4 Executors × Kernels)
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_general<S: State, const SIGNED: bool, const FAST: bool, const K: u8>(
    ws: &mut Workspace,
    state: &mut S,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    cfg: &Cfg,
) -> Result<SolveResult, BpathError> {
    let n = g.num_nodes() as usize;
    state.reset(n);
    let (mut settled, mut last_settled, mut early) = (0u32, opts.budget, false);
    let (mut rem_t, stop_any, has_t) = (
        cfg.remaining_targets,
        opts.target_stop == TargetStop::Any,
        cfg.remaining_targets > 0,
    );

    macro_rules! relax_neighbors {
        ($u:expr, $ui:expr, $du:expr, $u_root:expr, $push_fn:expr) => {{
            let (u, ui, du, u_root) = ($u, $ui, $du, $u_root);
            // SAFETY: ui < n and offset.len() == n + 1.
            let (start, end) = unsafe {
                (
                    *g.offset.get_unchecked(ui) as usize,
                    *g.offset.get_unchecked(ui + 1) as usize,
                )
            };
            let mut i = start;
            if K == K_AVX2 || K == K_AVX512 {
                macro_rules! relax_e {
                    ($e:expr) => {{
                        let e = $e;
                        let nd = du + e.w;
                        if nd < state.relax_dist(e.v as usize)
                            && (FAST || in_budget(nd, opts.budget, cfg.bounded, cfg.exclusive))
                        {
                            state.set_relaxed(e.v as usize, nd, u, u_root);
                            $push_fn(nd, e.v);
                        }
                    }};
                }
                while i + 4 <= end {
                    let (e0, e1, e2, e3) = unsafe {
                        (
                            *g.edges.get_unchecked(i),
                            *g.edges.get_unchecked(i + 1),
                            *g.edges.get_unchecked(i + 2),
                            *g.edges.get_unchecked(i + 3),
                        )
                    };
                    relax_e!(e0);
                    relax_e!(e1);
                    relax_e!(e2);
                    relax_e!(e3);
                    i += 4;
                }
            }
            if K == K_SWAR_PIPE || K == K_SIMD128 || K == K_AVX2 || K == K_AVX512 {
                while i + 2 <= end {
                    let (e0, e1) =
                        unsafe { (*g.edges.get_unchecked(i), *g.edges.get_unchecked(i + 1)) };
                    let (v0, nd0) = (e0.v, du + e0.w);
                    let (v1, nd1) = (e1.v, du + e1.w);
                    let dv0 = state.relax_dist(v0 as usize);
                    let dv1 = state.relax_dist(v1 as usize);
                    if nd0 < dv0
                        && (FAST || in_budget(nd0, opts.budget, cfg.bounded, cfg.exclusive))
                    {
                        state.set_relaxed(v0 as usize, nd0, u, u_root);
                        $push_fn(nd0, v0);
                    }
                    let cur_dv1 = if v1 == v0 {
                        state.relax_dist(v1 as usize)
                    } else {
                        dv1
                    };
                    if nd1 < cur_dv1
                        && (FAST || in_budget(nd1, opts.budget, cfg.bounded, cfg.exclusive))
                    {
                        state.set_relaxed(v1 as usize, nd1, u, u_root);
                        $push_fn(nd1, v1);
                    }
                    i += 2;
                }
            }
            while i < end {
                let e = unsafe { *g.edges.get_unchecked(i) };
                let nd = du + e.w;
                if nd < state.relax_dist(e.v as usize)
                    && (FAST || in_budget(nd, opts.budget, cfg.bounded, cfg.exclusive))
                {
                    state.set_relaxed(e.v as usize, nd, u, u_root);
                    $push_fn(nd, e.v);
                }
                i += 1;
            }
        }};
    }

    macro_rules! check_settle_stop {
        ($u:expr, $ui:expr, $du:expr, $lbl:tt) => {{
            if !FAST && !in_budget($du, opts.budget, cfg.bounded, cfg.exclusive) {
                break $lbl;
            }
            state.on_settle($u, $du);
            settled += 1;
            last_settled = $du;
            if !FAST {
                if has_t && ws.tgt.stamp[$ui] == cfg.tgt_gen {
                    ws.tgt.stamp[$ui] = 0;
                    rem_t -= 1;
                    if stop_any || rem_t == 0 {
                        early = true;
                        break $lbl;
                    }
                }
                if opts.max_settled > 0 && settled >= opts.max_settled {
                    early = true;
                    break $lbl;
                }
            }
        }};
    }

    match cfg.exec {
        Executor::Heap4 => {
            ws.heap4.clear();
            for (i, &s) in seeds.iter().enumerate() {
                let d0 = canon_zero(seed_d.map_or(0.0, |sd| sd[i]));
                if !d0.is_finite()
                    || (!FAST && !in_budget(d0, opts.budget, cfg.bounded, cfg.exclusive))
                {
                    continue;
                }
                state.init_seed(s as usize, s, d0);
                ws.heap4.push(d0, s);
            }
            'h: while let Some((du, u)) = ws.heap4.pop::<K>() {
                let ui = u as usize;
                if du != state.cur_dist(ui) {
                    continue;
                }
                check_settle_stop!(u, ui, du, 'h);
                let u_root = state.root_of(ui);
                relax_neighbors!(u, ui, du, u_root, |nd, v| ws.heap4.push(nd, v));
            }
        }
        Executor::Dial2 => {
            let scale_f = cfg.scale as f64;
            let reserve = if FAST { n.clamp(4096, 1 << 18) } else { 1024 };
            ws.dial2.prepare(cfg.ring_size, reserve);
            ws.seed_buf.clear();
            for (i, &s) in seeds.iter().enumerate() {
                let d0 = canon_zero(seed_d.map_or(0.0, |sd| sd[i]));
                if !d0.is_finite()
                    || (!FAST && !in_budget(d0, opts.budget, cfg.bounded, cfg.exclusive))
                {
                    continue;
                }
                state.init_seed(s as usize, s, d0);
                ws.seed_buf.push(((d0 * scale_f + 0.5) as u64, s));
            }
            if !ws.seed_buf.is_empty() {
                if ws.seed_buf.len() > 1 {
                    ws.seed_buf.sort_unstable_by_key(|e| e.0);
                }
                let mut cur = ws.seed_buf[0].0;
                ws.dial2.cur_q = cur;
                let mut si = 0usize;
                let mut overflow = false;
                while si < ws.seed_buf.len() && ws.seed_buf[si].0 == cur {
                    if !ws.dial2.try_push(ws.seed_buf[si].1, cur) {
                        overflow = true;
                        break;
                    }
                    si += 1;
                }
                let mask = ws.dial2.ring_mask();
                let mut stopped_in_ring = overflow;
                'd: loop {
                    if stopped_in_ring {
                        break 'd;
                    }
                    let b = (cur as usize) & mask;
                    while let Some(u) = ws.dial2.pop_slot(b) {
                        let ui = u as usize;
                        let du = state.cur_dist(ui);
                        if ((du * scale_f + 0.5) as u64) != cur {
                            continue;
                        }
                        if !FAST && !in_budget(du, opts.budget, cfg.bounded, cfg.exclusive) {
                            stopped_in_ring = true;
                            break;
                        }
                        state.on_settle(u, du);
                        settled += 1;
                        last_settled = du;
                        if !FAST {
                            if has_t && ws.tgt.stamp[ui] == cfg.tgt_gen {
                                ws.tgt.stamp[ui] = 0;
                                rem_t -= 1;
                                if stop_any || rem_t == 0 {
                                    early = true;
                                    stopped_in_ring = true;
                                    break;
                                }
                            }
                            if opts.max_settled > 0 && settled >= opts.max_settled {
                                early = true;
                                stopped_in_ring = true;
                                break;
                            }
                        }
                        let u_root = state.root_of(ui);
                        relax_neighbors!(u, ui, du, u_root, |nd: f64, v: u32| {
                            if !ws.dial2.try_push(v, (nd * scale_f + 0.5) as u64) {
                                overflow = true;
                                stopped_in_ring = true;
                            }
                        });
                        if stopped_in_ring {
                            break;
                        }
                    }
                    if stopped_in_ring {
                        break 'd;
                    }
                    ws.dial2.clear_slot_occ(b);
                    if ws.dial2.live == 0 && si >= ws.seed_buf.len() {
                        break 'd;
                    }
                    let mut nq = ws.dial2.next_occupied_q::<K>(b).unwrap_or(u64::MAX);
                    if si < ws.seed_buf.len() && ws.seed_buf[si].0 < nq {
                        nq = ws.seed_buf[si].0;
                    }
                    if nq == u64::MAX {
                        break 'd;
                    }
                    cur = nq;
                    ws.dial2.cur_q = cur;
                    while si < ws.seed_buf.len() && ws.seed_buf[si].0 <= cur {
                        if !ws.dial2.try_push(ws.seed_buf[si].1, ws.seed_buf[si].0) {
                            overflow = true;
                            break 'd;
                        }
                        si += 1;
                    }
                }
                if stopped_in_ring || overflow {
                    ws.dial2.cleanup();
                }
                if overflow {
                    return Err(BpathError::Truncated);
                }
            }
        }
        Executor::Radix16 => {
            let init_ord = enc::<SIGNED>(canon_zero(cfg.min_seed_d));
            ws.radix16.clear(init_ord);
            for (i, &s) in seeds.iter().enumerate() {
                let d0 = canon_zero(seed_d.map_or(0.0, |sd| sd[i]));
                if !d0.is_finite()
                    || (!FAST && !in_budget(d0, opts.budget, cfg.bounded, cfg.exclusive))
                {
                    continue;
                }
                state.init_seed(s as usize, s, d0);
                ws.radix16.push(enc::<SIGNED>(d0), s);
            }
            'r16: while let Some((k, u)) = ws
                .radix16
                .pop_live::<K>(|v| state.cur_key::<SIGNED>(v as usize))
            {
                let (ui, du) = (u as usize, dec::<SIGNED>(k));
                check_settle_stop!(u, ui, du, 'r16);
                let u_root = state.root_of(ui);
                relax_neighbors!(u, ui, du, u_root, |nd, v| {
                    ws.radix16.push(enc::<SIGNED>(nd), v);
                });
            }
        }
        Executor::Radix2 => {
            let init_ord = enc::<SIGNED>(canon_zero(cfg.min_seed_d));
            ws.radix2.clear(init_ord);
            for (i, &s) in seeds.iter().enumerate() {
                let d0 = canon_zero(seed_d.map_or(0.0, |sd| sd[i]));
                if !d0.is_finite()
                    || (!FAST && !in_budget(d0, opts.budget, cfg.bounded, cfg.exclusive))
                {
                    continue;
                }
                state.init_seed(s as usize, s, d0);
                ws.radix2.push(enc::<SIGNED>(d0), s);
            }
            'r2: while let Some((k, u)) = ws
                .radix2
                .pop_live::<K>(|v| state.cur_key::<SIGNED>(v as usize))
            {
                let (ui, du) = (u as usize, dec::<SIGNED>(k));
                check_settle_stop!(u, ui, du, 'r2);
                let u_root = state.root_of(ui);
                relax_neighbors!(u, ui, du, u_root, |nd, v| {
                    ws.radix2.push(enc::<SIGNED>(nd), v);
                });
            }
        }
        Executor::Auto => unreachable!(),
    }

    Ok(mk_res(
        settled,
        if early { last_settled } else { opts.budget },
        cfg.exec,
        early,
    ))
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_dial_u32_dense_avx2<const HAS_PR: bool, const HAS_RT: bool>(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    cfg: &Cfg,
    d_out: &mut [f64],
    pr_out: Option<&mut [u32]>,
    root_out: Option<&mut [u32]>,
) -> SolveResult {
    run_dial_u32_dense::<K_AVX2, HAS_PR, HAS_RT>(ws, g, seeds, seed_d, cfg, d_out, pr_out, root_out)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512vl,bmi1,bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_dial_u32_dense_avx512<const HAS_PR: bool, const HAS_RT: bool>(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    cfg: &Cfg,
    d_out: &mut [f64],
    pr_out: Option<&mut [u32]>,
    root_out: Option<&mut [u32]>,
) -> SolveResult {
    run_dial_u32_dense::<K_AVX512, HAS_PR, HAS_RT>(
        ws, g, seeds, seed_d, cfg, d_out, pr_out, root_out,
    )
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_general_avx2<S: State, const SIGNED: bool, const FAST: bool>(
    ws: &mut Workspace,
    state: &mut S,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    cfg: &Cfg,
) -> Result<SolveResult, BpathError> {
    run_general::<S, SIGNED, FAST, K_AVX2>(ws, state, g, seeds, seed_d, opts, cfg)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512vl,bmi1,bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_general_avx512<S: State, const SIGNED: bool, const FAST: bool>(
    ws: &mut Workspace,
    state: &mut S,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    cfg: &Cfg,
) -> Result<SolveResult, BpathError> {
    run_general::<S, SIGNED, FAST, K_AVX512>(ws, state, g, seeds, seed_d, opts, cfg)
}

fn dispatch_general<S: State>(
    ws: &mut Workspace,
    state: &mut S,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    cfg: &Cfg,
) -> Result<SolveResult, BpathError> {
    let fast = !cfg.bounded && cfg.remaining_targets == 0 && opts.max_settled == 0;
    macro_rules! call_k {
        ($k:expr) => {
            match (cfg.any_neg_seed, fast) {
                (false, true) => {
                    run_general::<S, false, true, $k>(ws, state, g, seeds, seed_d, opts, cfg)
                }
                (false, false) => {
                    run_general::<S, false, false, $k>(ws, state, g, seeds, seed_d, opts, cfg)
                }
                (true, true) => {
                    run_general::<S, true, true, $k>(ws, state, g, seeds, seed_d, opts, cfg)
                }
                (true, false) => {
                    run_general::<S, true, false, $k>(ws, state, g, seeds, seed_d, opts, cfg)
                }
            }
        };
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    macro_rules! call_tf {
        ($fn_name:ident) => {
            // SAFETY: cfg.kernel_id is K_AVX2 / K_AVX512 only when runtime CPU detection verified support.
            unsafe {
                match (cfg.any_neg_seed, fast) {
                    (false, true) => {
                        $fn_name::<S, false, true>(ws, state, g, seeds, seed_d, opts, cfg)
                    }
                    (false, false) => {
                        $fn_name::<S, false, false>(ws, state, g, seeds, seed_d, opts, cfg)
                    }
                    (true, true) => {
                        $fn_name::<S, true, true>(ws, state, g, seeds, seed_d, opts, cfg)
                    }
                    (true, false) => {
                        $fn_name::<S, true, false>(ws, state, g, seeds, seed_d, opts, cfg)
                    }
                }
            }
        };
    }
    match cfg.kernel_id {
        K_SCALAR => call_k!(K_SCALAR),
        K_SWAR => call_k!(K_SWAR),
        K_SWAR_PIPE => call_k!(K_SWAR_PIPE),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        K_AVX2 => call_tf!(run_general_avx2),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        K_AVX512 => call_tf!(run_general_avx512),
        _ => call_k!(K_SIMD128),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    d_out: &mut [f64],
    mut pr_out: Option<&mut [u32]>,
    mut root_out: Option<&mut [u32]>,
) -> Result<SolveResult, BpathError> {
    let n = g.num_nodes() as usize;
    if d_out.len() < n {
        return Err(BpathError::VertexOutOfBounds);
    }
    if let Some(p) = &pr_out {
        if p.len() < n {
            return Err(BpathError::VertexOutOfBounds);
        }
    }
    if let Some(r) = &root_out {
        if r.len() < n {
            return Err(BpathError::VertexOutOfBounds);
        }
    }

    let cfg = validate_and_select(ws, g, seeds, seed_d, opts, false)?;

    // Specialized pure-u32 SWAR/SIMD128/AVX512 integer Dial2 fast path (skipped for Kernel::Scalar so
    // Kernel::Scalar benchmarks the pure C99-style f64 Dial2 path cleanly).
    let use_u32_dial = cfg.exec == Executor::Dial2
        && cfg.dial_exact_u32
        && n <= i32::MAX as usize
        && cfg.kernel_id != K_SCALAR
        && !cfg.bounded
        && cfg.remaining_targets == 0
        && opts.max_settled == 0;

    if !cfg.min_seed_d.is_finite() {
        d_out[..n].fill(f64::INFINITY);
        if let Some(pr) = &mut pr_out {
            pr[..n].fill(NO_NODE);
        }
        if let Some(rt) = &mut root_out {
            rt[..n].fill(NO_NODE);
        }
        return Ok(mk_res(0, opts.budget, cfg.exec, false));
    }

    if use_u32_dial {
        macro_rules! call_u32 {
            ($k:expr) => {
                match (pr_out.is_some(), root_out.is_some()) {
                    (false, false) => Ok(run_dial_u32_dense::<$k, false, false>(
                        ws, g, seeds, seed_d, &cfg, d_out, None, None,
                    )),
                    (true, false) => Ok(run_dial_u32_dense::<$k, true, false>(
                        ws, g, seeds, seed_d, &cfg, d_out, pr_out, None,
                    )),
                    (false, true) => Ok(run_dial_u32_dense::<$k, false, true>(
                        ws, g, seeds, seed_d, &cfg, d_out, None, root_out,
                    )),
                    (true, true) => Ok(run_dial_u32_dense::<$k, true, true>(
                        ws, g, seeds, seed_d, &cfg, d_out, pr_out, root_out,
                    )),
                }
            };
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        macro_rules! call_u32_tf {
            ($fn_name:ident) => {
                // SAFETY: cfg.kernel_id is K_AVX2 / K_AVX512 only when runtime CPU detection verified support.
                unsafe {
                    match (pr_out.is_some(), root_out.is_some()) {
                        (false, false) => Ok($fn_name::<false, false>(
                            ws, g, seeds, seed_d, &cfg, d_out, None, None,
                        )),
                        (true, false) => Ok($fn_name::<true, false>(
                            ws, g, seeds, seed_d, &cfg, d_out, pr_out, None,
                        )),
                        (false, true) => Ok($fn_name::<false, true>(
                            ws, g, seeds, seed_d, &cfg, d_out, None, root_out,
                        )),
                        (true, true) => Ok($fn_name::<true, true>(
                            ws, g, seeds, seed_d, &cfg, d_out, pr_out, root_out,
                        )),
                    }
                }
            };
        }
        return match cfg.kernel_id {
            K_SWAR => call_u32!(K_SWAR),
            K_SWAR_PIPE => call_u32!(K_SWAR_PIPE),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            K_AVX2 => call_u32_tf!(run_dial_u32_dense_avx2),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            K_AVX512 => call_u32_tf!(run_dial_u32_dense_avx512),
            _ => call_u32!(K_SIMD128),
        };
    }

    match (pr_out.is_some(), root_out.is_some()) {
        (false, false) => {
            let mut state = DenseState::<false, false> {
                d: d_out,
                pr: None,
                rt: None,
            };
            dispatch_general(ws, &mut state, g, seeds, seed_d, opts, &cfg)
        }
        (true, false) => {
            let mut state = DenseState::<true, false> {
                d: d_out,
                pr: pr_out,
                rt: None,
            };
            dispatch_general(ws, &mut state, g, seeds, seed_d, opts, &cfg)
        }
        (false, true) => {
            let mut state = DenseState::<false, true> {
                d: d_out,
                pr: None,
                rt: root_out,
            };
            dispatch_general(ws, &mut state, g, seeds, seed_d, opts, &cfg)
        }
        (true, true) => {
            let mut state = DenseState::<true, true> {
                d: d_out,
                pr: pr_out,
                rt: root_out,
            };
            dispatch_general(ws, &mut state, g, seeds, seed_d, opts, &cfg)
        }
    }
}

fn query_sparse_inner(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    out: Option<&mut Vec<SettledEntry>>,
) -> Result<SolveResult, BpathError> {
    let cfg = validate_and_select(ws, g, seeds, seed_d, opts, true)?;
    if !cfg.min_seed_d.is_finite() {
        return Ok(mk_res(0, opts.budget, cfg.exec, false));
    }
    let gen = ws.sp.next_gen(g.num_nodes() as usize);
    let mut sp = core::mem::take(&mut ws.sp);
    let mut state = SparseState {
        sp: &mut sp,
        gen,
        out,
    };
    let res = dispatch_general(ws, &mut state, g, seeds, seed_d, opts, &cfg);
    ws.sp = sp;
    res
}

pub fn query_sparse(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    out: &mut Vec<SettledEntry>,
) -> Result<SolveResult, BpathError> {
    out.clear();
    query_sparse_inner(ws, g, seeds, seed_d, opts, Some(out))
}

pub fn sssp(
    ws: &mut Workspace,
    g: &CsrGraph,
    src: u32,
    d_out: &mut [f64],
    pr_out: Option<&mut [u32]>,
) -> Result<SolveResult, BpathError> {
    solve(
        ws,
        g,
        &[src],
        None,
        &Options::default(),
        d_out,
        pr_out,
        None,
    )
}

pub fn driving_distance(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    budget: f64,
    out: &mut Vec<SettledEntry>,
) -> Result<SolveResult, BpathError> {
    query_sparse(
        ws,
        g,
        seeds,
        None,
        &Options {
            budget,
            bound_mode: BoundMode::Inclusive,
            ..Options::default()
        },
        out,
    )
}

pub fn shortest_path(
    ws: &mut Workspace,
    g: &CsrGraph,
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
    let nu = n as usize;
    if g.all_int
        && g.dial_ring_ok
        && g.dial_scale == 1
        && !g.nbr_vw.is_empty()
        && (nu as u64).saturating_mul(g.max_w as u64) < (u32::MAX as u64)
    {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            let tier = max_supported_tier();
            if tier == K_AVX512 || tier == K_AVX2 {
                // SAFETY: CPUID + OSXSAVE verified AVX2 + BMI1 + BMI2 support.
                return Ok(unsafe { shortest_path_dial_u32_avx2(ws, g, start, goal) });
            }
        }
        return Ok(shortest_path_dial_u32_core::<K_SIMD128>(ws, g, start, goal));
    }
    let targets = [goal];
    query_sparse_inner(
        ws,
        g,
        &[start],
        None,
        &Options {
            targets: &targets,
            target_stop: TargetStop::Any,
            ..Options::default()
        },
        None,
    )?;
    let Some((total, _, _)) = ws.sparse_node(goal) else {
        return Ok(None);
    };
    let mut path = Vec::new();
    let mut cur = goal;
    while let Some((_, pr, _)) = ws.sparse_node(cur) {
        path.push(cur);
        if cur == start || pr == NO_NODE {
            break;
        }
        cur = pr;
    }
    path.reverse();
    Ok(Some((total, path)))
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn shortest_path_dial_u32_avx2(
    ws: &mut Workspace,
    g: &CsrGraph,
    start: u32,
    goal: u32,
) -> Option<(f64, Vec<u32>)> {
    shortest_path_dial_u32_core::<K_AVX2>(ws, g, start, goal)
}

#[inline(always)]
fn shortest_path_dial_u32_core<const K: u8>(
    ws: &mut Workspace,
    g: &CsrGraph,
    start: u32,
    goal: u32,
) -> Option<(f64, Vec<u32>)> {
    let nu = g.num_nodes() as usize;
    ws.ensure_capacity(nu);
    let Workspace { bi_sp, dial2, .. } = ws;
    let b_gen = bi_sp.next_gen(nu);
    dial2.prepare(g.dial_ring_size, 4096);

    let si = start as usize;
    bi_sp.stamp[si] = b_gen;
    bi_sp.root[si] = 0;
    bi_sp.pr[si] = NO_NODE;
    dial2.cur_q = 0;
    dial2.push_unchecked(start, 0);

    let mask = dial2.ring_mask();
    let mut cur_q = 0u64;
    let mut found_d: Option<u32> = None;

    'outer: loop {
        let slot = (cur_q as usize) & mask;
        let du = cur_q as u32;
        while let Some(u) = dial2.pop_slot(slot) {
            let ui = u as usize;
            unsafe {
                if *bi_sp.root.get_unchecked(ui) != du {
                    continue;
                }
                if u == goal {
                    found_d = Some(du);
                    break 'outer;
                }
                let mut ei = *g.offset.get_unchecked(ui) as usize;
                let e_end = *g.offset.get_unchecked(ui + 1) as usize;
                while ei < e_end {
                    let vw = *g.nbr_vw.get_unchecked(ei);
                    let (v, nd) = (vw as u32, du + (vw >> 32) as u32);
                    let vi = v as usize;
                    if *bi_sp.stamp.get_unchecked(vi) != b_gen || nd < *bi_sp.root.get_unchecked(vi)
                    {
                        *bi_sp.stamp.get_unchecked_mut(vi) = b_gen;
                        *bi_sp.root.get_unchecked_mut(vi) = nd;
                        *bi_sp.pr.get_unchecked_mut(vi) = u;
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
    let total = found_d?;
    let mut path = Vec::new();
    let mut cur = goal;
    loop {
        path.push(cur);
        if cur == start {
            break;
        }
        cur = bi_sp.pr[cur as usize];
        if cur == NO_NODE {
            break;
        }
    }
    path.reverse();
    Some((total as f64, path))
}

pub fn voronoi(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    max_cost: f64,
    out: &mut Vec<SettledEntry>,
) -> Result<SolveResult, BpathError> {
    driving_distance(ws, g, seeds, max_cost, out)
}
