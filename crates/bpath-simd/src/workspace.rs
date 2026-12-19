use crate::graph::NO_NODE;
use crate::queue::{Dial2, Heap4, Radix16, Radix2};
use alloc::{boxed::Box, vec::Vec};

#[derive(Default)]
pub(crate) struct GenStamp {
    pub stamp: Vec<u32>,
    pub cur: u32,
}

impl GenStamp {
    #[inline]
    pub fn next(&mut self, n: usize) -> u32 {
        if self.stamp.len() < n {
            self.stamp.fill(0);
            self.stamp.resize(n, 0);
            self.cur = 0;
        }
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.stamp.fill(0);
            self.cur = 1;
        }
        self.cur
    }
}

/// Structure-of-Arrays (SoA) generation-stamped sparse vertex state.
///
/// Keeping `stamp: Vec<u32>` separate packs 16 vertex stamps per 64-byte cache
/// line (vs. 2.6 vertices in a 24-byte AoS struct), cutting cache misses on
/// unvisited neighbor probes in `query_sparse`.
#[derive(Default)]
pub(crate) struct SparseBuffers {
    pub gen: u32,
    pub stamp: Vec<u32>,
    pub d: Vec<f64>,
    pub pr: Vec<u32>,
    pub root: Vec<u32>,
}

impl SparseBuffers {
    pub fn clear_for_cap(&mut self) {
        self.gen = 0;
        self.stamp.clear();
        self.d.clear();
        self.pr.clear();
        self.root.clear();
    }

    pub fn next_gen(&mut self, n: usize) -> u32 {
        if self.stamp.len() < n {
            self.stamp.fill(0);
            self.stamp.resize(n, 0);
            self.d.resize(n, f64::INFINITY);
            self.pr.resize(n, NO_NODE);
            self.root.resize(n, NO_NODE);
            self.gen = 0;
        }
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.stamp.fill(0);
            self.gen = 1;
        }
        self.gen
    }
}

/// Reusable solver workspace enabling zero-allocation repeated queries and
/// sublinear `O(|V_B| + |E_B|)` generation-stamped sparse queries.
#[derive(Default)]
pub struct Workspace {
    pub(crate) cap_n: usize,
    pub(crate) seed: GenStamp,
    pub(crate) tgt: GenStamp,
    pub(crate) settled: GenStamp,
    pub(crate) bi_settled: GenStamp,
    pub(crate) sp: SparseBuffers,
    pub(crate) bi_sp: SparseBuffers,
    pub(crate) dist_u32: Vec<u32>,
    pub(crate) seed_buf: Vec<(u64, u32)>,
    pub(crate) heap4: Heap4,
    pub(crate) dial2: Dial2,
    pub(crate) bi_dial2: Option<Box<Dial2>>,
    pub(crate) radix16: Radix16,
    pub(crate) bi_radix16: Option<Box<Radix16>>,
    pub(crate) radix2: Radix2,
}

impl Workspace {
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
    pub(crate) fn ensure_capacity(&mut self, n: usize) {
        if n > self.cap_n {
            self.cap_n = n;
            self.seed = GenStamp::default();
            self.tgt = GenStamp::default();
            self.settled = GenStamp::default();
            self.bi_settled = GenStamp::default();
            self.sp.clear_for_cap();
            self.bi_sp.clear_for_cap();
        }
    }

    /// Return `(dist, predecessor, root)` for vertex `v` from the latest sparse query, if reached.
    #[must_use]
    #[inline]
    pub fn sparse_node(&self, v: u32) -> Option<(f64, u32, u32)> {
        let vi = v as usize;
        let st = *self.sp.stamp.get(vi)?;
        (self.sp.gen != 0 && st == self.sp.gen).then(|| {
            // SAFETY: stamp, d, pr, and root are resized to identical lengths in next_gen.
            unsafe {
                (
                    *self.sp.d.get_unchecked(vi),
                    *self.sp.pr.get_unchecked(vi),
                    *self.sp.root.get_unchecked(vi),
                )
            }
        })
    }
}
