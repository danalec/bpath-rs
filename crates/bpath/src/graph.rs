use crate::queue::{dial_ring_size_for, DIAL_MIN_RING, DIAL_RING_CAP, DIAL_SCALE_DEFAULT};
use crate::BpathError;
use alloc::{vec, vec::Vec};

/// Pure-`core` exact integer check for IEEE-754 doubles.
#[inline(always)]
pub(crate) fn is_exact_int(x: f64) -> bool {
    let a = f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF);
    x.is_finite() && (a >= 4_503_599_627_370_496.0 || ((a as u64) as f64 == a))
}

/// Sentinel predecessor / root value indicating "no predecessor" (seed vertex).
pub const NO_NODE: u32 = u32::MAX;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edge {
    pub w: f64,
    pub v: u32,
}

#[derive(Debug, Clone)]
pub struct CsrGraph {
    pub(crate) n: u32,
    pub(crate) offset: Vec<u32>,
    pub(crate) edges: Vec<Edge>,
    /// Compact 8-byte SWAR packed `(w_u32 << 32) | v_u32` arcs for exact integer graphs.
    pub(crate) nbr_vw: Vec<u64>,
    pub(crate) max_w: f64,
    pub(crate) min_pos_w: f64,
    pub(crate) mean_weight: f64,
    pub(crate) all_int: bool,
    pub(crate) dial_ring_ok: bool,
    pub(crate) dial_scale: u64,
    pub(crate) dial_ring_size: usize,
}

impl CsrGraph {
    fn build_validated(n: u32, offset: Vec<u32>, edges: Vec<Edge>) -> Result<Self, BpathError> {
        let (mut max_w, mut min_pos_w, mut sum_w, mut all_int) =
            (0.0_f64, f64::INFINITY, 0.0, true);
        for &e in &edges {
            if e.v >= n {
                return Err(BpathError::VertexOutOfBounds);
            }
            if !e.w.is_finite() || e.w < 0.0 {
                return Err(BpathError::InvalidWeight);
            }
            if e.w > max_w {
                max_w = e.w;
            }
            if e.w > 0.0 && e.w < min_pos_w {
                min_pos_w = e.w;
            }
            if all_int && !is_exact_int(e.w) {
                all_int = false;
            }
            sum_w += e.w;
        }

        let nbr_vw = if all_int && max_w <= u32::MAX as f64 {
            edges
                .iter()
                .map(|e| ((e.w as u32 as u64) << 32) | (e.v as u64))
                .collect()
        } else {
            Vec::new()
        };

        let mean_weight = if edges.is_empty() {
            0.0
        } else {
            sum_w / edges.len() as f64
        };

        // Precompute Dial2 ring geometry & quantization scale (matching C99 bpath_prepare,
        // including Theta(n) ring cap to keep small/medium rings L1/L2-resident).
        let (mut scale, mut r);
        if all_int {
            if let Some(r1) = dial_ring_size_for(max_w, 1) {
                scale = 1u64;
                r = Some(r1);
            } else {
                scale = 1u64;
                r = None;
            }
        } else {
            scale = DIAL_SCALE_DEFAULT;
            r = dial_ring_size_for(max_w, scale);
            if let Some(r0) = r {
                let mut rn = DIAL_MIN_RING;
                let target_n = (n as usize).saturating_add(1);
                while rn < target_n && rn < DIAL_RING_CAP {
                    rn <<= 1;
                }
                if rn < r0 {
                    let s = if max_w > 0.0 {
                        let cap = (rn as f64 - 2.0) / max_w;
                        if cap > 1.0 {
                            cap as u64
                        } else {
                            1
                        }
                    } else {
                        1
                    };
                    if s < scale {
                        scale = s;
                        r = dial_ring_size_for(max_w, scale);
                    }
                }
            }
            while r.is_none() && scale > 1 {
                scale >>= 1;
                r = dial_ring_size_for(max_w, scale);
            }
        }

        let (dial_ring_ok, dial_scale, dial_ring_size) = match r {
            Some(rs) if !(max_w > 0.0 && max_w * (scale as f64) < 1.0) => (true, scale, rs),
            _ => (false, 1, 0),
        };

        Ok(Self {
            n,
            offset,
            edges,
            nbr_vw,
            max_w,
            min_pos_w,
            mean_weight,
            all_int,
            dial_ring_ok,
            dial_scale,
            dial_ring_size,
        })
    }

    pub fn from_directed<I: IntoIterator<Item = (u32, u32, f64)>>(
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
        let mut edges = vec![Edge { w: 0.0, v: 0 }; raw.len()];
        let mut cursor = offset[..n as usize].to_vec();
        for (u, v, w) in raw {
            let pos = cursor[u as usize] as usize;
            cursor[u as usize] += 1;
            edges[pos] = Edge { w, v };
        }
        Self::build_validated(n, offset, edges)
    }

    pub fn from_undirected<I: IntoIterator<Item = (u32, u32, f64)>>(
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

    pub fn from_raw_csr(n: u32, offset: Vec<u32>, edges: Vec<Edge>) -> Result<Self, BpathError> {
        if n == u32::MAX
            || offset.len() != n as usize + 1
            || offset[0] != 0
            || offset[n as usize] as usize != edges.len()
            || offset.windows(2).any(|w| w[0] > w[1])
        {
            return Err(BpathError::VertexOutOfBounds);
        }
        Self::build_validated(n, offset, edges)
    }

    #[must_use]
    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.n
    }
    #[must_use]
    #[inline]
    pub fn num_arcs(&self) -> usize {
        self.edges.len()
    }
    #[must_use]
    #[inline]
    pub fn neighbors(&self, u: u32) -> &[Edge] {
        &self.edges[self.arc_range(u)]
    }
    #[must_use]
    #[inline]
    pub fn arc_range(&self, u: u32) -> core::ops::Range<usize> {
        (self.offset[u as usize] as usize)..(self.offset[u as usize + 1] as usize)
    }
    #[must_use]
    #[inline]
    pub fn offsets(&self) -> &[u32] {
        &self.offset
    }
    #[must_use]
    #[inline]
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }
    #[must_use]
    #[inline]
    pub fn max_weight(&self) -> f64 {
        self.max_w
    }
    #[must_use]
    #[inline]
    pub fn min_positive_weight(&self) -> f64 {
        self.min_pos_w
    }
    #[must_use]
    #[inline]
    pub fn mean_weight(&self) -> f64 {
        self.mean_weight
    }
    #[must_use]
    #[inline]
    pub fn all_integer_weights(&self) -> bool {
        self.all_int
    }
}
