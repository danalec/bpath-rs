//! Exact monotone priority-queue executors (`Heap4`, `Dial2`, `Radix16`, `Radix2`)
//! with runtime auto-dispatched `Scalar`, `Swar`, `SwarPipe`, `Simd128` (SSE2/NEON),
//! `Avx2`, and `Avx512` primitives.

use alloc::{boxed::Box, vec::Vec};

pub(crate) const DIAL_RING_CAP: usize = 1 << 20;
pub(crate) const DIAL_MIN_RING: usize = 64;
pub(crate) const DIAL_SCALE_DEFAULT: u64 = 1000;

#[cold]
#[inline(never)]
fn push_grow<T>(v: &mut Vec<T>, item: T) {
    v.reserve(v.len().max(16));
    v.push(item);
}

#[inline(always)]
fn fast_vec_push<T>(v: &mut Vec<T>, item: T) {
    let len = v.len();
    if len < v.capacity() {
        // SAFETY: len < capacity, so ptr.add(len) is valid and within allocation.
        unsafe {
            v.as_mut_ptr().add(len).write(item);
            v.set_len(len + 1);
        }
    } else {
        push_grow(v, item);
    }
}
pub(crate) const K_SCALAR: u8 = 0;
pub(crate) const K_SWAR: u8 = 1;
pub(crate) const K_SWAR_PIPE: u8 = 2;
pub(crate) const K_SIMD128: u8 = 3;
pub(crate) const K_AVX2: u8 = 4;
pub(crate) const K_AVX512: u8 = 5;

#[inline]
pub(crate) fn dial_ring_size_for(max_w: f64, scale: u64) -> Option<usize> {
    let q = max_w * (scale as f64);
    if !q.is_finite() || q < 0.0 || q >= (DIAL_RING_CAP - 1) as f64 {
        return None;
    }
    let need = (q as usize) + 2;
    let mut r = DIAL_MIN_RING;
    while r < need {
        r <<= 1;
    }
    (r <= DIAL_RING_CAP).then_some(r)
}

/// Branchless SWAR IEEE-754 total-order bijection (`f64 -> u64`) for signed finite doubles.
#[inline(always)]
pub(crate) fn f64_to_ord64(x: f64) -> u64 {
    let u = (x + 0.0).to_bits();
    u ^ (((u as i64) >> 63) as u64 | (1u64 << 63))
}

#[inline(always)]
pub(crate) fn ord64_to_f64(o: u64) -> f64 {
    f64::from_bits(o ^ (((!(o as i64)) >> 63) as u64 | (1u64 << 63)))
}

// ============================================================================
// Executor 0: 4-ary Comparison Heap (SoA layout)
// ============================================================================

#[derive(Default)]
pub(crate) struct Heap4 {
    d: Vec<f64>,
    v: Vec<u32>,
}

impl Heap4 {
    #[inline]
    pub fn clear(&mut self) {
        self.d.clear();
        self.v.clear();
    }

    #[inline(always)]
    pub fn push(&mut self, dist: f64, node: u32) {
        let mut idx = self.d.len();
        self.d.push(dist);
        self.v.push(node);
        // SAFETY: idx and p = (idx - 1) >> 2 are strictly < self.d.len() == self.v.len().
        unsafe {
            while idx > 0 {
                let p = (idx - 1) >> 2;
                let pd = *self.d.get_unchecked(p);
                if pd <= dist {
                    break;
                }
                *self.d.get_unchecked_mut(idx) = pd;
                *self.v.get_unchecked_mut(idx) = *self.v.get_unchecked(p);
                idx = p;
            }
            *self.d.get_unchecked_mut(idx) = dist;
            *self.v.get_unchecked_mut(idx) = node;
        }
    }

    #[inline(always)]
    pub fn pop<const K: u8>(&mut self) -> Option<(f64, u32)> {
        if self.d.is_empty() {
            return None;
        }
        // SAFETY: self.d is non-empty and self.v has identical length.
        unsafe {
            let min_d = *self.d.get_unchecked(0);
            let min_v = *self.v.get_unchecked(0);
            let last_d = self.d.pop().unwrap_unchecked();
            let last_v = self.v.pop().unwrap_unchecked();
            let nlen = self.d.len();
            if nlen > 0 {
                let mut idx = 0usize;
                let dp = self.d.as_mut_ptr();
                let vp = self.v.as_mut_ptr();
                while (idx << 2) + 1 < nlen {
                    let c1 = (idx << 2) + 1;
                    let (best, best_d) = if c1 + 3 < nlen {
                        if K == K_SCALAR {
                            let mut b = c1;
                            let mut bd = *dp.add(c1);
                            let d1 = *dp.add(c1 + 1);
                            if d1 < bd {
                                bd = d1;
                                b = c1 + 1;
                            }
                            let d2 = *dp.add(c1 + 2);
                            if d2 < bd {
                                bd = d2;
                                b = c1 + 2;
                            }
                            let d3 = *dp.add(c1 + 3);
                            if d3 < bd {
                                bd = d3;
                                b = c1 + 3;
                            }
                            (b, bd)
                        } else if K == K_SIMD128 {
                            Self::min4_simd128(dp.add(c1), c1)
                        } else if K == K_AVX2 || K == K_AVX512 {
                            Self::min4_avx256::<K>(dp.add(c1), c1)
                        } else {
                            // Branchless 2-level SWAR tournament
                            let (d0, d1, d2, d3) = (
                                *dp.add(c1),
                                *dp.add(c1 + 1),
                                *dp.add(c1 + 2),
                                *dp.add(c1 + 3),
                            );
                            let (b01, m01) = if d1 < d0 { (c1 + 1, d1) } else { (c1, d0) };
                            let (b23, m23) = if d3 < d2 { (c1 + 3, d3) } else { (c1 + 2, d2) };
                            if m23 < m01 {
                                (b23, m23)
                            } else {
                                (b01, m01)
                            }
                        }
                    } else {
                        let mut b = c1;
                        let mut bd = *dp.add(c1);
                        let mut j = c1 + 1;
                        while j < nlen {
                            let cd = *dp.add(j);
                            if cd < bd {
                                bd = cd;
                                b = j;
                            }
                            j += 1;
                        }
                        (b, bd)
                    };
                    if last_d <= best_d {
                        break;
                    }
                    *dp.add(idx) = best_d;
                    *vp.add(idx) = *vp.add(best);
                    idx = best;
                }
                *dp.add(idx) = last_d;
                *vp.add(idx) = last_v;
            }
            Some((min_d, min_v))
        }
    }

    #[inline(always)]
    unsafe fn min4_simd128(ptr: *const f64, c1: usize) -> (usize, f64) {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            // SAFETY: caller verified c1 + 3 < nlen; SSE2 is baseline x86_64 (no AVX2).
            unsafe {
                let v01 = _mm_loadu_pd(ptr);
                let v23 = _mm_loadu_pd(ptr.add(2));
                let m02 = _mm_min_pd(v01, v23);
                let shuf = _mm_unpackhi_pd(m02, m02);
                let m = _mm_min_sd(m02, shuf);
                let min_val = _mm_cvtsd_f64(m);
                let bcast = _mm_unpacklo_pd(m, m);
                let mask = (_mm_movemask_pd(_mm_cmpeq_pd(v01, bcast)) as u32)
                    | ((_mm_movemask_pd(_mm_cmpeq_pd(v23, bcast)) as u32) << 2);
                let off = (mask.trailing_zeros() as usize) & 3;
                return (c1 + off, min_val);
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::*;
            // SAFETY: caller verified c1 + 3 < nlen; NEON is baseline aarch64.
            unsafe {
                let v01 = vld1q_f64(ptr);
                let v23 = vld1q_f64(ptr.add(2));
                let m02 = vminq_f64(v01, v23);
                let min_val = vminvq_f64(m02);
                let bcast = vdupq_n_f64(min_val);
                let c01 = vceqq_f64(v01, bcast);
                let c23 = vceqq_f64(v23, bcast);
                let mask = ((vgetq_lane_u64::<0>(c01) & 1) as u32)
                    | (((vgetq_lane_u64::<1>(c01) & 1) as u32) << 1)
                    | (((vgetq_lane_u64::<0>(c23) & 1) as u32) << 2)
                    | (((vgetq_lane_u64::<1>(c23) & 1) as u32) << 3);
                let off = (mask.trailing_zeros() as usize) & 3;
                return (c1 + off, min_val);
            }
        }
        #[allow(unreachable_code)]
        // SAFETY: caller verified c1 + 3 < nlen.
        unsafe {
            let (d0, d1, d2, d3) = (*ptr, *ptr.add(1), *ptr.add(2), *ptr.add(3));
            let (b01, m01) = if d1 < d0 { (c1 + 1, d1) } else { (c1, d0) };
            let (b23, m23) = if d3 < d2 { (c1 + 3, d3) } else { (c1 + 2, d2) };
            if m23 < m01 {
                (b23, m23)
            } else {
                (b01, m01)
            }
        }
    }

    #[inline(always)]
    unsafe fn min4_avx256<const K: u8>(ptr: *const f64, c1: usize) -> (usize, f64) {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            // SAFETY: inlined inside matching #[target_feature(enable = "avx2/avx512...")]; c1 + 3 < nlen.
            unsafe {
                let v = _mm256_loadu_pd(ptr);
                let m1 = _mm256_min_pd(v, _mm256_permute_pd::<0b0101>(v));
                let m2 = _mm256_min_pd(m1, _mm256_permute2f128_pd::<0x01>(m1, m1));
                let min_val = _mm256_cvtsd_f64(m2);
                let mask = if K == K_AVX512 {
                    _mm256_cmp_pd_mask::<_CMP_EQ_OQ>(v, m2) as u32
                } else {
                    _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(v, m2)) as u32
                };
                let off = (mask.trailing_zeros() as usize) & 3;
                return (c1 + off, min_val);
            }
        }
        #[allow(unreachable_code)]
        unsafe {
            Self::min4_simd128(ptr, c1)
        }
    }
}

// ============================================================================
// Executor 1: Free-List Circular Dial Ring + 3-Level SWAR Occupancy Bitmap
// ============================================================================
//
// `pushes` packs `(next_u32 << 32) | node_u32` into one 64-bit SWAR word, with
// index 0 reserved as NIL and freed push slots recycled immediately onto
// `free_head` so the active push pool stays L1/L2-resident (~200-400 KiB even
// on million-node graphs instead of tens of megabytes of per-bucket Vecs).
//
// `bucket_head` and `bucket_q` grow lazily ONLY to the requested `ring_size`
// (e.g. 128 slots = 1.5 KiB total in L1d for integer weights in [0..100]),
// scaling smoothly up to `DIAL_RING_CAP = 1 << 20` (1,048,576 buckets) via a
// 3-level `u64` bitmap (`occ0` -> `occ1` -> `occ2: [u64; 4]`).

pub(crate) struct Dial2 {
    ring_size: usize,
    ring_mask: usize,
    occ0_words: usize,
    occ1_words: usize,
    occ0: Vec<u64>,
    occ1: [u64; 256],
    occ2: [u64; 4],
    bucket_head: Vec<u32>,
    bucket_q: Vec<u64>,
    /// Packed `(next_u32 << 32) | node_u32`; slot 0 is NIL sentinel.
    pushes: Vec<u64>,
    push_cnt: u32,
    free_head: u32,
    pub(crate) live: u32,
    pub(crate) cur_q: u64,
}

impl Default for Dial2 {
    fn default() -> Self {
        Self {
            ring_size: 0,
            ring_mask: 0,
            occ0_words: 0,
            occ1_words: 0,
            occ0: Vec::new(),
            occ1: [0; 256],
            occ2: [0; 4],
            bucket_head: Vec::new(),
            bucket_q: Vec::new(),
            pushes: Vec::new(),
            push_cnt: 1,
            free_head: 0,
            live: 0,
            cur_q: 0,
        }
    }
}

impl Dial2 {
    pub fn prepare(&mut self, ring_size: usize, init_reserve: usize) {
        debug_assert!(ring_size >= DIAL_MIN_RING && ring_size.is_power_of_two());
        if self.live != 0 || (self.occ2[0] | self.occ2[1] | self.occ2[2] | self.occ2[3]) != 0 {
            self.cleanup();
        }
        let need_occ0 = ring_size >> 6;
        if self.bucket_head.len() < ring_size {
            self.bucket_head.resize(ring_size, 0);
            self.bucket_q.resize(ring_size, 0);
            self.occ0.resize(need_occ0, 0);
        }
        let want = init_reserve.max(256) + 1;
        if self.pushes.is_empty() {
            self.pushes = Vec::with_capacity(want);
            self.pushes.push(0); // index 0 = NIL
        } else if self.pushes.capacity() < want {
            self.pushes.reserve(want - self.pushes.len());
        }
        self.ring_size = ring_size;
        self.ring_mask = ring_size - 1;
        self.occ0_words = need_occ0;
        self.occ1_words = (need_occ0 + 63) >> 6;
        self.push_cnt = 1;
        self.free_head = 0;
        self.live = 0;
        self.pushes.truncate(1);
    }

    /// O(occupied buckets) cleanup after an early-stopped query; zero `O(R)` memset.
    pub fn cleanup(&mut self) {
        for g2 in 0..4 {
            let mut m2 = self.occ2[g2];
            self.occ2[g2] = 0;
            while m2 != 0 {
                let b2 = m2.trailing_zeros() as usize;
                m2 &= m2 - 1;
                let w1_idx = (g2 << 6) | b2;
                let mut m1 = self.occ1[w1_idx];
                self.occ1[w1_idx] = 0;
                while m1 != 0 {
                    let b1 = m1.trailing_zeros() as usize;
                    m1 &= m1 - 1;
                    let w0_idx = (w1_idx << 6) | b1;
                    if w0_idx < self.occ0.len() {
                        let mut m0 = self.occ0[w0_idx];
                        self.occ0[w0_idx] = 0;
                        while m0 != 0 {
                            let b0 = m0.trailing_zeros() as usize;
                            m0 &= m0 - 1;
                            let slot = (w0_idx << 6) | b0;
                            if slot < self.bucket_head.len() {
                                self.bucket_head[slot] = 0;
                            }
                        }
                    }
                }
            }
        }
        self.live = 0;
        self.free_head = 0;
        self.push_cnt = 1;
        if !self.pushes.is_empty() {
            self.pushes.truncate(1);
        }
    }

    #[inline(always)]
    pub fn ring_mask(&self) -> usize {
        self.ring_mask
    }

    /// Push `(node, q)` returning `false` on ring window overflow (`q < cur_q` or `q - cur_q > ring_mask`).
    #[inline(always)]
    pub fn try_push(&mut self, node: u32, q: u64) -> bool {
        if q < self.cur_q || q - self.cur_q > self.ring_mask as u64 {
            return false;
        }
        self.push_unchecked(node, q);
        true
    }

    /// Unchecked push when caller guarantees `0 <= q - cur_q <= ring_mask` (always true for `scale == 1` exact integers).
    #[inline(always)]
    pub fn push_unchecked(&mut self, node: u32, q: u64) {
        let b = (q as usize) & self.ring_mask;
        // SAFETY: b <= ring_mask < bucket_head.len(), w0 < occ0.len(), w1 < 256, w2 < 4.
        unsafe {
            let prev = *self.bucket_head.get_unchecked(b);
            let packed = ((prev as u64) << 32) | (node as u64);
            let idx = if self.free_head != 0 {
                let fh = self.free_head;
                let entry = *self.pushes.get_unchecked(fh as usize);
                self.free_head = (entry >> 32) as u32;
                *self.pushes.get_unchecked_mut(fh as usize) = packed;
                fh
            } else {
                let id = self.push_cnt;
                self.push_cnt = id + 1;
                fast_vec_push(&mut self.pushes, packed);
                id
            };
            if prev == 0 {
                *self.bucket_q.get_unchecked_mut(b) = q;
                let w0 = b >> 6;
                *self.occ0.get_unchecked_mut(w0) |= 1u64 << (b & 63);
                let w1 = w0 >> 6;
                *self.occ1.get_unchecked_mut(w1) |= 1u64 << (w0 & 63);
                *self.occ2.get_unchecked_mut(w1 >> 6) |= 1u64 << (w1 & 63);
            }
            *self.bucket_head.get_unchecked_mut(b) = idx;
            self.live += 1;
        }
    }

    /// Pop one vertex from ring slot `b`, recycling its arena slot onto `free_head`.
    #[inline(always)]
    pub fn pop_slot(&mut self, b: usize) -> Option<u32> {
        // SAFETY: caller passes b = (cur & ring_mask) < bucket_head.len().
        unsafe {
            let head_ptr = self.bucket_head.get_unchecked_mut(b);
            let p = *head_ptr;
            if p == 0 {
                return None;
            }
            let entry = *self.pushes.get_unchecked(p as usize);
            *head_ptr = (entry >> 32) as u32;
            // Thread recycled slot p onto free_head.
            *self.pushes.get_unchecked_mut(p as usize) = (self.free_head as u64) << 32;
            self.free_head = p;
            self.live -= 1;
            Some(entry as u32)
        }
    }

    /// Clear occupancy bits for drained ring slot `b`.
    #[inline(always)]
    pub fn clear_slot_occ(&mut self, b: usize) {
        // SAFETY: b <= ring_mask < bucket_head.len().
        unsafe {
            let w0 = b >> 6;
            let m0 = *self.occ0.get_unchecked(w0) & !(1u64 << (b & 63));
            *self.occ0.get_unchecked_mut(w0) = m0;
            if m0 == 0 {
                let w1 = w0 >> 6;
                let m1 = *self.occ1.get_unchecked(w1) & !(1u64 << (w0 & 63));
                *self.occ1.get_unchecked_mut(w1) = m1;
                if m1 == 0 {
                    *self.occ2.get_unchecked_mut(w1 >> 6) &= !(1u64 << (w1 & 63));
                }
            }
        }
    }

    /// Find the next occupied bucket strictly after `b` in circular ring order, returning its quantized distance `bucket_q[nb]`.
    #[inline(always)]
    pub fn next_occupied_q<const K: u8>(&self, b: usize) -> Option<u64> {
        if self.live == 0 {
            return None;
        }
        let bit = b & 63;
        let w0_idx = b >> 6;
        // 1. Remainder of current level-0 64-bucket word.
        // SAFETY: w0_idx < occ0_words <= occ0.len().
        let rem0 = unsafe {
            if bit < 63 {
                *self.occ0.get_unchecked(w0_idx) & (!0u64 << (bit + 1))
            } else {
                0
            }
        };
        if rem0 != 0 {
            let nb = (w0_idx << 6) | (rem0.trailing_zeros() as usize);
            return Some(unsafe { *self.bucket_q.get_unchecked(nb) });
        }

        // 2. Fast single-register SWAR path when ring_size <= 4096 (occ1_words == 1).
        if K != K_SCALAR && self.occ1_words == 1 {
            let o1 = self.occ1[0];
            if o1 == 0 {
                return None;
            }
            let hi = if w0_idx < 63 {
                o1 & (!0u64 << (w0_idx + 1))
            } else {
                0
            };
            let next_w0 = (if hi != 0 { hi } else { o1 }).trailing_zeros() as usize;
            let ww = unsafe { *self.occ0.get_unchecked(next_w0) };
            let nb = (next_w0 << 6) | (ww.trailing_zeros() as usize);
            return Some(unsafe { *self.bucket_q.get_unchecked(nb) });
        }

        // 3. Full up-to-1M-bucket lookup across occ1 / occ2.
        if K == K_SCALAR {
            let w1 = w0_idx >> 6;
            let b1 = w0_idx & 63;
            let nw1 = self.occ1_words;
            for turn in 0..=nw1 {
                let mut j = w1 + turn;
                if j >= nw1 {
                    j -= nw1;
                }
                let mut s = unsafe { *self.occ1.get_unchecked(j) };
                if turn == 0 {
                    s = if b1 < 63 { s & (!0u64 << (b1 + 1)) } else { 0 };
                }
                if s != 0 {
                    let wi = (j << 6) | (s.trailing_zeros() as usize);
                    let ww = unsafe { *self.occ0.get_unchecked(wi) };
                    let nb = (wi << 6) | (ww.trailing_zeros() as usize);
                    return Some(unsafe { *self.bucket_q.get_unchecked(nb) });
                }
            }
            None
        } else {
            // O(1) 3-level SWAR / Simd128 hierarchy (zero loop over occ1_words!)
            let w1 = w0_idx >> 6;
            let b1 = w0_idx & 63;
            let rem1 = unsafe {
                if b1 < 63 {
                    *self.occ1.get_unchecked(w1) & (!0u64 << (b1 + 1))
                } else {
                    0
                }
            };
            if rem1 != 0 {
                let wi = (w1 << 6) | (rem1.trailing_zeros() as usize);
                let ww = unsafe { *self.occ0.get_unchecked(wi) };
                let nb = (wi << 6) | (ww.trailing_zeros() as usize);
                return Some(unsafe { *self.bucket_q.get_unchecked(nb) });
            }
            let g2 = w1 >> 6;
            let b2 = w1 & 63;
            let rem2 = if b2 < 63 {
                self.occ2[g2] & (!0u64 << (b2 + 1))
            } else {
                0
            };
            let target_w1 = if rem2 != 0 {
                (g2 << 6) | (rem2.trailing_zeros() as usize)
            } else {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                if K == K_AVX2 || K == K_AVX512 {
                    use core::arch::x86_64::*;
                    // Scan all 4 occ2 words (256 occ1 groups = 1M buckets) in one 256-bit load.
                    let m4 = unsafe {
                        let v = _mm256_loadu_si256(self.occ2.as_ptr() as *const __m256i);
                        if K == K_AVX512 {
                            _mm256_cmpneq_epi64_mask(v, _mm256_setzero_si256()) as u32
                        } else {
                            let eq0 = _mm256_cmpeq_epi64(v, _mm256_setzero_si256());
                            (_mm256_movemask_pd(_mm256_castsi256_pd(eq0)) as u32) ^ 0xF
                        }
                    };
                    if m4 != 0 {
                        let rot = ((m4 >> (g2 + 1)) | (m4 << (3 - g2))) & 0xF;
                        let step = (rot.trailing_zeros() as usize) + 1;
                        let ng = (g2 + step) & 3;
                        (ng << 6) | (self.occ2[ng].trailing_zeros() as usize)
                    } else {
                        (g2 << 6) | (self.occ2[g2].trailing_zeros() as usize)
                    }
                } else {
                    let mut found_g = None;
                    for step in 1..=4 {
                        let ng = (g2 + step) & 3;
                        if self.occ2[ng] != 0 {
                            found_g = Some((ng << 6) | (self.occ2[ng].trailing_zeros() as usize));
                            break;
                        }
                    }
                    match found_g {
                        Some(tw1) => tw1,
                        None => (g2 << 6) | (self.occ2[g2].trailing_zeros() as usize),
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
                {
                    let mut found_g = None;
                    for step in 1..=4 {
                        let ng = (g2 + step) & 3;
                        if self.occ2[ng] != 0 {
                            found_g = Some((ng << 6) | (self.occ2[ng].trailing_zeros() as usize));
                            break;
                        }
                    }
                    match found_g {
                        Some(tw1) => tw1,
                        None => (g2 << 6) | (self.occ2[g2].trailing_zeros() as usize),
                    }
                }
            };
            let s1 = unsafe { *self.occ1.get_unchecked(target_w1) };
            if s1 == 0 {
                return None;
            }
            let wi = (target_w1 << 6) | (s1.trailing_zeros() as usize);
            let ww = unsafe { *self.occ0.get_unchecked(wi) };
            let nb = (wi << 6) | (ww.trailing_zeros() as usize);
            Some(unsafe { *self.bucket_q.get_unchecked(nb) })
        }
    }
}

// ============================================================================
// Executors 2 & 3: Base-16 and Base-2 IEEE-754 Monotone Radix Heaps
// ============================================================================
//
// Key upgrades over naive Vec-based Radix Heaps:
//   1. `Radix16` represents all 256 buckets in a 4-word `[u64; 4]` SWAR bitmap
//      (32 bytes total = 4 registers; single bit-set on push; `occ[0]` fast
//      path covers levels 0..4 in one `tzcnt`; 128-bit SIMD mask in `Simd128`).
//   2. Single-pass in-place bucket compaction tracking `(min_k, max_k, min_idx)`
//      without an external `scratch` buffer or `Vec::retain` + second scan.
//   3. Direct extraction of `bk[min_idx]` without round-tripping through `b0`.
//   4. Bulk `b0.extend_from_slice(&bk[..rem])` (`memcpy`) whenever `min_k == max_k`
//      (all remaining entries tied), skipping `rem` individual `clz` re-pushes.

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RadixEnt {
    pub key: u64,
    pub v: u32,
}

pub(crate) struct Radix16 {
    pub last: u64,
    occ: [u64; 4],
    b0: Vec<RadixEnt>,
    buckets: Box<[Vec<RadixEnt>; 256]>,
}

impl Default for Radix16 {
    fn default() -> Self {
        let v: Vec<Vec<RadixEnt>> = (0..256).map(|_| Vec::new()).collect();
        let buckets: Box<[Vec<RadixEnt>; 256]> = match v.into_boxed_slice().try_into() {
            Ok(b) => b,
            Err(_) => unreachable!(),
        };
        Self {
            last: 0,
            occ: [0; 4],
            b0: Vec::new(),
            buckets,
        }
    }
}

impl Radix16 {
    pub fn clear(&mut self, init_last: u64) {
        self.b0.clear();
        for w in 0..4 {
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
    pub fn push(&mut self, key: u64, v: u32) {
        debug_assert!(key >= self.last);
        let e = RadixEnt { key, v };
        if key == self.last {
            fast_vec_push(&mut self.b0, e);
            return;
        }
        let bsr = 63 - (key ^ self.last).leading_zeros();
        let lvl = ((bsr >> 2) as usize) & 15;
        let dig = ((key >> (lvl << 2)) & 0xF) as usize;
        let bidx = (lvl << 4) | dig;
        // SAFETY: bidx < 256 and (bidx >> 6) < 4.
        unsafe {
            *self.occ.get_unchecked_mut(bidx >> 6) |= 1u64 << (bidx & 63);
            fast_vec_push(self.buckets.get_unchecked_mut(bidx), e);
        }
    }

    #[inline(always)]
    fn pop_next_bucket_idx(&mut self) -> Option<usize> {
        // Pure 4-register SWAR occupancy check (avoids GP->XMM store-forwarding stalls).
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
        if self.occ[2] != 0 {
            let b = self.occ[2].trailing_zeros() as usize;
            self.occ[2] &= self.occ[2] - 1;
            return Some(128 | b);
        }
        if self.occ[3] != 0 {
            let b = self.occ[3].trailing_zeros() as usize;
            self.occ[3] &= self.occ[3] - 1;
            return Some(192 | b);
        }
        None
    }

    #[inline(always)]
    pub fn pop_live<const K: u8>(
        &mut self,
        mut cur_key_of: impl FnMut(u32) -> u64,
    ) -> Option<(u64, u32)> {
        while let Some(e) = self.b0.pop() {
            if e.key == cur_key_of(e.v) {
                return Some((e.key, e.v));
            }
        }
        while let Some(bidx) = self.pop_next_bucket_idx() {
            // SAFETY: bidx < 256.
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
                if e.key == cur_key_of(e.v) {
                    self.last = e.key;
                    return Some((e.key, e.v));
                }
                continue;
            }
            // Single-pass in-place compaction inside buckets[bidx]
            let (min_k, max_k, min_idx, live) = unsafe {
                let bk = self.buckets.get_unchecked_mut(bidx);
                let ptr = bk.as_mut_ptr();
                let mut min_k = u64::MAX;
                let mut max_k = 0u64;
                let mut min_idx = 0usize;
                let mut live = 0usize;
                let mut i = 0usize;
                macro_rules! keep_if_live {
                    ($e:expr, $ck:expr) => {{
                        let e = $e;
                        if e.key == $ck {
                            *ptr.add(live) = e;
                            if e.key < min_k {
                                min_k = e.key;
                                min_idx = live;
                            }
                            if e.key > max_k {
                                max_k = e.key;
                            }
                            live += 1;
                        }
                    }};
                }
                if K == K_AVX2 || K == K_AVX512 {
                    while i + 4 <= len {
                        let (e0, e1, e2, e3) = (
                            *ptr.add(i),
                            *ptr.add(i + 1),
                            *ptr.add(i + 2),
                            *ptr.add(i + 3),
                        );
                        let (k0, k1, k2, k3) = (
                            cur_key_of(e0.v),
                            cur_key_of(e1.v),
                            cur_key_of(e2.v),
                            cur_key_of(e3.v),
                        );
                        keep_if_live!(e0, k0);
                        keep_if_live!(e1, k1);
                        keep_if_live!(e2, k2);
                        keep_if_live!(e3, k3);
                        i += 4;
                    }
                }
                if K == K_SWAR_PIPE || K == K_SIMD128 || K == K_AVX2 || K == K_AVX512 {
                    while i + 2 <= len {
                        let e0 = *ptr.add(i);
                        let e1 = *ptr.add(i + 1);
                        let k0 = cur_key_of(e0.v);
                        let k1 = cur_key_of(e1.v);
                        if e0.key == k0 {
                            *ptr.add(live) = e0;
                            if e0.key < min_k {
                                min_k = e0.key;
                                min_idx = live;
                            }
                            if e0.key > max_k {
                                max_k = e0.key;
                            }
                            live += 1;
                        }
                        if e1.key == k1 {
                            *ptr.add(live) = e1;
                            if e1.key < min_k {
                                min_k = e1.key;
                                min_idx = live;
                            }
                            if e1.key > max_k {
                                max_k = e1.key;
                            }
                            live += 1;
                        }
                        i += 2;
                    }
                }
                while i < len {
                    let e = *ptr.add(i);
                    if e.key == cur_key_of(e.v) {
                        *ptr.add(live) = e;
                        if e.key < min_k {
                            min_k = e.key;
                            min_idx = live;
                        }
                        if e.key > max_k {
                            max_k = e.key;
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
            // SAFETY: min_idx < live <= old capacity of buckets[bidx], untouched since set_len(0).
            let chosen_v = unsafe { (*self.buckets.get_unchecked(bidx).as_ptr().add(min_idx)).v };
            if live > 1 {
                let rem = live - 1;
                unsafe {
                    let ptr = self.buckets.get_unchecked_mut(bidx).as_mut_ptr();
                    *ptr.add(min_idx) = *ptr.add(rem);
                    if min_k == max_k {
                        // Bulk tie fast-path: single memcpy into b0, zero clz/re-bucketing!
                        let slice = core::slice::from_raw_parts(ptr, rem);
                        self.b0.extend_from_slice(slice);
                    } else {
                        let mut j = 0usize;
                        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                        if K == K_AVX512 && rem >= 8 {
                            use core::arch::x86_64::*;
                            // Zero-downclock 256-bit AVX-512VL/CD `vplzcntq ymm` + `vpsrlvq ymm` 4-wide re-bucketing!
                            let min_v = _mm256_set1_epi64x(min_k as i64);
                            let c63 = _mm256_set1_epi64x(63);
                            let c15 = _mm256_set1_epi64x(15);
                            while j + 4 <= rem {
                                let e01 = _mm256_loadu_pd(ptr.add(j) as *const f64);
                                let e23 = _mm256_loadu_pd(ptr.add(j + 2) as *const f64);
                                let k0213 =
                                    _mm256_castpd_si256(_mm256_shuffle_pd::<0b0000>(e01, e23));
                                let keys = _mm256_permute4x64_epi64::<0xD8>(k0213);
                                let neq = _mm256_cmpneq_epi64_mask(keys, min_v);
                                if neq == 0 {
                                    let slice = core::slice::from_raw_parts(ptr.add(j), 4);
                                    self.b0.extend_from_slice(slice);
                                } else {
                                    let lz = _mm256_lzcnt_epi64(_mm256_xor_si256(keys, min_v));
                                    let bsr = _mm256_sub_epi64(c63, lz);
                                    let lvl = _mm256_and_si256(_mm256_srli_epi64::<2>(bsr), c15);
                                    let dig = _mm256_and_si256(
                                        _mm256_srlv_epi64(keys, _mm256_slli_epi64::<2>(lvl)),
                                        c15,
                                    );
                                    let nbs = _mm256_cvtepi64_epi32(_mm256_or_si256(
                                        _mm256_slli_epi64::<4>(lvl),
                                        dig,
                                    ));
                                    let nb01 = _mm_cvtsi128_si64(nbs) as u64;
                                    let nb23 = _mm_cvtsi128_si64(_mm_srli_si128::<8>(nbs)) as u64;
                                    let b_arr = [
                                        (nb01 as u32) as usize,
                                        (nb01 >> 32) as usize,
                                        (nb23 as u32) as usize,
                                        (nb23 >> 32) as usize,
                                    ];
                                    for (lane, &nb) in b_arr.iter().enumerate() {
                                        let e = *ptr.add(j + lane);
                                        if (neq & (1 << lane)) == 0 {
                                            fast_vec_push(&mut self.b0, e);
                                        } else {
                                            *self.occ.get_unchecked_mut(nb >> 6) |=
                                                1u64 << (nb & 63);
                                            fast_vec_push(self.buckets.get_unchecked_mut(nb), e);
                                        }
                                    }
                                }
                                j += 4;
                            }
                        }
                        while j < rem {
                            let e = *ptr.add(j);
                            if e.key == min_k {
                                fast_vec_push(&mut self.b0, e);
                            } else {
                                let bsr = 63 - (e.key ^ min_k).leading_zeros();
                                let lvl = ((bsr >> 2) as usize) & 15;
                                let dig = ((e.key >> (lvl << 2)) & 0xF) as usize;
                                let nb = (lvl << 4) | dig;
                                *self.occ.get_unchecked_mut(nb >> 6) |= 1u64 << (nb & 63);
                                fast_vec_push(self.buckets.get_unchecked_mut(nb), e);
                            }
                            j += 1;
                        }
                    }
                }
            }
            return Some((min_k, chosen_v));
        }
        None
    }

    /// Pop the minimum-key unsettled vertex using a 4-byte settled-stamp predicate.
    #[inline(always)]
    pub fn pop_unsettled(
        &mut self,
        mut is_unsettled: impl FnMut(u32) -> bool,
    ) -> Option<(u64, u32)> {
        while let Some(e) = self.b0.pop() {
            if is_unsettled(e.v) {
                return Some((e.key, e.v));
            }
        }
        while let Some(bidx) = self.pop_next_bucket_idx() {
            // SAFETY: bidx < 256.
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
                if is_unsettled(e.v) {
                    self.last = e.key;
                    return Some((e.key, e.v));
                }
                continue;
            }
            let (min_k, max_k, min_idx, live) = unsafe {
                let bk = self.buckets.get_unchecked_mut(bidx);
                let ptr = bk.as_mut_ptr();
                let mut min_k = u64::MAX;
                let mut max_k = 0u64;
                let mut min_idx = 0usize;
                let mut live = 0usize;
                let mut i = 0usize;
                while i + 2 <= len {
                    let e0 = *ptr.add(i);
                    let e1 = *ptr.add(i + 1);
                    let ok0 = is_unsettled(e0.v);
                    let ok1 = is_unsettled(e1.v);
                    if ok0 {
                        *ptr.add(live) = e0;
                        if e0.key < min_k {
                            min_k = e0.key;
                            min_idx = live;
                        }
                        if e0.key > max_k {
                            max_k = e0.key;
                        }
                        live += 1;
                    }
                    if ok1 {
                        *ptr.add(live) = e1;
                        if e1.key < min_k {
                            min_k = e1.key;
                            min_idx = live;
                        }
                        if e1.key > max_k {
                            max_k = e1.key;
                        }
                        live += 1;
                    }
                    i += 2;
                }
                while i < len {
                    let e = *ptr.add(i);
                    if is_unsettled(e.v) {
                        *ptr.add(live) = e;
                        if e.key < min_k {
                            min_k = e.key;
                            min_idx = live;
                        }
                        if e.key > max_k {
                            max_k = e.key;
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
            let chosen_v = unsafe { (*self.buckets.get_unchecked(bidx).as_ptr().add(min_idx)).v };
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
                            if e.key == min_k {
                                fast_vec_push(&mut self.b0, e);
                            } else {
                                let bsr = 63 - (e.key ^ min_k).leading_zeros();
                                let lvl = ((bsr >> 2) as usize) & 15;
                                let dig = ((e.key >> (lvl << 2)) & 0xF) as usize;
                                let nb = (lvl << 4) | dig;
                                *self.occ.get_unchecked_mut(nb >> 6) |= 1u64 << (nb & 63);
                                fast_vec_push(self.buckets.get_unchecked_mut(nb), e);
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

pub(crate) struct Radix2 {
    pub last: u64,
    nonempty: u64,
    b0: Vec<RadixEnt>,
    buckets: Box<[Vec<RadixEnt>; 64]>,
}

impl Default for Radix2 {
    fn default() -> Self {
        let v: Vec<Vec<RadixEnt>> = (0..64).map(|_| Vec::new()).collect();
        let buckets: Box<[Vec<RadixEnt>; 64]> = match v.into_boxed_slice().try_into() {
            Ok(b) => b,
            Err(_) => unreachable!(),
        };
        Self {
            last: 0,
            nonempty: 0,
            b0: Vec::new(),
            buckets,
        }
    }
}

impl Radix2 {
    pub fn clear(&mut self, init_last: u64) {
        self.b0.clear();
        let mut m = self.nonempty;
        self.nonempty = 0;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            m &= m - 1;
            self.buckets[bit].clear();
        }
        self.last = init_last;
    }

    #[inline(always)]
    pub fn push(&mut self, key: u64, v: u32) {
        debug_assert!(key >= self.last);
        let e = RadixEnt { key, v };
        if key == self.last {
            fast_vec_push(&mut self.b0, e);
            return;
        }
        let bit = ((63 - (key ^ self.last).leading_zeros()) as usize) & 63;
        self.nonempty |= 1u64 << bit;
        // SAFETY: bit < 64.
        unsafe {
            fast_vec_push(self.buckets.get_unchecked_mut(bit), e);
        }
    }

    #[inline(always)]
    pub fn pop_live<const K: u8>(
        &mut self,
        mut cur_key_of: impl FnMut(u32) -> u64,
    ) -> Option<(u64, u32)> {
        while let Some(e) = self.b0.pop() {
            if e.key == cur_key_of(e.v) {
                return Some((e.key, e.v));
            }
        }
        while self.nonempty != 0 {
            let bidx = self.nonempty.trailing_zeros() as usize;
            self.nonempty &= self.nonempty - 1;
            // SAFETY: bidx < 64.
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
                if e.key == cur_key_of(e.v) {
                    self.last = e.key;
                    return Some((e.key, e.v));
                }
                continue;
            }
            let (min_k, max_k, min_idx, live) = unsafe {
                let bk = self.buckets.get_unchecked_mut(bidx);
                let ptr = bk.as_mut_ptr();
                let mut min_k = u64::MAX;
                let mut max_k = 0u64;
                let mut min_idx = 0usize;
                let mut live = 0usize;
                for i in 0..len {
                    let e = *ptr.add(i);
                    if e.key == cur_key_of(e.v) {
                        *ptr.add(live) = e;
                        if e.key < min_k {
                            min_k = e.key;
                            min_idx = live;
                        }
                        if e.key > max_k {
                            max_k = e.key;
                        }
                        live += 1;
                    }
                }
                bk.set_len(0);
                (min_k, max_k, min_idx, live)
            };
            if live == 0 {
                continue;
            }
            self.last = min_k;
            let chosen_v = unsafe { (*self.buckets.get_unchecked(bidx).as_ptr().add(min_idx)).v };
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
                            if e.key == min_k {
                                fast_vec_push(&mut self.b0, e);
                            } else {
                                let bit = ((63 - (e.key ^ min_k).leading_zeros()) as usize) & 63;
                                self.nonempty |= 1u64 << bit;
                                fast_vec_push(self.buckets.get_unchecked_mut(bit), e);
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
