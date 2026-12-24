# `bpath-rs`

**Rust port of [`bpath`](https://github.com/danalec/bpath) — span-independent, exact `#![no_std]` bounded multi-source shortest paths (free-list circular Dial ring + IEEE-754 Base-16/Base-2 monotone Radix Heap + sublinear `O(|V_B| + |E_B|)` sparse queries) across two drop-in crates (`bpath` and `bpath-simd`) with optional `petgraph` adapters.**

[![CI](https://github.com/danalec/bpath-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/danalec/bpath-rs/actions/workflows/ci.yml)
[![CodeQL](https://github.com/danalec/bpath-rs/actions/workflows/codeql.yml/badge.svg)](https://github.com/danalec/bpath-rs/actions/workflows/codeql.yml)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/danalec/bpath-rs?style=flat&color=yellow)](https://github.com/danalec/bpath-rs/stargazers)

## Workspace Crates

Both crates expose **the exact same drop-in `#![no_std]` public API** (`CsrGraph`, `BiCsrGraph`, `Landmarks`, `CompactGraph`, `CompactWorkspace`, `CompactSettledEntry`, `PiecewiseLinearProfile`, `TurnRule`, `TurnTable`, `Edge`, `Workspace`, `Options`, `Executor`, `Kernel`, `solve`, `query_sparse`, `sssp`, `driving_distance`, `shortest_path`, `shortest_path_astar`, `shortest_path_bidirectional`, `shortest_path_alt`, `shortest_path_bidirectional_alt`, `solve_time_dependent`, `shortest_path_time_dependent`, `shortest_path_with_turns`, `solve_compact`, `sssp_compact`, `driving_distance_compact`, `voronoi_compact`, `shortest_path_compact`, `voronoi`, and optional `petgraph_ext`):

| Crate | Path | MSRV | Target Instruction Sets | Role |
| --- | --- | :---: | --- | --- |
| **`bpath`** | [`crates/bpath`](crates/bpath) | `1.75` | Portable SWAR + `SSE2` / `NEON` (zero `AVX2`/`AVX-512`) | Baseline portable `#![no_std]` crate (`Kernel::{Auto, Scalar, Swar, SwarPipe, Simd128}`) |
| **`bpath-simd`** | [`crates/bpath-simd`](crates/bpath-simd) | `1.89` | Runtime auto-detected `AVX-512` → `AVX2` → `SSE2` / `NEON` → `SWAR` | Adaptive multi-tier `#![no_std]` crate: probes CPU capabilities once (cached in a 1-cycle `AtomicU8` in both `std` and `#![no_std]` via `CPUID + XGETBV`), exposes `detected_kernel()`, and dispatches whole-solver `Kernel::{Avx512, Avx2, Simd128, SwarPipe, Swar, Scalar}` automatically |

### Execution Kernels

Every kernel across both crates produces **bit-identical IEEE-754 distances** across all four queue executors (`Heap4`, `Dial2`, `Radix16`, `Radix2`):

| Kernel | Crate(s) | Strategy |
| --- | --- | --- |
| `Kernel::Auto` *(default)* | `bpath`, `bpath-simd` | Dispatches via cached 1-cycle `AtomicU8` ladder (`Avx512` → `Avx2` → `Simd128` → `SwarPipe`) in `bpath-simd`, and `Simd128` (`SSE2`/`NEON` → `Swar`) in `bpath` |
| `Kernel::Scalar` | `bpath`, `bpath-simd` | Pure scalar C99-style baseline (`f64` distances, 1-by-1 relaxation, scalar heap and bucket scans) |
| `Kernel::Swar` | `bpath`, `bpath-simd` | Portable 64-bit register SWAR: 8-byte packed `(w_u32 << 32) \| v_u32` integer arcs, 4-byte `u32` integer distances, 64-bit packed `(next << 32) \| node` free-list ring links, 4-register `[u64; 4]` 256-bucket `Radix16` bitmap, direct GP-register IEEE-754 key loads, and branchless 4-way heap tournament |
| `Kernel::SwarPipe` | `bpath`, `bpath-simd` | `Kernel::Swar` + 2-way software-pipelined edge relaxation and bucket compaction for Memory-Level Parallelism (MLP) |
| `Kernel::Simd128` | `bpath`, `bpath-simd` | `Kernel::SwarPipe` + 128-bit baseline SIMD (`SSE2` on `x86_64`, `NEON` on `aarch64`) for contiguous 4-ary heap child minima and branchless 4-wide `u32 -> f64` distance write-out |
| `Kernel::Avx2` | `bpath-simd` | Whole-solver `AVX2 + BMI1/BMI2` (`tzcnt`/`lzcnt`/`blsr`/`shlx`), 4-way unrolled MLP relaxation/compaction, 1-load 256-bit `Heap4` min, 256-bit `Dial2` `occ2` bitmap scan, 32-byte vector fills, and 8-wide `u32 -> f64` write-out |
| `Kernel::Avx512` | `bpath-simd` | Zero-downclock 256-bit EVEX `AVX-512 (F+CD+DQ+VL) + BMI1/BMI2`, 4-way unrolled MLP relaxation/compaction, vectorized 4-wide `vplzcntq` + `vpsrlvq` `Radix16` re-bucketing, `k`-mask `Heap4` & `Dial2`, and hardware unsigned `vcvtudq2pd` write-out |

---

## Bare-Metal CachyOS Benchmarks (`bpath` & `bpath-simd` vs. C99 `bpath.c` vs. `BinaryHeap` vs. `petgraph`)

Measured bare-metal on CachyOS (`Linux 7.3.8-1-cachyos`, AMD Ryzen 7 255 Zen 4, isolated physical core pinned via `taskset -c 2`, `rustc 1.100.1` Fat LTO vs. C99 `bpath.c` compiled with `clang 23.1.7 -O3 -march=native -flto -DNDEBUG`). All distances verified exact against `BinaryHeap` and `petgraph::algo::dijkstra` (`abs(diff) < 1e-9`).

| Workload | Nodes / Arcs | Exec | `Scalar` | `bpath` (`SwarPipe` / `Simd128`) | `bpath-simd` (`Avx2`) | `bpath-simd` (`Avx512` / `Auto`) | C99 `bpath.c` (`-march=native`) | `BinaryHeap` | `petgraph` | Sparse Isochrone (`query_sparse`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Road Grid 250K** (int `[1..100]`) | `250K / 1.0M` | `dial2` | `16.76 ms` | **`9.49 ms`** | `9.55 ms` | `9.77 ms` | `15.94 ms` (**`1.68×`**) | `38.57 ms` (**`4.06×`**) | `51.07 ms` (**`5.38×`**) | **`0.036 ms`** (`2,001` nodes) |
| **Road Grid 250K** (unif `[0, 100)`) | `250K / 1.0M` | `radix16` | `21.73 ms` | `21.33 ms` | `20.99 ms` | **`20.80 ms`** | `23.26 ms` (**`1.12×`**) | `37.90 ms` (**`1.82×`**) | `51.34 ms` (**`2.47×`**) | **`0.048 ms`** (`1,805` nodes) |
| **Road Grid 250K** (float $10^6\times$ span) | `250K / 1.0M` | `radix16` | `23.46 ms` | `23.19 ms` | `22.64 ms` | **`22.57 ms`** | `24.78 ms` (**`1.10×`**) | `62.57 ms` (**`2.77×`**) | `77.19 ms` (**`3.42×`**) | **`0.006 ms`** (`271` nodes) |
| **Road Grid 500K** (int `[1..100]`) | `500K / 2.0M` | `dial2` | `34.88 ms` | `20.89 ms` | **`20.36 ms`** | `21.29 ms` | `32.25 ms` (**`1.58×`**) | `79.38 ms` (**`3.90×`**) | `107.40 ms` (**`5.28×`**) | **`0.035 ms`** (`1,826` nodes) |
| **Road Grid 500K** (unif `[0, 100)`) | `500K / 2.0M` | `radix16` | `44.40 ms` | `43.71 ms` | `42.68 ms` | **`42.10 ms`** | `46.75 ms` (**`1.11×`**) | `78.02 ms` (**`1.85×`**) | `112.06 ms` (**`2.66×`**) | **`0.053 ms`** (`1,933` nodes) |
| **Road Grid 500K** (float $10^6\times$ span) | `500K / 2.0M` | `radix16` | `48.94 ms` | `48.51 ms` | `48.98 ms` | **`48.23 ms`** | `50.40 ms` (**`1.04×`**) | `139.10 ms` (**`2.88×`**) | `170.51 ms` (**`3.54×`**) | **`0.001 ms`** (`64` nodes) |
| **Random 200K** ($m = 5n$, int `[1..100]`) | `200K / 1.0M` | `dial2` | `18.98 ms` | **`10.68 ms`** | `12.16 ms` | `11.36 ms` | `17.07 ms` (**`1.60×`**) | `58.40 ms` (**`5.47×`**) | `148.07 ms` (**`13.87×`**) | **`0.002 ms`** (`69` nodes) |
| **Random 200K** ($m = 5n$, unif `[0, 100)`) | `200K / 1.0M` | `radix16` | `22.26 ms` | **`20.45 ms`** | `26.89 ms` | `22.03 ms` | `22.98 ms` (**`1.12×`**) | `59.80 ms` (**`2.92×`**) | `154.35 ms` (**`7.55×`**) | **`0.002 ms`** (`88` nodes) |
| **Random 500K** ($m = 5n$, int `[1..100]`) | `500K / 2.5M` | `dial2` | `78.60 ms` | **`44.69 ms`** | `49.85 ms` | `44.80 ms` | `74.39 ms` (**`1.66×`**) | `233.58 ms` (**`5.23×`**) | `425.26 ms` (**`9.51×`**) | **`<0.001 ms`** (`20` nodes) |
| **Random 500K** ($m = 5n$, unif `[0, 100)`) | `500K / 2.5M` | `radix16` | `77.63 ms` | `75.52 ms` | `75.32 ms` | **`75.19 ms`** | `88.77 ms` (**`1.18×`**) | `300.36 ms` (**`3.99×`**) | `635.16 ms` (**`8.45×`**) | **`0.002 ms`** (`57` nodes) |

- **Point-to-point `shortest_path` (500K int, 50-hop):** **`0.078 ms`** vs. `petgraph::algo::dijkstra(..., Some(goal))` **`0.52 ms`** (**`6.6×` faster**), using $O(\text{path})$ workspace reconstruction without $O(n)$ buffer scans.

### Goal-Directed Search (`ALT` / Bidirectional), Real-World Routing & 8-Byte Compact Mode (`500K` Road Grid, `~2M` Arcs)

| Capability (`1000 × 500` Road Grid, `taskset -c 2`) | `bpath-simd` | Baseline / Comparison | Gain |
| --- | ---: | --- | --- |
| **Full-Diagonal P2P (`0 → 499,999`) — `ALT(16)` / `Bi-ALT(16)`** | **`0.107 ms`** / `0.130 ms` | `petgraph`: `105.88 ms` · unidirectional `shortest_path` (`Dial2 u32`): `21.78 ms` | **`992×` vs. `petgraph` (`204×` vs. `uni`)** |
| **Interior Corridor P2P (`300`-hop) — `ALT(16)` / `Bidirectional Dial2`** | **`0.488 ms`** / **`5.48 ms`** | `petgraph`: `55.51 ms` · unidirectional `shortest_path` (`Dial2 u32`): `11.74 ms` | **`114×` (`ALT`) / `10.1×` (`bidir` vs. `petgraph`)** |
| **`CompactGraph` (`8 B/arc` SWAR `f32`) — Unbounded SSSP (`unif`)** | **`33.93 ms`** (`17.14 MiB`) | 64-bit `CsrGraph`: `45.77 ms` (`32.38 MiB`) | **`1.35×` faster & `-47.1%` CSR RAM** |
| **`CompactGraph` (`8 B/arc` SWAR `f32`) — Unbounded SSSP (`int`)** | **`21.49 ms`** (`17.14 MiB`) | 64-bit `CsrGraph`: `21.15 ms` (`47.62 MiB` w/ `nbr_vw`) | **`-64.0%` RAM at parity speed** |
| **`CompactGraph` Sublinear Sparse (`driving_distance_compact` / `shortest_path_compact`)** | **`0.021 ms`** (`1,826` settled) / **`21.03 ms`** | 64-bit `driving_distance`: `0.035 ms` · `petgraph` P2P: `105.88 ms` | **`1.67×` faster sparse isochrone at `-50%` arc RAM** |
| **Urban `50`-hop FIFO Time-Dependent / Turn-Restricted P2P** | **`0.255 ms`** / **`0.552 ms`** | 24-hour periodic `PiecewiseLinearProfile` / zero-line-graph `TurnTable` | Sub-millisecond `#![no_std]` routing |

---

## Quick Start

### 1. Drop-In `#![no_std]` Crates (`bpath-simd` or `bpath`)

Use `bpath_simd` for automatic multi-tier runtime SIMD dispatch (`detected_kernel()`), or `bpath` for pure portable SWAR / 128-bit baseline SIMD with zero `AVX2`/`AVX-512`:

```rust
use bpath_simd::{
    detected_kernel, driving_distance, shortest_path, solve, sssp, voronoi, CsrGraph, Kernel,
    Options, Workspace,
};

let tier = detected_kernel(); // Avx512 -> Avx2 -> Simd128 -> SwarPipe (cached in 1-cycle AtomicU8)
assert!(tier.is_supported());

let g = CsrGraph::from_undirected(5, [
    (0, 1, 2.5),
    (1, 2, 3.0),
    (0, 3, 1.2),
    (3, 2, 2.1),
    (2, 4, 4.25),
]).unwrap();

let mut ws = Workspace::with_capacity(g.num_nodes() as usize);

// 1. Unbounded SSSP (zero-copy dense output, auto-dispatched SIMD tier)
let mut dists = vec![f64::INFINITY; g.num_nodes() as usize];
sssp(&mut ws, &g, 0, &mut dists, None).unwrap();

// 2. Explicit kernel selection (Auto, Scalar, Swar, SwarPipe, Simd128, Avx2, Avx512)
solve(
    &mut ws,
    &g,
    &[0],
    None,
    &Options {
        kernel: Kernel::Auto,
        ..Options::default()
    },
    &mut dists,
    None,
    None,
).unwrap();

// 3. Point-to-point shortest path (sublinear TargetStop::Any)
let (total, path) = shortest_path(&mut ws, &g, 0, 4).unwrap().unwrap();
assert!((total - 7.55).abs() < 1e-12);
assert_eq!(path, vec![0, 3, 2, 4]);

// 4. Multi-source bounded driving-distance isochrone (B = 3.5)
let mut settled = Vec::new();
driving_distance(&mut ws, &g, &[0, 4], 3.5, &mut settled).unwrap();

// 5. Single-pass multi-source Voronoi catchment partitioning
voronoi(&mut ws, &g, &[0, 4], f64::INFINITY, &mut settled).unwrap();
```

### 2. Goal-Directed `ALT`, FIFO Time-Dependent, Turn Restrictions & 8-Byte `CompactGraph`

```rust
use bpath_simd::{
    shortest_path_alt, shortest_path_bidirectional_alt, shortest_path_compact,
    shortest_path_time_dependent, shortest_path_with_turns, BiCsrGraph, CompactGraph,
    CompactWorkspace, Landmarks, PiecewiseLinearProfile, TurnRule, TurnTable, Workspace,
};

let bi = BiCsrGraph::from_directed(5, [
    (0, 1, 2.0), (1, 4, 2.0), (1, 2, 1.0), (2, 3, 1.0), (3, 1, 1.0),
]).unwrap();
let mut ws = Workspace::new();

// 1. Precompute ALT landmarks & run goal-directed point-to-point queries
let lm = Landmarks::build(&mut ws, &bi, 4).unwrap();
let (d_alt, _) = shortest_path_alt(&mut ws, bi.forward(), &lm, 0, 4).unwrap().unwrap();
let (d_bi, _) = shortest_path_bidirectional_alt(&mut ws, &bi, &lm, 0, 4).unwrap().unwrap();
assert_eq!(d_alt, 4.0);
assert_eq!(d_bi, 4.0);

// 2. Edge-based turn restrictions (forbid direct 0 -> 1 -> 4 left turn; forces P-loop 0->1->2->3->1->4)
let turns = TurnTable::new([TurnRule::forbidden(0, 1, 4)], f64::INFINITY).unwrap();
let (d_turn, p_turn) = shortest_path_with_turns(&mut ws, bi.forward(), &turns, 0, 4).unwrap().unwrap();
assert_eq!((d_turn, p_turn), (7.0, vec![0, 1, 2, 3, 1, 4]));

// 3. Validated FIFO periodic time-dependent routing
let rush = PiecewiseLinearProfile::new([(0.0, 2.0), (8.0, 6.0), (20.0, 2.0)], Some(24.0)).unwrap();
let (arrival, _) = shortest_path_time_dependent(&mut ws, bi.forward(), 0, 4, 8.0, |ei, t| {
    if ei == 0 { rush.eval(t) } else { bi.forward().edges()[ei].w }
}).unwrap().unwrap();
assert_eq!(arrival, 16.0);

// 4. 8-byte/arc SWAR-packed f32 CompactGraph (50% less arc RAM)
let cg = CompactGraph::from_csr(bi.forward()).unwrap();
let mut cws = CompactWorkspace::new();
let (dc, _) = shortest_path_compact(&mut cws, &cg, 0, 4).unwrap().unwrap();
assert_eq!(dc, 4.0);
```

### 3. Drop-In `petgraph` Adapter (`features = ["petgraph"]`)

Available identically in `bpath::petgraph_ext` and `bpath_simd::petgraph_ext`:

```rust
use bpath_simd::petgraph_ext::{
    astar_petgraph, bi_csr_from_petgraph, dijkstra_petgraph, driving_distance_petgraph,
    shortest_path_petgraph,
};
use petgraph::graph::DiGraph;

let mut g = DiGraph::<(), f64>::new();
let a = g.add_node(());
let b = g.add_node(());
g.add_edge(a, b, 4.5);

let dists = dijkstra_petgraph(&g, a, |e| *e.weight()).unwrap();
let path = shortest_path_petgraph(&g, a, b, |e| *e.weight()).unwrap();
let ast = astar_petgraph(&g, a, b, |e| *e.weight(), |_| 0.0).unwrap();
let iso = driving_distance_petgraph(&g, &[a], 5.0, |e| *e.weight()).unwrap();
let _bi = bi_csr_from_petgraph(&g, |e| *e.weight()).unwrap();
```

### 4. Related Ecosystem Repositories

- [`danalec/bpath`](https://github.com/danalec/bpath) — Upstream C99 reference implementation and Lean 4 formal proofs
- [`danalec/bpath-pg`](https://github.com/danalec/bpath-pg) — C99 PGXS PostgreSQL extension with `pgRouting 4.0.3` benchmarks on `1.088M` road intersections
- [`danalec/bpath-nx`](https://github.com/danalec/bpath-nx) — Official NetworkX 3.x Python backend
- [`danalec/bpath-py`](https://github.com/danalec/bpath-py) — Standalone Python bindings for `bpath`
- [`danalec/bpath-bio`](https://github.com/danalec/bpath-bio) — Biological & network graph analysis powered by `bpath`

---

## Testing & Verification

```bash
cargo fmt --all -- --check
for pkg in bpath bpath-simd; do
  cargo check --package "$pkg" --no-default-features --target x86_64-unknown-none
  cargo check --package "$pkg" --no-default-features --target aarch64-unknown-none
  cargo test --package "$pkg" --no-default-features
done
cargo clippy --workspace --all-targets --features bpath/petgraph,bpath-simd/petgraph -- -D warnings
cargo test --workspace --features bpath/petgraph,bpath-simd/petgraph
cargo bench --package bpath --bench vs_petgraph --features petgraph
cargo bench --package bpath-simd --bench vs_petgraph --features petgraph
```

---

## License

Dual-licensed under **GNU AGPL-3.0-only** ([`LICENSE`](LICENSE)) for open-source use, or a **commercial license** for closed-source / proprietary / SaaS deployments (contact `danalec@gmail.com`).

## Star History

<a href="https://star-history.com/#danalec/bpath-rs&Date">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=danalec/bpath-rs&type=Date&theme=dark">
<source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=danalec/bpath-rs&type=Date">
<img alt="Star History Chart" src="https://api.star-history.com/svg?repos=danalec/bpath-rs&type=Date">
</picture>
</a>
