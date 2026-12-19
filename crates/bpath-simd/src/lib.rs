//! # `bpath-simd` — Bounded Multi-Source Shortest Paths with Runtime SIMD Auto-Detection
//!
//! Drop-in `#![no_std]` adaptive multi-tier SIMD variant of `bpath`: automatically detects
//! the highest instruction set supported by the host CPU once at runtime (cached in a
//! 1-cycle `AtomicU8` across `AVX-512 (F+CD+DQ+VL) + BMI1/BMI2` -> `AVX2 + BMI1/BMI2` ->
//! `SSE2` / `NEON` -> portable 64-bit `SwarPipe` / `Swar`) and dispatches each query to
//! a whole-solver monomorphized kernel with zero per-edge dispatch overhead.
//!
//! Includes the full `bpath` v0.2 API: multi-source `solve`/`voronoi`/`driving_distance`,
//! goal-directed `BiCsrGraph` + `Landmarks` (`ALT`, bidirectional ALT, A\*), FIFO
//! time-dependent & turn-restricted routing, and 8-byte/arc `CompactGraph` (`f32`).
//!
//! ## Quick Start
//!
//! ```rust
//! use bpath_simd::{
//!     BiCsrGraph, CompactGraph, CompactWorkspace, CsrGraph, Landmarks, PiecewiseLinearProfile,
//!     TurnRule, TurnTable, Workspace, detected_kernel, shortest_path_bidirectional_alt,
//!     shortest_path_compact, shortest_path_time_dependent, shortest_path_with_turns, sssp,
//! };
//!
//! assert!(detected_kernel().is_supported());
//!
//! let g = CsrGraph::from_directed(4, [(0, 1, 2.0), (1, 2, 3.0), (2, 3, 4.0), (0, 3, 20.0)]).unwrap();
//! let mut ws = Workspace::new();
//! let mut dist = [f64::INFINITY; 4];
//! sssp(&mut ws, &g, 0, &mut dist, None).unwrap();
//! assert_eq!(dist[3], 9.0);
//!
//! let bi = BiCsrGraph::from_csr(g.clone());
//! let lm = Landmarks::build(&mut ws, &bi, 2).unwrap();
//! let (cost, path) = shortest_path_bidirectional_alt(&mut ws, &bi, &lm, 0, 3).unwrap().unwrap();
//! assert_eq!((cost, path.as_slice()), (9.0, &[0, 1, 2, 3][..]));
//!
//! let turns = TurnTable::new([TurnRule::forbidden(0, 1, 2)], f64::INFINITY).unwrap();
//! let (t_cost, _) = shortest_path_with_turns(&mut ws, &g, &turns, 0, 3).unwrap().unwrap();
//! assert_eq!(t_cost, 20.0);
//!
//! let rush = PiecewiseLinearProfile::new([(0.0, 2.0), (10.0, 12.0)], Some(24.0)).unwrap();
//! let (arr, _) = shortest_path_time_dependent(&mut ws, &g, 0, 3, 5.0, |ei, t| {
//!     if ei == 0 { rush.eval(t) } else { g.edges()[ei].w }
//! }).unwrap().unwrap();
//! assert_eq!(arr, 19.0);
//!
//! let cg = CompactGraph::from_csr(&g).unwrap();
//! let mut cws = CompactWorkspace::new();
//! let (ccost, cpath) = shortest_path_compact(&mut cws, &cg, 0, 3).unwrap().unwrap();
//! assert_eq!((ccost, cpath.as_slice()), (9.0, &[0, 1, 2, 3][..]));
//! ```

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod astar;
mod compact;
mod error;
mod graph;
mod queue;
mod routing;
mod solver;
mod workspace;

#[cfg(feature = "petgraph")]
pub mod petgraph_ext;

pub use astar::{
    shortest_path_alt, shortest_path_astar, shortest_path_bidirectional,
    shortest_path_bidirectional_alt, BiCsrGraph, Landmarks,
};
pub use compact::{
    driving_distance_compact, shortest_path_compact, solve_compact, sssp_compact, voronoi_compact,
    CompactGraph, CompactSettledEntry, CompactWorkspace,
};
pub use error::BpathError;
pub use graph::{CsrGraph, Edge, NO_NODE};
pub use routing::{
    shortest_path_time_dependent, shortest_path_with_turns, solve_time_dependent,
    PiecewiseLinearProfile, TurnRule, TurnTable,
};
pub use solver::{
    detected_kernel, driving_distance, query_sparse, shortest_path, solve, sssp, voronoi,
    BoundMode, Executor, Kernel, Options, SettledEntry, SolveResult, TargetStop,
};
pub use workspace::Workspace;
