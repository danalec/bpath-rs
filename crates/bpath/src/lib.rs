//! # `bpath` — Bounded Multi-Source Shortest Paths in Rust
//!
//! Span-independent, exact `#![no_std]` shortest-path engine unifying four
//! monotone priority-queue executors (`Heap4`, `Dial2`, `Radix16`, `Radix2`),
//! selectable execution kernels (`Scalar`, `Swar`, `SwarPipe`, `Simd128`),
//! sublinear `O(|V_B| + |E_B|)` generation-stamped sparse queries, goal-directed
//! bidirectional / A\* / ALT (`Landmarks`) search, FIFO time-dependent & turn-restricted
//! routing, and 8-byte-per-arc `f32` continental compact mode (`CompactGraph`).
//!
//! ## Quick Start
//!
//! ```rust
//! use bpath::{
//!     BiCsrGraph, CompactGraph, CompactWorkspace, CsrGraph, Landmarks, PiecewiseLinearProfile,
//!     TurnRule, TurnTable, Workspace, shortest_path_bidirectional_alt, shortest_path_compact,
//!     shortest_path_time_dependent, shortest_path_with_turns, sssp,
//! };
//!
//! // 1. Dense SSSP & goal-directed Bidirectional ALT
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
//! // 2. Edge-based turn restrictions & FIFO time-dependent schedules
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
//! // 3. Continental 8-byte/arc `f32` CompactGraph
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
    driving_distance, query_sparse, shortest_path, solve, sssp, voronoi, BoundMode, Executor,
    Kernel, Options, SettledEntry, SolveResult, TargetStop,
};
pub use workspace::Workspace;
