//! # `bpath` — Bounded Multi-Source Shortest Paths in Rust
//!
//! Span-independent, exact `#![no_std]` shortest-path engine unifying four
//! monotone priority-queue executors (`Heap4`, `Dial2`, `Radix16`, `Radix2`)
//! with selectable execution kernels (`Scalar`, `Swar`, `SwarPipe`, `Simd128`)
//! and sublinear `O(|V_B| + |E_B|)` generation-stamped sparse queries.

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod error;
mod graph;
mod queue;
mod solver;
mod workspace;

#[cfg(feature = "petgraph")]
pub mod petgraph_ext;

pub use error::BpathError;
pub use graph::{CsrGraph, Edge, NO_NODE};
pub use solver::{
    driving_distance, query_sparse, shortest_path, solve, sssp, voronoi, BoundMode, Executor,
    Kernel, Options, SettledEntry, SolveResult, TargetStop,
};
pub use workspace::Workspace;
