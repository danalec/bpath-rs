//! # `bpath-simd` — Bounded Multi-Source Shortest Paths with Runtime SIMD Auto-Detection
//!
//! Drop-in `#![no_std]` adaptive multi-tier SIMD variant of `bpath`: automatically detects
//! the highest instruction set supported by the host CPU once at runtime (cached in a
//! 1-cycle `AtomicU8` across `AVX-512 (F+CD+DQ+VL) + BMI1/BMI2` -> `AVX2 + BMI1/BMI2` ->
//! `SSE2` / `NEON` -> portable 64-bit `SwarPipe` / `Swar`) and dispatches each query to
//! a whole-solver monomorphized kernel with zero per-edge dispatch overhead.
//!
//! Use [`detected_kernel`] to inspect which SIMD tier was auto-selected on the current host.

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
    detected_kernel, driving_distance, query_sparse, shortest_path, solve, sssp, voronoi,
    BoundMode, Executor, Kernel, Options, SettledEntry, SolveResult, TargetStop,
};
pub use workspace::Workspace;
