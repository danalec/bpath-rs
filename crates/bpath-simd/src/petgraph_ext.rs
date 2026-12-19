use crate::astar::{shortest_path_astar, BiCsrGraph};
use crate::error::BpathError;
use crate::graph::CsrGraph;
use crate::solver::{driving_distance, shortest_path, sssp, SettledEntry};
use crate::workspace::Workspace;
use alloc::{vec, vec::Vec};
use petgraph::visit::{EdgeRef, IntoEdgeReferences, NodeCount, NodeIndexable};
use std::collections::HashMap;

/// Return type for point-to-point [`shortest_path_petgraph`] and [`astar_petgraph`] queries.
pub type PetgraphPathResult<N> = Result<Option<(f64, Vec<N>)>, BpathError>;

#[inline]
fn idx_u32<G: NodeIndexable>(
    graph: &G,
    node: G::NodeId,
    err: BpathError,
) -> Result<u32, BpathError> {
    u32::try_from(graph.to_index(node)).map_err(|_| err)
}

/// Convert any [`petgraph`] graph implementing [`NodeCount`] + [`NodeIndexable`] +
/// [`IntoEdgeReferences`] into a [`CsrGraph`].
pub fn csr_from_petgraph<G, F>(graph: G, mut edge_cost: F) -> Result<CsrGraph, BpathError>
where
    G: NodeCount + NodeIndexable + IntoEdgeReferences,
    F: FnMut(G::EdgeRef) -> f64,
{
    let n = u32::try_from(graph.node_bound()).map_err(|_| BpathError::VertexOutOfBounds)?;
    let mut arcs = Vec::new();
    for e in graph.edge_references() {
        let u = idx_u32(&graph, e.source(), BpathError::VertexOutOfBounds)?;
        let v = idx_u32(&graph, e.target(), BpathError::VertexOutOfBounds)?;
        arcs.push((u, v, edge_cost(e)));
    }
    CsrGraph::from_directed(n, arcs)
}

/// Convert a [`petgraph`] graph into a bidirectional [`BiCsrGraph`] (forward + reverse CSR) for
/// [`crate::shortest_path_bidirectional`] and [`crate::shortest_path_bidirectional_alt`].
pub fn bi_csr_from_petgraph<G, F>(graph: G, edge_cost: F) -> Result<BiCsrGraph, BpathError>
where
    G: NodeCount + NodeIndexable + IntoEdgeReferences,
    F: FnMut(G::EdgeRef) -> f64,
{
    let fwd = csr_from_petgraph(graph, edge_cost)?;
    Ok(BiCsrGraph::from_csr(fwd))
}

/// Drop-in high-performance replacement for [`petgraph::algo::dijkstra()`].
pub fn dijkstra_petgraph<G, F>(
    graph: G,
    start: G::NodeId,
    edge_cost: F,
) -> Result<HashMap<G::NodeId, f64>, BpathError>
where
    G: NodeCount + NodeIndexable + IntoEdgeReferences,
    G::NodeId: Eq + std::hash::Hash,
    F: FnMut(G::EdgeRef) -> f64,
{
    let src = idx_u32(&graph, start, BpathError::BadSource(u32::MAX))?;
    let csr = csr_from_petgraph(graph, edge_cost)?;
    let mut ws = Workspace::with_capacity(csr.num_nodes() as usize);
    let mut dists = vec![f64::INFINITY; csr.num_nodes() as usize];
    sssp(&mut ws, &csr, src, &mut dists, None)?;
    Ok(dists
        .iter()
        .enumerate()
        .filter(|(_, d)| d.is_finite())
        .map(|(i, &d)| (graph.from_index(i), d))
        .collect())
}

/// Point-to-point shortest path over a [`petgraph`] graph returning `(cost, path_of_NodeIds)`.
pub fn shortest_path_petgraph<G, F>(
    graph: G,
    start: G::NodeId,
    goal: G::NodeId,
    edge_cost: F,
) -> PetgraphPathResult<G::NodeId>
where
    G: NodeCount + NodeIndexable + IntoEdgeReferences,
    F: FnMut(G::EdgeRef) -> f64,
{
    let src = idx_u32(&graph, start, BpathError::BadSource(u32::MAX))?;
    let dst = idx_u32(&graph, goal, BpathError::BadTarget(u32::MAX))?;
    let csr = csr_from_petgraph(graph, edge_cost)?;
    let mut ws = Workspace::new();
    let res = shortest_path(&mut ws, &csr, src, dst)?;
    Ok(res.map(|(cost, path)| {
        (
            cost,
            path.into_iter()
                .map(|v| graph.from_index(v as usize))
                .collect(),
        )
    }))
}

/// Drop-in replacement for [`petgraph::algo::astar()`] over a consistent heuristic `estimate_cost`
/// using `bpath`'s monotone `Radix16` potential-shifted solver.
pub fn astar_petgraph<G, F, H>(
    graph: G,
    start: G::NodeId,
    goal: G::NodeId,
    edge_cost: F,
    mut estimate_cost: H,
) -> PetgraphPathResult<G::NodeId>
where
    G: NodeCount + NodeIndexable + IntoEdgeReferences,
    F: FnMut(G::EdgeRef) -> f64,
    H: FnMut(G::NodeId) -> f64,
{
    let src = idx_u32(&graph, start, BpathError::BadSource(u32::MAX))?;
    let dst = idx_u32(&graph, goal, BpathError::BadTarget(u32::MAX))?;
    let csr = csr_from_petgraph(graph, edge_cost)?;
    let mut ws = Workspace::new();
    let res = shortest_path_astar(&mut ws, &csr, src, dst, |u| {
        estimate_cost(graph.from_index(u as usize))
    })?;
    Ok(res.map(|(cost, path)| {
        (
            cost,
            path.into_iter()
                .map(|v| graph.from_index(v as usize))
                .collect(),
        )
    }))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PetgraphSettled<N> {
    pub node: N,
    pub root: N,
    pub dist: f64,
}

pub fn driving_distance_petgraph<G, F>(
    graph: G,
    seeds: &[G::NodeId],
    budget: f64,
    edge_cost: F,
) -> Result<Vec<PetgraphSettled<G::NodeId>>, BpathError>
where
    G: NodeCount + NodeIndexable + IntoEdgeReferences,
    F: FnMut(G::EdgeRef) -> f64,
{
    let mut seed_idxs: Vec<u32> = Vec::with_capacity(seeds.len());
    for &s in seeds {
        seed_idxs.push(idx_u32(&graph, s, BpathError::BadSource(u32::MAX))?);
    }
    let csr = csr_from_petgraph(graph, edge_cost)?;
    let mut settled: Vec<SettledEntry> = Vec::new();
    driving_distance(
        &mut Workspace::new(),
        &csr,
        &seed_idxs,
        budget,
        &mut settled,
    )?;
    Ok(settled
        .into_iter()
        .map(|e| PetgraphSettled {
            node: graph.from_index(e.v as usize),
            root: graph.from_index(e.root as usize),
            dist: e.d,
        })
        .collect())
}
