use crate::error::BpathError;
use crate::graph::CsrGraph;
use crate::solver::{driving_distance, sssp, SettledEntry};
use crate::workspace::Workspace;
use alloc::{vec, vec::Vec};
use petgraph::visit::{EdgeRef, IntoEdgeReferences, NodeCount, NodeIndexable};
use std::collections::HashMap;

pub fn csr_from_petgraph<G, F>(graph: G, mut edge_cost: F) -> Result<CsrGraph, BpathError>
where
    G: NodeCount + NodeIndexable + IntoEdgeReferences,
    F: FnMut(G::EdgeRef) -> f64,
{
    let n = u32::try_from(graph.node_bound()).map_err(|_| BpathError::VertexOutOfBounds)?;
    CsrGraph::from_directed(
        n,
        graph.edge_references().map(|e| {
            (
                graph.to_index(e.source()) as u32,
                graph.to_index(e.target()) as u32,
                edge_cost(e),
            )
        }),
    )
}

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
    let csr = csr_from_petgraph(graph, edge_cost)?;
    let mut ws = Workspace::with_capacity(csr.num_nodes() as usize);
    let mut dists = vec![f64::INFINITY; csr.num_nodes() as usize];
    sssp(
        &mut ws,
        &csr,
        graph.to_index(start) as u32,
        &mut dists,
        None,
    )?;
    Ok(dists
        .iter()
        .enumerate()
        .filter(|(_, d)| d.is_finite())
        .map(|(i, &d)| (graph.from_index(i), d))
        .collect())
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
    let csr = csr_from_petgraph(graph, edge_cost)?;
    let seed_idxs: Vec<u32> = seeds.iter().map(|&s| graph.to_index(s) as u32).collect();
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
