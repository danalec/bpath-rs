use bpath_simd::{
    detected_kernel, driving_distance, query_sparse, shortest_path, solve, sssp, voronoi,
    BoundMode, BpathError, CsrGraph, Executor, Kernel, Options, SettledEntry, TargetStop,
    Workspace, NO_NODE,
};
#[cfg(feature = "petgraph")]
use petgraph::algo::dijkstra as pg_dijkstra;
#[cfg(feature = "petgraph")]
use petgraph::graph::DiGraph;

const ALL_KERNELS: [Kernel; 7] = [
    Kernel::Auto,
    Kernel::Scalar,
    Kernel::Swar,
    Kernel::SwarPipe,
    Kernel::Simd128,
    Kernel::Avx2,
    Kernel::Avx512,
];

const ALL_EXECUTORS: [Executor; 5] = [
    Executor::Auto,
    Executor::Heap4,
    Executor::Dial2,
    Executor::Radix16,
    Executor::Radix2,
];

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_random_graph(n: u32, m: usize, max_w: f64, integer: bool, seed: u64) -> CsrGraph {
    let mut rng = seed;
    let mut arcs = Vec::with_capacity(m);
    for _ in 0..m {
        let u = (splitmix64(&mut rng) % n as u64) as u32;
        let v = (splitmix64(&mut rng) % n as u64) as u32;
        let r = (splitmix64(&mut rng) & 0xFFFF_FFFF) as f64 / (u32::MAX as f64);
        let w = if integer {
            (r * max_w).floor()
        } else {
            r * max_w
        };
        arcs.push((u, v, w));
    }
    CsrGraph::from_directed(n, arcs).unwrap()
}

#[test]
fn all_executors_and_kernels_agree_bit_for_bit_across_regimes() {
    let g_int_small = build_random_graph(3000, 12000, 500.0, true, 42);
    let g_int_large = build_random_graph(3000, 12000, 50_000.0, true, 4242);
    let g_flt_unif = build_random_graph(3000, 12000, 100.0, false, 777);
    let g_flt_wide = build_random_graph(3000, 12000, 1e6, false, 1337);

    let mut ws = Workspace::new();

    for (label, g) in [
        ("int_small_ring", &g_int_small),
        ("int_large_ring_64k", &g_int_large),
        ("float_uniform_dial", &g_flt_unif),
        ("float_wide", &g_flt_wide),
    ] {
        let mut ref_d = vec![f64::INFINITY; g.num_nodes() as usize];
        solve(
            &mut ws,
            g,
            &[0, 77, 1500],
            None,
            &Options {
                executor: Executor::Heap4,
                kernel: Kernel::Scalar,
                ..Options::default()
            },
            &mut ref_d,
            None,
            None,
        )
        .unwrap();

        for kernel in ALL_KERNELS {
            for exec in ALL_EXECUTORS {
                let mut d = vec![f64::INFINITY; g.num_nodes() as usize];
                let mut pr = vec![NO_NODE; g.num_nodes() as usize];
                let mut rt = vec![NO_NODE; g.num_nodes() as usize];
                let opts = Options {
                    executor: exec,
                    kernel,
                    ..Options::default()
                };
                solve(
                    &mut ws,
                    g,
                    &[0, 77, 1500],
                    None,
                    &opts,
                    &mut d,
                    Some(&mut pr),
                    Some(&mut rt),
                )
                .unwrap();

                for i in 0..g.num_nodes() as usize {
                    assert_eq!(
                        d[i].to_bits(),
                        ref_d[i].to_bits(),
                        "{label} exec={:?} kernel={:?} mismatch at node {i}: {} vs {}",
                        exec,
                        kernel,
                        d[i],
                        ref_d[i]
                    );
                }

                // Sparse mode must match dense mode bit-for-bit and emit monotone distances.
                let mut settled = Vec::new();
                query_sparse(&mut ws, g, &[0, 77, 1500], None, &opts, &mut settled).unwrap();
                let finite_cnt = ref_d.iter().filter(|x| x.is_finite()).count();
                assert_eq!(settled.len(), finite_cnt);
                for w in settled.windows(2) {
                    assert!(
                        w[0].d <= w[1].d,
                        "sparse output not monotone ({exec:?}/{kernel:?})"
                    );
                }
                for e in &settled {
                    assert_eq!(e.d.to_bits(), ref_d[e.v as usize].to_bits());
                }
            }
        }
    }
}

#[test]
fn signed_initial_potentials_exact_across_all_kernels_and_executors() {
    let g = build_random_graph(2500, 9000, 50.0, false, 999);
    let seeds = [3u32, 42, 800, 2100];
    let seed_d = [-120.5, -0.0, 15.25, -45.75];

    let mut ws = Workspace::new();
    let mut ref_d = vec![f64::INFINITY; g.num_nodes() as usize];
    solve(
        &mut ws,
        &g,
        &seeds,
        Some(&seed_d),
        &Options {
            executor: Executor::Heap4,
            kernel: Kernel::Scalar,
            ..Options::default()
        },
        &mut ref_d,
        None,
        None,
    )
    .unwrap();

    for kernel in ALL_KERNELS {
        for exec in [
            Executor::Auto,
            Executor::Heap4,
            Executor::Radix16,
            Executor::Radix2,
        ] {
            let mut d = vec![f64::INFINITY; g.num_nodes() as usize];
            solve(
                &mut ws,
                &g,
                &seeds,
                Some(&seed_d),
                &Options {
                    executor: exec,
                    kernel,
                    ..Options::default()
                },
                &mut d,
                None,
                None,
            )
            .unwrap();
            for i in 0..g.num_nodes() as usize {
                assert_eq!(d[i].to_bits(), ref_d[i].to_bits());
            }
        }
    }
}

#[test]
fn bounded_isochrone_exclusive_cardinality_and_voronoi_exact_on_grid() {
    let w = 40u32;
    let h = 40u32;
    let mut edges = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let u = y * w + x;
            if x + 1 < w {
                edges.push((u, u + 1, 1.0));
            }
            if y + 1 < h {
                edges.push((u, u + w, 1.0));
            }
        }
    }
    let g = CsrGraph::from_undirected(w * h, edges).unwrap();
    let mut ws = Workspace::new();

    let center = 20 * w + 20;
    let mut out = Vec::new();
    let res_dd = driving_distance(&mut ws, &g, &[center], 8.0, &mut out).unwrap();
    assert_eq!(res_dd.settled_count, 145);
    for kernel in ALL_KERNELS {
        let res = query_sparse(
            &mut ws,
            &g,
            &[center],
            None,
            &Options {
                budget: 8.0,
                kernel,
                ..Options::default()
            },
            &mut out,
        )
        .unwrap();
        assert_eq!(res.settled_count, 145);
        assert_eq!(out.len(), 145);

        let opts_exc = Options {
            budget: 8.0,
            bound_mode: BoundMode::Exclusive,
            kernel,
            ..Options::default()
        };
        query_sparse(&mut ws, &g, &[center], None, &opts_exc, &mut out).unwrap();
        assert_eq!(out.len(), 113);

        let opts_k = Options {
            max_settled: 25,
            kernel,
            ..Options::default()
        };
        let res_k = query_sparse(&mut ws, &g, &[center], None, &opts_k, &mut out).unwrap();
        assert!(res_k.early_stopped);
        assert_eq!(out.len(), 25);
    }

    let (dist, path) = shortest_path(&mut ws, &g, 0, w * h - 1).unwrap().unwrap();
    assert_eq!(dist, 78.0);
    assert_eq!(path.len(), 79);
    assert_eq!(path[0], 0);
    assert_eq!(*path.last().unwrap(), w * h - 1);

    let corners = [0, w - 1, (h - 1) * w, h * w - 1];
    let mut vor: Vec<SettledEntry> = Vec::new();
    voronoi(&mut ws, &g, &corners, f64::INFINITY, &mut vor).unwrap();
    assert_eq!(vor.len(), (w * h) as usize);
    for e in &vor {
        let x = (e.v % w) as i32;
        let y = (e.v / w) as i32;
        let rx = (e.root % w) as i32;
        let ry = (e.root / w) as i32;
        let d_root = ((x - rx).abs() + (y - ry).abs()) as f64;
        let d_min = corners
            .iter()
            .map(|&c| (x - (c % w) as i32).abs() + (y - (c / w) as i32).abs())
            .min()
            .unwrap() as f64;
        assert_eq!(e.d, d_min);
        assert_eq!(d_root, d_min);
    }
}

#[test]
fn target_stop_all_and_error_contracts() {
    let g = build_random_graph(500, 2500, 10.0, false, 7);
    let mut ws = Workspace::new();
    let targets = [10u32, 20, 30];
    let opts = Options {
        targets: &targets,
        target_stop: TargetStop::All,
        ..Options::default()
    };
    let mut out = Vec::new();
    let res = query_sparse(&mut ws, &g, &[0], None, &opts, &mut out).unwrap();
    assert!(res.settled_count <= 500);

    assert_eq!(
        CsrGraph::from_directed(5, [(0, 1, -1.0)]).unwrap_err(),
        BpathError::InvalidWeight
    );
    assert_eq!(
        CsrGraph::from_directed(5, [(0, 1, f64::NAN)]).unwrap_err(),
        BpathError::InvalidWeight
    );
    assert_eq!(
        sssp(&mut ws, &g, 999, &mut vec![0.0; 500], None).unwrap_err(),
        BpathError::BadSource(999)
    );
    assert_eq!(
        query_sparse(&mut ws, &g, &[1, 1], None, &Options::default(), &mut out).unwrap_err(),
        BpathError::DuplicateSeed(1)
    );
}

#[cfg(feature = "petgraph")]
#[test]
fn matches_petgraph_dijkstra_bit_for_bit() {
    let mut pg = DiGraph::<(), f64>::new();
    let nodes: Vec<_> = (0..400).map(|_| pg.add_node(())).collect();
    let mut rng = 2026u64;
    for _ in 0..2000 {
        let u = (splitmix64(&mut rng) % 400) as usize;
        let v = (splitmix64(&mut rng) % 400) as usize;
        let w = ((splitmix64(&mut rng) % 10_000) as f64) * 0.01;
        pg.add_edge(nodes[u], nodes[v], w);
    }

    let ref_map = pg_dijkstra(&pg, nodes[0], None, |e| *e.weight());
    let bp_map =
        bpath_simd::petgraph_ext::dijkstra_petgraph(&pg, nodes[0], |e| *e.weight()).unwrap();
    assert_eq!(ref_map.len(), bp_map.len());
    for (k, &v_ref) in &ref_map {
        let v_bp = bp_map[k];
        assert!((v_ref - v_bp).abs() < 1e-12, "mismatch {v_ref} vs {v_bp}");
    }
}

#[test]
fn edge_cases_zero_cycles_parallel_arcs_fractional_budgets_and_fallback() {
    // Zero-weight cycle (0 <-> 1 <-> 2), parallel arcs in adjacent pairs, and self-loops.
    let arcs = [
        (0, 1, 0.0),
        (1, 0, 0.0),
        (1, 2, 0.0),
        (2, 0, 0.0),
        (0, 0, 0.0),
        (0, 3, 10.0),
        (0, 3, 4.0),
        (0, 3, 7.0),
        (0, 3, 2.0),
        (3, 4, 3.0),
        (4, 4, 1.0),
    ];
    let g_zero = CsrGraph::from_directed(6, arcs).unwrap();
    let mut ws = Workspace::new();
    let mut ref_d = vec![f64::INFINITY; 6];
    solve(
        &mut ws,
        &g_zero,
        &[0],
        None,
        &Options {
            executor: Executor::Heap4,
            kernel: Kernel::Scalar,
            ..Options::default()
        },
        &mut ref_d,
        None,
        None,
    )
    .unwrap();
    assert_eq!(ref_d[0..5], [0.0, 0.0, 0.0, 2.0, 5.0]);
    assert!(ref_d[5].is_infinite());

    for kernel in ALL_KERNELS {
        for exec in ALL_EXECUTORS {
            let mut d = vec![f64::INFINITY; 6];
            solve(
                &mut ws,
                &g_zero,
                &[0],
                None,
                &Options {
                    executor: exec,
                    kernel,
                    ..Options::default()
                },
                &mut d,
                None,
                None,
            )
            .unwrap();
            for i in 0..6 {
                assert_eq!(d[i].to_bits(), ref_d[i].to_bits());
            }
        }
    }

    assert_eq!(shortest_path(&mut ws, &g_zero, 0, 5).unwrap(), None);
    assert_eq!(
        shortest_path(&mut ws, &g_zero, 2, 2).unwrap(),
        Some((0.0, vec![2]))
    );
    let (total, path) = shortest_path(&mut ws, &g_zero, 0, 4).unwrap().unwrap();
    assert_eq!(total, 5.0);
    assert_eq!(path, vec![0, 3, 4]);

    // Medium integer ring (max_w = 5000 fits 1<<20 Dial2 ring directly!)
    let g_med = CsrGraph::from_directed(
        3000,
        [(0, 1, 5.0), (1, 2, 3.0), (2, 3, 1.0), (3, 4, 5000.0)],
    )
    .unwrap();
    let mut out = Vec::new();
    let r_med = query_sparse(
        &mut ws,
        &g_med,
        &[0],
        None,
        &Options {
            budget: 8.5,
            bound_mode: BoundMode::Inclusive,
            ..Options::default()
        },
        &mut out,
    )
    .unwrap();
    assert_eq!(r_med.executor_used, Executor::Dial2);
    assert_eq!(out.len(), 3);

    // Huge weight past DIAL_RING_CAP (max_w = 2_000_000.0 > 1<<20) falls back to Radix16
    let g_huge = CsrGraph::from_directed(
        3000,
        [(0, 1, 5.0), (1, 2, 3.0), (2, 3, 1.0), (3, 4, 2_000_000.0)],
    )
    .unwrap();
    let r_huge = query_sparse(
        &mut ws,
        &g_huge,
        &[0],
        None,
        &Options {
            executor: Executor::Dial2,
            budget: 8.5,
            bound_mode: BoundMode::Inclusive,
            ..Options::default()
        },
        &mut out,
    )
    .unwrap();
    assert_eq!(r_huge.executor_used, Executor::Radix16);
    assert_eq!(out.len(), 3);

    // Parallel arcs across an 8-wide + 4-wide AVX-512 SIMD lane group (both integer and float)
    for integer in [true, false] {
        let off = if integer { 0.0 } else { 0.25 };
        let par_arcs = [
            (0, 1, 20.0 + off),
            (0, 1, 5.0 + off),
            (0, 2, 19.0 + off),
            (0, 1, 3.0 + off),
            (0, 2, 9.0 + off),
            (0, 2, 4.0 + off),
            (0, 1, 2.0 + off),
            (0, 3, 15.0 + off),
            (0, 3, 8.0 + off),
            (0, 3, 6.0 + off),
            (1, 3, 2.0 + off),
            (2, 3, 1.0 + off),
        ];
        let g_par = CsrGraph::from_directed(4, par_arcs).unwrap();
        let mut ref_p = vec![f64::INFINITY; 4];
        solve(
            &mut ws,
            &g_par,
            &[0],
            None,
            &Options {
                executor: Executor::Heap4,
                kernel: Kernel::Scalar,
                ..Options::default()
            },
            &mut ref_p,
            None,
            None,
        )
        .unwrap();
        for kernel in ALL_KERNELS {
            for exec in ALL_EXECUTORS {
                let mut d = vec![f64::INFINITY; 4];
                let mut pr = vec![NO_NODE; 4];
                let mut rt = vec![NO_NODE; 4];
                solve(
                    &mut ws,
                    &g_par,
                    &[0],
                    None,
                    &Options {
                        executor: exec,
                        kernel,
                        ..Options::default()
                    },
                    &mut d,
                    Some(&mut pr),
                    Some(&mut rt),
                )
                .unwrap();
                for i in 0..4 {
                    assert_eq!(d[i].to_bits(), ref_p[i].to_bits());
                }
            }
        }
    }

    let det = detected_kernel();
    assert_ne!(det, Kernel::Auto);
    assert!(det.is_supported());

    let r_zero_exc = query_sparse(
        &mut ws,
        &g_zero,
        &[0],
        None,
        &Options {
            budget: 0.0,
            bound_mode: BoundMode::Exclusive,
            ..Options::default()
        },
        &mut out,
    )
    .unwrap();
    assert_eq!(r_zero_exc.settled_count, 0);
}
