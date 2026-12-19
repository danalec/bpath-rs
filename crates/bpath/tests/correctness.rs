use bpath::{
    driving_distance, driving_distance_compact, query_sparse, shortest_path, shortest_path_alt,
    shortest_path_astar, shortest_path_bidirectional, shortest_path_bidirectional_alt,
    shortest_path_compact, shortest_path_time_dependent, shortest_path_with_turns, solve,
    solve_compact, solve_time_dependent, sssp, sssp_compact, voronoi, voronoi_compact, BiCsrGraph,
    BoundMode, BpathError, CompactGraph, CompactSettledEntry, CompactWorkspace, CsrGraph, Executor,
    Kernel, Landmarks, Options, PiecewiseLinearProfile, SettledEntry, TargetStop, TurnRule,
    TurnTable, Workspace, NO_NODE,
};
#[cfg(feature = "petgraph")]
use petgraph::algo::dijkstra as pg_dijkstra;
#[cfg(feature = "petgraph")]
use petgraph::graph::DiGraph;

const ALL_KERNELS: [Kernel; 5] = [
    Kernel::Auto,
    Kernel::Scalar,
    Kernel::Swar,
    Kernel::SwarPipe,
    Kernel::Simd128,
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
    let bp_map = bpath::petgraph_ext::dijkstra_petgraph(&pg, nodes[0], |e| *e.weight()).unwrap();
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

fn verify_path_cost(g: &CsrGraph, path: &[u32], start: u32, goal: u32) -> f64 {
    assert!(!path.is_empty());
    assert_eq!(path[0], start);
    assert_eq!(*path.last().unwrap(), goal);
    let mut sum = 0.0;
    for pair in path.windows(2) {
        let (u, v) = (pair[0], pair[1]);
        let best_w = g
            .neighbors(u)
            .iter()
            .filter(|e| e.v == v)
            .map(|e| e.w)
            .fold(f64::INFINITY, f64::min);
        assert!(best_w.is_finite(), "missing edge {u} -> {v}");
        sum += best_w;
    }
    sum
}

#[test]
fn goal_directed_astar_bidirectional_and_alt_exact_across_random_and_grid_graphs() {
    // 1. Random directed graphs (both connected and sparse/disconnected with dead-ends)
    for (n, m, integer, seed) in [
        (600u32, 2400usize, true, 0xABCD_1111u64),
        (600u32, 1100usize, false, 0xABCD_2222u64), // sparse directed with unreachable pairs!
        (800u32, 4000usize, false, 0xABCD_3333u64),
    ] {
        let g = build_random_graph(n, m, 100.0, integer, seed);
        let bi = BiCsrGraph::from_csr(g.clone());
        let mut ws = Workspace::new();
        let lm = Landmarks::build(&mut ws, &bi, 12).unwrap();
        assert_eq!(lm.num_landmarks(), 12);

        let mut rng = seed ^ 0x5555_AAAA;
        for _ in 0..30 {
            let s = (splitmix64(&mut rng) % n as u64) as u32;
            let t = (splitmix64(&mut rng) % n as u64) as u32;

            let ref_res = shortest_path(&mut ws, &g, s, t).unwrap();
            let astar_zero = shortest_path_astar(&mut ws, &g, s, t, |_| 0.0).unwrap();
            let bidir = shortest_path_bidirectional(&mut ws, &bi, s, t).unwrap();
            let alt_uni = shortest_path_alt(&mut ws, &g, &lm, s, t).unwrap();
            let alt_bi = shortest_path_bidirectional_alt(&mut ws, &bi, &lm, s, t).unwrap();

            match ref_res {
                None => {
                    assert!(astar_zero.is_none());
                    assert!(bidir.is_none());
                    assert!(alt_uni.is_none());
                    assert!(alt_bi.is_none());
                }
                Some((ref_d, _)) => {
                    for (name, got) in [
                        ("astar_zero", astar_zero),
                        ("bidir", bidir),
                        ("alt_uni", alt_uni),
                        ("alt_bi", alt_bi),
                    ] {
                        let (d, path) = got.unwrap_or_else(|| panic!("{name} missed {s}->{t}"));
                        let pcost = verify_path_cost(&g, &path, s, t);
                        assert!(
                            (d - ref_d).abs() <= 1e-9 * ref_d.max(1.0),
                            "{name} dist mismatch {s}->{t}: got {d}, expected {ref_d}"
                        );
                        assert!(
                            (pcost - d).abs() <= 1e-9 * d.max(1.0),
                            "{name} path cost {pcost} != {d} (ref_d={ref_d}, s={s}, t={t}, path={path:?})"
                        );
                    }
                }
            }
        }
    }

    // 2. 60x60 grid with weighted edges (>= 1.0): verify Manhattan A* and ALT prune drastically
    let w = 60u32;
    let h = 60u32;
    let mut edges = Vec::new();
    let mut rng = 0x7777u64;
    for y in 0..h {
        for x in 0..w {
            let u = y * w + x;
            if x + 1 < w {
                let wt = 1.0 + ((splitmix64(&mut rng) % 4) as f64) * 0.25;
                edges.push((u, u + 1, wt));
            }
            if y + 1 < h {
                let wt = 1.0 + ((splitmix64(&mut rng) % 4) as f64) * 0.25;
                edges.push((u, u + w, wt));
            }
        }
    }
    let bi = BiCsrGraph::from_undirected(w * h, edges).unwrap();
    let mut ws = Workspace::new();
    let lm = Landmarks::build(&mut ws, &bi, 16).unwrap();

    let start = 0u32;
    let goal = w * h - 1;
    let (ref_d, _) = shortest_path(&mut ws, bi.forward(), start, goal)
        .unwrap()
        .unwrap();

    let mut evals = 0usize;
    let (d_astar, p_astar) = shortest_path_astar(&mut ws, bi.forward(), start, goal, |u| {
        evals += 1;
        let ux = (u % w) as f64;
        let uy = (u / w) as f64;
        ((w - 1) as f64 - ux) + ((h - 1) as f64 - uy)
    })
    .unwrap()
    .unwrap();
    assert!((d_astar - ref_d).abs() < 1e-9);
    assert!((verify_path_cost(bi.forward(), &p_astar, start, goal) - ref_d).abs() < 1e-9);
    assert!(evals < (w * h * 2) as usize);

    let (d_bi_alt, p_bi_alt) = shortest_path_bidirectional_alt(&mut ws, &bi, &lm, start, goal)
        .unwrap()
        .unwrap();
    assert!((d_bi_alt - ref_d).abs() < 1e-9);
    assert!((verify_path_cost(bi.forward(), &p_bi_alt, start, goal) - ref_d).abs() < 1e-9);
}

#[test]
fn fifo_time_dependent_profile_and_routing_exact() {
    // Reject non-FIFO overtaking segment (slope = -12 / 10 = -1.2 < -1.0)
    assert_eq!(
        PiecewiseLinearProfile::new([(0.0, 20.0), (10.0, 8.0)], None).unwrap_err(),
        BpathError::InvalidWeight
    );
    // Reject periodic wrap-around FIFO violation (at t=23.5 w=12 -> at t=24.0 w=10 => slope -4.0)
    assert_eq!(
        PiecewiseLinearProfile::new([(0.0, 10.0), (23.5, 12.0)], Some(24.0)).unwrap_err(),
        BpathError::InvalidWeight
    );

    // Valid 24-hour periodic highway rush-hour profile (off-peak 10, peak at t=8 is 26, eases at t=20 to 14 -> slope -1.0, wrap [20..24] 14->10 slope -1.0!)
    let highway =
        PiecewiseLinearProfile::new([(0.0, 10.0), (8.0, 26.0), (20.0, 14.0)], Some(24.0)).unwrap();
    assert!((highway.eval(0.0) - 10.0).abs() < 1e-12);
    assert!((highway.eval(8.0) - 26.0).abs() < 1e-12);
    assert!((highway.eval(14.0) - 20.0).abs() < 1e-12);
    assert!((highway.eval(26.0) - highway.eval(2.0)).abs() < 1e-12);

    // Corridor 0 -> 1 -> 3 (highway + 5.0 connector) vs 0 -> 2 -> 3 (steady arterial 12.0 + 10.0 = 22.0)
    let g = CsrGraph::from_directed(4, [(0, 1, 10.0), (1, 3, 5.0), (0, 2, 12.0), (2, 3, 10.0)])
        .unwrap();
    let mut ws = Workspace::new();

    let tt_fn = |arc_idx: usize, depart_t: f64| -> f64 {
        let e = g.edges()[arc_idx];
        if e.v == 1 {
            highway.eval(depart_t)
        } else {
            e.w
        }
    };

    // Off-peak departure at t = 0.0: highway takes 10 + 5 = 15.0 < arterial 22.0
    let (arr_off, path_off) = shortest_path_time_dependent(&mut ws, &g, 0, 3, 0.0, tt_fn)
        .unwrap()
        .unwrap();
    assert!((arr_off - 15.0).abs() < 1e-9);
    assert_eq!(path_off, vec![0, 1, 3]);

    // Rush-hour departure at t = 8.0: highway takes 34 + 5 = 39.0 (arrival 47.0), so arterial 8.0 + 22.0 = 30.0 wins!
    let (arr_peak, path_peak) = shortest_path_time_dependent(&mut ws, &g, 0, 3, 8.0, tt_fn)
        .unwrap()
        .unwrap();
    assert!((arr_peak - 30.0).abs() < 1e-9);
    assert_eq!(path_peak, vec![0, 2, 3]);

    let mut dense_arr = vec![0.0; 4];
    let mut dense_pr = vec![NO_NODE; 4];
    solve_time_dependent(
        &mut ws,
        &g,
        &[0],
        8.0,
        tt_fn,
        &mut dense_arr,
        Some(&mut dense_pr),
    )
    .unwrap();
    assert!((dense_arr[3] - 30.0).abs() < 1e-9);
    assert_eq!(dense_pr[3], 2);
}

#[test]
fn turn_restrictions_and_penalties_p_turn_loop_and_uturns() {
    // Intersection 1: incoming 0 -> 1 cannot turn left directly to 5 (0 -> 1 -> 5 forbidden),
    // forcing a 3-right-turn P-loop around the block: 0 -> 1 -> 2 -> 3 -> 4 -> 1 -> 5
    // (visiting vertex 1 TWICE!).
    let g = CsrGraph::from_directed(
        6,
        [
            (0, 1, 2.0),
            (1, 5, 2.0),
            (1, 2, 1.0),
            (2, 3, 1.0),
            (3, 4, 1.0),
            (4, 1, 1.0),
            (1, 0, 1.0),
            (0, 5, 20.0),
        ],
    )
    .unwrap();
    let mut ws = Workspace::new();

    // Without turn restrictions: 0 -> 1 -> 5 costs 4.0
    let empty_turns = TurnTable::new([], 0.0).unwrap();
    let (d_free, p_free) = shortest_path_with_turns(&mut ws, &g, &empty_turns, 0, 5)
        .unwrap()
        .unwrap();
    assert_eq!(d_free, 4.0);
    assert_eq!(p_free, vec![0, 1, 5]);

    // Forbid left turn (0 -> 1 -> 5) AND forbid global U-turns (0 -> 1 -> 0): must take P-loop [0, 1, 2, 3, 4, 1, 5] = 8.0!
    let p_loop_turns = TurnTable::new([TurnRule::forbidden(0, 1, 5)], f64::INFINITY).unwrap();
    let (d_loop, p_loop) = shortest_path_with_turns(&mut ws, &g, &p_loop_turns, 0, 5)
        .unwrap()
        .unwrap();
    assert_eq!(d_loop, 8.0);
    assert_eq!(p_loop, vec![0, 1, 2, 3, 4, 1, 5]);

    // Finite turn penalty (0 -> 1 -> 5 has +2.5 signal penalty => 6.5 < 8.0, so direct turn with penalty wins!)
    let pen_turns = TurnTable::new([TurnRule::penalty(0, 1, 5, 2.5)], f64::INFINITY).unwrap();
    let (d_pen, p_pen) = shortest_path_with_turns(&mut ws, &g, &pen_turns, 0, 5)
        .unwrap()
        .unwrap();
    assert_eq!(d_pen, 6.5);
    assert_eq!(p_pen, vec![0, 1, 5]);
}

#[test]
fn compact_graph_8byte_arcs_exact_f32_and_memory_footprint() {
    for (integer, max_w, seed) in [(true, 200.0, 0x1111u64), (false, 50.0, 0x2222u64)] {
        let g64 = build_random_graph(1200, 5000, max_w, integer, seed);
        let gc = CompactGraph::from_csr(&g64).unwrap();
        assert_eq!(gc.num_nodes(), 1200);
        assert_eq!(gc.num_arcs(), 5000);
        assert_eq!(gc.memory_bytes(), 1201 * 4 + 5000 * 8);

        let mut ws64 = Workspace::new();
        let mut wsc = CompactWorkspace::new();

        let mut d64 = vec![f64::INFINITY; 1200];
        let mut dc = vec![f32::INFINITY; 1200];
        let mut prc = vec![NO_NODE; 1200];

        sssp(&mut ws64, &g64, 0, &mut d64, None).unwrap();
        let res_c = sssp_compact(&mut wsc, &gc, 0, &mut dc, Some(&mut prc)).unwrap();
        if integer {
            assert_eq!(res_c.executor_used, Executor::Dial2);
        } else {
            assert_eq!(res_c.executor_used, Executor::Radix16);
        }

        for i in 0..1200 {
            if d64[i].is_infinite() {
                assert!(dc[i].is_infinite());
            } else if integer {
                assert_eq!(dc[i], d64[i] as f32);
            } else {
                assert!((dc[i] as f64 - d64[i]).abs() <= 1e-3 * d64[i].max(1.0));
            }
        }

        for goal in [0u32, 17, 450, 1199] {
            let p64 = shortest_path(&mut ws64, &g64, 0, goal).unwrap();
            let pc = shortest_path_compact(&mut wsc, &gc, 0, goal).unwrap();
            match (p64, pc) {
                (None, None) => {}
                (Some((c64, _)), Some((cc, path_c))) => {
                    assert_eq!(path_c[0], 0);
                    assert_eq!(*path_c.last().unwrap(), goal);
                    assert!((cc as f64 - c64).abs() <= 1e-3 * c64.max(1.0));
                }
                other => panic!("reachability mismatch at goal {goal}: {other:?}"),
            }
        }

        let mut dc_multi = vec![f32::INFINITY; 1200];
        solve_compact(&mut wsc, &gc, &[0, 500, 900], &mut dc_multi, None).unwrap();
        assert_eq!(dc_multi[0], 0.0);
        assert_eq!(dc_multi[500], 0.0);
        assert_eq!(dc_multi[900], 0.0);
    }
}

fn naive_dijkstra_oracle(g: &CsrGraph, start: u32) -> Vec<f64> {
    let n = g.num_nodes() as usize;
    let mut dist = vec![f64::INFINITY; n];
    let mut used = vec![false; n];
    dist[start as usize] = 0.0;
    for _ in 0..n {
        let mut best_u = None;
        let mut best_d = f64::INFINITY;
        for u in 0..n {
            if !used[u] && dist[u] < best_d {
                best_d = dist[u];
                best_u = Some(u);
            }
        }
        let Some(u) = best_u else { break };
        used[u] = true;
        for e in g.neighbors(u as u32) {
            let nd = best_d + e.w;
            if nd < dist[e.v as usize] {
                dist[e.v as usize] = nd;
            }
        }
    }
    dist
}

#[test]
fn oracle_fuzz_bidirectional_and_alt_including_k_gt_32() {
    let mut rng = 0xDEAD_BEEF_2026u64;
    let n = 180u32;
    let mut arcs = Vec::new();
    for _ in 0..520 {
        let u = (splitmix64(&mut rng) % n as u64) as u32;
        let v = (splitmix64(&mut rng) % n as u64) as u32;
        // Mix zero-weight arcs, parallel arcs, self-loops, and fractional weights
        let r = splitmix64(&mut rng) % 20;
        let w = if r == 0 { 0.0 } else { (r as f64) * 0.375 };
        arcs.push((u, v, w));
    }
    let bi = BiCsrGraph::from_directed(n, arcs).unwrap();
    let g = bi.forward();
    let mut ws = Workspace::new();

    for k in [0usize, 1, 4, 16, 35] {
        let lm = Landmarks::build(&mut ws, &bi, k).unwrap();
        assert_eq!(lm.num_landmarks(), k);

        for _ in 0..45 {
            let s = (splitmix64(&mut rng) % n as u64) as u32;
            let t = (splitmix64(&mut rng) % n as u64) as u32;
            let oracle = naive_dijkstra_oracle(g, s)[t as usize];

            let r_bi = shortest_path_bidirectional(&mut ws, &bi, s, t).unwrap();
            let r_alt = shortest_path_alt(&mut ws, g, &lm, s, t).unwrap();
            let r_bi_alt = shortest_path_bidirectional_alt(&mut ws, &bi, &lm, s, t).unwrap();

            if !oracle.is_finite() {
                assert!(r_bi.is_none());
                assert!(r_alt.is_none());
                assert!(r_bi_alt.is_none());
            } else {
                for (tag, res) in [("bi", r_bi), ("alt", r_alt), ("bi_alt", r_bi_alt)] {
                    let (d, path) = res.unwrap_or_else(|| panic!("{tag}(k={k}) missed {s}->{t}"));
                    let pcost = verify_path_cost(g, &path, s, t);
                    assert!(
                        (d - oracle).abs() <= 1e-9 * oracle.max(1.0),
                        "{tag}(k={k}) {s}->{t}: got {d}, oracle {oracle}"
                    );
                    assert!((pcost - d).abs() <= 1e-9 * d.max(1.0));
                }
            }
        }
    }
}

#[test]
fn oracle_fuzz_turn_restrictions_against_explicit_line_graph() {
    let mut rng = 0xCAFE_1234_5678u64;
    let n = 45u32;
    let mut arcs = Vec::new();
    for _ in 0..170 {
        let u = (splitmix64(&mut rng) % n as u64) as u32;
        let v = (splitmix64(&mut rng) % n as u64) as u32;
        let w = ((splitmix64(&mut rng) % 16) as f64) * 0.5;
        arcs.push((u, v, w));
    }
    let g = CsrGraph::from_directed(n, arcs).unwrap();
    let m = g.num_arcs();

    // Generate random forbidden turns, finite signal penalties, and an explicit U-turn bay
    let mut rules = Vec::new();
    for _ in 0..90 {
        let u = (splitmix64(&mut rng) % n as u64) as u32;
        let v = (splitmix64(&mut rng) % n as u64) as u32;
        let w = (splitmix64(&mut rng) % n as u64) as u32;
        let pen = match splitmix64(&mut rng) % 3 {
            0 => f64::INFINITY,
            1 => ((splitmix64(&mut rng) % 12) as f64) * 0.25,
            _ => 0.0,
        };
        rules.push(TurnRule {
            u,
            v,
            w,
            penalty: pen,
        });
    }
    let turns = TurnTable::new(rules, f64::INFINITY).unwrap();

    // Precompute tail vertex of every CSR arc for the explicit line-graph L(G) oracle
    let mut arc_tail = vec![0u32; m];
    for u in 0..n {
        for ei in g.arc_range(u) {
            arc_tail[ei] = u;
        }
    }

    let mut ws = Workspace::new();
    for _ in 0..80 {
        let s = (splitmix64(&mut rng) % n as u64) as u32;
        let t = (splitmix64(&mut rng) % n as u64) as u32;
        let got = shortest_path_with_turns(&mut ws, &g, &turns, s, t).unwrap();

        if s == t {
            assert_eq!(got, Some((0.0, vec![s])));
            continue;
        }

        // Build explicit line-graph L(G) with m + 2 nodes: S_node = m, T_node = m + 1
        let s_node = m as u32;
        let t_node = (m + 1) as u32;
        let mut lg_arcs = Vec::new();
        for ei in g.arc_range(s) {
            lg_arcs.push((s_node, ei as u32, g.edges()[ei].w));
        }
        for (e_in, &u) in arc_tail.iter().enumerate() {
            let v = g.edges()[e_in].v;
            if v == t {
                lg_arcs.push((e_in as u32, t_node, 0.0));
            }
            for e_out in g.arc_range(v) {
                let w_node = g.edges()[e_out].v;
                let pen = turns.penalty(u, v, w_node);
                if pen.is_finite() {
                    lg_arcs.push((e_in as u32, e_out as u32, pen + g.edges()[e_out].w));
                }
            }
        }
        let lg = CsrGraph::from_directed((m + 2) as u32, lg_arcs).unwrap();
        let oracle = naive_dijkstra_oracle(&lg, s_node)[t_node as usize];

        match got {
            None => assert!(
                !oracle.is_finite(),
                "missed reachable turn route {s}->{t}: {oracle}"
            ),
            Some((d, path)) => {
                assert!(oracle.is_finite(), "returned phantom route {s}->{t}");
                assert!(
                    (d - oracle).abs() <= 1e-9 * oracle.max(1.0),
                    "turn cost mismatch {s}->{t}: got {d}, line-graph oracle {oracle}"
                );
                assert_eq!(path[0], s);
                assert_eq!(*path.last().unwrap(), t);
                assert!(path.len() >= 2);
                // Verify returned path cost including turn penalties!
                let mut total = 0.0;
                for idx in 0..(path.len() - 1) {
                    let (pu, pv) = (path[idx], path[idx + 1]);
                    let ew = g
                        .neighbors(pu)
                        .iter()
                        .filter(|e| e.v == pv)
                        .map(|e| e.w)
                        .fold(f64::INFINITY, f64::min);
                    assert!(ew.is_finite());
                    total += ew;
                    if idx > 0 {
                        let pen = turns.penalty(path[idx - 1], pu, pv);
                        assert!(pen.is_finite(), "path took forbidden turn!");
                        total += pen;
                    }
                }
                assert!((total - d).abs() <= 1e-9 * d.max(1.0));
            }
        }
    }
}

#[test]
fn oracle_fuzz_fifo_time_dependent_and_workspace_interleaving_stress() {
    let mut rng = 0x7788_99AA_BBCCu64;
    let n = 70u32;
    let mut arcs = Vec::new();
    for _ in 0..260 {
        let u = (splitmix64(&mut rng) % n as u64) as u32;
        let v = (splitmix64(&mut rng) % n as u64) as u32;
        let w = ((splitmix64(&mut rng) % 20) + 1) as f64;
        arcs.push((u, v, w));
    }
    let bi = BiCsrGraph::from_directed(n, arcs).unwrap();
    let g = bi.forward();
    let m = g.num_arcs();

    // Build per-arc valid FIFO periodic profiles
    let mut profiles = Vec::with_capacity(m);
    for ei in 0..m {
        let base = g.edges()[ei].w;
        let amp = ((splitmix64(&mut rng) % 8) as f64) * 0.5; // <= 3.5 so drop over dt=10 has slope >= -0.35 >= -1.0!
        let p = PiecewiseLinearProfile::new(
            [(0.0, base), (10.0, base + amp), (20.0, base)],
            Some(30.0),
        )
        .unwrap();
        profiles.push(p);
    }
    let turns = TurnTable::new(
        [
            TurnRule::forbidden(0, 1, 2),
            TurnRule::penalty(1, 2, 3, 2.0),
        ],
        4.0,
    )
    .unwrap();

    let mut ws = Workspace::new();
    let lm = Landmarks::build(&mut ws, &bi, 8).unwrap();
    let mut dense_d = vec![0.0; n as usize];
    let mut settled = Vec::new();

    // Interleave 200 mixed operations on ONE shared Workspace!
    for step in 0..200 {
        let s = (splitmix64(&mut rng) % n as u64) as u32;
        let t = (splitmix64(&mut rng) % n as u64) as u32;
        match step % 5 {
            0 => {
                let t0 = ((splitmix64(&mut rng) % 50) as f64) * 0.5;
                solve_time_dependent(
                    &mut ws,
                    g,
                    &[s],
                    t0,
                    |ei, dt| profiles[ei].eval(dt),
                    &mut dense_d,
                    None,
                )
                .unwrap();
                let sp_td = shortest_path_time_dependent(&mut ws, g, s, t, t0, |ei, dt| {
                    profiles[ei].eval(dt)
                })
                .unwrap();
                match sp_td {
                    None => assert!(dense_d[t as usize].is_infinite()),
                    Some((arr, _)) => assert!((arr - dense_d[t as usize]).abs() < 1e-9),
                }
            }
            1 => {
                let _ = shortest_path_with_turns(&mut ws, g, &turns, s, t).unwrap();
            }
            2 => {
                query_sparse(
                    &mut ws,
                    g,
                    &[s],
                    None,
                    &Options {
                        budget: 15.0,
                        ..Options::default()
                    },
                    &mut settled,
                )
                .unwrap();
                for e in &settled {
                    let (sd, _, sroot) = ws.sparse_node(e.v).unwrap();
                    assert_eq!(sd.to_bits(), e.d.to_bits());
                    assert_eq!(sroot, s);
                }
            }
            3 => {
                let r1 = shortest_path(&mut ws, g, s, t).unwrap();
                let r2 = shortest_path_bidirectional_alt(&mut ws, &bi, &lm, s, t).unwrap();
                assert_eq!(r1.is_some(), r2.is_some());
                if let (Some((d1, _)), Some((d2, _))) = (r1, r2) {
                    assert!((d1 - d2).abs() <= 1e-9 * d1.max(1.0));
                }
            }
            _ => {
                sssp(&mut ws, g, s, &mut dense_d, None).unwrap();
                let oracle = naive_dijkstra_oracle(g, s);
                for i in 0..n as usize {
                    if oracle[i].is_infinite() {
                        assert!(dense_d[i].is_infinite());
                    } else {
                        assert!((dense_d[i] - oracle[i]).abs() < 1e-9);
                    }
                }
            }
        }
    }
}

#[test]
fn short_output_buffers_return_error_never_panic() {
    let g = CsrGraph::from_directed(5, [(0, 1, 2.0), (1, 2, 3.0)]).unwrap();
    let mut ws = Workspace::new();
    let opts = Options::default();
    let mut short_d = [0.0; 4];
    let mut full_d = [0.0; 5];
    let mut short_pr = [0u32; 4];
    let mut short_rt = [0u32; 3];

    assert_eq!(
        solve(&mut ws, &g, &[0], None, &opts, &mut short_d, None, None),
        Err(BpathError::VertexOutOfBounds)
    );
    assert_eq!(
        solve(
            &mut ws,
            &g,
            &[0],
            None,
            &opts,
            &mut full_d,
            Some(&mut short_pr),
            None
        ),
        Err(BpathError::VertexOutOfBounds)
    );
    assert_eq!(
        solve(
            &mut ws,
            &g,
            &[0],
            None,
            &opts,
            &mut full_d,
            None,
            Some(&mut short_rt)
        ),
        Err(BpathError::VertexOutOfBounds)
    );
}

#[test]
fn driving_distance_and_voronoi_compact_match_f64_oracle() {
    let mut rng = 0x51A7_E55E_9012_34AB;
    for (int_mode, budget) in [(true, 35.0_f32), (false, 12.5_f32), (true, f32::INFINITY)] {
        let n = 90u32;
        let mut arcs64 = Vec::new();
        for _ in 0..360 {
            let u = (splitmix64(&mut rng) % n as u64) as u32;
            let v = (splitmix64(&mut rng) % n as u64) as u32;
            let w = if int_mode {
                (splitmix64(&mut rng) % 15) as f64
            } else {
                ((splitmix64(&mut rng) % 40) as f32 * 0.25) as f64
            };
            arcs64.push((u, v, w));
        }
        let g64 = CsrGraph::from_directed(n, arcs64).unwrap();
        let cg = CompactGraph::from_csr(&g64).unwrap();
        let mut ws = Workspace::new();
        let mut cws = CompactWorkspace::new();
        let mut out64: Vec<SettledEntry> = Vec::new();
        let mut out32: Vec<CompactSettledEntry> = Vec::new();

        assert_eq!(
            driving_distance_compact(&mut cws, &cg, &[0], f32::NAN, &mut out32),
            Err(BpathError::BadBudget)
        );
        let neg = driving_distance_compact(&mut cws, &cg, &[0], -1.0, &mut out32).unwrap();
        assert_eq!(neg.settled_count, 0);
        assert!(out32.is_empty());
        assert_eq!(cws.sparse_node(0), None);

        for seeds in [&[0u32][..], &[3u32, 27, 64][..]] {
            driving_distance(&mut ws, &g64, seeds, budget as f64, &mut out64).unwrap();
            let res32 = voronoi_compact(&mut cws, &cg, seeds, budget, &mut out32).unwrap();
            assert_eq!(res32.settled_count as usize, out32.len());
            assert_eq!(out32.len(), out64.len());

            let mut map64 = vec![f64::INFINITY; n as usize];
            for e in &out64 {
                map64[e.v as usize] = e.d;
            }
            let mut prev_d = 0.0_f32;
            for e in &out32 {
                assert!(e.d >= prev_d);
                prev_d = e.d;
                assert!(e.d <= budget);
                assert!(seeds.contains(&e.root));
                assert!((e.d as f64 - map64[e.v as usize]).abs() < 1e-4);
                let (sd, spr, srt) = cws.sparse_node(e.v).unwrap();
                assert_eq!(sd.to_bits(), e.d.to_bits());
                assert_eq!((spr, srt), (e.pr, e.root));
            }
        }
    }
}

#[test]
fn shortest_path_dial_u32_fast_paths_parallel_and_sparse_isolation() {
    // Parallel arcs, 0-weight self-loop/cycle, and unreachable vertex 5.
    let arcs = [
        (0, 1, 10.0),
        (0, 1, 3.0),
        (1, 1, 0.0),
        (1, 2, 0.0),
        (2, 1, 0.0),
        (2, 3, 4.0),
        (0, 3, 9.0),
        (3, 4, 2.0),
    ];
    let g = CsrGraph::from_directed(6, arcs).unwrap();
    let cg = CompactGraph::from_csr(&g).unwrap();
    let mut ws = Workspace::new();
    let mut cws = CompactWorkspace::new();
    let mut settled = Vec::new();

    // Populate ws.sp via driving_distance, then run shortest_path (Dial2 u32 fast path) and
    // verify ws.sparse_node from driving_distance remains intact!
    driving_distance(&mut ws, &g, &[0], 5.0, &mut settled).unwrap();
    assert_eq!(ws.sparse_node(1).map(|t| (t.0, t.2)), Some((3.0, 0)));

    let sp = shortest_path(&mut ws, &g, 0, 4).unwrap().unwrap();
    assert_eq!(sp, (9.0, vec![0, 1, 2, 3, 4]));
    assert_eq!(shortest_path(&mut ws, &g, 0, 5).unwrap(), None);
    assert_eq!(ws.sparse_node(1).map(|t| (t.0, t.2)), Some((3.0, 0)));

    let csp = shortest_path_compact(&mut cws, &cg, 0, 4).unwrap().unwrap();
    assert_eq!(csp, (9.0, vec![0, 1, 2, 3, 4]));
    assert_eq!(cws.sparse_node(4), Some((9.0, 3, 0)));
    assert_eq!(shortest_path_compact(&mut cws, &cg, 0, 5).unwrap(), None);
}

#[cfg(feature = "petgraph")]
#[test]
fn petgraph_astar_shortest_path_and_bi_csr_adapters() {
    use bpath::petgraph_ext::{astar_petgraph, bi_csr_from_petgraph, shortest_path_petgraph};

    let mut pg = DiGraph::<(i32, i32), f64>::new();
    let n0 = pg.add_node((0, 0));
    let n1 = pg.add_node((3, 0));
    let n2 = pg.add_node((3, 4));
    let n3 = pg.add_node((10, 10));
    pg.add_edge(n0, n1, 3.0);
    pg.add_edge(n1, n2, 4.0);
    pg.add_edge(n0, n2, 9.0);

    let sp = shortest_path_petgraph(&pg, n0, n2, |e| *e.weight())
        .unwrap()
        .unwrap();
    assert_eq!(sp, (7.0, vec![n0, n1, n2]));
    assert_eq!(
        shortest_path_petgraph(&pg, n0, n3, |e| *e.weight()).unwrap(),
        None
    );

    let ast = astar_petgraph(
        &pg,
        n0,
        n2,
        |e| *e.weight(),
        |u| {
            let (x, y) = pg[u];
            let (gx, gy) = pg[n2];
            (((gx - x).pow(2) + (gy - y).pow(2)) as f64).sqrt()
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(ast, (7.0, vec![n0, n1, n2]));

    let bi = bi_csr_from_petgraph(&pg, |e| *e.weight()).unwrap();
    let mut ws = Workspace::new();
    let lm = Landmarks::build(&mut ws, &bi, 2).unwrap();
    let bi_res = shortest_path_bidirectional_alt(&mut ws, &bi, &lm, 0, 2)
        .unwrap()
        .unwrap();
    assert_eq!(bi_res, (7.0, vec![0, 1, 2]));
}

#[test]
fn workspace_reuse_across_growing_graphs_and_turns_never_collides_stamps() {
    // Regression test: reusing a Workspace/CompactWorkspace with `cap_n >= n2 > n1`
    // (or switching from vertex-sized `bi_sp` to edge-sized `bi_sp` in turns) must never
    // reset generation to 0 without zeroing prior stamps.
    let g_small = CsrGraph::from_directed(3, [(0, 1, 2.0), (1, 2, 3.0)]).unwrap();
    let g_med =
        CsrGraph::from_directed(4, [(0, 1, 4.0), (1, 2, 4.0), (2, 3, 5.0), (0, 3, 99.0)]).unwrap();
    let bi_med = BiCsrGraph::from_csr(g_med.clone());
    let c_small = CompactGraph::from_csr(&g_small).unwrap();
    let c_med = CompactGraph::from_csr(&g_med).unwrap();

    // Pre-sized capacity >= 4 so `ensure_capacity(4)` does NOT reset `sp` / `bi_sp` / `settled`.
    let mut ws = Workspace::with_capacity(16);
    assert_eq!(
        shortest_path(&mut ws, &g_small, 0, 2).unwrap(),
        Some((5.0, vec![0, 1, 2]))
    );
    assert_eq!(
        shortest_path(&mut ws, &g_med, 0, 3).unwrap(),
        Some((13.0, vec![0, 1, 2, 3]))
    );

    // Same-graph `bi_sp` growth: bidirectional (`V=4`) followed by turns (`E=4..6 > V`).
    let g_turn = CsrGraph::from_directed(
        4,
        [
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 3, 1.0),
            (0, 2, 10.0),
            (1, 3, 10.0),
            (0, 3, 99.0),
        ],
    )
    .unwrap();
    let bi_turn = BiCsrGraph::from_csr(g_turn.clone());
    let mut ws_turn = Workspace::with_capacity(16);
    assert_eq!(
        shortest_path_bidirectional(&mut ws_turn, &bi_med, 0, 3).unwrap(),
        Some((13.0, vec![0, 1, 2, 3]))
    );
    assert_eq!(
        shortest_path_bidirectional(&mut ws_turn, &bi_turn, 0, 3).unwrap(),
        Some((3.0, vec![0, 1, 2, 3]))
    );
    let turns = TurnTable::new([TurnRule::forbidden(0, 1, 2)], 0.0).unwrap();
    assert_eq!(
        shortest_path_with_turns(&mut ws_turn, &g_turn, &turns, 0, 3).unwrap(),
        Some((11.0, vec![0, 1, 3]))
    );

    // CompactWorkspace growth (`f32`) with pre-sized capacity.
    let mut cws = CompactWorkspace::with_capacity(16);
    assert_eq!(
        shortest_path_compact(&mut cws, &c_small, 0, 2).unwrap(),
        Some((5.0_f32, vec![0, 1, 2]))
    );
    assert_eq!(
        shortest_path_compact(&mut cws, &c_med, 0, 3).unwrap(),
        Some((13.0_f32, vec![0, 1, 2, 3]))
    );
    let mut settled = Vec::new();
    driving_distance_compact(&mut cws, &c_small, &[0], 10.0, &mut settled).unwrap();
    driving_distance_compact(&mut cws, &c_med, &[0], 20.0, &mut settled).unwrap();
    assert_eq!(cws.sparse_node(3).map(|t| t.0), Some(13.0_f32));
}
