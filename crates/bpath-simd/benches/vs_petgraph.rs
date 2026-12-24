use bpath_simd::{
    detected_kernel, driving_distance, driving_distance_compact, query_sparse, shortest_path,
    shortest_path_alt, shortest_path_bidirectional, shortest_path_bidirectional_alt,
    shortest_path_compact, shortest_path_time_dependent, shortest_path_with_turns, solve,
    solve_compact, BiCsrGraph, CompactGraph, CompactWorkspace, CsrGraph, Executor, Kernel,
    Landmarks, Options, PiecewiseLinearProfile, SettledEntry, TurnRule, TurnTable, Workspace,
};
use petgraph::algo::dijkstra as pg_dijkstra;
use petgraph::graph::DiGraph;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Copy, Clone, PartialEq)]
struct HeapItem {
    d: f64,
    v: u32,
}
impl Eq for HeapItem {}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .d
            .total_cmp(&self.d)
            .then_with(|| self.v.cmp(&other.v))
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn std_binary_heap_sssp(g: &CsrGraph, src: u32, d_out: &mut [f64]) {
    d_out.fill(f64::INFINITY);
    d_out[src as usize] = 0.0;
    let mut pq = BinaryHeap::new();
    pq.push(HeapItem { d: 0.0, v: src });
    while let Some(HeapItem { d, v }) = pq.pop() {
        if d > d_out[v as usize] {
            continue;
        }
        for e in g.neighbors(v) {
            let nd = d + e.w;
            if nd < d_out[e.v as usize] {
                d_out[e.v as usize] = nd;
                pq.push(HeapItem { d: nd, v: e.v });
            }
        }
    }
}

#[derive(Clone, Copy)]
enum WeightRegime {
    Int100,
    UniformFloat100,
    WideFloat1e6,
}

fn build_grid_both(w: u32, h: u32, regime: WeightRegime) -> (CsrGraph, DiGraph<(), f64>) {
    let n = w * h;
    let mut pg = DiGraph::with_capacity(n as usize, (n as usize) * 4);
    let nodes: Vec<_> = (0..n).map(|_| pg.add_node(())).collect();
    let mut arcs = Vec::with_capacity((n as usize) * 4);
    let mut rng = match regime {
        WeightRegime::Int100 => 0x1234_5678,
        WeightRegime::UniformFloat100 => 0x8765_4321,
        WeightRegime::WideFloat1e6 => 0xCAFE_BABE,
    };

    let mut add_undir = |u: u32, v: u32| {
        let r = splitmix64(&mut rng);
        let weight = match regime {
            WeightRegime::Int100 => ((r % 100) + 1) as f64,
            WeightRegime::UniformFloat100 => ((r >> 11) as f64) * (100.0 / 9_007_199_254_740_992.0),
            WeightRegime::WideFloat1e6 => {
                let exp = ((r & 0xFFFF) as f64 / 65535.0) * 6.0 - 2.0;
                10.0_f64.powf(exp)
            }
        };
        arcs.push((u, v, weight));
        arcs.push((v, u, weight));
        pg.add_edge(nodes[u as usize], nodes[v as usize], weight);
        pg.add_edge(nodes[v as usize], nodes[u as usize], weight);
    };

    for y in 0..h {
        for x in 0..w {
            let u = y * w + x;
            if x + 1 < w {
                add_undir(u, u + 1);
            }
            if y + 1 < h {
                add_undir(u, u + w);
            }
        }
    }
    (CsrGraph::from_directed(n, arcs).unwrap(), pg)
}

fn build_random_m5n(n: u32, m: usize, regime: WeightRegime) -> (CsrGraph, DiGraph<(), f64>) {
    let mut pg = DiGraph::with_capacity(n as usize, m);
    let nodes: Vec<_> = (0..n).map(|_| pg.add_node(())).collect();
    let mut arcs = Vec::with_capacity(m);
    let mut rng = match regime {
        WeightRegime::Int100 => 0x55AA_1234,
        _ => 0x99BB_4321,
    };
    for _ in 0..m {
        let u = (splitmix64(&mut rng) % n as u64) as u32;
        let v = (splitmix64(&mut rng) % n as u64) as u32;
        let r = splitmix64(&mut rng);
        let weight = match regime {
            WeightRegime::Int100 => ((r % 100) + 1) as f64,
            _ => ((r >> 11) as f64) * (100.0 / 9_007_199_254_740_992.0),
        };
        arcs.push((u, v, weight));
        pg.add_edge(nodes[u as usize], nodes[v as usize], weight);
    }
    (CsrGraph::from_directed(n, arcs).unwrap(), pg)
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn time_ms(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    median(samples)
}

fn time_kernel(
    ws: &mut Workspace,
    csr: &CsrGraph,
    src: u32,
    kernel: Kernel,
    executor: Executor,
    d_out: &mut [f64],
    reps: usize,
) -> f64 {
    let opts = Options {
        executor,
        kernel,
        ..Options::default()
    };
    time_ms(reps, || {
        solve(ws, csr, &[src], None, &opts, d_out, None, None).unwrap();
    })
}

fn run_bench_case(
    name: &str,
    csr: &CsrGraph,
    pg: &DiGraph<(), f64>,
    src: u32,
    iso_budget: f64,
    reps: usize,
) -> Workspace {
    let n = csr.num_nodes();
    let src_pg = petgraph::graph::NodeIndex::new(src as usize);
    let mut ws = Workspace::with_capacity(n as usize);
    let mut d_bp = vec![f64::INFINITY; n as usize];
    let mut d_bh = vec![f64::INFINITY; n as usize];

    std_binary_heap_sssp(csr, src, &mut d_bh);
    for k in [
        Kernel::Auto,
        Kernel::Scalar,
        Kernel::Swar,
        Kernel::SwarPipe,
        Kernel::Simd128,
        Kernel::Avx2,
        Kernel::Avx512,
    ] {
        solve(
            &mut ws,
            csr,
            &[src],
            None,
            &Options {
                kernel: k,
                ..Options::default()
            },
            &mut d_bp,
            None,
            None,
        )
        .unwrap();
        for i in 0..n as usize {
            if d_bh[i].is_infinite() {
                assert!(d_bp[i].is_infinite());
            } else {
                assert!((d_bp[i] - d_bh[i]).abs() < 1e-9);
            }
        }
    }

    let exec_used = solve(
        &mut ws,
        csr,
        &[src],
        None,
        &Options::default(),
        &mut d_bp,
        None,
        None,
    )
    .unwrap()
    .executor_used;

    let m_scalar = time_kernel(
        &mut ws,
        csr,
        src,
        Kernel::Scalar,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_swar = time_kernel(
        &mut ws,
        csr,
        src,
        Kernel::Swar,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_pipe = time_kernel(
        &mut ws,
        csr,
        src,
        Kernel::SwarPipe,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_simd128 = time_kernel(
        &mut ws,
        csr,
        src,
        Kernel::Simd128,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_avx2 = time_kernel(
        &mut ws,
        csr,
        src,
        Kernel::Avx2,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_avx512 = time_kernel(
        &mut ws,
        csr,
        src,
        Kernel::Avx512,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_auto = time_kernel(
        &mut ws,
        csr,
        src,
        Kernel::Auto,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_r16 = time_kernel(
        &mut ws,
        csr,
        src,
        Kernel::Auto,
        Executor::Radix16,
        &mut d_bp,
        reps,
    );
    let m_bh = time_ms(reps, || std_binary_heap_sssp(csr, src, &mut d_bh));
    let m_pg = time_ms(reps, || {
        let _ = pg_dijkstra(pg, src_pg, None, |e| *e.weight());
    });
    let m_best = m_scalar
        .min(m_swar)
        .min(m_pipe)
        .min(m_simd128)
        .min(m_avx2)
        .min(m_avx512)
        .min(m_auto);

    let mut settled: Vec<SettledEntry> = Vec::new();
    driving_distance(&mut ws, csr, &[src], iso_budget, &mut settled).unwrap();
    let iso_cnt = settled.len();
    let m_iso = time_ms(reps * 3, || {
        query_sparse(
            &mut ws,
            csr,
            &[src],
            None,
            &Options {
                budget: iso_budget,
                ..Options::default()
            },
            &mut settled,
        )
        .unwrap();
    });

    println!(
        "{name:34} | n={n:7} | exec={:7} | scalar={m_scalar:6.2} | simd128={m_simd128:6.2} | avx2={m_avx2:6.2} | avx512={m_avx512:6.2} | auto={m_auto:6.2} | r16={m_r16:6.2} | BHeap={m_bh:6.2} ({:.2}x) | petgraph={m_pg:6.2} ({:.2}x) | iso({iso_cnt:4})={m_iso:6.3} ms",
        exec_used.as_str(),
        m_bh / m_best,
        m_pg / m_best,
    );
    ws
}

fn bench_workload(name: &str, w: u32, h: u32, regime: WeightRegime, reps: usize) {
    let (csr, pg) = build_grid_both(w, h, regime);
    let src = (h / 2) * w + (w / 2);
    let budget = match regime {
        WeightRegime::WideFloat1e6 => 15.0,
        _ => 900.0,
    };
    let mut ws = run_bench_case(name, &csr, &pg, src, budget, reps);

    if csr.num_nodes() == 500_000 && matches!(regime, WeightRegime::Int100) {
        let goal = (h / 2 + 25) * w + (w / 2 + 25);
        let src_pg = petgraph::graph::NodeIndex::new(src as usize);
        let goal_pg = petgraph::graph::NodeIndex::new(goal as usize);
        let mut p2p_dist = 0.0;
        let m_p2p = time_ms(reps * 3, || {
            p2p_dist = shortest_path(&mut ws, &csr, src, goal).unwrap().unwrap().0;
        });
        let m_pg_p2p = time_ms(reps, || {
            let pm = pg_dijkstra(&pg, src_pg, Some(goal_pg), |e| *e.weight());
            assert!((pm[&goal_pg] - p2p_dist).abs() < 1e-9);
        });
        println!(
            "  -> P2P shortest_path (500K int, 50-hop) | bpath={m_p2p:6.3} ms | petgraph(goal)={m_pg_p2p:6.2} ms ({:.1}x faster)",
            m_pg_p2p / m_p2p.max(1e-6),
        );
    }
}

fn bench_random_m5n(
    name: &str,
    n: u32,
    m: usize,
    regime: WeightRegime,
    iso_budget: f64,
    reps: usize,
) {
    let (csr, pg) = build_random_m5n(n, m, regime);
    let _ = run_bench_case(name, &csr, &pg, 0, iso_budget, reps);
}

fn bench_extended_500k() {
    println!("\n=== Extended Capabilities on 500K Road Grid (1000x500, ~2M arcs) ===");
    let (csr_int, pg_int) = build_grid_both(1000, 500, WeightRegime::Int100);
    let (csr_flt, _) = build_grid_both(1000, 500, WeightRegime::UniformFloat100);
    let bi = BiCsrGraph::from_csr(csr_int.clone());
    let mut ws = Workspace::with_capacity(500_000);
    let lm = Landmarks::build(&mut ws, &bi, 16).unwrap();

    for (label, start, goal) in [
        (
            "500K Interior Corridor (350,250->650,250)",
            250 * 1000 + 350,
            250 * 1000 + 650,
        ),
        (
            "500K Full-Diagonal P2P (0 -> 499999)     ",
            0u32,
            500_000 - 1,
        ),
    ] {
        let start_pg = petgraph::graph::NodeIndex::new(start as usize);
        let goal_pg = petgraph::graph::NodeIndex::new(goal as usize);
        let mut ref_d = 0.0;
        let m_pg = time_ms(5, || {
            let pm = pg_dijkstra(&pg_int, start_pg, Some(goal_pg), |e| *e.weight());
            ref_d = pm[&goal_pg];
        });
        let m_uni = time_ms(7, || {
            let (d, _) = shortest_path(&mut ws, &csr_int, start, goal)
                .unwrap()
                .unwrap();
            assert!((d - ref_d).abs() < 1e-9);
        });
        let m_bi = time_ms(7, || {
            let (d, _) = shortest_path_bidirectional(&mut ws, &bi, start, goal)
                .unwrap()
                .unwrap();
            assert!((d - ref_d).abs() < 1e-9);
        });
        let m_alt = time_ms(15, || {
            let (d, _) = shortest_path_alt(&mut ws, &csr_int, &lm, start, goal)
                .unwrap()
                .unwrap();
            assert!((d - ref_d).abs() < 1e-9);
        });
        let m_bi_alt = time_ms(15, || {
            let (d, _) = shortest_path_bidirectional_alt(&mut ws, &bi, &lm, start, goal)
                .unwrap()
                .unwrap();
            assert!((d - ref_d).abs() < 1e-9);
        });
        let best_alt = m_alt.min(m_bi_alt);
        println!(
            "{label} | petgraph={m_pg:6.2} ms | uni={m_uni:6.2} ms | bidir={m_bi:6.2} ms | ALT(16)={m_alt:6.3} ms | Bi-ALT(16)={m_bi_alt:6.3} ms ({:.1}x vs petgraph, {:.1}x vs uni)",
            m_pg / best_alt.max(1e-6),
            m_uni / best_alt.max(1e-6),
        );
    }

    let gc_int = CompactGraph::from_csr(&csr_int).unwrap();
    let gc_flt = CompactGraph::from_csr(&csr_flt).unwrap();
    let mut wsc = CompactWorkspace::with_capacity(500_000);
    let mut dc = vec![f32::INFINITY; 500_000];
    let mut d64 = vec![f64::INFINITY; 500_000];
    let src = 250 * 1000 + 500;

    let mc_int = time_ms(9, || {
        solve_compact(&mut wsc, &gc_int, &[src], &mut dc, None).unwrap();
    });
    let m64_int = time_ms(9, || {
        solve(
            &mut ws,
            &csr_int,
            &[src],
            None,
            &Options::default(),
            &mut d64,
            None,
            None,
        )
        .unwrap();
    });
    let mc_flt = time_ms(9, || {
        solve_compact(&mut wsc, &gc_flt, &[src], &mut dc, None).unwrap();
    });
    let m64_flt = time_ms(9, || {
        solve(
            &mut ws,
            &csr_flt,
            &[src],
            None,
            &Options::default(),
            &mut d64,
            None,
            None,
        )
        .unwrap();
    });
    let csr_flt_bytes = csr_flt.offsets().len() * 4 + csr_flt.edges().len() * 16;
    println!(
        "500K CompactGraph (8B/arc f32)       | RAM={:.2} MiB vs CsrGraph {:.2} MiB (-{:.1}%) | SSSP int={mc_int:5.2} ms (vs f64 {m64_int:5.2} ms) | SSSP unif-f32={mc_flt:5.2} ms (vs f64 {m64_flt:5.2} ms)",
        gc_flt.memory_bytes() as f64 / (1024.0 * 1024.0),
        csr_flt_bytes as f64 / (1024.0 * 1024.0),
        (1.0 - (gc_flt.memory_bytes() as f64 / csr_flt_bytes as f64)) * 100.0,
    );

    let mut c_iso = Vec::new();
    let mc_iso = time_ms(21, || {
        driving_distance_compact(&mut wsc, &gc_int, &[src], 900.0, &mut c_iso).unwrap();
    });
    let mc_p2p = time_ms(11, || {
        let _ = shortest_path_compact(&mut wsc, &gc_int, 0, 500_000 - 1)
            .unwrap()
            .unwrap();
    });
    println!(
        "500K CompactGraph Sublinear Sparse   | driving_distance_compact({} settled)={mc_iso:6.3} ms | shortest_path_compact(0->499999)={mc_p2p:5.2} ms",
        c_iso.len(),
    );

    let (u_start, u_goal) = (250 * 1000 + 500, (250 + 25) * 1000 + (500 + 25));
    let profile =
        PiecewiseLinearProfile::new([(0.0, 1.0), (8.0, 1.8), (20.0, 1.2)], Some(24.0)).unwrap();
    let edges = csr_int.edges();
    let m_td = time_ms(15, || {
        let _ = shortest_path_time_dependent(&mut ws, &csr_int, u_start, u_goal, 7.5, |ei, dt| {
            edges[ei].w * profile.eval(dt * 0.001)
        })
        .unwrap()
        .unwrap();
    });
    let turns = TurnTable::new(
        [TurnRule::forbidden(u_start, u_start + 1, u_start + 1001)],
        f64::INFINITY,
    )
    .unwrap();
    let m_tr = time_ms(15, || {
        let _ = shortest_path_with_turns(&mut ws, &csr_int, &turns, u_start, u_goal)
            .unwrap()
            .unwrap();
    });
    println!(
        "500K Urban 50-hop Real-World Routing | FIFO Time-Dependent P2P={m_td:6.3} ms | Turn-Restricted Arc-State P2P={m_tr:6.3} ms",
    );
}

fn main() {
    println!(
        "=== bpath-simd Auto-Detected Kernel: {:?} (Avx2={}, Avx512={}) ===",
        detected_kernel(),
        Kernel::Avx2.is_supported(),
        Kernel::Avx512.is_supported()
    );
    if std::env::args().any(|a| a == "--ext") {
        bench_extended_500k();
        return;
    }
    bench_workload(
        "Road Grid 250K (int [1..100])",
        500,
        500,
        WeightRegime::Int100,
        7,
    );
    bench_workload(
        "Road Grid 250K (unif [0,100))",
        500,
        500,
        WeightRegime::UniformFloat100,
        7,
    );
    bench_workload(
        "Road Grid 250K (float 10^6 span)",
        500,
        500,
        WeightRegime::WideFloat1e6,
        7,
    );
    bench_workload(
        "Road Grid 500K (int [1..100])",
        1000,
        500,
        WeightRegime::Int100,
        5,
    );
    bench_workload(
        "Road Grid 500K (unif [0,100))",
        1000,
        500,
        WeightRegime::UniformFloat100,
        5,
    );
    bench_workload(
        "Road Grid 500K (float 10^6 span)",
        1000,
        500,
        WeightRegime::WideFloat1e6,
        5,
    );
    bench_random_m5n(
        "Random 200K m=1M (int [1..100])",
        200_000,
        1_000_000,
        WeightRegime::Int100,
        90.0,
        7,
    );
    bench_random_m5n(
        "Random 200K m=1M (unif [0,100))",
        200_000,
        1_000_000,
        WeightRegime::UniformFloat100,
        90.0,
        7,
    );
    bench_random_m5n(
        "Random 500K m=2.5M (int [1..100])",
        500_000,
        2_500_000,
        WeightRegime::Int100,
        80.0,
        5,
    );
    bench_random_m5n(
        "Random 500K m=2.5M (unif [0,100))",
        500_000,
        2_500_000,
        WeightRegime::UniformFloat100,
        80.0,
        5,
    );
    bench_extended_500k();
}
