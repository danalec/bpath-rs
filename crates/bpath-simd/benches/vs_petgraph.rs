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
    let csr = CsrGraph::from_directed(n, arcs).unwrap();
    (csr, pg)
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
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
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        solve(ws, csr, &[src], None, &opts, d_out, None, None).unwrap();
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    median(samples)
}

fn bench_workload(name: &str, w: u32, h: u32, regime: WeightRegime, reps: usize) {
    let (csr, pg) = build_grid_both(w, h, regime);
    let n = csr.num_nodes();
    let src = (h / 2) * w + (w / 2);
    let src_pg = petgraph::graph::NodeIndex::new(src as usize);

    let mut ws = Workspace::with_capacity(n as usize);
    let mut d_bp = vec![f64::INFINITY; n as usize];
    let mut d_bh = vec![f64::INFINITY; n as usize];

    std_binary_heap_sssp(&csr, src, &mut d_bh);
    let pg_map = pg_dijkstra(&pg, src_pg, None, |e| *e.weight());
    for k in [
        Kernel::Auto,
        Kernel::Scalar,
        Kernel::Swar,
        Kernel::SwarPipe,
        Kernel::Simd128,
        Kernel::Avx2,
        Kernel::Avx512,
    ] {
        let res = solve(
            &mut ws,
            &csr,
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
        let _ = res;
        for i in 0..n as usize {
            assert!(
                (d_bp[i] - d_bh[i]).abs() < 1e-9,
                "bpath ({k:?}) vs BinaryHeap mismatch at {i}"
            );
            let pd = pg_map[&petgraph::graph::NodeIndex::new(i)];
            assert!(
                (d_bp[i] - pd).abs() < 1e-9,
                "bpath ({k:?}) vs petgraph mismatch at {i}"
            );
        }
    }

    let exec_used = solve(
        &mut ws,
        &csr,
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
        &csr,
        src,
        Kernel::Scalar,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_swar = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Swar,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_pipe = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::SwarPipe,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_simd128 = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Simd128,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_avx2 = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Avx2,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_avx512 = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Avx512,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_auto = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Auto,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_r16 = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Auto,
        Executor::Radix16,
        &mut d_bp,
        reps,
    );

    let mut t_bh = Vec::with_capacity(reps);
    let mut t_pg = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        std_binary_heap_sssp(&csr, src, &mut d_bh);
        t_bh.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t0 = Instant::now();
        let _ = pg_dijkstra(&pg, src_pg, None, |e| *e.weight());
        t_pg.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let m_bh = median(t_bh);
    let m_pg = median(t_pg);
    let m_best = m_scalar
        .min(m_swar)
        .min(m_pipe)
        .min(m_simd128)
        .min(m_avx2)
        .min(m_avx512)
        .min(m_auto);

    let budget = match regime {
        WeightRegime::WideFloat1e6 => 15.0,
        _ => 900.0,
    };
    let mut settled: Vec<SettledEntry> = Vec::new();
    driving_distance(&mut ws, &csr, &[src], budget, &mut settled).unwrap();
    let iso_cnt = settled.len();

    let mut t_iso = Vec::with_capacity(reps * 3);
    for _ in 0..(reps * 3) {
        let t0 = Instant::now();
        query_sparse(
            &mut ws,
            &csr,
            &[src],
            None,
            &Options {
                budget,
                ..Options::default()
            },
            &mut settled,
        )
        .unwrap();
        t_iso.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let m_iso = median(t_iso);

    println!(
        "{name:34} | n={n:7} | exec={:7} | scalar={m_scalar:6.2} | simd128={m_simd128:6.2} | avx2={m_avx2:6.2} | avx512={m_avx512:6.2} | auto={m_auto:6.2} | r16={m_r16:6.2} | BHeap={m_bh:6.2} ({:.2}x) | petgraph={m_pg:6.2} ({:.2}x) | iso({iso_cnt:4})={m_iso:6.3} ms",
        exec_used.as_str(),
        m_bh / m_best,
        m_pg / m_best,
    );

    if n == 500_000 && matches!(regime, WeightRegime::Int100) {
        let goal = (h / 2 + 25) * w + (w / 2 + 25);
        let goal_pg = petgraph::graph::NodeIndex::new(goal as usize);
        let mut t_p2p = Vec::with_capacity(reps * 3);
        let mut p2p_dist = 0.0;
        for _ in 0..(reps * 3) {
            let t0 = Instant::now();
            p2p_dist = shortest_path(&mut ws, &csr, src, goal).unwrap().unwrap().0;
            t_p2p.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let mut t_pg_p2p = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            let pm = pg_dijkstra(&pg, src_pg, Some(goal_pg), |e| *e.weight());
            assert!((pm[&goal_pg] - p2p_dist).abs() < 1e-9);
            t_pg_p2p.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let m_p2p = median(t_p2p);
        let m_pg_p2p = median(t_pg_p2p);
        println!(
            "  -> P2P shortest_path (500K int, 50-hop) | bpath={m_p2p:6.3} ms | petgraph(goal)={m_pg_p2p:6.2} ms ({:.1}x faster)",
            m_pg_p2p / m_p2p.max(1e-6),
        );
    }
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
    let csr = CsrGraph::from_directed(n, arcs).unwrap();
    (csr, pg)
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
    let src = 0u32;
    let src_pg = petgraph::graph::NodeIndex::new(0);
    let mut ws = Workspace::with_capacity(n as usize);
    let mut d_bp = vec![f64::INFINITY; n as usize];
    let mut d_bh = vec![f64::INFINITY; n as usize];

    std_binary_heap_sssp(&csr, src, &mut d_bh);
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
            &csr,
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
    let res = solve(
        &mut ws,
        &csr,
        &[src],
        None,
        &Options::default(),
        &mut d_bp,
        None,
        None,
    )
    .unwrap();

    let m_scalar = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Scalar,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_swar = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Swar,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_pipe = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::SwarPipe,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_simd128 = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Simd128,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_avx2 = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Avx2,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_avx512 = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Avx512,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_auto = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Auto,
        Executor::Auto,
        &mut d_bp,
        reps,
    );
    let m_r16 = time_kernel(
        &mut ws,
        &csr,
        src,
        Kernel::Auto,
        Executor::Radix16,
        &mut d_bp,
        reps,
    );

    let mut t_bh = Vec::with_capacity(reps);
    let mut t_pg = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        std_binary_heap_sssp(&csr, src, &mut d_bh);
        t_bh.push(t0.elapsed().as_secs_f64() * 1000.0);
        let t0 = Instant::now();
        let _ = pg_dijkstra(&pg, src_pg, None, |e| *e.weight());
        t_pg.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let m_bh = median(t_bh);
    let m_pg = median(t_pg);
    let m_best = m_scalar
        .min(m_swar)
        .min(m_pipe)
        .min(m_simd128)
        .min(m_avx2)
        .min(m_avx512)
        .min(m_auto);

    let mut settled = Vec::new();
    driving_distance(&mut ws, &csr, &[src], iso_budget, &mut settled).unwrap();
    let iso_cnt = settled.len();
    let mut t_iso = Vec::with_capacity(reps * 3);
    for _ in 0..(reps * 3) {
        let t0 = Instant::now();
        query_sparse(
            &mut ws,
            &csr,
            &[src],
            None,
            &Options {
                budget: iso_budget,
                ..Options::default()
            },
            &mut settled,
        )
        .unwrap();
        t_iso.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let m_iso = median(t_iso);

    println!(
        "{name:34} | n={n:7} | exec={:7} | scalar={m_scalar:6.2} | simd128={m_simd128:6.2} | avx2={m_avx2:6.2} | avx512={m_avx512:6.2} | auto={m_auto:6.2} | r16={m_r16:6.2} | BHeap={m_bh:6.2} ({:.2}x) | petgraph={m_pg:6.2} ({:.2}x) | iso({iso_cnt:4})={m_iso:6.3} ms",
        res.executor_used.as_str(),
        m_bh / m_best,
        m_pg / m_best,
    );
}

fn main() {
    let _ = (Kernel::Swar, Kernel::SwarPipe);
    println!(
        "=== bpath-simd Auto-Detected Kernel: {:?} (Avx2={}, Avx512={}) ===",
        detected_kernel(),
        Kernel::Avx2.is_supported(),
        Kernel::Avx512.is_supported()
    );
    if std::env::args().any(|a| a == "--v02") {
        bench_breakthroughs_500k();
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
    bench_breakthroughs_500k();
}

fn bench_breakthroughs_500k() {
    println!("\n=== v0.2 Breakthroughs on 500K Road Grid (1000x500, ~2M arcs) ===");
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

        let mut t_pg = Vec::with_capacity(5);
        let mut ref_d = 0.0;
        for _ in 0..5 {
            let t0 = Instant::now();
            let pm = pg_dijkstra(&pg_int, start_pg, Some(goal_pg), |e| *e.weight());
            ref_d = pm[&goal_pg];
            t_pg.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let mut t_uni = Vec::with_capacity(7);
        for _ in 0..7 {
            let t0 = Instant::now();
            let (d, _) = shortest_path(&mut ws, &csr_int, start, goal)
                .unwrap()
                .unwrap();
            assert!((d - ref_d).abs() < 1e-9);
            t_uni.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let mut t_bi = Vec::with_capacity(7);
        for _ in 0..7 {
            let t0 = Instant::now();
            let (d, _) = shortest_path_bidirectional(&mut ws, &bi, start, goal)
                .unwrap()
                .unwrap();
            assert!((d - ref_d).abs() < 1e-9);
            t_bi.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let mut t_alt = Vec::with_capacity(15);
        for _ in 0..15 {
            let t0 = Instant::now();
            let (d, _) = shortest_path_alt(&mut ws, &csr_int, &lm, start, goal)
                .unwrap()
                .unwrap();
            assert!((d - ref_d).abs() < 1e-9);
            t_alt.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let mut t_bi_alt = Vec::with_capacity(15);
        for _ in 0..15 {
            let t0 = Instant::now();
            let (d, _) = shortest_path_bidirectional_alt(&mut ws, &bi, &lm, start, goal)
                .unwrap()
                .unwrap();
            assert!((d - ref_d).abs() < 1e-9);
            t_bi_alt.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let (m_pg, m_uni, m_bi, m_alt, m_bi_alt) = (
            median(t_pg),
            median(t_uni),
            median(t_bi),
            median(t_alt),
            median(t_bi_alt),
        );
        let best_alt = m_alt.min(m_bi_alt);
        println!(
            "{label} | petgraph={m_pg:6.2} ms | uni={m_uni:6.2} ms | bidir={m_bi:6.2} ms | ALT(16)={m_alt:6.3} ms | Bi-ALT(16)={m_bi_alt:6.3} ms ({:.1}x vs petgraph, {:.1}x vs uni)",
            m_pg / best_alt.max(1e-6),
            m_uni / best_alt.max(1e-6),
        );
    }

    // CompactGraph 8B/arc f32 SSSP benchmark
    let gc_int = CompactGraph::from_csr(&csr_int).unwrap();
    let gc_flt = CompactGraph::from_csr(&csr_flt).unwrap();
    let mut wsc = CompactWorkspace::with_capacity(500_000);
    let mut dc = vec![f32::INFINITY; 500_000];
    let src = 250 * 1000 + 500;

    let mut tc_int = Vec::with_capacity(9);
    let mut t64_int = Vec::with_capacity(9);
    let mut d64 = vec![f64::INFINITY; 500_000];
    for _ in 0..9 {
        let t0 = Instant::now();
        solve_compact(&mut wsc, &gc_int, &[src], &mut dc, None).unwrap();
        tc_int.push(t0.elapsed().as_secs_f64() * 1000.0);
        let t0 = Instant::now();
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
        t64_int.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut tc_flt = Vec::with_capacity(9);
    let mut t64_flt = Vec::with_capacity(9);
    for _ in 0..9 {
        let t0 = Instant::now();
        solve_compact(&mut wsc, &gc_flt, &[src], &mut dc, None).unwrap();
        tc_flt.push(t0.elapsed().as_secs_f64() * 1000.0);
        let t0 = Instant::now();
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
        t64_flt.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let csr_flt_bytes = csr_flt.offsets().len() * 4 + csr_flt.edges().len() * 16;
    println!(
        "500K CompactGraph (8B/arc f32)       | RAM={:.2} MiB vs CsrGraph {:.2} MiB (-{:.1}%) | SSSP int={:5.2} ms (vs f64 {:5.2} ms) | SSSP unif-f32={:5.2} ms (vs f64 {:5.2} ms)",
        gc_flt.memory_bytes() as f64 / (1024.0 * 1024.0),
        csr_flt_bytes as f64 / (1024.0 * 1024.0),
        (1.0 - (gc_flt.memory_bytes() as f64 / csr_flt_bytes as f64)) * 100.0,
        median(tc_int),
        median(t64_int),
        median(tc_flt),
        median(t64_flt),
    );

    let mut c_iso = Vec::new();
    let mut tc_iso = Vec::with_capacity(21);
    for _ in 0..21 {
        let t0 = Instant::now();
        driving_distance_compact(&mut wsc, &gc_int, &[src], 900.0, &mut c_iso).unwrap();
        tc_iso.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut tc_p2p = Vec::with_capacity(11);
    for _ in 0..11 {
        let t0 = Instant::now();
        let _ = shortest_path_compact(&mut wsc, &gc_int, 0, 500_000 - 1)
            .unwrap()
            .unwrap();
        tc_p2p.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    println!(
        "500K CompactGraph Sublinear Sparse   | driving_distance_compact({} settled)={:6.3} ms | shortest_path_compact(0->499999)={:5.2} ms",
        c_iso.len(),
        median(tc_iso),
        median(tc_p2p),
    );

    // 50-hop urban FIFO time-dependent & turn-restricted P2P
    let u_start = 250 * 1000 + 500;
    let u_goal = (250 + 25) * 1000 + (500 + 25);
    let profile =
        PiecewiseLinearProfile::new([(0.0, 1.0), (8.0, 1.8), (20.0, 1.2)], Some(24.0)).unwrap();
    let edges = csr_int.edges();
    let mut t_td = Vec::with_capacity(15);
    for _ in 0..15 {
        let t0 = Instant::now();
        let _ = shortest_path_time_dependent(&mut ws, &csr_int, u_start, u_goal, 7.5, |ei, dt| {
            edges[ei].w * profile.eval(dt * 0.001)
        })
        .unwrap()
        .unwrap();
        t_td.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let turns = TurnTable::new(
        [TurnRule::forbidden(u_start, u_start + 1, u_start + 1001)],
        f64::INFINITY,
    )
    .unwrap();
    let mut t_tr = Vec::with_capacity(15);
    for _ in 0..15 {
        let t0 = Instant::now();
        let _ = shortest_path_with_turns(&mut ws, &csr_int, &turns, u_start, u_goal)
            .unwrap()
            .unwrap();
        t_tr.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    println!(
        "500K Urban 50-hop Real-World Routing | FIFO Time-Dependent P2P={:6.3} ms | Turn-Restricted Arc-State P2P={:6.3} ms",
        median(t_td),
        median(t_tr),
    );
}
