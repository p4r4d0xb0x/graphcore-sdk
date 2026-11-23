//! D3: poplin wrappers on a physical IPU (matMul, grouped matMul, triangularSolve, normStatistics).
//! Values are compared against host fp64 references. Run only through
//! `scripts/run_ipu_tests.sh ipu_poplin`; this file is written, not executed, by the poplin sibling.
#![cfg(feature = "ipu-tests")]

use poplar::poplin::{linalg, matmul, norms, PlanningCache};
use poplar::{get_device, poplin, Engine, Graph, OptionFlags, Sequence};

// Declared tolerances (absolute). Chosen for f32 inputs and f32 accumulation on small sizes.
const MATMUL_ABS_TOL: f64 = 1e-5;
const TRSM_ABS_TOL: f64 = 1e-4;
const NORM_ABS_TOL: f64 = 1e-4;
const NORM_EPS: f32 = 1e-5;
// Convolution: f32 1-D case, input [4], kernel [2]; Poplar convolution is a cross-correlation
// when transpose_and_flip_weights is false, so the reference is y[i] = sum_k x[i+k] * w[k].
const CONV_ABS_TOL: f64 = 1e-5;

/// Row-major `[m, k] x [k, n]` product in fp64.
fn matmul_ref(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                out[i * n + j] += a[i * k + p] as f64 * b[p * n + j] as f64;
            }
        }
    }
    out
}

/// Forward substitution for lower-triangular `l` `[n, n]` and right-hand side `b` `[n, m]`.
fn lower_solve_ref(l: &[f32], b: &[f32], n: usize, m: usize) -> Vec<f64> {
    let mut x = vec![0.0_f64; n * m];
    for i in 0..n {
        for j in 0..m {
            let mut acc = b[i * m + j] as f64;
            for p in 0..i {
                acc -= l[i * n + p] as f64 * x[p * m + j];
            }
            x[i * m + j] = acc / l[i * n + i] as f64;
        }
    }
    x
}

/// Per-channel mean and inverse std for `acts` `[n][c][f]`, biased variance, in fp64.
fn norm_stats_ref(acts: &[f32], n: usize, c: usize, f: usize, eps: f64) -> (Vec<f64>, Vec<f64>) {
    let count = (n * f) as f64;
    let mut mean = vec![0.0_f64; c];
    let mut inv_std = vec![0.0_f64; c];
    for ch in 0..c {
        let mut sum = 0.0;
        for b in 0..n {
            for x in 0..f {
                sum += acts[b * c * f + ch * f + x] as f64;
            }
        }
        mean[ch] = sum / count;
        let mut sq = 0.0;
        for b in 0..n {
            for x in 0..f {
                let d = acts[b * c * f + ch * f + x] as f64 - mean[ch];
                sq += d * d;
            }
        }
        inv_std[ch] = 1.0 / (sq / count + eps).sqrt();
    }
    (mean, inv_std)
}

fn assert_close(label: &str, got: &[f32], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (*g as f64 - w).abs() <= tol,
            "{label}[{i}]: got {g}, want {w}, tol {tol}"
        );
    }
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d3_mat_mul_f32_small() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    poplin::add_codelets(&graph).expect("poplin codelets");
    let a = graph.add_variable_f32("d3_mm_a", &[2, 3]).expect("a");
    let b = graph.add_variable_f32("d3_mm_b", &[3, 2]).expect("b");
    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.set_tile_mapping(&b, 0).expect("map b");
    graph.create_host_write("d3_mm_a", &a).expect("write a");
    graph.create_host_write("d3_mm_b", &b).expect("write b");

    let mut cache = PlanningCache::new().expect("cache");
    let options = OptionFlags::new();
    let mut program = Sequence::new(&graph).expect("sequence");
    let c = matmul::mat_mul(&graph, &a, &b, &mut program, Some(&mut cache), &options, "d3_mm")
        .expect("mat_mul");
    graph.create_host_read("d3_mm_c", &c).expect("read c");

    let a_host = [1.0_f32, 2.0, 3.0, -1.0, 0.5, 4.0];
    let b_host = [0.5_f32, -2.0, 1.5, 0.25, 3.0, 1.0];
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("d3_mm_a", &a_host).expect("write a");
    engine.write_f32("d3_mm_b", &b_host).expect("write b");
    engine.run(0).expect("run");
    let mut out = [0.0_f32; 4];
    engine.read_f32("d3_mm_c", &mut out).expect("read c");

    assert_close("matmul", &out, &matmul_ref(&a_host, &b_host, 2, 3, 2), MATMUL_ABS_TOL);
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d3_mat_mul_grouped_f32() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    poplin::add_codelets(&graph).expect("poplin codelets");
    let a = graph.add_variable_f32("d3_mmg_a", &[2, 2, 3]).expect("a");
    let b = graph.add_variable_f32("d3_mmg_b", &[2, 3, 2]).expect("b");
    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.set_tile_mapping(&b, 0).expect("map b");
    graph.create_host_write("d3_mmg_a", &a).expect("write a");
    graph.create_host_write("d3_mmg_b", &b).expect("write b");

    let mut cache = PlanningCache::new().expect("cache");
    let options = OptionFlags::new();
    let mut program = Sequence::new(&graph).expect("sequence");
    let c = matmul::mat_mul_grouped_to_type::<f32>(
        &graph,
        &a,
        &b,
        &mut program,
        Some(&mut cache),
        &options,
        "d3_mmg",
    )
    .expect("mat_mul_grouped");
    graph.create_host_read("d3_mmg_c", &c).expect("read c");

    let a_host: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
    let b_host: Vec<f32> = (0..12).map(|i| 1.0 - i as f32 * 0.25).collect();
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("d3_mmg_a", &a_host).expect("write a");
    engine.write_f32("d3_mmg_b", &b_host).expect("write b");
    engine.run(0).expect("run");
    let mut out = [0.0_f32; 8];
    engine.read_f32("d3_mmg_c", &mut out).expect("read c");

    let mut want = Vec::new();
    for g in 0..2 {
        want.extend(matmul_ref(
            &a_host[g * 6..(g + 1) * 6],
            &b_host[g * 6..(g + 1) * 6],
            2,
            3,
            2,
        ));
    }
    assert_close("grouped matmul", &out, &want, MATMUL_ABS_TOL);
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d3_triangular_solve_f32() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    poplin::add_codelets(&graph).expect("poplin codelets");
    let a = graph.add_variable_f32("d3_trsm_a", &[3, 3]).expect("a");
    let b = graph.add_variable_f32("d3_trsm_b", &[3, 2]).expect("b");
    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.set_tile_mapping(&b, 0).expect("map b");
    graph.create_host_write("d3_trsm_a", &a).expect("write a");
    graph.create_host_write("d3_trsm_b", &b).expect("write b");

    let mut cache = PlanningCache::new().expect("cache");
    let options = OptionFlags::new();
    let mut program = Sequence::new(&graph).expect("sequence");
    // Solve L X = B with L lower triangular (left_side = true, lower = true, non-unit diagonal).
    let x = linalg::triangular_solve(
        &graph,
        &a,
        &b,
        true,
        true,
        false,
        &mut program,
        Some(&mut cache),
        &options,
        "d3_trsm",
    )
    .expect("triangular_solve");
    graph.create_host_read("d3_trsm_x", &x).expect("read x");

    let l_host = [2.0_f32, 0.0, 0.0, 1.0, 3.0, 0.0, 0.5, -1.0, 4.0];
    let b_host = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("d3_trsm_a", &l_host).expect("write a");
    engine.write_f32("d3_trsm_b", &b_host).expect("write b");
    engine.run(0).expect("run");
    let mut out = [0.0_f32; 6];
    engine.read_f32("d3_trsm_x", &mut out).expect("read x");

    assert_close("triangular solve", &out, &lower_solve_ref(&l_host, &b_host, 3, 2), TRSM_ABS_TOL);
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d3_norm_statistics_f32() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    poplin::add_codelets(&graph).expect("poplin codelets");
    // Activations [N=2][C=4][F=1].
    let acts = graph.add_variable_f32("d3_norm_acts", &[2, 4, 1]).expect("acts");
    graph.set_tile_mapping(&acts, 0).expect("map acts");
    graph.create_host_write("d3_norm_acts", &acts).expect("write acts");

    let mut program = Sequence::new(&graph).expect("sequence");
    let (mean, inv_std) = norms::norm_statistics::<f32>(
        &graph,
        &acts,
        NORM_EPS,
        &mut program,
        false,
        true,
        "d3_norm",
    )
    .expect("norm_statistics");
    graph.create_host_read("d3_norm_mean", &mean).expect("read mean");
    graph.create_host_read("d3_norm_inv_std", &inv_std).expect("read inv_std");

    let acts_host = [0.5_f32, -1.0, 2.0, 3.0, 1.5, 0.0, -2.5, 4.0];
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("d3_norm_acts", &acts_host).expect("write acts");
    engine.run(0).expect("run");
    let mut mean_out = [0.0_f32; 4];
    let mut inv_out = [0.0_f32; 4];
    engine.read_f32("d3_norm_mean", &mut mean_out).expect("read mean");
    engine.read_f32("d3_norm_inv_std", &mut inv_out).expect("read inv_std");

    let (mean_want, inv_want) = norm_stats_ref(&acts_host, 2, 4, 1, NORM_EPS as f64);
    assert_close("norm mean", &mean_out, &mean_want, NORM_ABS_TOL);
    assert_close("norm inv_std", &inv_out, &inv_want, NORM_ABS_TOL);
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d3_convolution_f32_1d() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    poplin::add_codelets(&graph).expect("poplin codelets");
    // batch 1, one group, one input and one output channel, field 4, kernel 2.
    let params = poplar::poplin::conv_params::new_data::<f32>(1, &[4], &[2], 1, 1, 1).expect("params");
    let mut cache = PlanningCache::new().expect("cache");
    let options = OptionFlags::new();

    let input = poplar::poplin::conv::create_input(&graph, &params, "d3_conv_in", &options, Some(&mut cache))
        .expect("create_input");
    let weights =
        poplar::poplin::conv::create_weights(&graph, &params, "d3_conv_w", &options, Some(&mut cache))
            .expect("create_weights");
    graph.create_host_write("d3_conv_in", &input).expect("write input");
    graph.create_host_write("d3_conv_w", &weights).expect("write weights");

    let mut program = Sequence::new(&graph).expect("sequence");
    let out = poplar::poplin::conv::convolution(
        &graph,
        &input,
        &weights,
        &params,
        false,
        &mut program,
        "d3_conv",
        &options,
        Some(&mut cache),
    )
    .expect("convolution");
    graph.create_host_read("d3_conv_out", &out).expect("read output");

    let x = [1.0_f32, 2.0, 3.0, 4.0];
    let w = [0.5_f32, -1.0];
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("d3_conv_in", &x).expect("write input");
    engine.write_f32("d3_conv_w", &w).expect("write weights");
    engine.run(0).expect("run");
    let mut y = [0.0_f32; 3];
    engine.read_f32("d3_conv_out", &mut y).expect("read output");

    let want: Vec<f64> = (0..3)
        .map(|i| x[i] as f64 * w[0] as f64 + x[i + 1] as f64 * w[1] as f64)
        .collect();
    assert_close("convolution", &y, &want, CONV_ABS_TOL);
    drop(engine);
    device.detach().expect("detach");
}

const PREPLAN_MATMUL_ABS_TOL: f64 = 1e-5;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d3_preplan_then_matmul_f32() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    poplin::add_codelets(&graph).expect("codelets");
    let a = graph.add_variable_f32("preplan_a", &[4, 8]).expect("a");
    let b = graph.add_variable_f32("preplan_b", &[8, 3]).expect("b");
    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.set_tile_mapping(&b, 0).expect("map b");
    graph.create_host_write("preplan_a", &a).expect("host a");
    graph.create_host_write("preplan_b", &b).expect("host b");
    let options = OptionFlags::new();
    let target = device.target().expect("target");
    let mut mm = poplin::MatMulPlanSet::new().expect("plan set");
    mm.insert(&target, &poplin::MatMulParams { input_type: 10, output_type: 10, a_shape: vec![1,4,8], b_shape: vec![1,8,3] }, &options);
    let conv = poplin::ConvPlanSet::new().expect("conv plans");
    let mut cache = PlanningCache::new().expect("cache");
    poplin::preplan(&conv, &mm, &mut cache).expect("preplan");
    let mut seq = Sequence::new(&graph).expect("sequence");
    let c = matmul::mat_mul(&graph, &a, &b, &mut seq, Some(&mut cache), &options, "preplanned").expect("matmul");
    graph.create_host_read("preplan_c", &c).expect("host c");
    let ah: Vec<f32> = (0..32).map(|i| (i as f32 - 13.0) / 7.0).collect();
    let bh: Vec<f32> = (0..24).map(|i| (i as f32 - 8.0) / 5.0).collect();
    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("preplan_a", &ah).expect("write a");
    engine.write_f32("preplan_b", &bh).expect("write b");
    engine.run(0).expect("run");
    let mut got = [0.0_f32; 12];
    engine.read_f32("preplan_c", &mut got).expect("read");
    assert_close("preplanned matmul", &got, &matmul_ref(&ah, &bh, 4, 8, 3), PREPLAN_MATMUL_ABS_TOL);
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d3_distributed_norm_identity_callback_matches_norm_statistics() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    poplin::add_codelets(&graph).expect("codelets");
    let acts = graph.add_variable_f32("dist_norm_acts", &[2, 2, 2]).expect("acts");
    graph.set_tile_mapping(&acts, 0).expect("mapping");
    graph.create_host_write("dist_norm_acts", &acts).expect("host write");
    let mut seq = Sequence::new(&graph).expect("sequence");
    let (mean_ref, inv_ref) = norms::norm_statistics::<f32>(&graph, &acts, NORM_EPS, &mut seq, false, false, "single").expect("single norm");
    let identity: poplin::DistributedNormReduceFn = Box::new(|_graph, inputs, _seq, group, _debug, _options| {
        assert_eq!(group, 1);
        let mut out = poplar::TensorList::new()?;
        for i in 0..inputs.len()? { out.push(&inputs.get(i)?)?; }
        Ok(out)
    });
    let (mean_dist, inv_dist) = norms::distributed_norm_statistics::<f32>(
        &graph, &acts, NORM_EPS, &mut seq, false, identity, 1, false, "identity",
    ).expect("distributed norm");
    graph.create_host_read("single_mean", &mean_ref).expect("single mean read");
    graph.create_host_read("single_inv", &inv_ref).expect("single inv read");
    graph.create_host_read("dist_mean", &mean_dist).expect("dist mean read");
    graph.create_host_read("dist_inv", &inv_dist).expect("dist inv read");
    let host = [1.0_f32, 2.0, 4.0, 3.0, -1.0, 5.0, 2.0, 6.0];
    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("dist_norm_acts", &host).expect("write");
    engine.run(0).expect("run");
    let mut m1 = [0.0_f32; 2]; let mut s1 = [0.0_f32; 2];
    let mut m2 = [0.0_f32; 2]; let mut s2 = [0.0_f32; 2];
    engine.read_f32("single_mean", &mut m1).expect("read m1");
    engine.read_f32("single_inv", &mut s1).expect("read s1");
    engine.read_f32("dist_mean", &mut m2).expect("read m2");
    engine.read_f32("dist_inv", &mut s2).expect("read s2");
    assert_close("distributed mean", &m2, &m1.map(f64::from), NORM_ABS_TOL);
    assert_close("distributed inverse std", &s2, &s1.map(f64::from), NORM_ABS_TOL);
    drop(engine);
    device.detach().expect("detach");
}
