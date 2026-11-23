//! popops IPU tests. D2-ext-smoke proves that a popops op built through the popops bridge
//! shares the core `Graph`/`Tensor`/`Sequence` types. Run only through scripts/run_ipu_tests.sh.
//! The reduce, scaled-add, and cast tests below are written but NOT executed by the sibling.
#![cfg(feature = "ipu-tests")]

use poplar::{get_device, popops, Engine, Graph, Half, Sequence};

/// Scaled-add and reduce results are exact for these integer-valued f32 inputs.
const F32_ABS_TOL: f32 = 1e-6;
/// f16 has an 11-bit significand; relative rounding error is at most 2^-11 (about 4.9e-4).
/// Inputs below are exactly representable in f16, so this bound is a safety margin only.
const F16_ABS_TOL: f32 = 1e-3;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d2_ext_smoke_popops_add() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    let a = graph.add_variable_f32("d2x_a", &[4]).expect("a");
    let b = graph.add_variable_f32("d2x_b", &[4]).expect("b");
    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.set_tile_mapping(&b, 1).expect("map b");
    graph.create_host_write("d2x_a", &a).expect("host write a");
    graph.create_host_write("d2x_b", &b).expect("host write b");

    let mut program = Sequence::new(&graph).expect("sequence");
    let out = popops::add(&graph, &a, &b, &mut program).expect("popops add");
    graph.create_host_read("d2x_out", &out).expect("host read out");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("d2x_a", &[1.0, 2.0, 3.0, 4.0]).expect("write a");
    engine.write_f32("d2x_b", &[10.0, 20.0, 30.0, 40.0]).expect("write b");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 4];
    engine.read_f32("d2x_out", &mut result).expect("read");
    assert_eq!(result, [11.0, 22.0, 33.0, 44.0]);

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn ps_reduce_add_over_all_dims() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    let input = graph.add_variable_f32("ps_red_in", &[4]).expect("input");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.create_host_write("ps_red_in", &input).expect("host write");

    let mut program = Sequence::new(&graph).expect("sequence");
    let out = popops::reduce::<f32>(&graph, &input, &[0], popops::ReduceOp::Add, &mut program)
        .expect("popops reduce");
    graph.create_host_read("ps_red_out", &out).expect("host read out");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ps_red_in", &[1.0, 2.0, 3.0, 4.0]).expect("write");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 1];
    engine.read_f32("ps_red_out", &mut result).expect("read");
    assert!((result[0] - 10.0).abs() <= F32_ABS_TOL, "sum was {}", result[0]);

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn ps_scaled_add_to_in_place() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    let a = graph.add_variable_f32("ps_sa_a", &[4]).expect("a");
    let b = graph.add_variable_f32("ps_sa_b", &[4]).expect("b");
    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.set_tile_mapping(&b, 1).expect("map b");
    graph.create_host_write("ps_sa_a", &a).expect("host write a");
    graph.create_host_write("ps_sa_b", &b).expect("host write b");
    graph.create_host_read("ps_sa_out", &a).expect("host read a");

    let mut program = Sequence::new(&graph).expect("sequence");
    popops::scaled_add_to(&graph, &a, 2.0, &b, 3.0, &mut program).expect("scaled add");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ps_sa_a", &[1.0, 2.0, 3.0, 4.0]).expect("write a");
    engine.write_f32("ps_sa_b", &[10.0, 20.0, 30.0, 40.0]).expect("write b");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 4];
    engine.read_f32("ps_sa_out", &mut result).expect("read");
    let expected = [32.0_f32, 64.0, 96.0, 128.0];
    for (got, want) in result.iter().zip(expected) {
        assert!((got - want).abs() <= F32_ABS_TOL, "got {got}, want {want}");
    }

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn ps_cast_f32_to_f16() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    let input = graph.add_variable_f32("ps_cast_in", &[4]).expect("input");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.create_host_write("ps_cast_in", &input).expect("host write");

    let mut program = Sequence::new(&graph).expect("sequence");
    let out = popops::cast::<Half>(&graph, &input, &mut program).expect("popops cast");
    graph.set_tile_mapping(&out, 0).expect("map out");
    graph.create_host_read("ps_cast_out", &out).expect("host read out");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    let source = [1.5_f32, -2.0, 0.25, 3.0];
    engine.write_f32("ps_cast_in", &source).expect("write");
    engine.run(0).expect("run");
    let mut result = [Half::from_f32(0.0); 4];
    engine.read::<Half>("ps_cast_out", &mut result).expect("read");
    for (got, want) in result.iter().zip(source) {
        assert!((got.to_f32() - want).abs() <= F16_ABS_TOL, "got {}, want {want}", got.to_f32());
    }

    drop(engine);
    device.detach().expect("detach");
}

/// map/mapWithOutput of exact affine arithmetic on f32 inputs (no transcendental approximation).
const MAP_ABS_TOL: f32 = 1e-5;
/// tanh/sigmoid are device approximations; 1e-3 absolute is the declared bound for this test.
const TRANSCENDENTAL_ABS_TOL: f32 = 1e-3;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn ps_map_affine_expr_vs_host_fp64() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    let a = graph.add_variable_f32("ps_map1_a", &[4]).expect("a");
    let b = graph.add_variable_f32("ps_map1_b", &[4]).expect("b");
    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.set_tile_mapping(&b, 1).expect("map b");
    graph.create_host_write("ps_map1_a", &a).expect("host write a");
    graph.create_host_write("ps_map1_b", &b).expect("host write b");

    // (_1 * 2) + _2
    let expr = popops::Expr::Binary(
        popops::BinaryOp::Add,
        Box::new(popops::Expr::Binary(
            popops::BinaryOp::Multiply,
            Box::new(popops::Expr::Placeholder(1)),
            Box::new(popops::Expr::Const(2.0)),
        )),
        Box::new(popops::Expr::Placeholder(2)),
    );
    let mut program = Sequence::new(&graph).expect("sequence");
    let out = popops::map(&graph, &expr, &[&a, &b], &mut program).expect("map");
    graph.create_host_read("ps_map1_out", &out).expect("host read out");

    let xs = [1.0_f32, 2.0, 3.0, 4.0];
    let ys = [10.0_f32, 20.0, 30.0, 40.0];
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ps_map1_a", &xs).expect("write a");
    engine.write_f32("ps_map1_b", &ys).expect("write b");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 4];
    engine.read_f32("ps_map1_out", &mut result).expect("read");
    for i in 0..4 {
        let want = (f64::from(xs[i]) * 2.0 + f64::from(ys[i])) as f32;
        assert!((result[i] - want).abs() <= MAP_ABS_TOL, "i={i} got {} want {want}", result[i]);
    }

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn ps_map_in_place_tanh_vs_host_fp64() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    let a = graph.add_variable_f32("ps_map2_a", &[4]).expect("a");
    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.create_host_write("ps_map2_a", &a).expect("host write a");
    graph.create_host_read("ps_map2_out", &a).expect("host read a");

    let expr = popops::Expr::Unary(popops::UnaryOp::Tanh, Box::new(popops::Expr::Placeholder(1)));
    let mut program = Sequence::new(&graph).expect("sequence");
    popops::map_in_place(&graph, &expr, &[&a], &mut program).expect("map in place");

    let xs = [-1.5_f32, -0.5, 0.5, 1.5];
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ps_map2_a", &xs).expect("write a");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 4];
    engine.read_f32("ps_map2_out", &mut result).expect("read");
    for i in 0..4 {
        let want = f64::from(xs[i]).tanh() as f32;
        assert!((result[i] - want).abs() <= TRANSCENDENTAL_ABS_TOL, "i={i} got {} want {want}", result[i]);
    }

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn ps_map_with_output_sigmoid_product_vs_host_fp64() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    let a = graph.add_variable_f32("ps_map3_a", &[4]).expect("a");
    let b = graph.add_variable_f32("ps_map3_b", &[4]).expect("b");
    let out = graph.add_variable_f32("ps_map3_out", &[4]).expect("out");
    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.set_tile_mapping(&b, 1).expect("map b");
    graph.set_tile_mapping(&out, 2).expect("map out");
    graph.create_host_write("ps_map3_a", &a).expect("host write a");
    graph.create_host_write("ps_map3_b", &b).expect("host write b");
    graph.create_host_read("ps_map3_res", &out).expect("host read out");

    // sigmoid(_1 * _2)
    let expr = popops::Expr::Unary(
        popops::UnaryOp::Sigmoid,
        Box::new(popops::Expr::Binary(
            popops::BinaryOp::Multiply,
            Box::new(popops::Expr::Placeholder(1)),
            Box::new(popops::Expr::Placeholder(2)),
        )),
    );
    let mut program = Sequence::new(&graph).expect("sequence");
    popops::map_with_output(&graph, &expr, &[&a, &b], &out, &mut program).expect("map with output");

    let xs = [-2.0_f32, -0.5, 0.5, 2.0];
    let ys = [1.0_f32, 2.0, 3.0, 0.5];
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ps_map3_a", &xs).expect("write a");
    engine.write_f32("ps_map3_b", &ys).expect("write b");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 4];
    engine.read_f32("ps_map3_res", &mut result).expect("read");
    for i in 0..4 {
        let p = f64::from(xs[i]) * f64::from(ys[i]);
        let want = (1.0 / (1.0 + (-p).exp())) as f32;
        assert!((result[i] - want).abs() <= TRANSCENDENTAL_ABS_TOL, "i={i} got {} want {want}", result[i]);
    }

    drop(engine);
    device.detach().expect("detach");
}

/// topK values are copied from the input; the declared bound is exact up to f32 round-trip.
const TOPK_ABS_TOL: f32 = 1e-6;
/// dynamicSlice copies input elements; the declared bound is exact.
const SLICE_ABS_TOL: f32 = 1e-6;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn ps_top_k_largest_vs_host() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    let input = graph.add_variable_f32("ps_topk_in", &[5]).expect("input");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.create_host_write("ps_topk_in", &input).expect("host write");

    let params = popops::TopKParams {
        k: 2,
        largest: true,
        order: popops::SortOrder::Descending,
        stable: false,
    };
    let mut program = Sequence::new(&graph).expect("sequence");
    let out = popops::top_k(&graph, &input, params, &mut program).expect("top_k");
    graph.set_tile_mapping(&out, 1).expect("map out");
    graph.create_host_read("ps_topk_out", &out).expect("host read out");

    let xs = [3.0_f32, 1.0, 4.0, 1.5, 9.0];
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ps_topk_in", &xs).expect("write");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 2];
    engine.read_f32("ps_topk_out", &mut result).expect("read");
    // host reference (fp64): two largest values in descending order
    let mut sorted: Vec<f64> = xs.iter().map(|&x| f64::from(x)).collect();
    sorted.sort_by(|a, b| b.partial_cmp(a).expect("finite"));
    for i in 0..2 {
        let want = sorted[i] as f32;
        assert!((result[i] - want).abs() <= TOPK_ABS_TOL, "i={i} got {} want {want}", result[i]);
    }

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn ps_dynamic_slice_vs_host() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    let input = graph.add_variable_f32("ps_dyn_in", &[6]).expect("input");
    let offset = graph.add_variable::<u32>("ps_dyn_off", &[1]).expect("offset");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.set_tile_mapping(&offset, 1).expect("map offset");
    graph.create_host_write("ps_dyn_in", &input).expect("host write input");
    graph.create_host_write("ps_dyn_off", &offset).expect("host write offset");

    let mut program = Sequence::new(&graph).expect("sequence");
    // slice 2 elements along dim 0 starting at `offset`
    let out = popops::dynamic_slice(&graph, &input, &offset, &[0], &[2], &mut program).expect("dynamic slice");
    graph.set_tile_mapping(&out, 2).expect("map out");
    graph.create_host_read("ps_dyn_out", &out).expect("host read out");

    let xs = [0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0];
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ps_dyn_in", &xs).expect("write input");
    engine.write("ps_dyn_off", &[2_u32]).expect("write offset");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 2];
    engine.read_f32("ps_dyn_out", &mut result).expect("read");
    let expected = [2.0_f32, 3.0];
    for (got, want) in result.iter().zip(expected) {
        assert!((got - want).abs() <= SLICE_ABS_TOL, "got {got}, want {want}");
    }

    drop(engine);
    device.detach().expect("detach");
}

/// Scalar element-wise tolerances: the i32 path is integer-exact (declared 0); the f32 path uses 1e-6.
const SCALAR_INT_TOL: i32 = 0;
const SCALAR_F32_ABS_TOL: f32 = 1e-6;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn ps_scalar_mul_i32_and_f32() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    let ints = graph.add_variable::<i32>("ps_sc_i", &[4]).expect("int tensor");
    let floats = graph.add_variable_f32("ps_sc_f", &[4]).expect("f32 tensor");
    graph.set_tile_mapping(&ints, 0).expect("map int");
    graph.set_tile_mapping(&floats, 1).expect("map f32");
    graph.create_host_write("ps_sc_i", &ints).expect("host write int");
    graph.create_host_write("ps_sc_f", &floats).expect("host write f32");

    let mut program = Sequence::new(&graph).expect("sequence");
    let out_i = popops::mul_scalar(&graph, &ints, 3_i32, &mut program).expect("int scalar mul");
    let out_f = popops::mul_scalar(&graph, &floats, 0.5_f32, &mut program).expect("f32 scalar mul");
    graph.create_host_read("ps_sc_oi", &out_i).expect("host read int");
    graph.create_host_read("ps_sc_of", &out_f).expect("host read f32");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write::<i32>("ps_sc_i", &[1_i32, -2, 3, 4]).expect("write int");
    engine.write_f32("ps_sc_f", &[2.0, 4.0, -6.0, 8.0]).expect("write f32");
    engine.run(0).expect("run");

    let mut got_i = [0_i32; 4];
    engine.read::<i32>("ps_sc_oi", &mut got_i).expect("read int");
    let want_i = [3_i32, -6, 9, 12];
    for (g, w) in got_i.iter().zip(want_i) {
        let diff = (i64::from(*g) - i64::from(w)).abs();
        assert!(diff <= i64::from(SCALAR_INT_TOL), "int got {g}, want {w}");
    }

    let mut got_f = [0.0_f32; 4];
    engine.read_f32("ps_sc_of", &mut got_f).expect("read f32");
    let want_f = [1.0_f32, 2.0, -3.0, 4.0];
    for (g, w) in got_f.iter().zip(want_f) {
        assert!((g - w).abs() <= SCALAR_F32_ABS_TOL, "f32 got {g}, want {w}");
    }

    drop(engine);
    device.detach().expect("detach");
}
