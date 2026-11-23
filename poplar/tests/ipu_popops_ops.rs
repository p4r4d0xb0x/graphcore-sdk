#![cfg(feature = "ipu-tests")]

use poplar::{get_device, popops::ops, Engine, Graph, Sequence};

/// Exact selection/update on f32 data; compare against an independently computed f64 host reference.
const GATHER_ABS_TOL: f64 = 1.0e-6;

#[test]
#[ignore = "physical IPU; run only through scripts/run_ipu_tests.sh"]
fn popops_multi_slice_and_update_match_host_reference() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("ops_input", &[4]).expect("input");
    let indices = graph.add_variable::<i32>("ops_indices", &[2]).expect("indices");
    let updates = graph.add_variable_f32("ops_updates", &[2]).expect("updates");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.set_tile_mapping(&indices, 0).expect("map indices");
    graph.set_tile_mapping(&updates, 0).expect("map updates");
    graph.create_host_write("ops_input", &input).expect("host write input");
    graph.create_host_write("ops_indices", &indices).expect("host write indices");
    graph.create_host_write("ops_updates", &updates).expect("host write updates");
    graph.create_host_read("ops_selected", &input).expect("host read selected");
    let mut seq = Sequence::new(&graph).expect("sequence");
    let plan = ops::embedding_plan::<f32>(&graph, 2, 1, &[4]).expect("slice plan");
    let selected = ops::multi_slice(&graph, &input, &indices, &[0], &[1], &mut seq, &plan).expect("multiSlice");
    graph.create_host_read("ops_slices", &selected).expect("host read slices");
    ops::multi_update(&graph, &input, &updates, &indices, &[0], &[1], &mut seq, &plan).expect("multiUpdate");

    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    let source = [1.0_f32, 2.0, 3.0, 4.0];
    let index_values = [1_i32, 3];
    let update_values = [20.0_f32, 40.0];
    engine.write_f32("ops_input", &source).expect("write input");
    engine.write("ops_indices", &index_values).expect("write indices");
    engine.write_f32("ops_updates", &update_values).expect("write updates");
    engine.run(0).expect("run");
    let mut got_slices = [0.0_f32; 2];
    engine.read_f32("ops_slices", &mut got_slices).expect("read slices");
    let expected_slices = [source[1] as f64, source[3] as f64];
    for (got, want) in got_slices.iter().zip(expected_slices) {
        assert!((*got as f64 - want).abs() <= GATHER_ABS_TOL, "got {got}, expected {want}");
    }
    let mut got_updates = [0.0_f32; 4];
    engine.read_f32("ops_selected", &mut got_updates).expect("read updated tensor");
    let mut expected = source.map(f64::from);
    expected[1] = 20.0;
    expected[3] = 40.0;
    for (got, want) in got_updates.iter().zip(expected) {
        assert!((*got as f64 - want).abs() <= GATHER_ABS_TOL, "got {got}, expected {want}");
    }
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run only through scripts/run_ipu_tests.sh"]
fn popops_pad_matches_host_fp64_reference() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("ops_pad_input", &[4]).expect("input");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.create_host_write("ops_pad_input", &input).expect("host write");
    let output = ops::pad_f32(&graph, &input, &[1], &[1], 0.0).expect("pad");
    graph.create_host_read("ops_pad_output", &output).expect("host read");
    let seq = Sequence::new(&graph).expect("sequence");
    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    let source = [1.0_f32, -2.0, 3.5, 4.0];
    engine.write_f32("ops_pad_input", &source).expect("write");
    engine.run(0).expect("run");
    let mut got = [0.0_f32; 6];
    engine.read_f32("ops_pad_output", &mut got).expect("read");
    let expected = [0.0_f64, 1.0, -2.0, 3.5, 4.0, 0.0];
    for (actual, reference) in got.iter().zip(expected) {
        assert!((*actual as f64 - reference).abs() <= GATHER_ABS_TOL, "got {actual}, expected {reference}");
    }
    drop(engine);
    device.detach().expect("detach");
}

/// Gather and sort are exact selection/permutation on the integer-valued f32 fixtures.
const GATHER_SORT_ABS_TOL: f64 = 1.0e-6;

#[test]
#[ignore = "physical IPU; run only through scripts/run_ipu_tests.sh"]
fn popops_gather_matches_host_fp64_reference() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let data = graph.add_variable_f32("ops_gather_data", &[4]).expect("data");
    let indices = graph.add_variable::<u32>("ops_gather_indices", &[2]).expect("indices");
    graph.set_tile_mapping(&data, 0).expect("map data");
    graph.set_tile_mapping(&indices, 0).expect("map indices");
    graph.create_host_write("ops_gather_data", &data).expect("host write data");
    graph.create_host_write("ops_gather_indices", &indices).expect("host write indices");
    let mut seq = Sequence::new(&graph).expect("sequence");
    let output = ops::gather(&graph, &data, &indices, 0, &mut seq, 1).expect("gather");
    graph.create_host_read("ops_gather_output", &output).expect("host read");
    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ops_gather_data", &[1.0, 2.0, 3.0, 4.0]).expect("write data");
    engine.write("ops_gather_indices", &[3_u32, 1]).expect("write indices");
    engine.run(0).expect("run");
    let mut got = [0.0_f32; 2];
    engine.read_f32("ops_gather_output", &mut got).expect("read");
    for (actual, expected) in got.iter().zip([4.0_f64, 2.0]) {
        assert!((*actual as f64 - expected).abs() <= GATHER_SORT_ABS_TOL);
    }
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run only through scripts/run_ipu_tests.sh"]
fn popops_sort_matches_host_fp64_reference() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("ops_sort_input", &[4]).expect("input");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.create_host_write("ops_sort_input", &input).expect("host write");
    let mut seq = Sequence::new(&graph).expect("sequence");
    let output = ops::sort(&graph, &input, 0, &mut seq).expect("sort");
    graph.create_host_read("ops_sort_output", &output).expect("host read");
    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ops_sort_input", &[3.0, -1.0, 2.0, 0.0]).expect("write");
    engine.run(0).expect("run");
    let mut got = [0.0_f32; 4];
    engine.read_f32("ops_sort_output", &mut got).expect("read");
    for (actual, expected) in got.iter().zip([-1.0_f64, 0.0, 2.0, 3.0]) {
        assert!((*actual as f64 - expected).abs() <= GATHER_SORT_ABS_TOL);
    }
    drop(engine);
    device.detach().expect("detach");
}

/// Exact one-hot encoding for u32 indices and f32 output.
const ONE_HOT_ABS_TOL: f64 = 0.0;

#[test]
#[ignore = "physical IPU; run only through scripts/run_ipu_tests.sh"]
fn popops_encode_one_hot_matches_expected_rows() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let indices = graph.add_variable::<u32>("ops_one_hot_indices", &[3]).expect("indices");
    let encoded = graph.add_variable_f32("ops_one_hot_encoded", &[3, 3]).expect("encoded");
    graph.set_tile_mapping(&indices, 0).expect("map indices");
    graph.set_tile_mapping(&encoded, 0).expect("map encoded");
    graph.create_host_write("ops_one_hot_indices", &indices).expect("host write indices");
    graph.create_host_read("ops_one_hot_encoded", &encoded).expect("host read encoded");
    let mut seq = Sequence::new(&graph).expect("sequence");
    ops::encode_one_hot(&graph, &indices, &encoded, &mut seq).expect("encode one-hot");
    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    engine.write("ops_one_hot_indices", &[0_u32, 2, 1]).expect("write indices");
    engine.run(0).expect("run");
    let mut got = [0.0_f32; 9];
    engine.read_f32("ops_one_hot_encoded", &mut got).expect("read encoded");
    let expected = [1.0_f64, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    for (actual, reference) in got.iter().zip(expected) {
        assert!((*actual as f64 - reference).abs() <= ONE_HOT_ABS_TOL, "got {actual}, expected {reference}");
    }
    drop(engine);
    device.detach().expect("detach");
}

/// Constant padding is an exact elementwise extension of the input.
const PAD_ABS_TOL: f64 = 0.0;

#[test]
#[ignore = "physical IPU; run only through scripts/run_ipu_tests.sh"]
fn popops_pad_constant_matches_expected_values() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("ops_pad_batch2_input", &[3]).expect("input");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.create_host_write("ops_pad_batch2_input", &input).expect("host write");
    let output = ops::pad_1d_f32(&graph, &input, 1, 1, 0, 0.0, ops::PaddingMappingMethod::Zero).expect("pad");
    graph.create_host_read("ops_pad_batch2_output", &output).expect("host read");
    let seq = Sequence::new(&graph).expect("sequence");
    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ops_pad_batch2_input", &[1.0, -2.0, 3.0]).expect("write");
    engine.run(0).expect("run");
    let mut got = [0.0_f32; 5];
    engine.read_f32("ops_pad_batch2_output", &mut got).expect("read");
    for (actual, expected) in got.iter().zip([0.0_f64, 1.0, -2.0, 3.0, 0.0]) {
        assert!((*actual as f64 - expected).abs() <= PAD_ABS_TOL, "got {actual}, expected {expected}");
    }
    drop(engine);
    device.detach().expect("detach");
}

/// CircBuf retains the most recently added element for prev(0).
const CIRCBUF_ABS_TOL: f64 = 0.0;

#[test]
#[ignore = "physical IPU; run only through scripts/run_ipu_tests.sh"]
fn popops_circbuf_add_and_prev_read_back_latest_value() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("ops_circbuf_input", &[2]).expect("input");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.create_host_write("ops_circbuf_input", &input).expect("host write");
    let mut seq = Sequence::new(&graph).expect("sequence");
    let mut buffer = ops::CircBuf::new::<f32>(&graph, 2, &[2]).expect("circular buffer");
    buffer.add(&input, &mut seq).expect("add");
    let latest = buffer.prev(0, &mut seq).expect("prev");
    graph.create_host_read("ops_circbuf_latest", &latest).expect("host read");
    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("ops_circbuf_input", &[1.25, -2.5]).expect("write");
    engine.run(0).expect("run");
    let mut got = [0.0_f32; 2];
    engine.read_f32("ops_circbuf_latest", &mut got).expect("read");
    for (actual, expected) in got.iter().zip([1.25_f64, -2.5]) {
        assert!((*actual as f64 - expected).abs() <= CIRCBUF_ABS_TOL, "got {actual}, expected {expected}");
    }
    drop(engine);
    device.detach().expect("detach");
}

/// Compile-only coverage of the callback-taking PopOps APIs. Never called, so nothing runs on a device.
#[allow(dead_code)]
fn popops_callback_apis_compile(graph: &Graph, seq: &mut Sequence, operand: &poplar::Tensor, indices: &poplar::Tensor, cs: &poplar::ComputeSet, mapping: &poplar::TileMapping) -> Result<(), poplar::Error> {
    use poplar::callback::{GraphRef, SequenceRef};
    let g = graph.clone();
    let body: ops::CountedLoopBodyType = Box::new(move |_index: &poplar::Tensor| Sequence::new(&g));
    let looped = ops::counted_loop(graph, 0, 4, 1, body, "counted_loop")?;
    let g = graph.clone();
    let _simple = ops::counted_loop_simple(graph, 4, Box::new(move |_index: &poplar::Tensor| Sequence::new(&g)), "counted_loop_simple")?;
    let _for_loop = ops::counted_for_loop(graph, indices, 0, indices, 1, &looped, "counted_for_loop")?;
    let _for_scalar = ops::counted_for_loop_scalar(graph, 0, indices, 1, &looped, "counted_for_loop_scalar")?;
    let g = graph.clone();
    let get_in_out: ops::TransposeInOutFn = Box::new(move |_index: usize| Ok((g.add_variable_f32("t_in", &[16])?, g.add_variable_f32("t_out", &[16])?)));
    ops::add_transpose_vertices::<f32>(graph, cs, 4, 4, mapping, get_in_out, "transpose")?;
    let update: ops::UpdateComputationFunc = Box::new(|g: &mut GraphRef<'_>, _current: &poplar::Tensor, _update: &poplar::Tensor, _prog: &mut SequenceRef<'_>| g.add_variable_f32("combined", &[1]));
    ops::scatter_with_update_computation(graph, operand, indices, operand, 1, &[1], &[0], &[0], update, seq, "scatter_update")
}
