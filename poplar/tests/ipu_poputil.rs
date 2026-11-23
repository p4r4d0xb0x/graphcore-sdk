//! poputil IPU tests (sibling `popops+poputil`). Written, NOT executed by the sibling: run only
//! through scripts/run_ipu_tests.sh. Tolerances are declared per test.
#![cfg(feature = "ipu-tests")]

use poplar::{get_device, poputil, Engine, Graph, Sequence};

/// Inputs and outputs are small integers, exactly representable in f32; the comparison is exact.
const PO_F32_ABS_TOL: f32 = 0.0;
/// `getTileImbalance` of 16 elements over one IPU's tiles must not exceed one element.
const PO_MAP_IMBALANCE_TOL: u32 = 1;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn po_map_tensor_linearly_round_trip() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("po_map_in", &[16]).expect("input");
    let out = graph.add_variable_f32("po_map_out", &[16]).expect("out");
    poputil::map_tensor_linearly(&graph, &input).expect("map input linearly");
    poputil::map_tensor_linearly(&graph, &out).expect("map output linearly");
    let imbalance = poputil::get_tile_imbalance(&graph, &input, 0, 1).expect("imbalance");
    assert!(imbalance <= PO_MAP_IMBALANCE_TOL, "tile imbalance {imbalance}");

    graph.create_host_write("po_map_in", &input).expect("host write");
    graph.create_host_read("po_map_out", &out).expect("host read");
    let mut program = Sequence::new(&graph).expect("sequence");
    program.copy(&input, &out).expect("copy");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    let data: Vec<f32> = (1..=16).map(|v| v as f32).collect();
    engine.write_f32("po_map_in", &data).expect("write");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 16];
    engine.read_f32("po_map_out", &mut result).expect("read");
    for (got, want) in result.iter().zip(&data) {
        assert!((got - want).abs() <= PO_F32_ABS_TOL, "got {got}, want {want}");
    }

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn po_broadcast_to_match_shape_readback() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let mut input = graph.add_variable_f32("po_bc_in", &[3]).expect("input");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.create_host_write("po_bc_in", &input).expect("host write");
    poputil::broadcast_to_match_shape(&mut input, &[2, 3]).expect("broadcast to [2, 3]");

    let out = graph.add_variable_f32("po_bc_out", &[2, 3]).expect("output");
    graph.set_tile_mapping(&out, 1).expect("map output");
    graph.create_host_read("po_bc_out", &out).expect("host read");
    let mut program = Sequence::new(&graph).expect("sequence");
    program.copy(&input, &out).expect("copy broadcast view");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("po_bc_in", &[1.0, 2.0, 3.0]).expect("write");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 6];
    engine.read_f32("po_bc_out", &mut result).expect("read");
    let want = [1.0_f32, 2.0, 3.0, 1.0, 2.0, 3.0];
    for (got, expected) in result.iter().zip(want.iter()) {
        assert!((got - expected).abs() <= PO_F32_ABS_TOL, "got {got}, want {expected}");
    }

    drop(engine);
    device.detach().expect("detach");
}

/// Declared tolerance: exact copy of small integers through the graph-function body.
const PO_GRAPHFN_ABS_TOL: f32 = 0.0;
/// Declared tolerance: `iterateTensorPartitions` with `nPartitions = [2]` calls the callback exactly twice.
const PO_PARTITION_CALLS: usize = 2;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn po_graph_function_void_copies_input() {
    use poplar::poputil::{ArgType, Signature, VoidFunction};

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("po_gf_in", &[4]).expect("input");
    let out = graph.add_variable_f32("po_gf_out", &[4]).expect("output");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.set_tile_mapping(&out, 1).expect("map output");
    graph.create_host_write("po_gf_in", &input).expect("host write");
    graph.create_host_read("po_gf_out", &out).expect("host read");

    let mut sig = Signature::new().expect("signature");
    sig.push(ArgType::Input, &input, "in").expect("push input");
    sig.push(ArgType::Output, &out, "out").expect("push output");
    let mut func = VoidFunction::new(&graph, &sig, false, |args, seq| seq.copy(&args[0], &args[1]))
        .expect("void function");

    let mut program = Sequence::new(&graph).expect("sequence");
    func.call(&[&input, &out], &mut program).expect("call");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("po_gf_in", &[1.0, 2.0, 3.0, 4.0]).expect("write");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 4];
    engine.read_f32("po_gf_out", &mut result).expect("read");
    for (got, want) in result.iter().zip([1.0_f32, 2.0, 3.0, 4.0].iter()) {
        assert!((got - want).abs() <= PO_GRAPHFN_ABS_TOL, "got {got}, want {want}");
    }

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn po_tensor_function_returns_slice() {
    use poplar::poputil::{ArgType, Signature, TensorFunction};

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("po_tf_in", &[4]).expect("input");
    let out = graph.add_variable_f32("po_tf_out", &[2]).expect("output");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.set_tile_mapping(&out, 1).expect("map output");
    graph.create_host_write("po_tf_in", &input).expect("host write");
    graph.create_host_read("po_tf_out", &out).expect("host read");

    let mut sig = Signature::new().expect("signature");
    sig.push(ArgType::Input, &input, "in").expect("push input");
    let mut func = TensorFunction::new(&graph, &sig, false, |args, _seq| args[0].slice(0, 2, 0))
        .expect("tensor function");

    let mut program = Sequence::new(&graph).expect("sequence");
    let result = func.call(&[&input], &mut program).expect("call");
    program.copy(&result, &out).expect("copy result");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("po_tf_in", &[1.0, 2.0, 3.0, 4.0]).expect("write");
    engine.run(0).expect("run");
    let mut values = [0.0_f32; 2];
    engine.read_f32("po_tf_out", &mut values).expect("read");
    for (got, want) in values.iter().zip([1.0_f32, 2.0].iter()) {
        assert!((got - want).abs() <= PO_GRAPHFN_ABS_TOL, "got {got}, want {want}");
    }

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn po_iterate_tensor_partitions_calls_each_partition() {
    use std::cell::Cell;
    use std::rc::Rc;

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let tensor = graph.add_variable_f32("po_it_t", &[4]).expect("tensor");
    graph.set_tile_mapping(&tensor, 0).expect("map tensor");

    let calls = Rc::new(Cell::new(0_usize));
    let counter = calls.clone();
    poplar::poputil::iterate_tensor_partitions(&tensor, &[2], move |index, _sub| {
        assert_eq!(index.len(), 1, "one partition index per dimension");
        counter.set(counter.get() + 1);
        Ok(())
    })
    .expect("iterate partitions");
    assert_eq!(calls.get(), PO_PARTITION_CALLS);

    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn po_program_function_returns_copy() {
    use poplar::poputil::{ArgType, ProgramFunction, Signature};

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("po_pf_in", &[4]).expect("input");
    let out = graph.add_variable_f32("po_pf_out", &[4]).expect("output");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.set_tile_mapping(&out, 1).expect("map output");
    graph.create_host_write("po_pf_in", &input).expect("host write");
    graph.create_host_read("po_pf_out", &out).expect("host read");

    let mut sig = Signature::new().expect("signature");
    sig.push(ArgType::Input, &input, "in").expect("push input");
    sig.push(ArgType::Output, &out, "out").expect("push output");
    // The body emits a Copy into the sequence that ProgramFunction returns as its Program.
    let mut func = ProgramFunction::new(&graph, &sig, false, |args, seq| seq.copy(&args[0], &args[1]))
        .expect("program function");

    let mut program = Sequence::new(&graph).expect("sequence");
    let body = func.call(&[&input, &out]).expect("call");
    program.add_program(&body).expect("add returned program");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("po_pf_in", &[1.0, 2.0, 3.0, 4.0]).expect("write");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 4];
    engine.read_f32("po_pf_out", &mut result).expect("read");
    for (got, want) in result.iter().zip([1.0_f32, 2.0, 3.0, 4.0].iter()) {
        assert!((got - want).abs() <= PO_GRAPHFN_ABS_TOL, "got {got}, want {want}");
    }

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn po_void_function_new_named_receives_debug_path() {
    use std::cell::RefCell;
    use std::rc::Rc;

    use poplar::poputil::{ArgType, Signature, VoidFunction};

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("po_nm_in", &[4]).expect("input");
    let out = graph.add_variable_f32("po_nm_out", &[4]).expect("output");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.set_tile_mapping(&out, 1).expect("map output");
    graph.create_host_write("po_nm_in", &input).expect("host write");
    graph.create_host_read("po_nm_out", &out).expect("host read");

    let mut sig = Signature::new().expect("signature");
    sig.push(ArgType::Input, &input, "in").expect("push input");
    sig.push(ArgType::Output, &out, "out").expect("push output");

    // The body records the DebugNameAndId path it receives; it must be non-empty.
    let seen_path = Rc::new(RefCell::new(String::new()));
    let sink = seen_path.clone();
    let mut func = VoidFunction::new_named(&graph, &sig, false, move |args, seq, name| {
        *sink.borrow_mut() = name.to_owned();
        seq.copy(&args[0], &args[1])
    })
    .expect("named void function");

    let mut program = Sequence::new(&graph).expect("sequence");
    func.call(&[&input, &out], &mut program).expect("call");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("po_nm_in", &[1.0, 2.0, 3.0, 4.0]).expect("write");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 4];
    engine.read_f32("po_nm_out", &mut result).expect("read");
    for (got, want) in result.iter().zip([1.0_f32, 2.0, 3.0, 4.0].iter()) {
        assert!((got - want).abs() <= PO_GRAPHFN_ABS_TOL, "got {got}, want {want}");
    }
    assert!(!seen_path.borrow().is_empty(), "body received an empty debug path");

    drop(engine);
    device.detach().expect("detach");
}
