#![cfg(feature = "ipu-tests")]

use std::sync::{Arc, Mutex};
use poplar::{core_runtime::{cycle_count, DebugContext, FloatFormat, PrintTensorFmt}, core_types::SyncType, get_device, Element, Engine, Graph, OptionFlags, Sequence};

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn core_runtime_option_flags_and_engine_run() {
    let mut flags = OptionFlags::new();
    flags.set("debug.instrument", "false").expect("set option");
    assert_eq!(flags.get("debug.instrument").expect("get option"), "false");
    let json = flags.to_json();
    let mut parsed = OptionFlags::new();
    parsed.read_json(&json).expect("read JSON");
    assert_eq!(parsed.get("debug.instrument").expect("round-trip"), "false");

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    let program = Sequence::new(&graph).expect("sequence");
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.run(0).expect("run");
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn core_runtime_device_to_host_stream_callback() {
    const D2H_ABS_TOL: f32 = 0.0;
    let expected = [1.25_f32, -2.0, 0.5, 9.0];
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    let output = graph.add_variable_f32("runtime_d2h", &[4]).expect("output");
    graph.set_tile_mapping(&output, 0).expect("map output");
    graph.create_host_write("runtime_d2h", &output).expect("host write");
    let stream = graph.add_device_to_host_fifo_f32("runtime_d2h_stream", 4).expect("stream");
    let mut program = Sequence::new(&graph).expect("sequence");
    program.copy_to_stream(&output, &stream).expect("copy to stream");
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    let bytes = Arc::new(Mutex::new(Vec::<u8>::new()));
    let sink = bytes.clone();
    engine.connect_stream_to_callback("runtime_d2h_stream", 4 * std::mem::size_of::<f32>(), move |chunk| {
        sink.lock().expect("callback buffer").extend_from_slice(chunk);
    }).expect("connect device-to-host callback");
    engine.load(&device).expect("load");
    engine.write_f32("runtime_d2h", &expected).expect("write");
    engine.run(0).expect("run");
    drop(engine);
    let bytes = bytes.lock().expect("callback result");
    assert_eq!(bytes.len(), expected.len() * std::mem::size_of::<f32>());
    for (actual, expected) in bytes.as_chunks::<4>().0.iter().map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]])).zip(expected) {
        assert!((actual - expected).abs() <= D2H_ABS_TOL, "actual {actual}, expected {expected}");
    }
    device.detach().expect("detach");
}
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn core_runtime_print_tensor_format_smoke() {
    let format = PrintTensorFmt::new(0, 3, 75, 8, FloatFormat::Auto, 32, 91, 93);
    assert!(format.equals(&format), "a formatter must equal itself");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn core_runtime_cycle_count_shape_smoke() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    let mut sequence = Sequence::new(&graph).expect("sequence");
    let context = DebugContext::new("runtime_cycle_count");
    let counter = cycle_count(&graph, &mut sequence, 0, SyncType::Internal, &context).expect("cycle count");
    assert_eq!(counter.num_elements().expect("counter length"), 2);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn core_runtime_host_function_callback_smoke() {
    const HOST_FN_ABS_TOL: f32 = 0.0;
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    let input = graph.add_variable_f32("runtime_host_in", &[1]).expect("input");
    let output = graph.add_variable_f32("runtime_host_out", &[1]).expect("output");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.set_tile_mapping(&output, 0).expect("map output");
    graph.create_host_write("runtime_host_in", &input).expect("host write");
    graph.create_host_read("runtime_host_out", &output).expect("host read");
    let function = graph.add_host_function("runtime_host_fn", &[(f32::CODE, 1)], &[(f32::CODE, 1)]).expect("host function");
    let call = poplar::core_types::call_host_function_program(&function, &[&input], &[&output], "runtime_host_call").expect("call program");
    let mut sequence = Sequence::new(&graph).expect("sequence");
    sequence.add_program(&call).expect("add host call");
    let mut engine = Engine::compile(&graph, &sequence).expect("compile");
    engine.connect_host_function("runtime_host_fn", 0, |inputs, outputs| {
        assert_eq!(inputs.len(), 1);
        assert_eq!(outputs.len(), 1);
        // SAFETY: the Graph host function declares one f32 input/output; Poplar keeps both pointers valid for this callback only.
        let value = unsafe { *(inputs[0] as *const f32) };
        // SAFETY: output[0] is the f32 destination declared above and is valid for this callback only.
        unsafe { *(outputs[0] as *mut f32) = value * 2.0; }
    }).expect("connect host function callback");
    engine.load(&device).expect("load");
    engine.write_f32("runtime_host_in", &[1.25]).expect("write input");
    engine.run(0).expect("run");
    let mut result = [0.0_f32; 1];
    engine.read_f32("runtime_host_out", &mut result).expect("read output");
    assert!((result[0] - 2.5).abs() <= HOST_FN_ABS_TOL, "got {}, expected 2.5", result[0]);
    drop(engine);
    device.detach().expect("detach");
}
