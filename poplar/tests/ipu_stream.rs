//! D8: host-to-device and device-to-host FIFO streams with Copy on streams, bound to Rust
//! slices through Engine::connect_stream_f32. Run only through `scripts/run_ipu_tests.sh ipu_stream`.
#![cfg(feature = "ipu-tests")]

use poplar::{get_device, Element, Engine, Graph, Half, Sequence};

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d8_stream_roundtrip() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let h2d = graph.add_host_to_device_fifo_f32("d8_in", 4).expect("h2d fifo");
    let d2h = graph.add_device_to_host_fifo_f32("d8_out", 4).expect("d2h fifo");
    let a = graph.add_variable_f32("d8_a", &[4]).expect("a");
    let b = graph.add_variable_f32("d8_b", &[4]).expect("b");
    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.set_tile_mapping(&b, 1).expect("map b");

    let mut program = Sequence::new(&graph).expect("sequence");
    program.copy_from_stream(&h2d, &a).expect("h2d copy");
    program.copy(&a, &b).expect("a to b");
    program.copy_to_stream(&b, &d2h).expect("d2h copy");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    let mut input = [1.5_f32, -2.0, 0.25, 8.0];
    let mut output = [0.0_f32; 4];
    engine.connect_stream_f32("d8_in", &mut input).expect("connect in");
    engine.connect_stream_f32("d8_out", &mut output).expect("connect out");
    engine.load(&device).expect("load");
    engine.run(0).expect("run");
    drop(engine);
    assert_eq!(output, [1.5_f32, -2.0, 0.25, 8.0]);
    device.detach().expect("detach");
}

/// D8b: typed FIFO streams for i32 and Half, through raw host byte buffers (Element encode/decode).
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d8b_typed_streams_i32_and_half() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let in_i = graph.add_host_to_device_fifo::<i32>("d8b_i32_in", 4).expect("i32 h2d");
    let out_i = graph.add_device_to_host_fifo::<i32>("d8b_i32_out", 4).expect("i32 d2h");
    let a_i = graph.add_variable::<i32>("d8b_i32_a", &[4]).expect("a_i");
    let b_i = graph.add_variable::<i32>("d8b_i32_b", &[4]).expect("b_i");
    let in_h = graph.add_host_to_device_fifo::<Half>("d8b_half_in", 4).expect("half h2d");
    let out_h = graph.add_device_to_host_fifo::<Half>("d8b_half_out", 4).expect("half d2h");
    let a_h = graph.add_variable::<Half>("d8b_half_a", &[4]).expect("a_h");
    let b_h = graph.add_variable::<Half>("d8b_half_b", &[4]).expect("b_h");
    graph.set_tile_mapping(&a_i, 0).expect("map a_i");
    graph.set_tile_mapping(&b_i, 1).expect("map b_i");
    graph.set_tile_mapping(&a_h, 2).expect("map a_h");
    graph.set_tile_mapping(&b_h, 3).expect("map b_h");

    let mut program = Sequence::new(&graph).expect("sequence");
    program.copy_from_stream(&in_i, &a_i).expect("i32 in");
    program.copy(&a_i, &b_i).expect("i32 copy");
    program.copy_to_stream(&b_i, &out_i).expect("i32 out");
    program.copy_from_stream(&in_h, &a_h).expect("half in");
    program.copy(&a_h, &b_h).expect("half copy");
    program.copy_to_stream(&b_h, &out_h).expect("half out");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    let input_i: [i32; 4] = [i32::MIN, -7, 0, i32::MAX];
    let input_h = [Half::from_f32(1.5), Half::from_f32(-2.25), Half::from_f32(65504.0), Half::from_f32(0.0)];
    let mut bytes_in_i = i32::encode(&input_i);
    let mut bytes_out_i = vec![0u8; 4 * i32::SIZE];
    let mut bytes_in_h = Half::encode(&input_h);
    let mut bytes_out_h = vec![0u8; 4 * Half::SIZE];
    engine.connect_stream_bytes("d8b_i32_in", &mut bytes_in_i).expect("connect i32 in");
    engine.connect_stream_bytes("d8b_i32_out", &mut bytes_out_i).expect("connect i32 out");
    engine.connect_stream_bytes("d8b_half_in", &mut bytes_in_h).expect("connect half in");
    engine.connect_stream_bytes("d8b_half_out", &mut bytes_out_h).expect("connect half out");
    engine.load(&device).expect("load");
    engine.run(0).expect("run");
    drop(engine);

    let mut got_i = [0_i32; 4];
    i32::decode(&bytes_out_i, &mut got_i);
    assert_eq!(got_i, input_i);
    let mut got_h = [Half::from_bits(0); 4];
    Half::decode(&bytes_out_h, &mut got_h);
    assert_eq!(got_h, input_h);
    device.detach().expect("detach");
}

/// D8c: host-to-device streams fed by Rust closures (`connect_stream_callback`), i32 and Half.
/// Device-to-host results come back through raw byte buffers.
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d8c_closure_streams_i32_and_half() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let in_i = graph.add_host_to_device_fifo::<i32>("d8c_i32_in", 4).expect("i32 h2d");
    let out_i = graph.add_device_to_host_fifo::<i32>("d8c_i32_out", 4).expect("i32 d2h");
    let a_i = graph.add_variable::<i32>("d8c_i32_a", &[4]).expect("a_i");
    let b_i = graph.add_variable::<i32>("d8c_i32_b", &[4]).expect("b_i");
    let in_h = graph.add_host_to_device_fifo::<Half>("d8c_half_in", 4).expect("half h2d");
    let out_h = graph.add_device_to_host_fifo::<Half>("d8c_half_out", 4).expect("half d2h");
    let a_h = graph.add_variable::<Half>("d8c_half_a", &[4]).expect("a_h");
    let b_h = graph.add_variable::<Half>("d8c_half_b", &[4]).expect("b_h");
    graph.set_tile_mapping(&a_i, 0).expect("map a_i");
    graph.set_tile_mapping(&b_i, 1).expect("map b_i");
    graph.set_tile_mapping(&a_h, 2).expect("map a_h");
    graph.set_tile_mapping(&b_h, 3).expect("map b_h");

    let mut program = Sequence::new(&graph).expect("sequence");
    program.copy_from_stream(&in_i, &a_i).expect("i32 in");
    program.copy(&a_i, &b_i).expect("i32 copy");
    program.copy_to_stream(&b_i, &out_i).expect("i32 out");
    program.copy_from_stream(&in_h, &a_h).expect("half in");
    program.copy(&a_h, &b_h).expect("half copy");
    program.copy_to_stream(&b_h, &out_h).expect("half out");

    let mut engine = Engine::compile(&graph, &program).expect("compile");

    let input_i: [i32; 4] = [i32::MIN, -7, 0, i32::MAX];
    let input_h = [Half::from_f32(1.5), Half::from_f32(-2.25), Half::from_f32(65504.0), Half::from_f32(0.0)];
    let bytes_i = i32::encode(&input_i);
    let bytes_h = Half::encode(&input_h);
    let (len_i, len_h) = (bytes_i.len(), bytes_h.len());
    engine
        .connect_stream_callback("d8c_i32_in", len_i, move |buf| buf.copy_from_slice(&bytes_i))
        .expect("connect i32 closure");
    engine
        .connect_stream_callback("d8c_half_in", len_h, move |buf| buf.copy_from_slice(&bytes_h))
        .expect("connect half closure");

    let mut out_bytes_i = vec![0u8; 4 * i32::SIZE];
    let mut out_bytes_h = vec![0u8; 4 * Half::SIZE];
    engine.connect_stream_bytes("d8c_i32_out", &mut out_bytes_i).expect("connect i32 out");
    engine.connect_stream_bytes("d8c_half_out", &mut out_bytes_h).expect("connect half out");
    engine.load(&device).expect("load");
    engine.run(0).expect("run");
    drop(engine);

    let mut got_i = [0_i32; 4];
    i32::decode(&out_bytes_i, &mut got_i);
    assert_eq!(got_i, input_i);
    let mut got_h = [Half::from_bits(0); 4];
    Half::decode(&out_bytes_h, &mut got_h);
    assert_eq!(got_h, input_h);
    device.detach().expect("detach");
}
