#![cfg(feature = "ipu-tests")]

use poplar::{get_device, Engine, Graph, Interval, Sequence};

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn upsample_repeat_readback() {
    let device = get_device(0).expect("device");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let src = graph.add_variable_f32("misc_up_src", &[3]).expect("src");
    let dst = graph.add_variable_f32("misc_up_dst", &[6]).expect("dst");
    graph.set_tile_mapping(&src, 0).expect("map src");
    graph.set_tile_mapping(&dst, 1).expect("map dst");
    graph.create_host_write("misc_up_src", &src).expect("write handle");
    graph.create_host_read("misc_up_dst", &dst).expect("read handle");
    let mut seq = Sequence::new(&graph).expect("sequence");
    seq.copy(&src.upsample(2, 0).expect("upsample"), &dst).expect("copy");
    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("misc_up_src", &[1.0, 2.0, 3.0]).expect("write");
    engine.run(0).expect("run");
    let mut out = [0.0; 6];
    engine.read_f32("misc_up_dst", &mut out).expect("read");
    assert_eq!(out, [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn interval_slice_readback() {
    let device = get_device(0).expect("device");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let src = graph.add_variable_f32("misc_slice_src", &[5]).expect("src");
    let dst = graph.add_variable_f32("misc_slice_dst", &[3]).expect("dst");
    graph.set_tile_mapping(&src, 0).expect("map src");
    graph.set_tile_mapping(&dst, 1).expect("map dst");
    graph.create_host_write("misc_slice_src", &src).expect("write handle");
    graph.create_host_read("misc_slice_dst", &dst).expect("read handle");
    let mut seq = Sequence::new(&graph).expect("sequence");
    seq.copy(&src.slice_interval(&Interval::new(1, 4).expect("interval"), 0).expect("slice"), &dst)
        .expect("copy");
    let mut engine = Engine::compile(&graph, &seq).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("misc_slice_src", &[0.0, 1.0, 2.0, 3.0, 4.0]).expect("write");
    engine.run(0).expect("run");
    let mut out = [0.0; 3];
    engine.read_f32("misc_slice_dst", &mut out).expect("read");
    assert_eq!(out, [1.0, 2.0, 3.0]);
    drop(engine);
    device.detach().expect("detach");
}
