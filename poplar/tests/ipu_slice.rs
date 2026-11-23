//! P3 vertical slice on a physical IPU. Run only through `scripts/run_ipu_tests.sh ipu_slice`.
//! D1: target metadata. D2: Sequence + Copy, compile, load, run, write/read round trip.
#![cfg(feature = "ipu-tests")]

use poplar::{get_device, Engine, ErrorKind, Graph, Sequence};

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d1_target_metadata() {
    let device = get_device(0).expect("device 0");
    let target = device.target().expect("target");
    assert_eq!(target.arch().expect("arch"), "ipu2");
    assert_eq!(target.num_ipus().expect("num_ipus"), 1);
    assert_eq!(target.tiles_per_ipu().expect("tiles"), 1472);
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d2_copy_roundtrip() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let src = graph.add_variable_f32("d2_src", &[4]).expect("src");
    let dst = graph.add_variable_f32("d2_dst", &[4]).expect("dst");
    graph.set_tile_mapping(&src, 0).expect("map src");
    graph.set_tile_mapping(&dst, 1).expect("map dst");

    graph.create_host_write("d2_src", &src).expect("host write");
    graph.create_host_read("d2_dst", &dst).expect("host read");

    let mut program = Sequence::new(&graph).expect("sequence");
    program.copy(&src, &dst).expect("copy");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    let input = [1.0_f32, 2.0, 3.0, 4.0];
    engine.write_f32("d2_src", &input).expect("write");
    engine.run(0).expect("run");
    let mut output = [0.0_f32; 4];
    engine.read_f32("d2_dst", &mut output).expect("read");
    assert_eq!(output, input);

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d10_error_mapping_and_foreign_graph() {
    let device = get_device(0).expect("device 0");
    let graph = Graph::new(&device).expect("graph");
    let other = Graph::new(&device).expect("other graph");
    let tensor = graph.add_variable_f32("d10_t", &[4]).expect("tensor");
    let foreign = other.add_variable_f32("d10_foreign", &[4]).expect("foreign tensor");

    // C++ exception from Poplar must surface as a typed Err, not a panic or abort.
    let err = graph
        .set_tile_mapping(&tensor, u32::MAX)
        .expect_err("out-of-range tile must fail");
    assert_ne!(err.kind(), ErrorKind::Unknown, "message: {}", err.message());
    assert!(!err.message().is_empty());

    // Rust-side check: no FFI call is made for tensors from another root graph.
    let mut program = Sequence::new(&graph).expect("sequence");
    let err = program.copy(&tensor, &foreign).expect_err("foreign copy must fail");
    assert_eq!(err.kind(), ErrorKind::ForeignGraph);
    let err = graph
        .set_tile_mapping(&foreign, 0)
        .expect_err("foreign mapping must fail");
    assert_eq!(err.kind(), ErrorKind::ForeignGraph);
}

/// Observation only: attaches device 0 and holds it for 60 s so an external read-only
/// gc-monitor capture can record the attached-processes table. Runs no graph.
#[test]
#[ignore = "physical IPU observation; run through scripts/run_ipu_tests.sh"]
fn hold_attached_for_observation() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    std::thread::sleep(std::time::Duration::from_secs(60));
    device.detach().expect("detach");
}

/// View-op readback: shape/rank/num_elements introspection, then a transposed view of a
/// [2,3] variable copied into a [3,2] variable. Expected values are hand-computed:
/// a = [[1,2,3],[4,5,6]] transposes to [[1,4],[2,5],[3,6]], which is [1,4,2,5,3,6] flat.
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d_view_transpose_readback() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    let a = graph.add_variable_f32("dv_a", &[2, 3]).expect("a");
    let o = graph.add_variable_f32("dv_out", &[3, 2]).expect("out");
    assert_eq!(a.shape().expect("shape"), vec![2, 3]);
    assert_eq!(a.rank().expect("rank"), 2);
    assert_eq!(a.num_elements().expect("numel"), 6);
    assert_eq!(a.element_type().expect("type"), "float");
    let transposed = a.transpose().expect("transpose");
    assert_eq!(transposed.shape().expect("t shape"), vec![3, 2]);

    graph.set_tile_mapping(&a, 0).expect("map a");
    graph.set_tile_mapping(&o, 1).expect("map out");
    graph.create_host_write("dv_a", &a).expect("host write");
    graph.create_host_read("dv_out", &o).expect("host read");

    let mut program = Sequence::new(&graph).expect("sequence");
    program.copy(&transposed, &o).expect("copy transposed view");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("dv_a", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).expect("write");
    engine.run(0).expect("run");
    let mut out = [0.0_f32; 6];
    engine.read_f32("dv_out", &mut out).expect("read");
    assert_eq!(out, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

    drop(engine);
    device.detach().expect("detach");
}
