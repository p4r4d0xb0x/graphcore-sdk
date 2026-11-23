//! D7: custom C++ vertex compiled by popc (`codelets/scale.cpp` -> `codelets/build/scale.gp`),
//! loaded with add_codelets, executed via ComputeSet + Execute. Run only through
//! `scripts/run_ipu_tests.sh ipu_codelet`.
#![cfg(feature = "ipu-tests")]

use poplar::{get_device, Engine, Graph, Sequence};

const CODELET: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../codelets/build/scale.gp");

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d7_custom_codelet_vertex() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    graph.add_codelets(CODELET).expect("add_codelets");

    let input = graph.add_variable_f32("d7_in", &[8]).expect("in");
    let output = graph.add_variable_f32("d7_out", &[8]).expect("out");
    graph.set_tile_mapping(&input, 0).expect("map in");
    graph.set_tile_mapping(&output, 0).expect("map out");
    graph.create_host_write("d7_in", &input).expect("host write");
    graph.create_host_read("d7_out", &output).expect("host read");

    let set = graph.add_compute_set().expect("compute set");
    let mut vertex = graph.add_vertex(&set, "ScaleByTwo").expect("vertex");
    graph.connect(&mut vertex, "in", &input).expect("connect in");
    graph.connect(&mut vertex, "out", &output).expect("connect out");
    graph.set_vertex_tile(&vertex, 0).expect("vertex tile");

    let mut program = Sequence::new(&graph).expect("sequence");
    program.execute(&set).expect("execute");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    let input_values: [f32; 8] = [0.5, 1.0, -2.0, 3.25, 4.0, 0.0, 7.5, -0.125];
    engine.write_f32("d7_in", &input_values).expect("write");
    engine.run(0).expect("run");
    let mut out = [0.0_f32; 8];
    engine.read_f32("d7_out", &mut out).expect("read");
    let expected: Vec<f32> = input_values.iter().map(|v| 2.0 * v).collect();
    assert_eq!(out.to_vec(), expected);

    drop(engine);
    device.detach().expect("detach");
}
