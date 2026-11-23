#![cfg(feature = "ipu-tests")]

use poplar::{get_device, Engine, Graph, Sequence};

const I32_ABS_TOLERANCE: u32 = 0;
const F32_ABS_TOLERANCE: f32 = 0.0;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn cg_add_constant_readback() {
    let device = get_device(0).expect("device");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let constant = graph.add_constant(&[3], &[4i32, -2, 9]).expect("constant");
    graph.create_host_read("constant", &constant).expect("host read");
    let sequence = Sequence::new(&graph).expect("sequence");
    let mut engine = Engine::compile(&graph, &sequence).expect("compile");
    engine.load(&device).expect("load");
    engine.run(0).expect("run");
    let mut output = [0i32; 3];
    engine.read("constant", &mut output).expect("read");
    for (&actual, &expected) in output.iter().zip([4i32, -2, 9].iter()) {
        assert_eq!(actual.abs_diff(expected), I32_ABS_TOLERANCE, "integer readback must be exact");
    }
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn cg_clone_set_tile_mapping_copy() {
    let device = get_device(0).expect("device");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let source = graph.add_variable_f32("source", &[2]).expect("source");
    let clone = graph.clone_tensor(&source, 1).expect("clone");
    graph.set_tile_mapping(&source, 0).expect("map source");
    graph.set_tile_mapping(&clone, 0).expect("map clone");
    let (_, mapping_complete) = graph
        .tile_mapping_with_completeness(&clone, false)
        .expect("tile mapping with completeness");
    assert!(mapping_complete);
    graph.create_host_write("source", &source).expect("host write");
    graph.create_host_read("clone", &clone).expect("host read");
    let mut sequence = Sequence::new(&graph).expect("sequence");
    sequence.copy(&source, &clone).expect("copy");
    let mut engine = Engine::compile(&graph, &sequence).expect("compile");
    engine.load(&device).expect("load");
    engine.write("source", &[1.25, -3.5]).expect("write");
    engine.run(0).expect("run");
    let mut output = [0.0f32; 2];
    engine.read("clone", &mut output).expect("read");
    for (&actual, &expected) in output.iter().zip([1.25f32, -3.5].iter()) {
        assert!((actual - expected).abs() <= F32_ABS_TOLERANCE);
    }
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn cg_add_vertex_with_connections_builds() {
    let device = get_device(0).expect("device");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let codelet = concat!(env!("CARGO_MANIFEST_DIR"), "/../codelets/build/scale.gp");
    graph.add_codelets(codelet).expect("add codelets");
    let input = graph.add_variable_f32("connected_input", &[2]).expect("input");
    let set = graph.add_compute_set().expect("compute set");
    let vertex = graph
        .add_vertex_with_connections(&set, "ScaleByTwo", &["in".to_string()], &[&input])
        .expect("add connected vertex");
    assert_eq!(graph.num_vertices(), 1);
    assert_eq!(graph.field_size(&vertex, "in").expect("field size"), 2);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn cg_remote_buffer_and_fifo_options_build() {
    let device = get_device(0).expect("device");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let mut options = poplar::options::OptionFlags::new();
    options.set("splitLimit", "0").expect("set FIFO option");
    let remote = graph
        .add_remote_buffer::<i32>("remote_i32", 4, 2, false, false)
        .expect("remote buffer");
    assert_eq!(remote.num_elements(), 4);
    let input = graph
        .add_host_to_device_fifo_with_options::<i32>(
            "input_i32",
            4,
            poplar::core_runtime::ReplicatedStreamMode::Replicate,
            &options,
        )
        .expect("host-to-device FIFO");
    let output = graph
        .add_device_to_host_fifo_with_options::<i32>("output_i32", 4, &options)
        .expect("device-to-host FIFO");
    assert_eq!(input.num_elements(), 4);
    assert_eq!(output.num_elements(), 4);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn cg_perf_estimator_registers_with_compute_set() {
    let device = get_device(0).expect("device");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    graph
        .register_perf_estimator("CoreGraphPerfProbe", |_vertex, _target| {
            Ok(poplar::core_misc::VertexPerfEstimate {
                cycles: 1,
                flops: 0,
            })
        })
        .expect("register estimator");
    let _set = graph.add_compute_set().expect("compute set");
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn cg_remaining_graph_overloads_compile() {
    let device = get_device(0).expect("device");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let codelet = concat!(env!("CARGO_MANIFEST_DIR"), "/../codelets/build/scale.gp");
    graph.add_codelets(codelet).expect("add codelets");
    let mut input = graph.add_variable_f32("remaining_input", &[2]).expect("input");
    let output = graph.add_variable_f32("remaining_output", &[2]).expect("output");
    let set = graph.add_compute_set().expect("compute set");

    let input_desc = poplar::core_graph::ConnectionDesc::from_tensor("in", &input)
        .expect("tensor description");
    let output_desc = poplar::core_graph::ConnectionDesc::from_tensors("out", &[&output])
        .expect("tensor-list description");
    let _scalar_desc = poplar::core_graph::ConnectionDesc::from_scalar(&graph, "unused", 1i32)
        .expect("scalar description");
    let vertex = graph
        .add_vertex_with_descriptions(&set, "ScaleByTwo", &[&input_desc, &output_desc])
        .expect("add vertex from descriptions");
    graph
        .set_init_callback(&vertex, "in", |_info| Ok(0.0f32))
        .expect("register init callback");
    let _rearranger = graph
        .get_simplifying_rearranger(&input)
        .expect("simplifying rearranger");
    graph
        .reorder_to_simplify(&mut input, &mut [], true)
        .expect("reorder to simplify");
    graph
        .serialize_with_programs(&[], poplar::core_graph::SerializationFormat::Json)
        .expect("serialize with programs");
    device.detach().expect("detach");
}
