#![cfg(feature = "ipu-tests")]

use poplar::{core_types, get_device, Engine, Graph, Sequence};

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn copy_write_undef_and_sync_programs_compile_and_run() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");
    let src = graph.add_variable_f32("src", &[1]).expect("source tensor");
    let dst = graph
        .add_variable_f32("dst", &[1])
        .expect("destination tensor");
    let mut sequence = Sequence::new(&graph).expect("sequence");

    let copy = core_types::copy_program(&src, &dst, "core-types-copy").expect("copy program");
    sequence.add_program(&copy).expect("append copy");
    let write_undef =
        core_types::write_undef_program(&dst, "core-types-undef").expect("write undef program");
    sequence
        .add_program(&write_undef)
        .expect("append write undef");
    let sync = core_types::sync_program(core_types::SyncType::Internal, "core-types-sync")
        .expect("sync program");
    sequence.add_program(&sync).expect("append sync");

    let mut engine = Engine::compile(&graph, &sequence).expect("compile");
    engine.load(&device).expect("load");
    engine.run(0).expect("run");
    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn repeat_and_repeat_while_true_programs_run() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");

    let src = graph
        .add_variable::<i32>("repeat_src", &[])
        .expect("repeat source");
    let dst = graph
        .add_variable::<i32>("repeat_dst", &[])
        .expect("repeat destination");
    let active = graph
        .add_variable::<i32>("loop_active", &[])
        .expect("loop active");
    let inactive = graph
        .add_variable::<i32>("loop_inactive", &[])
        .expect("loop inactive");
    let predicate = graph
        .add_variable::<i32>("loop_predicate", &[])
        .expect("loop predicate");
    graph.set_tile_mapping(&src, 0).expect("map repeat source");
    graph
        .set_tile_mapping(&dst, 0)
        .expect("map repeat destination");
    graph.set_tile_mapping(&active, 0).expect("map loop active");
    graph
        .set_tile_mapping(&inactive, 0)
        .expect("map loop inactive");
    graph
        .set_tile_mapping(&predicate, 0)
        .expect("map loop predicate");
    graph
        .create_host_write("repeat_src", &src)
        .expect("host write repeat source");
    graph
        .create_host_read("repeat_dst", &dst)
        .expect("host read repeat destination");
    graph
        .create_host_write("loop_active_in", &active)
        .expect("host write loop active");
    graph
        .create_host_write("loop_inactive", &inactive)
        .expect("host write loop inactive");
    graph
        .create_host_read("loop_active_out", &active)
        .expect("host read loop active");
    graph
        .create_host_read("loop_predicate", &predicate)
        .expect("host read loop predicate");

    let copy = core_types::copy_program(&src, &dst, "repeat-copy").expect("repeat body");
    let repeat = core_types::repeat_program(&copy, 3, "repeat-three").expect("repeat program");

    // `active` starts at 1 and the loop body clears it, so the condition program sees 1 and then 0:
    // the body runs exactly once and the loop exits on its second condition evaluation.
    let cond = core_types::copy_program(&active, &predicate, "loop-cond").expect("loop condition");
    let body = core_types::copy_program(&inactive, &active, "loop-body").expect("loop body");
    let repeat_while_true =
        core_types::repeat_while_true_program(&cond, &predicate, &body, "loop-while-true")
            .expect("while true program");

    let mut sequence = Sequence::new(&graph).expect("sequence");
    sequence.add_program(&repeat).expect("append repeat");
    sequence
        .add_program(&repeat_while_true)
        .expect("append repeat while true");

    let mut engine = Engine::compile(&graph, &sequence).expect("compile");
    engine.load(&device).expect("load");
    engine
        .write::<i32>("repeat_src", &[21])
        .expect("write repeat source");
    engine
        .write::<i32>("loop_active_in", &[1])
        .expect("write loop active");
    engine
        .write::<i32>("loop_inactive", &[0])
        .expect("write loop inactive");
    engine.run(0).expect("run");

    let mut dst_out = [0_i32; 1];
    engine
        .read::<i32>("repeat_dst", &mut dst_out)
        .expect("read repeat destination");
    assert_eq!(dst_out, [21]);
    let mut active_out = [-1_i32; 1];
    engine
        .read::<i32>("loop_active_out", &mut active_out)
        .expect("read loop active");
    assert_eq!(active_out, [0]);
    let mut predicate_out = [-1_i32; 1];
    engine
        .read::<i32>("loop_predicate", &mut predicate_out)
        .expect("read loop predicate");
    assert_eq!(predicate_out, [0]);

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn if_and_switch_programs_run() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");

    let seven = graph.add_variable::<i32>("if_seven", &[]).expect("seven");
    let nine = graph.add_variable::<i32>("if_nine", &[]).expect("nine");
    let twenty = graph
        .add_variable::<i32>("switch_twenty", &[])
        .expect("twenty");
    let true_predicate = graph
        .add_variable::<i32>("if_true_predicate", &[])
        .expect("true predicate");
    let false_predicate = graph
        .add_variable::<i32>("if_false_predicate", &[])
        .expect("false predicate");
    let control_two = graph
        .add_variable::<i32>("switch_control_two", &[])
        .expect("switch control two");
    let control_five = graph
        .add_variable::<i32>("switch_control_five", &[])
        .expect("switch control five");
    let true_out = graph
        .add_variable::<i32>("if_true_out", &[])
        .expect("true branch out");
    let false_out = graph
        .add_variable::<i32>("if_false_out", &[])
        .expect("false branch out");
    let case_out = graph
        .add_variable::<i32>("switch_case_out", &[])
        .expect("switch case out");
    let default_out = graph
        .add_variable::<i32>("switch_default_out", &[])
        .expect("switch default out");
    graph.set_tile_mapping(&seven, 0).expect("map seven");
    graph.set_tile_mapping(&nine, 0).expect("map nine");
    graph.set_tile_mapping(&twenty, 0).expect("map twenty");
    graph
        .set_tile_mapping(&true_predicate, 0)
        .expect("map true predicate");
    graph
        .set_tile_mapping(&false_predicate, 0)
        .expect("map false predicate");
    graph
        .set_tile_mapping(&control_two, 0)
        .expect("map control two");
    graph
        .set_tile_mapping(&control_five, 0)
        .expect("map control five");
    graph.set_tile_mapping(&true_out, 0).expect("map true out");
    graph
        .set_tile_mapping(&false_out, 0)
        .expect("map false out");
    graph.set_tile_mapping(&case_out, 0).expect("map case out");
    graph
        .set_tile_mapping(&default_out, 0)
        .expect("map default out");
    graph
        .create_host_write("if_seven", &seven)
        .expect("host write seven");
    graph
        .create_host_write("if_nine", &nine)
        .expect("host write nine");
    graph
        .create_host_write("switch_twenty", &twenty)
        .expect("host write twenty");
    graph
        .create_host_write("if_true_predicate", &true_predicate)
        .expect("host write true predicate");
    graph
        .create_host_write("if_false_predicate", &false_predicate)
        .expect("host write false predicate");
    graph
        .create_host_write("switch_control_two", &control_two)
        .expect("host write control two");
    graph
        .create_host_write("switch_control_five", &control_five)
        .expect("host write control five");
    graph
        .create_host_read("if_true_out", &true_out)
        .expect("host read true out");
    graph
        .create_host_read("if_false_out", &false_out)
        .expect("host read false out");
    graph
        .create_host_read("switch_case_out", &case_out)
        .expect("host read case out");
    graph
        .create_host_write("switch_default_in", &default_out)
        .expect("host write default out");
    graph
        .create_host_read("switch_default_out", &default_out)
        .expect("host read default out");

    let true_takes_seven =
        core_types::copy_program(&seven, &true_out, "if-true-seven").expect("true branch seven");
    let true_takes_nine =
        core_types::copy_program(&nine, &true_out, "if-true-nine").expect("true branch nine");
    let if_true = core_types::if_program(
        &true_predicate,
        &true_takes_seven,
        &true_takes_nine,
        "if-true",
    )
    .expect("if program");

    let false_takes_seven =
        core_types::copy_program(&seven, &false_out, "if-false-seven").expect("false branch seven");
    let false_takes_nine =
        core_types::copy_program(&nine, &false_out, "if-false-nine").expect("false branch nine");
    let if_false = core_types::if_program(
        &false_predicate,
        &false_takes_seven,
        &false_takes_nine,
        "if-false",
    )
    .expect("if program");

    let case_misses =
        core_types::copy_program(&nine, &case_out, "switch-case-miss").expect("case miss");
    let mut switch_two = core_types::Switch::with_default(&control_two, &case_misses, "switch-two")
        .expect("switch with default");
    let case_one =
        core_types::copy_program(&seven, &case_out, "switch-case-one").expect("case one");
    switch_two.add(1, &case_one).expect("add case 1");
    let case_two =
        core_types::copy_program(&twenty, &case_out, "switch-case-two").expect("case two");
    switch_two.add(2, &case_two).expect("add case 2");
    let switch_two_program = switch_two.into_program().expect("finish switch two");

    let switch_five_default = core_types::copy_program(&seven, &default_out, "switch-five-default")
        .expect("default case");
    let mut switch_five =
        core_types::Switch::with_default(&control_five, &switch_five_default, "switch-five")
            .expect("switch with default");
    let five_case_one =
        core_types::copy_program(&seven, &default_out, "switch-five-case-one").expect("case one");
    switch_five.add(1, &five_case_one).expect("add case 1");
    let five_case_two =
        core_types::copy_program(&twenty, &default_out, "switch-five-case-two").expect("case two");
    switch_five.add(2, &five_case_two).expect("add case 2");
    let switch_five_program = switch_five.into_program().expect("finish switch five");

    let mut sequence = Sequence::new(&graph).expect("sequence");
    sequence.add_program(&if_true).expect("append if true");
    sequence.add_program(&if_false).expect("append if false");
    sequence
        .add_program(&switch_two_program)
        .expect("append switch two");
    sequence
        .add_program(&switch_five_program)
        .expect("append switch five");

    let mut engine = Engine::compile(&graph, &sequence).expect("compile");
    engine.load(&device).expect("load");
    engine.write::<i32>("if_seven", &[7]).expect("write seven");
    engine.write::<i32>("if_nine", &[9]).expect("write nine");
    engine
        .write::<i32>("switch_twenty", &[20])
        .expect("write twenty");
    engine
        .write::<i32>("if_true_predicate", &[1])
        .expect("write true predicate");
    engine
        .write::<i32>("if_false_predicate", &[0])
        .expect("write false predicate");
    engine
        .write::<i32>("switch_control_two", &[2])
        .expect("write control two");
    engine
        .write::<i32>("switch_control_five", &[5])
        .expect("write control five");
    engine
        .write::<i32>("switch_default_in", &[-1])
        .expect("write default out");
    engine.run(0).expect("run");

    let mut true_out_value = [-1_i32; 1];
    engine
        .read::<i32>("if_true_out", &mut true_out_value)
        .expect("read true out");
    assert_eq!(true_out_value, [7]);
    let mut false_out_value = [-1_i32; 1];
    engine
        .read::<i32>("if_false_out", &mut false_out_value)
        .expect("read false out");
    assert_eq!(false_out_value, [9]);
    let mut case_out_value = [-1_i32; 1];
    engine
        .read::<i32>("switch_case_out", &mut case_out_value)
        .expect("read case out");
    assert_eq!(case_out_value, [20]);
    let mut default_out_value = [0_i32; 1];
    engine
        .read::<i32>("switch_default_out", &mut default_out_value)
        .expect("read default out");
    assert_eq!(default_out_value, [7]);

    drop(engine);
    device.detach().expect("detach");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn call_function_program_runs_a_graph_function() {
    // Dependency: `Graph::add_function` (Graph.hpp:1660) is owned and wrapped by the core-graph
    // sibling; this test needs it to obtain a `core_types::Function` handle from the graph.
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"));
    let graph = Graph::new(&device).expect("graph");

    let src = graph
        .add_variable::<i32>("call_src", &[])
        .expect("call source");
    let dst = graph
        .add_variable::<i32>("call_dst", &[])
        .expect("call destination");
    graph.set_tile_mapping(&src, 0).expect("map call source");
    graph
        .set_tile_mapping(&dst, 0)
        .expect("map call destination");
    graph
        .create_host_write("call_src", &src)
        .expect("host write call source");
    graph
        .create_host_read("call_dst", &dst)
        .expect("host read call destination");

    let body = core_types::copy_program(&src, &dst, "call-body").expect("function body");
    let function = graph.add_function(&body).expect("add function");
    let call = core_types::call_function_program(&function, "call-function").expect("call program");

    let mut sequence = Sequence::new(&graph).expect("sequence");
    sequence.add_program(&call).expect("append call");

    let mut engine = Engine::compile(&graph, &sequence).expect("compile");
    engine.load(&device).expect("load");
    engine
        .write::<i32>("call_src", &[42])
        .expect("write call source");
    engine.run(0).expect("run");
    let mut dst_out = [-1_i32; 1];
    engine
        .read::<i32>("call_dst", &mut dst_out)
        .expect("read call destination");
    assert_eq!(dst_out, [42]);

    drop(engine);
    device.detach().expect("detach");
}
