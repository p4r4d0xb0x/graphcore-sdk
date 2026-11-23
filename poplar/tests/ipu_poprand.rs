//! poprand IPU tests (D5, sibling P7). Written and compile-checked by the sibling, NOT executed:
//! the root runs them through scripts/run_ipu_tests.sh.
#![cfg(feature = "ipu-tests")]

use poplar::{get_device, poprand, Engine, Error, Graph, Sequence, Tensor};

const SAMPLES: usize = 4096;
/// U(-1, 1): mean 0. Standard error of the sample mean is ~0.009, so 0.05 is ~5 sigma.
const UNIFORM_MEAN_TOL: f64 = 0.05;
/// U(-1, 1): variance 1/3. Standard error of the sample variance is ~0.005; 0.03 is ~6 sigma.
const UNIFORM_VAR_TOL: f64 = 0.03;
/// N(0.5, 2): standard error of the sample mean is 2/64 = 0.031; 0.2 is ~6 sigma.
const NORMAL_MEAN: f64 = 0.5;
const NORMAL_MEAN_TOL: f64 = 0.2;
const NORMAL_STD: f64 = 2.0;
/// N(_, 2): standard error of the sample std is ~0.022; 0.15 is ~7 sigma.
const NORMAL_STD_TOL: f64 = 0.15;

fn mean(values: &[f32]) -> f64 {
    values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len() as f64
}

fn variance(values: &[f32], mu: f64) -> f64 {
    values.iter().map(|&v| (f64::from(v) - mu).powi(2)).sum::<f64>() / values.len() as f64
}

/// Builds one seeded sampling op on a fresh graph, then runs it once per seed in `seeds`
/// (the seed tensor is rewritten before each run). Returns one sample vector per seed.
fn sample_runs<F>(tag: &str, seeds: &[[u32; 2]], op: F) -> Vec<Vec<f32>>
where
    F: FnOnce(&Graph, &Tensor, &Tensor, &mut Sequence) -> Result<Tensor, Error>,
{
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    poprand::add_codelets(&graph).expect("poprand codelets");

    let seed_handle = format!("{tag}_seed");
    let out_handle = format!("{tag}_out");
    let seed = graph.add_variable::<u32>(&seed_handle, &[2]).expect("seed");
    let reference = graph
        .add_variable::<f32>(&format!("{tag}_ref"), &[SAMPLES])
        .expect("reference");
    graph.set_tile_mapping(&seed, 0).expect("map seed");
    graph.set_tile_mapping(&reference, 0).expect("map reference");
    graph.create_host_write(&seed_handle, &seed).expect("host write seed");

    let mut program = Sequence::new(&graph).expect("sequence");
    let out = op(&graph, &seed, &reference, &mut program).expect("sampling op");
    graph.create_host_read(&out_handle, &out).expect("host read out");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    let mut runs = Vec::with_capacity(seeds.len());
    for pair in seeds {
        engine.write(&seed_handle, &pair[..]).expect("write seed");
        engine.run(0).expect("run");
        let mut samples = vec![0.0_f32; SAMPLES];
        engine.read(&out_handle, samples.as_mut_slice()).expect("read out");
        runs.push(samples);
    }
    drop(engine);
    device.detach().expect("detach");
    runs
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d5_uniform_mean_and_variance_in_range() {
    let runs = sample_runs("d5_u", &[[1234, 5678]], |g, seed, reference, s| {
        poprand::uniform::<f32>(g, seed, 0, reference, -1.0, 1.0, s)
    });
    let samples = &runs[0];
    assert!(samples.iter().all(|v| (-1.0..=1.0).contains(v)), "sample outside [-1, 1]");
    let mu = mean(samples);
    let var = variance(samples, mu);
    assert!(mu.abs() <= UNIFORM_MEAN_TOL, "uniform mean {mu}");
    assert!((var - 1.0 / 3.0).abs() <= UNIFORM_VAR_TOL, "uniform variance {var}");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d5_same_seed_gives_identical_samples() {
    let seeds = [[7, 11], [7, 11], [99, 3]];
    let runs = sample_runs("d5_same", &seeds, |g, seed, reference, s| {
        poprand::uniform::<f32>(g, seed, 0, reference, -1.0, 1.0, s)
    });
    assert_eq!(runs[0], runs[1], "same seed must reproduce the same samples");
    assert_ne!(runs[0], runs[2], "a different seed should change the samples");
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d5_normal_mean_and_std_in_range() {
    let runs = sample_runs("d5_n", &[[21, 34]], |g, seed, reference, s| {
        poprand::normal::<f32>(g, seed, 0, reference, NORMAL_MEAN, NORMAL_STD, s)
    });
    let samples = &runs[0];
    let mu = mean(samples);
    let std = variance(samples, mu).sqrt();
    assert!((mu - NORMAL_MEAN).abs() <= NORMAL_MEAN_TOL, "normal mean {mu}");
    assert!((std - NORMAL_STD).abs() <= NORMAL_STD_TOL, "normal std {std}");
}


/// Dropout keep ratio (D5): with input all ones and scale 1, each output is 0 or 1; the fraction
/// of ones should match keep_probability within DROPOUT_KEEP_TOL (SE 0.0078 at N=4096, ~5 sigma).
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d5_dropout_keep_ratio() {
    const KEEP: f64 = 0.5;
    const DROPOUT_KEEP_TOL: f64 = 0.04;
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    poprand::add_codelets(&graph).expect("poprand codelets");
    let seed = graph.add_variable::<u32>("d5_do_seed", &[2]).expect("seed");
    let input = graph.add_variable::<f32>("d5_do_in", &[SAMPLES]).expect("input");
    let reference = graph.add_variable::<f32>("d5_do_ref", &[SAMPLES]).expect("reference");
    for t in [&seed, &input, &reference] {
        graph.set_tile_mapping(t, 0).expect("map");
    }
    graph.create_host_write("d5_do_seed", &seed).expect("write seed handle");
    graph.create_host_write("d5_do_in", &input).expect("write input handle");
    let mut program = Sequence::new(&graph).expect("sequence");
    let out = poprand::dropout(&graph, &seed, 0, &input, &reference, KEEP, 1.0, &mut program).expect("dropout");
    graph.create_host_read("d5_do_out", &out).expect("host read out");
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write("d5_do_seed", &[5_u32, 9]).expect("write seed");
    engine.write("d5_do_in", &vec![1.0_f32; SAMPLES]).expect("write input");
    engine.run(0).expect("run");
    let mut samples = vec![0.0_f32; SAMPLES];
    engine.read("d5_do_out", samples.as_mut_slice()).expect("read out");
    drop(engine);
    device.detach().expect("detach");
    assert!(samples.iter().all(|v| *v == 0.0 || *v == 1.0), "dropout output must be 0 or 1");
    let keep_ratio = samples.iter().filter(|v| **v == 1.0).count() as f64 / SAMPLES as f64;
    assert!((keep_ratio - KEEP).abs() <= DROPOUT_KEEP_TOL, "dropout keep ratio {keep_ratio}");
}

/// Bernoulli rate (D5): samples are 0 or 1 and the mean matches prob within BERNOULLI_RATE_TOL
/// (SE 0.0072 at N=4096 for p=0.3, ~5.5 sigma).
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d5_bernoulli_rate() {
    const PROB: f64 = 0.3;
    const BERNOULLI_RATE_TOL: f64 = 0.04;
    let runs = sample_runs("d5_bern", &[[3, 4]], |g, seed, reference, s| {
        poprand::bernoulli::<f32>(g, seed, 0, reference, PROB, s)
    });
    let samples = &runs[0];
    assert!(samples.iter().all(|v| *v == 0.0 || *v == 1.0), "bernoulli output must be 0 or 1");
    let rate = mean(samples);
    assert!((rate - PROB).abs() <= BERNOULLI_RATE_TOL, "bernoulli rate {rate}");
}
