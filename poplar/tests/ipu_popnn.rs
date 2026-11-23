//! popnn IPU tests (D4, sibling P7). Written and compile-checked by the sibling, NOT executed:
//! the root runs them through scripts/run_ipu_tests.sh.
#![cfg(feature = "ipu-tests")]

use poplar::popnn::{self, LossType, NonLinearity};
use poplar::{get_device, popops, Engine, Error, Graph, Sequence, Tensor};

/// Device fp32 relu/sigmoid/tanh vs fp64 host reference over the inputs below. The bound is a
/// declared margin for the device's approximate transcendental path, not a measured error.
const NONLIN_ABS_TOL: f32 = 1e-4;
/// logSoftmax chains exp, sum and log in fp32 over 8 inputs in [-2, 2]; declared margin.
const LOG_SOFTMAX_ABS_TOL: f32 = 1e-4;
/// SUM_SQUARED_LOSS deltas are one fp32 subtraction (modelOutputs - expected). Assumes the
/// default scaling; the root confirms this against the device result.
const DELTAS_ABS_TOL: f32 = 1e-6;

const INPUT: [f32; 8] = [-2.0, -1.5, -0.5, -0.1, 0.0, 0.3, 1.0, 2.0];

fn host_nonlin(kind: NonLinearity, x: f64) -> f64 {
    match kind {
        NonLinearity::Relu => x.max(0.0),
        NonLinearity::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        NonLinearity::Tanh => x.tanh(),
        other => panic!("no host reference for {other:?}"),
    }
}

/// Builds one unary op on a fresh graph, runs it once on device 0, and returns the output.
fn run_unary<F>(tag: &str, input: &[f32], op: F) -> Vec<f32>
where
    F: FnOnce(&Graph, &Tensor, &mut Sequence) -> Result<Tensor, Error>,
{
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    popnn::add_codelets(&graph).expect("popnn codelets");

    let x_handle = format!("{tag}_x");
    let out_handle = format!("{tag}_out");
    let x = graph.add_variable::<f32>(&x_handle, &[input.len()]).expect("x");
    graph.set_tile_mapping(&x, 0).expect("map x");
    graph.create_host_write(&x_handle, &x).expect("host write x");

    let mut program = Sequence::new(&graph).expect("sequence");
    let out = op(&graph, &x, &mut program).expect("op");
    graph.create_host_read(&out_handle, &out).expect("host read out");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write(&x_handle, input).expect("write x");
    engine.run(0).expect("run");
    let mut result = vec![0.0_f32; input.len()];
    engine.read(&out_handle, result.as_mut_slice()).expect("read out");
    drop(engine);
    device.detach().expect("detach");
    result
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_non_linearity_relu_sigmoid_tanh() {
    for kind in [NonLinearity::Relu, NonLinearity::Sigmoid, NonLinearity::Tanh] {
        let got = run_unary("d4_nl", &INPUT, |g, t, s| popnn::nonlinearity(g, kind, t, s));
        for (x, y) in INPUT.iter().zip(&got) {
            let want = host_nonlin(kind, f64::from(*x)) as f32;
            assert!(
                (y - want).abs() <= NONLIN_ABS_TOL,
                "{kind:?} at x={x}: device {y}, host {want}"
            );
        }
    }
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_log_softmax() {
    let got = run_unary("d4_ls", &INPUT, popnn::log_softmax);
    let max = INPUT.iter().map(|&v| f64::from(v)).fold(f64::NEG_INFINITY, f64::max);
    let log_sum_exp = INPUT.iter().map(|&v| (f64::from(v) - max).exp()).sum::<f64>().ln() + max;
    for (x, y) in INPUT.iter().zip(&got) {
        let want = (f64::from(*x) - log_sum_exp) as f32;
        assert!(
            (y - want).abs() <= LOG_SOFTMAX_ABS_TOL,
            "logSoftmax at x={x}: device {y}, host {want}"
        );
    }
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_calc_loss_sum_squared_deltas() {
    const BATCH: usize = 2;
    const CLASSES: usize = 3;
    let outputs = [0.1_f32, 0.7, 0.2, -0.4, 0.0, 1.2];
    let expected = [0.0_f32, 1.0, 0.0, 1.0, 0.0, 0.0];

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    popnn::add_codelets(&graph).expect("popnn codelets");

    let model_outputs = graph
        .add_variable::<f32>("d4_cl_out", &[BATCH, CLASSES])
        .expect("model outputs");
    let labels = graph
        .add_variable::<f32>("d4_cl_exp", &[BATCH, CLASSES])
        .expect("expected");
    let loss = graph.add_variable::<f32>("d4_cl_loss", &[BATCH]).expect("loss");
    let deltas = graph
        .add_variable::<f32>("d4_cl_deltas", &[BATCH, CLASSES])
        .expect("deltas");
    for tensor in [&model_outputs, &labels, &loss, &deltas] {
        graph.set_tile_mapping(tensor, 0).expect("map tensor");
    }
    graph.create_host_write("d4_cl_out", &model_outputs).expect("host write outputs");
    graph.create_host_write("d4_cl_exp", &labels).expect("host write expected");
    graph.create_host_read("d4_cl_loss", &loss).expect("host read loss");
    graph.create_host_read("d4_cl_deltas", &deltas).expect("host read deltas");

    let mut program = Sequence::new(&graph).expect("sequence");
    popnn::calc_loss(
        &graph,
        &model_outputs,
        &labels,
        &loss,
        &deltas,
        LossType::SumSquared,
        &mut program,
    )
    .expect("calc loss");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write("d4_cl_out", &outputs).expect("write outputs");
    engine.write("d4_cl_exp", &expected).expect("write expected");
    engine.run(0).expect("run");
    let mut loss_out = [0.0_f32; BATCH];
    let mut deltas_out = [0.0_f32; BATCH * CLASSES];
    engine.read("d4_cl_loss", &mut loss_out).expect("read loss");
    engine.read("d4_cl_deltas", &mut deltas_out).expect("read deltas");
    drop(engine);
    device.detach().expect("detach");

    assert!(loss_out.iter().all(|v| v.is_finite() && *v >= 0.0), "loss {loss_out:?}");
    for ((o, e), d) in outputs.iter().zip(&expected).zip(&deltas_out) {
        assert!(
            (d - (o - e)).abs() <= DELTAS_ABS_TOL,
            "deltas: device {d}, host {}",
            o - e
        );
    }
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Host values of zeros shaped like `tensor`.
fn zeros_like(tensor: &poplar::Tensor) -> Vec<f32> {
    vec![0.0; numel(&tensor.shape().expect("tensor shape"))]
}

/// LSTM forward (D4). Input and recurrent weights are zero and every bias equals BIAS, so all
/// four gates are identical: sigmoid(BIAS) for input/forget/output and tanh(BIAS) for the
/// candidate. The gate order is then irrelevant, and the recurrence is
/// c_t = s*c_{t-1} + s*g, h_t = s*tanh(c_t) with s = sigmoid(BIAS), g = tanh(BIAS).
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_lstm_forward_bias_only_recurrence() {
    const STEPS: usize = 4;
    const BATCH: usize = 2;
    const INPUT_SIZE: usize = 2;
    const HIDDEN: usize = 3;
    const BIAS: f64 = 0.5;
    /// Device fp32 sigmoid/tanh over 4 recurrent steps vs fp64 host recurrence. Declared margin.
    const LSTM_ABS_TOL: f32 = 1e-4;

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    popnn::add_codelets(&graph).expect("popnn codelets");

    let params = popnn::RnnParams::new::<f32>(BATCH, STEPS, &[INPUT_SIZE, HIDDEN]);
    let options = poplar::OptionFlags::new();
    let input = popnn::lstm_create_input(&graph, &params, &options).expect("lstm input");
    let state = popnn::lstm_create_initial_state(&graph, &params, &options).expect("lstm state");
    let weights = popnn::lstm_create_weights(&graph, &params, &options).expect("lstm weights");

    let mut program = Sequence::new(&graph).expect("sequence");
    let fwd = popnn::lstm_fwd(&graph, &params, &state, &input, &weights, false, &mut program, &options)
        .expect("lstm forward");
    let output = fwd.output();

    let (state_out, state_cell) = (state.output(), state.cell_state());
    let (w_in, w_out, w_bias) = (weights.input(), weights.output(), weights.biases());
    let handles = [
        ("d4_lstm_x", &input),
        ("d4_lstm_h0", &state_out),
        ("d4_lstm_c0", &state_cell),
        ("d4_lstm_wi", &w_in),
        ("d4_lstm_wo", &w_out),
        ("d4_lstm_b", &w_bias),
    ];
    for (name, tensor) in handles {
        graph.create_host_write(name, tensor).expect("host write");
    }
    graph.create_host_read("d4_lstm_y", &output).expect("host read output");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    let x: Vec<f32> = (0..numel(&input.shape().expect("shape")))
        .map(|i| 0.01 * i as f32)
        .collect();
    engine.write("d4_lstm_x", &x).expect("write input");
    engine.write("d4_lstm_h0", &zeros_like(&state_out)).expect("write h0");
    engine.write("d4_lstm_c0", &zeros_like(&state_cell)).expect("write c0");
    engine.write("d4_lstm_wi", &zeros_like(&w_in)).expect("write input weights");
    engine.write("d4_lstm_wo", &zeros_like(&w_out)).expect("write output weights");
    let biases = vec![BIAS as f32; numel(&w_bias.shape().expect("shape"))];
    engine.write("d4_lstm_b", &biases).expect("write biases");
    engine.run(0).expect("run");
    let mut got = vec![0.0_f32; STEPS * BATCH * HIDDEN];
    engine.read("d4_lstm_y", got.as_mut_slice()).expect("read output");
    drop(engine);
    device.detach().expect("detach");

    let s = 1.0 / (1.0 + (-BIAS).exp());
    let g = BIAS.tanh();
    let mut c = 0.0_f64;
    let mut expected = Vec::with_capacity(got.len());
    for _ in 0..STEPS {
        c = s * c + s * g;
        let h = (s * c.tanh()) as f32;
        expected.extend(std::iter::repeat_n(h, BATCH * HIDDEN));
    }
    for (i, (y, want)) in got.iter().zip(&expected).enumerate() {
        assert!((y - want).abs() <= LSTM_ABS_TOL, "lstm output[{i}]: device {y}, host {want}");
    }
}

/// GRU forward (D4). Input and recurrent weights are zero and every bias equals BIAS. The update
/// gate is then u = sigmoid(BIAS) and the candidate is c = tanh(BIAS). With h_0 = 0 the recurrence
/// h_t = u*h_{t-1} + (1-u)*c (Gru.hpp) gives h_t = c*(1 - u^t). Gate order is irrelevant.
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_gru_forward_bias_only_recurrence() {
    const STEPS: usize = 4;
    const BATCH: usize = 2;
    const INPUT_SIZE: usize = 2;
    const HIDDEN: usize = 3;
    const BIAS: f64 = 0.5;
    /// Device fp32 sigmoid/tanh over 4 recurrent steps vs fp64 host recurrence. Declared margin.
    const GRU_ABS_TOL: f32 = 1e-4;

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    popnn::add_codelets(&graph).expect("popnn codelets");

    let params = popnn::RnnParams::new::<f32>(BATCH, STEPS, &[INPUT_SIZE, HIDDEN]);
    let options = poplar::OptionFlags::new();
    let input = popnn::gru_create_input(&graph, &params, &options).expect("gru input");
    let state = popnn::gru_create_initial_state(&graph, &params, &options).expect("gru state");
    let weights = popnn::gru_create_weights(&graph, &params, &options).expect("gru weights");

    let mut program = Sequence::new(&graph).expect("sequence");
    let fwd = popnn::gru_fwd(&graph, &params, &state, &input, &weights, false, &mut program, &options)
        .expect("gru forward");
    let output = fwd.output();

    let (w_in, w_out, w_bias) = (weights.input(), weights.output(), weights.biases());
    let handles = [
        ("d4_gru_x", &input),
        ("d4_gru_h0", &state),
        ("d4_gru_wi", &w_in),
        ("d4_gru_wo", &w_out),
        ("d4_gru_b", &w_bias),
    ];
    for (name, tensor) in handles {
        graph.create_host_write(name, tensor).expect("host write");
    }
    graph.create_host_read("d4_gru_y", &output).expect("host read output");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    let x: Vec<f32> = (0..numel(&input.shape().expect("shape")))
        .map(|i| 0.01 * i as f32)
        .collect();
    engine.write("d4_gru_x", &x).expect("write input");
    engine.write("d4_gru_h0", &zeros_like(&state)).expect("write h0");
    engine.write("d4_gru_wi", &zeros_like(&w_in)).expect("write input weights");
    engine.write("d4_gru_wo", &zeros_like(&w_out)).expect("write recurrent weights");
    let biases = vec![BIAS as f32; numel(&w_bias.shape().expect("shape"))];
    engine.write("d4_gru_b", &biases).expect("write biases");
    engine.run(0).expect("run");
    let mut got = vec![0.0_f32; STEPS * BATCH * HIDDEN];
    engine.read("d4_gru_y", got.as_mut_slice()).expect("read output");
    drop(engine);
    device.detach().expect("detach");

    let u = 1.0 / (1.0 + (-BIAS).exp());
    let c = BIAS.tanh();
    let mut expected = Vec::with_capacity(got.len());
    for t in 1..=STEPS {
        let h = (c * (1.0 - u.powi(t as i32))) as f32;
        expected.extend(std::iter::repeat_n(h, BATCH * HIDDEN));
    }
    for (i, (y, want)) in got.iter().zip(&expected).enumerate() {
        assert!((y - want).abs() <= GRU_ABS_TOL, "gru output[{i}]: device {y}, host {want}");
    }
}

/// LayerNorm statistics (D4): acts [2, 4]; mean and invStdDev per batch row vs fp64 host reference.
/// Declared tolerances: STAT_ABS_TOL = 1e-4 (fp32 device vs fp64 host).
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_layer_norm_statistics_fp64() {
    const BATCH: usize = 2;
    const SIZE: usize = 4;
    const EPS: f32 = 1e-5;
    const STAT_ABS_TOL: f32 = 1e-4;
    let acts_host: [f32; BATCH * SIZE] = [0.5, -1.0, 2.0, 0.25, 3.0, 1.5, -0.5, 0.0];
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    popnn::add_codelets(&graph).expect("popnn codelets");
    let acts = graph.add_variable::<f32>("d4_ln_acts", &[BATCH, SIZE]).expect("acts");
    graph.set_tile_mapping(&acts, 0).expect("map acts");
    graph.create_host_write("d4_ln_acts", &acts).expect("host write acts");
    let mut program = Sequence::new(&graph).expect("sequence");
    let options = poplar::OptionFlags::new();
    let (mean, inv) = popnn::layer_norm_statistics::<f32>(&graph, &acts, EPS, false, false, &options, &mut program).expect("layer norm statistics");
    graph.create_host_read("d4_ln_mean", &mean).expect("host read mean");
    graph.create_host_read("d4_ln_inv", &inv).expect("host read inv");
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write("d4_ln_acts", &acts_host).expect("write acts");
    engine.run(0).expect("run");
    let mut mean_out = [0.0_f32; BATCH];
    let mut inv_out = [0.0_f32; BATCH];
    engine.read("d4_ln_mean", &mut mean_out).expect("read mean");
    engine.read("d4_ln_inv", &mut inv_out).expect("read inv");
    drop(engine);
    device.detach().expect("detach");
    for b in 0..BATCH {
        let row: Vec<f64> = acts_host[b * SIZE..(b + 1) * SIZE].iter().map(|&v| f64::from(v)).collect();
        let m = row.iter().sum::<f64>() / SIZE as f64;
        let var = row.iter().map(|v| (v - m).powi(2)).sum::<f64>() / SIZE as f64;
        let inv_ref = 1.0 / (var + f64::from(EPS)).sqrt();
        assert!((mean_out[b] - m as f32).abs() <= STAT_ABS_TOL, "mean[{b}] device {} host {m}", mean_out[b]);
        assert!((inv_out[b] - inv_ref as f32).abs() <= STAT_ABS_TOL, "inv[{b}] device {} host {inv_ref}", inv_out[b]);
    }
}

/// BatchNorm statistics (D4): acts [4, 3] (batch, channels); per-channel mean and invStdDev vs an
/// fp64 host reference with biased variance. Declared tolerance STAT_ABS_TOL = 1e-4 (fp32 device).
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_batch_norm_statistics_fp64() {
    const BATCH: usize = 4;
    const CHANNELS: usize = 3;
    const EPS: f32 = 1e-5;
    const STAT_ABS_TOL: f32 = 1e-4;
    let acts_host: [f32; BATCH * CHANNELS] = [0.5, -1.0, 2.0, 0.25, 3.0, 1.5, -0.5, 0.0, 1.0, 2.5, -2.0, 0.75];
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    popnn::add_codelets(&graph).expect("popnn codelets");
    let acts = graph.add_variable::<f32>("d4_bn_acts", &[BATCH, CHANNELS]).expect("acts");
    graph.set_tile_mapping(&acts, 0).expect("map acts");
    graph.create_host_write("d4_bn_acts", &acts).expect("host write acts");
    let mut program = Sequence::new(&graph).expect("sequence");
    let options = poplar::OptionFlags::new();
    let (mean, inv) = popnn::batch_norm_statistics::<f32>(&graph, &acts, EPS, false, false, &options, &mut program)
        .expect("batch norm statistics");
    graph.create_host_read("d4_bn_mean", &mean).expect("host read mean");
    graph.create_host_read("d4_bn_inv", &inv).expect("host read inv");
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write("d4_bn_acts", &acts_host).expect("write acts");
    engine.run(0).expect("run");
    let mut mean_out = [0.0_f32; CHANNELS];
    let mut inv_out = [0.0_f32; CHANNELS];
    engine.read("d4_bn_mean", &mut mean_out).expect("read mean");
    engine.read("d4_bn_inv", &mut inv_out).expect("read inv");
    drop(engine);
    device.detach().expect("detach");
    for c in 0..CHANNELS {
        let column: Vec<f64> = (0..BATCH).map(|b| f64::from(acts_host[b * CHANNELS + c])).collect();
        let m = column.iter().sum::<f64>() / BATCH as f64;
        let var = column.iter().map(|v| (v - m).powi(2)).sum::<f64>() / BATCH as f64;
        let inv_ref = 1.0 / (var + f64::from(EPS)).sqrt();
        assert!((mean_out[c] - m as f32).abs() <= STAT_ABS_TOL, "mean[{c}] device {} host {m}", mean_out[c]);
        assert!((inv_out[c] - inv_ref as f32).abs() <= STAT_ABS_TOL, "inv[{c}] device {} host {inv_ref}", inv_out[c]);
    }
}

/// Max pooling 2x2 with stride 2 (D4). Input [1, 1, 4, 4]; fp64 host reference. Max selection is
/// exact, so POOL_ABS_TOL = 1e-6 only covers readback.
#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_max_pool_2x2_fp64() {
    const POOL_ABS_TOL: f32 = 1e-6;
    let input_host: [f32; 16] = [0.3, -1.0, 2.0, 0.5, 1.5, 0.1, -0.2, 3.0, 0.7, 0.9, 4.0, -3.0, -0.5, 2.5, 1.0, 0.0];
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    popnn::add_codelets(&graph).expect("popnn codelets");
    let params = popnn::PoolParams::new::<f32>(popnn::PoolingType::Max, &[4_usize, 4], &[2_usize, 2], &[2_u32, 2], &[0_i32, 0], &[0_i32, 0], 1, 1);
    let input = graph.add_variable::<f32>("d4_pool_in", &[1, 1, 4, 4]).expect("input");
    graph.set_tile_mapping(&input, 0).expect("map input");
    graph.create_host_write("d4_pool_in", &input).expect("host write input");
    let mut program = Sequence::new(&graph).expect("sequence");
    let options = poplar::OptionFlags::new();
    let out = popnn::pool(&graph, &params, &input, &options, &mut program).expect("max pool");
    graph.create_host_read("d4_pool_out", &out).expect("host read output");
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write("d4_pool_in", &input_host).expect("write input");
    engine.run(0).expect("run");
    let mut got = [0.0_f32; 4];
    engine.read("d4_pool_out", &mut got).expect("read output");
    drop(engine);
    device.detach().expect("detach");
    for oy in 0..2 {
        for ox in 0..2 {
            let mut want = f64::NEG_INFINITY;
            for dy in 0..2 {
                for dx in 0..2 {
                    want = want.max(f64::from(input_host[(2 * oy + dy) * 4 + 2 * ox + dx]));
                }
            }
            let i = oy * 2 + ox;
            assert!((got[i] - want as f32).abs() <= POOL_ABS_TOL, "max pool[{i}] device {} host {want}", got[i]);
        }
    }
}

/// Single-frame CTC with one matching label should equal its negative log probability.
const CTC_LOSS_ABS_TOL: f32 = 1e-4;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_ctc_loss_single_frame() {
    const DATA: [f32; 2] = [-4.605_17, -0.010_050_336];
    const LABELS: [i32; 1] = [1];
    const LENGTHS: [u32; 1] = [1];

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    popnn::add_codelets(&graph).expect("popnn codelets");
    let options = poplar::OptionFlags::new();
    let plan = popnn::ctc_loss_plan::<f32, f32>(&graph, 1, 1, 1, 2, &options).expect("CTC plan");
    let data = popnn::ctc_create_data_input::<f32>(&graph, 1, 1, 2, &plan).expect("CTC data");
    let labels = popnn::ctc_create_labels_input::<i32>(&graph, 1, 1, &plan).expect("CTC labels");
    let data_lengths = graph.add_variable::<u32>("d4_ctc_data_lengths", &[1]).expect("data lengths");
    let label_lengths = graph.add_variable::<u32>("d4_ctc_label_lengths", &[1]).expect("label lengths");
    for tensor in [&data_lengths, &label_lengths] {
        graph.set_tile_mapping(tensor, 0).expect("map lengths");
    }
    graph.create_host_write("d4_ctc_data", &data).expect("write data");
    graph.create_host_write("d4_ctc_labels", &labels).expect("write labels");
    graph.create_host_write("d4_ctc_data_lengths", &data_lengths).expect("write data lengths");
    graph.create_host_write("d4_ctc_label_lengths", &label_lengths).expect("write label lengths");

    let mut program = Sequence::new(&graph).expect("sequence");
    let (loss, _) = popnn::ctc_loss::<f32>(
        &graph, &data, &labels, &data_lengths, &label_lengths, &mut program, 0, &plan,
        false, false, &options,
    ).expect("CTC loss");
    graph.create_host_read("d4_ctc_loss", &loss).expect("read loss");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write("d4_ctc_data", &DATA).expect("write data");
    engine.write("d4_ctc_labels", &LABELS).expect("write labels");
    engine.write("d4_ctc_data_lengths", &LENGTHS).expect("write data lengths");
    engine.write("d4_ctc_label_lengths", &LENGTHS).expect("write label lengths");
    engine.run(0).expect("run");
    let mut got = [0.0_f32; 1];
    engine.read("d4_ctc_loss", &mut got).expect("read loss");
    drop(engine);
    device.detach().expect("detach");

    let expected = -f64::from(DATA[1]);
    assert!((got[0] - expected as f32).abs() <= CTC_LOSS_ABS_TOL,
        "CTC loss {}, expected {expected}", got[0]);
}

/// Declared fp32 margin for the zero-gradient LSTM bwd+WU reference case.
const LSTM_BWD_WU_ABS_TOL: f32 = 1e-4;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_lstm_bwd_with_wu_zero_gradient() {
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    poplar::poplin::add_codelets(&graph).expect("poplin codelets");
    popnn::add_codelets(&graph).expect("popnn codelets");

    let params = popnn::RnnParams::new::<f32>(1, 1, &[1, 1]);
    let options = poplar::OptionFlags::new();
    let input = popnn::lstm_create_input(&graph, &params, &options).expect("input");
    let initial = popnn::lstm_create_initial_state(&graph, &params, &options).expect("initial state");
    let weights = popnn::lstm_create_weights(&graph, &params, &options).expect("weights");
    let mut weights_grad = popnn::lstm_create_weights(&graph, &params, &options).expect("weight gradients");
    let mut input_grad = graph.add_variable::<f32>("d4_lstm_bwd_input_grad", &[1, 1, 1]).expect("input grad");
    let output_grad = graph.add_variable::<f32>("d4_lstm_bwd_output_grad", &[1, 1, 1]).expect("output grad");
    graph.set_tile_mapping(&input_grad, 0).expect("map input grad");
    graph.set_tile_mapping(&output_grad, 0).expect("map output grad");

    let input_handle = weights.input();
    let output_handle = weights.output();
    let bias_handle = weights.biases();
    let grad_input_handle = weights_grad.input();
    let grad_output_handle = weights_grad.output();
    let grad_bias_handle = weights_grad.biases();
    let initial_output = initial.output();
    let initial_cell = initial.cell_state();
    for (name, tensor) in [
        ("d4_lstm_bwd_input", &input),
        ("d4_lstm_bwd_initial_output", &initial_output),
        ("d4_lstm_bwd_initial_cell", &initial_cell),
        ("d4_lstm_bwd_weights_input", &input_handle),
        ("d4_lstm_bwd_weights_output", &output_handle),
        ("d4_lstm_bwd_weights_bias", &bias_handle),
        ("d4_lstm_bwd_grad_weights_input", &grad_input_handle),
        ("d4_lstm_bwd_grad_weights_output", &grad_output_handle),
        ("d4_lstm_bwd_grad_weights_bias", &grad_bias_handle),
        ("d4_lstm_bwd_output_grad", &output_grad),
    ] {
        graph.create_host_write(name, tensor).expect("host write");
    }

    let mut program = Sequence::new(&graph).expect("sequence");
    let fwd = popnn::lstm_fwd(
        &graph, &params, &initial, &input, &weights, true, &mut program, &options,
    ).expect("forward");
    let output = fwd.output();
    let intermediates = fwd.intermediates().expect("intermediates");
    let initial_grad = popnn::lstm_bwd_with_wu(
        &graph, &params, &mut program, &initial, &intermediates, &weights,
        &input, &output, &output_grad, None, Some(&mut input_grad), &mut weights_grad,
        &options, None,
    ).expect("backward with weight update");
    let state_output = initial_grad.output();
    let state_cell = initial_grad.cell_state();
    for (name, tensor) in [
        ("d4_lstm_bwd_state_output", &state_output),
        ("d4_lstm_bwd_state_cell", &state_cell),
        ("d4_lstm_bwd_input_grad_read", &input_grad),
        ("d4_lstm_bwd_grad_input_read", &grad_input_handle),
        ("d4_lstm_bwd_grad_output_read", &grad_output_handle),
        ("d4_lstm_bwd_grad_bias_read", &grad_bias_handle),
    ] {
        graph.create_host_read(name, tensor).expect("host read");
    }

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    for (handle, tensor) in [
        ("d4_lstm_bwd_input", &input),
        ("d4_lstm_bwd_initial_output", &initial_output),
        ("d4_lstm_bwd_initial_cell", &initial_cell),
        ("d4_lstm_bwd_weights_input", &input_handle),
        ("d4_lstm_bwd_weights_output", &output_handle),
        ("d4_lstm_bwd_weights_bias", &bias_handle),
        ("d4_lstm_bwd_grad_weights_input", &grad_input_handle),
        ("d4_lstm_bwd_grad_weights_output", &grad_output_handle),
        ("d4_lstm_bwd_grad_weights_bias", &grad_bias_handle),
        ("d4_lstm_bwd_output_grad", &output_grad),
    ] {
        let zeros = vec![0.0_f32; tensor.shape().expect("shape").iter().product()];
        engine.write(handle, &zeros).expect("write zero");
    }
    engine.run(0).expect("run");
    for handle in [
        "d4_lstm_bwd_state_output", "d4_lstm_bwd_state_cell", "d4_lstm_bwd_input_grad_read",
        "d4_lstm_bwd_grad_input_read", "d4_lstm_bwd_grad_output_read", "d4_lstm_bwd_grad_bias_read",
    ] {
        let mut values = [0.0_f32; 1];
        engine.read(handle, &mut values).expect("read");
        assert!(values[0].is_finite(), "{handle} must be finite");
        assert!(values[0].abs() <= LSTM_BWD_WU_ABS_TOL, "{handle} = {}", values[0]);
    }
    drop(engine);
    device.detach().expect("detach");
}

/// Declared fp32 margin for the ReLU identity case in the recurrent iterate path.
const RECURRENT_IDENTITY_ABS_TOL: f32 = 1e-4;

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d4_recurrent_forward_iterate_relu_identity() {
    const INPUT: [f32; 4] = [0.25, 1.5, 0.75, 2.0];
    const ZERO_MATRIX: [f32; 4] = [0.0; 4];
    const ZERO_BIAS: [f32; 2] = [0.0; 2];
    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");
    let graph = Graph::new(&device).expect("graph");
    popops::add_codelets(&graph).expect("popops codelets");
    poplar::poplin::add_codelets(&graph).expect("poplin codelets");
    popnn::add_codelets(&graph).expect("popnn codelets");
    let feedforward = graph.add_variable::<f32>("d4_rec_feedforward", &[2, 2]).expect("feedforward");
    let initial_state = graph.add_variable::<f32>("d4_rec_initial_state", &[2, 2]).expect("initial state");
    let feedback_weights = graph.add_variable::<f32>("d4_rec_feedback", &[2, 2]).expect("feedback weights");
    let biases = graph.add_variable::<f32>("d4_rec_biases", &[2]).expect("biases");
    for tensor in [&feedforward, &initial_state, &feedback_weights, &biases] {
        graph.set_tile_mapping(tensor, 0).expect("tile mapping");
    }
    graph.create_host_write("d4_rec_feedforward", &feedforward).expect("write feedforward");
    graph.create_host_write("d4_rec_initial_state", &initial_state).expect("write initial state");
    graph.create_host_write("d4_rec_feedback", &feedback_weights).expect("write feedback");
    graph.create_host_write("d4_rec_biases", &biases).expect("write biases");

    let mut program = Sequence::new(&graph).expect("sequence");
    let output = popnn::recurrent::forward_iterate::<f32>(
        &graph, &feedforward, &initial_state, &feedback_weights, &biases,
        &mut program, NonLinearity::Relu as u8, true, None,
    ).expect("forward iterate");
    graph.create_host_read("d4_rec_output", &output).expect("read output");
    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write("d4_rec_feedforward", &INPUT).expect("write feedforward");
    engine.write("d4_rec_initial_state", &ZERO_MATRIX).expect("write initial state");
    engine.write("d4_rec_feedback", &ZERO_MATRIX).expect("write feedback");
    engine.write("d4_rec_biases", &ZERO_BIAS).expect("write biases");
    engine.run(0).expect("run");
    let mut got = [0.0_f32; 4];
    engine.read("d4_rec_output", &mut got).expect("read output");
    drop(engine);
    device.detach().expect("detach");
    for (index, (&actual, &expected)) in got.iter().zip(&INPUT).enumerate() {
        assert!(actual.is_finite(), "output[{index}] is not finite: {actual}");
        assert!((actual - expected).abs() <= RECURRENT_IDENTITY_ABS_TOL,
            "output[{index}]={actual}, expected {expected}");
    }
}

/// Compile-only coverage of the `popnn::rnn::Rnn` callback overloads. Never called, so nothing runs on a device.
#[allow(dead_code)]
fn rnn_callback_apis_compile(graph: &Graph, seq: &mut Sequence, interim: &Tensor) -> Result<(), Error> {
    use poplar::callback::{GraphRef, SequenceRef};
    use poplar::popnn::rnn_loop::{self, GatherBodyType, LoopBodyType, RnnBatchwiseFlags, RnnLoopParams, RnnSlice, TimeStepState};
    use poplar::{OptionFlags, TensorList};
    let params = RnnLoopParams::new::<f32>(1, 2, &[4])?;
    let empty = TensorList::new()?;
    let mut options = OptionFlags::new();
    let g = graph.clone();
    let loop_fn: LoopBodyType = Box::new(move |_g: &mut GraphRef<'_>, _time: &TimeStepState, _flags: &RnnBatchwiseFlags, _state: &mut TensorList, _slice: &RnnSlice, _created: &mut TensorList, _init: Option<SequenceRef<'_>>, _debug: &str| Sequence::new(&g));
    let out = rnn_loop::rnn(graph, &params, false, &empty, None, &empty, None, true, &empty, &empty, seq, loop_fn, 1, &mut options, "rnn")?;
    let _ = (out.outputs.len()?, out.interim_out.is_some());
    let g = graph.clone();
    let loop_fn: LoopBodyType = Box::new(move |_g: &mut GraphRef<'_>, _time: &TimeStepState, _flags: &RnnBatchwiseFlags, _state: &mut TensorList, _slice: &RnnSlice, _created: &mut TensorList, _init: Option<SequenceRef<'_>>, _debug: &str| Sequence::new(&g));
    let g = graph.clone();
    let gather_fn: GatherBodyType = Box::new(move |_g: &mut GraphRef<'_>, _slice: &RnnSlice, _steps: u32, _init: Option<SequenceRef<'_>>, _debug: &str| Sequence::new(&g));
    let _ = rnn_loop::rnn_with_gather(graph, &params, &empty, None, &empty, interim, 1, seq, loop_fn, &empty, gather_fn, 1, 1, &mut options, "rnn_gather")?;
    Ok(())
}
