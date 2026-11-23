//! PopNN bridge. Core types are re-imported from the core `ffi`
//! module, so a `Tensor` returned here is the same Rust type as a core `Tensor`. Enum arguments
//! cross as `u8` codes; the mapping lives in `shim/popnn.cc`.

#[path = "popnn_recurrent.rs"]
pub mod recurrent_ffi;

#[path = "popnn_ctc.rs"]
pub mod ctc_ffi;

#[cxx::bridge(namespace = "poplar_shim::popnn")]
pub mod ffi {
    extern "Rust" {
        fn run_popnn_rnn_loop_state(state: usize, graph: usize, time: usize, flags: usize, rnn_state: usize, slice: usize, created: usize, init_prog: usize, debug: &str) -> bool;
        fn take_popnn_rnn_loop_state(state: usize) -> usize;
        fn popnn_rnn_loop_state_error(state: usize) -> String;
        fn drop_popnn_rnn_loop_state(state: usize);
        fn run_popnn_rnn_gather_state(state: usize, graph: usize, slice: usize, steps_per_gather: u32, init_prog: usize, debug: &str) -> bool;
        fn take_popnn_rnn_gather_state(state: usize) -> usize;
        fn popnn_rnn_gather_state_error(state: usize) -> String;
        fn drop_popnn_rnn_gather_state(state: usize);
    }

    /// Shared POD for `popnn::pooling::PoolParams`. `pooling_type` is a PoolingType code (0 MAX,
    /// 1 AVG, 2 SUM); `data_type` is an element code.
    struct PoolParamsSpec {
        pooling_type: u8,
        input_field_shape: Vec<usize>,
        kernel_shape: Vec<usize>,
        stride: Vec<u32>,
        lower: Vec<i32>,
        upper: Vec<i32>,
        num_channels: usize,
        batch_size: usize,
        data_type: u8,
    }

    /// Shared POD for `popnn::LstmParams` / `popnn::GruParams`. `data_type` is an element code,
    /// `activation` / `recurrent_activation` are NonLinearity codes, `reset_after` is GRU only.
    struct RnnParamsSpec {
        data_type: u8,
        batch_size: usize,
        time_steps: usize,
        layer_sizes: Vec<usize>,
        activation: u8,
        recurrent_activation: u8,
        reset_after: bool,
    }

    unsafe extern "C++" {
        include!("error.h");
        include!("popnn.h");
        #[namespace = "poplar_shim::poplin"]
        type MatMulPrePlanList = crate::bridge::poplin::ffi::MatMulPrePlanList;

        #[namespace = "poplar"]
        type Graph = crate::ffi::Graph;
        #[namespace = "poplar"]
        type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar"]
        type OptionFlags = crate::ffi::OptionFlags;
        #[namespace = "poplar::program"]
        type Sequence = crate::ffi::Sequence;

        type RnnStateHandle;
        type RnnWeightsHandle;
        type RnnFwdHandle;
        type LstmTensorShapeParamsHandle;
        type GruTensorShapeParamsHandle;
        type GruBwdHandle;
        type GruBwdWithWuHandle;
        type RnnLoopParamsHandle; type RnnSliceHandle; type RnnBatchwiseFlagsHandle; type TimeStepStateHandle; type StateSequenceHandle;
        fn rnn_loop_params_new(code:u8,batch:usize,steps:usize,layers:&[usize])->Result<UniquePtr<RnnLoopParamsHandle>>; fn rnn_loop_params_new_variable(code:u8,batch:usize,steps:usize,var:&Tensor,layers:&[usize])->Result<UniquePtr<RnnLoopParamsHandle>>;
        fn rnn_loop_params_max_shards(p:&RnnLoopParamsHandle,g:&Graph)->Result<usize>; fn rnn_loop_params_input_bytes(p:&RnnLoopParamsHandle,g:&Graph)->Result<usize>; fn rnn_loop_params_output_bytes(p:&RnnLoopParamsHandle,g:&Graph)->Result<usize>; fn rnn_loop_params_variable(p:&RnnLoopParamsHandle)->bool; fn rnn_loop_params_batch_variable(p:&RnnLoopParamsHandle)->bool;
        fn rnn_loop_create_initial_state(g:Pin<&mut Graph>,p:&RnnLoopParamsHandle,output:bool,multiple:u32,shards:u32,debug:&str)->Result<UniquePtr<Tensor>>; fn rnn_loop_create_recurrent_tensor(g:Pin<&mut Graph>,p:&RnnLoopParamsHandle,size:u32,shards:u32,debug:&str)->Result<UniquePtr<Tensor>>; fn rnn_loop_create_input_tensor(g:Pin<&mut Graph>,p:&RnnLoopParamsHandle,shards:u32,debug:&str)->Result<UniquePtr<Tensor>>; fn rnn_loop_create_output_tensor(g:Pin<&mut Graph>,p:&RnnLoopParamsHandle,multiple:u32,shards:u32,debug:&str)->Result<UniquePtr<Tensor>>; fn rnn_loop_shift_tensor(g:Pin<&mut Graph>,p:&RnnLoopParamsHandle,base:&Tensor,single:&Tensor,seq:Pin<&mut Sequence>,shards:u32,debug:&str)->Result<UniquePtr<Tensor>>; fn rnn_loop_state_sequence_new(output:&Tensor,index:usize)->Result<UniquePtr<StateSequenceHandle>>;
        fn rnn_loop_slice_input(v:&RnnSliceHandle,index:usize)->Result<UniquePtr<Tensor>>; fn rnn_loop_slice_interim_in(v:&RnnSliceHandle)->UniquePtr<Tensor>; fn rnn_loop_slice_interim_out(v:&RnnSliceHandle)->UniquePtr<Tensor>; fn rnn_loop_slice_output(v:&RnnSliceHandle,index:usize)->Result<UniquePtr<Tensor>>; fn rnn_loop_flags_valid(v:&RnnBatchwiseFlagsHandle)->bool; fn rnn_loop_flags_mask(v:&RnnBatchwiseFlagsHandle)->UniquePtr<Tensor>; fn rnn_loop_flags_inverse(v:&RnnBatchwiseFlagsHandle)->UniquePtr<Tensor>; fn rnn_loop_time_begin(v:&TimeStepStateHandle)->UniquePtr<Tensor>; fn rnn_loop_time_counter(v:&TimeStepStateHandle)->UniquePtr<Tensor>; fn rnn_loop_time_variable_flag(v:&TimeStepStateHandle)->UniquePtr<Tensor>; fn rnn_loop_state_output(v:&StateSequenceHandle)->UniquePtr<Tensor>; fn rnn_loop_state_index(v:&StateSequenceHandle)->usize;


        fn add_codelets(graph: Pin<&mut Graph>) -> Result<()>;
        fn nonlinearity(graph: Pin<&mut Graph>, kind: u8, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nonlinearity_in_place(graph: Pin<&mut Graph>, kind: u8, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn log_softmax(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn log_softmax_in_place(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn calc_loss(
            graph: Pin<&mut Graph>,
            model_outputs: &Tensor,
            expected: &Tensor,
            loss: &Tensor,
            deltas: &Tensor,
            loss_type: u8,
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn calc_loss_scaled(
            graph: Pin<&mut Graph>,
            model_outputs: &Tensor,
            expected: &Tensor,
            loss: &Tensor,
            deltas: &Tensor,
            deltas_scale: &Tensor,
            model_output_scaling: &Tensor,
            loss_type: u8,
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;

        fn lstm_get_matmul_preplan_parameters(spec: &RnnParamsSpec, options: &OptionFlags) -> Result<UniquePtr<MatMulPrePlanList>>;
        fn lstm_tensor_shape_get_matmul_preplan_parameters(params: &LstmTensorShapeParamsHandle, options: &OptionFlags) -> Result<UniquePtr<MatMulPrePlanList>>;
        fn lstm_params_with_tensor_shape(spec: &RnnParamsSpec, time_steps: &Tensor) -> Result<UniquePtr<LstmTensorShapeParamsHandle>>;
        fn gru_params_with_tensor_shape(spec: &RnnParamsSpec, time_steps: &Tensor) -> Result<UniquePtr<GruTensorShapeParamsHandle>>;
        fn lstm_create_input(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn lstm_create_initial_state(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags) -> Result<UniquePtr<RnnStateHandle>>;
        fn lstm_create_weights(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags) -> Result<UniquePtr<RnnWeightsHandle>>;
        fn lstm_fwd(
            graph: Pin<&mut Graph>,
            spec: &RnnParamsSpec,
            state_init: &RnnStateHandle,
            input: &Tensor,
            weights: &RnnWeightsHandle,
            keep_intermediates: bool,
            seq: Pin<&mut Sequence>,
            options: &OptionFlags,
        ) -> Result<UniquePtr<RnnFwdHandle>>;

        fn gru_create_input(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn gru_create_initial_state(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn gru_create_weights(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags) -> Result<UniquePtr<RnnWeightsHandle>>;
        fn gru_fwd(
            graph: Pin<&mut Graph>,
            spec: &RnnParamsSpec,
            state_init: &Tensor,
            input: &Tensor,
            weights: &RnnWeightsHandle,
            keep_intermediates: bool,
            seq: Pin<&mut Sequence>,
            options: &OptionFlags,
        ) -> Result<UniquePtr<RnnFwdHandle>>;

        fn rnn_weights_input(weights: &RnnWeightsHandle) -> UniquePtr<Tensor>;
        fn rnn_weights_output(weights: &RnnWeightsHandle) -> UniquePtr<Tensor>;
        fn rnn_weights_biases(weights: &RnnWeightsHandle) -> UniquePtr<Tensor>;
        fn rnn_state_output(state: &RnnStateHandle) -> UniquePtr<Tensor>;
        fn rnn_state_cell(state: &RnnStateHandle) -> UniquePtr<Tensor>;
        fn rnn_fwd_output(fwd: &RnnFwdHandle) -> UniquePtr<Tensor>;
        fn rnn_fwd_has_cell_state(fwd: &RnnFwdHandle) -> bool;
        fn rnn_fwd_cell_state(fwd: &RnnFwdHandle) -> UniquePtr<Tensor>;
        fn rnn_fwd_has_intermediates(fwd: &RnnFwdHandle) -> bool;
        fn rnn_fwd_intermediates(fwd: &RnnFwdHandle) -> UniquePtr<Tensor>;
        fn nl_sigmoid(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nl_sigmoid_in_place(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn nl_relu(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nl_relu_in_place(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn nl_tanh(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nl_tanh_in_place(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn nl_gelu(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nl_gelu_in_place(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn nl_gelu_erf(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nl_gelu_erf_in_place(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn nl_swish(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nl_swish_in_place(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn nl_softmax(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nl_softmax_in_place(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn nl_softmax_stable(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nl_softmax_stable_in_place(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn nl_scaled_softmax_stable(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nl_scaled_softmax_stable_in_place(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        type TensorPairHandle;
        fn nonlinearity_as_string(kind: u8) -> Result<String>;
        fn nonlinearity_to_string(kind: u8) -> Result<String>;
        fn calc_accuracy(graph: Pin<&mut Graph>, model_outputs: &Tensor, expected: &Tensor, num_correct: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn calc_loss_accuracy(graph: Pin<&mut Graph>, model_outputs: &Tensor, expected: &Tensor, loss: &Tensor, deltas: &Tensor, num_correct: &Tensor, loss_type: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn calc_loss_accuracy_scaled(graph: Pin<&mut Graph>, model_outputs: &Tensor, expected: &Tensor, loss: &Tensor, deltas: &Tensor, deltas_scale: &Tensor, model_output_scaling: &Tensor, num_correct: &Tensor, loss_type: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn arg_max(graph: Pin<&mut Graph>, input: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn arg_min(graph: Pin<&mut Graph>, input: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn max_and_arg_max(graph: Pin<&mut Graph>, input: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn min_and_arg_min(graph: Pin<&mut Graph>, input: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn top_k(graph: Pin<&mut Graph>, input: &Tensor, k: u32, sort: bool, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn tensor_pair_first(pair: &TensorPairHandle) -> UniquePtr<Tensor>;
        fn tensor_pair_second(pair: &TensorPairHandle) -> UniquePtr<Tensor>;
        #[namespace = "poplar"]
        type ComputeSet = crate::ffi::ComputeSet;
        type ScaledTensorHandle;
        fn nonlinearity_in_place_on_set(graph: Pin<&mut Graph>, kind: u8, t: &Tensor, cs: Pin<&mut ComputeSet>) -> Result<()>;
        fn nonlinearity_in_place_scaled(graph: Pin<&mut Graph>, kind: u8, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<f32>;
        fn nonlinearity_in_place_scaled_on_set(graph: Pin<&mut Graph>, kind: u8, t: &Tensor, cs: Pin<&mut ComputeSet>) -> Result<f32>;
        fn nonlinearity_scaled(graph: Pin<&mut Graph>, kind: u8, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<ScaledTensorHandle>>;
        fn scaled_tensor(scaled: &ScaledTensorHandle) -> UniquePtr<Tensor>;
        fn scaled_scaling(scaled: &ScaledTensorHandle) -> f32;
        fn nonlinearity_input_gradient_on_set(graph: Pin<&mut Graph>, kind: u8, act: &Tensor, out_gradient: &Tensor, cs: Pin<&mut ComputeSet>) -> Result<UniquePtr<Tensor>>;
        fn nonlinearity_input_gradient(graph: Pin<&mut Graph>, kind: u8, act: &Tensor, out_gradient: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn nonlinearity_vertex_template_string(kind: u8) -> Result<String>;
        fn layer_norm_statistics(graph: Pin<&mut Graph>, acts: &Tensor, eps: f32, unbiased_var_estimate: bool, stable_algo: bool, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn layer_norm_whiten(graph: Pin<&mut Graph>, acts: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn layer_norm_normalise(graph: Pin<&mut Graph>, acts: &Tensor, gamma: &Tensor, beta: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn layer_norm_param_gradients(graph: Pin<&mut Graph>, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn layer_norm_param_gradients_whitened(graph: Pin<&mut Graph>, acts_whitened: &Tensor, grads_in: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn layer_norm_gradients(graph: Pin<&mut Graph>, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn layer_norm_gradients_whitened(graph: Pin<&mut Graph>, acts_whitened: &Tensor, grads_in: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn layer_norm_param_update(graph: Pin<&mut Graph>, gamma_delta: &Tensor, beta_delta: &Tensor, scale: f32, gamma: Pin<&mut Tensor>, beta: Pin<&mut Tensor>, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<()>;
        fn layer_norm_param_update_tensor_scale(graph: Pin<&mut Graph>, gamma_delta: &Tensor, beta_delta: &Tensor, scale: &Tensor, gamma: Pin<&mut Tensor>, beta: Pin<&mut Tensor>, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<()>;
        fn bn_statistics(graph: Pin<&mut Graph>, acts: &Tensor, eps: f32, unbiased_var_estimate: bool, stable_algo: bool, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn bn_whiten(graph: Pin<&mut Graph>, acts: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn bn_normalise(graph: Pin<&mut Graph>, acts: &Tensor, gamma: &Tensor, beta: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn bn_param_gradients(graph: Pin<&mut Graph>, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn bn_param_gradients_whitened(graph: Pin<&mut Graph>, acts_whitened: &Tensor, grads_in: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn bn_gradients(graph: Pin<&mut Graph>, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn bn_gradients_whitened(graph: Pin<&mut Graph>, acts_whitened: &Tensor, grads_in: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn bn_param_update(graph: Pin<&mut Graph>, gamma_delta: &Tensor, beta_delta: &Tensor, scale: f32, gamma: Pin<&mut Tensor>, beta: Pin<&mut Tensor>, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<()>;
        fn bn_param_update_tensor_scale(graph: Pin<&mut Graph>, gamma_delta: &Tensor, beta_delta: &Tensor, scale: &Tensor, gamma: Pin<&mut Tensor>, beta: Pin<&mut Tensor>, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<()>;
        fn gn_statistics(graph: Pin<&mut Graph>, acts: &Tensor, eps: f32, num_groups: u32, unbiased_var_estimate: bool, stable_algo: bool, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn gn_whiten(graph: Pin<&mut Graph>, acts: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn gn_normalise(graph: Pin<&mut Graph>, acts: &Tensor, gamma: &Tensor, beta: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn gn_param_gradients(graph: Pin<&mut Graph>, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn gn_param_gradients_whitened(graph: Pin<&mut Graph>, acts_whitened: &Tensor, grads_in: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn gn_gradients(graph: Pin<&mut Graph>, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn gn_gradients_whitened(graph: Pin<&mut Graph>, acts_whitened: &Tensor, grads_in: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn gn_param_update(graph: Pin<&mut Graph>, gamma_delta: &Tensor, beta_delta: &Tensor, scale: f32, gamma: Pin<&mut Tensor>, beta: Pin<&mut Tensor>, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<()>;
        fn gn_param_update_tensor_scale(graph: Pin<&mut Graph>, gamma_delta: &Tensor, beta_delta: &Tensor, scale: &Tensor, gamma: Pin<&mut Tensor>, beta: Pin<&mut Tensor>, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<()>;
        fn in_statistics(graph: Pin<&mut Graph>, acts: &Tensor, eps: f32, unbiased_var_estimate: bool, stable_algo: bool, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn in_whiten(graph: Pin<&mut Graph>, acts: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn in_normalise(graph: Pin<&mut Graph>, acts: &Tensor, gamma: &Tensor, beta: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn in_param_gradients(graph: Pin<&mut Graph>, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn in_param_gradients_whitened(graph: Pin<&mut Graph>, acts_whitened: &Tensor, grads_in: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;
        fn in_gradients(graph: Pin<&mut Graph>, acts: &Tensor, grads_in: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn in_gradients_whitened(graph: Pin<&mut Graph>, acts_whitened: &Tensor, grads_in: &Tensor, inv_std_dev: &Tensor, gamma: &Tensor, partials_code: u8, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn in_param_update(graph: Pin<&mut Graph>, gamma_delta: &Tensor, beta_delta: &Tensor, scale: f32, gamma: Pin<&mut Tensor>, beta: Pin<&mut Tensor>, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<()>;
        fn in_param_update_tensor_scale(graph: Pin<&mut Graph>, gamma_delta: &Tensor, beta_delta: &Tensor, scale: &Tensor, gamma: Pin<&mut Tensor>, beta: Pin<&mut Tensor>, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<()>;
        fn in_fwd_flops(num_channels: u64, acts_per_channel: u64, compute_stats: bool) -> u64;
        fn in_bwd_flops(num_channels: u64, acts_per_channel: u64) -> u64;
        fn in_wu_flops(num_channels: u64, acts_per_channel: u64) -> u64;
        fn norm_fwd_flops(statistics_size: usize, num_acts_elements: usize, compute_stats: bool) -> u64;
        fn norm_bwd_flops(statistics_size: usize, num_acts_elements: usize) -> u64;
        fn norm_wu_flops(params_size: usize, num_acts_elements: usize) -> u64;
        fn norm_create_gamma(graph: Pin<&mut Graph>, acts: &Tensor) -> Result<UniquePtr<Tensor>>;
        fn norm_create_beta(graph: Pin<&mut Graph>, acts: &Tensor) -> Result<UniquePtr<Tensor>>;
        fn norm_create_params(graph: Pin<&mut Graph>, acts: &Tensor) -> Result<UniquePtr<TensorPairHandle>>;
        fn bn_normalise_affine(graph: Pin<&mut Graph>, acts: &Tensor, combined_multiplicand: &Tensor, addend: &Tensor, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn pooling_as_string(kind: u8) -> Result<String>;
        fn pool_params_to_string(spec: &PoolParamsSpec) -> Result<String>;
        fn pool_output_field_shape(spec: &PoolParamsSpec) -> Result<Vec<usize>>;
        fn pool_fwd_flops(spec: &PoolParamsSpec) -> Result<u64>;
        fn pool_bwd_flops(spec: &PoolParamsSpec) -> Result<u64>;
        fn pool_fwd_perfect_cycle_count(graph: &Graph, spec: &PoolParamsSpec) -> Result<f64>;
        fn pool_bwd_perfect_cycle_count(graph: &Graph, spec: &PoolParamsSpec) -> Result<f64>;
        fn pool(graph: Pin<&mut Graph>, spec: &PoolParamsSpec, input: &Tensor, options: &OptionFlags, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn pool_input_gradient(graph: Pin<&mut Graph>, spec: &PoolParamsSpec, input: &Tensor, pooled: &Tensor, pooled_gradient: &Tensor, use_scaled_gradient: bool, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn pool_input_gradient_chans(graph: Pin<&mut Graph>, spec: &PoolParamsSpec, fwd_chans_per_group: u32, pooled_gradient: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn spatial_soft_max_2d(graph: Pin<&mut Graph>, fields: &Tensor, temperature: f32, disable_softmax: bool, seq: Pin<&mut Sequence>) -> Result<UniquePtr<TensorPairHandle>>;        #[namespace = "poplin"]
        type PlanningCache = crate::bridge::poplin::ffi::PlanningCache;
        fn lstm_default_cell_order() -> Vec<u8>;
        fn gru_default_cell_order() -> Vec<u8>;
        fn lstm_basic_cell_flops(spec: &RnnParamsSpec, pass: u8) -> u64;
        fn gru_basic_cell_flops(spec: &RnnParamsSpec, pass: u8) -> u64;
        fn lstm_create_initial_output(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags, cache_addr: usize) -> Result<UniquePtr<Tensor>>;
        fn lstm_create_initial_cell_state(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags, cache_addr: usize) -> Result<UniquePtr<Tensor>>;
        fn lstm_create_weights_kernel(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags, cache_addr: usize) -> Result<UniquePtr<TensorPairHandle>>;
        fn lstm_create_weights_biases(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags, cache_addr: usize) -> Result<UniquePtr<Tensor>>;
        fn gru_create_weights_kernel(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags, cache_addr: usize) -> Result<UniquePtr<TensorPairHandle>>;
        fn gru_create_weights_biases(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags, cache_addr: usize) -> Result<UniquePtr<Tensor>>;
        fn gru_create_attention(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;

        fn lstm_bwd_with_wu(
            graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>,
            fwd_state_init: &RnnStateHandle, fwd_intermediates: &Tensor,
            weights: &RnnWeightsHandle, input: &Tensor, output: &Tensor,
            output_grad: &Tensor, last_step_state_grad_addr: usize, input_grad_addr: usize,
            weights_grad: Pin<&mut RnnWeightsHandle>, options: &OptionFlags, cache_addr: usize,
        ) -> Result<UniquePtr<RnnStateHandle>>;
        fn lstm_state_get_as_tensor(state: &RnnStateHandle) -> UniquePtr<Tensor>;
        fn lstm_zero_initial_state(graph: Pin<&mut Graph>, state: &RnnStateHandle, seq: Pin<&mut Sequence>) -> Result<()>;
        fn lstm_bwd(
            graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>,
            fwd_state_init: &RnnStateHandle, fwd_intermediates: &Tensor,
            weights: &RnnWeightsHandle, input: &Tensor, output: &Tensor,
            output_grad: &Tensor, last_step_state_grad_addr: usize,
            input_grad_addr: usize, bwd_intermediates_addr: usize,
            options: &OptionFlags, cache_addr: usize,
        ) -> Result<UniquePtr<RnnStateHandle>>;
        fn lstm_wu(
            graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>,
            fwd_state_init: &RnnStateHandle, fwd_intermediates: &Tensor,
            bwd_intermediates: &Tensor, weights: &RnnWeightsHandle,
            input: &Tensor, output: &Tensor, options: &OptionFlags, cache_addr: usize,
        ) -> Result<UniquePtr<RnnWeightsHandle>>;
        fn au_gru_fwd(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, state_init: &Tensor, input: &Tensor, weights: &RnnWeightsHandle, keep_intermediates: bool, att_scores: &Tensor, seq: Pin<&mut Sequence>, options: &OptionFlags, cache: usize) -> Result<UniquePtr<RnnFwdHandle>>;
        fn au_gru_fwd_with_steps(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, state_init: &Tensor, input: &Tensor, real_steps: &Tensor, weights: &RnnWeightsHandle, keep_intermediates: bool, att_scores: &Tensor, seq: Pin<&mut Sequence>, options: &OptionFlags, cache: usize) -> Result<UniquePtr<RnnFwdHandle>>;
        fn gru_bwd(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>, fwd_init: &Tensor, fwd_intermediates: &Tensor, weights: &RnnWeightsHandle, input: &Tensor, output: &Tensor, grad_next: &Tensor, want_input_grad: bool, want_bwd_intermediates: bool, options: &OptionFlags, cache: usize) -> Result<UniquePtr<GruBwdHandle>>;
        fn gru_bwd_with_steps(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>, fwd_init: &Tensor, fwd_intermediates: &Tensor, weights: &RnnWeightsHandle, input: &Tensor, real_steps: &Tensor, output: &Tensor, grad_next: &Tensor, want_input_grad: bool, want_bwd_intermediates: bool, options: &OptionFlags, cache: usize) -> Result<UniquePtr<GruBwdHandle>>;
        fn au_gru_bwd(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>, fwd_init: &Tensor, fwd_intermediates: &Tensor, weights: &RnnWeightsHandle, input: &Tensor, output: &Tensor, grad_next: &Tensor, want_input_grad: bool, want_bwd_intermediates: bool, attentions: &Tensor, want_attentions_grad: bool, options: &OptionFlags, cache: usize) -> Result<UniquePtr<GruBwdHandle>>;
        fn au_gru_bwd_with_steps(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>, fwd_init: &Tensor, fwd_intermediates: &Tensor, weights: &RnnWeightsHandle, input: &Tensor, real_steps: &Tensor, output: &Tensor, grad_next: &Tensor, want_input_grad: bool, want_bwd_intermediates: bool, attentions: &Tensor, want_attentions_grad: bool, options: &OptionFlags, cache: usize) -> Result<UniquePtr<GruBwdHandle>>;
        fn gru_bwd_output_gradient(v: &GruBwdHandle) -> UniquePtr<Tensor>;
        fn gru_bwd_has_input_gradient(v: &GruBwdHandle) -> bool;
        fn gru_bwd_input_gradient(v: &GruBwdHandle) -> UniquePtr<Tensor>;
        fn gru_bwd_has_intermediates(v: &GruBwdHandle) -> bool;
        fn gru_bwd_intermediates(v: &GruBwdHandle) -> UniquePtr<Tensor>;
        fn gru_bwd_has_attention_gradient(v: &GruBwdHandle) -> bool;
        fn gru_bwd_attention_gradient(v: &GruBwdHandle) -> UniquePtr<Tensor>;
        fn au_gru_wu(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>, fwd_init: &Tensor, fwd_intermediates: &Tensor, bwd_intermediates: &Tensor, weights: &RnnWeightsHandle, input: &Tensor, output: &Tensor, options: &OptionFlags, cache: usize) -> Result<UniquePtr<RnnWeightsHandle>>;
        fn gru_bwd_with_wu(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>, fwd_init: &Tensor, fwd_intermediates: &Tensor, weights: &RnnWeightsHandle, input: &Tensor, output: &Tensor, output_grad: &Tensor, want_input_grad: bool, options: &OptionFlags, cache: usize) -> Result<UniquePtr<GruBwdWithWuHandle>>;
        fn gru_bwd_with_wu_steps(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>, fwd_init: &Tensor, fwd_intermediates: &Tensor, weights: &RnnWeightsHandle, input: &Tensor, real_steps: &Tensor, output: &Tensor, output_grad: &Tensor, want_input_grad: bool, options: &OptionFlags, cache: usize) -> Result<UniquePtr<GruBwdWithWuHandle>>;
        fn au_gru_bwd_with_wu(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>, fwd_init: &Tensor, fwd_intermediates: &Tensor, weights: &RnnWeightsHandle, input: &Tensor, output: &Tensor, output_grad: &Tensor, want_input_grad: bool, weights_grad: Pin<&mut RnnWeightsHandle>, attentions: &Tensor, want_attentions_grad: bool, options: &OptionFlags, cache: usize) -> Result<UniquePtr<GruBwdWithWuHandle>>;
        fn au_gru_bwd_with_wu_steps(graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>, fwd_init: &Tensor, fwd_intermediates: &Tensor, weights: &RnnWeightsHandle, input: &Tensor, real_steps: &Tensor, output: &Tensor, output_grad: &Tensor, want_input_grad: bool, weights_grad: Pin<&mut RnnWeightsHandle>, attentions: &Tensor, want_attentions_grad: bool, options: &OptionFlags, cache: usize) -> Result<UniquePtr<GruBwdWithWuHandle>>;
        fn gru_bwd_wu_output_gradient(v: &GruBwdWithWuHandle) -> UniquePtr<Tensor>;
        fn gru_bwd_wu_has_input_gradient(v: &GruBwdWithWuHandle) -> bool;
        fn gru_bwd_wu_input_gradient(v: &GruBwdWithWuHandle) -> UniquePtr<Tensor>;
        fn gru_bwd_wu_has_attention_gradient(v: &GruBwdWithWuHandle) -> bool;
        fn gru_bwd_wu_attention_gradient(v: &GruBwdWithWuHandle) -> UniquePtr<Tensor>;
        fn gru_bwd_wu_weights(v: &GruBwdWithWuHandle) -> UniquePtr<RnnWeightsHandle>;

        fn batch_norm_distributed_statistics(graph_address: usize, acts: &Tensor, eps: f32, seq: Pin<&mut Sequence>, unbiased: bool, callback_state: usize, norm_batch_size: u32, stable: bool, partials: u8, options: &OptionFlags) -> Result<UniquePtr<TensorPairHandle>>;
        fn batch_norm_distributed_gradients(graph_address: usize, acts: &Tensor, grads: &Tensor, inv_std: &Tensor, gamma: &Tensor, seq: Pin<&mut Sequence>, callback_state: usize, norm_batch_size: u32, partials: u8, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn batch_norm_distributed_gradients_with_mean(graph_address: usize, acts: &Tensor, grads: &Tensor, mean: &Tensor, inv_std: &Tensor, gamma: &Tensor, seq: Pin<&mut Sequence>, callback_state: usize, norm_batch_size: u32, partials: u8, options: &OptionFlags) -> Result<UniquePtr<Tensor>>;
        fn gru_wu(
            graph: Pin<&mut Graph>, spec: &RnnParamsSpec, seq: Pin<&mut Sequence>,
            fwd_output_init: &Tensor, fwd_intermediates: &Tensor,
            bwd_intermediates: &Tensor, weights: &RnnWeightsHandle,
            input: &Tensor, output: &Tensor, options: &OptionFlags, cache_addr: usize,
        ) -> Result<UniquePtr<RnnWeightsHandle>>;

    }
    unsafe extern "C++" {
        // popnn::rnn::Rnn callback overloads (Rnn.hpp:304/357). Addresses of 0 mean "absent"
        // (StateSequence, interimIn); `graph_address` is the root Graph passed with no Rust borrow held.
        #[namespace = "poplar_shim"]
        type TensorList = crate::ffi::TensorList;
        type RnnLoopResultHandle;
        fn rnn_loop_slice_from_address(address: usize) -> Result<UniquePtr<RnnSliceHandle>>;
        fn rnn_loop_flags_from_address(address: usize) -> Result<UniquePtr<RnnBatchwiseFlagsHandle>>;
        fn rnn_loop_time_from_address(address: usize) -> Result<UniquePtr<TimeStepStateHandle>>;
        fn rnn_loop_vector_to_list(address: usize) -> Result<UniquePtr<TensorList>>;
        fn rnn_loop_list_to_vector(address: usize, list: &TensorList) -> Result<()>;
        fn rnn_loop_run(graph_address: usize, params: &RnnLoopParamsHandle, reverse: bool, init_state: &TensorList, state_sequence_address: usize, inputs: &TensorList, interim_in_address: usize, want_interim_out: bool, outputs: &TensorList, created: &TensorList, seq: Pin<&mut Sequence>, loop_state: usize, num_shards: u32, options: Pin<&mut OptionFlags>, debug: &str) -> Result<UniquePtr<RnnLoopResultHandle>>;
        fn rnn_loop_run_gather(graph_address: usize, params: &RnnLoopParamsHandle, init_state: &TensorList, state_sequence_address: usize, inputs: &TensorList, interim_in: &Tensor, num_temps: u32, seq: Pin<&mut Sequence>, loop_state: usize, gather_inputs: &TensorList, gather_state: usize, num_shards: u32, steps_per_gather: u32, options: Pin<&mut OptionFlags>, debug: &str) -> Result<UniquePtr<RnnLoopResultHandle>>;
        fn rnn_loop_result_outputs(result: &RnnLoopResultHandle) -> Result<UniquePtr<TensorList>>;
        fn rnn_loop_result_has_interim_out(result: &RnnLoopResultHandle) -> bool;
        fn rnn_loop_result_interim_out(result: &RnnLoopResultHandle) -> Result<UniquePtr<Tensor>>;
    }
    impl UniquePtr<RnnLoopResultHandle> {}
    impl UniquePtr<RnnSliceHandle> {}
    impl UniquePtr<RnnBatchwiseFlagsHandle> {}
    impl UniquePtr<TimeStepStateHandle> {}
}

fn rnn_callback_panic_message(payload: Box<dyn std::any::Any + Send>, fallback: &str) -> String {
    payload.downcast_ref::<String>().cloned().or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned())).unwrap_or_else(|| fallback.to_owned())
}

/// `popnn::rnn::LoopBodyType` (Rnn.hpp:234): (graph, time, flags, state vector, slice, created vector,
/// initProg or 0, debug path) addresses -> owned `Sequence` pointer.
pub type PopnnRnnLoopCallback = Box<dyn FnMut(usize, usize, usize, usize, usize, usize, usize, &str) -> Result<usize, String>>;
struct PopnnRnnLoopState { callback: PopnnRnnLoopCallback, result: Option<usize>, error: Option<String> }
pub fn leak_popnn_rnn_loop_state(callback: PopnnRnnLoopCallback) -> usize {
    Box::into_raw(Box::new(PopnnRnnLoopState { callback, result: None, error: None })) as usize
}
#[allow(clippy::too_many_arguments)]
fn run_popnn_rnn_loop_state(state: usize, graph: usize, time: usize, flags: usize, rnn_state: usize, slice: usize, created: usize, init_prog: usize, debug: &str) -> bool {
    let state = unsafe { &mut *(state as *mut PopnnRnnLoopState) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.callback)(graph, time, flags, rnn_state, slice, created, init_prog, debug))) {
        Ok(Ok(result)) => { state.result = Some(result); true }
        Ok(Err(error)) => { state.error = Some(error); false }
        Err(payload) => { state.error = Some(rnn_callback_panic_message(payload, "Rnn loop body panicked")); false }
    }
}
fn take_popnn_rnn_loop_state(state: usize) -> usize { unsafe { &mut *(state as *mut PopnnRnnLoopState) }.result.take().unwrap_or(0) }
fn popnn_rnn_loop_state_error(state: usize) -> String { unsafe { &*(state as *const PopnnRnnLoopState) }.error.clone().unwrap_or_else(|| "Rnn loop body failed".to_owned()) }
fn drop_popnn_rnn_loop_state(state: usize) { drop(unsafe { Box::from_raw(state as *mut PopnnRnnLoopState) }); }

/// `popnn::rnn::GatherBodyType` (Rnn.hpp:251): (graph, slice, stepsPerGather, initProg or 0, debug path)
/// -> owned `Sequence` pointer.
pub type PopnnRnnGatherCallback = Box<dyn FnMut(usize, usize, u32, usize, &str) -> Result<usize, String>>;
struct PopnnRnnGatherState { callback: PopnnRnnGatherCallback, result: Option<usize>, error: Option<String> }
pub fn leak_popnn_rnn_gather_state(callback: PopnnRnnGatherCallback) -> usize {
    Box::into_raw(Box::new(PopnnRnnGatherState { callback, result: None, error: None })) as usize
}
fn run_popnn_rnn_gather_state(state: usize, graph: usize, slice: usize, steps_per_gather: u32, init_prog: usize, debug: &str) -> bool {
    let state = unsafe { &mut *(state as *mut PopnnRnnGatherState) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.callback)(graph, slice, steps_per_gather, init_prog, debug))) {
        Ok(Ok(result)) => { state.result = Some(result); true }
        Ok(Err(error)) => { state.error = Some(error); false }
        Err(payload) => { state.error = Some(rnn_callback_panic_message(payload, "Rnn gather body panicked")); false }
    }
}
fn take_popnn_rnn_gather_state(state: usize) -> usize { unsafe { &mut *(state as *mut PopnnRnnGatherState) }.result.take().unwrap_or(0) }
fn popnn_rnn_gather_state_error(state: usize) -> String { unsafe { &*(state as *const PopnnRnnGatherState) }.error.clone().unwrap_or_else(|| "Rnn gather body failed".to_owned()) }
fn drop_popnn_rnn_gather_state(state: usize) { drop(unsafe { Box::from_raw(state as *mut PopnnRnnGatherState) }); }
