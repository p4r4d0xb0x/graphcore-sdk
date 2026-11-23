#[cxx::bridge(namespace = "poplar_shim::popnn_recurrent")]
pub mod ffi {
    unsafe extern "C++" {
        include!("error.h");
        include!("popnn_recurrent.h");
        #[namespace = "poplar"]
        type Graph = crate::ffi::Graph;
        #[namespace = "poplar"]
        type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar"]
        type OptionFlags = crate::ffi::OptionFlags;
        #[namespace = "poplar::program"]
        type Sequence = crate::ffi::Sequence;
        type TensorPairHandle;
        #[namespace = "poplin"]
        type PlanningCache = crate::bridge::poplin::ffi::PlanningCache;
        #[namespace = "poplar_shim::poplin"]
        type MatMulPrePlanList = crate::bridge::poplin::ffi::MatMulPrePlanList;

        fn rnn_get_matmul_preplan_parameters(steps: usize, batch: usize, input: usize, output: usize, dtype: u8, partials: u8, inference: bool, has_ff: bool) -> Result<UniquePtr<MatMulPrePlanList>>;
        unsafe fn rnn_fwd_sequence(graph: Pin<&mut Graph>, seq: Pin<&mut Sequence>, init: &Tensor, weighted_in: *const Tensor, biases: &Tensor, ff_weights: &Tensor, fb_weights: &Tensor, prev_acts: &Tensor, nonlinearity: u8, partials: u8, inference: bool, cache: *mut PlanningCache) -> Result<UniquePtr<Tensor>>;
        unsafe fn rnn_bwd_sequence(graph: Pin<&mut Graph>, do_wu: bool, ignore_input_grad: bool, seq: Pin<&mut Sequence>, init: &Tensor, fwd: &Tensor, biases: &Tensor, ff_weights: &Tensor, fb_weights: &Tensor, out_grad: &Tensor, acts: &Tensor, nonlinearity: u8, partials: u8, cache: *mut PlanningCache) -> Result<UniquePtr<RnnBwdHandle>>;
        type RnnBwdHandle;
        fn rnn_bwd_input_grad(v: &RnnBwdHandle) -> UniquePtr<Tensor>;
        fn rnn_bwd_input_delta(v: &RnnBwdHandle) -> UniquePtr<Tensor>;
        fn rnn_bwd_feedback_delta(v: &RnnBwdHandle) -> UniquePtr<Tensor>;
        fn rnn_bwd_bias_delta(v: &RnnBwdHandle) -> UniquePtr<Tensor>;

        fn recurrent_fwd_flops(sequence: u32, batch: u32, input: u32, output: u32, inference: bool) -> u64;
        fn recurrent_bwd_flops(sequence: u32, batch: u32, input: u32, output: u32, inference: bool) -> u64;
        fn recurrent_wu_flops(sequence: u32, batch: u32, input: u32, output: u32) -> u64;
        fn recurrent_create_input(graph: Pin<&mut Graph>, steps: u32, batch: u32, input: u32, output: u32, data_type: u8, partials: u8, inference: bool, cache: usize) -> Result<UniquePtr<Tensor>>;
        fn recurrent_create_fwd_state(graph: Pin<&mut Graph>, data_type: u8, batch: u32, output: u32, seq: Pin<&mut Sequence>, init_state: bool, inference: bool, cache: usize) -> Result<UniquePtr<Tensor>>;
        fn recurrent_get_output(state: &Tensor) -> Result<UniquePtr<Tensor>>;
        fn recurrent_create_weights_input(graph: Pin<&mut Graph>, steps: u32, batch: u32, input: u32, output: u32, data_type: u8, partials: u8, inference: bool, cache: usize) -> Result<UniquePtr<Tensor>>;
        fn recurrent_create_weights_feedback(graph: Pin<&mut Graph>, batch: u32, output: u32, data_type: u8, partials: u8, inference: bool, cache: usize) -> Result<UniquePtr<Tensor>>;
        fn recurrent_forward_weight_input(graph: Pin<&mut Graph>, input: &Tensor, weights: &Tensor, seq: Pin<&mut Sequence>, partials: u8, inference: bool, cache: usize) -> Result<UniquePtr<Tensor>>;
        fn recurrent_forward_iterate(graph: Pin<&mut Graph>, feedforward: &Tensor, initial_state: &Tensor, feedback: &Tensor, biases: &Tensor, seq: Pin<&mut Sequence>, nonlinearity: u8, partials: u8, inference: bool, cache: usize) -> Result<UniquePtr<Tensor>>;
        fn recurrent_create_bwd_state(graph: Pin<&mut Graph>, data_type: u8, batch: u32, output: u32, seq: Pin<&mut Sequence>, cache: usize) -> Result<UniquePtr<Tensor>>;
        fn recurrent_backward_gradient_step(graph: Pin<&mut Graph>, next_grad: &Tensor, bwd_state: &Tensor, activation: &Tensor, input_weights: &Tensor, feedback_weights: &Tensor, seq: Pin<&mut Sequence>, nonlinearity: u8, partials: u8, cache: usize) -> Result<UniquePtr<TensorPairHandle>>;
        fn recurrent_backward_gradient_step_no_input(graph: Pin<&mut Graph>, next_grad: &Tensor, bwd_state: &Tensor, activation: &Tensor, feedback_weights: &Tensor, seq: Pin<&mut Sequence>, nonlinearity: u8, partials: u8, cache: usize) -> Result<UniquePtr<Tensor>>;
        fn recurrent_param_delta_update(graph: Pin<&mut Graph>, bwd_state: &Tensor, input: &Tensor, previous_output: &Tensor, input_delta: Pin<&mut Tensor>, feedback_delta: Pin<&mut Tensor>, bias_delta: Pin<&mut Tensor>, seq: Pin<&mut Sequence>, partials: u8, cache: usize) -> Result<()>;
        fn recurrent_pair_first(pair: &TensorPairHandle) -> UniquePtr<Tensor>;
        fn recurrent_pair_second(pair: &TensorPairHandle) -> UniquePtr<Tensor>;
    }
}
