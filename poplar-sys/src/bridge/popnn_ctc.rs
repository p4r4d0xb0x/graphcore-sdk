#[cxx::bridge(namespace = "poplar_shim::popnn_ctc")]
pub mod ffi {
    unsafe extern "C++" {
        include!("error.h");
        include!("popnn_ctc.h");
        #[namespace = "poplar"]
        type Graph = crate::ffi::Graph;
        #[namespace = "poplar"]
        type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar"]
        type OptionFlags = crate::ffi::OptionFlags;
        #[namespace = "poplar::program"]
        type Sequence = crate::ffi::Sequence;
        type CtcPlan;
        type RoiAlignParams;
        type TensorPairHandle;
        type TensorTripleHandle;
        #[namespace = "poplar"]
        type ProfileValue = crate::bridge::poputil::ffi::ProfileValue;
        fn ctc_plan_new() -> Result<UniquePtr<CtcPlan>>;
        fn ctc_plan_move(plan: UniquePtr<CtcPlan>) -> Result<UniquePtr<CtcPlan>>;
        fn ctc_plan_assign(dst: Pin<&mut CtcPlan>, src: &CtcPlan) -> Result<()>;
        fn ctc_plan_move_assign(dst: Pin<&mut CtcPlan>, src: UniquePtr<CtcPlan>) -> Result<()>;
        fn ctc_plan_profile_value(plan: &CtcPlan) -> Result<UniquePtr<ProfileValue>>;
        fn ctc_plan_clone(plan: &CtcPlan) -> Result<UniquePtr<CtcPlan>>;
        fn ctc_plan_less(a: &CtcPlan, b: &CtcPlan) -> bool;
        fn ctc_plan_equal(a: &CtcPlan, b: &CtcPlan) -> bool;
        fn ctc_plan_not_equal(a: &CtcPlan, b: &CtcPlan) -> bool;
        fn ctc_plan_to_string(plan: &CtcPlan) -> Result<String>;
        fn ctc_loss_plan(graph: &Graph, input_type: u8, output_type: u8, batch: u32, time: u32, labels: u32, classes: u32, options: &OptionFlags) -> Result<UniquePtr<CtcPlan>>;
        fn ctc_inference_plan(graph: &Graph, input_type: u8, batch: u32, time: u32, classes: u32, beam: u32, options: &OptionFlags) -> Result<UniquePtr<CtcPlan>>;
        fn ctc_create_data(graph: Pin<&mut Graph>, typ: u8, batch: usize, time: usize, classes: usize, plan: &CtcPlan) -> Result<UniquePtr<Tensor>>;
        fn ctc_create_labels(graph: Pin<&mut Graph>, typ: u8, batch: usize, labels: usize, plan: &CtcPlan) -> Result<UniquePtr<Tensor>>;
        fn ctc_loss(graph: Pin<&mut Graph>, out_type: u8, data: &Tensor, labels: &Tensor, data_lengths: &Tensor, label_lengths: &Tensor, seq: Pin<&mut Sequence>, blank: u32, plan: &CtcPlan, logits: bool, gradient: bool, options: &OptionFlags) -> Result<UniquePtr<TensorPairHandle>>;
        fn ctc_decode(graph: Pin<&mut Graph>, data: &Tensor, lengths: &Tensor, seq: Pin<&mut Sequence>, blank: u32, beam: u32, paths: u32, plan: &CtcPlan, logits: bool, options: &OptionFlags) -> Result<UniquePtr<TensorTripleHandle>>;
        fn roi_params_new(sampling: usize, height: usize, width: usize, aligned: bool, scale: f32) -> Result<UniquePtr<RoiAlignParams>>;
        fn roi_align_fwd(graph: Pin<&mut Graph>, seq: Pin<&mut Sequence>, data: Pin<&mut Tensor>, rois: Pin<&mut Tensor>, indices: Pin<&mut Tensor>, params: &RoiAlignParams) -> Result<UniquePtr<Tensor>>;
        fn roi_align_grad(graph: Pin<&mut Graph>, seq: Pin<&mut Sequence>, data: Pin<&mut Tensor>, rois: Pin<&mut Tensor>, indices: Pin<&mut Tensor>, grad: Pin<&mut Tensor>, params: &RoiAlignParams) -> Result<UniquePtr<Tensor>>;
        fn tensor_pair_first(pair: &TensorPairHandle) -> UniquePtr<Tensor>;
        fn tensor_pair_second(pair: &TensorPairHandle) -> UniquePtr<Tensor>;
        fn tensor_triple_first(value: &TensorTripleHandle) -> UniquePtr<Tensor>;
        fn tensor_triple_second(value: &TensorTripleHandle) -> UniquePtr<Tensor>;
        fn tensor_triple_third(value: &TensorTripleHandle) -> UniquePtr<Tensor>;
    }
}
