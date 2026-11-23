//! PopRand bridge. Core types are re-imported from the core `ffi`
//! module. Element types cross as the core `u8` codes (`poplar_shim::element_type`).

#[cxx::bridge(namespace = "poplar_shim::poprand")]
pub mod ffi {
    unsafe extern "C++" {
        include!("error.h");
        include!("poprand.h");

        #[namespace = "poplar"]
        type Graph = crate::ffi::Graph;
        #[namespace = "poplar"]
        type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar::program"]
        type Sequence = crate::ffi::Sequence;

        fn add_codelets(graph: Pin<&mut Graph>) -> Result<()>;
        fn set_seed(graph: Pin<&mut Graph>, master_seed: &Tensor, seed_modifier: u32, seq: Pin<&mut Sequence>) -> Result<()>;
        fn uniform_seeded(
            graph: Pin<&mut Graph>,
            seed: &Tensor,
            seed_modifier: u32,
            reference: &Tensor,
            element_code: u8,
            min_val: f64,
            max_val: f64,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn uniform_unseeded(
            graph: Pin<&mut Graph>,
            seed_modifier: u32,
            reference: &Tensor,
            element_code: u8,
            min_val: f64,
            max_val: f64,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn normal_seeded(
            graph: Pin<&mut Graph>,
            seed: &Tensor,
            seed_modifier: u32,
            reference: &Tensor,
            element_code: u8,
            mean: f64,
            std_dev: f64,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn normal_unseeded(
            graph: Pin<&mut Graph>,
            seed_modifier: u32,
            reference: &Tensor,
            element_code: u8,
            mean: f64,
            std_dev: f64,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn dropout_seeded(graph: Pin<&mut Graph>, seed: &Tensor, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn dropout_unseeded(graph: Pin<&mut Graph>, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn dropout_clone_seeded(graph: Pin<&mut Graph>, seed: &Tensor, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, output_clones_ref: bool, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn dropout_clone_unseeded(graph: Pin<&mut Graph>, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, output_clones_ref: bool, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn shaped_dropout_seeded(graph: Pin<&mut Graph>, seed: &Tensor, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn shaped_dropout_unseeded(graph: Pin<&mut Graph>, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn log_uniform_seeded(graph: Pin<&mut Graph>, seed: &Tensor, seed_modifier: u32, reference: &Tensor, element_code: u8, min_val: f64, max_val: f64, base: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn log_uniform_unseeded(graph: Pin<&mut Graph>, seed_modifier: u32, reference: &Tensor, element_code: u8, min_val: f64, max_val: f64, base: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn bernoulli_seeded(graph: Pin<&mut Graph>, seed: &Tensor, seed_modifier: u32, reference: &Tensor, element_code: u8, prob: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn bernoulli_unseeded(graph: Pin<&mut Graph>, seed_modifier: u32, reference: &Tensor, element_code: u8, prob: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn truncated_normal_seeded(graph: Pin<&mut Graph>, seed: &Tensor, seed_modifier: u32, reference: &Tensor, element_code: u8, mean: f64, std_dev: f64, alpha: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn truncated_normal_unseeded(graph: Pin<&mut Graph>, seed_modifier: u32, reference: &Tensor, element_code: u8, mean: f64, std_dev: f64, alpha: f64, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
    }
}
