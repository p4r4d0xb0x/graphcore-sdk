//! PopOps bridge. Core types are re-imported from the core `ffi` module, so a
//! `Tensor` returned here is the same Rust type as a `Tensor` created in core.

#[cxx::bridge(namespace = "poplar_shim::popops")]
pub mod ffi {
    unsafe extern "C++" {
        include!("error.h");
        include!("popops.h");

        #[namespace = "poplar"]
        type Graph = crate::ffi::Graph;
        #[namespace = "poplar"]
        type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar::program"]
        type Sequence = crate::ffi::Sequence;
        #[namespace = "poplar_shim"]
        type TensorList = crate::ffi::TensorList;

        fn add_codelets(graph: Pin<&mut Graph>) -> Result<()>;
        fn add(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn add_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn add_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn add_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn add_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn add_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn add_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn add_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn cast(
            graph: Pin<&mut Graph>,
            src: &Tensor,
            dst_code: u8,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn reduce(
            graph: Pin<&mut Graph>,
            input: &Tensor,
            out_code: u8,
            dims: &[usize],
            op_code: u8,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn scaled_add_to(
            graph: Pin<&mut Graph>,
            a: &Tensor,
            scale_a: f32,
            b: &Tensor,
            scale_b: f32,
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;

        fn zero(graph: Pin<&mut Graph>, t: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn fill_f32(graph: Pin<&mut Graph>, t: &Tensor, value: f32, seq: Pin<&mut Sequence>) -> Result<()>;
        // `order_code`: 0 NONE, 1 ASCENDING, 2 DESCENDING (see popops.cc).
        fn top_k(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            k: u32,
            largest: bool,
            order_code: u8,
            stable: bool,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_top_k_input(
            graph: Pin<&mut Graph>,
            type_code: u8,
            shape: &[usize],
            k: u32,
            largest: bool,
            order_code: u8,
            stable: bool,
        ) -> Result<UniquePtr<Tensor>>;
        fn dynamic_slice(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            offset: &Tensor,
            dims: &[usize],
            sizes: &[usize],
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn dynamic_update(
            graph: Pin<&mut Graph>,
            t: &Tensor,
            s: &Tensor,
            offset: &Tensor,
            dims: &[usize],
            sizes: &[usize],
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn create_sliceable_tensor(
            graph: Pin<&mut Graph>,
            type_code: u8,
            shape: &[usize],
            dims: &[usize],
            sizes: &[usize],
            min_grain_size: usize,
        ) -> Result<UniquePtr<Tensor>>;
        fn check_types(element_type_code: u8, value: &[u8], value_type_code: u8) -> Result<()>;
        fn convert_variance(
            graph: Pin<&mut Graph>, direction: u8, src: &Tensor, epsilon: &Tensor,
            dst_type_code: u8, seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn convert_variance_default(
            graph: Pin<&mut Graph>, direction: u8, src: &Tensor, epsilon: &Tensor,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn convert_variance_f32_with_type(
            graph: Pin<&mut Graph>, direction: u8, src: &Tensor, epsilon: f32,
            dst_type_code: u8, seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn convert_variance_scalar(
            graph: Pin<&mut Graph>, direction: u8, src: &Tensor, epsilon: &[u8],
            scalar_type_code: u8, seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn convert_variance_scalar_left(
            graph: Pin<&mut Graph>, direction: u8, src: &[u8], scalar_type_code: u8,
            epsilon: &Tensor, seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn convert_variance_in_place(
            graph: Pin<&mut Graph>, direction: u8, src: &Tensor, epsilon: &Tensor,
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn convert_variance_in_place_scalar(
            graph: Pin<&mut Graph>, direction: u8, src: &Tensor, epsilon: &[u8],
            scalar_type_code: u8, seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn convert_variance_with_output(
            graph: Pin<&mut Graph>, direction: u8, src: &Tensor, epsilon: &Tensor,
            out: &Tensor, seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn convert_variance_with_output_scalar(
            graph: Pin<&mut Graph>, direction: u8, src: &Tensor, epsilon: &[u8],
            scalar_type_code: u8, out: &Tensor, seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn convert_variance_with_output_scalar_left(
            graph: Pin<&mut Graph>, direction: u8, src: &[u8], scalar_type_code: u8,
            epsilon: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn profile_value_expr_unary(ordinal: u32) -> Result<String>;
        fn profile_value_expr_binary(ordinal: u32) -> Result<String>;
        fn profile_value_expr_ternary(ordinal: u32) -> Result<String>;
        fn output_generated_codelet(
            graph: &Graph,
            nodes: &[u32],
            values: &[f32],
            inputs: &TensorList,
        ) -> Result<String>;

        // Element-wise direct functions (generated by gen_ew.sh; popops/ElementWise.hpp).
        fn ew_abs(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_abs_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_abs_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_neg(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_neg_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_neg_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_exp(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_exp_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_exp_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_log(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_log_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_log_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_sqrt(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_sqrt_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_sqrt_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_sigmoid(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_sigmoid_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_sigmoid_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_tanh(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_tanh_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_tanh_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_asin(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_asin_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_asin_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_cbrt(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_cbrt_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_cbrt_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_ceil(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_ceil_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_ceil_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_cos(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_cos_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_cos_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_erf(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_erf_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_erf_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_exp2(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_exp2_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_exp2_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_expm1(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_expm1_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_expm1_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_floor(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_floor_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_floor_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gelu_erf(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_gelu_erf_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gelu_erf_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_inv(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_inv_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_inv_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_log1p(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_log1p_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_log1p_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_not(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_logical_not_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_not_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_nearbyint(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_nearbyint_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_nearbyint_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_popcount(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_popcount_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_popcount_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_round(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_round_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_round_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_rsqrt(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_rsqrt_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_rsqrt_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_signum(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_signum_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_signum_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_sin(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_sin_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_sin_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_square(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_square_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_square_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_tan(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_tan_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_tan_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_not(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_not_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_not_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_count_leading_zeros(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_count_leading_zeros_in_place(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_count_leading_zeros_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_is_finite(graph: Pin<&mut Graph>, a: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_is_finite_with_output(graph: Pin<&mut Graph>, a: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_sub(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_sub_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_sub_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_mul(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_mul_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_mul_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_div(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_div_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_div_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_pow(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_pow_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_pow_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_max(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_max_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_max_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_min(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_min_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_min_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_atan2(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_atan2_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_atan2_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_and(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_and_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_and_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_or(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_or_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_or_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_xnor(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_xnor_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_xnor_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_xor(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_xor_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_xor_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_eq(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_eq_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_eq_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gt(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_gt_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gt_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gteq(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_gteq_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gteq_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_and(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_logical_and_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_and_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_or(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_logical_or_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_or_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_lt(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_lt_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_lt_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_lteq(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_lteq_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_lteq_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_neq(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_neq_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_neq_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_rem(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_rem_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_rem_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_left(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_shift_left_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_left_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_right(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_shift_right_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_right_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_right_sign_extend(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_shift_right_sign_extend_in_place(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_right_sign_extend_with_output(graph: Pin<&mut Graph>, a: &Tensor, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;

        // Scalar (constType) overloads of the binary element-wise families (generated by gen_scalar2.sh).
        fn ew_sub_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_sub_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_sub_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_sub_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_sub_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_mul_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_mul_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_mul_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_mul_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_mul_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_div_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_div_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_div_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_div_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_div_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_pow_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_pow_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_pow_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_pow_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_pow_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_max_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_max_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_max_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_max_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_max_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_min_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_min_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_min_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_min_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_min_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_atan2_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_atan2_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_atan2_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_atan2_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_atan2_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_and_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_and_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_and_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_and_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_and_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_or_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_or_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_or_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_or_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_or_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_xnor_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_xnor_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_xnor_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_xnor_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_xnor_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_xor_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_xor_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_bitwise_xor_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_xor_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_bitwise_xor_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_eq_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_eq_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_eq_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_eq_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_eq_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gt_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_gt_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_gt_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gt_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gt_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gteq_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_gteq_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_gteq_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gteq_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_gteq_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_and_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_logical_and_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_logical_and_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_and_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_and_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_or_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_logical_or_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_logical_or_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_or_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_logical_or_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_lt_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_lt_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_lt_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_lt_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_lt_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_lteq_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_lteq_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_lteq_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_lteq_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_lteq_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_neq_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_neq_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_neq_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_neq_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_neq_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_rem_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_rem_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_rem_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_rem_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_rem_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_left_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_shift_left_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_shift_left_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_left_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_left_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_right_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_shift_right_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_shift_right_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_right_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_right_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_right_sign_extend_scalar(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_shift_right_sign_extend_scalar_l(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, seq: Pin<&mut Sequence>) -> Result<UniquePtr<Tensor>>;
        fn ew_shift_right_sign_extend_scalar_in_place(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_right_sign_extend_scalar_with_output(graph: Pin<&mut Graph>, a: &Tensor, value: &[u8], code: u8, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;
        fn ew_shift_right_sign_extend_scalar_l_with_output(graph: Pin<&mut Graph>, value: &[u8], code: u8, b: &Tensor, out: &Tensor, seq: Pin<&mut Sequence>) -> Result<()>;

        fn fill_scalar(graph: Pin<&mut Graph>, t: &Tensor, value: &[u8], code: u8, seq: Pin<&mut Sequence>) -> Result<()>;

        // Renders the flat expression through popops::expr::Expr::print (host-only, no graph).
        fn expr_print(nodes: &[u32], values: &[f32], pretty: bool) -> Result<String>;
        fn expr_stream_print(nodes: &[u32], values: &[f32]) -> Result<String>;
        fn expr_name(nodes: &[u32], values: &[f32], inputs: &TensorList) -> Result<String>;
        fn expr_node_name(
            node_kind: u8,
            nodes: &[u32],
            values: &[f32],
            inputs: &TensorList,
        ) -> Result<String>;
        fn expr_const_print_value(nodes: &[u32], values: &[f32]) -> Result<String>;
        fn expr_const_data_as_double(nodes: &[u32], values: &[f32]) -> Result<f64>;
        fn expr_const_data_unsigned(nodes: &[u32], values: &[f32]) -> Result<u64>;
        fn expr_const_data_bytes(nodes: &[u32], values: &[f32]) -> Result<Vec<u8>>;
        fn expr_const_type_name(nodes: &[u32], values: &[f32]) -> Result<String>;
        fn expr_const_type_traits(nodes: &[u32], values: &[f32]) -> Result<String>;

        // Flat expression: `nodes` holds 5 u32 per node [kind, op_or_type, a, b, c]; `values`
        // holds one f32 per node (constant value). The root is the last node. See popops.cc.
        fn map_expr(
            graph: Pin<&mut Graph>,
            nodes: &[u32],
            values: &[f32],
            inputs: &TensorList,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn map_expr_in_place(
            graph: Pin<&mut Graph>,
            nodes: &[u32],
            values: &[f32],
            inputs: &TensorList,
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn map_expr_with_output(
            graph: Pin<&mut Graph>,
            nodes: &[u32],
            values: &[f32],
            inputs: &TensorList,
            out: &Tensor,
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn map_expr_many(
            graph: Pin<&mut Graph>,
            nodes: &[u32],
            values: &[f32],
            roots: &[u32],
            inputs: &TensorList,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<TensorList>>;
        fn map_expr_many_in_place(
            graph: Pin<&mut Graph>,
            nodes: &[u32],
            values: &[f32],
            roots: &[u32],
            inputs: &TensorList,
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn map_expr_many_with_output(
            graph: Pin<&mut Graph>,
            nodes: &[u32],
            values: &[f32],
            roots: &[u32],
            inputs: &TensorList,
            outputs: &TensorList,
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn popops_tensor_list_len(list: &TensorList) -> Result<usize>;
        fn popops_tensor_list_get(list: &TensorList, index: usize) -> Result<UniquePtr<Tensor>>;
        fn map_op(
            graph: Pin<&mut Graph>,
            op_kind: u8,
            ordinal: u32,
            inputs: &TensorList,
            seq: Pin<&mut Sequence>,
        ) -> Result<UniquePtr<Tensor>>;
        fn map_op_in_place(
            graph: Pin<&mut Graph>,
            op_kind: u8,
            ordinal: u32,
            inputs: &TensorList,
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        fn map_op_with_output(
            graph: Pin<&mut Graph>,
            op_kind: u8,
            ordinal: u32,
            inputs: &TensorList,
            out: &Tensor,
            seq: Pin<&mut Sequence>,
        ) -> Result<()>;
        // Rendering by declaration ordinal (ordinal tables in shim/popops.cc).
        fn expr_unary_op_name(ordinal: u32) -> Result<String>;
        fn expr_binary_op_name(ordinal: u32) -> Result<String>;
        fn expr_ternary_op_name(ordinal: u32) -> Result<String>;
        fn operation_name(ordinal: u32) -> Result<String>;
        fn operation_as_string(ordinal: u32) -> Result<String>;
        fn operation_vertex_template(ordinal: u32) -> Result<String>;
        fn create_output_for_elementwise_op(
            graph: Pin<&mut Graph>,
            inputs: &TensorList,
            type_code: u8,
            debug_name: &str,
        ) -> Result<UniquePtr<Tensor>>;
    }
}

#[path = "popops_ops.rs"]
pub mod ops;
