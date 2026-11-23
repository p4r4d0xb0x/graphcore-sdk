//! PopLin bridge. Core types are re-imported from the core `ffi` module, so a
//! `Tensor` returned here is the same Rust type as a `Tensor` created in core.

#[cxx::bridge(namespace = "poplar_shim::poplin")]
pub mod ffi {
    // ConvParams as shared structs (poplin/ConvParams.hpp). Element types cross as codes.
    struct InputTransformRs {
        truncation_lower: Vec<u32>,
        truncation_upper: Vec<u32>,
        dilation: Vec<u32>,
        padding_lower: Vec<u32>,
        padding_upper: Vec<u32>,
        flip: Vec<bool>,
    }

    struct OutputTransformRs {
        truncation_lower: Vec<u32>,
        truncation_upper: Vec<u32>,
        stride: Vec<u32>,
        padding_lower: Vec<u32>,
        padding_upper: Vec<u32>,
    }

    struct ConvParamsRs {
        input_type: u8,
        output_type: u8,
        batch_size: usize,
        input_field_shape: Vec<usize>,
        kernel_shape: Vec<usize>,
        input_channels_per_conv_group: usize,
        output_channels_per_conv_group: usize,
        num_conv_groups: usize,
        input_transform: InputTransformRs,
        kernel_transform: InputTransformRs,
        output_transform: OutputTransformRs,
    }

    struct MatMulParamsRs { input_type: u8, output_type: u8, a_shape: Vec<usize>, b_shape: Vec<usize> }
    struct FullyConnectedParamsRs { num_groups: usize, batch_size: usize, input_size: usize, output_size: usize }

    // std::pair<unsigned, unsigned> as a half-open range.
    struct RangeRs {
        begin: u32,
        end: u32,
    }

    // poplin::PlanCosts (Convolution.hpp); usize::MAX marks an unknown cost.
    struct PlanCostsRs {
        cycles: usize,
        memory: usize,
    }

    // poplin::internal::DetailedPlanCosts (Convolution.hpp), field order as in the header.
    struct DetailedPlanCostsRs {
        parallel_split: usize,
        serial_split: usize,
        broadcast: PlanCostsRs,
        rearrangement: PlanCostsRs,
        dynamic_slice: PlanCostsRs,
        transform: PlanCostsRs,
        exchange: PlanCostsRs,
        tile_level_transform: PlanCostsRs,
        inputs_cast: PlanCostsRs,
        compute: PlanCostsRs,
        reduction: PlanCostsRs,
        dynamic_update: PlanCostsRs,
        add_in_place: PlanCostsRs,
        output_cast: PlanCostsRs,
        total: PlanCostsRs,
    }

    extern "Rust" {
        fn run_poplin_norm_state(state: usize, graph: usize, inputs: usize, sequence: usize, group: u32, debug: &str, options: usize) -> bool;
        fn take_poplin_norm_state(state: usize) -> usize;
        fn poplin_norm_state_error(state: usize) -> String;
        fn drop_poplin_norm_state(state: usize);
    }

    unsafe extern "C++" {
        include!("error.h");
        include!("poplin.h");

        #[namespace = "poplar"]
        type Graph = crate::ffi::Graph;
        #[namespace = "poplar"]
        type Tensor = crate::ffi::Tensor;
        #[namespace = "poplar"]
        type OptionFlags = crate::ffi::OptionFlags;
        #[namespace = "poplar_shim"]
        type TensorList = crate::ffi::TensorList;
        #[namespace = "poplar::program"]
        type Sequence = crate::ffi::Sequence;

        // Library-internal opaque type: poplin::PlanningCache (Convolution.hpp).
        #[namespace = "poplin"]
        type PlanningCache;

        #[namespace = "poplar"] type Target = crate::ffi::Target;
        type MatMulPlanSet; type ConvPlanSet; type MatMulToConvOptions; type MatMulPrePlanList;
        fn matmul_params_less(a: &MatMulParamsRs, b: &MatMulParamsRs) -> bool;
        fn matmul_plan_set_new() -> Result<UniquePtr<MatMulPlanSet>>;
        fn matmul_plan_set_insert(s: Pin<&mut MatMulPlanSet>, t: &Target, p: &MatMulParamsRs, o: &OptionFlags);
        fn matmul_plan_set_len(s: &MatMulPlanSet) -> usize;
        fn conv_plan_set_new() -> Result<UniquePtr<ConvPlanSet>>;
        fn conv_plan_set_insert(s: Pin<&mut ConvPlanSet>, t: &Target, p: &ConvParamsRs, o: &OptionFlags);
        fn conv_plan_set_len(s: &ConvPlanSet) -> usize;
        fn matmul_to_conv_options_new() -> Result<UniquePtr<MatMulToConvOptions>>;
        fn matmul_get_conv_plan_params(m: &MatMulPlanSet, o: Pin<&mut MatMulToConvOptions>) -> Result<UniquePtr<ConvPlanSet>>;
        fn preplan(c: &ConvPlanSet, m: &MatMulPlanSet, cache: Pin<&mut PlanningCache>) -> Result<()>;
        fn fc_get_matmul_preplan_parameters(p: &FullyConnectedParamsRs, o: &OptionFlags, code: u8, inf: bool) -> Result<UniquePtr<MatMulPrePlanList>>;
        fn get_cholesky_matmul_preplan_parameters(code: u8, shape: &[usize], lower: bool, o: &OptionFlags) -> Result<UniquePtr<MatMulPrePlanList>>;
        fn get_triangular_solve_matmul_preplan_parameters(i: u8, ocode: u8, a: &[usize], b: &[usize], left: bool, lower: bool, o: &OptionFlags) -> Result<UniquePtr<MatMulPrePlanList>>;
        fn preplan_list_len(v: &MatMulPrePlanList) -> usize;
        fn preplan_list_params(v: &MatMulPrePlanList, i: usize) -> MatMulParamsRs;
        fn preplan_list_options(v: &MatMulPrePlanList, i: usize) -> Result<UniquePtr<OptionFlags>>;
        fn poplin_tensor_list_get(list: &TensorList, index: usize) -> Result<UniquePtr<Tensor>>;
        fn poplin_callback_inputs(vector_address: usize) -> Result<UniquePtr<TensorList>>;
        fn poplin_callback_options(options_address: usize) -> Result<UniquePtr<OptionFlags>>;
        fn distributed_norm_statistics(graph_address: usize, acts: &Tensor, eps: f32, seq: Pin<&mut Sequence>, unbiased: bool, callback_state: usize, norm_size: u32, stable: bool, partials_code: u8, debug: &str) -> Result<UniquePtr<TensorList>>;
        fn distributed_norm_statistics_gradients(graph_address: usize, acts: &Tensor, grads: &Tensor, inv_std: &Tensor, seq: Pin<&mut Sequence>, callback_state: usize, norm_size: u32, partials_code: u8, debug: &str) -> Result<UniquePtr<Tensor>>;
        type MultiCreateTensorArgs;
        type MultiConvolutionArgs;
        type MultiWeightDeltasArgs;
        type MultiWeightUpdateArgs;
        type MultiWeightUpdateScalarArgs;
        fn multi_create_args_new() -> Result<UniquePtr<MultiCreateTensorArgs>>;
        fn multi_create_args_push(v: Pin<&mut MultiCreateTensorArgs>, p: &ConvParamsRs, o: &OptionFlags, name: &str);
        fn multi_convolution_args_new() -> Result<UniquePtr<MultiConvolutionArgs>>;
        fn multi_convolution_args_push(v: Pin<&mut MultiConvolutionArgs>, input: &Tensor, weights: &Tensor, p: &ConvParamsRs, o: &OptionFlags);
        fn multi_weight_deltas_args_new() -> Result<UniquePtr<MultiWeightDeltasArgs>>;
        fn multi_weight_deltas_args_push(v: Pin<&mut MultiWeightDeltasArgs>, deltas: &Tensor, activations: &Tensor, p: &ConvParamsRs, o: &OptionFlags);
        fn multi_weight_update_args_new() -> Result<UniquePtr<MultiWeightUpdateArgs>>;
        fn multi_weight_update_args_push(v: Pin<&mut MultiWeightUpdateArgs>, deltas: &Tensor, weights: &Tensor, activations: &Tensor, scale: &Tensor, p: &ConvParamsRs, o: &OptionFlags);
        fn multi_weight_update_scalar_args_new() -> Result<UniquePtr<MultiWeightUpdateScalarArgs>>;
        fn multi_weight_update_scalar_args_push(v: Pin<&mut MultiWeightUpdateScalarArgs>, deltas: &Tensor, weights: &Tensor, activations: &Tensor, scale: f32, p: &ConvParamsRs, o: &OptionFlags);
        fn multiconv_create_weights(graph: Pin<&mut Graph>, args: &MultiCreateTensorArgs, index: u32, options: &OptionFlags, cache: Pin<&mut PlanningCache>) -> Result<UniquePtr<Tensor>>;
        fn multiconv_create_input(graph: Pin<&mut Graph>, args: &MultiCreateTensorArgs, index: u32, options: &OptionFlags, cache: Pin<&mut PlanningCache>) -> Result<UniquePtr<Tensor>>;
        fn multiconv_weights_transpose(graph: Pin<&mut Graph>, args: Pin<&mut MultiConvolutionArgs>, weights: &TensorList, seq: Pin<&mut Sequence>, options: &OptionFlags, debug: &str, cache: Pin<&mut PlanningCache>) -> Result<()>;
        fn multiconv_convolution(graph: Pin<&mut Graph>, args: &MultiConvolutionArgs, transpose_flip: bool, seq: Pin<&mut Sequence>, debug: &str, options: &OptionFlags, cache: Pin<&mut PlanningCache>) -> Result<UniquePtr<TensorList>>;
        fn multiconv_weight_deltas(graph: Pin<&mut Graph>, args: &MultiWeightDeltasArgs, seq: Pin<&mut Sequence>, debug: &str, options: &OptionFlags, cache: Pin<&mut PlanningCache>) -> Result<UniquePtr<TensorList>>;
        fn multiconv_weight_update(graph: Pin<&mut Graph>, args: &MultiWeightUpdateArgs, seq: Pin<&mut Sequence>, debug: &str, options: &OptionFlags, cache: Pin<&mut PlanningCache>) -> Result<()>;
        fn multiconv_weight_update_scalar(graph: Pin<&mut Graph>, args: &MultiWeightUpdateScalarArgs, seq: Pin<&mut Sequence>, debug: &str, options: &OptionFlags, cache: Pin<&mut PlanningCache>) -> Result<()>;
        fn planning_cache_new() -> Result<UniquePtr<PlanningCache>>;
        fn add_codelets(graph: Pin<&mut Graph>) -> Result<()>;
        fn tensor_empty() -> Result<UniquePtr<Tensor>>;

        fn mat_mul(
            graph: Pin<&mut Graph>,
            a: &Tensor,
            b: &Tensor,
            seq: Pin<&mut Sequence>,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<UniquePtr<Tensor>>;
        fn mat_mul_to_type(
            graph: Pin<&mut Graph>,
            a: &Tensor,
            b: &Tensor,
            seq: Pin<&mut Sequence>,
            element_code: u8,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<UniquePtr<Tensor>>;
        fn mat_mul_with_output(
            graph: Pin<&mut Graph>,
            a: &Tensor,
            b: &Tensor,
            out: Pin<&mut Tensor>,
            seq: Pin<&mut Sequence>,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<()>;
        fn mat_mul_grouped_to_type(
            graph: Pin<&mut Graph>,
            a: &Tensor,
            b: &Tensor,
            seq: Pin<&mut Sequence>,
            element_code: u8,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<UniquePtr<Tensor>>;
        fn mat_mul_grouped_with_output(
            graph: Pin<&mut Graph>,
            a: &Tensor,
            b: &Tensor,
            out: Pin<&mut Tensor>,
            seq: Pin<&mut Sequence>,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<()>;
        fn mat_mul_acc_scalar(
            graph: Pin<&mut Graph>,
            c: &Tensor,
            k: f32,
            a: &Tensor,
            b: &Tensor,
            seq: Pin<&mut Sequence>,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<()>;
        fn mat_mul_acc_tensor(
            graph: Pin<&mut Graph>,
            c: &Tensor,
            k: &Tensor,
            a: &Tensor,
            b: &Tensor,
            seq: Pin<&mut Sequence>,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<()>;
        fn mat_mul_grouped_acc_scalar(
            graph: Pin<&mut Graph>,
            c: &Tensor,
            k: f32,
            a: &Tensor,
            b: &Tensor,
            seq: Pin<&mut Sequence>,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<()>;
        fn mat_mul_grouped_acc_tensor(
            graph: Pin<&mut Graph>,
            c: &Tensor,
            k: &Tensor,
            a: &Tensor,
            b: &Tensor,
            seq: Pin<&mut Sequence>,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<()>;

        fn triangular_solve(
            graph: Pin<&mut Graph>,
            a: &Tensor,
            b: &Tensor,
            left_side: bool,
            lower: bool,
            unit_diagonal: bool,
            seq: Pin<&mut Sequence>,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<UniquePtr<Tensor>>;
        fn cholesky(
            graph: Pin<&mut Graph>,
            a: &Tensor,
            lower: bool,
            seq: Pin<&mut Sequence>,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<UniquePtr<Tensor>>;
        fn cholesky_in_place(
            graph: Pin<&mut Graph>,
            a: &Tensor,
            lower: bool,
            seq: Pin<&mut Sequence>,
            cache: Pin<&mut PlanningCache>,
            options: &OptionFlags,
            debug: &str,
        ) -> Result<()>;

        fn norm_statistics(
            graph: Pin<&mut Graph>,
            acts: &Tensor,
            eps: f32,
            seq: Pin<&mut Sequence>,
            unbiased_var_estimate: bool,
            stable_algo: bool,
            partials_code: u8,
            debug: &str,
            mean: Pin<&mut Tensor>,
            inv_std: Pin<&mut Tensor>,
        ) -> Result<()>;

        fn linspace(
            graph: Pin<&mut Graph>,
            element_code: u8,
            left: f32,
            right: f32,
            count: usize,
            debug: &str,
        ) -> Result<UniquePtr<Tensor>>;
        fn meshgrid2d(
            graph: Pin<&mut Graph>,
            x: &Tensor,
            y: &Tensor,
            out_x: Pin<&mut Tensor>,
            out_y: Pin<&mut Tensor>,
        ) -> Result<()>;

        fn create_mat_mul_input_lhs(
            graph: Pin<&mut Graph>,
            input_code: u8,
            output_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_mat_mul_input_lhs_data(
            graph: Pin<&mut Graph>,
            data_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_mat_mul_grouped_input_lhs(
            graph: Pin<&mut Graph>,
            input_code: u8,
            output_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_mat_mul_input_rhs(
            graph: Pin<&mut Graph>,
            input_code: u8,
            output_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_mat_mul_input_rhs_data(
            graph: Pin<&mut Graph>,
            data_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_mat_mul_output(
            graph: Pin<&mut Graph>,
            input_code: u8,
            output_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_mat_mul_output_data(
            graph: Pin<&mut Graph>,
            data_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_mat_mul_grouped_input_rhs(
            graph: Pin<&mut Graph>,
            input_code: u8,
            output_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_mat_mul_grouped_output(
            graph: Pin<&mut Graph>,
            input_code: u8,
            output_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn pre_arrange_mat_mul_input_rhs(
            graph: Pin<&mut Graph>,
            a_shape: &[usize],
            b: &Tensor,
            seq: Pin<&mut Sequence>,
            output_code: u8,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn pre_arrange_mat_mul_input_rhs_default(
            graph: Pin<&mut Graph>,
            a_shape: &[usize],
            b: &Tensor,
            seq: Pin<&mut Sequence>,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn pre_arrange_mat_mul_grouped_input_rhs(
            graph: Pin<&mut Graph>,
            a_shape: &[usize],
            b: &Tensor,
            seq: Pin<&mut Sequence>,
            output_code: u8,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn transpose_grouped_matrix(a: &Tensor) -> Result<UniquePtr<Tensor>>;

        fn matmul_report_plan(
            graph: &Graph,
            input_code: u8,
            output_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<String>;
        fn matmul_grouped_report_plan(
            graph: &Graph,
            input_code: u8,
            output_code: u8,
            a_shape: &[usize],
            b_shape: &[usize],
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<String>;
        fn matmul_validate_options(options: &OptionFlags) -> Result<()>;

        fn conv_params_new_data(
            data_code: u8,
            batch_size: usize,
            input_field_shape: &[usize],
            kernel_shape: &[usize],
            input_channels: usize,
            output_channels: usize,
            num_conv_groups: usize,
        ) -> Result<ConvParamsRs>;
        fn conv_params_new_io(
            input_code: u8,
            output_code: u8,
            batch_size: usize,
            input_field_shape: &[usize],
            kernel_shape: &[usize],
            input_channels: usize,
            output_channels: usize,
            num_conv_groups: usize,
        ) -> Result<ConvParamsRs>;
        fn conv_params_new_full(
            input_code: u8,
            output_code: u8,
            batch_size: usize,
            input_field_shape: &[usize],
            kernel_shape: &[usize],
            input_channels: usize,
            output_channels: usize,
            num_conv_groups: usize,
            input_transform: &InputTransformRs,
            kernel_transform: &InputTransformRs,
            output_transform: &OutputTransformRs,
        ) -> Result<ConvParamsRs>;
        fn conv_params_validate(params: &ConvParamsRs) -> Result<()>;
        fn conv_params_canonicalize(params: &ConvParamsRs) -> Result<ConvParamsRs>;

        fn conv_util_dilated_size(size: u32, dilation: u32) -> Result<u32>;
        fn conv_util_input_index(dim: u32, output_index: u32, kernel_index: u32, params: &ConvParamsRs) -> Result<u32>;
        fn conv_util_kernel_index(dim: u32, output_index: u32, input_index: u32, params: &ConvParamsRs) -> Result<u32>;
        fn conv_util_output_range_for_kernel_index(dim: u32, output_range: RangeRs, kernel_index: u32, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_output_range_for_input_index(dim: u32, output_range: RangeRs, input_index: u32, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_output_range_for_kernel_range(dim: u32, output_range: RangeRs, kernel_range: RangeRs, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_output_range_for_input_range(dim: u32, output_range: RangeRs, input_range: RangeRs, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_input_range_for_kernel_index(dim: u32, output_range: RangeRs, kernel_index: u32, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_kernel_range_for_input_index(dim: u32, output_range: RangeRs, input_index: u32, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_input_range_for_kernel_range(dim: u32, output_range: RangeRs, kernel_range: RangeRs, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_kernel_range_for_input_range(dim: u32, output_range: RangeRs, input_range: RangeRs, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_input_range_at_output_kernel_range(dim: u32, output_index: u32, kernel_range: RangeRs, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_input_range_at_output_index(dim: u32, output_index: u32, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_input_range_for_output_range(dim: u32, output_range: RangeRs, params: &ConvParamsRs) -> Result<RangeRs>;
        fn conv_util_gradient_params(params: &ConvParamsRs) -> Result<ConvParamsRs>;
        fn conv_util_weight_update_params(params: &ConvParamsRs) -> Result<ConvParamsRs>;

        fn conv_params_untransformed_output_size(params: &ConvParamsRs, dim: u32) -> Result<usize>;
        fn conv_params_output_size(params: &ConvParamsRs, dim: u32) -> Result<usize>;
        fn conv_params_num_output_chans_per_conv_group(params: &ConvParamsRs) -> Result<usize>;
        fn conv_params_num_output_chans(params: &ConvParamsRs) -> Result<usize>;
        fn conv_params_input_size(params: &ConvParamsRs, dim: u32) -> Result<usize>;
        fn conv_params_num_input_chans_per_conv_group(params: &ConvParamsRs) -> Result<usize>;
        fn conv_params_num_input_chans(params: &ConvParamsRs) -> Result<usize>;
        fn conv_params_num_conv_groups(params: &ConvParamsRs) -> Result<usize>;
        fn conv_params_num_field_dims(params: &ConvParamsRs) -> Result<usize>;
        fn conv_params_input_field_shape(params: &ConvParamsRs) -> Result<Vec<usize>>;
        fn conv_params_kernel_shape(params: &ConvParamsRs) -> Result<Vec<usize>>;
        fn conv_params_batch_size(params: &ConvParamsRs) -> Result<usize>;
        fn conv_params_truncated_input_size(params: &ConvParamsRs, dim: u32) -> Result<u32>;
        fn conv_params_truncated_kernel_size(params: &ConvParamsRs, dim: u32) -> Result<u32>;
        fn conv_params_transformed_input_size(params: &ConvParamsRs, dim: u32) -> Result<u32>;
        fn conv_params_transformed_kernel_size(params: &ConvParamsRs, dim: u32) -> Result<u32>;
        fn conv_params_output_field_shape(params: &ConvParamsRs) -> Result<Vec<usize>>;
        fn conv_params_eq(a: &ConvParamsRs, b: &ConvParamsRs) -> Result<bool>;
        fn conv_params_ne(a: &ConvParamsRs, b: &ConvParamsRs) -> Result<bool>;
        fn conv_params_lt(a: &ConvParamsRs, b: &ConvParamsRs) -> Result<bool>;
        fn conv_params_to_string(params: &ConvParamsRs) -> Result<String>;

        fn input_transform_new(size: usize) -> Result<InputTransformRs>;
        fn input_transform_eq(a: &InputTransformRs, b: &InputTransformRs) -> Result<bool>;
        fn input_transform_ne(a: &InputTransformRs, b: &InputTransformRs) -> Result<bool>;
        fn input_transform_lt(a: &InputTransformRs, b: &InputTransformRs) -> Result<bool>;
        fn output_transform_new(size: usize) -> Result<OutputTransformRs>;
        fn output_transform_eq(a: &OutputTransformRs, b: &OutputTransformRs) -> Result<bool>;
        fn output_transform_ne(a: &OutputTransformRs, b: &OutputTransformRs) -> Result<bool>;
        fn output_transform_lt(a: &OutputTransformRs, b: &OutputTransformRs) -> Result<bool>;

        fn conv_fwd_flops(params: &ConvParamsRs) -> Result<u64>;
        fn conv_bwd_flops(params: &ConvParamsRs) -> Result<u64>;
        fn conv_wu_flops(params: &ConvParamsRs) -> Result<u64>;
        fn conv_fwd_perfect_cycle_count(graph: &Graph, params: &ConvParamsRs) -> Result<f64>;
        fn conv_bwd_perfect_cycle_count(graph: &Graph, params: &ConvParamsRs) -> Result<f64>;
        fn conv_wu_perfect_cycle_count(graph: &Graph, params: &ConvParamsRs) -> Result<f64>;
        fn create_conv_weights(
            graph: Pin<&mut Graph>,
            params: &ConvParamsRs,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_conv_biases(graph: Pin<&mut Graph>, activations: &Tensor, debug: &str) -> Result<UniquePtr<Tensor>>;
        fn create_conv_biases_for_params(
            graph: Pin<&mut Graph>,
            activations: &Tensor,
            params: &ConvParamsRs,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_conv_input(
            graph: Pin<&mut Graph>,
            params: &ConvParamsRs,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn create_conv_output(
            graph: Pin<&mut Graph>,
            params: &ConvParamsRs,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn convolution(
            graph: Pin<&mut Graph>,
            input: &Tensor,
            weights: &Tensor,
            params: &ConvParamsRs,
            transpose_and_flip_weights: bool,
            seq: Pin<&mut Sequence>,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn convolution_with_output(
            graph: Pin<&mut Graph>,
            input: &Tensor,
            weights: &Tensor,
            out: &Tensor,
            params: &ConvParamsRs,
            transpose_and_flip_weights: bool,
            seq: Pin<&mut Sequence>,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<()>;
        fn conv_add_bias(
            graph: Pin<&mut Graph>,
            input: &Tensor,
            biases: &Tensor,
            seq: Pin<&mut Sequence>,
            debug: &str,
        ) -> Result<()>;
        fn conv_validate_options(options: &OptionFlags) -> Result<()>;
        fn report_plan_estimated_costs(
            graph: &Graph,
            params: &ConvParamsRs,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<PlanCostsRs>;
        fn report_detailed_plan_estimated_costs(
            graph: &Graph,
            params: &ConvParamsRs,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<DetailedPlanCostsRs>;
        fn detailed_plan_costs_to_string(costs: &DetailedPlanCostsRs) -> Result<String>;
        fn report_plan_info(
            graph: &Graph,
            params: &ConvParamsRs,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<String>;
        fn report_weight_update_plan_info(
            graph: &Graph,
            fwd_params: &ConvParamsRs,
            fwd_options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<String>;
        fn planning_cache_size(cache: &PlanningCache) -> Result<usize>;

        fn calculate_weight_deltas(
            graph: Pin<&mut Graph>,
            z_deltas: &Tensor,
            activations: &Tensor,
            params: &ConvParamsRs,
            seq: Pin<&mut Sequence>,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
        fn convolution_weight_update_tensor_scale(
            graph: Pin<&mut Graph>,
            z_deltas: &Tensor,
            weights: &Tensor,
            activations: &Tensor,
            params: &ConvParamsRs,
            scale: &Tensor,
            seq: Pin<&mut Sequence>,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<()>;
        fn convolution_weight_update_f32_scale(
            graph: Pin<&mut Graph>,
            z_deltas: &Tensor,
            weights: &Tensor,
            activations: &Tensor,
            params: &ConvParamsRs,
            scale: f32,
            seq: Pin<&mut Sequence>,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<()>;
        fn convolution_bias_update_tensor_scale(
            graph: Pin<&mut Graph>,
            z_deltas: &Tensor,
            biases: &Tensor,
            scale: &Tensor,
            options: &OptionFlags,
            seq: Pin<&mut Sequence>,
            debug: &str,
        ) -> Result<()>;
        fn convolution_bias_update_f32_scale(
            graph: Pin<&mut Graph>,
            z_deltas: &Tensor,
            biases: &Tensor,
            scale: f32,
            options: &OptionFlags,
            seq: Pin<&mut Sequence>,
            debug: &str,
        ) -> Result<()>;
        // Norm helpers (poplin/Norms.hpp). Pairs come back through out-parameters.
        fn create_norm_gamma(graph: Pin<&mut Graph>, acts: &Tensor, debug: &str) -> Result<UniquePtr<Tensor>>;
        fn create_norm_gamma_typed(graph: Pin<&mut Graph>, acts: &Tensor, type_code: u8, debug: &str) -> Result<UniquePtr<Tensor>>;
        fn create_norm_beta(graph: Pin<&mut Graph>, acts: &Tensor, debug: &str) -> Result<UniquePtr<Tensor>>;
        fn create_norm_beta_typed(graph: Pin<&mut Graph>, acts: &Tensor, type_code: u8, debug: &str) -> Result<UniquePtr<Tensor>>;
        fn create_norm_params(graph: Pin<&mut Graph>, acts: &Tensor, debug: &str, first: Pin<&mut Tensor>, second: Pin<&mut Tensor>) -> Result<()>;
        fn norm_whiten(graph: Pin<&mut Graph>, acts: &Tensor, mean: &Tensor, inv_std_dev: &Tensor, seq: Pin<&mut Sequence>, debug: &str) -> Result<UniquePtr<Tensor>>;
        fn normalise(graph: Pin<&mut Graph>, acts_whitened: &Tensor, gamma: &Tensor, beta: &Tensor, seq: Pin<&mut Sequence>, debug: &str) -> Result<UniquePtr<Tensor>>;
        fn norm_param_gradients(graph: Pin<&mut Graph>, acts_whitened: &Tensor, grads_in: &Tensor, seq: Pin<&mut Sequence>, partials_code: u8, debug: &str, first: Pin<&mut Tensor>, second: Pin<&mut Tensor>) -> Result<()>;
        fn norm_gradients(graph: Pin<&mut Graph>, grads_in: &Tensor, gamma: &Tensor, seq: Pin<&mut Sequence>, debug: &str) -> Result<UniquePtr<Tensor>>;
        fn norm_statistics_gradients(graph: Pin<&mut Graph>, acts_whitened: &Tensor, grads_in: &Tensor, inv_std_dev: &Tensor, seq: Pin<&mut Sequence>, partials_code: u8, debug: &str) -> Result<UniquePtr<Tensor>>;

        // TriangularSolve and Cholesky helpers (poplin/TriangularSolve.hpp, poplin/Cholesky.hpp).
        fn create_triangular_solve_input_lhs(graph: Pin<&mut Graph>, input_code: u8, output_code: u8, a_shape: &[usize], b_shape: &[usize], left_side: bool, debug: &str, options: &OptionFlags, cache: Pin<&mut PlanningCache>) -> Result<UniquePtr<Tensor>>;
        fn create_triangular_solve_input_rhs(graph: Pin<&mut Graph>, input_code: u8, output_code: u8, a_shape: &[usize], b_shape: &[usize], left_side: bool, debug: &str, options: &OptionFlags, cache: Pin<&mut PlanningCache>) -> Result<UniquePtr<Tensor>>;
        fn triangular_mask(graph: Pin<&mut Graph>, a: &Tensor, lower: bool, unit_diagonal: bool, seq: Pin<&mut Sequence>, debug: &str) -> Result<UniquePtr<Tensor>>;
        fn create_cholesky_input(graph: Pin<&mut Graph>, type_code: u8, shape: &[usize], lower: bool, debug: &str, options: &OptionFlags, cache: Pin<&mut PlanningCache>) -> Result<UniquePtr<Tensor>>;

        // Experimental LU and QR (poplin/experimental/*.hpp).
        fn lu_factorization(graph: Pin<&mut Graph>, input: Pin<&mut Tensor>, seq: Pin<&mut Sequence>, debug: &str, first: Pin<&mut Tensor>, second: Pin<&mut Tensor>) -> Result<()>;
        fn create_qr_factorization_matrices(graph: Pin<&mut Graph>, type_code: u8, m: usize, n: usize, debug: &str, first: Pin<&mut Tensor>, second: Pin<&mut Tensor>) -> Result<()>;
        fn qr_factorization(graph: Pin<&mut Graph>, a: Pin<&mut Tensor>, q: Pin<&mut Tensor>, seq: Pin<&mut Sequence>, debug: &str, options: &OptionFlags) -> Result<()>;

        fn weights_transpose_chans_flip_xy(
            graph: Pin<&mut Graph>,
            weights_in: &Tensor,
            weights_out: &Tensor,
            seq: Pin<&mut Sequence>,
            debug: &str,
            options: &OptionFlags,
        ) -> Result<()>;

        fn fully_connected_weight_transpose(
            graph: Pin<&mut Graph>,
            weights: &Tensor,
            params: &ConvParamsRs,
            seq: Pin<&mut Sequence>,
            debug: &str,
            options: &OptionFlags,
            cache: Pin<&mut PlanningCache>,
        ) -> Result<UniquePtr<Tensor>>;
    }
}


pub type PoplinNormCallback = Box<dyn FnMut(usize, usize, usize, u32, &str, usize) -> Result<usize, String>>;
struct PoplinNormState { callback: PoplinNormCallback, result: Option<usize>, error: Option<String> }
pub fn leak_poplin_norm_state(callback: PoplinNormCallback) -> usize {
    Box::into_raw(Box::new(PoplinNormState { callback, result: None, error: None })) as usize
}
fn run_poplin_norm_state(state: usize, graph: usize, inputs: usize, sequence: usize, group: u32, debug: &str, options: usize) -> bool {
    let state = unsafe { &mut *(state as *mut PoplinNormState) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.callback)(graph, inputs, sequence, group, debug, options))) {
        Ok(Ok(result)) => { state.result = Some(result); true }
        Ok(Err(error)) => { state.error = Some(error); false }
        Err(payload) => { state.error = Some(payload.downcast_ref::<String>().cloned().or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned())).unwrap_or_else(|| "distributed norm callback panicked".to_owned())); false }
    }
}
fn take_poplin_norm_state(state: usize) -> usize { unsafe { &mut *(state as *mut PoplinNormState) }.result.take().unwrap_or(0) }
fn poplin_norm_state_error(state: usize) -> String { unsafe { &*(state as *const PoplinNormState) }.error.clone().unwrap_or_else(|| "distributed norm callback failed".to_owned()) }
fn drop_poplin_norm_state(state: usize) { drop(unsafe { Box::from_raw(state as *mut PoplinNormState) }); }
