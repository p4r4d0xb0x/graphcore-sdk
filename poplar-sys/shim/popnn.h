#pragma once

// popnn shim. Declarations live in namespace poplar_shim::popnn; definitions are in
// popnn.cc. Enum arguments cross as u8 codes; see popnn.cc for the mapping.

#include <cstddef>
#include <cstdint>
#include <memory>

#include "rust/cxx.h"
#include <popnn/Gru.hpp>
#include <popnn/Rnn.hpp>
#include <popnn/LogSoftmax.hpp>
#include <popnn/Loss.hpp>
#include <popnn/BatchNorm.hpp>
#include <popnn/GroupNorm.hpp>
#include <popnn/InstanceNorm.hpp>
#include <popnn/LayerNorm.hpp>
#include <popnn/Pooling.hpp>
#include <popnn/SpatialSoftMax.hpp>
#include <popnn/Norms.hpp>
#include <popnn/Lstm.hpp>
#include <popnn/NonLinearityDefUtil.hpp>
#include <popnn/NonLinearity.hpp>
#include <popnn/codelets.hpp>
#include <poplar/DebugContext.hpp>
#include <poplar/Graph.hpp>
#include <poplar/OptionFlags.hpp>
#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>
#include "poplin.h"
#include <string>

namespace poplar_shim {
namespace popnn {

// Shared struct: defined by the cxx bridge header, which popnn.cc includes. Only a reference is
// used here, so a forward declaration is enough.
struct RnnParamsSpec;
struct LstmTensorShapeParamsHandle { ::popnn::lstm::LstmParams value; };
struct GruTensorShapeParamsHandle { ::popnn::gru::GruParams value; };

// Opaque handles. `RnnWeightsHandle` serves LstmWeights and GruWeights (same three tensors).
struct RnnStateHandle {
  poplar::Tensor output;
  poplar::Tensor cell_state;
};
struct RnnWeightsHandle {
  poplar::Tensor input;
  poplar::Tensor output;
  poplar::Tensor biases;
};
struct GruBwdHandle { poplar::Tensor output_gradient, input_gradient, intermediates, attention_gradient; bool has_input_gradient=false, has_intermediates=false, has_attention_gradient=false; };
struct GruBwdWithWuHandle { poplar::Tensor output_gradient, input_gradient, attention_gradient; bool has_input_gradient=false, has_attention_gradient=false; RnnWeightsHandle weights; };
struct RnnFwdHandle {
  poplar::Tensor output;
  poplar::Tensor cell_state;
  bool has_cell_state = false;
  poplar::Tensor intermediates;
  bool has_intermediates = false;
};

void add_codelets(poplar::Graph &graph);

std::unique_ptr<poplar::Tensor> nonlinearity(poplar::Graph &graph, std::uint8_t kind,
                                             const poplar::Tensor &t,
                                             poplar::program::Sequence &seq);
void nonlinearity_in_place(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &t,
                           poplar::program::Sequence &seq);

std::unique_ptr<poplar::Tensor> log_softmax(poplar::Graph &graph, const poplar::Tensor &t,
                                            poplar::program::Sequence &seq);
void log_softmax_in_place(poplar::Graph &graph, const poplar::Tensor &t,
                          poplar::program::Sequence &seq);

void calc_loss(poplar::Graph &graph, const poplar::Tensor &model_outputs,
               const poplar::Tensor &expected, const poplar::Tensor &loss,
               const poplar::Tensor &deltas, std::uint8_t loss_type,
               poplar::program::Sequence &seq);
void calc_loss_scaled(poplar::Graph &graph, const poplar::Tensor &model_outputs,
                      const poplar::Tensor &expected, const poplar::Tensor &loss,
                      const poplar::Tensor &deltas, const poplar::Tensor &deltas_scale,
                      const poplar::Tensor &model_output_scaling, std::uint8_t loss_type,
                      poplar::program::Sequence &seq);

std::unique_ptr<::poplar_shim::poplin::MatMulPrePlanList> lstm_get_matmul_preplan_parameters(const RnnParamsSpec&, const poplar::OptionFlags&);
std::unique_ptr<::poplar_shim::poplin::MatMulPrePlanList> lstm_tensor_shape_get_matmul_preplan_parameters(const LstmTensorShapeParamsHandle&, const poplar::OptionFlags&);
std::unique_ptr<LstmTensorShapeParamsHandle> lstm_params_with_tensor_shape(const RnnParamsSpec&, const poplar::Tensor&);
std::unique_ptr<GruTensorShapeParamsHandle> gru_params_with_tensor_shape(const RnnParamsSpec&, const poplar::Tensor&);
std::unique_ptr<poplar::Tensor> lstm_create_input(poplar::Graph &graph,
                                                  const RnnParamsSpec &spec,
                                                  const poplar::OptionFlags &options);
std::unique_ptr<RnnStateHandle> lstm_create_initial_state(poplar::Graph &graph,
                                                          const RnnParamsSpec &spec,
                                                          const poplar::OptionFlags &options);
std::unique_ptr<RnnWeightsHandle> lstm_create_weights(poplar::Graph &graph,
                                                      const RnnParamsSpec &spec,
                                                      const poplar::OptionFlags &options);
std::unique_ptr<RnnFwdHandle> lstm_fwd(poplar::Graph &graph, const RnnParamsSpec &spec,
                                       const RnnStateHandle &state_init,
                                       const poplar::Tensor &input,
                                       const RnnWeightsHandle &weights, bool keep_intermediates,
                                       poplar::program::Sequence &seq,
                                       const poplar::OptionFlags &options);

std::unique_ptr<poplar::Tensor> gru_create_input(poplar::Graph &graph,
                                                 const RnnParamsSpec &spec,
                                                 const poplar::OptionFlags &options);
std::unique_ptr<poplar::Tensor> gru_create_initial_state(poplar::Graph &graph,
                                                         const RnnParamsSpec &spec,
                                                         const poplar::OptionFlags &options);
std::unique_ptr<RnnWeightsHandle> gru_create_weights(poplar::Graph &graph,
                                                     const RnnParamsSpec &spec,
                                                     const poplar::OptionFlags &options);
std::unique_ptr<RnnFwdHandle> gru_fwd(poplar::Graph &graph, const RnnParamsSpec &spec,
                                      const poplar::Tensor &state_init,
                                      const poplar::Tensor &input,
                                      const RnnWeightsHandle &weights, bool keep_intermediates,
                                      poplar::program::Sequence &seq,
                                      const poplar::OptionFlags &options);

std::unique_ptr<poplar::Tensor> rnn_weights_input(const RnnWeightsHandle &weights);
std::unique_ptr<poplar::Tensor> rnn_weights_output(const RnnWeightsHandle &weights);
std::unique_ptr<poplar::Tensor> rnn_weights_biases(const RnnWeightsHandle &weights);
std::unique_ptr<poplar::Tensor> rnn_state_output(const RnnStateHandle &state);
std::unique_ptr<poplar::Tensor> rnn_state_cell(const RnnStateHandle &state);
std::unique_ptr<poplar::Tensor> rnn_fwd_output(const RnnFwdHandle &fwd);
bool rnn_fwd_has_cell_state(const RnnFwdHandle &fwd);
std::unique_ptr<poplar::Tensor> rnn_fwd_cell_state(const RnnFwdHandle &fwd);
bool rnn_fwd_has_intermediates(const RnnFwdHandle &fwd);
std::unique_ptr<poplar::Tensor> rnn_fwd_intermediates(const RnnFwdHandle &fwd);

std::unique_ptr<poplar::Tensor> nl_sigmoid(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
void nl_sigmoid_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> nl_relu(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
void nl_relu_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> nl_tanh(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
void nl_tanh_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> nl_gelu(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
void nl_gelu_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> nl_gelu_erf(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
void nl_gelu_erf_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> nl_swish(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
void nl_swish_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> nl_softmax(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
void nl_softmax_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> nl_softmax_stable(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
void nl_softmax_stable_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> nl_scaled_softmax_stable(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
void nl_scaled_softmax_stable_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq);
struct TensorPairHandle {
  poplar::Tensor first;
  poplar::Tensor second;
};

rust::String nonlinearity_as_string(std::uint8_t kind);
rust::String nonlinearity_to_string(std::uint8_t kind);
void calc_accuracy(poplar::Graph &graph, const poplar::Tensor &model_outputs,
                   const poplar::Tensor &expected, const poplar::Tensor &num_correct,
                   poplar::program::Sequence &seq);
void calc_loss_accuracy(poplar::Graph &graph, const poplar::Tensor &model_outputs,
                        const poplar::Tensor &expected, const poplar::Tensor &loss,
                        const poplar::Tensor &deltas, const poplar::Tensor &num_correct,
                        std::uint8_t loss_type, poplar::program::Sequence &seq);
void calc_loss_accuracy_scaled(poplar::Graph &graph, const poplar::Tensor &model_outputs,
                               const poplar::Tensor &expected, const poplar::Tensor &loss,
                               const poplar::Tensor &deltas, const poplar::Tensor &deltas_scale,
                               const poplar::Tensor &model_output_scaling,
                               const poplar::Tensor &num_correct, std::uint8_t loss_type,
                               poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> arg_max(poplar::Graph &graph, const poplar::Tensor &input,
                                        poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> arg_min(poplar::Graph &graph, const poplar::Tensor &input,
                                        poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> max_and_arg_max(poplar::Graph &graph,
                                                  const poplar::Tensor &input,
                                                  poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> min_and_arg_min(poplar::Graph &graph,
                                                  const poplar::Tensor &input,
                                                  poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> top_k(poplar::Graph &graph, const poplar::Tensor &input,
                                        std::uint32_t k, bool sort,
                                        poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> tensor_pair_first(const TensorPairHandle &pair);
std::unique_ptr<poplar::Tensor> tensor_pair_second(const TensorPairHandle &pair);

struct ScaledTensorHandle {
  poplar::Tensor tensor;
  float scaling = 1.0f;
};

void nonlinearity_in_place_on_set(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &t, poplar::ComputeSet &cs);
float nonlinearity_in_place_scaled(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &t, poplar::program::Sequence &seq);
float nonlinearity_in_place_scaled_on_set(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &t, poplar::ComputeSet &cs);
std::unique_ptr<ScaledTensorHandle> nonlinearity_scaled(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &t, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> scaled_tensor(const ScaledTensorHandle &scaled);
float scaled_scaling(const ScaledTensorHandle &scaled);
std::unique_ptr<poplar::Tensor> nonlinearity_input_gradient_on_set(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &act, const poplar::Tensor &out_gradient, poplar::ComputeSet &cs);
std::unique_ptr<poplar::Tensor> nonlinearity_input_gradient(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &act, const poplar::Tensor &out_gradient, poplar::program::Sequence &seq);
rust::String nonlinearity_vertex_template_string(std::uint8_t kind);

std::unique_ptr<TensorPairHandle> layer_norm_statistics(poplar::Graph &graph, const poplar::Tensor &acts, float eps, bool unbiased_var_estimate, bool stable_algo, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> layer_norm_whiten(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> layer_norm_normalise(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &gamma, const poplar::Tensor &beta, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> layer_norm_param_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> layer_norm_param_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> layer_norm_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> layer_norm_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
void layer_norm_param_update(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, float scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
void layer_norm_param_update_tensor_scale(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, const poplar::Tensor &scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq);

std::unique_ptr<TensorPairHandle> bn_statistics(poplar::Graph &graph, const poplar::Tensor &acts, float eps, bool unbiased_var_estimate, bool stable_algo, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> bn_whiten(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> bn_normalise(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &gamma, const poplar::Tensor &beta, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> bn_param_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> bn_param_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> bn_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> bn_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
void bn_param_update(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, float scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
void bn_param_update_tensor_scale(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, const poplar::Tensor &scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> gn_statistics(poplar::Graph &graph, const poplar::Tensor &acts, float eps, std::uint32_t num_groups, bool unbiased_var_estimate, bool stable_algo, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> gn_whiten(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> gn_normalise(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &gamma, const poplar::Tensor &beta, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> gn_param_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> gn_param_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> gn_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> gn_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
void gn_param_update(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, float scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
void gn_param_update_tensor_scale(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, const poplar::Tensor &scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> in_statistics(poplar::Graph &graph, const poplar::Tensor &acts, float eps, bool unbiased_var_estimate, bool stable_algo, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> in_whiten(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> in_normalise(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &gamma, const poplar::Tensor &beta, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> in_param_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> in_param_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> in_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> in_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
void in_param_update(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, float scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
void in_param_update_tensor_scale(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, const poplar::Tensor &scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::uint64_t in_fwd_flops(std::uint64_t num_channels, std::uint64_t acts_per_channel, bool compute_stats);
std::uint64_t in_bwd_flops(std::uint64_t num_channels, std::uint64_t acts_per_channel);
std::uint64_t in_wu_flops(std::uint64_t num_channels, std::uint64_t acts_per_channel);
std::uint64_t norm_fwd_flops(std::size_t statistics_size, std::size_t num_acts_elements, bool compute_stats);
std::uint64_t norm_bwd_flops(std::size_t statistics_size, std::size_t num_acts_elements);
std::uint64_t norm_wu_flops(std::size_t params_size, std::size_t num_acts_elements);
std::unique_ptr<poplar::Tensor> norm_create_gamma(poplar::Graph &graph, const poplar::Tensor &acts);
std::unique_ptr<poplar::Tensor> norm_create_beta(poplar::Graph &graph, const poplar::Tensor &acts);
std::unique_ptr<TensorPairHandle> norm_create_params(poplar::Graph &graph, const poplar::Tensor &acts);
std::unique_ptr<poplar::Tensor> bn_normalise_affine(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &combined_multiplicand, const poplar::Tensor &addend, const poplar::OptionFlags &options, poplar::program::Sequence &seq);

struct PoolParamsSpec;

rust::String pooling_as_string(std::uint8_t kind);
rust::String pool_params_to_string(const PoolParamsSpec &spec);
rust::Vec<std::size_t> pool_output_field_shape(const PoolParamsSpec &spec);
std::uint64_t pool_fwd_flops(const PoolParamsSpec &spec);
std::uint64_t pool_bwd_flops(const PoolParamsSpec &spec);
double pool_fwd_perfect_cycle_count(const poplar::Graph &graph, const PoolParamsSpec &spec);
double pool_bwd_perfect_cycle_count(const poplar::Graph &graph, const PoolParamsSpec &spec);
std::unique_ptr<poplar::Tensor> pool(poplar::Graph &graph, const PoolParamsSpec &spec, const poplar::Tensor &input, const poplar::OptionFlags &options, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> pool_input_gradient(poplar::Graph &graph, const PoolParamsSpec &spec, const poplar::Tensor &input, const poplar::Tensor &pooled, const poplar::Tensor &pooled_gradient, bool use_scaled_gradient, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> pool_input_gradient_chans(poplar::Graph &graph, const PoolParamsSpec &spec, std::uint32_t fwd_chans_per_group, const poplar::Tensor &pooled_gradient, poplar::program::Sequence &seq);
std::unique_ptr<TensorPairHandle> spatial_soft_max_2d(poplar::Graph &graph, const poplar::Tensor &fields, float temperature, bool disable_softmax, poplar::program::Sequence &seq);
rust::Vec<std::uint8_t> lstm_default_cell_order();
rust::Vec<std::uint8_t> gru_default_cell_order();
std::uint64_t lstm_basic_cell_flops(const RnnParamsSpec&, std::uint8_t pass);
std::uint64_t gru_basic_cell_flops(const RnnParamsSpec&, std::uint8_t pass);
std::unique_ptr<poplar::Tensor> lstm_create_initial_output(poplar::Graph&, const RnnParamsSpec&, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<poplar::Tensor> lstm_create_initial_cell_state(poplar::Graph&, const RnnParamsSpec&, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<TensorPairHandle> lstm_create_weights_kernel(poplar::Graph&, const RnnParamsSpec&, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<poplar::Tensor> lstm_create_weights_biases(poplar::Graph&, const RnnParamsSpec&, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<TensorPairHandle> gru_create_weights_kernel(poplar::Graph&, const RnnParamsSpec&, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<poplar::Tensor> gru_create_weights_biases(poplar::Graph&, const RnnParamsSpec&, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<poplar::Tensor> gru_create_attention(poplar::Graph&, const RnnParamsSpec&, const poplar::OptionFlags&);

std::unique_ptr<RnnStateHandle> lstm_bwd_with_wu(
    poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&,
    const RnnStateHandle&, const poplar::Tensor&, const RnnWeightsHandle&,
    const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&,
    std::uintptr_t, std::uintptr_t, RnnWeightsHandle&, const poplar::OptionFlags&,
    std::uintptr_t);
std::unique_ptr<poplar::Tensor> lstm_state_get_as_tensor(const RnnStateHandle&);
void lstm_zero_initial_state(poplar::Graph&, const RnnStateHandle&, poplar::program::Sequence&);
std::unique_ptr<RnnStateHandle> lstm_bwd(
    poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&,
    const RnnStateHandle&, const poplar::Tensor&, const RnnWeightsHandle&,
    const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&,
    std::uintptr_t, std::uintptr_t, std::uintptr_t,
    const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<RnnWeightsHandle> lstm_wu(
    poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&,
    const RnnStateHandle&, const poplar::Tensor&, const poplar::Tensor&,
    const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&,
    const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<RnnFwdHandle> au_gru_fwd(poplar::Graph&, const RnnParamsSpec&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, bool, const poplar::Tensor&, poplar::program::Sequence&, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<RnnFwdHandle> au_gru_fwd_with_steps(poplar::Graph&, const RnnParamsSpec&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, bool, const poplar::Tensor&, poplar::program::Sequence&, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<GruBwdHandle> gru_bwd(poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, bool, bool, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<GruBwdHandle> gru_bwd_with_steps(poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, bool, bool, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<GruBwdHandle> au_gru_bwd(poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, bool, bool, const poplar::Tensor&, bool, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<GruBwdHandle> au_gru_bwd_with_steps(poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, bool, bool, const poplar::Tensor&, bool, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<poplar::Tensor> gru_bwd_output_gradient(const GruBwdHandle&);
bool gru_bwd_has_input_gradient(const GruBwdHandle&);
std::unique_ptr<poplar::Tensor> gru_bwd_input_gradient(const GruBwdHandle&);
bool gru_bwd_has_intermediates(const GruBwdHandle&);
std::unique_ptr<poplar::Tensor> gru_bwd_intermediates(const GruBwdHandle&);
bool gru_bwd_has_attention_gradient(const GruBwdHandle&);
std::unique_ptr<poplar::Tensor> gru_bwd_attention_gradient(const GruBwdHandle&);
std::unique_ptr<RnnWeightsHandle> au_gru_wu(poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<GruBwdWithWuHandle> gru_bwd_with_wu(poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, bool, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<GruBwdWithWuHandle> gru_bwd_with_wu_steps(poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, bool, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<GruBwdWithWuHandle> au_gru_bwd_with_wu(poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, bool, RnnWeightsHandle&, const poplar::Tensor&, bool, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<GruBwdWithWuHandle> au_gru_bwd_with_wu_steps(poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, bool, RnnWeightsHandle&, const poplar::Tensor&, bool, const poplar::OptionFlags&, std::uintptr_t);
std::unique_ptr<poplar::Tensor> gru_bwd_wu_output_gradient(const GruBwdWithWuHandle&);
bool gru_bwd_wu_has_input_gradient(const GruBwdWithWuHandle&);
std::unique_ptr<poplar::Tensor> gru_bwd_wu_input_gradient(const GruBwdWithWuHandle&);
bool gru_bwd_wu_has_attention_gradient(const GruBwdWithWuHandle&);
std::unique_ptr<poplar::Tensor> gru_bwd_wu_attention_gradient(const GruBwdWithWuHandle&);
std::unique_ptr<RnnWeightsHandle> gru_bwd_wu_weights(const GruBwdWithWuHandle&);
std::unique_ptr<TensorPairHandle> batch_norm_distributed_statistics(std::uintptr_t, const poplar::Tensor&, float, poplar::program::Sequence&, bool, std::uintptr_t, std::uint32_t, bool, std::uint8_t, const poplar::OptionFlags&);
std::unique_ptr<poplar::Tensor> batch_norm_distributed_gradients(std::uintptr_t, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&, std::uintptr_t, std::uint32_t, std::uint8_t, const poplar::OptionFlags&);
std::unique_ptr<poplar::Tensor> batch_norm_distributed_gradients_with_mean(std::uintptr_t, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&, std::uintptr_t, std::uint32_t, std::uint8_t, const poplar::OptionFlags&);
struct RnnLoopParamsHandle { ::popnn::rnn::RnnParams value; }; struct RnnSliceHandle { ::popnn::rnn::RnnSlice value; }; struct RnnBatchwiseFlagsHandle { ::popnn::rnn::RnnBatchwiseFlags value; }; struct TimeStepStateHandle { ::popnn::rnn::TimeStepState value; }; struct StateSequenceHandle { ::popnn::rnn::StateSequence value; };
std::unique_ptr<RnnLoopParamsHandle> rnn_loop_params_new(std::uint8_t,std::size_t,std::size_t,rust::Slice<const std::size_t>); std::unique_ptr<RnnLoopParamsHandle> rnn_loop_params_new_variable(std::uint8_t,std::size_t,std::size_t,const poplar::Tensor&,rust::Slice<const std::size_t>); std::size_t rnn_loop_params_max_shards(const RnnLoopParamsHandle&,const poplar::Graph&); std::size_t rnn_loop_params_input_bytes(const RnnLoopParamsHandle&,const poplar::Graph&); std::size_t rnn_loop_params_output_bytes(const RnnLoopParamsHandle&,const poplar::Graph&); bool rnn_loop_params_variable(const RnnLoopParamsHandle&); bool rnn_loop_params_batch_variable(const RnnLoopParamsHandle&);
std::unique_ptr<poplar::Tensor> rnn_loop_create_initial_state(poplar::Graph&,const RnnLoopParamsHandle&,bool,std::uint32_t,std::uint32_t,rust::Str); std::unique_ptr<poplar::Tensor> rnn_loop_create_recurrent_tensor(poplar::Graph&,const RnnLoopParamsHandle&,std::uint32_t,std::uint32_t,rust::Str); std::unique_ptr<poplar::Tensor> rnn_loop_create_input_tensor(poplar::Graph&,const RnnLoopParamsHandle&,std::uint32_t,rust::Str); std::unique_ptr<poplar::Tensor> rnn_loop_create_output_tensor(poplar::Graph&,const RnnLoopParamsHandle&,std::uint32_t,std::uint32_t,rust::Str); std::unique_ptr<poplar::Tensor> rnn_loop_shift_tensor(poplar::Graph&,const RnnLoopParamsHandle&,const poplar::Tensor&,const poplar::Tensor&,poplar::program::Sequence&,std::uint32_t,rust::Str); std::unique_ptr<StateSequenceHandle> rnn_loop_state_sequence_new(const poplar::Tensor&,std::size_t);
std::unique_ptr<poplar::Tensor> rnn_loop_slice_input(const RnnSliceHandle&,std::size_t); std::unique_ptr<poplar::Tensor> rnn_loop_slice_interim_in(const RnnSliceHandle&); std::unique_ptr<poplar::Tensor> rnn_loop_slice_interim_out(const RnnSliceHandle&); std::unique_ptr<poplar::Tensor> rnn_loop_slice_output(const RnnSliceHandle&,std::size_t); bool rnn_loop_flags_valid(const RnnBatchwiseFlagsHandle&); std::unique_ptr<poplar::Tensor> rnn_loop_flags_mask(const RnnBatchwiseFlagsHandle&); std::unique_ptr<poplar::Tensor> rnn_loop_flags_inverse(const RnnBatchwiseFlagsHandle&); std::unique_ptr<poplar::Tensor> rnn_loop_time_begin(const TimeStepStateHandle&); std::unique_ptr<poplar::Tensor> rnn_loop_time_counter(const TimeStepStateHandle&); std::unique_ptr<poplar::Tensor> rnn_loop_time_variable_flag(const TimeStepStateHandle&); std::unique_ptr<poplar::Tensor> rnn_loop_state_output(const StateSequenceHandle&); std::size_t rnn_loop_state_index(const StateSequenceHandle&);
// popnn::rnn::Rnn callback overloads (Rnn.hpp:234/251/304/357). Callback states are owned by shared_ptrs
// whose deleters call drop_popnn_rnn_{loop,gather}_state.
struct RnnLoopResultHandle { std::vector<poplar::Tensor> outputs; poplar::Tensor interimOut; bool hasInterimOut = false; };
std::unique_ptr<RnnSliceHandle> rnn_loop_slice_from_address(std::size_t);
std::unique_ptr<RnnBatchwiseFlagsHandle> rnn_loop_flags_from_address(std::size_t);
std::unique_ptr<TimeStepStateHandle> rnn_loop_time_from_address(std::size_t);
std::unique_ptr<::poplar_shim::TensorList> rnn_loop_vector_to_list(std::size_t);
void rnn_loop_list_to_vector(std::size_t, const ::poplar_shim::TensorList&);
std::unique_ptr<RnnLoopResultHandle> rnn_loop_run(std::size_t, const RnnLoopParamsHandle&, bool, const ::poplar_shim::TensorList&, std::size_t, const ::poplar_shim::TensorList&, std::size_t, bool, const ::poplar_shim::TensorList&, const ::poplar_shim::TensorList&, poplar::program::Sequence&, std::size_t, std::uint32_t, poplar::OptionFlags&, rust::Str);
std::unique_ptr<RnnLoopResultHandle> rnn_loop_run_gather(std::size_t, const RnnLoopParamsHandle&, const ::poplar_shim::TensorList&, std::size_t, const ::poplar_shim::TensorList&, const poplar::Tensor&, std::uint32_t, poplar::program::Sequence&, std::size_t, const ::poplar_shim::TensorList&, std::size_t, std::uint32_t, std::uint32_t, poplar::OptionFlags&, rust::Str);
std::unique_ptr<::poplar_shim::TensorList> rnn_loop_result_outputs(const RnnLoopResultHandle&);
bool rnn_loop_result_has_interim_out(const RnnLoopResultHandle&);
std::unique_ptr<poplar::Tensor> rnn_loop_result_interim_out(const RnnLoopResultHandle&);
std::unique_ptr<RnnWeightsHandle> gru_wu(
    poplar::Graph&, const RnnParamsSpec&, poplar::program::Sequence&,
    const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&,
    const RnnWeightsHandle&, const poplar::Tensor&, const poplar::Tensor&,
    const poplar::OptionFlags&, std::uintptr_t);

} // namespace popnn
} // namespace poplar_shim
