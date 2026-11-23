#include "popnn.h"

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "graph.h"
#include "poplar-sys/src/bridge/popnn.rs.h"
#include "poplar-sys/src/bridge/poplin.rs.h"

namespace poplar_shim {
namespace popnn {
namespace {

// Codes are shared with rust/poplar/src/popnn/mod.rs (NonLinearity, LossType).
::popnn::NonLinearityType nonlinearity_kind(std::uint8_t code) {
  switch (code) {
  case 0:
    return ::popnn::NonLinearityType::SIGMOID;
  case 1:
    return ::popnn::NonLinearityType::HARD_SIGMOID;
  case 2:
    return ::popnn::NonLinearityType::RELU;
  case 3:
    return ::popnn::NonLinearityType::TANH;
  case 4:
    return ::popnn::NonLinearityType::GELU;
  case 5:
    return ::popnn::NonLinearityType::GELU_ERF;
  case 6:
    return ::popnn::NonLinearityType::SWISH;
  case 7:
    return ::popnn::NonLinearityType::SOFTMAX;
  case 8:
    return ::popnn::NonLinearityType::SOFTMAX_STABLE;
  case 9:
    return ::popnn::NonLinearityType::SOFTMAX_SCALED;
  default:
    break;
  }
  throw std::invalid_argument("unknown popnn NonLinearityType code");
}

::popnn::LossType loss_kind(std::uint8_t code) {
  switch (code) {
  case 0:
    return ::popnn::SUM_SQUARED_LOSS;
  case 1:
    return ::popnn::CROSS_ENTROPY_LOSS;
  default:
    break;
  }
  throw std::invalid_argument("unknown popnn LossType code");
}

::popnn::lstm::LstmParams make_lstm_params(const RnnParamsSpec &spec) {
  return ::popnn::lstm::LstmParams(
      element_type(spec.data_type), spec.batch_size, spec.time_steps,
      std::vector<std::size_t>(spec.layer_sizes.begin(), spec.layer_sizes.end()),
      nonlinearity_kind(spec.activation), nonlinearity_kind(spec.recurrent_activation));
}

::popnn::gru::GruParams make_gru_params(const RnnParamsSpec &spec) {
  ::popnn::gru::GruParams params(
      element_type(spec.data_type), spec.batch_size, spec.time_steps,
      std::vector<std::size_t>(spec.layer_sizes.begin(), spec.layer_sizes.end()),
      nonlinearity_kind(spec.activation), nonlinearity_kind(spec.recurrent_activation));
  params.resetAfter = spec.reset_after;
  return params;
}

} // namespace

void add_codelets(poplar::Graph &graph) { ::popnn::addCodelets(graph); }

std::unique_ptr<poplar::Tensor> nonlinearity(poplar::Graph &graph, std::uint8_t kind,
                                             const poplar::Tensor &t,
                                             poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(
      ::popnn::nonLinearity(graph, nonlinearity_kind(kind), t, seq));
}

void nonlinearity_in_place(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &t,
                           poplar::program::Sequence &seq) {
  ::popnn::nonLinearityInPlace(graph, nonlinearity_kind(kind), t, seq);
}

std::unique_ptr<poplar::Tensor> log_softmax(poplar::Graph &graph, const poplar::Tensor &t,
                                            poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::logSoftmax(graph, t, seq));
}

void log_softmax_in_place(poplar::Graph &graph, const poplar::Tensor &t,
                          poplar::program::Sequence &seq) {
  ::popnn::logSoftmaxInPlace(graph, t, seq);
}

void calc_loss(poplar::Graph &graph, const poplar::Tensor &model_outputs,
               const poplar::Tensor &expected, const poplar::Tensor &loss,
               const poplar::Tensor &deltas, std::uint8_t loss_type,
               poplar::program::Sequence &seq) {
  seq.add(::popnn::calcLoss(graph, model_outputs, expected, loss, deltas, loss_kind(loss_type)));
}

void calc_loss_scaled(poplar::Graph &graph, const poplar::Tensor &model_outputs,
                      const poplar::Tensor &expected, const poplar::Tensor &loss,
                      const poplar::Tensor &deltas, const poplar::Tensor &deltas_scale,
                      const poplar::Tensor &model_output_scaling, std::uint8_t loss_type,
                      poplar::program::Sequence &seq) {
  seq.add(::popnn::calcLoss(graph, model_outputs, expected, loss, deltas, deltas_scale,
                            model_output_scaling, loss_kind(loss_type)));
}

std::unique_ptr<::poplar_shim::poplin::MatMulPrePlanList> lstm_get_matmul_preplan_parameters(const RnnParamsSpec &spec, const poplar::OptionFlags &opts) { auto v=::popnn::lstm::getMatMulPrePlanParameters(make_lstm_params(spec),opts); auto r=std::make_unique<::poplar_shim::poplin::MatMulPrePlanList>(); for(auto &x:v) r->inner.push_back(x); return r; }
std::unique_ptr<::poplar_shim::poplin::MatMulPrePlanList> lstm_tensor_shape_get_matmul_preplan_parameters(const LstmTensorShapeParamsHandle &p,const poplar::OptionFlags &opts) { auto v=::popnn::lstm::getMatMulPrePlanParameters(p.value,opts); auto r=std::make_unique<::poplar_shim::poplin::MatMulPrePlanList>(); for(auto &x:v) r->inner.push_back(x); return r; }
std::unique_ptr<LstmTensorShapeParamsHandle> lstm_params_with_tensor_shape(const RnnParamsSpec &s,const poplar::Tensor &t) { return std::make_unique<LstmTensorShapeParamsHandle>(LstmTensorShapeParamsHandle{::popnn::lstm::LstmParams(element_type(s.data_type),s.batch_size,s.time_steps,t,std::vector<std::size_t>(s.layer_sizes.begin(),s.layer_sizes.end()),nonlinearity_kind(s.activation),nonlinearity_kind(s.recurrent_activation))}); }
std::unique_ptr<GruTensorShapeParamsHandle> gru_params_with_tensor_shape(const RnnParamsSpec &s,const poplar::Tensor &t) { auto p=::popnn::gru::GruParams(element_type(s.data_type),s.batch_size,s.time_steps,t,std::vector<std::size_t>(s.layer_sizes.begin(),s.layer_sizes.end()),nonlinearity_kind(s.activation),nonlinearity_kind(s.recurrent_activation)); p.resetAfter=s.reset_after; return std::make_unique<GruTensorShapeParamsHandle>(GruTensorShapeParamsHandle{std::move(p)}); }
std::unique_ptr<poplar::Tensor> lstm_create_input(poplar::Graph &graph,
                                                  const RnnParamsSpec &spec,
                                                  const poplar::OptionFlags &options) {
  return std::make_unique<poplar::Tensor>(::popnn::lstm::createInput(
      graph, make_lstm_params(spec), poplar::DebugContext(), options));
}

std::unique_ptr<RnnStateHandle> lstm_create_initial_state(poplar::Graph &graph,
                                                          const RnnParamsSpec &spec,
                                                          const poplar::OptionFlags &options) {
  auto state = ::popnn::lstm::createInitialState(graph, make_lstm_params(spec),
                                           poplar::DebugContext(), options);
  return std::make_unique<RnnStateHandle>(RnnStateHandle{state.output, state.cellState});
}

std::unique_ptr<RnnWeightsHandle> lstm_create_weights(poplar::Graph &graph,
                                                      const RnnParamsSpec &spec,
                                                      const poplar::OptionFlags &options) {
  auto weights = ::popnn::lstm::createWeights(graph, make_lstm_params(spec), poplar::DebugContext(),
                                        options);
  return std::make_unique<RnnWeightsHandle>(
      RnnWeightsHandle{weights.inputWeights, weights.outputWeights, weights.biases});
}

std::unique_ptr<RnnFwdHandle> lstm_fwd(poplar::Graph &graph, const RnnParamsSpec &spec,
                                       const RnnStateHandle &state_init,
                                       const poplar::Tensor &input,
                                       const RnnWeightsHandle &weights, bool keep_intermediates,
                                       poplar::program::Sequence &seq,
                                       const poplar::OptionFlags &options) {
  ::popnn::lstm::LstmState init{state_init.output, state_init.cell_state};
  ::popnn::lstm::LstmWeights lstm_weights{weights.input, weights.output, weights.biases};
  poplar::Tensor intermediates;
  auto result = ::popnn::lstm::lstmFwd(graph, make_lstm_params(spec), init, input, lstm_weights,
                                 keep_intermediates ? &intermediates : nullptr, seq,
                                 poplar::DebugContext(), options);
  auto handle = std::make_unique<RnnFwdHandle>();
  handle->output = result.first;
  handle->cell_state = result.second;
  handle->has_cell_state = true;
  handle->intermediates = intermediates;
  handle->has_intermediates = keep_intermediates;
  return handle;
}

std::unique_ptr<poplar::Tensor> gru_create_input(poplar::Graph &graph,
                                                 const RnnParamsSpec &spec,
                                                 const poplar::OptionFlags &options) {
  return std::make_unique<poplar::Tensor>(::popnn::gru::createInput(
      graph, make_gru_params(spec), poplar::DebugContext(), options, nullptr));
}

std::unique_ptr<poplar::Tensor> gru_create_initial_state(poplar::Graph &graph,
                                                         const RnnParamsSpec &spec,
                                                         const poplar::OptionFlags &options) {
  return std::make_unique<poplar::Tensor>(::popnn::gru::createInitialState(
      graph, make_gru_params(spec), poplar::DebugContext(), options, nullptr));
}

std::unique_ptr<RnnWeightsHandle> gru_create_weights(poplar::Graph &graph,
                                                     const RnnParamsSpec &spec,
                                                     const poplar::OptionFlags &options) {
  auto weights = ::popnn::gru::createWeights(graph, make_gru_params(spec), poplar::DebugContext(),
                                        options);
  return std::make_unique<RnnWeightsHandle>(
      RnnWeightsHandle{weights.inputWeights, weights.outputWeights, weights.biases});
}

std::unique_ptr<RnnFwdHandle> gru_fwd(poplar::Graph &graph, const RnnParamsSpec &spec,
                                      const poplar::Tensor &state_init,
                                      const poplar::Tensor &input,
                                      const RnnWeightsHandle &weights, bool keep_intermediates,
                                      poplar::program::Sequence &seq,
                                      const poplar::OptionFlags &options) {
  ::popnn::gru::GruWeights gru_weights{weights.input, weights.output, weights.biases};
  poplar::Tensor intermediates;
  auto output = ::popnn::gru::gruFwd(graph, make_gru_params(spec), state_init, input, gru_weights,
                                keep_intermediates ? &intermediates : nullptr, seq,
                                poplar::DebugContext(), options);
  auto handle = std::make_unique<RnnFwdHandle>();
  handle->output = output;
  handle->has_cell_state = false;
  handle->intermediates = intermediates;
  handle->has_intermediates = keep_intermediates;
  return handle;
}

std::unique_ptr<poplar::Tensor> rnn_weights_input(const RnnWeightsHandle &weights) {
  return std::make_unique<poplar::Tensor>(weights.input);
}

std::unique_ptr<poplar::Tensor> rnn_weights_output(const RnnWeightsHandle &weights) {
  return std::make_unique<poplar::Tensor>(weights.output);
}

std::unique_ptr<poplar::Tensor> rnn_weights_biases(const RnnWeightsHandle &weights) {
  return std::make_unique<poplar::Tensor>(weights.biases);
}

std::unique_ptr<poplar::Tensor> rnn_state_output(const RnnStateHandle &state) {
  return std::make_unique<poplar::Tensor>(state.output);
}

std::unique_ptr<poplar::Tensor> rnn_state_cell(const RnnStateHandle &state) {
  return std::make_unique<poplar::Tensor>(state.cell_state);
}

std::unique_ptr<poplar::Tensor> rnn_fwd_output(const RnnFwdHandle &fwd) {
  return std::make_unique<poplar::Tensor>(fwd.output);
}

bool rnn_fwd_has_cell_state(const RnnFwdHandle &fwd) { return fwd.has_cell_state; }

std::unique_ptr<poplar::Tensor> rnn_fwd_cell_state(const RnnFwdHandle &fwd) {
  return std::make_unique<poplar::Tensor>(fwd.cell_state);
}

bool rnn_fwd_has_intermediates(const RnnFwdHandle &fwd) { return fwd.has_intermediates; }

std::unique_ptr<poplar::Tensor> rnn_fwd_intermediates(const RnnFwdHandle &fwd) {
  return std::make_unique<poplar::Tensor>(fwd.intermediates);
}

std::unique_ptr<poplar::Tensor> nl_sigmoid(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::sigmoid(graph, t, seq));
}

void nl_sigmoid_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  ::popnn::sigmoidInPlace(graph, t, seq);
}

std::unique_ptr<poplar::Tensor> nl_relu(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::relu(graph, t, seq));
}

void nl_relu_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  ::popnn::reluInPlace(graph, t, seq);
}

std::unique_ptr<poplar::Tensor> nl_tanh(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::tanh(graph, t, seq));
}

void nl_tanh_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  ::popnn::tanhInPlace(graph, t, seq);
}

std::unique_ptr<poplar::Tensor> nl_gelu(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::gelu(graph, t, seq));
}

void nl_gelu_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  ::popnn::geluInPlace(graph, t, seq);
}

std::unique_ptr<poplar::Tensor> nl_gelu_erf(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::geluErf(graph, t, seq));
}

void nl_gelu_erf_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  ::popnn::geluErfInPlace(graph, t, seq);
}

std::unique_ptr<poplar::Tensor> nl_swish(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::swish(graph, t, seq));
}

void nl_swish_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  ::popnn::swishInPlace(graph, t, seq);
}

std::unique_ptr<poplar::Tensor> nl_softmax(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::softmax(graph, t, seq));
}

void nl_softmax_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  ::popnn::softmaxInPlace(graph, t, seq);
}

std::unique_ptr<poplar::Tensor> nl_softmax_stable(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::softmaxStable(graph, t, seq));
}

void nl_softmax_stable_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  ::popnn::softmaxStableInPlace(graph, t, seq);
}

std::unique_ptr<poplar::Tensor> nl_scaled_softmax_stable(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::scaledSoftmaxStable(graph, t, seq));
}

void nl_scaled_softmax_stable_in_place(poplar::Graph &graph, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  ::popnn::scaledSoftmaxStableInPlace(graph, t, seq);
}

rust::String nonlinearity_as_string(std::uint8_t kind) {
  return rust::String(std::string(::popnn::asString(nonlinearity_kind(kind))));
}

rust::String nonlinearity_to_string(std::uint8_t kind) {
  std::ostringstream os;
  os << nonlinearity_kind(kind);
  return rust::String(os.str());
}

void calc_accuracy(poplar::Graph &graph, const poplar::Tensor &model_outputs,
                   const poplar::Tensor &expected, const poplar::Tensor &num_correct,
                   poplar::program::Sequence &seq) {
  seq.add(::popnn::calcAccuracy(graph, model_outputs, expected, num_correct));
}

void calc_loss_accuracy(poplar::Graph &graph, const poplar::Tensor &model_outputs,
                        const poplar::Tensor &expected, const poplar::Tensor &loss,
                        const poplar::Tensor &deltas, const poplar::Tensor &num_correct,
                        std::uint8_t loss_type, poplar::program::Sequence &seq) {
  seq.add(::popnn::calcLoss(graph, model_outputs, expected, loss, deltas, num_correct,
                            loss_kind(loss_type)));
}

void calc_loss_accuracy_scaled(poplar::Graph &graph, const poplar::Tensor &model_outputs,
                               const poplar::Tensor &expected, const poplar::Tensor &loss,
                               const poplar::Tensor &deltas, const poplar::Tensor &deltas_scale,
                               const poplar::Tensor &model_output_scaling,
                               const poplar::Tensor &num_correct, std::uint8_t loss_type,
                               poplar::program::Sequence &seq) {
  seq.add(::popnn::calcLoss(graph, model_outputs, expected, loss, deltas, deltas_scale,
                            model_output_scaling, num_correct, loss_kind(loss_type)));
}

std::unique_ptr<poplar::Tensor> arg_max(poplar::Graph &graph, const poplar::Tensor &input,
                                        poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::argMax(graph, input, seq));
}

std::unique_ptr<poplar::Tensor> arg_min(poplar::Graph &graph, const poplar::Tensor &input,
                                        poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::argMin(graph, input, seq));
}

std::unique_ptr<TensorPairHandle> max_and_arg_max(poplar::Graph &graph,
                                                  const poplar::Tensor &input,
                                                  poplar::program::Sequence &seq) {
  auto result = ::popnn::maxAndArgMax(graph, input, seq);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}

std::unique_ptr<TensorPairHandle> min_and_arg_min(poplar::Graph &graph,
                                                  const poplar::Tensor &input,
                                                  poplar::program::Sequence &seq) {
  auto result = ::popnn::minAndArgMin(graph, input, seq);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}

std::unique_ptr<TensorPairHandle> top_k(poplar::Graph &graph, const poplar::Tensor &input,
                                        std::uint32_t k, bool sort,
                                        poplar::program::Sequence &seq) {
  poplar::Tensor indices;
  poplar::Tensor values = ::popnn::topK(graph, input, indices, k, sort, seq);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{values, indices});
}

std::unique_ptr<poplar::Tensor> tensor_pair_first(const TensorPairHandle &pair) {
  return std::make_unique<poplar::Tensor>(pair.first);
}

std::unique_ptr<poplar::Tensor> tensor_pair_second(const TensorPairHandle &pair) {
  return std::make_unique<poplar::Tensor>(pair.second);
}

void nonlinearity_in_place_on_set(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &t, poplar::ComputeSet &cs) {
  ::popnn::nonLinearityInPlace(graph, nonlinearity_kind(kind), t, cs);
}

float nonlinearity_in_place_scaled(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  float scaling = 1.0f;
  ::popnn::nonLinearityInPlace(graph, nonlinearity_kind(kind), t, scaling, seq);
  return scaling;
}

float nonlinearity_in_place_scaled_on_set(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &t, poplar::ComputeSet &cs) {
  float scaling = 1.0f;
  ::popnn::nonLinearityInPlace(graph, nonlinearity_kind(kind), t, scaling, cs);
  return scaling;
}

std::unique_ptr<ScaledTensorHandle> nonlinearity_scaled(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &t, poplar::program::Sequence &seq) {
  auto handle = std::make_unique<ScaledTensorHandle>();
  handle->tensor = ::popnn::nonLinearity(graph, nonlinearity_kind(kind), t, handle->scaling, seq);
  return handle;
}

std::unique_ptr<poplar::Tensor> scaled_tensor(const ScaledTensorHandle &scaled) {
  return std::make_unique<poplar::Tensor>(scaled.tensor);
}

float scaled_scaling(const ScaledTensorHandle &scaled) { return scaled.scaling; }

std::unique_ptr<poplar::Tensor> nonlinearity_input_gradient_on_set(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &act, const poplar::Tensor &out_gradient, poplar::ComputeSet &cs) {
  return std::make_unique<poplar::Tensor>(::popnn::nonLinearityInputGradient(graph, nonlinearity_kind(kind), act, out_gradient, cs));
}

std::unique_ptr<poplar::Tensor> nonlinearity_input_gradient(poplar::Graph &graph, std::uint8_t kind, const poplar::Tensor &act, const poplar::Tensor &out_gradient, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::nonLinearityInputGradient(graph, nonlinearity_kind(kind), act, out_gradient, seq));
}

rust::String nonlinearity_vertex_template_string(std::uint8_t kind) {
  return rust::String(::poputil::VertexTemplateToString<::popnn::NonLinearityType>::to_string(nonlinearity_kind(kind)));
}

std::unique_ptr<TensorPairHandle> layer_norm_statistics(poplar::Graph &graph, const poplar::Tensor &acts, float eps, bool unbiased_var_estimate, bool stable_algo, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::ln::layerNormStatistics(graph, acts, eps, seq, unbiased_var_estimate, stable_algo, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}

std::unique_ptr<poplar::Tensor> layer_norm_whiten(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::ln::layerNormWhiten(graph, acts, mean, inv_std_dev, seq, poplar::DebugContext(), options));
}

std::unique_ptr<TensorPairHandle> layer_norm_normalise(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &gamma, const poplar::Tensor &beta, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::ln::layerNormalise(graph, acts, gamma, beta, mean, inv_std_dev, seq, poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}

std::unique_ptr<TensorPairHandle> layer_norm_param_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::ln::layerNormParamGradients(graph, acts, grads_in, mean, inv_std_dev, seq, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}

std::unique_ptr<TensorPairHandle> layer_norm_param_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::ln::layerNormParamGradients(graph, acts_whitened, grads_in, seq, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}

std::unique_ptr<poplar::Tensor> layer_norm_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::ln::layerNormGradients(graph, acts, grads_in, mean, inv_std_dev, gamma, seq, element_type(partials_code), poplar::DebugContext(), options));
}

std::unique_ptr<poplar::Tensor> layer_norm_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::ln::layerNormGradients(graph, acts_whitened, grads_in, inv_std_dev, gamma, seq, element_type(partials_code), poplar::DebugContext(), options));
}

void layer_norm_param_update(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, float scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  ::popnn::ln::layerNormParamUpdate(graph, gamma_delta, beta_delta, scale, gamma, beta, seq, poplar::DebugContext(), options);
}

void layer_norm_param_update_tensor_scale(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, const poplar::Tensor &scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  ::popnn::ln::layerNormParamUpdate(graph, gamma_delta, beta_delta, scale, gamma, beta, seq, poplar::DebugContext(), options);
}

std::unique_ptr<TensorPairHandle> bn_statistics(poplar::Graph &graph, const poplar::Tensor &acts, float eps, bool unbiased_var_estimate, bool stable_algo, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::bn::batchNormStatistics(graph, acts, eps, seq, unbiased_var_estimate, stable_algo, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<poplar::Tensor> bn_whiten(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::bn::batchNormWhiten(graph, acts, mean, inv_std_dev, seq, poplar::DebugContext(), options));
}
std::unique_ptr<TensorPairHandle> bn_normalise(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &gamma, const poplar::Tensor &beta, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::bn::batchNormalise(graph, acts, gamma, beta, mean, inv_std_dev, seq, poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<TensorPairHandle> bn_param_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::bn::batchNormParamGradients(graph, acts, grads_in, mean, inv_std_dev, seq, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<TensorPairHandle> bn_param_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::bn::batchNormParamGradients(graph, acts_whitened, grads_in, seq, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<poplar::Tensor> bn_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::bn::batchNormGradients(graph, acts, grads_in, mean, inv_std_dev, gamma, seq, element_type(partials_code), poplar::DebugContext(), options));
}
std::unique_ptr<poplar::Tensor> bn_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::bn::batchNormGradients(graph, acts_whitened, grads_in, inv_std_dev, gamma, seq, element_type(partials_code), poplar::DebugContext(), options));
}
void bn_param_update(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, float scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  ::popnn::bn::batchNormParamUpdate(graph, gamma_delta, beta_delta, scale, gamma, beta, seq, poplar::DebugContext(), options);
}
void bn_param_update_tensor_scale(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, const poplar::Tensor &scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  ::popnn::bn::batchNormParamUpdate(graph, gamma_delta, beta_delta, scale, gamma, beta, seq, poplar::DebugContext(), options);
}

std::unique_ptr<TensorPairHandle> gn_statistics(poplar::Graph &graph, const poplar::Tensor &acts, float eps, std::uint32_t num_groups, bool unbiased_var_estimate, bool stable_algo, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::gn::groupNormStatistics(graph, acts, eps, seq, num_groups, unbiased_var_estimate, stable_algo, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<poplar::Tensor> gn_whiten(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::gn::groupNormWhiten(graph, acts, mean, inv_std_dev, seq, poplar::DebugContext(), options));
}
std::unique_ptr<TensorPairHandle> gn_normalise(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &gamma, const poplar::Tensor &beta, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::gn::groupNormalise(graph, acts, gamma, beta, mean, inv_std_dev, seq, poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<TensorPairHandle> gn_param_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::gn::groupNormParamGradients(graph, acts, grads_in, mean, inv_std_dev, seq, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<TensorPairHandle> gn_param_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::gn::groupNormParamGradients(graph, acts_whitened, grads_in, seq, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<poplar::Tensor> gn_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::gn::groupNormGradients(graph, acts, grads_in, mean, inv_std_dev, gamma, seq, element_type(partials_code), poplar::DebugContext(), options));
}
std::unique_ptr<poplar::Tensor> gn_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::gn::groupNormGradients(graph, acts_whitened, grads_in, inv_std_dev, gamma, seq, element_type(partials_code), poplar::DebugContext(), options));
}
void gn_param_update(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, float scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  ::popnn::gn::groupNormParamUpdate(graph, gamma_delta, beta_delta, scale, gamma, beta, seq, poplar::DebugContext(), options);
}
void gn_param_update_tensor_scale(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, const poplar::Tensor &scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  ::popnn::gn::groupNormParamUpdate(graph, gamma_delta, beta_delta, scale, gamma, beta, seq, poplar::DebugContext(), options);
}

std::unique_ptr<TensorPairHandle> in_statistics(poplar::Graph &graph, const poplar::Tensor &acts, float eps, bool unbiased_var_estimate, bool stable_algo, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::in::instanceNormStatistics(graph, acts, eps, seq, unbiased_var_estimate, stable_algo, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<poplar::Tensor> in_whiten(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::in::instanceNormWhiten(graph, acts, mean, inv_std_dev, seq, poplar::DebugContext(), options));
}
std::unique_ptr<TensorPairHandle> in_normalise(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &gamma, const poplar::Tensor &beta, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::in::instanceNormalise(graph, acts, gamma, beta, mean, inv_std_dev, seq, poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<TensorPairHandle> in_param_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::in::instanceNormParamGradients(graph, acts, grads_in, mean, inv_std_dev, seq, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<TensorPairHandle> in_param_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  auto result = ::popnn::in::instanceNormParamGradients(graph, acts_whitened, grads_in, seq, element_type(partials_code), poplar::DebugContext(), options);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
std::unique_ptr<poplar::Tensor> in_gradients(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &grads_in, const poplar::Tensor &mean, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::in::instanceNormGradients(graph, acts, grads_in, mean, inv_std_dev, gamma, seq, element_type(partials_code), poplar::DebugContext(), options));
}
std::unique_ptr<poplar::Tensor> in_gradients_whitened(poplar::Graph &graph, const poplar::Tensor &acts_whitened, const poplar::Tensor &grads_in, const poplar::Tensor &inv_std_dev, const poplar::Tensor &gamma, std::uint8_t partials_code, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::in::instanceNormGradients(graph, acts_whitened, grads_in, inv_std_dev, gamma, seq, element_type(partials_code), poplar::DebugContext(), options));
}
void in_param_update(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, float scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  ::popnn::in::instanceNormParamUpdate(graph, gamma_delta, beta_delta, scale, gamma, beta, seq, poplar::DebugContext(), options);
}
void in_param_update_tensor_scale(poplar::Graph &graph, const poplar::Tensor &gamma_delta, const poplar::Tensor &beta_delta, const poplar::Tensor &scale, poplar::Tensor &gamma, poplar::Tensor &beta, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  ::popnn::in::instanceNormParamUpdate(graph, gamma_delta, beta_delta, scale, gamma, beta, seq, poplar::DebugContext(), options);
}

std::uint64_t in_fwd_flops(std::uint64_t num_channels, std::uint64_t acts_per_channel, bool compute_stats) {
  return ::popnn::in::getFwdFlops(num_channels, acts_per_channel, compute_stats);
}
std::uint64_t in_bwd_flops(std::uint64_t num_channels, std::uint64_t acts_per_channel) {
  return ::popnn::in::getBwdFlops(num_channels, acts_per_channel);
}
std::uint64_t in_wu_flops(std::uint64_t num_channels, std::uint64_t acts_per_channel) {
  return ::popnn::in::getWuFlops(num_channels, acts_per_channel);
}
std::uint64_t norm_fwd_flops(std::size_t statistics_size, std::size_t num_acts_elements, bool compute_stats) {
  return ::popnn::getNormFwdFlops(statistics_size, num_acts_elements, compute_stats);
}
std::uint64_t norm_bwd_flops(std::size_t statistics_size, std::size_t num_acts_elements) {
  return ::popnn::getNormBwdFlops(statistics_size, num_acts_elements);
}
std::uint64_t norm_wu_flops(std::size_t params_size, std::size_t num_acts_elements) {
  return ::popnn::getNormWuFlops(params_size, num_acts_elements);
}
std::unique_ptr<poplar::Tensor> norm_create_gamma(poplar::Graph &graph, const poplar::Tensor &acts) {
  return std::make_unique<poplar::Tensor>(::popnn::createNormGamma(graph, acts, poplar::DebugContext()));
}
std::unique_ptr<poplar::Tensor> norm_create_beta(poplar::Graph &graph, const poplar::Tensor &acts) {
  return std::make_unique<poplar::Tensor>(::popnn::createNormBeta(graph, acts, poplar::DebugContext()));
}
std::unique_ptr<TensorPairHandle> norm_create_params(poplar::Graph &graph, const poplar::Tensor &acts) {
  auto result = ::popnn::createNormParams(graph, acts, poplar::DebugContext());
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}

std::unique_ptr<poplar::Tensor> bn_normalise_affine(poplar::Graph &graph, const poplar::Tensor &acts, const poplar::Tensor &combined_multiplicand, const poplar::Tensor &addend, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::bn::batchNormalise(graph, acts, combined_multiplicand, addend, seq, poplar::DebugContext(), options));
}

namespace {

::popnn::PoolingType pooling_kind(std::uint8_t code) {
  switch (code) {
  case 0:
    return ::popnn::PoolingType::MAX;
  case 1:
    return ::popnn::PoolingType::AVG;
  case 2:
    return ::popnn::PoolingType::SUM;
  default:
    break;
  }
  throw std::invalid_argument("unknown popnn PoolingType code");
}

::popnn::pooling::PoolParams make_pool_params(const PoolParamsSpec &spec) {
  return ::popnn::pooling::PoolParams(
      pooling_kind(spec.pooling_type),
      std::vector<std::size_t>(spec.input_field_shape.begin(), spec.input_field_shape.end()),
      std::vector<std::size_t>(spec.kernel_shape.begin(), spec.kernel_shape.end()),
      std::vector<unsigned>(spec.stride.begin(), spec.stride.end()),
      std::vector<int>(spec.lower.begin(), spec.lower.end()),
      std::vector<int>(spec.upper.begin(), spec.upper.end()), spec.num_channels,
      spec.batch_size, element_type(spec.data_type));
}

} // namespace

rust::String pooling_as_string(std::uint8_t kind) {
  return rust::String(std::string(::popnn::pooling::asString(pooling_kind(kind))));
}

rust::String pool_params_to_string(const PoolParamsSpec &spec) {
  std::ostringstream os;
  os << make_pool_params(spec);
  return rust::String(os.str());
}

rust::Vec<std::size_t> pool_output_field_shape(const PoolParamsSpec &spec) {
  rust::Vec<std::size_t> shape;
  for (std::size_t dim : ::popnn::pooling::getOutputFieldShape(make_pool_params(spec))) {
    shape.push_back(dim);
  }
  return shape;
}

std::uint64_t pool_fwd_flops(const PoolParamsSpec &spec) {
  return ::popnn::pooling::getFwdFlops(make_pool_params(spec));
}

std::uint64_t pool_bwd_flops(const PoolParamsSpec &spec) {
  return ::popnn::pooling::getBwdFlops(make_pool_params(spec));
}

double pool_fwd_perfect_cycle_count(const poplar::Graph &graph, const PoolParamsSpec &spec) {
  return ::popnn::pooling::getFwdPerfectCycleCount(graph, make_pool_params(spec));
}

double pool_bwd_perfect_cycle_count(const poplar::Graph &graph, const PoolParamsSpec &spec) {
  return ::popnn::pooling::getBwdPerfectCycleCount(graph, make_pool_params(spec));
}

std::unique_ptr<poplar::Tensor> pool(poplar::Graph &graph, const PoolParamsSpec &spec, const poplar::Tensor &input, const poplar::OptionFlags &options, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::pooling::pool(graph, make_pool_params(spec), input, seq, poplar::DebugContext(), options));
}

std::unique_ptr<poplar::Tensor> pool_input_gradient(poplar::Graph &graph, const PoolParamsSpec &spec, const poplar::Tensor &input, const poplar::Tensor &pooled, const poplar::Tensor &pooled_gradient, bool use_scaled_gradient, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::pooling::poolInputGradient(graph, make_pool_params(spec), input, pooled, pooled_gradient, use_scaled_gradient, seq, poplar::DebugContext()));
}

std::unique_ptr<poplar::Tensor> pool_input_gradient_chans(poplar::Graph &graph, const PoolParamsSpec &spec, std::uint32_t fwd_chans_per_group, const poplar::Tensor &pooled_gradient, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::popnn::pooling::poolInputGradient(graph, make_pool_params(spec), fwd_chans_per_group, pooled_gradient, seq, poplar::DebugContext()));
}

std::unique_ptr<TensorPairHandle> spatial_soft_max_2d(poplar::Graph &graph, const poplar::Tensor &fields, float temperature, bool disable_softmax, poplar::program::Sequence &seq) {
  auto result = ::popnn::spatialSoftMax2D(graph, seq, fields, temperature, disable_softmax, poplar::DebugContext());
  return std::make_unique<TensorPairHandle>(TensorPairHandle{result.first, result.second});
}
rust::Vec<std::uint8_t> lstm_default_cell_order() {
  rust::Vec<std::uint8_t> out;
  for (auto unit : ::popnn::lstm::getDefaultBasicLstmCellOrder()) out.push_back(static_cast<std::uint8_t>(unit));
  return out;
}
rust::Vec<std::uint8_t> gru_default_cell_order() {
  rust::Vec<std::uint8_t> out;
  for (auto unit : ::popnn::gru::getDefaultBasicGruCellOrder()) out.push_back(static_cast<std::uint8_t>(unit));
  return out;
}
std::uint64_t lstm_basic_cell_flops(const RnnParamsSpec& s, std::uint8_t pass) {
  auto p = make_lstm_params(s);
  switch (pass) {
  case 0: return ::popnn::lstm::getBasicLstmCellFwdFlops(p);
  case 1: return ::popnn::lstm::getBasicLstmCellBwdFlops(p);
  case 2: return ::popnn::lstm::getBasicLstmCellWuFlops(p);
  default: throw std::invalid_argument("unknown LSTM flops pass");
  }
}
std::uint64_t gru_basic_cell_flops(const RnnParamsSpec& s, std::uint8_t pass) {
  auto p = make_gru_params(s);
  switch (pass) {
  case 0: return ::popnn::gru::getBasicGruCellFwdFlops(p);
  case 1: return ::popnn::gru::getBasicGruCellBwdFlops(p);
  case 2: return ::popnn::gru::getBasicGruCellWuFlops(p);
  default: throw std::invalid_argument("unknown GRU flops pass");
  }
}
std::unique_ptr<poplar::Tensor> lstm_create_initial_output(poplar::Graph& g, const RnnParamsSpec& s, const poplar::OptionFlags& o, std::uintptr_t cache_addr) {
  auto* c = reinterpret_cast<::poplin::PlanningCache*>(cache_addr);
  return std::make_unique<poplar::Tensor>(::popnn::lstm::createInitialOutput(g, make_lstm_params(s), poplar::DebugContext(), o, c));
}
std::unique_ptr<poplar::Tensor> lstm_create_initial_cell_state(poplar::Graph& g, const RnnParamsSpec& s, const poplar::OptionFlags& o, std::uintptr_t cache_addr) {
  auto* c = reinterpret_cast<::poplin::PlanningCache*>(cache_addr);
  return std::make_unique<poplar::Tensor>(::popnn::lstm::createInitialCellState(g, make_lstm_params(s), poplar::DebugContext(), o, c));
}
std::unique_ptr<TensorPairHandle> lstm_create_weights_kernel(poplar::Graph& g, const RnnParamsSpec& s, const poplar::OptionFlags& o, std::uintptr_t cache_addr) {
  auto* c = reinterpret_cast<::poplin::PlanningCache*>(cache_addr);
  auto r = ::popnn::lstm::createWeightsKernel(g, make_lstm_params(s), poplar::DebugContext(), o, c);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{r.first, r.second});
}
std::unique_ptr<poplar::Tensor> lstm_create_weights_biases(poplar::Graph& g, const RnnParamsSpec& s, const poplar::OptionFlags& o, std::uintptr_t cache_addr) {
  auto* c = reinterpret_cast<::poplin::PlanningCache*>(cache_addr);
  return std::make_unique<poplar::Tensor>(::popnn::lstm::createWeightsBiases(g, make_lstm_params(s), poplar::DebugContext(), o, c));
}
std::unique_ptr<TensorPairHandle> gru_create_weights_kernel(poplar::Graph& g, const RnnParamsSpec& s, const poplar::OptionFlags& o, std::uintptr_t cache_addr) {
  auto* c = reinterpret_cast<::poplin::PlanningCache*>(cache_addr);
  auto r = ::popnn::gru::createWeightsKernel(g, make_gru_params(s), poplar::DebugContext(), o, c);
  return std::make_unique<TensorPairHandle>(TensorPairHandle{r.first, r.second});
}
std::unique_ptr<poplar::Tensor> gru_create_weights_biases(poplar::Graph& g, const RnnParamsSpec& s, const poplar::OptionFlags& o, std::uintptr_t cache_addr) {
  auto* c = reinterpret_cast<::poplin::PlanningCache*>(cache_addr);
  return std::make_unique<poplar::Tensor>(::popnn::gru::createWeightsBiases(g, make_gru_params(s), poplar::DebugContext(), o, c));
}
std::unique_ptr<poplar::Tensor> gru_create_attention(poplar::Graph& g, const RnnParamsSpec& s, const poplar::OptionFlags& o) {
  return std::make_unique<poplar::Tensor>(::popnn::gru::createAttention(g, make_gru_params(s), poplar::DebugContext(), o));
}

std::unique_ptr<RnnStateHandle> lstm_bwd_with_wu(
    poplar::Graph& graph, const RnnParamsSpec& spec, poplar::program::Sequence& seq,
    const RnnStateHandle& fwd_state_init, const poplar::Tensor& fwd_intermediates,
    const RnnWeightsHandle& weights, const poplar::Tensor& input,
    const poplar::Tensor& output, const poplar::Tensor& output_grad,
    std::uintptr_t last_state_addr, std::uintptr_t input_grad_addr,
    RnnWeightsHandle& weights_grad, const poplar::OptionFlags& options,
    std::uintptr_t cache_addr) {
  ::popnn::lstm::LstmState init{fwd_state_init.output, fwd_state_init.cell_state};
  ::popnn::lstm::LstmWeights weights_value{weights.input, weights.output, weights.biases};
  ::popnn::lstm::LstmWeights weights_grad_value{
      weights_grad.input, weights_grad.output, weights_grad.biases};
  ::popnn::lstm::LstmState last_state;
  const ::popnn::lstm::LstmState* last_state_ptr = nullptr;
  if (last_state_addr != 0) {
    const auto* handle = reinterpret_cast<const RnnStateHandle*>(last_state_addr);
    last_state = ::popnn::lstm::LstmState{handle->output, handle->cell_state};
    last_state_ptr = &last_state;
  }
  auto* input_grad_ptr = input_grad_addr == 0
      ? nullptr
      : reinterpret_cast<poplar::Tensor*>(input_grad_addr);
  auto* cache = reinterpret_cast<::poplin::PlanningCache*>(cache_addr);
  auto result = ::popnn::lstm::lstmBwdWithWU(
      graph, make_lstm_params(spec), seq, init, fwd_intermediates, weights_value,
      input, output, output_grad, last_state_ptr, input_grad_ptr, weights_grad_value,
      poplar::DebugContext(), options, cache);
  weights_grad.input = weights_grad_value.inputWeights;
  weights_grad.output = weights_grad_value.outputWeights;
  weights_grad.biases = weights_grad_value.biases;
  return std::make_unique<RnnStateHandle>(
      RnnStateHandle{result.output, result.cellState});
}
std::unique_ptr<poplar::Tensor> lstm_state_get_as_tensor(const RnnStateHandle& state) {
  return std::make_unique<poplar::Tensor>(
      ::popnn::lstm::LstmState{state.output, state.cell_state}.getAsTensor());
}
void lstm_zero_initial_state(poplar::Graph& graph, const RnnStateHandle& state,
                             poplar::program::Sequence& seq) {
  ::popnn::lstm::zeroInitialState(
      graph, ::popnn::lstm::LstmState{state.output, state.cell_state}, seq);
}
std::unique_ptr<RnnStateHandle> lstm_bwd(
    poplar::Graph& graph, const RnnParamsSpec& spec, poplar::program::Sequence& seq,
    const RnnStateHandle& fwd_state_init, const poplar::Tensor& fwd_intermediates,
    const RnnWeightsHandle& weights, const poplar::Tensor& input,
    const poplar::Tensor& output, const poplar::Tensor& output_grad,
    std::uintptr_t last_state_addr, std::uintptr_t input_grad_addr,
    std::uintptr_t bwd_intermediates_addr, const poplar::OptionFlags& options,
    std::uintptr_t cache_addr) {
  ::popnn::lstm::LstmState init{fwd_state_init.output, fwd_state_init.cell_state};
  ::popnn::lstm::LstmWeights weights_value{weights.input, weights.output, weights.biases};
  ::popnn::lstm::LstmState last_state;
  const ::popnn::lstm::LstmState* last_state_ptr = nullptr;
  if (last_state_addr != 0) {
    const auto* handle = reinterpret_cast<const RnnStateHandle*>(last_state_addr);
    last_state = ::popnn::lstm::LstmState{handle->output, handle->cell_state};
    last_state_ptr = &last_state;
  }
  auto* input_grad_ptr = input_grad_addr == 0 ? nullptr : reinterpret_cast<poplar::Tensor*>(input_grad_addr);
  auto* bwd_intermediates_ptr = bwd_intermediates_addr == 0 ? nullptr : reinterpret_cast<poplar::Tensor*>(bwd_intermediates_addr);
  auto* cache = reinterpret_cast<::poplin::PlanningCache*>(cache_addr);
  auto result = ::popnn::lstm::lstmBwd(
      graph, make_lstm_params(spec), seq, init, fwd_intermediates, weights_value,
      input, output, output_grad, last_state_ptr, input_grad_ptr,
      bwd_intermediates_ptr, poplar::DebugContext(), options, cache);
  return std::make_unique<RnnStateHandle>(RnnStateHandle{result.output, result.cellState});
}
std::unique_ptr<RnnWeightsHandle> lstm_wu(
    poplar::Graph& graph, const RnnParamsSpec& spec, poplar::program::Sequence& seq,
    const RnnStateHandle& fwd_state_init, const poplar::Tensor& fwd_intermediates,
    const poplar::Tensor& bwd_intermediates, const RnnWeightsHandle& weights,
    const poplar::Tensor& input, const poplar::Tensor& output,
    const poplar::OptionFlags& options, std::uintptr_t cache_addr) {
  ::popnn::lstm::LstmState init{fwd_state_init.output, fwd_state_init.cell_state};
  ::popnn::lstm::LstmWeights weights_value{weights.input, weights.output, weights.biases};
  auto result = ::popnn::lstm::lstmWU(
      graph, make_lstm_params(spec), seq, init, fwd_intermediates, bwd_intermediates,
      weights_value, input, output, poplar::DebugContext(), options,
      reinterpret_cast<::poplin::PlanningCache*>(cache_addr));
  return std::make_unique<RnnWeightsHandle>(
      RnnWeightsHandle{result.inputWeights, result.outputWeights, result.biases});
}
std::unique_ptr<RnnFwdHandle> au_gru_fwd(poplar::Graph&g,const RnnParamsSpec&s,const poplar::Tensor&init,const poplar::Tensor&input,const RnnWeightsHandle&w,bool keep,const poplar::Tensor&att,poplar::program::Sequence&seq,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases};poplar::Tensor inter;auto out=::popnn::gru::auGruFwd(g,make_gru_params(s),init,input,ww,keep?&inter:nullptr,att,seq,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));auto r=std::make_unique<RnnFwdHandle>();r->output=out;r->has_intermediates=keep;r->intermediates=inter;return r;}
std::unique_ptr<RnnFwdHandle> au_gru_fwd_with_steps(poplar::Graph&g,const RnnParamsSpec&s,const poplar::Tensor&init,const poplar::Tensor&input,const poplar::Tensor&steps,const RnnWeightsHandle&w,bool keep,const poplar::Tensor&att,poplar::program::Sequence&seq,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases};poplar::Tensor inter;auto out=::popnn::gru::auGruFwd(g,make_gru_params(s),init,input,steps,ww,keep?&inter:nullptr,att,seq,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));auto r=std::make_unique<RnnFwdHandle>();r->output=out;r->has_intermediates=keep;r->intermediates=inter;return r;}
std::unique_ptr<GruBwdHandle> gru_bwd(poplar::Graph&g,const RnnParamsSpec&s,poplar::program::Sequence&seq,const poplar::Tensor&init,const poplar::Tensor&fi,const RnnWeightsHandle&w,const poplar::Tensor&input,const poplar::Tensor&out,const poplar::Tensor&grad,bool want_input,bool want_inter,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases};poplar::Tensor ig,bi;auto og=::popnn::gru::gruBwd(g,make_gru_params(s),seq,init,fi,ww,input,out,grad,want_input?&ig:nullptr,want_inter?&bi:nullptr,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));return std::make_unique<GruBwdHandle>(GruBwdHandle{og,ig,bi,{},want_input,want_inter,false});}
std::unique_ptr<GruBwdHandle> gru_bwd_with_steps(poplar::Graph&g,const RnnParamsSpec&s,poplar::program::Sequence&seq,const poplar::Tensor&init,const poplar::Tensor&fi,const RnnWeightsHandle&w,const poplar::Tensor&input,const poplar::Tensor&steps,const poplar::Tensor&out,const poplar::Tensor&grad,bool want_input,bool want_inter,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases};poplar::Tensor ig,bi;auto og=::popnn::gru::gruBwd(g,make_gru_params(s),seq,init,fi,ww,input,steps,out,grad,want_input?&ig:nullptr,want_inter?&bi:nullptr,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));return std::make_unique<GruBwdHandle>(GruBwdHandle{og,ig,bi,{},want_input,want_inter,false});}
std::unique_ptr<GruBwdHandle> au_gru_bwd(poplar::Graph&g,const RnnParamsSpec&s,poplar::program::Sequence&seq,const poplar::Tensor&init,const poplar::Tensor&fi,const RnnWeightsHandle&w,const poplar::Tensor&input,const poplar::Tensor&out,const poplar::Tensor&grad,bool want_input,bool want_inter,const poplar::Tensor&att,bool want_att,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases};poplar::Tensor ig,bi,ag;auto og=::popnn::gru::auGruBwd(g,make_gru_params(s),seq,init,fi,ww,input,out,grad,want_input?&ig:nullptr,want_inter?&bi:nullptr,att,want_att?&ag:nullptr,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));return std::make_unique<GruBwdHandle>(GruBwdHandle{og,ig,bi,ag,want_input,want_inter,want_att});}
std::unique_ptr<GruBwdHandle> au_gru_bwd_with_steps(poplar::Graph&g,const RnnParamsSpec&s,poplar::program::Sequence&seq,const poplar::Tensor&init,const poplar::Tensor&fi,const RnnWeightsHandle&w,const poplar::Tensor&input,const poplar::Tensor&steps,const poplar::Tensor&out,const poplar::Tensor&grad,bool want_input,bool want_inter,const poplar::Tensor&att,bool want_att,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases};poplar::Tensor ig,bi,ag;auto og=::popnn::gru::auGruBwd(g,make_gru_params(s),seq,init,fi,ww,input,steps,out,grad,want_input?&ig:nullptr,want_inter?&bi:nullptr,att,want_att?&ag:nullptr,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));return std::make_unique<GruBwdHandle>(GruBwdHandle{og,ig,bi,ag,want_input,want_inter,want_att});}
std::unique_ptr<poplar::Tensor> gru_bwd_output_gradient(const GruBwdHandle&v){return std::make_unique<poplar::Tensor>(v.output_gradient);} bool gru_bwd_has_input_gradient(const GruBwdHandle&v){return v.has_input_gradient;} std::unique_ptr<poplar::Tensor> gru_bwd_input_gradient(const GruBwdHandle&v){return std::make_unique<poplar::Tensor>(v.input_gradient);} bool gru_bwd_has_intermediates(const GruBwdHandle&v){return v.has_intermediates;} std::unique_ptr<poplar::Tensor> gru_bwd_intermediates(const GruBwdHandle&v){return std::make_unique<poplar::Tensor>(v.intermediates);} bool gru_bwd_has_attention_gradient(const GruBwdHandle&v){return v.has_attention_gradient;} std::unique_ptr<poplar::Tensor> gru_bwd_attention_gradient(const GruBwdHandle&v){return std::make_unique<poplar::Tensor>(v.attention_gradient);}
std::unique_ptr<RnnWeightsHandle> au_gru_wu(poplar::Graph&g,const RnnParamsSpec&s,poplar::program::Sequence&seq,const poplar::Tensor&init,const poplar::Tensor&fi,const poplar::Tensor&bi,const RnnWeightsHandle&w,const poplar::Tensor&input,const poplar::Tensor&out,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases};auto r=::popnn::gru::auGruWU(g,make_gru_params(s),seq,init,fi,bi,ww,input,out,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));return std::make_unique<RnnWeightsHandle>(RnnWeightsHandle{r.inputWeights,r.outputWeights,r.biases});}
std::unique_ptr<GruBwdWithWuHandle> gru_bwd_with_wu(poplar::Graph&g,const RnnParamsSpec&s,poplar::program::Sequence&seq,const poplar::Tensor&init,const poplar::Tensor&fi,const RnnWeightsHandle&w,const poplar::Tensor&input,const poplar::Tensor&out,const poplar::Tensor&grad,bool want_input,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases},wg;poplar::Tensor ig;auto og=::popnn::gru::gruBwdWithWU(g,make_gru_params(s),seq,init,fi,ww,input,out,grad,want_input?&ig:nullptr,wg,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));return std::make_unique<GruBwdWithWuHandle>(GruBwdWithWuHandle{og,ig,{},want_input,false,RnnWeightsHandle{wg.inputWeights,wg.outputWeights,wg.biases}});}
std::unique_ptr<GruBwdWithWuHandle> gru_bwd_with_wu_steps(poplar::Graph&g,const RnnParamsSpec&s,poplar::program::Sequence&seq,const poplar::Tensor&init,const poplar::Tensor&fi,const RnnWeightsHandle&w,const poplar::Tensor&input,const poplar::Tensor&steps,const poplar::Tensor&out,const poplar::Tensor&grad,bool want_input,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases},wg;poplar::Tensor ig;auto og=::popnn::gru::gruBwdWithWU(g,make_gru_params(s),seq,init,fi,ww,input,steps,out,grad,want_input?&ig:nullptr,wg,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));return std::make_unique<GruBwdWithWuHandle>(GruBwdWithWuHandle{og,ig,{},want_input,false,RnnWeightsHandle{wg.inputWeights,wg.outputWeights,wg.biases}});}
std::unique_ptr<GruBwdWithWuHandle> au_gru_bwd_with_wu(poplar::Graph&g,const RnnParamsSpec&s,poplar::program::Sequence&seq,const poplar::Tensor&init,const poplar::Tensor&fi,const RnnWeightsHandle&w,const poplar::Tensor&input,const poplar::Tensor&out,const poplar::Tensor&grad,bool want_input,RnnWeightsHandle&weights_grad,const poplar::Tensor&att,bool want_att,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases},wg{weights_grad.input,weights_grad.output,weights_grad.biases};poplar::Tensor ig,ag;auto og=::popnn::gru::auGruBwdWithWU(g,make_gru_params(s),seq,init,fi,ww,input,out,grad,want_input?&ig:nullptr,wg,att,want_att?&ag:nullptr,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));weights_grad=RnnWeightsHandle{wg.inputWeights,wg.outputWeights,wg.biases};return std::make_unique<GruBwdWithWuHandle>(GruBwdWithWuHandle{og,ig,ag,want_input,want_att,weights_grad});}
std::unique_ptr<GruBwdWithWuHandle> au_gru_bwd_with_wu_steps(poplar::Graph&g,const RnnParamsSpec&s,poplar::program::Sequence&seq,const poplar::Tensor&init,const poplar::Tensor&fi,const RnnWeightsHandle&w,const poplar::Tensor&input,const poplar::Tensor&steps,const poplar::Tensor&out,const poplar::Tensor&grad,bool want_input,RnnWeightsHandle&weights_grad,const poplar::Tensor&att,bool want_att,const poplar::OptionFlags&o,std::uintptr_t ca){::popnn::gru::GruWeights ww{w.input,w.output,w.biases},wg{weights_grad.input,weights_grad.output,weights_grad.biases};poplar::Tensor ig,ag;auto og=::popnn::gru::auGruBwdWithWU(g,make_gru_params(s),seq,init,fi,ww,input,steps,out,grad,want_input?&ig:nullptr,wg,att,want_att?&ag:nullptr,poplar::DebugContext(),o,reinterpret_cast<::poplin::PlanningCache*>(ca));weights_grad=RnnWeightsHandle{wg.inputWeights,wg.outputWeights,wg.biases};return std::make_unique<GruBwdWithWuHandle>(GruBwdWithWuHandle{og,ig,ag,want_input,want_att,weights_grad});}
std::unique_ptr<poplar::Tensor> gru_bwd_wu_output_gradient(const GruBwdWithWuHandle&v){return std::make_unique<poplar::Tensor>(v.output_gradient);} bool gru_bwd_wu_has_input_gradient(const GruBwdWithWuHandle&v){return v.has_input_gradient;} std::unique_ptr<poplar::Tensor> gru_bwd_wu_input_gradient(const GruBwdWithWuHandle&v){return std::make_unique<poplar::Tensor>(v.input_gradient);} bool gru_bwd_wu_has_attention_gradient(const GruBwdWithWuHandle&v){return v.has_attention_gradient;} std::unique_ptr<poplar::Tensor> gru_bwd_wu_attention_gradient(const GruBwdWithWuHandle&v){return std::make_unique<poplar::Tensor>(v.attention_gradient);} std::unique_ptr<RnnWeightsHandle> gru_bwd_wu_weights(const GruBwdWithWuHandle&v){return std::make_unique<RnnWeightsHandle>(v.weights);}
namespace {
::poplin::DistributedNormReduceCallback make_bn_reduce_callback(std::uintptr_t state) {
  auto owner=std::shared_ptr<std::uintptr_t>(new std::uintptr_t(state),[](std::uintptr_t*p){poplar_shim::poplin::drop_poplin_norm_state(*p);delete p;});
  return [owner](poplar::Graph&g,const std::vector<poplar::Tensor>&inputs,poplar::program::Sequence&seq,unsigned group,const poplar::DebugContext&debug,const poplar::OptionFlags&opts){
    if(!poplar_shim::poplin::run_poplin_norm_state(*owner,reinterpret_cast<std::size_t>(&g),reinterpret_cast<std::size_t>(&inputs),reinterpret_cast<std::size_t>(&seq),group,debug.getPathName(),reinterpret_cast<std::size_t>(&opts))){auto e=poplar_shim::poplin::poplin_norm_state_error(*owner);throw std::runtime_error(std::string(e.data(),e.size()));}
    auto raw=reinterpret_cast<::poplar_shim::TensorList*>(poplar_shim::poplin::take_poplin_norm_state(*owner));if(!raw)throw std::runtime_error(std::string("distributed batch norm callback returned no TensorList"));std::unique_ptr<::poplar_shim::TensorList> list(raw);return std::move(list->items);
  };
}
}
std::unique_ptr<TensorPairHandle> batch_norm_distributed_statistics(std::uintptr_t ga,const poplar::Tensor&a,float eps,poplar::program::Sequence&s,bool unbiased,std::uintptr_t state,std::uint32_t n,bool stable,std::uint8_t partials,const poplar::OptionFlags&o){auto r=::popnn::bn::distributedBatchNormStatistics(*reinterpret_cast<poplar::Graph*>(ga),a,eps,s,unbiased,make_bn_reduce_callback(state),n,stable,poplar_shim::element_type(partials),poplar::DebugContext(),o);return std::make_unique<TensorPairHandle>(TensorPairHandle{r.first,r.second});}
std::unique_ptr<poplar::Tensor> batch_norm_distributed_gradients(std::uintptr_t ga,const poplar::Tensor&a,const poplar::Tensor&grads,const poplar::Tensor&inv,const poplar::Tensor&gamma,poplar::program::Sequence&s,std::uintptr_t state,std::uint32_t n,std::uint8_t partials,const poplar::OptionFlags&o){return std::make_unique<poplar::Tensor>(::popnn::bn::distributedBatchNormGradients(*reinterpret_cast<poplar::Graph*>(ga),a,grads,inv,gamma,s,make_bn_reduce_callback(state),n,poplar_shim::element_type(partials),poplar::DebugContext(),o));}
std::unique_ptr<poplar::Tensor> batch_norm_distributed_gradients_with_mean(std::uintptr_t ga,const poplar::Tensor&a,const poplar::Tensor&grads,const poplar::Tensor&mean,const poplar::Tensor&inv,const poplar::Tensor&gamma,poplar::program::Sequence&s,std::uintptr_t state,std::uint32_t n,std::uint8_t partials,const poplar::OptionFlags&o){return std::make_unique<poplar::Tensor>(::popnn::bn::distributedBatchNormGradients(*reinterpret_cast<poplar::Graph*>(ga),a,grads,mean,inv,gamma,s,make_bn_reduce_callback(state),n,poplar_shim::element_type(partials),poplar::DebugContext(),o));}
std::unique_ptr<RnnLoopParamsHandle> rnn_loop_params_new(std::uint8_t c,std::size_t b,std::size_t t,rust::Slice<const std::size_t> l){return std::make_unique<RnnLoopParamsHandle>(RnnLoopParamsHandle{::popnn::rnn::RnnParams(element_type(c),b,t,std::vector<std::size_t>(l.begin(),l.end()))});}
std::unique_ptr<RnnLoopParamsHandle> rnn_loop_params_new_variable(std::uint8_t c,std::size_t b,std::size_t t,const poplar::Tensor&v,rust::Slice<const std::size_t> l){return std::make_unique<RnnLoopParamsHandle>(RnnLoopParamsHandle{::popnn::rnn::RnnParams(element_type(c),b,t,v,std::vector<std::size_t>(l.begin(),l.end()))});}
std::size_t rnn_loop_params_max_shards(const RnnLoopParamsHandle&p,const poplar::Graph&g){return p.value.getMaxShards(g);} std::size_t rnn_loop_params_input_bytes(const RnnLoopParamsHandle&p,const poplar::Graph&g){return p.value.getInputBytesPerTile(g);} std::size_t rnn_loop_params_output_bytes(const RnnLoopParamsHandle&p,const poplar::Graph&g){return p.value.getOutputBytesPerTile(g);} bool rnn_loop_params_variable(const RnnLoopParamsHandle&p){return p.value.variableTimeSteps();} bool rnn_loop_params_batch_variable(const RnnLoopParamsHandle&p){return p.value.batchVariableTimeSteps();}
std::unique_ptr<poplar::Tensor> rnn_loop_create_initial_state(poplar::Graph&g,const RnnLoopParamsHandle&p,bool o,std::uint32_t m,std::uint32_t n,rust::Str d){return std::make_unique<poplar::Tensor>(::popnn::rnn::createInitialState(g,p.value,o,m,n,poplar::DebugContext(std::string(d.data(),d.size()))));} std::unique_ptr<poplar::Tensor> rnn_loop_create_recurrent_tensor(poplar::Graph&g,const RnnLoopParamsHandle&p,std::uint32_t z,std::uint32_t n,rust::Str d){return std::make_unique<poplar::Tensor>(::popnn::rnn::createRecurrentTensor(g,p.value,z,n,poplar::DebugContext(std::string(d.data(),d.size()))));} std::unique_ptr<poplar::Tensor> rnn_loop_create_input_tensor(poplar::Graph&g,const RnnLoopParamsHandle&p,std::uint32_t n,rust::Str d){return std::make_unique<poplar::Tensor>(::popnn::rnn::createInputTensor(g,p.value,n,poplar::DebugContext(std::string(d.data(),d.size()))));}
std::unique_ptr<poplar::Tensor> rnn_loop_create_output_tensor(poplar::Graph&g,const RnnLoopParamsHandle&p,std::uint32_t m,std::uint32_t n,rust::Str d){auto c=poplar::DebugContext(std::string(d.data(),d.size()));auto v=m==1?::popnn::rnn::createOutputTensor(g,p.value,n,c) : ::popnn::rnn::createOutputTensor(g,p.value,m,n,c);return std::make_unique<poplar::Tensor>(v);} std::unique_ptr<poplar::Tensor> rnn_loop_shift_tensor(poplar::Graph&g,const RnnLoopParamsHandle&p,const poplar::Tensor&b,const poplar::Tensor&o,poplar::program::Sequence&s,std::uint32_t n,rust::Str d){return std::make_unique<poplar::Tensor>(::popnn::rnn::shiftRnnTensor(g,p.value,b,o,s,n,poplar::DebugContext(std::string(d.data(),d.size()))));} std::unique_ptr<StateSequenceHandle> rnn_loop_state_sequence_new(const poplar::Tensor&o,std::size_t i){return std::make_unique<StateSequenceHandle>(StateSequenceHandle{{o,i}});}
std::unique_ptr<poplar::Tensor> rnn_loop_slice_input(const RnnSliceHandle&v,std::size_t i){if(i>=v.value.inputs.size())throw std::out_of_range("RnnSlice input");return std::make_unique<poplar::Tensor>(v.value.inputs[i]);} std::unique_ptr<poplar::Tensor> rnn_loop_slice_interim_in(const RnnSliceHandle&v){return std::make_unique<poplar::Tensor>(v.value.interimIn);} std::unique_ptr<poplar::Tensor> rnn_loop_slice_interim_out(const RnnSliceHandle&v){return std::make_unique<poplar::Tensor>(v.value.interimOut);} std::unique_ptr<poplar::Tensor> rnn_loop_slice_output(const RnnSliceHandle&v,std::size_t i){if(i>=v.value.outputs.size())throw std::out_of_range("RnnSlice output");return std::make_unique<poplar::Tensor>(v.value.outputs[i]);} bool rnn_loop_flags_valid(const RnnBatchwiseFlagsHandle&v){return v.value.valid();} std::unique_ptr<poplar::Tensor> rnn_loop_flags_mask(const RnnBatchwiseFlagsHandle&v){return std::make_unique<poplar::Tensor>(v.value.mask);} std::unique_ptr<poplar::Tensor> rnn_loop_flags_inverse(const RnnBatchwiseFlagsHandle&v){return std::make_unique<poplar::Tensor>(v.value.inverse);} std::unique_ptr<poplar::Tensor> rnn_loop_time_begin(const TimeStepStateHandle&v){return std::make_unique<poplar::Tensor>(v.value.begin);} std::unique_ptr<poplar::Tensor> rnn_loop_time_counter(const TimeStepStateHandle&v){return std::make_unique<poplar::Tensor>(v.value.counter);} std::unique_ptr<poplar::Tensor> rnn_loop_time_variable_flag(const TimeStepStateHandle&v){return std::make_unique<poplar::Tensor>(v.value.variableSeqFlag);} std::unique_ptr<poplar::Tensor> rnn_loop_state_output(const StateSequenceHandle&v){return std::make_unique<poplar::Tensor>(v.value.output);} std::size_t rnn_loop_state_index(const StateSequenceHandle&v){return v.value.stateIndex;}
std::unique_ptr<RnnWeightsHandle> gru_wu(
    poplar::Graph& graph, const RnnParamsSpec& spec, poplar::program::Sequence& seq,
    const poplar::Tensor& fwd_output_init, const poplar::Tensor& fwd_intermediates,
    const poplar::Tensor& bwd_intermediates, const RnnWeightsHandle& weights,
    const poplar::Tensor& input, const poplar::Tensor& output,
    const poplar::OptionFlags& options, std::uintptr_t cache_addr) {
  ::popnn::gru::GruWeights weights_value{weights.input, weights.output, weights.biases};
  auto result = ::popnn::gru::gruWU(
      graph, make_gru_params(spec), seq, fwd_output_init, fwd_intermediates,
      bwd_intermediates, weights_value, input, output, poplar::DebugContext(),
      options, reinterpret_cast<::poplin::PlanningCache*>(cache_addr));
  return std::make_unique<RnnWeightsHandle>(
      RnnWeightsHandle{result.inputWeights, result.outputWeights, result.biases});
}

} // namespace popnn
} // namespace poplar_shim

namespace poplar_shim {
namespace popnn {
namespace {
poplar::DebugContext rnn_loop_debug(rust::Str debug) { return poplar::DebugContext(std::string(debug.data(), debug.size())); }
[[noreturn]] void rnn_loop_throw(const rust::String &error) { throw std::runtime_error(std::string(error.data(), error.size())); }
std::vector<poplar::Tensor> rnn_loop_vector(const ::poplar_shim::TensorList &list) { return list.items; }
template <class T> std::size_t rnn_loop_address(const T &value) { return reinterpret_cast<std::size_t>(&value); }
std::shared_ptr<std::size_t> rnn_loop_owner(std::size_t state, void (*drop_state)(std::size_t)) {
  return std::shared_ptr<std::size_t>(new std::size_t(state), [drop_state](std::size_t *p) { drop_state(*p); delete p; });
}
::popnn::rnn::LoopBodyType rnn_loop_body(std::shared_ptr<std::size_t> owner) {
  return [owner](poplar::Graph &graph, const ::popnn::rnn::TimeStepState &time, const ::popnn::rnn::RnnBatchwiseFlags &flags,
                 std::vector<poplar::Tensor> &state, const ::popnn::rnn::RnnSlice &slice, std::vector<poplar::Tensor> &created,
                 poplar::program::Sequence *init_prog, const poplar::DebugNameAndId &dnai) -> poplar::program::Sequence {
    if (!run_popnn_rnn_loop_state(*owner, rnn_loop_address(graph), rnn_loop_address(time), rnn_loop_address(flags), rnn_loop_address(state),
                                  rnn_loop_address(slice), rnn_loop_address(created), reinterpret_cast<std::size_t>(init_prog), dnai.getPathName()))
      rnn_loop_throw(popnn_rnn_loop_state_error(*owner));
    auto *raw = reinterpret_cast<poplar::program::Sequence *>(take_popnn_rnn_loop_state(*owner));
    if (!raw) throw std::runtime_error("Rnn loop body returned no Sequence");
    std::unique_ptr<poplar::program::Sequence> body(raw);
    return *body;
  };
}
::popnn::rnn::GatherBodyType rnn_gather_body(std::shared_ptr<std::size_t> owner) {
  return [owner](poplar::Graph &graph, const ::popnn::rnn::RnnSlice &slice, unsigned steps_per_gather,
                 poplar::program::Sequence *init_prog, const poplar::DebugNameAndId &dnai) -> poplar::program::Sequence {
    if (!run_popnn_rnn_gather_state(*owner, rnn_loop_address(graph), rnn_loop_address(slice), steps_per_gather,
                                    reinterpret_cast<std::size_t>(init_prog), dnai.getPathName()))
      rnn_loop_throw(popnn_rnn_gather_state_error(*owner));
    auto *raw = reinterpret_cast<poplar::program::Sequence *>(take_popnn_rnn_gather_state(*owner));
    if (!raw) throw std::runtime_error("Rnn gather body returned no Sequence");
    std::unique_ptr<poplar::program::Sequence> body(raw);
    return *body;
  };
}
::popnn::rnn::StateSequence rnn_loop_state_sequence(std::size_t address) {
  if (!address) return ::popnn::rnn::StateSequence{};
  return reinterpret_cast<const StateSequenceHandle *>(address)->value;
}
} // namespace

std::unique_ptr<RnnSliceHandle> rnn_loop_slice_from_address(std::size_t address) {
  if (!address) throw std::runtime_error("null RnnSlice callback argument");
  return std::make_unique<RnnSliceHandle>(RnnSliceHandle{*reinterpret_cast<const ::popnn::rnn::RnnSlice *>(address)});
}
std::unique_ptr<RnnBatchwiseFlagsHandle> rnn_loop_flags_from_address(std::size_t address) {
  if (!address) throw std::runtime_error("null RnnBatchwiseFlags callback argument");
  return std::make_unique<RnnBatchwiseFlagsHandle>(RnnBatchwiseFlagsHandle{*reinterpret_cast<const ::popnn::rnn::RnnBatchwiseFlags *>(address)});
}
std::unique_ptr<TimeStepStateHandle> rnn_loop_time_from_address(std::size_t address) {
  if (!address) throw std::runtime_error("null TimeStepState callback argument");
  return std::make_unique<TimeStepStateHandle>(TimeStepStateHandle{*reinterpret_cast<const ::popnn::rnn::TimeStepState *>(address)});
}
std::unique_ptr<::poplar_shim::TensorList> rnn_loop_vector_to_list(std::size_t address) {
  if (!address) throw std::runtime_error("null Rnn tensor vector");
  auto out = std::make_unique<::poplar_shim::TensorList>();
  out->items = *reinterpret_cast<const std::vector<poplar::Tensor> *>(address);
  return out;
}
void rnn_loop_list_to_vector(std::size_t address, const ::poplar_shim::TensorList &list) {
  if (!address) throw std::runtime_error("null Rnn tensor vector");
  *reinterpret_cast<std::vector<poplar::Tensor> *>(address) = list.items;
}

std::unique_ptr<RnnLoopResultHandle> rnn_loop_run(std::size_t graph_address, const RnnLoopParamsHandle &params, bool reverse,
    const ::poplar_shim::TensorList &init_state, std::size_t state_sequence, const ::poplar_shim::TensorList &inputs,
    std::size_t interim_in, bool want_interim_out, const ::poplar_shim::TensorList &outputs, const ::poplar_shim::TensorList &created,
    poplar::program::Sequence &prog, std::size_t loop_state, std::uint32_t num_shards, poplar::OptionFlags &options, rust::Str debug) {
  auto owner = rnn_loop_owner(loop_state, &drop_popnn_rnn_loop_state);
  if (!graph_address) throw std::runtime_error("null graph address");
  auto &graph = *reinterpret_cast<poplar::Graph *>(graph_address);
  auto loop_fn = rnn_loop_body(owner);
  auto result = std::make_unique<RnnLoopResultHandle>();
  result->outputs = ::popnn::rnn::Rnn(graph, params.value, reverse, rnn_loop_vector(init_state), rnn_loop_state_sequence(state_sequence),
      rnn_loop_vector(inputs), reinterpret_cast<const poplar::Tensor *>(interim_in), want_interim_out ? &result->interimOut : nullptr,
      rnn_loop_vector(outputs), rnn_loop_vector(created), prog, loop_fn, num_shards, options, rnn_loop_debug(debug));
  result->hasInterimOut = want_interim_out && result->interimOut.valid();
  return result;
}

std::unique_ptr<RnnLoopResultHandle> rnn_loop_run_gather(std::size_t graph_address, const RnnLoopParamsHandle &params,
    const ::poplar_shim::TensorList &init_state, std::size_t state_sequence, const ::poplar_shim::TensorList &inputs,
    const poplar::Tensor &interim_in, std::uint32_t num_temps, poplar::program::Sequence &prog, std::size_t loop_state,
    const ::poplar_shim::TensorList &gather_inputs, std::size_t gather_state, std::uint32_t num_shards, std::uint32_t steps_per_gather,
    poplar::OptionFlags &options, rust::Str debug) {
  auto loop_owner = rnn_loop_owner(loop_state, &drop_popnn_rnn_loop_state);
  auto gather_owner = rnn_loop_owner(gather_state, &drop_popnn_rnn_gather_state);
  if (!graph_address) throw std::runtime_error("null graph address");
  auto &graph = *reinterpret_cast<poplar::Graph *>(graph_address);
  auto loop_fn = rnn_loop_body(loop_owner);
  auto gather_fn = rnn_gather_body(gather_owner);
  auto result = std::make_unique<RnnLoopResultHandle>();
  result->outputs = ::popnn::rnn::Rnn(graph, params.value, rnn_loop_vector(init_state), rnn_loop_state_sequence(state_sequence),
      rnn_loop_vector(inputs), interim_in, num_temps, prog, loop_fn, rnn_loop_vector(gather_inputs), gather_fn, num_shards,
      steps_per_gather, options, rnn_loop_debug(debug));
  return result;
}

std::unique_ptr<::poplar_shim::TensorList> rnn_loop_result_outputs(const RnnLoopResultHandle &result) {
  auto out = std::make_unique<::poplar_shim::TensorList>(); out->items = result.outputs; return out;
}
bool rnn_loop_result_has_interim_out(const RnnLoopResultHandle &result) { return result.hasInterimOut; }
std::unique_ptr<poplar::Tensor> rnn_loop_result_interim_out(const RnnLoopResultHandle &result) {
  if (!result.hasInterimOut) throw std::runtime_error("Rnn produced no interimOut");
  return std::make_unique<poplar::Tensor>(result.interimOut);
}
} // namespace popnn
} // namespace poplar_shim
