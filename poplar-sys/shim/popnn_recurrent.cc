#include "popnn_recurrent.h"
#include "graph.h"
#include "poplar-sys/src/bridge/popnn_recurrent.rs.h"

namespace poplar_shim::popnn_recurrent {
std::unique_ptr<::poplar_shim::poplin::MatMulPrePlanList> rnn_get_matmul_preplan_parameters(std::size_t s,std::size_t b,std::size_t i,std::size_t o,std::uint8_t d,std::uint8_t p,bool inf,bool ff){ auto v=::popnn::rnn::getMatMulPrePlanParameters(s,b,i,o,poplar_shim::element_type(d),poplar_shim::element_type(p),inf,ff); auto r=std::make_unique<::poplar_shim::poplin::MatMulPrePlanList>(); for(auto &x:v) r->inner.push_back(x); return r; }
std::unique_ptr<poplar::Tensor> rnn_fwd_sequence(poplar::Graph&g,poplar::program::Sequence&s,const poplar::Tensor&i,const poplar::Tensor*w,const poplar::Tensor&b,const poplar::Tensor&fw,const poplar::Tensor&bw,const poplar::Tensor&a,std::uint8_t n,std::uint8_t p,bool inf,::poplin::PlanningCache*c){ return std::make_unique<poplar::Tensor>(::popnn::rnn::rnnFwdSequence(g,s,i,w,b,fw,bw,a,static_cast<::popnn::NonLinearityType>(n),poplar_shim::element_type(p),inf,poplar::DebugContext(),c)); }
std::unique_ptr<RnnBwdHandle> rnn_bwd_sequence(poplar::Graph&g,bool wu,bool ignore,poplar::program::Sequence&s,const poplar::Tensor&i,const poplar::Tensor&f,const poplar::Tensor&b,const poplar::Tensor&fw,const poplar::Tensor&bw,const poplar::Tensor&og,const poplar::Tensor&a,std::uint8_t n,std::uint8_t p,::poplin::PlanningCache*c){ auto t=::popnn::rnn::rnnBwdSequence(g,wu,ignore,s,i,f,b,fw,bw,og,a,static_cast<::popnn::NonLinearityType>(n),poplar_shim::element_type(p),poplar::DebugContext(),c); return std::make_unique<RnnBwdHandle>(RnnBwdHandle{std::get<0>(t),std::get<1>(t),std::get<2>(t),std::get<3>(t)}); }
std::unique_ptr<poplar::Tensor> rnn_bwd_input_grad(const RnnBwdHandle&v){return std::make_unique<poplar::Tensor>(v.input_grad);} std::unique_ptr<poplar::Tensor> rnn_bwd_input_delta(const RnnBwdHandle&v){return std::make_unique<poplar::Tensor>(v.input_delta);} std::unique_ptr<poplar::Tensor> rnn_bwd_feedback_delta(const RnnBwdHandle&v){return std::make_unique<poplar::Tensor>(v.feedback_delta);} std::unique_ptr<poplar::Tensor> rnn_bwd_bias_delta(const RnnBwdHandle&v){return std::make_unique<poplar::Tensor>(v.bias_delta);}
std::uint64_t recurrent_fwd_flops(std::uint32_t s, std::uint32_t b, std::uint32_t i, std::uint32_t o, bool has_ff) {
  return ::popnn::rnn::getFwdFlops(s, b, i, o, has_ff);
}
std::uint64_t recurrent_bwd_flops(std::uint32_t s, std::uint32_t b, std::uint32_t i, std::uint32_t o, bool has_ff) {
  return ::popnn::rnn::getBwdFlops(s, b, i, o, has_ff);
}
std::uint64_t recurrent_wu_flops(std::uint32_t s, std::uint32_t b, std::uint32_t i, std::uint32_t o) {
  return ::popnn::rnn::getWuFlops(s, b, i, o);
}
std::unique_ptr<poplar::Tensor> recurrent_create_input(poplar::Graph& g, std::uint32_t steps, std::uint32_t batch, std::uint32_t input, std::uint32_t output, std::uint8_t dtype, std::uint8_t partials, bool inference, std::uintptr_t cache_addr) {
  return std::make_unique<poplar::Tensor>(::popnn::rnn::createInput(g, steps, batch, input, output, poplar_shim::element_type(dtype), poplar_shim::element_type(partials), inference, poplar::DebugContext(), reinterpret_cast<::poplin::PlanningCache*>(cache_addr)));
}
std::unique_ptr<poplar::Tensor> recurrent_create_fwd_state(poplar::Graph& g, std::uint8_t dtype, std::uint32_t batch, std::uint32_t output, poplar::program::Sequence& seq, bool init, bool inference, std::uintptr_t cache_addr) {
  return std::make_unique<poplar::Tensor>(::popnn::rnn::createFwdState(g, poplar_shim::element_type(dtype), batch, output, seq, init, inference, poplar::DebugContext(), reinterpret_cast<::poplin::PlanningCache*>(cache_addr)));
}
std::unique_ptr<poplar::Tensor> recurrent_get_output(const poplar::Tensor& state) {
  return std::make_unique<poplar::Tensor>(::popnn::rnn::getOutputFromFwdState(state));
}
std::unique_ptr<poplar::Tensor> recurrent_create_weights_input(poplar::Graph& g, std::uint32_t steps, std::uint32_t batch, std::uint32_t input, std::uint32_t output, std::uint8_t dtype, std::uint8_t partials, bool inference, std::uintptr_t cache_addr) {
  return std::make_unique<poplar::Tensor>(::popnn::rnn::createWeightsInput(g, steps, batch, input, output, poplar_shim::element_type(dtype), poplar_shim::element_type(partials), inference, poplar::DebugContext(), reinterpret_cast<::poplin::PlanningCache*>(cache_addr)));
}
std::unique_ptr<poplar::Tensor> recurrent_create_weights_feedback(poplar::Graph& g, std::uint32_t batch, std::uint32_t output, std::uint8_t dtype, std::uint8_t partials, bool inference, std::uintptr_t cache_addr) {
  return std::make_unique<poplar::Tensor>(::popnn::rnn::createWeightsFeedback(g, batch, output, poplar_shim::element_type(dtype), poplar_shim::element_type(partials), inference, poplar::DebugContext(), reinterpret_cast<::poplin::PlanningCache*>(cache_addr)));
}
std::unique_ptr<poplar::Tensor> recurrent_forward_weight_input(poplar::Graph& g, const poplar::Tensor& input, const poplar::Tensor& weights, poplar::program::Sequence& seq, std::uint8_t partials, bool inference, std::uintptr_t cache_addr) {
  return std::make_unique<poplar::Tensor>(::popnn::rnn::forwardWeightInput(g, input, weights, seq, poplar_shim::element_type(partials), inference, poplar::DebugContext(), reinterpret_cast<::poplin::PlanningCache*>(cache_addr)));
}
std::unique_ptr<poplar::Tensor> recurrent_forward_iterate(poplar::Graph& g, const poplar::Tensor& input, const poplar::Tensor& state, const poplar::Tensor& feedback, const poplar::Tensor& biases, poplar::program::Sequence& seq, std::uint8_t nonlinearity, std::uint8_t partials, bool inference, std::uintptr_t cache_addr) {
  return std::make_unique<poplar::Tensor>(::popnn::rnn::forwardIterate(g, input, state, feedback, biases, seq, static_cast<::popnn::NonLinearityType>(nonlinearity), poplar_shim::element_type(partials), inference, poplar::DebugContext(), reinterpret_cast<::poplin::PlanningCache*>(cache_addr)));
}
std::unique_ptr<poplar::Tensor> recurrent_create_bwd_state(poplar::Graph& g, std::uint8_t dtype, std::uint32_t batch, std::uint32_t output, poplar::program::Sequence& seq, std::uintptr_t cache_addr) {
  return std::make_unique<poplar::Tensor>(::popnn::rnn::createBwdState(g, poplar_shim::element_type(dtype), batch, output, seq, poplar::DebugContext(), reinterpret_cast<::poplin::PlanningCache*>(cache_addr)));
}
std::unique_ptr<TensorPairHandle> recurrent_backward_gradient_step(poplar::Graph& g, const poplar::Tensor& next, const poplar::Tensor& state, const poplar::Tensor& activation, const poplar::Tensor& input_weights, const poplar::Tensor& feedback_weights, poplar::program::Sequence& seq, std::uint8_t nonlinearity, std::uint8_t partials, std::uintptr_t cache_addr) {
  auto r = ::popnn::rnn::backwardGradientStep(g, next, state, activation, input_weights, feedback_weights, seq, static_cast<::popnn::NonLinearityType>(nonlinearity), poplar_shim::element_type(partials), poplar::DebugContext(), reinterpret_cast<::poplin::PlanningCache*>(cache_addr));
  return std::make_unique<TensorPairHandle>(TensorPairHandle{r.first, r.second});
}
std::unique_ptr<poplar::Tensor> recurrent_backward_gradient_step_no_input(poplar::Graph& g, const poplar::Tensor& next, const poplar::Tensor& state, const poplar::Tensor& activation, const poplar::Tensor& feedback_weights, poplar::program::Sequence& seq, std::uint8_t nonlinearity, std::uint8_t partials, std::uintptr_t cache_addr) {
  return std::make_unique<poplar::Tensor>(::popnn::rnn::backwardGradientStep(g, next, state, activation, feedback_weights, seq, static_cast<::popnn::NonLinearityType>(nonlinearity), poplar_shim::element_type(partials), poplar::DebugContext(), reinterpret_cast<::poplin::PlanningCache*>(cache_addr)));
}
void recurrent_param_delta_update(poplar::Graph& g, const poplar::Tensor& state, const poplar::Tensor& input, const poplar::Tensor& previous, poplar::Tensor& input_delta, poplar::Tensor& feedback_delta, poplar::Tensor& bias_delta, poplar::program::Sequence& seq, std::uint8_t partials, std::uintptr_t cache_addr) {
  ::popnn::rnn::paramDeltaUpdate(g, state, input, previous, input_delta, feedback_delta, bias_delta, seq, poplar_shim::element_type(partials), poplar::DebugContext(), reinterpret_cast<::poplin::PlanningCache*>(cache_addr));
}
std::unique_ptr<poplar::Tensor> recurrent_pair_first(const TensorPairHandle& p) { return std::make_unique<poplar::Tensor>(p.first); }
std::unique_ptr<poplar::Tensor> recurrent_pair_second(const TensorPairHandle& p) { return std::make_unique<poplar::Tensor>(p.second); }
}
