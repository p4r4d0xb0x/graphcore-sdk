#pragma once
#include <cstdint>
#include <memory>
#include <poplar/Graph.hpp>
#include <poplar/OptionFlags.hpp>
#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>
#include <poplin/MatMul.hpp>
#include <poplin/Convolution.hpp>
#include <popnn/Recurrent.hpp>
#include "rust/cxx.h"
#include "poplin.h"

namespace poplar_shim::popnn_recurrent {
struct RnnBwdHandle { poplar::Tensor input_grad, input_delta, feedback_delta, bias_delta; };
struct TensorPairHandle {
  poplar::Tensor first;
  poplar::Tensor second;
};

std::unique_ptr<::poplar_shim::poplin::MatMulPrePlanList> rnn_get_matmul_preplan_parameters(std::size_t, std::size_t, std::size_t, std::size_t, std::uint8_t, std::uint8_t, bool, bool);
std::unique_ptr<poplar::Tensor> rnn_fwd_sequence(poplar::Graph&, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor*, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, std::uint8_t, std::uint8_t, bool, ::poplin::PlanningCache*);
std::unique_ptr<RnnBwdHandle> rnn_bwd_sequence(poplar::Graph&, bool, bool, poplar::program::Sequence&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, std::uint8_t, std::uint8_t, ::poplin::PlanningCache*);
std::unique_ptr<poplar::Tensor> rnn_bwd_input_grad(const RnnBwdHandle&);
std::unique_ptr<poplar::Tensor> rnn_bwd_input_delta(const RnnBwdHandle&);
std::unique_ptr<poplar::Tensor> rnn_bwd_feedback_delta(const RnnBwdHandle&);
std::unique_ptr<poplar::Tensor> rnn_bwd_bias_delta(const RnnBwdHandle&);
std::uint64_t recurrent_fwd_flops(std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, bool);
std::uint64_t recurrent_bwd_flops(std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, bool);
std::uint64_t recurrent_wu_flops(std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t);
std::unique_ptr<poplar::Tensor> recurrent_create_input(poplar::Graph&, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint8_t, std::uint8_t, bool, std::uintptr_t);
std::unique_ptr<poplar::Tensor> recurrent_create_fwd_state(poplar::Graph&, std::uint8_t, std::uint32_t, std::uint32_t, poplar::program::Sequence&, bool, bool, std::uintptr_t);
std::unique_ptr<poplar::Tensor> recurrent_get_output(const poplar::Tensor&);
std::unique_ptr<poplar::Tensor> recurrent_create_weights_input(poplar::Graph&, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint8_t, std::uint8_t, bool, std::uintptr_t);
std::unique_ptr<poplar::Tensor> recurrent_create_weights_feedback(poplar::Graph&, std::uint32_t, std::uint32_t, std::uint8_t, std::uint8_t, bool, std::uintptr_t);
std::unique_ptr<poplar::Tensor> recurrent_forward_weight_input(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&, std::uint8_t, bool, std::uintptr_t);
std::unique_ptr<poplar::Tensor> recurrent_forward_iterate(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&, std::uint8_t, std::uint8_t, bool, std::uintptr_t);
std::unique_ptr<poplar::Tensor> recurrent_create_bwd_state(poplar::Graph&, std::uint8_t, std::uint32_t, std::uint32_t, poplar::program::Sequence&, std::uintptr_t);
std::unique_ptr<TensorPairHandle> recurrent_backward_gradient_step(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&, std::uint8_t, std::uint8_t, std::uintptr_t);
std::unique_ptr<poplar::Tensor> recurrent_backward_gradient_step_no_input(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, poplar::program::Sequence&, std::uint8_t, std::uint8_t, std::uintptr_t);
void recurrent_param_delta_update(poplar::Graph&, const poplar::Tensor&, const poplar::Tensor&, const poplar::Tensor&, poplar::Tensor&, poplar::Tensor&, poplar::Tensor&, poplar::program::Sequence&, std::uint8_t, std::uintptr_t);
std::unique_ptr<poplar::Tensor> recurrent_pair_first(const TensorPairHandle&);
std::unique_ptr<poplar::Tensor> recurrent_pair_second(const TensorPairHandle&);
}
