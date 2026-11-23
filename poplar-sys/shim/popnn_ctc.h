#pragma once
#include <cstdint>
#include <memory>
#include <popnn/CTCPlan.hpp>
#include <popnn/CTCLoss.hpp>
#include <popnn/CTCInference.hpp>
#include <popnn/experimental/ROIAlign.hpp>
#include <poplar/Graph.hpp>
#include <poplar/OptionFlags.hpp>
#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>
#include "rust/cxx.h"
namespace poplar_shim::popnn_ctc {
struct CtcPlan { popnn::ctc::Plan value; };
struct RoiAlignParams { popnn::experimental::roiAlignParams value; RoiAlignParams(std::size_t s,std::size_t h,std::size_t w,bool a,float f):value(s,h,w,a,f){} };
struct TensorPairHandle { poplar::Tensor first, second; };
struct TensorTripleHandle { poplar::Tensor first, second, third; };
std::unique_ptr<CtcPlan> ctc_plan_new();
std::unique_ptr<CtcPlan> ctc_plan_move(std::unique_ptr<CtcPlan>);
void ctc_plan_assign(CtcPlan&, const CtcPlan&);
void ctc_plan_move_assign(CtcPlan&, std::unique_ptr<CtcPlan>);
std::unique_ptr<poplar::ProfileValue> ctc_plan_profile_value(const CtcPlan&);
std::unique_ptr<CtcPlan> ctc_plan_clone(const CtcPlan&);
bool ctc_plan_less(const CtcPlan&, const CtcPlan&);
bool ctc_plan_equal(const CtcPlan&, const CtcPlan&);
bool ctc_plan_not_equal(const CtcPlan&, const CtcPlan&);
rust::String ctc_plan_to_string(const CtcPlan&);
std::unique_ptr<CtcPlan> ctc_loss_plan(const poplar::Graph&,std::uint8_t,std::uint8_t,std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,const poplar::OptionFlags&);
std::unique_ptr<CtcPlan> ctc_inference_plan(const poplar::Graph&,std::uint8_t,std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,const poplar::OptionFlags&);
std::unique_ptr<poplar::Tensor> ctc_create_data(poplar::Graph&,std::uint8_t,std::size_t,std::size_t,std::size_t,const CtcPlan&);
std::unique_ptr<poplar::Tensor> ctc_create_labels(poplar::Graph&,std::uint8_t,std::size_t,std::size_t,const CtcPlan&);
std::unique_ptr<TensorPairHandle> ctc_loss(poplar::Graph&,std::uint8_t,const poplar::Tensor&,const poplar::Tensor&,const poplar::Tensor&,const poplar::Tensor&,poplar::program::Sequence&,std::uint32_t,const CtcPlan&,bool,bool,const poplar::OptionFlags&);
std::unique_ptr<TensorTripleHandle> ctc_decode(poplar::Graph&,const poplar::Tensor&,const poplar::Tensor&,poplar::program::Sequence&,std::uint32_t,std::uint32_t,std::uint32_t,const CtcPlan&,bool,const poplar::OptionFlags&);
std::unique_ptr<RoiAlignParams> roi_params_new(std::size_t,std::size_t,std::size_t,bool,float);
std::unique_ptr<poplar::Tensor> roi_align_fwd(poplar::Graph&,poplar::program::Sequence&,poplar::Tensor&,poplar::Tensor&,poplar::Tensor&,const RoiAlignParams&);
std::unique_ptr<poplar::Tensor> roi_align_grad(poplar::Graph&,poplar::program::Sequence&,poplar::Tensor&,poplar::Tensor&,poplar::Tensor&,poplar::Tensor&,const RoiAlignParams&);
std::unique_ptr<poplar::Tensor> tensor_pair_first(const TensorPairHandle&);
std::unique_ptr<poplar::Tensor> tensor_pair_second(const TensorPairHandle&);
std::unique_ptr<poplar::Tensor> tensor_triple_first(const TensorTripleHandle&);
std::unique_ptr<poplar::Tensor> tensor_triple_second(const TensorTripleHandle&);
std::unique_ptr<poplar::Tensor> tensor_triple_third(const TensorTripleHandle&);
}
