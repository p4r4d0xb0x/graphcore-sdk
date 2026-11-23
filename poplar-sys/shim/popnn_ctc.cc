#include "popnn_ctc.h"
#include "poplar-sys/src/bridge/popnn_ctc.rs.h"
#include "graph.h"
#include <sstream>
#include <tuple>
namespace poplar_shim::popnn_ctc {
std::unique_ptr<CtcPlan> ctc_plan_new() {
  return std::make_unique<CtcPlan>(CtcPlan{popnn::ctc::Plan()});
}
std::unique_ptr<CtcPlan> ctc_plan_move(std::unique_ptr<CtcPlan> plan) {
  return std::make_unique<CtcPlan>(CtcPlan{std::move(plan->value)});
}
void ctc_plan_assign(CtcPlan& dst, const CtcPlan& src) { dst.value = src.value; }
void ctc_plan_move_assign(CtcPlan& dst, std::unique_ptr<CtcPlan> src) {
  dst.value = std::move(src->value);
}
std::unique_ptr<poplar::ProfileValue> ctc_plan_profile_value(const CtcPlan& plan) {
  return std::make_unique<poplar::ProfileValue>(poputil::toProfileValue(plan.value));
}
std::unique_ptr<CtcPlan> ctc_plan_clone(const CtcPlan &plan) {
  return std::make_unique<CtcPlan>(CtcPlan{plan.value});
}
bool ctc_plan_less(const CtcPlan &a, const CtcPlan &b) { return a.value < b.value; }
bool ctc_plan_equal(const CtcPlan &a, const CtcPlan &b) { return a.value == b.value; }
bool ctc_plan_not_equal(const CtcPlan &a, const CtcPlan &b) { return a.value != b.value; }
rust::String ctc_plan_to_string(const CtcPlan &plan) {
  std::ostringstream output;
  output << plan.value;
  return output.str();
}
std::unique_ptr<CtcPlan> ctc_loss_plan(const poplar::Graph& g,std::uint8_t i,std::uint8_t o,std::uint32_t b,std::uint32_t t,std::uint32_t l,std::uint32_t c,const poplar::OptionFlags& f) { return std::make_unique<CtcPlan>(CtcPlan{::popnn::ctc::plan(g,poplar_shim::element_type(i),poplar_shim::element_type(o),b,t,l,c,f)}); }
std::unique_ptr<CtcPlan> ctc_inference_plan(const poplar::Graph& g,std::uint8_t i,std::uint32_t b,std::uint32_t t,std::uint32_t c,std::uint32_t w,const poplar::OptionFlags& f) { return std::make_unique<CtcPlan>(CtcPlan{::popnn::ctc_infer::plan(g,poplar_shim::element_type(i),b,t,c,w,f)}); }
std::unique_ptr<poplar::Tensor> ctc_create_data(poplar::Graph& g,std::uint8_t t,std::size_t b,std::size_t n,std::size_t c,const CtcPlan& p) { return std::make_unique<poplar::Tensor>(::popnn::ctc::createDataInput(g,poplar_shim::element_type(t),b,n,c,p.value)); }
std::unique_ptr<poplar::Tensor> ctc_create_labels(poplar::Graph& g,std::uint8_t t,std::size_t b,std::size_t n,const CtcPlan& p) { return std::make_unique<poplar::Tensor>(::popnn::ctc::createLabelsInput(g,poplar_shim::element_type(t),b,n,p.value)); }
std::unique_ptr<TensorPairHandle> ctc_loss(poplar::Graph& g,std::uint8_t t,const poplar::Tensor& x,const poplar::Tensor& y,const poplar::Tensor& dl,const poplar::Tensor& ll,poplar::program::Sequence& s,std::uint32_t blank,const CtcPlan& p,bool logits,bool gradient,const poplar::OptionFlags& o) {
 auto r = gradient ? (logits ? ::popnn::ctc::calcLossAndGradientLogits(g,poplar_shim::element_type(t),x,y,dl,ll,s,blank,p.value,{},o) : ::popnn::ctc::calcLossAndGradientLogProbabilities(g,poplar_shim::element_type(t),x,y,dl,ll,s,blank,p.value,{},o)) : std::pair<poplar::Tensor,poplar::Tensor>{logits ? ::popnn::ctc::calcCTCLossLogits(g,poplar_shim::element_type(t),x,y,dl,ll,s,blank,p.value,{},o) : ::popnn::ctc::calcCTCLossLogProbabilities(g,poplar_shim::element_type(t),x,y,dl,ll,s,blank,p.value,{},o), poplar::Tensor{}};
 return std::make_unique<TensorPairHandle>(TensorPairHandle{r.first,r.second});
}
std::unique_ptr<TensorTripleHandle> ctc_decode(poplar::Graph& g,const poplar::Tensor& x,const poplar::Tensor& l,poplar::program::Sequence& s,std::uint32_t blank,std::uint32_t beam,std::uint32_t paths,const CtcPlan& p,bool logits,const poplar::OptionFlags& o) {
 auto r=logits ? ::popnn::ctc_infer::beamSearchDecoderLogits(g,x,l,s,blank,beam,paths,p.value,{},o) : ::popnn::ctc_infer::beamSearchDecoderLogProbabilities(g,x,l,s,blank,beam,paths,p.value,{},o);
 return std::make_unique<TensorTripleHandle>(TensorTripleHandle{std::get<0>(r),std::get<1>(r),std::get<2>(r)});
}
std::unique_ptr<RoiAlignParams> roi_params_new(std::size_t s,std::size_t h,std::size_t w,bool a,float f) { return std::make_unique<RoiAlignParams>(s,h,w,a,f); }
std::unique_ptr<poplar::Tensor> roi_align_fwd(poplar::Graph& g,poplar::program::Sequence& s,poplar::Tensor& d,poplar::Tensor& r,poplar::Tensor& i,const RoiAlignParams& p) { return std::make_unique<poplar::Tensor>(::popnn::experimental::roiAlignFwd(g,s,d,r,i,p.value)); }
std::unique_ptr<poplar::Tensor> roi_align_grad(poplar::Graph& g,poplar::program::Sequence& s,poplar::Tensor& d,poplar::Tensor& r,poplar::Tensor& i,poplar::Tensor& v,const RoiAlignParams& p) { return std::make_unique<poplar::Tensor>(::popnn::experimental::roiAlignInputGradient(g,s,d,r,i,v,p.value)); }
std::unique_ptr<poplar::Tensor> tensor_pair_first(const TensorPairHandle& p) { return std::make_unique<poplar::Tensor>(p.first); }
std::unique_ptr<poplar::Tensor> tensor_pair_second(const TensorPairHandle& p) { return std::make_unique<poplar::Tensor>(p.second); }
std::unique_ptr<poplar::Tensor> tensor_triple_first(const TensorTripleHandle& p) { return std::make_unique<poplar::Tensor>(p.first); }
std::unique_ptr<poplar::Tensor> tensor_triple_second(const TensorTripleHandle& p) { return std::make_unique<poplar::Tensor>(p.second); }
std::unique_ptr<poplar::Tensor> tensor_triple_third(const TensorTripleHandle& p) { return std::make_unique<poplar::Tensor>(p.third); }
}
