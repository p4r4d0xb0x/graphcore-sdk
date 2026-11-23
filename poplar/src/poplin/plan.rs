use std::cmp::Ordering;
use std::marker::PhantomData;
use poplar_sys::{bridge::poplin::ffi, UniquePtr};
use crate::{device::Target, element::Element, error::Error, options::OptionFlags};
use super::PlanningCache;

#[derive(Clone, Debug)]
/// `a_shape` and `b_shape` are grouped shapes `[G, M, K]` and `[G, K, N]` for preplan. Poplar rejects 2-D
/// operands with "Operand to matrix multiplication is not a grouped matrix"; use `G = 1` for one group.
pub struct MatMulParams { pub input_type: u8, pub output_type: u8, pub a_shape: Vec<usize>, pub b_shape: Vec<usize> }
impl MatMulParams { fn raw(&self)->ffi::MatMulParamsRs { ffi::MatMulParamsRs{input_type:self.input_type,output_type:self.output_type,a_shape:self.a_shape.clone(),b_shape:self.b_shape.clone()} } fn from_raw(p:ffi::MatMulParamsRs)->Self { Self{input_type:p.input_type,output_type:p.output_type,a_shape:p.a_shape,b_shape:p.b_shape} } }
impl PartialEq for MatMulParams { fn eq(&self,o:&Self)->bool { !ffi::matmul_params_less(&self.raw(),&o.raw()) && !ffi::matmul_params_less(&o.raw(),&self.raw()) } }
impl Eq for MatMulParams {}
impl PartialOrd for MatMulParams { fn partial_cmp(&self,o:&Self)->Option<Ordering>{Some(self.cmp(o))} }
impl Ord for MatMulParams { fn cmp(&self,o:&Self)->Ordering { if ffi::matmul_params_less(&self.raw(),&o.raw()){Ordering::Less}else if ffi::matmul_params_less(&o.raw(),&self.raw()){Ordering::Greater}else{Ordering::Equal} } }

pub struct MatMulPlanSet<'a>{inner:UniquePtr<ffi::MatMulPlanSet>,_p:PhantomData<&'a ()>}
impl<'a> MatMulPlanSet<'a>{ pub fn new()->Result<Self,Error>{Ok(Self{inner:ffi::matmul_plan_set_new()?,_p:PhantomData})} pub fn insert(&mut self,target:&'a Target<'_>,p:&MatMulParams,opts:&'a OptionFlags){ffi::matmul_plan_set_insert(self.inner.pin_mut(),target.raw(),&p.raw(),opts.raw())} pub fn len(&self)->usize{ffi::matmul_plan_set_len(&self.inner)} }
pub struct ConvPlanSet<'a>{inner:UniquePtr<ffi::ConvPlanSet>,_p:PhantomData<&'a ()>}
impl<'a> ConvPlanSet<'a>{pub fn new()->Result<Self,Error>{Ok(Self{inner:ffi::conv_plan_set_new()?,_p:PhantomData})} pub fn insert(&mut self,target:&'a Target<'_>,p:&super::conv_params::ConvParams,opts:&'a OptionFlags){ffi::conv_plan_set_insert(self.inner.pin_mut(),target.raw(),p,opts.raw())} pub fn len(&self)->usize{ffi::conv_plan_set_len(&self.inner)}}
pub struct MatMulToConvOptions{inner:UniquePtr<ffi::MatMulToConvOptions>}
impl MatMulToConvOptions{pub fn new()->Result<Self,Error>{Ok(Self{inner:ffi::matmul_to_conv_options_new()?})}}
pub fn mat_mul_get_conv_plan_params<'a>(m:&MatMulPlanSet<'a>,o:&'a mut MatMulToConvOptions)->Result<ConvPlanSet<'a>,Error>{Ok(ConvPlanSet{inner:ffi::matmul_get_conv_plan_params(&m.inner,o.inner.pin_mut())?,_p:PhantomData})}
pub fn preplan(c:&ConvPlanSet<'_>,m:&MatMulPlanSet<'_>,cache:&mut PlanningCache)->Result<(),Error>{Ok(ffi::preplan(&c.inner,&m.inner,cache.raw.pin_mut())?)}

pub struct MatMulPrePlanList{inner:UniquePtr<ffi::MatMulPrePlanList>}
impl MatMulPrePlanList{ pub(crate) fn from_raw(inner:UniquePtr<ffi::MatMulPrePlanList>)->Self{Self{inner}}pub fn len(&self)->usize{ffi::preplan_list_len(&self.inner)} pub fn params(&self,i:usize)->MatMulParams{MatMulParams::from_raw(ffi::preplan_list_params(&self.inner,i))} pub fn options(&self,i:usize)->Result<OptionFlags,Error>{Ok(OptionFlags{raw:ffi::preplan_list_options(&self.inner,i)?})}}
#[derive(Clone,Copy,Debug)]
pub struct FullyConnectedParams{pub num_groups:usize,pub batch_size:usize,pub input_size:usize,pub output_size:usize}
impl From<FullyConnectedParams> for ffi::FullyConnectedParamsRs{fn from(p:FullyConnectedParams)->Self{Self{num_groups:p.num_groups,batch_size:p.batch_size,input_size:p.input_size,output_size:p.output_size}}}
pub fn fc_get_matmul_preplan_parameters<T:Element>(p:FullyConnectedParams,o:&OptionFlags,inference_only:bool)->Result<MatMulPrePlanList,Error>{Ok(MatMulPrePlanList{inner:ffi::fc_get_matmul_preplan_parameters(&p.into(),o.raw(),T::CODE,inference_only)?})}
pub fn get_cholesky_matmul_preplan_parameters<T:Element>(shape:&[usize],lower:bool,o:&OptionFlags)->Result<MatMulPrePlanList,Error>{Ok(MatMulPrePlanList{inner:ffi::get_cholesky_matmul_preplan_parameters(T::CODE,shape,lower,o.raw())?})}
pub fn get_triangular_solve_matmul_preplan_parameters<I:Element,O:Element>(a:&[usize],b:&[usize],left:bool,lower:bool,o:&OptionFlags)->Result<MatMulPrePlanList,Error>{Ok(MatMulPrePlanList{inner:ffi::get_triangular_solve_matmul_preplan_parameters(I::CODE,O::CODE,a,b,left,lower,o.raw())?})}

#[cfg(test)]
mod tests {
    use super::MatMulParams;
    #[test]
    fn matmul_params_order_matches_cpp_operator() {
        let p = MatMulParams { input_type: 10, output_type: 10, a_shape: vec![4, 8], b_shape: vec![8, 3] };
        let same = p.clone();
        let greater = MatMulParams { a_shape: vec![5, 8], ..p.clone() };
        assert_eq!(p, same);
        assert_eq!(p.cmp(&same), std::cmp::Ordering::Equal);
        assert!(p < greater);
        assert!(greater > p);
    }
}
