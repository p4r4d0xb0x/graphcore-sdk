//! Multi-convolution operations (`poplin/MultiConvolution.hpp`).
use std::rc::Rc;
use poplar_sys::{bridge::poplin::ffi, UniquePtr};
use crate::{error::Error, graph::Tensor, options::OptionFlags, program::Sequence, TensorList};
use super::{check_owned, call_cache, owned_tensor, PlanningCache};
use super::conv_params::ConvParams;

pub struct CreateTensorArgs { pub params: ConvParams, pub options: OptionFlags, pub name: String }
pub struct ConvolutionArgs<'a> { pub inputs: &'a Tensor, pub weights: &'a Tensor, pub params: &'a ConvParams, pub options: &'a OptionFlags }
pub struct CalculateWeightDeltasArgs<'a> { pub z_deltas: &'a Tensor, pub activations: &'a Tensor, pub params: &'a ConvParams, pub options: &'a OptionFlags }
pub struct ConvWeightUpdateArgs<'a> { pub z_deltas: &'a Tensor, pub weights: &'a Tensor, pub activations: &'a Tensor, pub scale: &'a Tensor, pub params: &'a ConvParams, pub options: &'a OptionFlags }
pub struct ConvWeightUpdateArgsScalar<'a> { pub z_deltas: &'a Tensor, pub weights: &'a Tensor, pub activations: &'a Tensor, pub scale: f32, pub params: &'a ConvParams, pub options: &'a OptionFlags }

fn create_args(args: &[CreateTensorArgs]) -> Result<UniquePtr<ffi::MultiCreateTensorArgs>, Error> {
    let mut out=ffi::multi_create_args_new()?;
    for a in args { ffi::multi_create_args_push(out.pin_mut(),&a.params,a.options.raw(),&a.name); }
    Ok(out)
}
fn convolution_args(args: &[ConvolutionArgs<'_>]) -> Result<UniquePtr<ffi::MultiConvolutionArgs>, Error> {
    let mut out=ffi::multi_convolution_args_new()?;
    for a in args { ffi::multi_convolution_args_push(out.pin_mut(),&a.inputs.raw,&a.weights.raw,a.params,a.options.raw()); }
    Ok(out)
}
fn check_list_graph(graph:&super::Graph,list:&TensorList)->Result<(),Error>{
    for i in 0..list.len()? { if !Rc::ptr_eq(&graph.cell,&list.get(i)?.graph){return Err(Error::foreign_graph());} }
    Ok(())
}
pub fn create_weights(graph:&super::Graph,args:&[CreateTensorArgs],weights_index:u32,options:&OptionFlags,cache:Option<&mut PlanningCache>)->Result<Tensor,Error>{
    let args=create_args(args)?;let mut fresh=None;let cache=call_cache(cache,&mut fresh)?;let mut g=graph.cell.borrow_mut();Ok(owned_tensor(graph,ffi::multiconv_create_weights(g.pin_mut(),&args,weights_index,options.raw(),cache.raw.pin_mut())?))
}
pub fn create_input(graph:&super::Graph,args:&[CreateTensorArgs],input_index:u32,options:&OptionFlags,cache:Option<&mut PlanningCache>)->Result<Tensor,Error>{
    let args=create_args(args)?;let mut fresh=None;let cache=call_cache(cache,&mut fresh)?;let mut g=graph.cell.borrow_mut();Ok(owned_tensor(graph,ffi::multiconv_create_input(g.pin_mut(),&args,input_index,options.raw(),cache.raw.pin_mut())?))
}
pub fn weights_transpose_chans_flip_xy(graph:&super::Graph,args:&[ConvolutionArgs<'_>],weights:&TensorList,seq:&mut Sequence,options:&OptionFlags,debug:&str,cache:Option<&mut PlanningCache>)->Result<(),Error>{
    let refs:Vec<&Tensor>=args.iter().flat_map(|a|[a.inputs,a.weights]).collect();check_owned(graph,&refs,seq)?;check_list_graph(graph,weights)?;let mut raw=convolution_args(args)?;let mut fresh=None;let cache=call_cache(cache,&mut fresh)?;let mut g=graph.cell.borrow_mut();Ok(ffi::multiconv_weights_transpose(g.pin_mut(),raw.pin_mut(),&weights.raw,seq.raw.pin_mut(),options.raw(),debug,cache.raw.pin_mut())?)
}
pub fn convolution(graph:&super::Graph,args:&[ConvolutionArgs<'_>],transpose_and_flip_weights:bool,seq:&mut Sequence,debug:&str,options:&OptionFlags,cache:Option<&mut PlanningCache>)->Result<TensorList,Error>{
    let refs:Vec<&Tensor>=args.iter().flat_map(|a|[a.inputs,a.weights]).collect();check_owned(graph,&refs,seq)?;let args=convolution_args(args)?;let mut fresh=None;let cache=call_cache(cache,&mut fresh)?;let mut g=graph.cell.borrow_mut();Ok(TensorList::from_raw(ffi::multiconv_convolution(g.pin_mut(),&args,transpose_and_flip_weights,seq.raw.pin_mut(),debug,options.raw(),cache.raw.pin_mut())?,Some(graph.cell.clone())))
}
pub fn calculate_weight_deltas(graph:&super::Graph,args:&[CalculateWeightDeltasArgs<'_>],seq:&mut Sequence,debug:&str,options:&OptionFlags,cache:Option<&mut PlanningCache>)->Result<TensorList,Error>{
    let refs:Vec<&Tensor>=args.iter().flat_map(|a|[a.z_deltas,a.activations]).collect();check_owned(graph,&refs,seq)?;let mut raw=ffi::multi_weight_deltas_args_new()?;for a in args{ffi::multi_weight_deltas_args_push(raw.pin_mut(),&a.z_deltas.raw,&a.activations.raw,a.params,a.options.raw());}let mut fresh=None;let cache=call_cache(cache,&mut fresh)?;let mut g=graph.cell.borrow_mut();Ok(TensorList::from_raw(ffi::multiconv_weight_deltas(g.pin_mut(),&raw,seq.raw.pin_mut(),debug,options.raw(),cache.raw.pin_mut())?,Some(graph.cell.clone())))
}
pub fn convolution_weight_update(graph:&super::Graph,args:&[ConvWeightUpdateArgs<'_>],seq:&mut Sequence,debug:&str,options:&OptionFlags,cache:Option<&mut PlanningCache>)->Result<(),Error>{
    let refs:Vec<&Tensor>=args.iter().flat_map(|a|[a.z_deltas,a.weights,a.activations,a.scale]).collect();check_owned(graph,&refs,seq)?;let mut raw=ffi::multi_weight_update_args_new()?;for a in args{ffi::multi_weight_update_args_push(raw.pin_mut(),&a.z_deltas.raw,&a.weights.raw,&a.activations.raw,&a.scale.raw,a.params,a.options.raw());}let mut fresh=None;let cache=call_cache(cache,&mut fresh)?;let mut g=graph.cell.borrow_mut();Ok(ffi::multiconv_weight_update(g.pin_mut(),&raw,seq.raw.pin_mut(),debug,options.raw(),cache.raw.pin_mut())?)
}
pub fn convolution_weight_update_scalar(graph:&super::Graph,args:&[ConvWeightUpdateArgsScalar<'_>],seq:&mut Sequence,debug:&str,options:&OptionFlags,cache:Option<&mut PlanningCache>)->Result<(),Error>{
    let refs:Vec<&Tensor>=args.iter().flat_map(|a|[a.z_deltas,a.weights,a.activations]).collect();check_owned(graph,&refs,seq)?;let mut raw=ffi::multi_weight_update_scalar_args_new()?;for a in args{ffi::multi_weight_update_scalar_args_push(raw.pin_mut(),&a.z_deltas.raw,&a.weights.raw,&a.activations.raw,a.scale,a.params,a.options.raw());}let mut fresh=None;let cache=call_cache(cache,&mut fresh)?;let mut g=graph.cell.borrow_mut();Ok(ffi::multiconv_weight_update_scalar(g.pin_mut(),&raw,seq.raw.pin_mut(),debug,options.raw(),cache.raw.pin_mut())?)
}
