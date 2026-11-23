#pragma once

// poprand shim. Declarations live in namespace poplar_shim::poprand; definitions are
// in poprand.cc. Element codes are resolved with poplar_shim::element_type (graph.h).

#include <cstdint>
#include <memory>

#include "rust/cxx.h"
#include "graph.h"
#include <poprand/RandomGen.hpp>
#include <poprand/codelets.hpp>
#include <poplar/Graph.hpp>
#include <poplar/Program.hpp>
#include <poplar/Tensor.hpp>
#include <poplar/Type.hpp>
#include <cstdint>

namespace poplar_shim {
namespace poprand {

void add_codelets(poplar::Graph &graph);
void set_seed(poplar::Graph &graph, const poplar::Tensor &master_seed, std::uint32_t seed_modifier,
              poplar::program::Sequence &seq);

std::unique_ptr<poplar::Tensor> uniform_seeded(poplar::Graph &graph, const poplar::Tensor &seed,
                                               std::uint32_t seed_modifier,
                                               const poplar::Tensor &reference,
                                               std::uint8_t element_code, double min_val,
                                               double max_val, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> uniform_unseeded(poplar::Graph &graph,
                                                 std::uint32_t seed_modifier,
                                                 const poplar::Tensor &reference,
                                                 std::uint8_t element_code, double min_val,
                                                 double max_val, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> normal_seeded(poplar::Graph &graph, const poplar::Tensor &seed,
                                              std::uint32_t seed_modifier,
                                              const poplar::Tensor &reference,
                                              std::uint8_t element_code, double mean,
                                              double std_dev, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> normal_unseeded(poplar::Graph &graph,
                                                std::uint32_t seed_modifier,
                                                const poplar::Tensor &reference,
                                                std::uint8_t element_code, double mean,
                                                double std_dev, poplar::program::Sequence &seq);

std::unique_ptr<poplar::Tensor> dropout_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> dropout_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> dropout_clone_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, bool output_clones_ref, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> dropout_clone_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, bool output_clones_ref, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> shaped_dropout_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> shaped_dropout_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> log_uniform_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double min_val, double max_val, double base, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> log_uniform_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double min_val, double max_val, double base, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> bernoulli_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double prob, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> bernoulli_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double prob, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> truncated_normal_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double mean, double std_dev, double alpha, poplar::program::Sequence &seq);
std::unique_ptr<poplar::Tensor> truncated_normal_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double mean, double std_dev, double alpha, poplar::program::Sequence &seq);

} // namespace poprand
} // namespace poplar_shim
