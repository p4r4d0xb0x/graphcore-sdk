#include "poprand.h"

namespace poplar_shim {
namespace poprand {

void add_codelets(poplar::Graph &graph) { ::poprand::addCodelets(graph); }

void set_seed(poplar::Graph &graph, const poplar::Tensor &master_seed, std::uint32_t seed_modifier,
              poplar::program::Sequence &seq) {
  ::poprand::setSeed(graph, master_seed, seed_modifier, seq);
}

std::unique_ptr<poplar::Tensor> uniform_seeded(poplar::Graph &graph, const poplar::Tensor &seed,
                                               std::uint32_t seed_modifier,
                                               const poplar::Tensor &reference,
                                               std::uint8_t element_code, double min_val,
                                               double max_val, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::uniform(
      graph, &seed, seed_modifier, reference, element_type(element_code), min_val, max_val, seq));
}

std::unique_ptr<poplar::Tensor> uniform_unseeded(poplar::Graph &graph,
                                                 std::uint32_t seed_modifier,
                                                 const poplar::Tensor &reference,
                                                 std::uint8_t element_code, double min_val,
                                                 double max_val, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::uniform(
      graph, nullptr, seed_modifier, reference, element_type(element_code), min_val, max_val, seq));
}

std::unique_ptr<poplar::Tensor> normal_seeded(poplar::Graph &graph, const poplar::Tensor &seed,
                                              std::uint32_t seed_modifier,
                                              const poplar::Tensor &reference,
                                              std::uint8_t element_code, double mean,
                                              double std_dev, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::normal(
      graph, &seed, seed_modifier, reference, element_type(element_code), mean, std_dev, seq));
}

std::unique_ptr<poplar::Tensor> normal_unseeded(poplar::Graph &graph,
                                                std::uint32_t seed_modifier,
                                                const poplar::Tensor &reference,
                                                std::uint8_t element_code, double mean,
                                                double std_dev, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::normal(
      graph, nullptr, seed_modifier, reference, element_type(element_code), mean, std_dev, seq));
}

std::unique_ptr<poplar::Tensor> dropout_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::dropout(graph, &seed, seed_modifier, input, reference, keep_probability, scale, seq));
}

std::unique_ptr<poplar::Tensor> dropout_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::dropout(graph, nullptr, seed_modifier, input, reference, keep_probability, scale, seq));
}

std::unique_ptr<poplar::Tensor> dropout_clone_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, bool output_clones_ref, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::dropout(graph, &seed, seed_modifier, input, reference, keep_probability, scale, output_clones_ref, seq));
}

std::unique_ptr<poplar::Tensor> dropout_clone_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, bool output_clones_ref, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::dropout(graph, nullptr, seed_modifier, input, reference, keep_probability, scale, output_clones_ref, seq));
}

std::unique_ptr<poplar::Tensor> shaped_dropout_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::shapedDropout(graph, &seed, seed_modifier, input, reference, keep_probability, scale, seq));
}

std::unique_ptr<poplar::Tensor> shaped_dropout_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &input, const poplar::Tensor &reference, double keep_probability, double scale, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::shapedDropout(graph, nullptr, seed_modifier, input, reference, keep_probability, scale, seq));
}

std::unique_ptr<poplar::Tensor> log_uniform_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double min_val, double max_val, double base, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::logUniform(graph, &seed, seed_modifier, reference, element_type(element_code), min_val, max_val, seq, base));
}

std::unique_ptr<poplar::Tensor> log_uniform_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double min_val, double max_val, double base, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::logUniform(graph, nullptr, seed_modifier, reference, element_type(element_code), min_val, max_val, seq, base));
}

std::unique_ptr<poplar::Tensor> bernoulli_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double prob, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::bernoulli(graph, &seed, seed_modifier, reference, element_type(element_code), prob, seq));
}

std::unique_ptr<poplar::Tensor> bernoulli_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double prob, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::bernoulli(graph, nullptr, seed_modifier, reference, element_type(element_code), prob, seq));
}

std::unique_ptr<poplar::Tensor> truncated_normal_seeded(poplar::Graph &graph, const poplar::Tensor &seed, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double mean, double std_dev, double alpha, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::truncatedNormal(graph, &seed, seed_modifier, reference, element_type(element_code), mean, std_dev, alpha, seq));
}

std::unique_ptr<poplar::Tensor> truncated_normal_unseeded(poplar::Graph &graph, std::uint32_t seed_modifier, const poplar::Tensor &reference, std::uint8_t element_code, double mean, double std_dev, double alpha, poplar::program::Sequence &seq) {
  return std::make_unique<poplar::Tensor>(::poprand::truncatedNormal(graph, nullptr, seed_modifier, reference, element_type(element_code), mean, std_dev, alpha, seq));
}

} // namespace poprand
} // namespace poplar_shim
