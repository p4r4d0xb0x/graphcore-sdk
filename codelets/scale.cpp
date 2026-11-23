// P3 D7 vertex: out[i] = 2 * in[i]. Compiled by popc; the Rust side refers to class ScaleByTwo.
#include <poplar/Vertex.hpp>

using namespace poplar;

class ScaleByTwo : public Vertex {
public:
  Input<Vector<float>> in;
  Output<Vector<float>> out;

  bool compute() {
    for (unsigned i = 0; i < in.size(); ++i) {
      out[i] = 2.0f * in[i];
    }
    return true;
  }
};
