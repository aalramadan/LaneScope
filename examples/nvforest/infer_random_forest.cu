#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>

#include <nvforest/detail/device_initialization.hpp>
#include <nvforest/detail/index_type.hpp>
#include <nvforest/detail/evaluate_tree.hpp>
#include <nvforest/detail/forest.hpp>
#include <nvforest/detail/infer.hpp>
#include <nvforest/detail/postprocessor.hpp>

using namespace nvforest;

#define CHECK(call)                                                                       \
  do {                                                                                    \
    cudaError_t e = (call);                                                               \
    if (e != cudaSuccess) {                                                               \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e));      \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

struct Shape {
  std::string layout, precision, leaf, kind;
  uint32_t trees, depth, rows, features, classes, chunk, reps;
};

struct Split {
  uint32_t feature = 0;
  double threshold = 0;
  int less = -1, not_less = -1;  // child ids; -1 marks a leaf
  uint32_t leaf = 0;
};

// Grows one random tree and returns its nodes, the first being the root.
std::vector<Split> grow_tree(std::mt19937_64& rng, uint32_t depth, uint32_t features, uint32_t& leaf_count) {
  std::vector<Split> nodes(1);
  std::uniform_real_distribution<double> unit(0, 1);
  std::vector<std::pair<int, uint32_t>> open{{0, 0}};
  while (!open.empty()) {
    auto [id, level] = open.back();
    open.pop_back();
    if (level >= depth || (level >= 3 && unit(rng) < 0.1)) {
      nodes[id].leaf = leaf_count++;
      continue;
    }
    nodes[id].feature = rng() % features;
    nodes[id].threshold = unit(rng);
    nodes[id].less = nodes.size();
    nodes[id].not_less = nodes.size() + 1;
    nodes.resize(nodes.size() + 2);
    open.push_back({nodes[id].less, level + 1});
    open.push_back({nodes[id].not_less, level + 1});
  }
  return nodes;
}

// Returns the tree ids in the order of the layout: the hot child follows its parent in depth-first order,
// and both children are adjacent in breadth-first order.
std::vector<int> layout_order(std::vector<Split> const& t, bool depth_first) {
  std::vector<int> order;
  if (depth_first) {
    std::vector<int> stack{0};
    while (!stack.empty()) {
      int id = stack.back();
      stack.pop_back();
      order.push_back(id);
      if (t[id].less >= 0) {
        stack.push_back(t[id].less);
        stack.push_back(t[id].not_less);
      }
    }
  } else {
    std::deque<int> queue{0};
    while (!queue.empty()) {
      int id = queue.front();
      queue.pop_front();
      order.push_back(id);
      if (t[id].less >= 0) {
        queue.push_back(t[id].not_less);
        queue.push_back(t[id].less);
      }
    }
  }
  return order;
}

template <typename T>
struct Device {
  T* ptr = nullptr;
  Device(std::vector<T> const& host) {
    CHECK(cudaMalloc(&ptr, std::max<size_t>(host.size(), 1) * sizeof(T)));
    CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  Device(size_t n) { CHECK(cudaMalloc(&ptr, n * sizeof(T))); }
  ~Device() { cudaFree(ptr); }
};

uint64_t digest(void const* data, size_t bytes) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; ++i) h = (h ^ static_cast<unsigned char const*>(data)[i]) * 1099511628211ull;
  return h;
}

template <tree_layout layout_v, typename io_t>
void run(Shape const& s) {
  using index_t = std::conditional_t<std::is_same_v<io_t, double>, uint64_t, uint32_t>;
  using forest_t = forest<layout_v, io_t, index_t, uint16_t, uint16_t>;
  using node_t = typename forest_t::node_type;
  bool vector_leaves = s.leaf == "vector";
  bool depth_first = layout_v == tree_layout::depth_first;
  std::mt19937_64 rng(s.trees * 1000003ull + s.depth * 7919 + s.classes + 31 * s.features);

  std::vector<node_t> nodes;
  std::vector<index_type> roots;
  std::vector<io_t> leaf_vectors;
  uint32_t leaf_count = 0;
  std::uniform_real_distribution<double> unit(0, 1);
  for (uint32_t t = 0; t < s.trees; ++t) {
    auto tree = grow_tree(rng, s.depth, s.features, leaf_count);
    auto order = layout_order(tree, depth_first);
    std::vector<int> place(tree.size());
    for (size_t i = 0; i < order.size(); ++i) place[order[i]] = i;
    roots.push_back(nodes.size());
    for (size_t i = 0; i < order.size(); ++i) {
      auto const& n = tree[order[i]];
      if (n.less < 0) {
        if (vector_leaves) {
          for (uint32_t c = 0; c < s.classes; ++c) leaf_vectors.push_back(unit(rng) / s.classes);
          nodes.push_back(node_t(static_cast<index_t>((leaf_vectors.size() / s.classes) - 1), true, false, false, 0, 0));
        } else {
          nodes.push_back(node_t(static_cast<io_t>(unit(rng) - 0.5), true, false, false, 0, 0));
        }
      } else {
        auto offset = depth_first ? place[n.less] - int(i) : place[n.not_less] - int(i) + 1;
        nodes.push_back(node_t(static_cast<io_t>(n.threshold), false, false, false, n.feature, offset));
      }
    }
  }

  std::vector<io_t> input(size_t(s.rows) * s.features);
  for (auto& v : input) v = unit(rng);
  std::vector<io_t> bias(s.classes);
  for (auto& v : bias) v = unit(rng) - 0.5;
  std::vector<index_type> id_map(nodes.size());
  for (size_t i = 0; i < id_map.size(); ++i) id_map[i] = i;

  Device<node_t> d_nodes(nodes);
  Device<index_type> d_roots(roots), d_map(id_map);
  Device<io_t> d_bias(bias), d_vectors(leaf_vectors), d_input(input);
  forest_t forest(d_nodes.ptr, d_roots.ptr, d_map.ptr, d_bias.ptr, s.trees, s.classes);

  auto kind = s.kind == "per_tree" ? infer_kind::per_tree
                                   : (s.kind == "leaf_id" ? infer_kind::leaf_id : infer_kind::default_kind);
  index_type out_per_row = s.classes;
  if (kind == infer_kind::per_tree) out_per_row = s.trees * (vector_leaves ? s.classes : 1);
  if (kind == infer_kind::leaf_id) out_per_row = s.trees;
  Device<io_t> d_output(size_t(s.rows) * out_per_row);
  postprocessor<io_t> postproc(row_op::disable, element_op::disable, vector_leaves ? io_t(s.trees) : io_t(1));
  std::optional<index_type> chunk = s.chunk ? std::optional<index_type>(s.chunk) : std::nullopt;

  detail::initialize_device<forest_t, device_type::gpu>();
  auto launch = [&] {
    detail::infer<device_type::gpu>(forest, postproc, d_output.ptr, d_input.ptr, s.rows, s.features, out_per_row,
                                    false, vector_leaves ? d_vectors.ptr : nullptr,
                                    static_cast<index_t*>(nullptr), kind, chunk);
  };

  launch();
  CHECK(cudaDeviceSynchronize());
  std::vector<io_t> output(size_t(s.rows) * out_per_row);
  CHECK(cudaMemcpy(output.data(), d_output.ptr, output.size() * sizeof(io_t), cudaMemcpyDeviceToHost));

  double worst = 0;
  size_t check_rows = std::min<size_t>(s.rows, 2000);
  for (size_t r = 0; r < check_rows; ++r) {
    std::vector<double> sum(out_per_row, 0.0);
    for (uint32_t t = 0; t < s.trees; ++t) {
      auto const* root = nodes.data() + roots[t];
      auto const* row = input.data() + r * s.features;
      if (kind == infer_kind::leaf_id) {
        sum[t] = detail::evaluate_tree_impl<false, false>(root, row, nodes.data(), id_map.data());
      } else if (vector_leaves) {
        auto leaf = detail::evaluate_tree_impl<true, false>(root, row);
        for (uint32_t c = 0; c < s.classes; ++c) {
          sum[kind == infer_kind::per_tree ? t * s.classes + c : c] += leaf_vectors[size_t(leaf) * s.classes + c];
        }
      } else {
        sum[kind == infer_kind::per_tree ? t : t % s.classes] += detail::evaluate_tree_impl<false, false>(root, row);
      }
    }
    for (index_type c = 0; c < out_per_row; ++c) {
      double expected = sum[c] / (vector_leaves ? s.trees : 1);
      if (kind == infer_kind::default_kind) expected += bias[c];
      worst = std::max(worst, std::fabs(expected - output[r * out_per_row + c]) / std::max(1.0, std::fabs(expected)));
    }
  }

  std::vector<double> micros;
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  for (uint32_t i = 0; i < s.reps; ++i) {
    CHECK(cudaEventRecord(start));
    launch();
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    micros.push_back(ms * 1000.0);
  }
  std::sort(micros.begin(), micros.end());
  std::printf(
    "{\"layout\":\"%s\",\"precision\":\"%s\",\"trees\":%u,\"depth\":%u,\"rows\":%u,\"features\":%u,"
    "\"classes\":%u,\"leaf\":\"%s\",\"kind\":\"%s\",\"chunk\":%u,\"nodes\":%zu,\"digest\":\"%016llx\","
    "\"max_rel_err\":%.3g,\"end_to_end_us\":%.1f}\n",
    s.layout.c_str(), s.precision.c_str(), s.trees, s.depth, s.rows, s.features, s.classes, s.leaf.c_str(),
    s.kind.c_str(), s.chunk, nodes.size(), static_cast<unsigned long long>(digest(output.data(), output.size() * sizeof(io_t))),
    worst, micros.empty() ? 0.0 : micros[micros.size() / 2]);
}

int main(int argc, char** argv) {
  if (argc != 12) {
    std::fprintf(stderr, "usage: %s LAYOUT PRECISION TREES DEPTH ROWS FEATURES CLASSES LEAF KIND CHUNK REPS\n", argv[0]);
    return 2;
  }
  Shape s{argv[1], argv[2], argv[8], argv[9], uint32_t(std::atoi(argv[3])), uint32_t(std::atoi(argv[4])),
          uint32_t(std::atoi(argv[5])), uint32_t(std::atoi(argv[6])), uint32_t(std::atoi(argv[7])),
          uint32_t(std::atoi(argv[10])), uint32_t(std::atoi(argv[11]))};
  bool depth_first = s.layout == "depth";
  if (s.precision == "f64" && !depth_first) {
    std::fprintf(stderr, "f64 is built for the depth layout only\n");
    return 2;
  }
  if (s.precision == "f64") {
    run<tree_layout::depth_first, double>(s);
  } else if (depth_first) {
    run<tree_layout::depth_first, float>(s);
  } else {
    run<tree_layout::breadth_first, float>(s);
  }
}
