/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "variant_path.hpp"

#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <charconv>
#include <cstddef>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace cudf::io::parquet::experimental::detail {

namespace {

// Dot-notation field names accept any byte except the structural characters '.' and '['.
[[nodiscard]] constexpr bool is_name_char(char c) { return c != '.' && c != '['; }

// Reads a maximal run of name characters from the front of `tail`.
[[nodiscard]] std::string read_unquoted_name(std::string_view tail)
{
  std::size_t n = 0;
  while (n < tail.size() && is_name_char(tail[n])) {
    ++n;
  }
  return std::string{tail.substr(0, n)};
}

// Reads a bracket step "[<non-negative integer>]" from the front of `tail`.
// The returned token keeps its brackets (e.g. "[42]").
[[nodiscard]] std::string read_bracket_step(std::string_view tail)
{
  CUDF_EXPECTS(!tail.empty() && tail.front() == '[',
               "expected '[' to open variant path index",
               std::invalid_argument);

  // Consume the maximal run of decimal digits.
  std::size_t n = 1;
  while (n < tail.size() && tail[n] >= '0' && tail[n] <= '9') {
    ++n;
  }
  CUDF_EXPECTS(
    n != 1, "expected non-negative integer after '[' in variant path", std::invalid_argument);

  // Reject indices that cannot be a valid array position (don't fit in cudf::size_type)
  cudf::size_type index = 0;
  auto const result     = std::from_chars(tail.data() + 1, tail.data() + n, index);
  CUDF_EXPECTS(
    result.ec == std::errc{}, "variant path index is out of range", std::invalid_argument);

  CUDF_EXPECTS(n < tail.size() && tail[n] == ']',
               "expected ']' to close variant path index",
               std::invalid_argument);
  return std::string{tail.substr(0, n + 1)};  // include the closing ']'
}

// A prefix-tree node built while merging paths. Children are keyed by step token, which keeps an
// index step's brackets, so the index step `[0]` and a field named `0` are different children.
// The map keeps the child order deterministic across runs
struct trie_builder_node {
  std::map<std::string, std::size_t> children;
};

[[nodiscard]] bool is_index_step(std::string const& step) { return step.front() == '['; }

}  // namespace

std::vector<std::string> parse_variant_path(std::string_view path)
{
  std::vector<std::string> steps;
  auto const len  = path.size();
  std::size_t pos = 0;

  // Optional leading '$'
  if (pos < len && path[pos] == '$') { ++pos; }

  bool first = true;
  while (pos < len) {
    char const c = path[pos];
    if (c == '[') {
      steps.emplace_back(read_bracket_step(path.substr(pos)));
    } else {
      if (c == '.') {
        ++pos;
        CUDF_EXPECTS(pos < len && is_name_char(path[pos]),
                     "trailing '.' with no field name",
                     std::invalid_argument);
      } else {
        // Neither a '.'/'[' step nor a valid leading name (e.g. a stray ']' or a name after a step)
        CUDF_EXPECTS(
          first && is_name_char(c), "unexpected character in variant path", std::invalid_argument);
      }
      steps.emplace_back(read_unquoted_name(path.substr(pos)));
    }
    pos += steps.back().size();
    first = false;
  }

  CUDF_EXPECTS(!steps.empty(), "variant path is empty", std::invalid_argument);

  return steps;
}

variant_path_trie build_variant_path_trie(std::span<std::string_view const> paths)
{
  // Node 0 is the root: the value blob itself, before any step is applied
  std::vector<trie_builder_node> nodes(1);
  std::vector<std::size_t> path_end_node(paths.size());

  // Merge the paths into the tree, one step at a time, reusing the nodes of any prefix already
  // inserted. Parsing every path here validates them all before an edge is emitted
  for (std::size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
    std::size_t node = 0;
    for (auto const& step : parse_variant_path(paths[path_idx])) {
      auto const child = nodes[node].children.find(step);
      if (child != nodes[node].children.end()) {
        node = child->second;
      } else {
        auto const new_node = nodes.size();
        nodes.emplace_back();
        nodes[node].children.emplace(step, new_node);
        node = new_node;
      }
    }
    path_end_node[path_idx] = node;
  }

  // Number the parents breadth first and emit each parent's edges, key edges before index edges.
  // `parents` doubles as the breadth-first queue
  variant_path_trie trie;
  std::vector<std::size_t> parents{0};
  std::vector<size_type> edge_of_node(nodes.size(), -1);
  trie.parent_edges.push_back(0);
  for (std::size_t p = 0; p < parents.size(); ++p) {
    auto const& children = nodes[parents[p]].children;
    size_type num_keys   = 0;
    for (bool const index_edges : {false, true}) {
      for (auto const& [step, child] : children) {
        if (is_index_step(step) != index_edges) { continue; }
        num_keys += index_edges ? 0 : 1;
        edge_of_node[child] = static_cast<size_type>(trie.edge_steps.size());
        trie.edge_steps.push_back(step);
        if (nodes[child].children.empty()) {
          trie.edge_child.push_back(-1);
        } else {
          trie.edge_child.push_back(static_cast<size_type>(parents.size()));
          parents.push_back(child);
        }
      }
    }
    trie.parent_key_edges.push_back(num_keys);
    trie.parent_edges.push_back(static_cast<size_type>(trie.edge_steps.size()));
  }

  // Invert the path-to-edge mapping into CSR form, counting then filling
  auto const num_edges = trie.edge_steps.size();
  trie.path_offsets.assign(num_edges + 1, 0);
  for (auto const node : path_end_node) {
    CUDF_EXPECTS(edge_of_node[node] >= 0, "VARIANT path did not reach a trie edge");
    ++trie.path_offsets[edge_of_node[node] + 1];
  }
  std::inclusive_scan(
    trie.path_offsets.cbegin(), trie.path_offsets.cend(), trie.path_offsets.begin());
  // Place each path at its edge's next free position, using a copy of the offsets as cursors
  trie.path_indices.resize(paths.size());
  auto fill_position   = trie.path_offsets;
  size_type path_index = 0;
  for (auto const node : path_end_node) {
    trie.path_indices[fill_position[edge_of_node[node]]++] = path_index++;
  }

  return trie;
}

}  // namespace cudf::io::parquet::experimental::detail
