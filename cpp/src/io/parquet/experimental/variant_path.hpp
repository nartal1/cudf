/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/types.hpp>

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cudf::io::parquet::experimental::detail {

/**
 * @brief Parse a JSONPath-like VARIANT path string into an ordered sequence of steps.
 *
 * Grammar — object descent and array indexing:
 *   path  := "$"? first_step (("." name) | index)*
 *   first := name | "." name | index
 *   name  := [^.\[]+
 *   index := "[" [0-9]+ "]"
 *
 * A step is either an object-key name or an array index. Names accept any byte except '.' (step
 * separator) and '[' (start of an index step). Index steps hold a non-negative integer and are
 * returned with their brackets kept (e.g. "[42]"), which is how downstream consumers tell an index
 * step apart from an object key.
 *
 * @throws std::invalid_argument on an empty path or malformed syntax (e.g. a non-integer, negative,
 *         or out-of-range array index, an unterminated '[', or a trailing '.')
 */
[[nodiscard]] std::vector<std::string> parse_variant_path(std::string_view path);

/**
 * @brief A set of VARIANT paths merged into a prefix tree, flattened for a device walk.
 *
 * Every tree node is a value a row may hold: the root is the whole value blob, and every other
 * node is one step (an edge) from its parent. A node with children is a *parent*; parents are
 * numbered in breadth-first order, the root being parent 0, so a walk that visits parents in
 * index order has located each parent before it visits it.
 *
 * The edges of parent `p` are `[parent_edges[p], parent_edges[p + 1])`, its object-key edges
 * first (`parent_key_edges[p]` of them) and then its array-index edges, so that one pass over an
 * object's fields can resolve all of its key children at once.
 *
 * `edge_child[e]` is the parent index of edge `e`'s node, or -1 if no path continues past it.
 * `path_offsets` and `path_indices` invert the path-to-node mapping in CSR form: edge `e`'s value
 * is the output of the input paths at indices
 * `path_indices[path_offsets[e] : path_offsets[e + 1]]`, which is empty for a node that only
 * exists as a shared prefix.
 */
struct variant_path_trie {
  std::vector<std::string> edge_steps;      ///< Step token of each edge: a key, or "[<N>]"
  std::vector<size_type> edge_child;        ///< Parent index of each edge's node, or -1
  std::vector<size_type> parent_edges;      ///< Size `num_parents + 1`; each parent's edge range
  std::vector<size_type> parent_key_edges;  ///< Number of key edges of each parent

  std::vector<size_type> path_offsets;  ///< Size `num_edges + 1`; CSR offsets into `path_indices`
  std::vector<size_type> path_indices;  ///< Indices of the input paths that each edge outputs
};

/**
 * @brief Merge VARIANT paths into a `variant_path_trie`.
 *
 * Each path is parsed with `parse_variant_path`, so every path is validated before any path is
 * used.
 *
 * @param paths JSONPath-like path strings, in output order
 * @return The flattened trie
 *
 * @throws std::invalid_argument if any path is empty or malformed
 */
[[nodiscard]] variant_path_trie build_variant_path_trie(std::span<std::string_view const> paths);

}  // namespace cudf::io::parquet::experimental::detail
