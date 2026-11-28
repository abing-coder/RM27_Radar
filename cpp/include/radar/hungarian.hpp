#pragma once

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

namespace radar {

/// Exact O(n^3) Hungarian algorithm for rectangular cost matrices (minimum total cost).
/// Returns matched (row, col) pairs with size min(n_rows, n_cols).
inline std::vector<std::pair<int, int>> solve_linear_sum_assignment(
    const std::vector<std::vector<double>>& cost) {
  int n = static_cast<int>(cost.size());
  if (n == 0) return {};
  int m = static_cast<int>(cost[0].size());
  if (m == 0) return {};

  bool transposed = false;
  std::vector<std::vector<double>> a;
  if (n <= m) {
    a = cost;
  } else {
    transposed = true;
    a.assign(m, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < m; ++j) {
        a[j][i] = cost[i][j];
      }
    }
    std::swap(n, m);
  }

  const double INF = std::numeric_limits<double>::infinity();
  std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0);
  std::vector<int> p(m + 1, 0), way(m + 1, 0);

  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(m + 1, INF);
    std::vector<bool> used(m + 1, false);
    do {
      used[j0] = true;
      int i0 = p[j0];
      double delta = INF;
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (!used[j]) {
          double cur = a[i0 - 1][j - 1] - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            j1 = j;
          }
        }
      }
      for (int j = 0; j <= m; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);

    do {
      int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  std::vector<std::pair<int, int>> result;
  result.reserve(n);
  for (int j = 1; j <= m; ++j) {
    if (p[j] > 0) {
      int row = p[j] - 1;
      int col = j - 1;
      if (transposed) {
        result.emplace_back(col, row);
      } else {
        result.emplace_back(row, col);
      }
    }
  }
  std::sort(result.begin(), result.end());
  return result;
}

}  // namespace radar
