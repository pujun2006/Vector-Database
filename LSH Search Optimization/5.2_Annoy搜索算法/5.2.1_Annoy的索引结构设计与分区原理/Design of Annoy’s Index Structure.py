import os
import time
from annoy import AnnoyIndex
import numpy as np


def recall_at_k(pred_ids, gt_set):
  return len(set(pred_ids) & gt_set) / len(gt_set)


class ToyRandomProjectionNode:
  """教学原型：单棵随机投影树节点（仅用于直观演示随机两点定超平面与递归分桶）"""

  def __init__(
      self,
      indices,
      hyperplane_normal=None,
      threshold=None,
      left=None,
      right=None,
  ):
    self.indices = indices
    self.normal = hyperplane_normal
    self.threshold = threshold
    self.left = left
    self.right = right

  @property
  def is_leaf(self):
    return self.left is None and self.right is None


def build_toy_rp_tree(vectors, item_indices, max_leaf_size=128, rng_gen=None):
  if len(item_indices) <= max_leaf_size:
    return ToyRandomProjectionNode(item_indices)

  p_idx, q_idx = rng_gen.choice(item_indices, size=2, replace=False)
  p, q = vectors[p_idx], vectors[q_idx]
  normal = p - q
  if np.linalg.norm(normal) < 1e-12:
    return ToyRandomProjectionNode(item_indices)

  midpoint = 0.5 * (p + q)
  threshold = float(np.dot(normal, midpoint))

  proj = vectors[item_indices] @ normal
  left_idx = item_indices[proj >= threshold]
  right_idx = item_indices[proj < threshold]

  if len(left_idx) == 0 or len(right_idx) == 0:
    return ToyRandomProjectionNode(item_indices)

  left_node = build_toy_rp_tree(vectors, left_idx, max_leaf_size, rng_gen)
  right_node = build_toy_rp_tree(vectors, right_idx, max_leaf_size, rng_gen)
  return ToyRandomProjectionNode(
      item_indices, normal, threshold, left_node, right_node
  )


def route_to_leaf(node, q_vec):
  depth = 0
  while not node.is_leaf:
    depth += 1
    if float(np.dot(node.normal, q_vec)) >= node.threshold:
      node = node.left
    else:
      node = node.right
  return node.indices, depth


def cleanup_stale_file(file_path):
  """安全清理上次运行遗留的索引文件；若仍被 Windows 句柄占用则跳过。"""
  if os.path.exists(file_path):
    try:
      os.remove(file_path)
    except PermissionError:
      pass


def main():
  # 1. 生成测试数据与精确 Ground Truth
  rng = np.random.default_rng(42)
  num_items = 5000
  dimension = 64
  top_k = 5

  data = rng.random((num_items, dimension), dtype=np.float32)
  query_point = rng.random(dimension, dtype=np.float32)

  # 暴力计算欧氏距离作为精确 Top-K 基准
  exact_dists = np.linalg.norm(data - query_point, axis=1)
  exact_top_k = np.argsort(exact_dists)[:top_k]
  exact_set = set(exact_top_k.tolist())

  # 2. 构建 Annoy 索引
  num_trees = 10
  metric = "euclidean"

  annoy_index = AnnoyIndex(dimension, metric)
  for i in range(num_items):
    annoy_index.add_item(i, data[i])

  t0 = time.perf_counter()
  annoy_index.build(num_trees)
  build_ms = (time.perf_counter() - t0) * 1000

  # 3. 落盘并通过 mmap 加载（避免使用 TemporaryDirectory 导致退出前删文件报 WinError 32）
  work_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "annoy_cache")
  os.makedirs(work_dir, exist_ok=True)
  index_path = os.path.join(work_dir, "vectors.ann")
  cleanup_stale_file(index_path)

  annoy_index.save(index_path)
  file_size_mb = os.path.getsize(index_path) / (1024 * 1024)

  mmap_index = AnnoyIndex(dimension, metric)
  mmap_index.load(index_path)

  print("=== 索引分析 ===")
  print(f"索引包含的点数: {mmap_index.get_n_items()}")
  print(f"向量维度:       {mmap_index.f}")
  print(f"建树数量:       {num_trees} (建树耗时: {build_ms:.2f} ms)")
  print(f"索引文件大小:   {file_size_mb:.2f} MB")
  print(f"索引文件路径:   {index_path}")

  print("\n=== 不同 search_k 下的查询结果与召回率 ===")
  for search_k in [50, 200, 1000]:
    t1 = time.perf_counter()
    neighbor_ids, distances = mmap_index.get_nns_by_vector(
        query_point, top_k, search_k=search_k, include_distances=True
    )
    query_ms = (time.perf_counter() - t1) * 1000
    rec = recall_at_k(neighbor_ids, exact_set)
    print(
        f"search_k={search_k:4d} | Recall@{top_k}={rec:.2f} | "
        f"耗时={query_ms:.4f} ms"
    )
    for rank, (nid, dist) in enumerate(zip(neighbor_ids, distances), start=1):
      print(f"  Top {rank}: 索引 {nid}, 欧氏距离 {dist:.4f}")

  mmap_index.unload()
  del mmap_index

  # 4. 教学原型：单棵随机投影树分区演示
  toy_root = build_toy_rp_tree(
      data, np.arange(num_items), max_leaf_size=128, rng_gen=rng
  )
  leaf_candidates, leaf_depth = route_to_leaf(toy_root, query_point)
  print("\n=== 单棵随机投影树分区示例 ===")
  print(
      f"查询点落入叶子深度: {leaf_depth}，该叶子桶候选点数:"
      f" {len(leaf_candidates)}"
  )


if __name__ == "__main__":
  main()
