import os
import time
from annoy import AnnoyIndex
import numpy as np


def recall_at_k(pred_ids, gt_set):
  return len(set(pred_ids) & gt_set) / len(gt_set)


def safe_remove_file(file_path):
  if os.path.exists(file_path):
    try:
      os.remove(file_path)
    except PermissionError:
      print(
          f"提示: 文件 {file_path} 仍被系统句柄占用，将在进程退出后由操作系统释放。"
      )


def main():
  # 1. 生成测试数据（50,000 条 x 128 维）与批量查询集
  rng = np.random.default_rng(42)
  num_vectors = 50000
  dimension = 128
  num_queries = 50
  top_k = 10
  metric = "angular"

  data = rng.random((num_vectors, dimension), dtype=np.float32)
  queries = rng.random((num_queries, dimension), dtype=np.float32)

  # L2 归一化，使 angular 距离与余弦相似度保持一致
  data_norm = data / (np.linalg.norm(data, axis=1, keepdims=True) + 1e-12)
  queries_norm = queries / (
      np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12
  )

  # 计算精确 Ground Truth（余弦距离 1 - cos_sim）
  exact_top_k_list = []
  for q in queries_norm:
    cos_dist = 1.0 - (data_norm @ q)
    exact_top_k_list.append(set(np.argsort(cos_dist)[:top_k].tolist()))

  # 2. 使用 on_disk_build 直接在目标磁盘文件中构建索引
  num_trees = 25
  work_dir = os.path.join(
      os.path.dirname(os.path.abspath(__file__)), "annoy_perf_demo"
  )
  os.makedirs(work_dir, exist_ok=True)
  index_path = os.path.join(work_dir, "vectors_128d.ann")

  safe_remove_file(index_path)

  annoy_index = AnnoyIndex(dimension, metric)
  annoy_index.on_disk_build(index_path)

  for i in range(num_vectors):
    annoy_index.add_item(i, data_norm[i])

  t0 = time.perf_counter()
  annoy_index.build(num_trees)
  build_sec = time.perf_counter() - t0

  annoy_index.unload()
  del annoy_index

  file_size_mb = os.path.getsize(index_path) / (1024 * 1024)

  # 3. 通过 mmap 加载同一索引文件并测试不同 search_k 的召回率与延迟/QPS
  loaded_index = AnnoyIndex(dimension, metric)
  loaded_index.load(index_path)

  print("=== 索引构建与存储概况 ===")
  print(f"向量数量:       {loaded_index.get_n_items()}")
  print(f"向量维度:       {loaded_index.f}")
  print(f"随机投影树数量: {num_trees}")
  print(f"建树耗时:       {build_sec:.3f} s")
  print(f"索引文件大小:   {file_size_mb:.2f} MB")

  print("\n=== 不同 search_k 下的召回率、单次平均延迟与批量 QPS ===")
  for search_k in [200, 1000, 3000, 8000]:
    recalls = []
    t_start = time.perf_counter()
    for idx_q, q_vec in enumerate(queries_norm):
      # include_distances=False 时仅返回近邻 ID 列表
      nn_ids = loaded_index.get_nns_by_vector(
          q_vec, top_k, search_k=search_k, include_distances=False
      )
      recalls.append(recall_at_k(nn_ids, exact_top_k_list[idx_q]))
    total_ms = (time.perf_counter() - t_start) * 1000
    avg_latency_ms = total_ms / num_queries
    qps = num_queries / (total_ms / 1000)
    mean_recall = float(np.mean(recalls))

    print(
        f"search_k={search_k:4d} | 平均 Recall@{top_k}={mean_recall:.3f} | "
        f"平均耗时={avg_latency_ms:.3f} ms | 吞吐={qps:,.1f} QPS"
    )

  # 展示第一条查询在 search_k=3000 下的具体 Top-5 结果（include_distances=True 返回二元组）
  sample_ids, sample_dists = loaded_index.get_nns_by_vector(
      queries_norm[0], 5, search_k=3000, include_distances=True
  )
  print("\n=== 第一条查询示例 (search_k=3000, Top-5) ===")
  for rank, (nid, dist) in enumerate(zip(sample_ids, sample_dists), start=1):
    print(f"  Top {rank}: 向量 ID={nid}, 距离={dist:.4f}")

  # 释放 mmap 索引并尝试清理文件
  loaded_index.unload()
  del loaded_index
  safe_remove_file(index_path)


if __name__ == "__main__":
  main()
