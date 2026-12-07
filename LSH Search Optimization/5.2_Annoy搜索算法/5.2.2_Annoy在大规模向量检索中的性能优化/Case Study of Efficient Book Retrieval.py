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
          f"提示: {file_path} 仍被系统句柄占用，将在进程退出后由操作系统释放。"
      )


def main():
  # 1. 模拟图书馆数据库（10 万本图书，每本 128 维特征向量，使用 float32 节省内存与 I/O）
  rng = np.random.default_rng(42)
  num_books = 100000
  vector_dimension = 128
  top_k = 5
  metric = "euclidean"

  book_vectors = rng.random((num_books, vector_dimension), dtype=np.float32)
  query_vector = rng.random(vector_dimension, dtype=np.float32)

  # 精确最近邻（暴力计算欧氏距离，作为召回率基准）
  t_exact_0 = time.perf_counter()
  exact_dists = np.linalg.norm(book_vectors - query_vector, axis=1)
  exact_top_k = np.argsort(exact_dists)[:top_k]
  exact_elapsed_ms = (time.perf_counter() - t_exact_0) * 1000
  exact_set = set(exact_top_k.tolist())

  # 2. 构建并持久化 Annoy 索引
  num_trees = 50
  work_dir = os.path.join(
      os.path.dirname(os.path.abspath(__file__)), "library_annoy_demo"
  )
  os.makedirs(work_dir, exist_ok=True)
  index_path = os.path.join(work_dir, "library_annoy_index.ann")
  safe_remove_file(index_path)

  annoy_index = AnnoyIndex(vector_dimension, metric)
  # 如需在建树阶段进一步降低内存峰值，可启用: annoy_index.on_disk_build(index_path)
  for i in range(num_books):
    annoy_index.add_item(i, book_vectors[i])

  print("构建索引中，请稍候...")
  t_build_0 = time.perf_counter()
  annoy_index.build(num_trees)
  build_sec = time.perf_counter() - t_build_0

  annoy_index.save(index_path)
  annoy_index.unload()
  del annoy_index
  print(f"索引已保存到磁盘（建树耗时 {build_sec:.2f} s）。")

  # 3. 通过 mmap 加载索引并对比不同 search_k 下的检索效率与召回率
  loaded_index = AnnoyIndex(vector_dimension, metric)
  loaded_index.load(index_path)

  print("\n=== 不同 search_k 下的检索效率与召回率对比 ===")
  print(
      f"全量精确检索耗时参考: {exact_elapsed_ms:.3f} ms | Top-{top_k} 图书"
      f" ID: {exact_top_k.tolist()}"
  )

  for search_k in [500, 2000, 6000]:
    t_q_0 = time.perf_counter()
    pred_ids, pred_dists = loaded_index.get_nns_by_vector(
        query_vector, top_k, search_k=search_k, include_distances=True
    )
    query_ms = (time.perf_counter() - t_q_0) * 1000
    rec = recall_at_k(pred_ids, exact_set)
    print(
        f"search_k={search_k:4d} | Recall@{top_k}={rec:.2f} | "
        f"检索耗时={query_ms:.4f} ms | Top1 图书ID={pred_ids[0]} (距离={pred_dists[0]:.4f})"
    )

  # 4. 展示默认推荐参数 (search_k=2000) 下的具体 Top-5 图书结果
  default_search_k = 2000
  result_ids, result_dists = loaded_index.get_nns_by_vector(
      query_vector, top_k, search_k=default_search_k, include_distances=True
  )

  print(f"\n检索到的相似图书 (search_k={default_search_k}, Top-{top_k}):")
  for idx, (book_id, distance) in enumerate(zip(result_ids, result_dists), start=1):
    print(
        f"  结果 {idx}: 图书ID {book_id}, 欧氏距离 {distance:.4f}, "
        f"向量前4维={[round(float(x), 4) for x in book_vectors[book_id][:4]]}"
    )

  # 5. 性能与索引统计信息
  index_size_mb = os.path.getsize(index_path) / (1024 * 1024)
  print("\n=== 性能与索引分析 ===")
  print(f"图书总数:             {loaded_index.get_n_items()}")
  print(f"特征向量维度:         {loaded_index.f}")
  print(f"索引文件大小:         {index_size_mb:.2f} MB")
  print(f"随机投影树数量:       {num_trees}")
  print(f"建树总耗时:           {build_sec:.2f} s")
  print(f"单次查询最大检查节点数: {default_search_k}")

  # 释放 mmap 索引句柄并尝试清理索引文件
  loaded_index.unload()
  del loaded_index
  safe_remove_file(index_path)


if __name__ == "__main__":
  main()
