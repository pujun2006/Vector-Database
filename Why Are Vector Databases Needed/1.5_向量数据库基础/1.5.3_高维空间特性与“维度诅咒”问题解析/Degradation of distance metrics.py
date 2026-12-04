import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)


def generate_high_dim_data(dimensions, num_points=500):
  return np.random.rand(num_points, dimensions)


def analyze_distance_metrics(dimensions_list, num_points=500):
  results = []
  for dim in dimensions_list:
    data = generate_high_dim_data(dim, num_points)
    eu_distances = euclidean_distances(data)
    cos_similarities = cosine_similarity(data)

    eu_dist_flat = eu_distances[np.triu_indices(num_points, k=1)]
    cos_sim_flat = cos_similarities[np.triu_indices(num_points, k=1)]

    eu_mean = float(np.mean(eu_dist_flat))
    eu_std = float(np.std(eu_dist_flat))
    results.append({
        'dimension': dim,
        'euclidean_mean': eu_mean,
        'euclidean_std': eu_std,
        'euclidean_cv': eu_std / eu_mean if eu_mean > 0 else 0.0,
        'cosine_mean': float(np.mean(cos_sim_flat)),
        'cosine_std': float(np.std(cos_sim_flat)),
    })
  return results


dimensions_list = [2, 10, 20, 50, 100]
results = analyze_distance_metrics(dimensions_list)

for res in results:
  print(
      f"维度: {res['dimension']:3d} | "
      f"欧氏均值: {res['euclidean_mean']:.4f}, 欧氏CV: {res['euclidean_cv']:.4f} | "
      f"余弦均值: {res['cosine_mean']:.4f}, 余弦标准差: {res['cosine_std']:.4f}"
  )

dims = [r['dimension'] for r in results]
eu_means = [r['euclidean_mean'] for r in results]
eu_cvs = [r['euclidean_cv'] for r in results]
cos_means = [r['cosine_mean'] for r in results]
cos_stds = [r['cosine_std'] for r in results]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

axes[0].plot(dims, eu_means, marker='o', label='欧氏距离均值')
axes[0].plot(dims, eu_cvs, marker='s', label='欧氏距离变异系数 (std/mean)')
axes[0].set_title('欧氏距离：尺度增长与相对离散度')
axes[0].set_xlabel('维度')
axes[0].set_ylabel('数值')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(dims, cos_means, marker='o', label='余弦相似度均值')
axes[1].plot(dims, cos_stds, marker='s', label='余弦相似度标准差')
axes[1].set_title('余弦相似度：均值收敛与标准差缩小')
axes[1].set_xlabel('维度')
axes[1].set_ylabel('数值')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()
