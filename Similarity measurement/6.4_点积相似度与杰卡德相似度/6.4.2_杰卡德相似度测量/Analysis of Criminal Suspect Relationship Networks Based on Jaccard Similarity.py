import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def generate_suspect_features() -> tuple[list[str], np.ndarray, list[str], dict[str, set[str]]]:
    """
    构造嫌疑人特征集合及对应的二值特征矩阵。
    固定特征排序以保证结果可复现。
    """
    suspects = ["张伟", "李强", "王磊"]
    features: dict[str, set[str]] = {
        "张伟": {"北京", "上海", "黑色轿车", "IMEI编号12345"},
        "李强": {"北京", "广州", "蓝色摩托车", "IMEI编号12345"},
        "王磊": {"广州", "成都", "蓝色摩托车", "IMEI编号67890"},
    }

    # 排序保证特征列顺序在多次运行间保持一致
    all_features = sorted(set.union(*features.values()))
    feature_index = {feat: idx for idx, feat in enumerate(all_features)}

    feature_matrix = np.zeros((len(suspects), len(all_features)), dtype=np.int64)
    for i, suspect in enumerate(suspects):
        for feat in features[suspect]:
            feature_matrix[i, feature_index[feat]] = 1

    return suspects, feature_matrix, all_features, features


def jaccard_similarity_matrix(feature_matrix: np.ndarray) -> np.ndarray:
    """
    计算二值特征矩阵中任意两行之间的杰卡德相似度:
    J(i, j) = |F_i ∩ F_j| / |F_i ∪ F_j|
    对角线置为 1.0。
    """
    mat = np.asarray(feature_matrix, dtype=bool)
    if mat.ndim != 2:
        raise ValueError("feature_matrix 必须是二维矩阵")

    num_suspects = mat.shape[0]
    sim_matrix = np.eye(num_suspects, dtype=np.float64)

    for i in range(num_suspects):
        for j in range(i + 1, num_suspects):
            intersection = np.count_nonzero(mat[i] & mat[j])
            union = np.count_nonzero(mat[i] | mat[j])
            sim = (intersection / union) if union > 0 else 0.0
            sim_matrix[i, j] = sim
            sim_matrix[j, i] = sim

    return sim_matrix


def create_relationship_network(
    suspects: list[str],
    similarity_matrix: np.ndarray,
    suspect_features: dict[str, set[str]],
    threshold: float = 0.3,
) -> nx.Graph:
    """
    基于杰卡德相似度阈值构建嫌疑人关系网络，并在边上记录相似度权重与共享特征。
    """
    sim = np.asarray(similarity_matrix, dtype=np.float64)
    n = len(suspects)
    if sim.shape != (n, n):
        raise ValueError(f"similarity_matrix 形状 {sim.shape} 与嫌疑人数 {n} 不匹配")
    if not (0.0 <= threshold < 1.0):
        raise ValueError("threshold 必须在 [0.0, 1.0) 区间内")

    graph = nx.Graph()
    for name in suspects:
        feats = sorted(suspect_features.get(name, set()))
        graph.add_node(name, feature_count=len(feats), features=feats)

    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim[i, j])
            if score > threshold:
                u, v = suspects[i], suspects[j]
                shared = sorted(suspect_features.get(u, set()) & suspect_features.get(v, set()))
                graph.add_edge(u, v, weight=score, shared_features=shared)

    return graph


def visualize_relationship_network(
    graph: nx.Graph,
    seed: int = 42,
    show_plot: bool = False,
    save_path: str | None = "relationship_network.png",
) -> None:
    """
    可视化嫌疑人关系网络（边标注杰卡德相似度与共享特征）。
    """
    if graph.number_of_nodes() == 0:
        print("关系网络为空，跳过绘图。")
        return

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "PingFang SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    pos = nx.spring_layout(graph, seed=seed)
    edge_weights = nx.get_edge_attributes(graph, "weight")
    shared_map = nx.get_edge_attributes(graph, "shared_features")

    plt.figure(figsize=(8, 5))
    nx.draw(
        graph,
        pos,
        with_labels=True,
        node_color="#87CEEB",
        node_size=2200,
        font_size=11,
        font_weight="bold",
        edge_color="#555555",
        width=2.0,
    )

    edge_labels = {
        edge: f"J={weight:.2f}\n({', '.join(shared_map.get(edge, []))})"
        for edge, weight in edge_weights.items()
    }
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=9)
    plt.title("基于杰卡德相似度的嫌疑人关联网络", fontsize=13)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"图片已保存至: {save_path}")

    if show_plot:
        plt.show()
    plt.close()


if __name__ == "__main__":
    THRESHOLD = 0.3

    suspects, feature_matrix, all_features, suspect_features = generate_suspect_features()
    sim_matrix = jaccard_similarity_matrix(feature_matrix)
    graph = create_relationship_network(suspects, sim_matrix, suspect_features, threshold=THRESHOLD)

    print("嫌疑人列表:", suspects)
    print("特征维度列表:", all_features)
    print("\n嫌疑人特征矩阵:\n", feature_matrix)
    print("\n杰卡德相似度矩阵:\n", np.round(sim_matrix, 4))
    print("\n生成的嫌疑人关系网络边（含权重与共享特征）:")
    for u, v, attrs in graph.edges(data=True):
        print(f"  {u} -- {v}: 相似度={attrs['weight']:.4f}, 共享特征={attrs['shared_features']}")

    # 如在无图形界面的环境中运行，可将 show_plot 设为 False
    visualize_relationship_network(graph, seed=42, show_plot=True)
