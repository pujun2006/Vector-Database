import argparse
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import open3d as o3d
import pandas as pd
import psutil
from flask import Flask, jsonify, request
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, normalize


# ==========================================
# 1. 多模态数据预处理模块（对应 例13-1）
# ==========================================
class MultimodalPreprocessor:
    def __init__(self, output_dir: str = "output/preprocessed_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def load_point_cloud(file_path: str) -> np.ndarray:
        point_cloud = o3d.io.read_point_cloud(file_path)
        return np.asarray(point_cloud.points, dtype=np.float32)

    @staticmethod
    def clean_point_cloud(points: np.ndarray, noise_threshold: float = 0.01) -> np.ndarray:
        if len(points) == 0:
            return points
        centroid = np.mean(points, axis=0)
        distances = np.linalg.norm(points - centroid, axis=1)
        return points[distances < np.mean(distances) + noise_threshold]

    @staticmethod
    def normalize_numeric_data(data: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        scaler = MinMaxScaler()
        data = data.copy()
        data[columns] = scaler.fit_transform(data[columns])
        return data

    @staticmethod
    def preprocess_images(image_dir: str, output_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        processed_images = []
        img_path_dir = Path(image_dir)
        if not img_path_dir.exists():
            return np.empty((0, output_size[1], output_size[0], 3), dtype=np.uint8)

        for file_name in sorted(os.listdir(img_path_dir)):
            img_path = img_path_dir / file_name
            if not img_path.is_file():
                continue
            with Image.open(img_path) as image:
                rgb_img = image.convert("RGB").resize(output_size)
                processed_images.append(np.asarray(rgb_img, dtype=np.uint8))
        return np.asarray(processed_images, dtype=np.uint8)

    def run(
        self,
        point_cloud_file: Optional[str] = None,
        gps_file: Optional[str] = None,
        image_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {}

        if point_cloud_file and Path(point_cloud_file).exists():
            raw_points = self.load_point_cloud(point_cloud_file)
            cleaned_points = self.clean_point_cloud(raw_points)
            np.save(self.output_dir / "point_cloud.npy", cleaned_points)
            result["point_cloud"] = cleaned_points

        if gps_file and Path(gps_file).exists():
            gps_df = pd.read_csv(gps_file)
            cols = [c for c in ["latitude", "longitude", "speed"] if c in gps_df.columns]
            if cols:
                gps_df = self.normalize_numeric_data(gps_df, cols)
            gps_df.to_csv(self.output_dir / "gps_data.csv", index=False)
            result["gps_data"] = gps_df

        if image_dir and Path(image_dir).exists():
            images = self.preprocess_images(image_dir)
            np.save(self.output_dir / "images.npy", images)
            result["images"] = images

        return result


# ==========================================
# 2. 多模态特征向量生成模块（对应 例13-2）
# ==========================================
class MultimodalVectorGenerator:
    def __init__(self, output_dir: str = "output/vectors", target_dim: int = 128):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.target_dim = target_dim
        self._image_model = None
        self._preprocess_input = None

    def _load_image_backbone(self):
        if self._image_model is None:
            from tensorflow.keras.applications import ResNet50
            from tensorflow.keras.applications.resnet50 import preprocess_input

            self._image_model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
            self._preprocess_input = preprocess_input
        return self._image_model, self._preprocess_input

    @staticmethod
    def _pad_or_project(vectors: np.ndarray, target_dim: int) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        curr_dim = vectors.shape[1]
        if curr_dim == target_dim:
            return vectors
        if curr_dim > target_dim:
            return vectors[:, :target_dim]
        pad_width = ((0, 0), (0, target_dim - curr_dim))
        return np.pad(vectors, pad_width, mode="constant")

    def generate_point_cloud_vectors(self, points: np.ndarray, n_components: int = 64) -> np.ndarray:
        if len(points) == 0:
            return np.empty((0, self.target_dim), dtype=np.float32)
        actual_components = min(n_components, points.shape[0], points.shape[1])
        pca = PCA(n_components=actual_components)
        vecs = pca.fit_transform(points)
        vecs = normalize(vecs)
        return self._pad_or_project(vecs, self.target_dim)

    def generate_gps_vectors(self, gps_data: pd.DataFrame) -> np.ndarray:
        cols = [c for c in ["latitude", "longitude", "speed"] if c in gps_data.columns]
        if not cols or len(gps_data) == 0:
            return np.empty((0, self.target_dim), dtype=np.float32)
        vecs = normalize(gps_data[cols].to_numpy(dtype=np.float32))
        return self._pad_or_project(vecs, self.target_dim)

    def generate_image_vectors(self, images: np.ndarray, use_pretrained: bool = True) -> np.ndarray:
        if len(images) == 0:
            return np.empty((0, self.target_dim), dtype=np.float32)
        if use_pretrained:
            try:
                model, preprocess_fn = self._load_image_backbone()
                preprocessed = preprocess_fn(images.astype(np.float32))
                vecs = model.predict(preprocessed, verbose=0)
                vecs = normalize(vecs)
                return self._pad_or_project(vecs, self.target_dim)
            except Exception:
                pass
        flat = images.reshape(len(images), -1).astype(np.float32)
        vecs = normalize(flat)
        return self._pad_or_project(vecs, self.target_dim)

    def run(
        self,
        point_cloud_file: Optional[str] = None,
        gps_file: Optional[str] = None,
        image_file: Optional[str] = None,
        use_pretrained_cnn: bool = True,
    ) -> Dict[str, np.ndarray]:
        vectors_map: Dict[str, np.ndarray] = {}

        if point_cloud_file and Path(point_cloud_file).exists():
            pts = np.load(point_cloud_file)
            pc_vecs = self.generate_point_cloud_vectors(pts)
            np.save(self.output_dir / "point_cloud_vectors.npy", pc_vecs)
            vectors_map["point_cloud"] = pc_vecs

        if gps_file and Path(gps_file).exists():
            gps_df = pd.read_csv(gps_file)
            gps_vecs = self.generate_gps_vectors(gps_df)
            np.save(self.output_dir / "gps_vectors.npy", gps_vecs)
            vectors_map["gps"] = gps_vecs

        if image_file and Path(image_file).exists():
            imgs = np.load(image_file)
            img_vecs = self.generate_image_vectors(imgs, use_pretrained=use_pretrained_cnn)
            np.save(self.output_dir / "image_vectors.npy", img_vecs)
            vectors_map["image"] = img_vecs

        return vectors_map


# ==========================================
# 3. 索引管理、检索、动态更新与监控（对应 例13-3 ~ 例13-7）
# ==========================================
class VectorIndexSystem:
    def __init__(self, index_dir: str = "output/indices", dim: int = 128):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.indices: Dict[str, faiss.Index] = {}
        self.metadata_store: Dict[str, List[Dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def build_index(
        self,
        vectors: np.ndarray,
        index_type: str = "Flat",
        nlist: int = 100,
        nprobe: int = 10,
        with_ids: bool = True,
    ) -> faiss.Index:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        dim = vectors.shape[1]
        num_vecs = vectors.shape[0]

        if index_type == "Flat" or num_vecs < max(nlist, 20):
            base_index = faiss.IndexFlatL2(dim)
        elif index_type == "IVF":
            effective_nlist = min(nlist, max(1, num_vecs // 4))
            quantizer = faiss.IndexFlatL2(dim)
            base_index = faiss.IndexIVFFlat(quantizer, dim, effective_nlist)
            base_index.train(vectors)
            base_index.nprobe = min(nprobe, effective_nlist)
        elif index_type == "HNSW":
            m_neighbors = min(32, max(4, nlist // 3))
            base_index = faiss.IndexHNSWFlat(dim, m_neighbors)
            base_index.hnsw.efConstruction = 200
            base_index.hnsw.efSearch = 50
        else:
            raise ValueError(f"未知的索引类型: {index_type}")

        if with_ids and not isinstance(base_index, faiss.IndexHNSWFlat):
            index = faiss.IndexIDMap(base_index)
            ids = np.arange(num_vecs, dtype=np.int64)
            index.add_with_ids(vectors, ids)
        else:
            index = base_index
            index.add(vectors)

        return index

    def save_modality(self, modality: str, index: faiss.Index, metadata: List[Dict[str, Any]]) -> None:
        faiss.write_index(index, str(self.index_dir / f"{modality}_index.faiss"))
        np.save(self.index_dir / f"{modality}_metadata.npy", np.array(metadata, dtype=object), allow_pickle=True)

    def load_modality(self, modality: str) -> Tuple[Optional[faiss.Index], List[Dict[str, Any]]]:
        idx_path = self.index_dir / f"{modality}_index.faiss"
        meta_path = self.index_dir / f"{modality}_metadata.npy"
        if not idx_path.exists():
            return None, []
        idx = faiss.read_index(str(idx_path))
        meta = np.load(meta_path, allow_pickle=True).tolist() if meta_path.exists() else []
        self.indices[modality] = idx
        self.metadata_store[modality] = meta
        return idx, meta

    def construct_all_indices(
        self,
        vectors_map: Dict[str, np.ndarray],
        metadata_map: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> None:
        with self._lock:
            configs = {
                "point_cloud": ("HNSW", 100, 10),
                "gps": ("Flat", 100, 10),
                "image": ("IVF", 100, 10),
            }
            for modality, vecs in vectors_map.items():
                if len(vecs) == 0:
                    continue
                idx_type, nlist, nprobe = configs.get(modality, ("Flat", 100, 10))
                idx = self.build_index(vecs, index_type=idx_type, nlist=nlist, nprobe=nprobe, with_ids=True)
                meta = (
                    metadata_map[modality]
                    if metadata_map and modality in metadata_map
                    else [{"id": i, "modality": modality} for i in range(len(vecs))]
                )
                self.indices[modality] = idx
                self.metadata_store[modality] = meta
                self.save_modality(modality, idx, meta)

    def search(
        self,
        modality: str,
        query_vectors: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[List[Dict[str, Any]]]:
        with self._lock:
            if modality not in self.indices:
                self.load_modality(modality)
            index = self.indices.get(modality)
            metadata = self.metadata_store.get(modality, [])
            if index is None or index.ntotal == 0:
                return [[] for _ in range(len(query_vectors))]

            q_vecs = np.asarray(query_vectors, dtype=np.float32)
            if q_vecs.ndim == 1:
                q_vecs = q_vecs.reshape(1, -1)

            search_k = min(max(top_k * 4, top_k), index.ntotal)
            distances, indices = index.search(q_vecs, search_k)

            results: List[List[Dict[str, Any]]] = []
            for dist_row, idx_row in zip(distances, indices):
                matched: List[Dict[str, Any]] = []
                for dist, doc_id in zip(dist_row, idx_row):
                    if doc_id < 0 or doc_id >= len(metadata):
                        continue
                    item_meta = metadata[doc_id]
                    if filters and not all(item_meta.get(k) == v for k, v in filters.items()):
                        continue
                    matched.append({
                        "id": int(doc_id),
                        "distance": float(dist),
                        "metadata": item_meta,
                    })
                    if len(matched) >= top_k:
                        break
                results.append(matched)
            return results

    def dynamic_insert(
        self,
        modality: str,
        new_vectors: np.ndarray,
        new_metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        with self._lock:
            if modality not in self.indices:
                self.load_modality(modality)
            new_vecs = np.asarray(new_vectors, dtype=np.float32)
            if new_vecs.ndim == 1:
                new_vecs = new_vecs.reshape(1, -1)

            index = self.indices.get(modality)
            metadata = self.metadata_store.get(modality, [])
            if index is None:
                index = faiss.IndexIDMap(faiss.IndexFlatL2(new_vecs.shape[1]))

            start_id = len(metadata)
            ids = np.arange(start_id, start_id + len(new_vecs), dtype=np.int64)

            if isinstance(index, faiss.IndexIDMap):
                index.add_with_ids(new_vecs, ids)
            elif isinstance(index, faiss.IndexHNSWFlat):
                index.add(new_vecs)
            else:
                index = faiss.IndexIDMap(index)
                index.add_with_ids(new_vecs, ids)

            appended_meta = (
                new_metadata
                if new_metadata and len(new_metadata) == len(new_vecs)
                else [{"id": start_id + i, "modality": modality} for i in range(len(new_vecs))]
            )
            metadata.extend(appended_meta)

            self.indices[modality] = index
            self.metadata_store[modality] = metadata
            self.save_modality(modality, index, metadata)
            return index.ntotal

    def dynamic_delete(self, modality: str, delete_conditions: Dict[str, Any]) -> int:
        with self._lock:
            if modality not in self.indices:
                self.load_modality(modality)
            index = self.indices.get(modality)
            metadata = self.metadata_store.get(modality, [])
            if index is None or index.ntotal == 0:
                return 0

            keep_indices = [
                i for i, item in enumerate(metadata)
                if not all(item.get(k) == v for k, v in delete_conditions.items())
            ]
            filtered_meta = [metadata[i] for i in keep_indices]

            if not keep_indices:
                new_index = faiss.IndexIDMap(faiss.IndexFlatL2(self.dim))
            else:
                all_vecs = index.reconstruct_n(0, index.ntotal)
                filtered_vecs = np.asarray(all_vecs[keep_indices], dtype=np.float32)
                new_index = faiss.IndexIDMap(faiss.IndexFlatL2(filtered_vecs.shape[1]))
                new_index.add_with_ids(filtered_vecs, np.arange(len(filtered_vecs), dtype=np.int64))

            self.indices[modality] = new_index
            self.metadata_store[modality] = filtered_meta
            self.save_modality(modality, new_index, filtered_meta)
            return new_index.ntotal

    def reset_modality(self, modality: str) -> int:
        with self._lock:
            new_index = faiss.IndexIDMap(faiss.IndexFlatL2(self.dim))
            self.indices[modality] = new_index
            self.metadata_store[modality] = []
            self.save_modality(modality, new_index, [])
            return 0

    @staticmethod
    def get_system_resources() -> Dict[str, Any]:
        memory = psutil.virtual_memory()
        cpu = psutil.cpu_percent(interval=0.2)
        gpu_usage: Any = "无GPU数据"
        try:
            import GPUtil

            gpus = GPUtil.getGPUs()
            if gpus:
                gpu_usage = round(sum(g.load * 100 for g in gpus) / len(gpus), 2)
        except ImportError:
            pass
        return {
            "cpu_percent": cpu,
            "memory_percent": memory.percent,
            "gpu_usage": gpu_usage,
        }

    def monitor_and_optimize(
        self,
        modality: str,
        test_vectors: np.ndarray,
        ground_truth_ids: List[int],
        top_k: int = 10,
    ) -> Dict[str, Any]:
        with self._lock:
            if modality not in self.indices:
                self.load_modality(modality)
            index = self.indices.get(modality)
            if index is None or index.ntotal == 0:
                return {"status": "empty", "latency_sec": 0.0, "accuracy_percent": 0.0}

            q_vecs = np.asarray(test_vectors, dtype=np.float32)
            start_time = time.time()
            _, result_ids = index.search(q_vecs, min(top_k, index.ntotal))
            elapsed = time.time() - start_time

            correct = sum(
                1 for gt, row in zip(ground_truth_ids, result_ids) if gt in row
            )
            accuracy = (correct / max(1, len(ground_truth_ids))) * 100.0

            optimized = False
            if elapsed > 1.0 or accuracy < 90.0:
                if hasattr(index, "nprobe"):
                    index.nprobe = min(16, max(1, index.ntotal // 50))
                    optimized = True
                elif hasattr(index, "hnsw"):
                    index.hnsw.efSearch = max(index.hnsw.efSearch, 64)
                    optimized = True
                if optimized:
                    self.save_modality(modality, index, self.metadata_store.get(modality, []))

            return {
                "latency_sec": round(elapsed, 4),
                "accuracy_percent": round(accuracy, 2),
                "optimized": optimized,
                "total_vectors": index.ntotal,
            }


# ==========================================
# 4. Flask REST API 服务（对应 例13-8、例13-9）
# ==========================================
def create_app(system: VectorIndexSystem, default_modality: str = "point_cloud") -> Flask:
    app = Flask(__name__)

    @app.route("/insert", methods=["POST"])
    def insert_vectors():
        try:
            payload = request.get_json(force=True)
            modality = payload.get("modality", default_modality)
            vectors = np.array(payload["vectors"], dtype=np.float32)
            metadata = payload.get("metadata", None)
            total = system.dynamic_insert(modality, vectors, metadata)
            return jsonify({"message": "数据插入成功", "modality": modality, "total_vectors": total})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/search", methods=["POST"])
    def search_vectors():
        try:
            payload = request.get_json(force=True)
            modality = payload.get("modality", default_modality)
            query_vectors = np.array(payload["query_vectors"], dtype=np.float32)
            top_k = int(payload.get("top_k", 5))
            filters = payload.get("filters", None)
            results = system.search(modality, query_vectors, top_k=top_k, filters=filters)
            return jsonify({"modality": modality, "results": results})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/update", methods=["POST"])
    def update_vectors():
        try:
            payload = request.get_json(force=True)
            modality = payload.get("modality", default_modality)
            action = payload.get("action", "insert")
            if action == "delete":
                conditions = payload.get("conditions", {})
                total = system.dynamic_delete(modality, conditions)
                return jsonify({"message": "动态删除成功", "modality": modality, "total_vectors": total})
            new_vectors = np.array(payload["vectors"], dtype=np.float32)
            metadata = payload.get("metadata", None)
            total = system.dynamic_insert(modality, new_vectors, metadata)
            return jsonify({"message": "动态更新成功", "modality": modality, "total_vectors": total})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/monitor", methods=["GET"])
    def monitor_system():
        try:
            modality = request.args.get("modality", default_modality)
            if modality not in system.indices:
                system.load_modality(modality)
            idx = system.indices.get(modality)
            ntotal = idx.ntotal if idx else 0
            resources = system.get_system_resources()
            return jsonify({
                "modality": modality,
                "total_vectors": ntotal,
                "resources": resources,
                "status": "系统运行正常",
            })
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/reset", methods=["POST"])
    def reset_index():
        try:
            payload = request.get_json(silent=True) or {}
            modality = payload.get("modality", default_modality)
            total = system.reset_modality(modality)
            return jsonify({"message": "索引已重置", "modality": modality, "total_vectors": total})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    return app


# ==========================================
# 5. 综合测试流程（对应 例13-7）
# ==========================================
def run_integrated_test() -> None:
    print("=== 开始多模态向量检索系统综合测试 ===")
    dim = 128
    num_samples = 200

    pc_vecs = np.random.random((num_samples, dim)).astype(np.float32)
    gps_vecs = np.random.random((num_samples, dim)).astype(np.float32)
    img_vecs = np.random.random((num_samples, dim)).astype(np.float32)

    weathers = ["sunny", "rainy", "cloudy"]
    times = ["morning", "afternoon", "evening"]
    metadata_list = [
        {"id": i, "weather": weathers[i % 3], "time_of_day": times[i % 3]}
        for i in range(num_samples)
    ]

    system = VectorIndexSystem(index_dir="test_output/indices", dim=dim)
    system.construct_all_indices(
        vectors_map={"point_cloud": pc_vecs, "gps": gps_vecs, "image": img_vecs},
        metadata_map={
            "point_cloud": list(metadata_list),
            "gps": list(metadata_list),
            "image": list(metadata_list),
        },
    )
    print("1. 索引构建完成")

    queries = pc_vecs[:5]
    filtered_res = system.search("point_cloud", queries, top_k=3, filters={"weather": "sunny"})
    print(f"2. 带元数据过滤检索完成，首条查询命中数: {len(filtered_res[0])}")

    new_vecs = np.random.random((10, dim)).astype(np.float32)
    new_meta = [{"id": 999 + i, "weather": "rainy", "time_of_day": "evening"} for i in range(10)]
    after_insert = system.dynamic_insert("point_cloud", new_vecs, new_meta)
    after_delete = system.dynamic_delete("point_cloud", {"weather": "rainy", "time_of_day": "evening"})
    print(f"3. 动态更新完成：插入后总数={after_insert}，删除后总数={after_delete}")

    perf = system.monitor_and_optimize("point_cloud", queries, ground_truth_ids=[0, 1, 2, 3, 4], top_k=5)
    print(f"4. 性能监控结果：{perf}")
    print("=== 综合测试结束 ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多模态向量检索整合服务")
    parser.add_argument("--mode", choices=["test", "api"], default="test", help="运行模式：test 或 api")
    parser.add_argument("--host", default="0.0.0.0", help="API 监听地址")
    parser.add_argument("--port", type=int, default=5000, help="API 监听端口")
    args = parser.parse_args()

    if args.mode == "test":
        run_integrated_test()
    else:
        vec_system = VectorIndexSystem(index_dir="api_data/indices", dim=128)
        flask_app = create_app(vec_system, default_modality="point_cloud")
        flask_app.run(host=args.host, port=args.port, debug=False)
