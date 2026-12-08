import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sortedcontainers import SortedDict


# 模块 1：数据预处理与向量编码
class DataPreprocessor:
    @staticmethod
    def normalize_vector(vector: np.ndarray) -> np.ndarray:
        vec = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    @staticmethod
    def encode_case_metadata(metadata: Dict[str, Any], dim: int = 8) -> np.ndarray:
        """
        基于案件元数据生成确定性特征向量（便于演示与可复现检索）；
        实际工程中可替换为文本/行为特征编码器输出。
        """
        seed_str = (
            f"{metadata.get('type', '')}|{metadata.get('location', '')}|"
            f"{metadata.get('status', '')}|{metadata.get('time_slot', '')}"
        )
        rng = np.random.default_rng(abs(hash(seed_str)) % (2**32))
        return DataPreprocessor.normalize_vector(rng.random(dim))


# 模块 2：元数据管理模块
class MetadataManager:
    def __init__(self) -> None:
        self.metadata: SortedDict[str, Dict[str, Any]] = SortedDict()

    def add_metadata(self, case_id: str, metadata: Dict[str, Any]) -> None:
        record = dict(metadata)
        record.setdefault("status", "未结")
        record.setdefault("severity", "中")
        self.metadata[case_id] = record

    def update_metadata(self, case_id: str, updates: Dict[str, Any]) -> bool:
        if case_id not in self.metadata:
            return False
        self.metadata[case_id].update(updates)
        return True

    def get_metadata(self, case_id: str) -> Optional[Dict[str, Any]]:
        item = self.metadata.get(case_id)
        return dict(item) if item is not None else None

    def search_by_conditions(self, conditions: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
        """支持多条件组合过滤（全部条件均需满足）。"""
        if not conditions:
            return {cid: dict(data) for cid, data in self.metadata.items()}
        return {
            case_id: dict(data)
            for case_id, data in self.metadata.items()
            if all(data.get(key) == value for key, value in conditions.items())
        }


# 模块 3：检索与行为分析模块
class SearchAndAnalysis:
    def __init__(self) -> None:
        self.case_vectors: Dict[str, np.ndarray] = {}
        self.metadata: Dict[str, Dict[str, Any]] = {}

    def add_case(self, case_id: str, vector: np.ndarray, metadata: Dict[str, Any]) -> None:
        self.case_vectors[case_id] = DataPreprocessor.normalize_vector(vector)
        self.metadata[case_id] = dict(metadata)

    def update_case_metadata(self, case_id: str, updates: Dict[str, Any]) -> None:
        if case_id in self.metadata:
            self.metadata[case_id].update(updates)

    def multi_condition_search(self, conditions: Optional[Dict[str, Any]] = None) -> List[str]:
        if not conditions:
            return list(self.metadata.keys())
        return [
            case_id
            for case_id, data in self.metadata.items()
            if all(data.get(key) == value for key, value in conditions.items())
        ]

    def vector_similarity_search(
        self,
        query_vector: np.ndarray,
        candidate_ids: Optional[List[str]] = None,
        top_k: int = 3,
    ) -> List[Tuple[str, float]]:
        """在指定候选案件集（或全量案件）中按余弦相似度检索 Top-K。"""
        target_ids = candidate_ids if candidate_ids is not None else list(self.case_vectors.keys())
        valid_ids = [cid for cid in target_ids if cid in self.case_vectors]
        if not valid_ids or top_k <= 0:
            return []

        q_vec = DataPreprocessor.normalize_vector(query_vector).reshape(1, -1)
        matrix = np.vstack([self.case_vectors[cid] for cid in valid_ids])
        sims = cosine_similarity(q_vec, matrix).flatten()

        k = min(top_k, len(valid_ids))
        top_indices = np.argsort(-sims)[:k]
        return [(valid_ids[int(idx)], round(float(sims[int(idx)]), 4)) for idx in top_indices]

    def evaluate_behavior_risk(self, case_id: str) -> Dict[str, Any]:
        """
        基于案件元数据统计同区域/同类未结案件聚集度，计算行为风险分与预警原因。
        """
        target = self.metadata.get(case_id)
        if target is None:
            return {"risk_score": 0.0, "risk_level": "无", "reasons": []}

        location = target.get("location")
        crime_type = target.get("type")
        status = target.get("status", "未结")

        same_location_open = sum(
            1
            for m in self.metadata.values()
            if m.get("location") == location and m.get("status") == "未结"
        )
        same_type_same_loc = sum(
            1
            for m in self.metadata.values()
            if m.get("location") == location and m.get("type") == crime_type
        )

        score = 0.2
        reasons: List[str] = []

        if status == "未结":
            score += 0.25
            reasons.append("案件处于未结状态")
        if same_location_open >= 2:
            score += 0.30
            reasons.append(f"{location}存在多起未结案件（共 {same_location_open} 起）")
        if same_type_same_loc >= 2:
            score += 0.25
            reasons.append(f"{location}同类案件（{crime_type}）重复出现（共 {same_type_same_loc} 起）")

        score = round(min(score, 1.0), 2)
        if score >= 0.7:
            level = "高危"
        elif score >= 0.45:
            level = "中危"
        else:
            level = "低危"

        return {
            "case_id": case_id,
            "risk_score": score,
            "risk_level": level,
            "reasons": reasons,
        }


# 模块 4：实时预警与推送模块
class RealTimeAlert:
    def __init__(self) -> None:
        self.alert_log: List[Dict[str, Any]] = []

    def generate_alert(
        self,
        case_id: str,
        metadata: Dict[str, Any],
        risk_info: Dict[str, Any],
        extra_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        reasons = list(risk_info.get("reasons", []))
        if extra_reason:
            reasons.append(extra_reason)

        alert = {
            "case_id": case_id,
            "location": metadata.get("location", "未知"),
            "type": metadata.get("type", "未知"),
            "status": metadata.get("status", "未知"),
            "risk_level": risk_info.get("risk_level", "低危"),
            "risk_score": risk_info.get("risk_score", 0.0),
            "reasons": reasons,
            "timestamp": timestamp,
        }
        self.alert_log.append(alert)
        return alert

    def push_alert(self, alert: Dict[str, Any], methods: List[str]) -> None:
        for method in methods:
            print(f"通过 {method} 推送预警：{alert}")


# 模块 5：系统日志与监控模块
class SystemLogger:
    def __init__(self, log_file: str = "system_log.log") -> None:
        self.logger = logging.getLogger("CrimeAnalysisSystem")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.FileHandler(log_file, encoding="utf-8")
            formatter = logging.Formatter(
                "%(asctime)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def log_action(self, action: str, details: Any) -> None:
        self.logger.info(f"操作: {action}, 详情: {details}")

    def monitor_performance(self, operation: str, duration: float, memory_usage: float) -> None:
        self.logger.info(
            f"性能监控: {{'operation': '{operation}', 'duration': {duration:.6f}, 'memory_usage': {memory_usage}}}"
        )


# 系统集成
class CrimeAnalysisSystem:
    def __init__(self, vector_dim: int = 8) -> None:
        self.vector_dim = vector_dim
        self.preprocessor = DataPreprocessor()
        self.metadata_manager = MetadataManager()
        self.search_and_analysis = SearchAndAnalysis()
        self.alert_system = RealTimeAlert()
        self.logger = SystemLogger()

    def add_case(
        self,
        case_id: str,
        metadata: Dict[str, Any],
        vector: Optional[np.ndarray] = None,
    ) -> None:
        start_t = time.perf_counter()
        vec = vector if vector is not None else self.preprocessor.encode_case_metadata(metadata, self.vector_dim)
        self.search_and_analysis.add_case(case_id, vec, metadata)
        self.metadata_manager.add_metadata(case_id, metadata)
        self.logger.log_action("新增案件", {"case_id": case_id, **metadata})
        self.logger.monitor_performance("add_case", time.perf_counter() - start_t, 0.0)

    def update_case(self, case_id: str, updates: Dict[str, Any]) -> bool:
        updated = self.metadata_manager.update_metadata(case_id, updates)
        if updated:
            self.search_and_analysis.update_case_metadata(case_id, updates)
            self.logger.log_action("更新案件元数据", {"case_id": case_id, "updates": updates})
        return updated

    def search_cases(
        self,
        conditions: Optional[Dict[str, Any]] = None,
        query_vector: Optional[np.ndarray] = None,
        top_k: int = 3,
        filter_before_vector: bool = True,
    ) -> Dict[str, Any]:
        """
        支持多条件元数据过滤；若提供 query_vector，可先按元数据过滤候选集再做向量相似度排序。
        """
        start_t = time.perf_counter()
        self.logger.log_action("开始案件检索", {"conditions": conditions, "top_k": top_k})

        matched_ids = self.search_and_analysis.multi_condition_search(conditions)
        metadata_results = {
            cid: self.metadata_manager.get_metadata(cid)
            for cid in matched_ids
            if self.metadata_manager.get_metadata(cid) is not None
        }

        vector_results: Optional[List[Tuple[str, float]]] = None
        if query_vector is not None:
            candidates = matched_ids if filter_before_vector else None
            vector_results = self.search_and_analysis.vector_similarity_search(
                query_vector=query_vector,
                candidate_ids=candidates,
                top_k=top_k,
            )

        self.logger.monitor_performance("search_cases", time.perf_counter() - start_t, 0.0)
        return {
            "metadata_results": metadata_results,
            "vector_results": vector_results,
        }

    def analyze_and_alert(
        self,
        case_id: str,
        methods: List[str],
        min_risk_level: str = "中危",
        extra_reason: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """评估案件行为风险，达到阈值时自动生成并推送预警。"""
        level_rank = {"低危": 1, "中危": 2, "高危": 3}
        metadata = self.metadata_manager.get_metadata(case_id)
        if metadata is None:
            return None

        risk_info = self.search_and_analysis.evaluate_behavior_risk(case_id)
        if level_rank.get(risk_info["risk_level"], 0) < level_rank.get(min_risk_level, 2):
            return None

        alert = self.alert_system.generate_alert(
            case_id=case_id,
            metadata=metadata,
            risk_info=risk_info,
            extra_reason=extra_reason,
        )
        self.alert_system.push_alert(alert, methods)
        self.logger.log_action("预警生成并推送", alert)
        return alert


def test_crime_analysis_system() -> None:
    system = CrimeAnalysisSystem(vector_dim=8)
    system.add_case("case_1", {"type": "盗窃", "location": "城区A", "status": "未结"})
    system.add_case("case_2", {"type": "抢劫", "location": "城区B", "status": "未结"})
    system.add_case("case_3", {"type": "盗窃", "location": "城区A", "status": "未结"})
    system.add_case("case_4", {"type": "诈骗", "location": "城区A", "status": "已结"})

    # 多条件元数据过滤 + 候选集内向量相似度检索
    query_vec = system.preprocessor.encode_case_metadata(
        {"type": "盗窃", "location": "城区A", "status": "未结"},
        dim=8,
    )
    results = system.search_cases(
        conditions={"location": "城区A", "status": "未结"},
        query_vector=query_vec,
        top_k=2,
        filter_before_vector=True,
    )
    print(f"检索结果：{results}")

    # 基于元数据的行为风险评估与预警推送
    system.analyze_and_alert("case_1", methods=["短信", "电子邮件"], min_risk_level="中危")


if __name__ == "__main__":
    test_crime_analysis_system()
