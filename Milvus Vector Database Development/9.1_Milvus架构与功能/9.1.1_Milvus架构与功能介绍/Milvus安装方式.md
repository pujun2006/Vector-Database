Milvus 主要有 **Milvus Standalone（单机版）** 与 **Milvus Distributed（分布式集群版）** 两种部署形态，常见安装方式包括 **Docker Compose**、**Kubernetes（Helm / Milvus Operator）** 以及本地轻量运行方式（如 Milvus Lite）。生产环境通常按数据规模、高可用要求和运维体系选择对应方式。

---

## 一、 部署形态与安装方式概览

| 部署形态 | 典型安装方式 | 适用场景 | 特点 |
| --- | --- | --- | --- |
| **本地/轻量形态** | Python 库（Milvus Lite）或单机容器 | 本地开发、Notebook 实验、小规模原型 | 启动快、依赖少，适合快速验证检索逻辑 |
| **单机版（Standalone）** | Docker Compose / K8s 单机部署 | 中小规模数据、测试环境、单节点生产 | 将各组件打包在同一主机或单实例中，运维简单 |
| **分布式版（Distributed）** | Kubernetes（Helm Chart / Milvus Operator） | 海量向量、高并发线上业务、高可用要求 | 代理、协调器与工作节点独立扩缩容，依赖外部持久化存储 |

---

## 二、 常见安装步骤

### 1. Docker Compose 安装单机版（适合快速部署与测试）

1. **检查环境**：准备 Linux/macOS/WSL2 主机，安装 Docker 与 Docker Compose，并预留足够的 CPU、内存和磁盘空间（向量索引加载会占用较多内存）。
2. **获取编排文件**：下载官方对应版本的 `docker-compose.yml` 文件（单机版通常包含 `milvus-standalone`、用于元数据的 `etcd` 以及用于对象存储的 `minio`）。
3. **启动服务**：在配置文件所在目录执行容器编排启动命令，等待各依赖与 Milvus 容器进入健康状态。
4. **连通验证**：通过官方 SDK（如 Python `pymilvus`）连接本地服务端口（默认 `19530`），创建 Collection、插入向量并执行一次检索验证可用性。

### 2. Kubernetes 安装分布式版（适合生产与弹性扩容）

1. **准备 K8s 集群与存储**：确保 Kubernetes 集群可用，并准备好持久卷（PV/PVC）或外部高可用存储组件（对象存储如 S3/MinIO、元数据存储 etcd 集群、消息/日志队列等）。
2. **选择安装工具**：
* **Milvus Operator**：通过自定义资源（CRD）声明式管理集群生命周期、滚动升级与组件扩缩容，适合长期生产运维。
* **Helm Chart**：通过参数化 `values.yaml` 快速渲染并部署各组件，便于纳入 CI/CD 或 GitOps 流程。


3. **配置资源与节点**：按业务负载分别为 Proxy、Coordinator 及各类 Worker 节点配置 CPU/内存限制、副本数和存储参数，避免因内存不足（OOM）导致查询节点频繁重启。
4. **暴露服务与监控**：通过 `Service`、`Ingress` 或负载均衡器暴露访问入口，并接入 Prometheus / Grafana 监控查询延迟、QPS、内存使用率与段合并状态。

---

## 三、 选型与避坑建议

* **先跑通再扩规模**：开发与早期验证阶段优先用单机容器快速闭环，数据规模增长或需要高可用时再迁往 Kubernetes 分布式部署。
* **重点关注内存与存储 I/O**：向量索引检索高度依赖内存命中率与磁盘/对象存储吞吐，部署前应结合向量维度、总量与索引类型估算内存预算。
* **版本与依赖对齐**：升级或重装时保持 SDK、服务端镜像及配置文件版本一致，避免因配置项变更或协议差异引发兼容问题。
