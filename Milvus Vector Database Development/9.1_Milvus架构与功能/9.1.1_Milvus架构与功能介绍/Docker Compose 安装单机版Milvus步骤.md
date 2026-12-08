使用 **Docker Compose** 安装 **Milvus Standalone（单机版）** 是开发测试与中小规模生产部署最常用的方式。它将 Milvus 核心服务与其依赖的元数据存储、对象存储打包在一套容器编排中，具备开箱即用、配置清晰、数据本地持久化等优点。

以下为你详细拆解安装前的准备、完整部署步骤、架构解析、常用自定义配置及运维管理命令。

---

### 一、 环境与前置条件

在开始安装前，请确认服务器或本地环境满足以下条件：

1. **硬件建议**：
* **最低配置**：2 核 CPU、4 GB 内存、10 GB 可用磁盘空间（仅适合轻量测试）。
* **推荐配置**：4 核及以上 CPU、16 GB 及以上内存、高速 SSD 磁盘（向量索引构建与检索会占用较多内存，数据量达百万级以上时需按向量维度预留充足内存）。


2. **软件依赖**：
* **Docker**：建议 20.10 及以上版本。
* **Docker Compose Plugin (V2)**：官方推荐使用 `docker compose` 命令（而非旧版独立的 `docker-compose` V1）。可通过以下两条命令验证：
```bash
docker --version
docker compose version

```




3. **端口未被占用**：
* `19530`：Milvus 默认对外服务的 gRPC / RESTful API 端口（SDK 连接端口）。
* `9091`：Milvus 指标监控与健康检查端口（也包含内置 WebUI 入口）。
* `9000` / `9001`：内置 MinIO 对象存储的 API 端口与控制台端口。



---

### 二、 安装与启动步骤

#### 第 1 步：创建独立工作目录

建议创建一个专门的目录存放编排文件和持久化数据，避免文件散落：

```bash
mkdir -p ~/milvus-standalone && cd ~/milvus-standalone

```
如果使用Windows CMD 语法 创建目录并进入，命令为：
```bash
mkdir %USERPROFILE%\milvus-standalone && cd /d %USERPROFILE%\milvus-standalone
```

#### 第 2 步：下载官方 `docker-compose.yaml` 文件

从 Milvus 官方 GitHub Releases 下载对应版本的单机版编排文件（以下以官方最新稳定版 `v3.0.7` 为例；如需其他版本如 `v2.6.x`，只需替换 URL 中的版本号）：

```bash
wget https://github.com/milvus-io/milvus/releases/download/v3.0.7/milvus-standalone-docker-compose.yaml -O docker-compose.yaml

```
如果使用Windows CMD 中下载，命令为：
```bash
curl -L https://github.com/milvus-io/milvus/releases/download/v3.0.7/milvus-standalone-docker-compose.yaml -o docker-compose.yaml
```
*(可选校验)*：下载完成后，可通过 `sha256sum docker-compose.yaml` 核对官方 Release 页面提供的校验值，确保文件完整。

#### 第 3 步：后台启动 Milvus 服务

在 `docker-compose.yaml` 所在目录执行启动命令：

```bash
sudo docker compose up -d

```

首次启动会自动拉取镜像并初始化目录，稍等片刻后，查看容器运行状态：

```bash
sudo docker compose ps

```

当看到以下三个核心容器状态均为 `Up` 且健康检查显示 `(healthy)` 时，即表示启动成功：

* **`milvus-etcd`**：负责存储 Collection Schema、分区、段状态等集群元数据（默认不向宿主机暴露端口）。
* **`milvus-minio`**：内置的对象存储服务，用于持久化向量数据段（Segment）、索引文件以及预写日志（WAL）。
* **`milvus-standalone`**：Milvus 主进程容器，将所有逻辑组件打包运行，对外暴露 `19530` 和 `9091` 端口。
<img width="1450" height="295" alt="e892add0-c356-4aa6-993c-b98953f52768" src="https://github.com/user-attachments/assets/80106ebf-1865-4d73-958c-239cc1c82e40" />


*(注：在 Milvus 2.6.x 及 3.x 版本中，消息队列默认采用内嵌的 **Woodpecker**，直接以 MinIO 对象存储作为 WAL 后端，因此不再需要额外启动独立的 Pulsar 或 Kafka 容器。)*

---

### 三、 数据持久化与目录结构

启动后，当前目录下会自动生成 `volumes/` 文件夹，默认挂载映射如下：

| 宿主机目录（默认） | 容器内路径 | 对应组件与用途 |
| --- | --- | --- |
| `./volumes/etcd` | `/etcd` | 保存 etcd 元数据快照与日志 |
| `./volumes/minio` | `/minio_data` | 保存向量原始数据、索引文件与 WAL 日志 |
| `./volumes/milvus` | `/var/lib/milvus` | 保存 Milvus 本地缓存、运行时文件与日志 |

> **提示**：如果想将数据存储到其他大容量磁盘分区，可在执行 `docker compose up -d` 前设置环境变量：
> ```bash
> export DOCKER_VOLUME_DIRECTORY=/data/milvus
> 
> ```
> 
> 
> 编排文件会自动识别该变量并将数据写入 `/data/milvus/volumes/...`。

---

### 四、 Python SDK 连通性验证

安装官方 Python 客户端 `pymilvus` 并执行基础建表与检索测试：

```bash
pip install -U pymilvus

```

运行测试脚本：

```python
from pymilvus import MilvusClient

# 连接本地 Milvus Standalone 服务
client = MilvusClient(uri="http://localhost:19530")

# 1. 创建集合（Collection）
if client.has_collection("demo_collection"):
    client.drop_collection("demo_collection")

client.create_collection(
    collection_name="demo_collection",
    dimension=4  # 示例向量维度
)

# 2. 插入向量数据
data = [
    {"id": 1, "vector": [0.1, 0.2, 0.3, 0.4], "tag": "doc_a"},
    {"id": 2, "vector": [0.9, 0.8, 0.7, 0.6], "tag": "doc_b"},
]
client.insert(collection_name="demo_collection", data=data)

# 3. 向量相似性检索
res = client.search(
    collection_name="demo_collection",
    data=[[0.1, 0.2, 0.3, 0.4]],
    limit=2,
    output_fields=["tag"]
)
print("检索结果:", res)

```
<img width="1466" height="39" alt="af433414-a3af-48d0-acb2-1bc1b241886a" src="https://github.com/user-attachments/assets/6ff69ff1-5b2e-4b87-bebf-294605f022c1" />

如果能正常打印出匹配结果，说明单机版部署已完全可用。此外，你也可以在浏览器访问 `http://<服务器IP>:9091/webui/` 查看内置的 Web 管理界面。

---

### 五、 常见进阶配置（自定义 `user.yaml` 与开启认证）

如果需要在生产或局域网环境中使用，通常需要调整内存限制、日志级别或**开启账号密码认证**（默认未开启鉴权）：

1. **创建自定义配置文件 `user.yaml`**（`user.yaml` 中的配置项会自动覆盖镜像内的默认 `milvus.yaml`）：
```yaml
common:
  security:
    authorizationEnabled: true  # 开启身份认证（默认用户 root，默认密码 Milvus）

log:
  level: warn                   # 减少冗余 info 日志

```


2. **挂载到 `docker-compose.yaml`**：
在 `docker-compose.yaml` 的 `standalone` 服务下找到 `volumes` 节点，新增一行映射：
```yaml
volumes:
  - ${DOCKER_VOLUME_DIRECTORY:-.}/volumes/milvus:/var/lib/milvus
  - ./user.yaml:/milvus/configs/user.yaml

```


3. **重启生效**：
```bash
sudo docker compose down
sudo docker compose up -d

```


*(开启认证后，连接时需传入 `token="root:Milvus"`，并尽快通过 SDK 修改默认 `root` 密码。)*

---

### 六、 日常运维与清理命令

* **查看实时日志**（排查启动报错或查询异常）：
```bash
sudo docker compose logs -f standalone

```


* **停止服务（保留数据）**：
```bash
sudo docker compose down

```


* **彻底卸载并清空所有数据**（不可恢复，操作前请确认）：
```bash
sudo docker compose down
sudo rm -rf volumes

```
