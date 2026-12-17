# Mooncake 编译与验证指南

本文档基于 [llm-distributed-inference/sglang/README.md](https://github.com/sammysun0711/llm-distributed-inference/blob/main/sglang/README.md) 第 9 节（`9. Run Mooncake Transfer Engine Bench with RDMA`），补齐了最新版 Mooncake 所需的 Go 1.26.10、系统依赖库及 AMD ROCm / 多协议 CMake 参数适配。

- 英文精简版与 2 节点 RDMA 联调总览见：[mooncake-rdma-setup-guide.md](./mooncake-rdma-setup-guide.md)
- SGLang 双机 PD 分离压测步骤见：[dsv4.1-flash-evaluation-guide.md](./dsv4.1-flash-evaluation-guide.md) §9

---

## 1. 环境与版本要求

- **操作系统**：Ubuntu 22.04 / Debian（与当前容器环境一致）
- **Go 版本**：`go1.26.10`（最低 `1.26.0`，参见上游 [mooncake-common/etcd/go.mod](https://github.com/kvcache-ai/Mooncake/blob/main/mooncake-common/etcd/go.mod) 与 [dependencies.sh](https://github.com/kvcache-ai/Mooncake/blob/main/dependencies.sh)）
- **ROCm 环境**：`/opt/rocm`（启用 `-DUSE_HIP=ON` 编译 AMD GPU 显存 RDMA 注册与 HIP 传输支持，需确保 `hipify-perl` 在 `PATH` 中）
- **工作目录**：`/root/workspace/sglang/llm-distributed-inference/sglang`

---

## 2. 全新环境完整编译步骤

适用于新启动的容器或新节点，从零拉取源码到编译完成。

### 2.1 安装 Go 1.26.10

```bash
GOVER=1.26.10
ARCH=$(uname -m)
[ "$ARCH" = "x86_64" ] && ARCH=amd64 || ARCH=arm64

# 下载 Go 1.26.10（若官方源较慢，可替换为 https://golang.google.cn/dl/ 或 https://mirrors.aliyun.com/golang/）
curl -fL "https://go.dev/dl/go${GOVER}.linux-${ARCH}.tar.gz" -o "/tmp/go${GOVER}.tar.gz"

# 安装到 /usr/local/go
rm -rf /usr/local/go
tar -C /usr/local -xzf "/tmp/go${GOVER}.tar.gz"
rm -f "/tmp/go${GOVER}.tar.gz"

# 配置 PATH
export PATH=/usr/local/go/bin:"$PATH"
if ! grep -Fqx 'export PATH=/usr/local/go/bin:"$PATH"' ~/.bashrc 2>/dev/null; then
  echo 'export PATH=/usr/local/go/bin:"$PATH"' >> ~/.bashrc
fi

# 验证版本（应输出 go version go1.26.10 linux/amd64）
go version
```

### 2.2 安装系统编译依赖

参考上游 [Mooncake/dependencies.sh](https://github.com/kvcache-ai/Mooncake/blob/main/dependencies.sh) 安装 C/C++ 编译工具与开发库：

```bash
apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
  build-essential git wget unzip pkg-config patchelf \
  libibverbs-dev librdmacm-dev \
  libgoogle-glog-dev libgflags-dev libjsoncpp-dev \
  libunwind-dev libnuma-dev libpython3-dev libssl-dev \
  libgrpc-dev libgrpc++-dev libprotobuf-dev protobuf-compiler-grpc \
  libyaml-cpp-dev libcurl4-openssl-dev libhiredis-dev \
  liburing-dev libjemalloc-dev libmsgpack-dev libzmq3-dev \
  libzstd-dev libasio-dev libxxhash-dev libcli11-dev
```

### 2.3 拉取 Mooncake 源码并初始化子模块

```bash
cd /root/workspace/sglang/llm-distributed-inference/sglang
git clone https://github.com/kvcache-ai/Mooncake.git
cd Mooncake && git submodule update --init --recursive
```

### 2.4 CMake 配置与编译（启用 AMD ROCm / HIP）

```bash
cd /root/workspace/sglang/llm-distributed-inference/sglang/Mooncake
rm -rf build && mkdir build && cd build

export PATH=/usr/local/go/bin:/opt/rocm/bin:"$PATH"
GO111MODULE=on cmake \
  -DWITH_STORE=OFF \
  -DWITH_STORE_RUST=OFF \
  -DUSE_ETCD=ON \
  -DUSE_HIP=ON \
  -DENABLE_MULTI_PROTOCOL=ON \
  -DBUILD_UNIT_TESTS=OFF \
  -DGO_EXECUTABLE=/usr/local/go/bin/go \
  ..

make -j32
```

> **重要**：启用 `-DUSE_HIP=ON` 进行跨机 SGLang PD 分离时，**必须同时开启 `-DENABLE_MULTI_PROTOCOL=ON`**，否则 `HipTransport::install()` 会把 segment 协议从 `rdma` 覆盖为 `hip`，导致跨机 KV 传输误走本机 GPU IPC 并报错。

### 2.5 安装到容器 Python 环境（SGLang PD 分离必需）

容器内可能预装了 CUDA 版的 `mooncake-transfer-engine`（导入时会报缺少 `libcudart.so.12`），需先卸载再安装本次编译的 ROCm 版本：

```bash
pip uninstall -y mooncake-transfer-engine
cd /root/workspace/sglang/llm-distributed-inference/sglang/Mooncake/build
make install
ldconfig
```

> **多节点提示**：即使多个节点共享了 `/root/workspace` 目录，Python 扩展（`/usr/local/lib/python3.10/dist-packages/mooncake/`）与 `/usr/local/lib/libetcd_wrapper.so` 安装在容器本地文件系统中，因此**每个节点的容器**都需要执行上述 `pip uninstall` + `make install && ldconfig`（若缺少第 2.2 节系统库，需先补齐）。

---

## 3. 已有环境重新编译

若源码已下载且已完成第 2.1、2.2 节的 Go 与依赖安装，可按需选择增量或全量重编。

### 3.1 增量重新编译（仅修改源码，不改 CMake 参数）

```bash
cd /root/workspace/sglang/llm-distributed-inference/sglang/Mooncake/build
export PATH=/usr/local/go/bin:"$PATH"
make -j32
```

### 3.2 清理缓存后全量重新编译（修改 CMake 参数或排查缓存问题）

```bash
cd /root/workspace/sglang/llm-distributed-inference/sglang/Mooncake
rm -rf build && mkdir build && cd build

export PATH=/usr/local/go/bin:/opt/rocm/bin:"$PATH"
GO111MODULE=on cmake \
  -DWITH_STORE=OFF \
  -DWITH_STORE_RUST=OFF \
  -DUSE_ETCD=ON \
  -DUSE_HIP=ON \
  -DENABLE_MULTI_PROTOCOL=ON \
  -DBUILD_UNIT_TESTS=OFF \
  -DGO_EXECUTABLE=/usr/local/go/bin/go \
  ..

make -j32
make install && ldconfig
```

---

## 4. 编译产物与双节点验证

编译与安装完成后，主要产物包括：

- Go etcd 封装动态库：`build/mooncake-common/etcd/libetcd_wrapper.so`（安装至 `/usr/local/lib/libetcd_wrapper.so`）
- RDMA/TCP 性能压测工具：`build/mooncake-transfer-engine/example/transfer_engine_bench`（已链接 `libamdhip64.so`，支持 `--gpu_id`）
- Python 扩展模块：`build/mooncake-integration/engine.cpython-310-x86_64-linux-gnu.so` 与 `build/mooncake-transfer-engine/nvlink-allocator/nvlink_allocator.so`（安装至 `/usr/local/lib/python3.10/dist-packages/mooncake/`）

### 4.1 本地检查产物与 Python / ROCm 显存注册

```bash
cd /root/workspace/sglang/llm-distributed-inference/sglang/Mooncake/build

ls -lh \
  mooncake-common/etcd/libetcd_wrapper.so \
  mooncake-transfer-engine/example/transfer_engine_bench

# 查看 transfer_engine_bench 自身参数
./mooncake-transfer-engine/example/transfer_engine_bench --helpshort
```

验证 Python `TransferEngine`、ROCm GPU 显存 RDMA 注册以及 SGLang 集成（将 `<LOCAL_IP>` 和 `bnxt_re0` 替换为本机实际 IP 与活跃 RDMA 网卡）：

```bash
python3 -c "
import torch
from mooncake.engine import TransferEngine
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

te = TransferEngine()
assert te.initialize('<LOCAL_IP>:34567', 'P2PHANDSHAKE', 'rdma', 'bnxt_re0') == 0
buf = torch.empty((1024, 1024), dtype=torch.float32, device='cuda:0')
assert te.register_memory(buf.data_ptr(), buf.numel() * buf.element_size()) == 0
assert te.unregister_memory(buf.data_ptr()) == 0
print('Mooncake Python + ROCm VRAM + SGLang check passed!')
"
```

### 4.2 双节点 RDMA 传输验证（对应 README.md 第 9 节）

双节点角色完全对称，任意一端作为节点 A（Target 服务端）、另一端作为节点 B（Initiator 客户端，发起压测）均可。假设节点 A IP 为 `<NODE_A_IP>`，节点 B IP 为 `<NODE_B_IP>`，活跃 RDMA 网卡为 `bnxt_re0`：

1. **前置检查（两台节点各自执行）**

   ```bash
   # 检查 RDMA 设备与端口是否为 ACTIVE
   ibv_devices
   rdma link show

   # 确认 RoCE v2 对应的 GID Index（常见为 3，按实际输出调整 MC_GID_INDEX）
   ibv_devinfo -d bnxt_re0 -v | grep -E "hca_id|state:|GID\[" | head -n 20
   ```

2. **双节点传输验证**

   - **Step 1：在节点 A 启动 etcd**

     ```bash
     MC_GID_INDEX=3 etcd \
       --listen-client-urls http://<NODE_A_IP>:2379 \
       --advertise-client-urls http://<NODE_A_IP>:2379 &
     ```

     在节点 B 验证能否连上 etcd：

     ```bash
     curl http://<NODE_A_IP>:2379/version
     ```

   - **Step 2：在节点 A 启动 Target（服务端）**

     ```bash
     cd /root/workspace/sglang/llm-distributed-inference/sglang/Mooncake/build
     MC_GID_INDEX=3 ./mooncake-transfer-engine/example/transfer_engine_bench \
       --mode=target \
       --metadata_server=<NODE_A_IP>:2379 \
       --local_server_name=<NODE_A_IP>:22222 \
       --protocol=rdma \
       --device_name=bnxt_re0
     ```

   - **Step 3：在节点 B 启动 Initiator（客户端）**

     ```bash
     cd /root/workspace/sglang/llm-distributed-inference/sglang/Mooncake/build
     MC_TE_METRIC=1 MC_GID_INDEX=3 ./mooncake-transfer-engine/example/transfer_engine_bench \
       --mode=initiator \
       --metadata_server=<NODE_A_IP>:2379 \
       --local_server_name=<NODE_B_IP>:33333 \
       --segment_id=<NODE_A_IP>:22222 \
       --protocol=rdma \
       --device_name=bnxt_re0 \
       --block_size=16384 \
       --duration=60
     ```

   > 建议再把 `--operation=read` 改为 `--operation=write` 测一次写方向；如需测多网卡聚合，可传逗号分隔设备名（如 `--device_name=bnxt_re0,bnxt_re1`）；启用 `-DUSE_HIP=ON` 后也可通过 `--gpu_id=0` 指定 GPU 显存参与压测。

3. **如何判断验证通过**

   - 节点 B 正常从 etcd 获取到 `<NODE_A_IP>:22222` 的 segment 信息并建立 RDMA 连接，无 `Failed to connect` / `QP` / `timeout` 报错；
   - 节点 B 输出持续的吞吐量（GB/s）与延迟指标（由 `MC_TE_METRIC=1` 开启），带宽符合 RDMA 网卡预期量级；
   - 测试跑满 `--duration` 后正常退出（返回码 `0`）。

---

## 5. 常见问题排查

1. **提示 Go 版本不对或仍调用系统旧版 `/usr/bin/go`（1.18.1）**
   - 原因：旧的 `build/CMakeCache.txt` 缓存了 `GO_EXECUTABLE=/usr/bin/go`，或当前终端未执行 `source ~/.bashrc`。
   - 解决：删除 `build/`（或 `build/CMakeCache.txt` 与 `build/CMakeFiles`），确保 `PATH` 优先包含 `/usr/local/go/bin`，并在 `cmake` 命令中显式指定 `-DGO_EXECUTABLE=/usr/local/go/bin/go`。

2. **CMake 报错 `WITH_STORE_RUST=ON requires WITH_STORE=ON`**
   - 原因：新版 Mooncake 默认开启 `WITH_STORE_RUST=ON`，单独传 `-DWITH_STORE=OFF` 会触发选项冲突。
   - 解决：同时传入 `-DWITH_STORE=OFF -DWITH_STORE_RUST=OFF`。

3. **CMake 报错缺少 `CURL` / `JsonCpp` / `GLOG` 等库**
   - 原因：系统开发包未安装完整。
   - 解决：执行第 2.2 节的 `apt-get install` 命令补齐依赖，清理 `build/` 后重新配置编译。

4. **启用 `-DUSE_HIP=ON` 后编译 `tests/` 报错找不到 `shm_hugepage_test_util.h` 或 `rdma_test_peers.h`**
   - 原因：开启 `USE_HIP=ON` 时 `hipify` 会把测试源文件复制到 `build/mooncake-transfer-engine/tests/`，导致部分单元测试找不到源码目录下的本地头文件。
   - 解决：在 `cmake` 参数中传入 `-DBUILD_UNIT_TESTS=OFF`。

5. **Python 导入 `mooncake.engine` 报错 `ImportError: libcudart.so.12: cannot open shared object file`**
   - 原因：容器内预装了 CUDA 版的 pip 包 `mooncake-transfer-engine`。
   - 解决：执行 `pip uninstall -y mooncake-transfer-engine`，再按第 2.5 节执行 `make install && ldconfig`。

6. **执行 `make install` 后导入 `mooncake.engine` 报错 `ImportError: libetcd_wrapper.so: cannot open shared object file`**
   - 原因：`libetcd_wrapper.so` 安装在 `/usr/local/lib`，动态链接器缓存尚未刷新。
   - 解决：执行 `ldconfig` 后重试。

7. **`transfer_engine_bench --help` 只看到日志参数**
   - 原因：程序基于 gflags/glog，默认 `--help` 会先输出 glog 全局日志参数。
   - 解决：使用 `--helpshort` 查看 `transfer_engine_bench` 自身参数。

8. **跨机 SGLang PD 分离报 `HipTransport: hipIpcOpenMemHandle failed (Error code: 17 - invalid device pointer)` / `Memory: device memory not registered`**
   - 原因：编译 Mooncake 时开启了 `-DUSE_HIP=ON` 但未开启 `-DENABLE_MULTI_PROTOCOL=ON`。在单协议模式下，`TransferEngineImpl::init()` 先安装 `rdma` 后安装 `hip`，`HipTransport::install()` 会直接把 `desc->protocol` 覆盖成 `"hip"`，导致跨机请求也误走本机 GPU IPC。
   - 解决：在 CMake 参数中加上 `-DENABLE_MULTI_PROTOCOL=ON` 重新编译并安装（使 segment 协议组合为 `"rdma,hip"`，跨机时自动回落到 `rdma`），双节点容器均需更新。
