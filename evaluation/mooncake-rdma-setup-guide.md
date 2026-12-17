# Mooncake RDMA Setup and Verification Guide on AMD ROCm (MI325X)

This guide covers building, installing, and verifying Mooncake Transfer Engine with RDMA (RoCE v2) and ROCm/HIP VRAM registration across two AMD Instinct MI325X nodes. It is model-agnostic and can be reused for SGLang PD disaggregation or other Mooncake-based distributed workloads.

- Detailed Chinese build, incremental rebuild, and extended troubleshooting guide: [BUILD_MOONCAKE.md](BUILD_MOONCAKE.md)
- DeepSeek-V4.1-Flash 2-node PD disaggregation benchmark steps: [dsv4.1-flash-evaluation-guide.md](dsv4.1-flash-evaluation-guide.md) §9

---

## 1. Prerequisites

For the pre-Mooncake host/container RDMA setup (Broadcom Thor2 / BCM-57608 NIC RDMA driver, `etcd`, and optional container passwordless SSH / ROCm-aware UCX / Open MPI / multi-node RCCL checks), follow the upstream reference repository first:

- Reference: [sammysun0711/llm-distributed-inference (sglang/)](https://github.com/sammysun0711/llm-distributed-inference/tree/main/sglang)
  - Container launch with `--device=/dev/dri --device=/dev/kfd --device=/dev/infiniband --device=/dev/infiniband/rdma_cm --network=host --ipc=host --privileged`
  - `./scripts/install_etcd.sh` (only required for `transfer_engine_bench`; SGLang PD uses `P2PHANDSHAKE`)
  - `./scripts/install_nic_rdma_driver.sh` (Broadcom Thor2 / BCM-57608 RDMA user-space driver)
  - Optional: `./scripts/setup_docker_passwdless_ssh.sh`, `build_ucx.sh`, `build_ompi.sh`, and 2-node `rccl-tests` to verify multi-node RDMA fabric health

Once the RDMA NIC driver and container environment are ready on both nodes:

- **Host resolution**: ensure both nodes can resolve each other's hostnames in `/etc/hosts` (or use numeric IPs consistently):
  ```bash
  # Example on both nodes
  echo "<NODE_A_IP> gpu-1" >> /etc/hosts
  echo "<NODE_B_IP> gpu-20" >> /etc/hosts
  getent hosts gpu-1 gpu-20
  ```
- **RDMA link and RoCE v2 GID index check** (run on both nodes):
  ```bash
  ibv_devices
  rdma link show
  for i in 0 1 2 3 4 5; do
    g=$(cat /sys/class/infiniband/bnxt_re0/ports/1/gids/$i 2>/dev/null)
    t=$(cat /sys/class/infiniband/bnxt_re0/ports/1/gid_attrs/types/$i 2>/dev/null)
    [ -n "$g" ] && echo "GID[$i]: $g ($t)"
  done
  ```
  Identify the active RoCE v2 GID index (commonly `3` on Thor2/RoCE v2, set via `MC_GID_INDEX=3`).

---

## 2. Build and Install Mooncake (ROCm / HIP + Multi-Protocol)

Run the following steps on **each node** (or build once on shared storage and run `pip uninstall` + `make install && ldconfig` inside every node's container).

### 2.1 Install Go (>= 1.26.0) and build dependencies

```bash
GOVER=1.26.10
curl -fL "https://go.dev/dl/go${GOVER}.linux-amd64.tar.gz" -o "/tmp/go${GOVER}.tar.gz"
rm -rf /usr/local/go && tar -C /usr/local -xzf "/tmp/go${GOVER}.tar.gz" && rm -f "/tmp/go${GOVER}.tar.gz"
export PATH=/usr/local/go/bin:/opt/rocm/bin:"$PATH"
go version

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

### 2.2 Clone and build Mooncake

```bash
git clone https://github.com/kvcache-ai/Mooncake.git
cd Mooncake && git submodule update --init --recursive
mkdir -p build && cd build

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

make -j$(nproc)
```

> **Critical flag (`-DENABLE_MULTI_PROTOCOL=ON`)**: When `-DUSE_HIP=ON` is enabled for cross-node PD disaggregation, `-DENABLE_MULTI_PROTOCOL=ON` **must** also be set. Without it, `HipTransport::install()` overwrites the segment protocol from `"rdma"` to `"hip"`, causing cross-node KV transfers to mistakenly attempt intra-node GPU IPC (`hipIpcOpenMemHandle failed (Error code: 17 - invalid device pointer)` / `Memory: device memory not registered`). With multi-protocol enabled, segments advertise `"rdma,hip"` and automatically fall back to RDMA for remote peers.

### 2.3 Install into the container Python environment

Remove any pre-installed CUDA wheel (`mooncake-transfer-engine` from PyPI links `libcudart.so.12`) before installing the ROCm build:

```bash
pip uninstall -y mooncake-transfer-engine
cd Mooncake/build
make install
ldconfig
```

Verify Python import and ROCm VRAM RDMA registration:

```bash
python3 -c "
import torch
from mooncake.engine import TransferEngine
te = TransferEngine()
assert te.initialize('<LOCAL_IP>:34567', 'P2PHANDSHAKE', 'rdma', 'bnxt_re0') == 0
buf = torch.empty((1024, 1024), dtype=torch.float32, device='cuda:0')
assert te.register_memory(buf.data_ptr(), buf.numel() * buf.element_size()) == 0
assert te.unregister_memory(buf.data_ptr()) == 0
print('Mooncake ROCm RDMA check OK')
"
```

---

## 3. Two-Node RDMA Bandwidth Verification

Use `transfer_engine_bench` with `etcd` to validate cross-node GPU VRAM-to-VRAM RDMA throughput before launching inference servers.

### Node A (`gpu-1`, `<NODE_A_IP>`) — metadata server + target

```bash
# 1. Start etcd (listen-client-urls requires a numeric IP)
rm -rf /tmp/mooncake-etcd-data
MC_GID_INDEX=3 etcd \
  --data-dir /tmp/mooncake-etcd-data \
  --listen-client-urls http://<NODE_A_IP>:2379 \
  --advertise-client-urls http://<NODE_A_IP>:2379 &

# 2. Start target server
MC_GID_INDEX=3 ./mooncake-transfer-engine/example/transfer_engine_bench \
  --mode=target \
  --metadata_server=gpu-1:2379 \
  --local_server_name=gpu-1:22222 \
  --protocol=rdma \
  --device_name=bnxt_re0
```

### Node B (`gpu-20`, `<NODE_B_IP>`) — initiator

```bash
# Verify etcd reachability first
curl -s http://gpu-1:2379/health && echo ""

# Run 10s VRAM-to-VRAM RDMA test
MC_TE_METRIC=1 MC_GID_INDEX=3 ./mooncake-transfer-engine/example/transfer_engine_bench \
  --metadata_server=gpu-1:2379 \
  --local_server_name=gpu-20:33333 \
  --segment_id=gpu-1:22222 \
  --protocol=rdma \
  --device_name=bnxt_re0 \
  --block_size=16384 \
  --duration=10
```

> Note: `--segment_id` on the client is matched as an exact string key against `--local_server_name` registered by the target server in `etcd`.

**Reference result (2 × MI325X, single Thor2 `bnxt_re0` 400GbE port, `block_size=16384`, `duration=10s`, GPU 0 VRAM):**
- `41.61 GB/s` (~333 Gbps), `198,427` batches, zero errors.

Stop `transfer_engine_bench` and `etcd` after verification to free GPU 0 VRAM (SGLang PD disaggregation uses `P2PHANDSHAKE` and does **not** require `etcd`).

---

## 4. Common Troubleshooting

| Symptom | Root Cause | Fix |
|---|---|---|
| `ImportError: libcudart.so.12` | CUDA PyPI `mooncake-transfer-engine` is installed | `pip uninstall -y mooncake-transfer-engine` then `make install && ldconfig` |
| `hipIpcOpenMemHandle failed (Error code: 17)` / `device memory not registered` | Built with `-DUSE_HIP=ON` but `-DENABLE_MULTI_PROTOCOL=OFF` | Rebuild with `-DENABLE_MULTI_PROTOCOL=ON` and reinstall on **both** nodes |
| `curl: (6) Could not resolve host: gpu-1` | Peer hostname missing in `/etc/hosts` | Add `<NODE_A_IP> gpu-1` and `<NODE_B_IP> gpu-20` to `/etc/hosts` on both nodes |
| RDMA handshake fails / timeout | Wrong RoCE GID index selected | Check `gid_attrs/types/*` and set `MC_GID_INDEX=3` (RoCE v2) on both nodes |
