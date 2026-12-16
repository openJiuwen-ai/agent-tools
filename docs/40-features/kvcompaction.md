| 字段 | 值 |
| --- | --- |
| 标题 | kvcompaction KV cache 压缩模块 |
| 修改日期 | 2026-12-15 |
| 关联模块 | packages/openjiuwen_ascend_ops/pysrc/openjiuwentools/kvcompaction/ |
| 关联文档 | ../00-index.md, ../../README.md, ../../packages/openjiuwen_ascend_ops/pytest.ini |

# kvcompaction KV cache 压缩模块

`kvcompaction` 实现 **AM-HighestAttnKeys** 风格的 KV cache 压缩，支持单个
`(seq_len, head_dim)` cache slice 以及批量多 head 的 `(B, seq_len, head_dim)`
输入。模块只依赖 PyTorch，可运行在 Ascend NPU、CUDA GPU 和 CPU 上，不依赖
transformers、vLLM 或 CANN 扩展。

## 模块位置与导入

运行时包位于：

```text
packages/openjiuwen_ascend_ops/pysrc/openjiuwentools/kvcompaction/
├── __init__.py
├── algorithms/
│   ├── base.py
│   ├── am_highest_attention_keys.py
│   └── batched_am_highest_attention_keys.py
└── core/
    ├── attention.py
    ├── chunking.py
    └── solvers.py
```

导入方式：

```python
from openjiuwentools.kvcompaction import (
    AMHighestAttentionKeys,
    AMHighestAttentionKeysConfig,
    BatchedAMHighestAttentionKeys,
    am_highest_attention_keys,
)
```

子包代码仅导入 PyTorch，运行时不需要导入 CANN 扩展或配置 `torch_npu`。
如果只需使用该子包，可将 `packages/openjiuwen_ascend_ops/pysrc` 直接加入
`PYTHONPATH`；完整安装 `openjiuwen_ascend_ops` wheel 时，`setup.py` 仍按
Ascend 算子包声明 `torch-npu` 安装依赖。

## 快速使用

### 单 head 压缩

```python
import torch
from openjiuwentools.kvcompaction import AMHighestAttentionKeys

keys = torch.randn(30000, 128, dtype=torch.bfloat16)
values = torch.randn(30000, 128, dtype=torch.bfloat16)
queries = torch.randn(50000, 128, dtype=torch.bfloat16)

algo = AMHighestAttentionKeys()
result = algo.compact(keys, values, queries, target_size=3000)

result.keys      # (3000, 128)  C1
result.beta      # (3000,)      additive log-bias，模型 dtype
result.values    # (3000, 128)  C2
result.indices   # (3000,)      int64，源位置索引
result.stats     # 求解路径、分块大小与收敛信息
```

函数式调用使用相同默认参数：

```python
from openjiuwentools.kvcompaction import am_highest_attention_keys

result = am_highest_attention_keys(keys, values, queries, 3000)
```

返回 tuple 的便捷接口：

```python
C1, beta, C2, indices = algo.compute_compacted_cache(keys, values, queries, 3000)
```

`keys`、`values`、`queries` 必须为相同 dtype、相同 device 的浮点张量，且
`head_dim > 0`、`queries` 非空；`target_size` 为非负整数，超过 `seq_len` 时
截断到 `seq_len` 并在 `stats["target_size_clamped"]` 中标记。支持 fp32、
bf16 与 fp16；fp16 的分数矩阵乘会先提升到 fp32 计算，避免点积溢出。

### 批量多 head 压缩

```python
from openjiuwentools.kvcompaction import BatchedAMHighestAttentionKeys

algo = BatchedAMHighestAttentionKeys()
result = algo.compact(
    keys,        # (B, T, d)
    values,      # (B, T, d)
    queries,     # (B, n, d)
    target_size=3000,
)

result.keys      # (B, t, d)
result.beta      # (B, t)
result.values    # (B, t, d)
result.indices   # (B, t)
```

batch 内所有 head 必须共享 `T`、`n`、`t`、`d`。批量路径使用逐 head Gram
矩阵，不支持 `solver_strategy="materialized"`。当 beta 或 C2 需要未正则化
的 Gram 求解时，要求 `n >= t`；`beta_method="zero"` 且 C2 带 ridge 时可在
`n < t` 下求解。不同 head 的目标长度应在调度层按 `t` 分组或补齐后再调用
批量接口。

## 算法流程

给定 `K, V ∈ R^{T×d}`、训练 query `Q ∈ R^{n×d}` 和目标长度 `t`：

1. 分块计算 `S = Q K^T / sqrt(d)`，对每行做 softmax，再沿 query 维归约为
   每个 key 的分数（`rms`、`mean` 或 `max`）；可选对分数做一维池化
   （`avgpool` 使用 `count_include_pad=False`，边缘窗口只平均有效元素；
   `maxpool` 同样只在有效窗口内取最大值）。
2. 取分数最高的 `t` 个 key 组成 `C1`。
3. 求解 box 约束最小二乘：

   `min_B ||exp(S[:, idx] - row_max) B - sum(exp(S - row_max))||^2`

   并对 `B` 取 clamp；最终 `beta = log(B)`。
4. 求解压缩后的 value：

   `min_C ||softmax(Q C1^T / sqrt(d) + beta) C - softmax(S) V||_F`

   得到 `C2`。

`beta`、`C1`、`C2` 均以输入模型 dtype 返回；`beta` 的舍入值同时用于 `C2`
求解。

## 配置项

`AMHighestAttentionKeysConfig` 为不可变 dataclass；两个算法类均接受 config
对象或关键字覆盖：

```python
import math
from openjiuwentools.kvcompaction import AMHighestAttentionKeys

algo = AMHighestAttentionKeys(
    score_method="rms",          # "rms" | "mean" | "max"
    beta_method="nnls",          # "nnls" | "zero"
    c2_method="lsq",             # "lsq" | "direct"
    nnls_iters=2,
    nnls_lower_bound=math.exp(-3),
    nnls_upper_bound=math.exp(3),
    c2_ridge_lambda=0.0,
    c2_solver="lstsq",           # "lstsq" | "pinv" | "cholesky" | "auto"
    c2_ridge_scale="spectral",   # "spectral" | "frobenius" | "fixed"
    pooling=None,                # None | "avgpool" | "maxpool"
    kernel_size=7,
    solver_strategy="auto",      # "auto" | "materialized" | "normal_eq"
    linear_solver="auto",        # "auto" | "direct" | "cg"
)
```

主要选项：

| 分类 | 选项 | 默认值 | 说明 |
| --- | --- | --- | --- |
| 打分 | `score_method` | `"rms"` | key 分数归约方式 |
| 偏置 | `beta_method` | `"nnls"` | 求解 beta 或置零 |
| C2 | `c2_method` | `"lsq"` | 最小二乘求解或直接复制选中 value |
| Ridge | `c2_ridge_lambda` | `0.0` | C2 ridge 强度 |
| 策略 | `solver_strategy` | `"auto"` | 物化设计矩阵或累积 Gram 矩阵 |
| 后端 | `linear_solver` | `"auto"` | 稠密 `torch.linalg` 或 on-device CG |
| 显存 | `score_block_bytes` | 64 MiB | score block 软预算，受分块上下限约束，实际分配见 stats |
| 显存 | `solve_block_bytes` | 512 MiB | 批量类 `(B, b, t)` design block 预算 |
| 显存 | `materialize_threshold_bytes` | 32 MiB | `auto` 物化阈值（`n * t * 4`） |
| 显存 | `max_materialized_bytes` | 8 GiB | 物化路径估计峰值工作空间硬上限 |
| 显存 | `value_cast_bytes` | 32 MiB | value 累加 fp32 临时量预算 |
| CG | `cg_max_iters` / `cg_rtol` / `cg_atol` | 200 / `1e-6` / `0.0` | CG 迭代上限与残差阈值 |
| CG | `cg_damping` / `cg_check_every` | `0.0` / 10 | 对角阻尼与残差检查间隔 |
| CG | `cg_fallback` | `True` | CG 数值失败时回退到直接求解 |

`query_chunk_size`、`key_chunk_size` 可显式覆盖分块规划；
`compensated_scores` 控制 RMS/mean 分数的 Kahan 补偿求和；
`c2_refine_iters` 控制正规方程 C2 的迭代修正次数（每次修正按
`X^T (Y - X C)` 分块重算残差）；`check_finite` 在计算前检查
`keys`/`values`/`queries` 的 NaN/Inf。

`score_block_bytes` 是软上限：单 head 每块至少处理 4 个 query，批量类每个
head 至少处理 64 个 query，两者每块最多 1024 个 query。因此长序列下实际
score block 可能超过设定预算，分配字节数记录在 stats 中。

## 求解器行为

- **`materialized`**：构造 `(n, t)` 设计矩阵并做稠密最小二乘。`auto` 在
  `n * t * 4 <= materialize_threshold_bytes` 时选择该路径；`n < t` 时也会
  回退到该路径。`max_materialized_bytes` 校验的是包含 score block、缓存的
  fp32 values、设计矩阵和稠密求解临时量在内的估计峰值工作空间，超过时抛出
  `MemoryError`；`auto` 且 `n >= t` 时会回退到 `normal_eq`。
- **`normal_eq`**：分块累积 `X^T X` 与 `X^T Y` 并求解正规方程；C2 通过迭代
  修正恢复稠密最小二乘精度。beta 或未加 ridge 的 C2 要求 `n >= t`；
  `beta_method="zero"` 且 C2 带 ridge 时允许 `n < t`。
- **`direct` 线性求解**：基于 `torch.linalg`，对奇异系统提供带渐增 jitter
  的回退；当前 torch_npu 上部分稠密 kernel 会回退到 CPU。
- **`cg` 线性求解**：Jacobi 预条件共轭梯度，只使用 matvec、dot 和逐元素
  更新，全程保持在输入 device。达到 `cg_max_iters` 不视为失败，收敛信息
  记录在 `stats["beta_solve"]` 与 `stats["c2_solve"]`；`cg_fallback` 仅在
  数值 breakdown 或非有限迭代时回退 direct。CG 模式跳过 C2 迭代修正，且要求
  `n >= t`、`solver_strategy` 为 `"auto"` 或 `"normal_eq"`。

底层批量求解接口：

```python
from openjiuwentools.kvcompaction.core.solvers import solve_linear_system_batched

info = solve_linear_system_batched(
    A,                       # (B, t, t)
    RHS,                     # (B, t, d) 或 (B, t)
    method="cg",             # "direct" 或 "cg"
    cg_max_iters=300,
    cg_rtol=1e-5,
    cg_fallback=False,
)
info.solution                # (B, t, d)
info.converged               # (B,) bool
info.iterations              # (B,) int
info.relative_residual       # (B,) float
```

批量求解要求 batch 内 `t` 一致。

## Attention bias

`compact(..., attention_bias=...)` 接受加性源分数 bias：

- 单 head：`(T,)`、`(1, T)`、`(n, T)`、`(n, 1)`、`(1, 1)`；
- 批量：`(B, T)`、`(B, 1, T)`、`(B, n, T)`、`(B, n, 1)`、`(B, 1, 1)`。

bias 只作用于源分数、选中 key 分数和 beta 目标，不加入压缩后的
`Q C1^T` 分数。bias 中可以包含 `-inf` 用于屏蔽 key，但若某一 query 行对
所有 key 都是 `-inf`（整行完全屏蔽），会在准备阶段抛出 `ValueError`；
bias 中的 NaN 和 `+Inf` 同样会报错。开启池化后，若某些 query 选中的 key
全部被 bias 屏蔽（例如窗口把相邻分数扩散到 `-inf` 位置），也会抛出
`ValueError`，避免无效列进入 beta/C2 求解。

## 显存与 Ascend 说明

- 打分阶段仅保留一块 `(query_chunk, seq_len)` fp32 score block，不物化
  `(n, T)` 注意力矩阵。
- 求解阶段根据策略占用 `O(n * t)` 设计矩阵或 `O(t^2)` Gram 矩阵，以及
  `O(t * d)` 右端项/解和求解器临时量。
- 输入可为连续或 strided 的 2-D 张量。
- Ascend 上 `torch.linalg.cholesky` 对非正定输入可能直接终止进程；
  `solve_spd` 在 NPU 上跳过 Cholesky，使用带渐增 jitter 的 LU，CPU/CUDA
  保留 Cholesky 快速路径，并以 `lstsq`/`pinv` 作为补充回退。

## 测试

```bash
cd packages/openjiuwen_ascend_ops
pytest tests/ut/kvcompaction -q
pytest tests/ut/kvcompaction -q -m "not npu"
```

测试位于 `packages/openjiuwen_ascend_ops/tests/ut/kvcompaction/`，包含
`_dense_oracle.py`（独立稠密数值 oracle）及 4 个测试文件，覆盖算法一致性、
配置变体、分块不变性、attention bias 形状、ridge 求解、direct/CG 求解器、
批量一致性、输入与结果校验以及 NPU 回归测试。
