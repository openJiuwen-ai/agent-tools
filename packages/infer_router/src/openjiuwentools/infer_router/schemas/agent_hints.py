from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

# 请求字段大小约束（防止单请求内存放大造成 DoS）
_MAX_MESSAGES = 256
_MAX_CONTENT_CHARS = 512_000
_MAX_PROMPT_CHARS = 1_000_000
_MAX_PROMPT_TOKENS = _MAX_PROMPT_CHARS
_MAX_TOKENS_LIMIT = 1_000_000


def _raise_if_exceeds_content_chars(text: str, label: str) -> None:
    """超过单条内容长度上限时抛出 ValueError"""
    if len(text) > _MAX_CONTENT_CHARS:
        raise ValueError(f"{label} exceeds maximum length of {_MAX_CONTENT_CHARS} characters")


class CacheControl(BaseModel):
    """缓存控制模型"""

    type: str | None = Field(default="ephemeral", description="缓存固定策略类型")
    ttl: str | None = Field(default=None, description="缓存生存时间")


class AgentHints(BaseModel):
    """Agent Hints模型定义"""

    priority: int | None = Field(default=0, description="请求优先级，值越高越重要")
    estimated_output_tokens: int | None = Field(default=128, description="预期输出token数量")
    next_turn_prefill: bool | None = Field(default=False, description="是否启用下一轮预填充")
    prefix_id: str | None = Field(
        default=None, description="前缀ID，用于标识同一对话或工作流的请求"
    )
    total_requests: int | None = Field(default=10, description="预期请求总数")
    iat: int | None = Field(default=250, description="预期请求间隔时间（毫秒）")


class JWExt(BaseModel):
    """Jiuwen扩展字段模型"""

    agent_hints: AgentHints | None = Field(default=None, description="Agent Hints信息")
    cache_control: CacheControl | None = Field(default=None, description="缓存控制信息")


class ChatCompletionRequest(BaseModel):
    """聊天完成请求模型"""

    model_config = {"extra": "allow"}

    model: str = Field(description="模型名称")
    messages: list[dict[str, Any]] = Field(description="消息列表", max_length=_MAX_MESSAGES)
    jiuwenext: JWExt | None = Field(default=None, description="Jiuwen扩展字段")
    # 其他标准字段
    max_tokens: int | None = Field(default=None, le=_MAX_TOKENS_LIMIT)
    max_completion_tokens: int | None = Field(default=None, le=_MAX_TOKENS_LIMIT)
    temperature: float | None = Field(default=1.0)
    top_p: float | None = Field(default=1.0)
    n: int | None = Field(default=1)
    stream: bool | None = Field(default=False)
    stream_options: dict[str, Any] | None = Field(default=None)
    tools: list[dict[str, Any]] | None = Field(default=None)
    tool_choice: str | dict[str, Any] | None = Field(default=None)
    parallel_tool_calls: bool | None = Field(default=None)
    response_format: dict[str, Any] | None = Field(default=None)

    @field_validator("messages")
    @classmethod
    def _limit_message_content_length(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """限制单条消息 content 长度（字符串或多模态 parts 中的文本）"""
        for msg in v:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                _raise_if_exceeds_content_chars(content, "message content")
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, str):
                        _raise_if_exceeds_content_chars(part, "message content")
                    elif isinstance(part, dict):
                        text = part.get("text")
                        if isinstance(text, str):
                            _raise_if_exceeds_content_chars(text, "message content")
        return v


class CompletionRequest(BaseModel):
    """文本完成请求模型（/v1/completions）"""

    model_config = {"extra": "allow"}

    model: str = Field(description="模型名称")
    prompt: str | list[int] = Field(description="提示文本或token ID列表")
    jiuwenext: JWExt | None = Field(default=None, description="Jiuwen扩展字段")
    max_tokens: int | None = Field(default=None, le=_MAX_TOKENS_LIMIT)
    temperature: float | None = Field(default=1.0)
    top_p: float | None = Field(default=1.0)
    n: int | None = Field(default=1)
    stream: bool | None = Field(default=False)
    stream_options: dict[str, Any] | None = Field(default=None)
    echo: bool | None = Field(default=False)
    stop: str | list[str] | None = Field(default=None)
    suffix: str | None = Field(default=None)

    @field_validator("prompt")
    @classmethod
    def _limit_prompt_length(cls, v: str | list[int]) -> str | list[int]:
        """限制文本提示/token ID 列表长度"""
        if isinstance(v, str) and len(v) > _MAX_PROMPT_CHARS:
            raise ValueError(f"prompt exceeds maximum length of {_MAX_PROMPT_CHARS} characters")
        if isinstance(v, list) and len(v) > _MAX_PROMPT_TOKENS:
            raise ValueError(f"prompt exceeds maximum length of {_MAX_PROMPT_TOKENS} tokens")
        return v

    @field_validator("stop")
    @classmethod
    def _limit_stop_length(cls, v: str | list[str] | None) -> str | list[str] | None:
        """限制 stop 序列长度（字符串视为单个序列）"""
        if isinstance(v, str):
            _raise_if_exceeds_content_chars(v, "stop sequence")
        elif isinstance(v, list):
            for seq in v:
                if isinstance(seq, str):
                    _raise_if_exceeds_content_chars(seq, "stop sequence")
        return v

    @field_validator("suffix")
    @classmethod
    def _limit_suffix_length(cls, v: str | None) -> str | None:
        """限制 suffix 长度"""
        if isinstance(v, str):
            _raise_if_exceeds_content_chars(v, "suffix")
        return v


class RouteHint(BaseModel):
    """内部路由提示模型"""

    priority: int
    estimated_output_tokens: int
    next_turn_prefill: bool
    request_id: str
    model: str
    prefix_id: str | None = None
    total_requests: int | None = None
    iat: int | None = None
    token_ids: list[int] | None = None
    precomputed_overlap_scores: dict[str, int] | None = Field(default=None, exclude=True)
    precomputed_prefix_snapshots: dict[str, Any] | None = Field(
        default=None,
        exclude=True,
    )
    pd_decode_affinity_worker_id: str | None = Field(default=None, exclude=True)


class WorkerType(str, Enum):
    """工作器类型枚举"""

    PREFILL = "prefill"
    DECODE = "decode"
    COMBINED = "combined"


class WorkerInfo(BaseModel):
    """推理工作器信息模型"""

    worker_id: str
    model: str
    total_tokens: int = Field(default=1000000, description="工作器可以承载的token个数")
    current_load: float = 0.0
    queue_depth: int = 0
    running_requests: int = 0
    num_gpu_blocks: int = 0
    active_decode_blocks: int = 0
    kv_cache_usage: float = 0.0
    kvbm_free_blocks: int = Field(
        default=-1,
        description="D Worker engine-core真实BlockPool空闲block数；-1表示未知",
    )
    kvbm_block_pool_updated_at: float = Field(
        default=0.0,
        description="Router收到真实BlockPool容量指标时的单调时钟时间戳",
    )
    kvbm_capacity_generation: int = Field(
        default=-1,
        description="D Worker BlockPool容量样本的单调代际；-1表示旧Worker未上报",
    )
    kvbm_block_size: int = Field(
        default=0,
        description="Worker从真实KV tensor识别出的每个物理block token数",
    )
    max_num_batched_tokens: int = 0
    cached_prefixes: list[str] = []
    engine_type: str = "vllm"
    url: str = ""
    api_key: str | None = None
    worker_type: WorkerType = WorkerType.COMBINED
    group: str = "default"
    kv_addr: str = Field(default="", description="KV存储地址，用于P2P disagg connector")
    publisher_endpoint: str = Field(default="", description="ZMQ PUB endpoint for KV cache events from worker")
    kvbm_control_url: str = Field(
        default="",
        description="其他 Worker 可访问的 KVBM HTTP 控制服务根地址",
    )

    @property
    def available_memory(self) -> int:
        """兼容旧代码的属性，返回 total_tokens"""
        return self.total_tokens


class KVCacheBlock(BaseModel):
    """KV缓存块模型"""

    block_id: str
    prefix_hash: str
    last_accessed: float
    is_aging: bool
