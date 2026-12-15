from typing import Optional, Sequence
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.logger import init_logger

logger = init_logger(__name__)


class KvCacheSessionManager:
    """
    Docstring for KvCacheSessionManager
    """

    def __init__(
        self,
        max_sessions_per_block: int = 256,
        max_blocks: int = 1_000_000,
    ):
        max_sessions = int(max_sessions_per_block)
        max_blks = int(max_blocks)
        if max_sessions <= 0:
            raise ValueError(
                f"max_sessions_per_block must be positive, got {max_sessions_per_block!r}"
            )
        if max_blks <= 0:
            raise ValueError(f"max_blocks must be positive, got {max_blocks!r}")
        self.block_to_sessions: list[list[str]] = []
        self._saturated_blocks: set[int] = set()
        self.max_sessions_per_block = max_sessions
        self.max_blocks = max_blks

    def add_blocks(
        self, blocks: Sequence[KVCacheBlock], session_id: Optional[str] = None
    ):
        logger.debug("add %s blocks with session %s", len(blocks), session_id)
        if session_id is None:
            return
        for blk in blocks:
            if blk.block_id < 0 or blk.block_id >= self.max_blocks:
                continue
            block_num = len(self.block_to_sessions)
            if block_num <= blk.block_id:
                self.block_to_sessions.extend(
                    [[] for _ in range(blk.block_id - block_num + 1)]
                )
            sessions = self.block_to_sessions[blk.block_id]
            if session_id in sessions:
                continue
            if len(sessions) >= self.max_sessions_per_block:
                if blk.block_id not in self._saturated_blocks:
                    self._saturated_blocks.add(blk.block_id)
                    logger.debug(
                        "block %s reached max_sessions_per_block=%s; skipping additional bindings",
                        blk.block_id,
                        self.max_sessions_per_block,
                    )
                continue
            sessions.append(session_id)

    def reset_blocks(
        self, blocks: list[KVCacheBlock], session_id: Optional[str] = None
    ):
        logger.debug("reset %s blocks with session %s", len(blocks), session_id)
        for blk in blocks:
            if blk.block_id < 0 or blk.block_id >= self.max_blocks:
                continue
            block_num = len(self.block_to_sessions)
            if block_num <= blk.block_id:
                self.block_to_sessions.extend(
                    [[] for _ in range(blk.block_id - block_num + 1)]
                )
            self._saturated_blocks.discard(blk.block_id)
            self.block_to_sessions[blk.block_id] = [session_id] if session_id else []

    def release_blocks(
        self, blocks: list[KVCacheBlock], session_id: Optional[str] = None
    ) -> list[KVCacheBlock]:
        logger.debug("release %s blocks with session %s", len(blocks), session_id)
        if session_id is None:
            return []
        aging_blocks: list[KVCacheBlock] = []
        block_num = len(self.block_to_sessions)
        for blk in blocks:
            if blk.block_id < 0 or block_num <= blk.block_id:
                continue
            if session_id in self.block_to_sessions[blk.block_id]:
                self.block_to_sessions[blk.block_id].remove(session_id)
                if (
                    len(self.block_to_sessions[blk.block_id]) == 0
                    and blk.block_id not in self._saturated_blocks
                ):
                    aging_blocks.append(blk)

        return aging_blocks

    def collect_orphan_blocks(
        self,
        session_id: Optional[str],
        pool_blocks: list[KVCacheBlock],
        exclude_block_ids: set[int],
        *,
        only_idle: bool = True,
    ) -> list[KVCacheBlock]:
        """Session-bound blocks not in the hash-resolved set (e.g. partial tail)."""
        if session_id is None:
            return []
        orphans: list[KVCacheBlock] = []
        for block_id, sessions in enumerate(self.block_to_sessions):
            if session_id not in sessions:
                continue
            if block_id in exclude_block_ids:
                continue
            if block_id < 0 or block_id >= len(pool_blocks):
                continue
            blk = pool_blocks[block_id]
            if blk.is_null:
                continue
            if only_idle and blk.ref_cnt != 0:
                continue
            orphans.append(blk)
        return orphans
