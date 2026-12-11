"""MAYA Native Independent LLM Provider (Zero External AI API Dependency).

Runs MayaTransformerLM + MayaBPETokenizer locally from a versioned checkpoint.
Explicitly reports checkpoint capability_status ('untrained', 'micro_baseline_cpu',
'gpu_trained', 'verified_release') without misrepresenting untrained models.
"""

from __future__ import annotations

import json
import re
import time
from typing import AsyncIterator, List, Optional
import uuid

from intelligence.checkpoints.manager import CheckpointManager, CheckpointManifest
from intelligence.model.transformer import MayaTransformerLM
from intelligence.tokenizer.bpe import MayaBPETokenizer
from providers.llm.base import (
    BaseLLMProvider,
    LLMErrorCode,
    LLMMessage,
    LLMResponse,
    LLMStreamChunk,
    ToolCall,
    ToolSpec,
)


_TOOL_BLOCK_RE = re.compile(r"<\|tool\|>(.*?)<\|/tool\|>", re.DOTALL)


class MayaNativeLLMProvider(BaseLLMProvider):
    """Provider executing MAYA's own neural model locally with zero external API calls."""

    def __init__(
        self,
        model: Optional[MayaTransformerLM] = None,
        tokenizer: Optional[MayaBPETokenizer] = None,
        manifest: Optional[CheckpointManifest] = None,
        allow_micro_inference: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.manifest = manifest
        self.allow_micro_inference = allow_micro_inference

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir,
        version: str,
        allow_micro_inference: bool = True,
    ) -> "MayaNativeLLMProvider":
        mgr = CheckpointManager(checkpoint_dir)
        model, tok, manifest = mgr.load_checkpoint(version, verify_hash=True)
        return cls(
            model=model,
            tokenizer=tok,
            manifest=manifest,
            allow_micro_inference=allow_micro_inference,
        )

    @property
    def provider_name(self) -> str:
        return "maya_native"

    @property
    def model_name(self) -> str:
        if self.manifest:
            return f"maya-{self.manifest.preset_name}-{self.manifest.version}"
        if self.model:
            return f"maya-{self.model.config.preset_name}"
        return "maya-native-unloaded"

    @property
    def capability_status(self) -> str:
        if self.manifest:
            return self.manifest.capability_status
        return "untrained"

    @property
    def supports_tools(self) -> bool:
        return True

    def is_available(self) -> bool:
        if self.model is None or self.tokenizer is None:
            return False
        if self.capability_status == "untrained":
            return False
        if self.capability_status == "micro_baseline_cpu" and not self.allow_micro_inference:
            return False
        return True

    def _format_prompt(self, messages: List[LLMMessage], tools: Optional[List[ToolSpec]]) -> str:
        parts = ["<|bos|>"]
        for m in messages:
            if m.role == "system":
                sys_txt = m.content
                if tools:
                    names = ", ".join(t.name for t in tools)
                    sys_txt += f"\nAvailable tools: {names}"
                parts.append(f"<|sys|>{sys_txt}\n")
            elif m.role == "user":
                parts.append(f"<|usr|>{m.content}\n")
            elif m.role == "assistant":
                parts.append(f"<|ast|>{m.content}\n")
            elif m.role == "tool":
                parts.append(f"<|obs|>{m.content}\n")
        parts.append("<|ast|>")
        return "".join(parts)

    def _extract_tool_calls(self, raw_text: str) -> tuple[str, List[ToolCall]]:
        tool_calls: List[ToolCall] = []
        for match in _TOOL_BLOCK_RE.finditer(raw_text):
            blob = match.group(1).strip()
            try:
                parsed = json.loads(blob)
                if isinstance(parsed, dict) and parsed.get("name"):
                    tool_calls.append(
                        ToolCall(
                            id=f"maya_tc_{uuid.uuid4().hex[:8]}",
                            name=str(parsed["name"]),
                            arguments=parsed.get("arguments") or {},
                        )
                    )
            except json.JSONDecodeError:
                continue
        clean_text = _TOOL_BLOCK_RE.sub("", raw_text).strip()
        return clean_text, tool_calls

    async def generate(
        self,
        messages: List[LLMMessage],
        max_tokens: int = 128,
        temperature: float = 0.7,
        timeout: float = 15.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> LLMResponse:
        if not self.is_available() or self.model is None or self.tokenizer is None:
            return LLMResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                success=False,
                error_message=f"MAYA native model is not ready (status={self.capability_status}).",
                error_code=LLMErrorCode.NOT_CONFIGURED,
            )

        start = time.perf_counter()
        prompt_str = self._format_prompt(messages, tools)
        prompt_ids = self.tokenizer.encode(prompt_str)
        cap = min(max_tokens, max(16, self.model.config.max_seq_len // 2))

        gen_ids = self.model.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=cap,
            temperature=temperature,
            eos_id=self.tokenizer.eos_id,
        )
        raw_out = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        for stop_tok in ("<|eos|>", "<|usr|>", "<|sys|>"):
            if stop_tok in raw_out:
                raw_out = raw_out.split(stop_tok, 1)[0]

        clean_text, tool_calls = self._extract_tool_calls(raw_out)
        # Strip any remaining special tokens from user-visible text
        for sp in ("<|pad|>", "<|bos|>", "<|eos|>", "<|ast|>", "<|obs|>", "<|mem|>"):
            clean_text = clean_text.replace(sp, "")
        clean_text = clean_text.strip()

        latency = time.perf_counter() - start
        return LLMResponse(
            text=clean_text,
            provider=self.provider_name,
            model=self.model_name,
            success=True,
            latency_seconds=latency,
            tokens_used=len(prompt_ids) + len(gen_ids),
            tool_calls=tool_calls,
            metadata={"capability_status": self.capability_status},
        )

    async def stream(
        self,
        messages: List[LLMMessage],
        max_tokens: int = 128,
        temperature: float = 0.7,
        timeout: float = 20.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        if not self.is_available() or self.model is None or self.tokenizer is None:
            yield LLMStreamChunk(delta="", done=True, finish_reason=LLMErrorCode.NOT_CONFIGURED.value)
            return

        prompt_ids = self.tokenizer.encode(self._format_prompt(messages, tools))
        cap = min(max_tokens, max(16, self.model.config.max_seq_len // 2))
        generated: List[int] = []
        for tid in self.model.stream_generate(
            prompt_ids=prompt_ids,
            max_new_tokens=cap,
            temperature=temperature,
            eos_id=self.tokenizer.eos_id,
        ):
            generated.append(tid)
            piece = self.tokenizer.decode([tid], skip_special_tokens=True)
            if piece:
                yield LLMStreamChunk(delta=piece, done=False)

        raw = self.tokenizer.decode(generated, skip_special_tokens=False)
        _, tool_calls = self._extract_tool_calls(raw)
        yield LLMStreamChunk(delta="", done=True, finish_reason="stop", tool_calls=tool_calls)
