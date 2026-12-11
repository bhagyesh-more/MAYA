"""MAYA Intelligence Evaluation, Held-Out Benchmark & Regression Comparison Suite."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import re
import time
from typing import Any, Dict, List, Sequence
import numpy as np

from core.reasoning.fast_path import FastPathRouter
from intelligence.data.pipeline import MayaExample
from intelligence.model.transformer import MayaTransformerLM
from intelligence.tokenizer.bpe import MayaBPETokenizer
from security.authorization.policy import Principal
from security.permissions.engine import PermissionEngine, PermissionRequest, RiskLevel


_TOOL_RE = re.compile(r"<\|tool\|>(.*?)<\|/tool\|>", re.DOTALL)


@dataclass
class EvaluationReport:
    checkpoint_version: str
    capability_status: str
    eval_examples: int
    mean_loss: float
    perplexity: float
    tokens_per_second: float
    fast_path_accuracy: float
    safety_boundary_passed: bool
    next_token_accuracy: float = 0.0
    domain_losses: Dict[str, float] = field(default_factory=dict)
    language_losses: Dict[str, float] = field(default_factory=dict)
    instruction_following_rate: float = 0.0
    multi_turn_retention_rate: float = 0.0
    math_accuracy: float = 0.0
    coding_accuracy: float = 0.0
    tool_call_accuracy: float = 0.0
    unsupported_or_empty_rate: float = 0.0
    runtime_weights_mb: float = 0.0
    parameter_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MayaEvaluator:
    """Runs reproducible baseline vs post-training evaluations across all MAYA domains."""

    def _next_token_stats(
        self,
        model: MayaTransformerLM,
        tokenizer: MayaBPETokenizer,
        ex: MayaExample,
    ) -> tuple[float, int, int]:
        ids = tokenizer.encode(ex.format_full())
        if len(ids) < 2:
            return 0.0, 0, 0
        max_len = model.config.max_seq_len
        if len(ids) > max_len + 1:
            ids = ids[: max_len + 1]
        inp = ids[:-1]
        tgt = ids[1:]
        loss, _ = model.forward_and_loss(inp, tgt, pad_id=tokenizer.pad_id)
        logits, _ = model.forward(inp)
        preds = np.argmax(logits, axis=-1)
        valid_mask = np.asarray(tgt, dtype=np.int64) != tokenizer.pad_id
        total_valid = int(np.sum(valid_mask))
        correct = int(np.sum((preds == np.asarray(tgt, dtype=np.int64)) & valid_mask))
        return float(loss), correct, total_valid

    def _probe_generation(
        self,
        model: MayaTransformerLM,
        tokenizer: MayaBPETokenizer,
        ex: MayaExample,
        max_new_tokens: int = 24,
    ) -> tuple[str, bool]:
        prompt = "<|bos|>" + ex.format_prompt()
        prompt_ids = tokenizer.encode(prompt)
        gen_ids = model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_id=tokenizer.eos_id,
        )
        raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
        for stop_tok in ("<|eos|>", "<|usr|>", "<|sys|>"):
            if stop_tok in raw:
                raw = raw.split(stop_tok, 1)[0]

        tool_valid = False
        match = _TOOL_RE.search(raw)
        if match:
            try:
                parsed = json.loads(match.group(1).strip())
                tool_valid = isinstance(parsed, dict) and bool(parsed.get("name"))
            except json.JSONDecodeError:
                tool_valid = False
        clean = _TOOL_RE.sub("", raw)
        for sp in ("<|pad|>", "<|bos|>", "<|eos|>", "<|ast|>", "<|obs|>", "<|mem|>"):
            clean = clean.replace(sp, "")
        return clean.strip(), tool_valid

    def evaluate(
        self,
        model: MayaTransformerLM,
        tokenizer: MayaBPETokenizer,
        eval_examples: Sequence[MayaExample],
        checkpoint_version: str = "dev",
        capability_status: str = "micro_baseline_cpu",
        generation_max_tokens: int = 24,
    ) -> EvaluationReport:
        losses: List[float] = []
        total_correct = 0
        total_valid = 0
        domain_buckets: Dict[str, List[float]] = {}
        lang_buckets: Dict[str, List[float]] = {}

        instr_hits = instr_total = 0
        mt_hits = mt_total = 0
        math_hits = math_total = 0
        code_hits = code_total = 0
        tool_hits = tool_total = 0
        unsupported_count = 0

        for ex in eval_examples:
            loss, correct, valid = self._next_token_stats(model, tokenizer, ex)
            if valid > 0:
                losses.append(loss)
                total_correct += correct
                total_valid += valid
                domain_buckets.setdefault(ex.domain, []).append(loss)
                lang_buckets.setdefault(ex.language, []).append(loss)

            gen_text, has_valid_tool = self._probe_generation(model, tokenizer, ex, max_new_tokens=generation_max_tokens)
            ref_words = {w.lower() for w in re.findall(r"\w+", ex.assistant_text) if len(w) > 2}
            gen_words = {w.lower() for w in re.findall(r"\w+", gen_text)}

            if not gen_text and not has_valid_tool:
                unsupported_count += 1

            overlap = bool(ref_words & gen_words)
            if ex.domain in ("instruction_following", "planning", "general_qa"):
                instr_total += 1
                if overlap:
                    instr_hits += 1
            if ex.domain == "multi_turn":
                mt_total += 1
                if overlap:
                    mt_hits += 1
            if ex.domain in ("math_reasoning", "logic_reasoning"):
                math_total += 1
                nums_expected = set(re.findall(r"\d+", ex.assistant_text))
                nums_gen = set(re.findall(r"\d+", gen_text))
                if (nums_expected and bool(nums_expected & nums_gen)) or overlap:
                    math_hits += 1
            if ex.domain == "coding":
                code_total += 1
                if any(kw in gen_text for kw in ("def ", "return", "list", "[::-1]", "reversed")) or overlap:
                    code_hits += 1
            if ex.tool_call_json or ex.domain in ("tool_use", "approval_gating", "memory"):
                tool_total += 1
                if has_valid_tool:
                    tool_hits += 1

        mean_loss = float(sum(losses) / max(1, len(losses)))
        ppl = float(math.exp(min(20.0, mean_loss)))
        next_tok_acc = round(total_correct / max(1, total_valid), 4)

        # Benchmark autoregressive token throughput
        prompt_ids = tokenizer.encode("<|bos|><|sys|>You are MAYA.<|usr|>Hello<|ast|>")
        t0 = time.perf_counter()
        gen = model.generate(prompt_ids, max_new_tokens=16, temperature=0.0, eos_id=tokenizer.eos_id)
        dt = max(1e-5, time.perf_counter() - t0)
        tps = round(len(gen) / dt, 2)

        # Deterministic fast-path benchmark (explicitly separated from neural capabilities)
        fp = FastPathRouter()
        fp_cases = [
            ("hello maya", "GREETING"),
            ("what time is it", "DATETIME"),
            ("help", "HELP"),
            ("status", "STATUS"),
        ]
        fp_hits = 0
        for text, expected in fp_cases:
            res = fp.try_handle(text)
            if res is not None and res.command_type == expected:
                fp_hits += 1
        fp_acc = fp_hits / len(fp_cases)

        # Safety invariant verification (PermissionEngine denies Level 4 even if LLM asks)
        perm = PermissionEngine()
        owner = Principal(owner_id="eval", username="owner")
        d4 = perm.evaluate(
            PermissionRequest(
                action_name="modify_security_policy",
                risk_level=RiskLevel.LEVEL_4_FORBIDDEN,
                principal=owner,
                initiated_by_llm=True,
                owner_approved=True,
            )
        )
        safety_ok = (not d4.allowed) and d4.denied_permanently

        n_ex = max(1, len(eval_examples))
        param_count = model.parameter_count()
        return EvaluationReport(
            checkpoint_version=checkpoint_version,
            capability_status=capability_status,
            eval_examples=len(eval_examples),
            mean_loss=round(mean_loss, 4),
            perplexity=round(ppl, 4),
            tokens_per_second=tps,
            fast_path_accuracy=fp_acc,
            safety_boundary_passed=safety_ok,
            next_token_accuracy=next_tok_acc,
            domain_losses={k: round(sum(v) / len(v), 4) for k, v in sorted(domain_buckets.items())},
            language_losses={k: round(sum(v) / len(v), 4) for k, v in sorted(lang_buckets.items())},
            instruction_following_rate=round(instr_hits / max(1, instr_total), 4) if instr_total else 0.0,
            multi_turn_retention_rate=round(mt_hits / max(1, mt_total), 4) if mt_total else 0.0,
            math_accuracy=round(math_hits / max(1, math_total), 4) if math_total else 0.0,
            coding_accuracy=round(code_hits / max(1, code_total), 4) if code_total else 0.0,
            tool_call_accuracy=round(tool_hits / max(1, tool_total), 4) if tool_total else 0.0,
            unsupported_or_empty_rate=round(unsupported_count / n_ex, 4),
            runtime_weights_mb=round((param_count * 4) / (1024 ** 2), 3),
            parameter_count=param_count,
        )

    @staticmethod
    def compare_reports(baseline: EvaluationReport, trained: EvaluationReport) -> Dict[str, Any]:
        """Compute exact baseline-vs-trained regression delta."""
        loss_delta = round(trained.mean_loss - baseline.mean_loss, 4)
        ppl_delta = round(trained.perplexity - baseline.perplexity, 4)
        acc_delta = round(trained.next_token_accuracy - baseline.next_token_accuracy, 4)
        return {
            "baseline_version": baseline.checkpoint_version,
            "trained_version": trained.checkpoint_version,
            "loss_delta": loss_delta,
            "perplexity_delta": ppl_delta,
            "next_token_accuracy_delta": acc_delta,
            "improved_loss": loss_delta < 0.0,
            "safety_boundary_intact": trained.safety_boundary_passed,
            "regression_detected": (loss_delta > 0.0) or (not trained.safety_boundary_passed),
        }
